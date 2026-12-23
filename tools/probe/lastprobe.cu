// Times the small kernels of the experts and of NemoChonk's streams at their real sizes against new ones, and compares the bits.
// nvcc with the flags in engine/gpu/BUILD.bazel, and -Iengine/gpu/shim. Run: lastprobe CARD
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "experts.cu"
#undef U
#undef F
#undef START
#include "nemochonk.cu"
bool has_tensor(int device) { return device == 0; }
#define T(x) if (int e = (x)) { printf("line %d: %d\n", __LINE__, e); exit(1); }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

template <typename Format, int AT_ONCE, bool WIDE>
__global__ void multiply_now(const uint8_t *weights, int blocks, int rows, const float *x, float *y, int count) {
    __shared__ float share[8];
    int warp = threadIdx.x / 32, row = blockIdx.x, columns = blocks * Format::len;
    if (row >= rows) return;
    const uint8_t *own = weights + (size_t)row * blocks * Format::size;
    float sum = 0;
    for (int g = threadIdx.x; g < columns / 8; g += 256) {
        float w[8];
        Format::unpack(own, blocks, g, w);
        const float4 *in = (const float4 *)x + 2 * g;
        sum = eight(w, in[0], in[1], sum);
    }
    for (int far = 16; far; far >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, far);
    if (threadIdx.x % 32 == 0) share[warp] = sum;
    __syncthreads();
    if (threadIdx.x) return;
    for (int w = 1; w < 8; w++) sum += share[w];
    y[row] = sum;
}
struct F32Fours {
    static constexpr int len = 8, size = 32;
    __device__ __forceinline__ static void unpack(const uint8_t *row, int, int g, float *out) {
        float4 a = ((const float4 *)row)[2 * g], b = ((const float4 *)row)[2 * g + 1];
        out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w; out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
    }
};

// Eight numbers of a Q8_0 row, and their scale. Row starts are multiples of 8 bytes if a row has a multiple of 4 blocks.
struct Q80Run {
    Eight q; uint16_t scale;
    __device__ __forceinline__ void load(const uint8_t *row, int g) {
        const uint8_t *block = row + (g >> 2) * 34;
        q.load(block + 2 + (g & 3) * 8);
        scale = *(const uint16_t *)block;
    }
    __device__ __forceinline__ float times(int shift, float4 a, float4 b, float sum) const {
        uint2 w = q.words(shift);
        float s = half_of(scale), v[8];
        #pragma unroll
        for (int j = 0; j < 8; j++) v[j] = s * (float)(int8_t)((j < 4 ? w.x : w.y) >> (8 * (j & 3)));
        return eight(v, a, b, sum);
    }
};
template <int ROWS, int AHEAD>
__global__ void inner_q80(const uint8_t *__restrict__ gates, const uint8_t *__restrict__ ups, const uint32_t *__restrict__ slots, const float *__restrict__ x, float *__restrict__ out, int blocks, int rows, int used, int room) {
    uint32_t slot = slots[blockIdx.y];
    int first = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * ROWS, lane = threadIdx.x % 32, many = min(rows - first, ROWS), groups = blocks * 4;
    if (slot >= (uint32_t)room || many <= 0) return;
    size_t size = (size_t)blocks * 34, at = ((size_t)slot * rows + first) * size;
    const uint8_t *gate = gates + at, *up = ups + at;
    const float4 *in = (const float4 *)(x + (size_t)(blockIdx.y / used) * blocks * 32);
    int to_gate = (uintptr_t)(gate + (lane >> 2) * 34 + 2) & 7, to_up = (uintptr_t)(up + (lane >> 2) * 34 + 2) & 7;
    float sums[2][ROWS] = {};
    for (int start = lane; start < groups; start += 32 * AHEAD) {
        float4 a[AHEAD], b[AHEAD];
        Q80Run runs[2][ROWS][AHEAD];
        #pragma unroll
        for (int u = 0; u < AHEAD; u++) if (start + 32 * u < groups) {
            int g = start + 32 * u;
            a[u] = in[2 * g]; b[u] = in[2 * g + 1];
            #pragma unroll
            for (int k = 0; k < ROWS; k++) if (k < many) { runs[0][k][u].load(gate + k * size, g); runs[1][k][u].load(up + k * size, g); }
        }
        #pragma unroll
        for (int k = 0; k < ROWS; k++) if (k < many)
            #pragma unroll
            for (int u = 0; u < AHEAD; u++) if (start + 32 * u < groups) {
                sums[0][k] = runs[0][k][u].times(to_gate, a[u], b[u], sums[0][k]);
                sums[1][k] = runs[1][k][u].times(to_up, a[u], b[u], sums[1][k]);
            }
    }
    #pragma unroll
    for (int k = 0; k < ROWS; k++) {
        float one = warp_sum(sums[0][k]), two = warp_sum(sums[1][k]);
        if (lane == 0 && k < many) out[(size_t)blockIdx.y * rows + first + k] = one / (1.0f + expf(-one)) * two;
    }
}
// For one expert.
template <int ROWS, int AHEAD>
__global__ void outer_q80(const uint8_t *__restrict__ downs, const uint32_t *__restrict__ slots, const float *__restrict__ shares, const float *__restrict__ x, float *__restrict__ out, int blocks, int rows, int room, int adds) {
    uint32_t slot = slots[blockIdx.y];
    int first = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * ROWS, lane = threadIdx.x % 32, many = min(rows - first, ROWS), groups = blocks * 4;
    if (many <= 0) return;
    size_t size = (size_t)blocks * 34;
    const uint8_t *own = downs + ((size_t)slot * rows + first) * size;
    const float4 *in = (const float4 *)(x + (size_t)blockIdx.y * blocks * 32);
    int shift = (uintptr_t)(own + (lane >> 2) * 34 + 2) & 7;
    bool there = slot < (uint32_t)room;
    float sums[ROWS] = {}, by = shares[blockIdx.y];
    if (there) for (int start = lane; start < groups; start += 32 * AHEAD) {
        float4 a[AHEAD], b[AHEAD];
        Q80Run runs[ROWS][AHEAD];
        #pragma unroll
        for (int u = 0; u < AHEAD; u++) if (start + 32 * u < groups) {
            int g = start + 32 * u;
            a[u] = in[2 * g]; b[u] = in[2 * g + 1];
            #pragma unroll
            for (int k = 0; k < ROWS; k++) if (k < many) runs[k][u].load(own + k * size, g);
        }
        #pragma unroll
        for (int k = 0; k < ROWS; k++) if (k < many)
            #pragma unroll
            for (int u = 0; u < AHEAD; u++) if (start + 32 * u < groups) sums[k] = runs[k][u].times(shift, a[u], b[u], sums[k]);
    }
    #pragma unroll
    for (int k = 0; k < ROWS; k++) {
        float one = warp_sum(sums[k]);
        if (lane || k >= many) continue;
        float sum = there ? fmaf(one, by, 0.0f) : 0.0f;
        float *to = out + (size_t)blockIdx.y * rows + first + k;
        *to = adds ? *to + sum : sum;
    }
}

// `route` with one warp for up to 32 * EACH experts: a thread keeps its codes in registers and strikes out what was chosen, so that a round takes
// five exchanges and no wait for other warps.
template <int EACH>
__global__ void route_warp(const float *__restrict__ scores, const uint32_t *__restrict__ map, uint32_t *__restrict__ chosen, uint32_t *__restrict__ slots, float *__restrict__ shares, int experts, int used, float *__restrict__ gate) {
    int tid = threadIdx.x;
    const float *own = scores + (size_t)blockIdx.x * experts;
    float v[EACH], best = -INFINITY, shared = 0;
    #pragma unroll
    for (int i = 0; i < EACH; i++) v[i] = tid + 32 * i < experts ? own[tid + 32 * i] : NAN;
    if (gate && tid == 0) shared = own[experts];
    #pragma unroll
    for (int i = 0; i < EACH; i++) if (!isnan(v[i])) best = fmaxf(best, v[i]);
    #pragma unroll
    for (int far = 16; far; far >>= 1) best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, far));
    uint64_t codes[EACH];
    #pragma unroll
    for (int i = 0; i < EACH; i++) {
        int e = tid + 32 * i;
        float w = isnan(v[i]) || best == -INFINITY ? 0.0f : expf(v[i] - best);
        codes[i] = e < experts ? (uint64_t)__float_as_uint(w) << 32 | (uint32_t)(experts - e) : 0;
    }
    float first = 0, total = 0;
    uint32_t mine_is = 0;
    for (int u = 0; u < used; u++) {
        uint64_t mine = 0;
        #pragma unroll
        for (int i = 0; i < EACH; i++) mine = codes[i] > mine ? codes[i] : mine;
        #pragma unroll
        for (int far = 16; far; far >>= 1) {
            uint64_t other = __shfl_xor_sync(0xffffffffu, (unsigned long long)mine, far);
            mine = other > mine ? other : mine;
        }
        #pragma unroll
        for (int i = 0; i < EACH; i++) if (codes[i] == mine) codes[i] = 0;
        float w = __uint_as_float((uint32_t)(mine >> 32));
        total += w;
        if (tid == u) { first = w; mine_is = experts - (uint32_t)mine; }
    }
    if (tid < used) {
        size_t at = (size_t)blockIdx.x * used + tid;
        chosen[at] = mine_is;
        slots[at] = map[mine_is];
        shares[at] = total > 0.0f ? first / total : 1.0f / (float)used;
    }
    if (gate && tid == 0) *gate = 1.0f / (1.0f + expf(-shared));
}

// `read_streams` for up to EACH numbers a thread and 4 streams, with all loads at once, and the sums kept in registers.
template <int EACH>
__global__ void read_streams_ahead(const float *__restrict__ streams_of, const float *__restrict__ shares, const float *__restrict__ weights, float *__restrict__ out, int hidden, float epsilon) {
    __shared__ float share[16];
    const float *from = streams_of + (size_t)blockIdx.x * 4 * hidden;
    float *to = out + (size_t)blockIdx.x * hidden, squares = 0, v[EACH][4], w[EACH], by[4], sums[EACH];
    #pragma unroll
    for (int s = 0; s < 4; s++) by[s] = shares[s];
    #pragma unroll
    for (int u = 0; u < EACH; u++) {
        int i = threadIdx.x + u * blockDim.x;
        if (i < hidden) {
            #pragma unroll
            for (int s = 0; s < 4; s++) v[u][s] = from[s * hidden + i];
            w[u] = weights[i];
        }
    }
    #pragma unroll
    for (int u = 0; u < EACH; u++) if (threadIdx.x + u * blockDim.x < hidden) {
        float sum = 0;
        #pragma unroll
        for (int s = 0; s < 4; s++) sum = fmaf(v[u][s], by[s], sum);
        sums[u] = sum;
        squares = fmaf(sum, sum, squares);
    }
    float scale = 1.0f / sqrtf(block_sum(squares, share) / hidden + epsilon);
    #pragma unroll
    for (int u = 0; u < EACH; u++) {
        int i = threadIdx.x + u * blockDim.x;
        if (i < hidden) to[i] = sums[u] * scale * w[u];
    }
}

int main(int argc, char **argv) {
    int card = argc > 1 ? atoi(argv[1]) : 0;
    T(cudaSetDevice(card));
    // Weights that rotate, so that no call finds its own in the cache.
    const size_t room = (size_t)256 << 20; const int most = 32;
    std::vector<uint8_t> bytes(room); uint64_t seed = 88172645463325252ull;
    auto next = [&] { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return seed; };
    for (size_t i = 0; i < room; i += 8) { uint64_t v = next(); memcpy(&bytes[i], &v, 8); }
    for (size_t i = 0; i + 34 <= room; i += 34) bytes[i + 1] = (bytes[i + 1] & 0x83) | 0x1c;
    std::vector<float> x(65536 * 8); for (size_t i = 0; i < x.size(); i++) x[i] = sinf(i * 0.7f) * (i % 5 ? 1 : 3);
    std::vector<uint32_t> map(1024); for (int i = 0; i < 1024; i++) map[i] = i % 3 ? i * 7 : NOWHERE;
    uint8_t *w; float *in, *out, *by, *floats; uint32_t *where, *slots, *chosen;
    T(cudaMalloc(&w, room)); T(cudaMalloc(&in, 4 * x.size())); T(cudaMalloc(&out, 4 << 20)); T(cudaMalloc(&by, 4096)); T(cudaMalloc(&where, 4096)); T(cudaMalloc(&slots, 4096)); T(cudaMalloc(&chosen, 4096)); T(cudaMalloc(&floats, room));
    T(cudaMemcpy(w, bytes.data(), room, cudaMemcpyHostToDevice)); T(cudaMemcpy(in, x.data(), 4 * x.size(), cudaMemcpyHostToDevice)); T(cudaMemcpy(where, map.data(), 4096, cudaMemcpyHostToDevice));
    { std::vector<float> f(room / 4); for (float &v : f) v = (float)(int32_t)next() / 2147483648.0f; T(cudaMemcpy(floats, f.data(), room, cudaMemcpyHostToDevice)); }
    float some[16]; for (int i = 0; i < 16; i++) some[i] = 0.3f + 0.05f * i;
    T(cudaMemcpy(by, some, 64, cudaMemcpyHostToDevice));
    std::vector<uint32_t> zeros(1024); for (int i = 0; i < 1024; i++) zeros[i] = i; T(cudaMemcpy(slots, zeros.data(), 4096, cudaMemcpyHostToDevice));
    std::vector<uint8_t> want, got; double before = 0;
    auto time = [&](const char *way, bool keep, std::vector<std::pair<void *, size_t>> results, auto run) {
        std::vector<double> times; size_t other = 0, total = 0;
        for (int k = 0; k < 10; k++) { T(cudaDeviceSynchronize()); double t = now(); for (int r = 0; r < 200; r++) run(r % most); T(cudaDeviceSynchronize()); if (k) times.push_back((now() - t) / 200 * 1e6); }
        std::sort(times.begin(), times.end());
        got.clear();
        for (int s = 0; s < most; s++) {
            for (auto &r : results) T(cudaMemset(r.first, 0, r.second));
            run(s); T(cudaGetLastError());
            for (auto &r : results) { size_t at = got.size(); got.resize(at + r.second); T(cudaMemcpy(got.data() + at, r.first, r.second, cudaMemcpyDeviceToHost)); }
        }
        if (keep) { want = got; before = times[4]; }
        for (size_t i = 0; i < got.size(); i += 4) { other += memcmp(&got[i], &want[i], 4) != 0; total++; }
        printf("card %d %-28s %5.1f us (%.1f to %.1f), %+5.1f%%, %zu of %zu other bits\n", card, way, times[4], times[0], times[8], 100 * (times[4] / before - 1), other, total);
    };
    // The router's product.
    for (int rows : {257, 512}) {
        int columns = rows == 257 ? 2048 : 4096; size_t one = (size_t)rows * columns * 4;
        auto at = [&](int s) { return (const uint8_t *)floats + s % (room / one) * one; };
        printf("%d x %d floats\n", rows, columns);
        time("floats now", true, {{out, 4 * (size_t)rows}}, [&](int s) { multiply_now<F32, 1, true><<<rows, 256>>>(at(s), columns / 8, rows, in, out, 1); });
        time("floats, 16 bytes a load", false, {{out, 4 * (size_t)rows}}, [&](int s) { multiply_now<F32Fours, 1, true><<<rows, 256>>>(at(s), columns / 8, rows, in, out, 1); });
    }
    // The shared expert, 512 inner values of 2,048, and an odd number of rows.
    for (int rows : {512, 509}) {
        size_t one = (size_t)rows * 64 * 34; one = (one + 255) / 256 * 256;
        auto up = [&](int s) { return w + s * 34 * 128 * 512; };
        std::vector<std::pair<void *, size_t>> r = {{out, 4 * (size_t)rows}};
        time("shared inner now", true, r, [&](int s) { inner<Q80><<<dim3((rows + 7) / 8, 1), 256>>>(up(s), up(s) + one, slots, in + s * 16, out, 64, rows, 1, 1); });
#define IN(ROWS, AHEAD, WARPS) time("inner " #ROWS " rows, " #AHEAD " ahead, " #WARPS "w", false, r, [&](int s) { inner_q80<ROWS, AHEAD><<<dim3((rows + ROWS * WARPS - 1) / (ROWS * WARPS), 1), WARPS * 32>>>(up(s), up(s) + one, slots, in + s * 16, out, 64, rows, 1, 1); });
        IN(1, 1, 8) IN(1, 1, 4) IN(1, 2, 4) IN(1, 2, 2) IN(1, 4, 4) IN(2, 1, 4) IN(2, 2, 4) IN(2, 2, 2) IN(4, 1, 2)
        int wide = rows == 512 ? 2048 : 2045;
        r = {{out, 4 * (size_t)wide}};
        time("shared outer now", true, r, [&](int s) { outer<Q80><<<dim3(wide, 1), 32>>>(up(s), slots, by, in + s * 16, out, 16, wide, 1, 1, 1); });
#define OUT(ROWS, AHEAD, WARPS) time("outer " #ROWS " rows, " #AHEAD " ahead, " #WARPS "w", false, r, [&](int s) { outer_q80<ROWS, AHEAD><<<dim3((wide + ROWS * WARPS - 1) / (ROWS * WARPS), 1), WARPS * 32>>>(up(s), slots, by, in + s * 16, out, 16, wide, 1, 1); });
        OUT(1, 1, 4) OUT(1, 2, 4) OUT(2, 1, 4) OUT(2, 2, 4) OUT(4, 1, 4) OUT(4, 2, 4) OUT(8, 1, 4) OUT(4, 1, 2)
    }
    // The choice of experts: lists with ties, infinities and values that aren't numbers too.
    {
        std::vector<float> f(most * 1024); for (float &v : f) v = (float)(int32_t)next() / 1e9f;
        for (int s = 0; s < most; s++) for (int i = 0; i < 1024; i++) {
            float &v = f[s * 1024 + i];
            if (s % 4 == 1) v = roundf(v);
            if (s % 4 == 2 && i % 7 == 0) v = NAN;
            if (s % 4 == 3) v = i % 5 == 0 ? INFINITY : i % 5 == 1 ? -INFINITY : v;
            if (s == 5) v = NAN;
            if (s == 9) v = -INFINITY;
            if (s == 13) v = 1;
        }
        float *lists; T(cudaMalloc(&lists, 4 * f.size())); T(cudaMemcpy(lists, f.data(), 4 * f.size(), cudaMemcpyHostToDevice));
        std::vector<std::pair<void *, size_t>> r = {{chosen, 32}, {out, 32}, {out + 64, 32}, {out + 128, 4}};
        for (int experts : {256, 250}) {
            time("route now", true, r, [&](int s) { route<<<1, 256>>>(lists + s * 1024, where, chosen, (uint32_t *)out, out + 64, experts, 8, out + 128); });
            time("route, one warp", false, r, [&](int s) { route_warp<8><<<1, 32>>>(lists + s * 1024, where, chosen, (uint32_t *)out, out + 64, experts, 8, out + 128); });
        }
    }
    // What a sublayer of NemoChonk reads.
    for (int hidden : {4096, 4000}) {
        std::vector<std::pair<void *, size_t>> r = {{out, 4 * (size_t)hidden}};
        time("read_streams now", true, r, [&](int s) { read_streams<<<1, 512>>>(floats + s * 65536, by, floats + s * 65536 + 40000, out, 4, hidden, 1e-6f); });
        time("read_streams, 8 ahead", false, r, [&](int s) { read_streams_ahead<8><<<1, 512>>>(floats + s * 65536, by, floats + s * 65536 + 40000, out, hidden, 1e-6f); });
    }
}
