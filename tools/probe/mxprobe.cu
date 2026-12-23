// Times NemoChonk's experts (MXFP4, 10 for a token) with cheaper unpacking on each card, and compares the bits with the engine's kernels.
// Every call takes other experts. nvcc with the flags in engine/gpu/BUILD.bazel, and -Iengine/gpu/shim. Run: mxprobe CARD [absent]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "experts.cu"
#define T(x) if (int e = (x)) { printf("line %d: %d\n", __LINE__, e); exit(1); }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Where one thread's bytes of a row lie. The place in 8 bytes is the same for each row and each step, if a row's bytes are a multiple of 8.
struct Spot {
    size_t at;      // of the first 8 bytes, from the row's start
    int more;       // to the second 8 bytes, 0 if all are in the first
    int shift;
    bool late;
    __device__ __forceinline__ Spot(const uint8_t *row, int v) {
        const uint8_t *p = row + (v >> 2) * 17 + 1 + (v & 1) * 8;
        int off = (uintptr_t)p & 7;
        at = p - row - off;
        more = off ? 8 : 0;
        shift = 8 * (off & 3);
        late = off & 4;
    }
    __device__ __forceinline__ uint2 load(const uint8_t *row) const {
        uint2 a = *(const uint2 *)(row + at), b = *(const uint2 *)(row + at + more);
        uint32_t x = late ? a.y : a.x, y = late ? b.x : a.y, z = late ? b.y : b.x;
        return make_uint2(__funnelshift_r(x, y, shift), __funnelshift_r(y, z, shift));
    }
};

// PTX's `prmt`, which `__byte_perm` only gives without the selectors' highest bits: with that bit, a byte becomes its own highest bit, 8 times.
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// Four weights at once from a table: byte i becomes bits 16 to 23 of the float 1.5 + weight / 16. `prmt` gives 0xff for a selector with its
// highest bit, so each of the two tables leaves the other's weights alone. The scale is 2^(e - 127), and 16 times it is a float for e <= 250.
template <bool PLACE> __device__ __forceinline__ void unpack_mx(uint2 q, uint32_t e, float *low, float *high) {
    float by = __uint_as_float((e + 4) << 23), less = -1.5f * by;
    #pragma unroll
    for (int w = 0; w < 2; w++) {
        uint32_t word = w ? q.y : q.x, other = word ^ 0x88888888u;
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            uint32_t four = prmt(0xccc8c4c0u, 0xf0e0d8d0u, h ? word >> 16 : word) & prmt(0xb4b8bcc0u, 0x90a0a8b0u, h ? other >> 16 : other);
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                uint32_t bits;
                if (PLACE) bits = __byte_perm(four, 0x3fu, 0x4055u | i << 8);
                else bits = ((i < 2 ? four << (16 - 8 * i) : four >> (8 * i - 16)) & 0x00ff0000u) | 0x3f000000u;
                (i & 1 ? high : low)[4 * w + 2 * h + i / 2] = fmaf(by, __uint_as_float(bits), less);
            }
        }
    }
}

template <int ROWS, int WAY>
__global__ void inner_mx(const uint8_t *__restrict__ ups, const uint32_t *__restrict__ slots, const float *__restrict__ x, float *__restrict__ out, int blocks, int rows, int used, int room) {
    uint32_t slot = slots[blockIdx.y];
    int first = (blockIdx.x * (blockDim.x / 16) + threadIdx.x / 16) * ROWS, v = run_of<2>(threadIdx.x % 16);
    int columns = blocks * 32;
    bool mine = slot < (uint32_t)room && first < rows;
    size_t size = (size_t)blocks * 17;
    const uint8_t *row = ups + ((size_t)slot * rows + first) * size;
    const float4 *in = (const float4 *)(x + (size_t)(blockIdx.y / used) * columns) + 2 * v;
    float up[ROWS][2] = {};
    Spot spot(row, v);
    int block = (v >> 2) * 17;
    if (mine) for (int left = columns / 8; left > 0; left -= 32, row += 136, in += 64) {
        float4 a = in[0], b = in[1], c = in[4], d = in[5];
        #pragma unroll
        for (int k = 0; k < ROWS; k++) if (first + k < rows) {
            const uint8_t *own = row + k * size;
            float low[8], high[8];
            uint32_t e = own[block];
            unpack_mx<WAY == 1>(spot.load(own), e, low, high);
            up[k][0] = eight(low, a, b, up[k][0]);
            up[k][1] = eight(high, c, d, up[k][1]);
        }
    }
    #pragma unroll
    for (int k = 0; k < ROWS; k++) {
        float two = pair_sum<2>(up[k][0], up[k][1]);
        if (mine && threadIdx.x % 16 == 0 && first + k < rows) out[(size_t)blockIdx.y * rows + first + k] = clamp_squared(two);
    }
}

// A warp for each of up to 16 experts, so that none takes turns. The results are added in the order of `outer_pairs`.
template <int ROWS, int WAY>
__global__ void outer_mx(const uint8_t *__restrict__ downs, const uint32_t *__restrict__ slots, const float *__restrict__ shares, const float *__restrict__ x, float *__restrict__ out, int blocks, int rows, int used, int room, int adds) {
    __shared__ float share[16][2 * ROWS], parts[16];
    __shared__ bool there[16];
    int columns = blocks * 32, n = threadIdx.x / 32, half = threadIdx.x / 16 % 2, first = (blockIdx.x * 2 + half) * ROWS;
    int v = run_of<2>(threadIdx.x % 16);
    size_t size = (size_t)blocks * 17, at = (size_t)blockIdx.y * used + n;
    uint32_t slot = slots[at];
    float by = shares[at], own[ROWS][2] = {};
    const uint8_t *row = downs + ((size_t)slot * rows + first) * size;
    const float4 *in = (const float4 *)(x + at * columns) + 2 * v;
    Spot spot(row, v);
    int block = (v >> 2) * 17;
    if (slot < (uint32_t)room && first < rows) for (int left = columns / 8; left > 0; left -= 32, row += 136, in += 64) {
        float4 a = in[0], b = in[1], c = in[4], d = in[5];
        #pragma unroll
        for (int k = 0; k < ROWS; k++) if (first + k < rows) {
            float low[8], high[8];
            uint32_t e = row[k * size + block];
            unpack_mx<WAY == 1>(spot.load(row + k * size), e, low, high);
            own[k][0] = eight(low, a, b, own[k][0]);
            own[k][1] = eight(high, c, d, own[k][1]);
        }
    }
    #pragma unroll
    for (int k = 0; k < ROWS; k++) {
        float all = pair_sum<2>(own[k][0], own[k][1]);
        if (threadIdx.x % 16 == 0) share[n][half * ROWS + k] = all;
    }
    if (threadIdx.x % 32 == 0) { parts[n] = by; there[n] = slot < (uint32_t)room; }
    __syncthreads();
    int k = threadIdx.x;
    first = blockIdx.x * 2 * ROWS;
    if (k < 2 * ROWS && first + k < rows) {
        float all = 0;
        for (int w = 0; w < 8; w++) {
            float sum = 0;
            for (int m = w; m < used; m += 8) if (there[m]) sum = fmaf(share[m][k], parts[m], sum);
            all = w ? all + sum : sum;
        }
        size_t to = (size_t)blockIdx.y * rows + first + k;
        out[to] = adds ? out[to] + all : all;
    }
}

int main(int argc, char **argv) {
    int card = argc > 1 ? atoi(argv[1]) : 0;
    T(cudaSetDevice(card));
    typedef MXFP4 F;
    const int hidden = 768, inside = 4096, used = 10, count = 64, sets = 6, wide = hidden / 32, narrow = inside / 32;
    size_t one = (size_t)inside * wide * 17, two = (size_t)hidden * narrow * 17;
    std::vector<uint8_t> bytes((one + two) * count);
    uint64_t seed = 88172645463325252ull;
    for (size_t i = 0; i + 8 <= bytes.size(); i += 8) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; memcpy(&bytes[i], &seed, 8); }
    for (size_t i = 0; i < bytes.size() / 17; i++) bytes[17 * i] = i % 97 ? 112 + bytes[17 * i] % 16 : bytes[17 * i] % 129;
    std::vector<float> x(hidden), shares(used), want, got; std::vector<uint32_t> slots(used * sets);
    for (int i = 0; i < hidden; i++) x[i] = sinf(i * 0.7f);
    for (int u = 0; u < used; u++) shares[u] = 0.1f + 0.01f * u;
    for (int u = 0; u < used * sets; u++) slots[u] = argc > 2 && u % 3 == 0 ? 0xffffffffu : (u * 7 + 3) % count;
    uint8_t *w; float *in, *mid, *out, *by; uint32_t *at;
    T(cudaMalloc(&w, bytes.size())); T(cudaMalloc(&in, 4 * hidden)); T(cudaMalloc(&mid, 4 * used * inside)); T(cudaMalloc(&out, 4 * hidden)); T(cudaMalloc(&by, 4 * used)); T(cudaMalloc(&at, 4 * used * sets));
    T(cudaMemset(mid, 0, 4 * used * inside));
    T(cudaMemcpy(w, bytes.data(), bytes.size(), cudaMemcpyHostToDevice)); T(cudaMemcpy(in, x.data(), 4 * hidden, cudaMemcpyHostToDevice));
    T(cudaMemcpy(by, shares.data(), 4 * used, cudaMemcpyHostToDevice)); T(cudaMemcpy(at, slots.data(), 4 * used * sets, cudaMemcpyHostToDevice));
    const uint8_t *u = w, *down = w + one * count;
    double before = 0;
    auto time = [&](const char *way, double mb, float *result, size_t many, bool keep, auto run) {
        std::vector<double> times;
        for (int k = 0; k < 8; k++) { T(cudaDeviceSynchronize()); double t = now(); for (int r = 0; r < 200; r++) run(at + r % sets * used); T(cudaDeviceSynchronize()); if (k) times.push_back((now() - t) / 200 * 1e6); }
        std::sort(times.begin(), times.end());
        size_t other = 0; double sum = 0;
        for (int s = 0; s < sets; s++) {
            run(at + s * used); T(cudaGetLastError()); got.resize(many * sets); T(cudaMemcpy(got.data() + s * many, result, 4 * many, cudaMemcpyDeviceToHost));
        }
        if (keep) { want = got; before = times[3]; }
        for (size_t i = 0; i < got.size(); i++) { other += memcmp(&got[i], &want[i], 4) != 0; sum += fabsf(got[i]); }
        printf("card %d %-26s %6.1f us (%.1f to %.1f), %4.0f GB/s, %+5.1f%%, %zu of %zu other, mean %.3g\n", card, way, times[3], times[0], times[6], mb / times[3] * 1e3, 100 * (times[3] / before - 1), other, got.size(), sum / got.size());
    };
    double mb = one * used / 1e6;
#define IN(ROWS, WAY, WARPS) time("inner " #ROWS " rows, way " #WAY ", " #WARPS "w", mb, mid, used * inside, false, [&](uint32_t *s) { inner_mx<ROWS, WAY><<<dim3((inside + 2 * ROWS * WARPS - 1) / (2 * ROWS * WARPS), used), WARPS * 32>>>(u, s, in, mid, wide, inside, used, count); });
#define OUT(ROWS, WAY) time("outer " #ROWS " rows, way " #WAY, mb, out, hidden, false, [&](uint32_t *s) { outer_mx<ROWS, WAY><<<dim3((hidden + 2 * ROWS - 1) / (2 * ROWS), 1), used * 32>>>(down, s, by, mid, out, narrow, hidden, used, count, 0); });
    time("inner now", mb, mid, used * inside, true, [&](uint32_t *s) { inner_pairs<F, false, 2><<<dim3(inside / 16, used), 128>>>(u, u, s, in, mid, wide, inside, used, count); });
    IN(1, 0, 4) IN(2, 0, 4) IN(4, 0, 4) IN(1, 1, 4) IN(2, 1, 4) IN(4, 1, 4) IN(2, 1, 8)
    inner_pairs<F, false, 2><<<dim3(inside / 16, used), 128>>>(u, u, at, in, mid, wide, inside, used, count);
    time("outer now", mb, out, hidden, true, [&](uint32_t *s) { outer_pairs<F, 1><<<dim3(hidden / 2, 1), 256>>>(down, s, by, mid, out, narrow, hidden, used, count, 0); });
    OUT(1, 0) OUT(2, 0) OUT(4, 0) OUT(1, 1) OUT(2, 1) OUT(4, 1)
}
