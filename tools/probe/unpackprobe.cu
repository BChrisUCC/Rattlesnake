// Times ways to unpack and compute a single token's experts on each card, and compares their bits with the engine's kernels.
// Every call takes other experts, as in the engine. nvcc with the flags in engine/gpu/BUILD.bazel, and -Iengine/gpu/shim. Run: unpackprobe CARD [FORMAT [absent]]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "experts.cu"
#define T(x) if (int e = (x)) { printf("line %d: %d\n", __LINE__, e); exit(1); }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Without conversions: BITS bits of `word` from `at` on become the top of a float's mantissa, which is then 1 + q / 2^BITS. A fused multiply-add
// with by = scale * 2^BITS gives by * (1 + q / 2^BITS) - by * (1 + zero / 2^BITS) = scale * (q - zero), rounded once, so it has the same bits.
template <int BITS> __device__ __forceinline__ float placed(uint32_t word, int at) {
    int left = 23 - BITS - at;
    uint32_t moved = left >= 0 ? word << (left & 31) : word >> (-left & 31);
    return __uint_as_float((moved & (((1u << BITS) - 1) << (23 - BITS))) | 0x3f800000u);
}
template <typename Format> struct Bits { static constexpr int PAIR = 0; };
template <bool FIVE> struct Bits<Q45K<FIVE>> {
    static constexpr int PAIR = 4, BITS = FIVE ? 5 : 4;
    __device__ __forceinline__ static void unpack(const uint8_t *row, int start, int v, float *low, float *high) {
        const uint8_t *block = row + (start >> 5) * Q45K<FIVE>::size;
        int part = v >> 3, i = v & 3;
        uint4 head = *(const uint4 *)block;
        uint2 q = *(const uint2 *)(block + (FIVE ? 48 : 16) + part * 32 + i * 8), top = {};
        if (FIVE) top = *(const uint2 *)(block + 16 + i * 8);
        uint32_t scales, mins, by = 16 * (part & 1), a = head.y >> by, b = head.z >> by, c = head.w >> by;
        if (part < 2) { scales = a & 0x3f3f; mins = b & 0x3f3f; }
        else { scales = (c & 0x0f0f) | ((a >> 2) & 0x3030); mins = ((c >> 4) & 0x0f0f) | ((b >> 2) & 0x3030); }
        float scale = half_of(head.x), min = half_of(head.x >> 16);
        float s0 = scale * (float)byte_of(scales, 0) * (1 << BITS), s1 = scale * (float)byte_of(scales, 1) * (1 << BITS);
        float m0 = min * (float)byte_of(mins, 0), m1 = min * (float)byte_of(mins, 1);
        #pragma unroll
        for (int w = 0; w < 2; w++) {
            uint32_t word = w ? q.y : q.x, tops = (w ? top.y : top.x) >> (2 * part), l = word, h = word >> 4;
            if (FIVE) { l = (word & 0x0f0f0f0f) | ((tops << 4) & 0x10101010); h = (h & 0x0f0f0f0f) | ((tops << 3) & 0x10101010); }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                low[4 * w + j] = fmaf(s0, placed<BITS>(l, 8 * j), -s0) - m0;
                high[4 * w + j] = fmaf(s1, FIVE ? placed<BITS>(h, 8 * j) : placed<BITS>(word, 8 * j + 4), -s1) - m1;
            }
        }
    }
};
template <> struct Bits<Q6K> {
    static constexpr int PAIR = 8;
    __device__ __forceinline__ static void unpack(const uint8_t *row, int start, int v, float *low, float *high) {
        const uint8_t *block = row + (start >> 5) * Q6K::size;
        int part = v >> 4, run = (v >> 2) & 1, i = v & 3;
        uint2 q = two_words(block + part * 64 + run * 32 + i * 8), top = two_words(block + 128 + part * 32 + i * 8);
        float scale = half_at(block + 208) * 64.0f, s0 = scale * (int8_t)block[192 + v / 2], s1 = scale * (int8_t)block[192 + v / 2 + 4];
        #pragma unroll
        for (int w = 0; w < 2; w++) {
            uint32_t word = w ? q.y : q.x, tops = (w ? top.y : top.x) >> (2 * run);
            uint32_t l = (word & 0x0f0f0f0f) | ((tops << 4) & 0x30303030), h = ((word >> 4) & 0x0f0f0f0f) | (tops & 0x30303030);
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                low[4 * w + j] = fmaf(s0, placed<6>(l, 8 * j), -1.5f * s0);
                high[4 * w + j] = fmaf(s1, placed<6>(h, 8 * j), -1.5f * s1);
            }
        }
    }
};

// `inner_pairs` and `outer_pairs` with another way to unpack, and AHEAD parts of a row at once.
template <typename Format, typename P, bool GATED, int ROWS, int AHEAD>
__global__ void inner_ahead(const uint8_t *__restrict__ gates, const uint8_t *__restrict__ ups, const uint32_t *__restrict__ slots, const float *__restrict__ x, float *__restrict__ out, int blocks, int rows, int used, int room) {
    uint32_t slot = slots[blockIdx.y];
    int first = (blockIdx.x * (blockDim.x / 16) + threadIdx.x / 16) * ROWS, v = run_of<P::PAIR>(threadIdx.x % 16);
    int columns = blocks * Format::len;
    bool mine = slot < (uint32_t)room && first < rows;
    size_t size = (size_t)blocks * Format::size, at = ((size_t)slot * rows + first) * size;
    const float4 *in = (const float4 *)(x + (size_t)(blockIdx.y / used) * columns) + 2 * v;
    float gate[ROWS][2] = {}, up[ROWS][2] = {};
    if (mine) for (int start = 0; start < columns / 8; start += 32 * AHEAD) {
        float4 a[AHEAD], b[AHEAD], c[AHEAD], d[AHEAD];
        float low[ROWS][AHEAD][2][8], high[ROWS][AHEAD][2][8];
        #pragma unroll
        for (int u = 0; u < AHEAD; u++) if (start + 32 * u < columns / 8) {
            int s = start + 32 * u;
            a[u] = in[2 * s]; b[u] = in[2 * s + 1]; c[u] = in[2 * s + 2 * P::PAIR]; d[u] = in[2 * s + 2 * P::PAIR + 1];
            #pragma unroll
            for (int k = 0; k < ROWS; k++) if (first + k < rows) {
                if (GATED) P::unpack(gates + at + k * size, s, v, low[k][u][0], high[k][u][0]);
                P::unpack(ups + at + k * size, s, v, low[k][u][1], high[k][u][1]);
            }
        }
        #pragma unroll
        for (int u = 0; u < AHEAD; u++) if (start + 32 * u < columns / 8)
            #pragma unroll
            for (int k = 0; k < ROWS; k++) if (first + k < rows) {
                if (GATED) { gate[k][0] = eight(low[k][u][0], a[u], b[u], gate[k][0]); gate[k][1] = eight(high[k][u][0], c[u], d[u], gate[k][1]); }
                up[k][0] = eight(low[k][u][1], a[u], b[u], up[k][0]); up[k][1] = eight(high[k][u][1], c[u], d[u], up[k][1]);
            }
    }
    #pragma unroll
    for (int k = 0; k < ROWS; k++) {
        float one = GATED ? pair_sum<P::PAIR>(gate[k][0], gate[k][1]) : 0, two = pair_sum<P::PAIR>(up[k][0], up[k][1]);
        if (mine && threadIdx.x % 16 == 0 && first + k < rows) out[(size_t)blockIdx.y * rows + first + k] = GATED ? one / (1.0f + expf(-one)) * two : clamp_squared(two);
    }
}
template <typename Format, typename P, int ROWS, int AHEAD>
__global__ void outer_ahead(const uint8_t *__restrict__ downs, const uint32_t *__restrict__ slots, const float *__restrict__ shares, const float *__restrict__ x, float *__restrict__ out, int blocks, int rows, int used, int room, int adds) {
    __shared__ float share[8][2 * ROWS];
    int columns = blocks * Format::len, warp = threadIdx.x / 32, warps = blockDim.x / 32, half = threadIdx.x / 16 % 2, first = (blockIdx.x * 2 + half) * ROWS;
    int v = run_of<P::PAIR>(threadIdx.x % 16);
    size_t size = (size_t)blocks * Format::size;
    float sum[ROWS] = {};
    for (int n = warp; n < used; n += warps) {
        size_t at = (size_t)blockIdx.y * used + n;
        uint32_t slot = slots[at];
        if (slot >= (uint32_t)room) continue;
        const uint8_t *row = downs + ((size_t)slot * rows + first) * size;
        const float4 *in = (const float4 *)(x + at * columns) + 2 * v;
        float own[ROWS][2] = {};
        if (first < rows) for (int start = 0; start < columns / 8; start += 32 * AHEAD) {
            float4 a[AHEAD], b[AHEAD], c[AHEAD], d[AHEAD];
            float low[ROWS][AHEAD][8], high[ROWS][AHEAD][8];
            #pragma unroll
            for (int u = 0; u < AHEAD; u++) if (start + 32 * u < columns / 8) {
                int s = start + 32 * u;
                a[u] = in[2 * s]; b[u] = in[2 * s + 1]; c[u] = in[2 * s + 2 * P::PAIR]; d[u] = in[2 * s + 2 * P::PAIR + 1];
                #pragma unroll
                for (int k = 0; k < ROWS; k++) if (first + k < rows) P::unpack(row + k * size, s, v, low[k][u], high[k][u]);
            }
            #pragma unroll
            for (int u = 0; u < AHEAD; u++) if (start + 32 * u < columns / 8)
                #pragma unroll
                for (int k = 0; k < ROWS; k++) if (first + k < rows) { own[k][0] = eight(low[k][u], a[u], b[u], own[k][0]); own[k][1] = eight(high[k][u], c[u], d[u], own[k][1]); }
        }
        float by = shares[at];
        #pragma unroll
        for (int k = 0; k < ROWS; k++) sum[k] = fmaf(pair_sum<P::PAIR>(own[k][0], own[k][1]), by, sum[k]);
    }
    #pragma unroll
    for (int k = 0; k < ROWS; k++) if (threadIdx.x % 16 == 0) share[warp][half * ROWS + k] = sum[k];
    __syncthreads();
    int k = threadIdx.x;
    first = blockIdx.x * 2 * ROWS;
    if (k < 2 * ROWS && first + k < rows) {
        float all = share[0][k];
        for (int w = 1; w < warps; w++) all += share[w][k];
        size_t at = (size_t)blockIdx.y * rows + first + k;
        out[at] = adds ? out[at] + all : all;
    }
}

// As `outer_pairs`, but with a warp for each of up to 16 experts, so that none has to take turns. The results are added in the same order.
template <typename Format, int ROWS, int AHEAD>
__global__ void outer_each(const uint8_t *__restrict__ downs, const uint32_t *__restrict__ slots, const float *__restrict__ shares, const float *__restrict__ x, float *__restrict__ out, int blocks, int rows, int used, int room, int adds) {
    typedef Pairs<Format> P;
    __shared__ float share[16][2 * ROWS], parts[16];
    __shared__ bool there[16];
    int columns = blocks * Format::len, n = threadIdx.x / 32, half = threadIdx.x / 16 % 2, first = (blockIdx.x * 2 + half) * ROWS;
    int v = run_of<P::PAIR>(threadIdx.x % 16);
    size_t size = (size_t)blocks * Format::size, at = (size_t)blockIdx.y * used + n;
    uint32_t slot = slots[at];
    float by = shares[at], own[ROWS][2] = {};
    if (slot < (uint32_t)room && first < rows) {
        const uint8_t *row = downs + ((size_t)slot * rows + first) * size;
        const float4 *in = (const float4 *)(x + at * columns) + 2 * v;
        for (int start = 0; start < columns / 8; start += 32 * AHEAD) {
            float4 a[AHEAD], b[AHEAD], c[AHEAD], d[AHEAD];
            float low[ROWS][AHEAD][8], high[ROWS][AHEAD][8];
            #pragma unroll
            for (int u = 0; u < AHEAD; u++) if (start + 32 * u < columns / 8) {
                int s = start + 32 * u;
                a[u] = in[2 * s]; b[u] = in[2 * s + 1]; c[u] = in[2 * s + 2 * P::PAIR]; d[u] = in[2 * s + 2 * P::PAIR + 1];
                #pragma unroll
                for (int k = 0; k < ROWS; k++) if (first + k < rows) P::unpack(row + k * size, s, v, low[k][u], high[k][u]);
            }
            #pragma unroll
            for (int u = 0; u < AHEAD; u++) if (start + 32 * u < columns / 8)
                #pragma unroll
                for (int k = 0; k < ROWS; k++) if (first + k < rows) { own[k][0] = eight(low[k][u], a[u], b[u], own[k][0]); own[k][1] = eight(high[k][u], c[u], d[u], own[k][1]); }
        }
    }
    #pragma unroll
    for (int k = 0; k < ROWS; k++) {
        float all = pair_sum<P::PAIR>(own[k][0], own[k][1]);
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

static int card;
static bool argc_absent = false;
static const char *only = "";
template <typename Format, bool GATED> void compare(const char *name, int hidden, int inside, int used, int count) {
    if (*only && strcmp(only, name)) return;
    const int sets = 6;
    int wide = hidden / Format::len, narrow = inside / Format::len;
    size_t one = (size_t)inside * wide * Format::size, two = (size_t)hidden * narrow * Format::size;
    std::vector<uint8_t> bytes((2 * one + two) * count);
    uint64_t seed = 88172645463325252ull;
    for (size_t i = 0; i + 8 <= bytes.size(); i += 8) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; uint64_t v = seed & 0xbfbfbfbfbfbfbfbfull; memcpy(&bytes[i], &v, 8); }
    if (Format::size == 17) for (size_t i = 0; i < bytes.size() / 17; i++) bytes[17 * i] = 120 + bytes[17 * i] % 8;
    std::vector<float> x(hidden), shares(used); std::vector<uint32_t> slots(used * sets);
    for (int i = 0; i < hidden; i++) x[i] = sinf(i * 0.7f);
    for (int u = 0; u < used; u++) shares[u] = 0.1f + 0.01f * u;
    for (int u = 0; u < used * sets; u++) slots[u] = (u * 7 + 3) % count;
    if (argc_absent) for (int u = 0; u < used * sets; u += 3) slots[u] = 0xffffffffu;
    uint8_t *w; float *in, *mid, *out, *by; uint32_t *at;
    T(cudaMalloc(&w, bytes.size())); T(cudaMalloc(&in, 4 * hidden)); T(cudaMalloc(&mid, 4 * used * inside)); T(cudaMalloc(&out, 4 * hidden)); T(cudaMalloc(&by, 4 * used)); T(cudaMalloc(&at, 4 * used * sets));
    T(cudaMemcpy(w, bytes.data(), bytes.size(), cudaMemcpyHostToDevice)); T(cudaMemcpy(in, x.data(), 4 * hidden, cudaMemcpyHostToDevice));
    T(cudaMemcpy(by, shares.data(), 4 * used, cudaMemcpyHostToDevice)); T(cudaMemcpy(at, slots.data(), 4 * used * sets, cudaMemcpyHostToDevice));
    const uint8_t *g = w, *u = w + one * count, *down = w + 2 * one * count;
    std::vector<float> want, got;
    double a = (GATED + 1) * one * used / 1e6, b = two * used / 1e6, before = 0;
    printf("%s card %d: inner %.1f MB, outer %.1f MB\n", name, card, a, b);
    auto time = [&](const char *way, double mb, float *result, size_t many, bool keep, auto run) {
        std::vector<double> times;
        for (int k = 0; k < 8; k++) { T(cudaDeviceSynchronize()); double t = now(); for (int r = 0; r < 200; r++) run(at + r % sets * used); T(cudaDeviceSynchronize()); if (k) times.push_back((now() - t) / 200 * 1e6); }
        std::sort(times.begin(), times.end());
        run(at); T(cudaGetLastError()); got.resize(many); T(cudaMemcpy(got.data(), result, 4 * many, cudaMemcpyDeviceToHost));
        if (keep) { want = got; before = times[3]; }
        size_t other = 0; for (size_t i = 0; i < many; i++) other += memcmp(&got[i], &want[i], 4) != 0;
        printf("  %-30s %6.1f us (%.1f to %.1f), %4.0f GB/s, %+5.1f%%, %zu other\n", way, times[3], times[0], times[6], mb / times[3] * 1e3, 100 * (times[3] / before - 1), other);
    };
    constexpr int I = Rows<Format>::INNER, O = Rows<Format>::OUTER;
    typedef Pairs<Format> P;
#define IN(P, ROWS, AHEAD, WARPS) time("inner " #P " " #ROWS " rows " #AHEAD " ahead " #WARPS "w", a, mid, used * inside, false, [&](uint32_t *s) { inner_ahead<Format, P<Format>, GATED, ROWS, AHEAD><<<dim3((inside + 2 * ROWS * WARPS - 1) / (2 * ROWS * WARPS), used), WARPS * 32>>>(g, u, s, in, mid, wide, inside, used, count); });
#define OUT(P, ROWS, AHEAD) time("outer " #P " " #ROWS " rows " #AHEAD " ahead", b, out, hidden, false, [&](uint32_t *s) { outer_ahead<Format, P<Format>, ROWS, AHEAD><<<dim3((hidden + 2 * ROWS - 1) / (2 * ROWS), 1), 256>>>(down, s, by, mid, out, narrow, hidden, used, count, 0); });
    time("inner now", a, mid, used * inside, true, [&](uint32_t *s) { inner_pairs<Format, GATED, I><<<dim3((inside + 8 * I - 1) / (8 * I), used), 128>>>(g, u, s, in, mid, wide, inside, used, count); });
    IN(Pairs, 1, 2, 4) IN(Pairs, 2, 1, 4) IN(Pairs, 2, 2, 4) IN(Pairs, 4, 1, 4)
    if constexpr (Bits<Format>::PAIR != 0) { IN(Bits, 1, 1, 4) IN(Bits, 1, 2, 4) IN(Bits, 2, 1, 4) IN(Bits, 4, 1, 4) }
    time("outer now", b, out, hidden, true, [&](uint32_t *s) { outer_pairs<Format, O><<<dim3((hidden + 2 * O - 1) / (2 * O), 1), 256>>>(down, s, by, mid, out, narrow, hidden, used, count, 0); });
    OUT(Pairs, 1, 2) OUT(Pairs, 2, 2) OUT(Pairs, 4, 1)
    OUT(Pairs, 2, 1)
#define EACH(ROWS, AHEAD) time("outer each " #ROWS " rows " #AHEAD " ahead", b, out, hidden, false, [&](uint32_t *s) { outer_each<Format, ROWS, AHEAD><<<dim3((hidden + 2 * ROWS - 1) / (2 * ROWS), 1), used * 32>>>(down, s, by, mid, out, narrow, hidden, used, count, 0); });
    EACH(1, 1) EACH(1, 2) EACH(2, 1) EACH(2, 2) EACH(4, 1) EACH(4, 2) EACH(8, 1)
    if constexpr (Bits<Format>::PAIR != 0) { OUT(Bits, 1, 2) OUT(Bits, 2, 1) OUT(Bits, 2, 2) OUT(Bits, 4, 1) }
    for (void *p : {(void *)w, (void *)in, (void *)mid, (void *)out, (void *)by, (void *)at}) T(cudaFree(p));
}

int main(int argc, char **argv) {
    card = argc > 1 ? atoi(argv[1]) : 0; only = argc > 2 ? argv[2] : ""; argc_absent = argc > 3;
    T(cudaSetDevice(card));
    compare<Q45K<false>, true>("Q4_K", 2048, 512, 8, 64);
    compare<Q45K<true>, true>("Q5_K", 2048, 512, 8, 64);
    compare<Q6K, true>("Q6_K", 2048, 512, 8, 64);
    compare<IQ4XS, true>("IQ4_XS", 2048, 512, 8, 64);
    compare<MXFP4, false>("MXFP4", 768, 4096, 10, 64);
}
