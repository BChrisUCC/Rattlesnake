// Times ways to compute a single token's experts on each card, and compares their bits with the first way's.
// Compile it with the flags in engine/gpu/BUILD.bazel, and -Iengine/gpu/shim.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>
#include "formats.h"
#include "pairs.h"
#include "parts.h"
#define T(x) if (int e = (x)) { printf("line %d: %d\n", __LINE__, e); exit(1); }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

__device__ __forceinline__ float activated(float gate, float up) { return gate / (1.0f + expf(-gate)) * up; }

// The way before: a warp has one row.
template <typename Format, bool GATED>
__global__ void inner_old(const uint8_t *gates, const uint8_t *ups, const uint32_t *slots, const float *x, float *out, int blocks, int rows, int used, int room) {
    uint32_t slot = slots[blockIdx.y];
    int row = blockIdx.x * 8 + threadIdx.x / 32;
    if (slot >= (uint32_t)room || row >= rows) return;
    int columns = blocks * Format::len;
    size_t at = ((size_t)slot * rows + row) * blocks * Format::size;
    const float4 *in = (const float4 *)(x + (size_t)(blockIdx.y / used) * columns);
    float gate = 0, up = 0;
    for (int g = threadIdx.x % 32; g < columns / 8; g += 32) {
        float v[8], w[8];
        if (GATED) Format::unpack(gates + at, blocks, g, v);
        Format::unpack(ups + at, blocks, g, w);
        float4 a = in[2 * g], b = in[2 * g + 1];
        if (GATED) {
            gate = fmaf(v[3], a.w, fmaf(v[2], a.z, fmaf(v[1], a.y, fmaf(v[0], a.x, gate))));
            gate = fmaf(v[7], b.w, fmaf(v[6], b.z, fmaf(v[5], b.y, fmaf(v[4], b.x, gate))));
        }
        up = fmaf(w[3], a.w, fmaf(w[2], a.z, fmaf(w[1], a.y, fmaf(w[0], a.x, up))));
        up = fmaf(w[7], b.w, fmaf(w[6], b.z, fmaf(w[5], b.y, fmaf(w[4], b.x, up))));
    }
    gate = GATED ? warp_sum(gate) : 0; up = warp_sum(up);
    if (threadIdx.x % 32 == 0) out[(size_t)blockIdx.y * rows + row] = GATED ? activated(gate, up) : clamp_squared(up);
}

template <typename Format>
__global__ void outer_old(const uint8_t *downs, const uint32_t *slots, const float *shares, const float *x, float *out, int blocks, int rows, int used, int room, int adds) {
    __shared__ float share[8];
    int columns = blocks * Format::len, warp = threadIdx.x / 32, warps = blockDim.x / 32;
    float sum = 0;
    for (int u = warp; u < used; u += warps) {
        size_t at = (size_t)blockIdx.y * used + u;
        uint32_t slot = slots[at];
        if (slot < (uint32_t)room) {
            const uint8_t *row = downs + ((size_t)slot * rows + blockIdx.x) * blocks * Format::size;
            const float *own_x = x + at * columns;
            float own = 0;
            for (int g = threadIdx.x % 32; g < columns / 8; g += 32) {
                float w[8];
                Format::unpack(row, blocks, g, w);
                float4 a = ((const float4 *)own_x)[2 * g], b = ((const float4 *)own_x)[2 * g + 1];
                own = fmaf(w[3], a.w, fmaf(w[2], a.z, fmaf(w[1], a.y, fmaf(w[0], a.x, own))));
                own = fmaf(w[7], b.w, fmaf(w[6], b.z, fmaf(w[5], b.y, fmaf(w[4], b.x, own))));
            }
            sum = fmaf(warp_sum(own), shares[at], sum);
        }
    }
    if (threadIdx.x % 32 == 0) share[warp] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < warps; w++) sum += share[w];
        size_t at = (size_t)blockIdx.y * rows + blockIdx.x;
        out[at] = adds ? out[at] + sum : sum;
    }
}

// A warp has ROWS rows, so that it loads the input once for all of them.
template <typename Format, bool GATED, int ROWS>
__global__ void inner_rows(const uint8_t *__restrict__ gates, const uint8_t *__restrict__ ups, const uint32_t *__restrict__ slots, const float *__restrict__ x, float *__restrict__ out, int blocks, int rows, int used, int room) {
    uint32_t slot = slots[blockIdx.y];
    int first = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * ROWS;
    if (slot >= (uint32_t)room || first >= rows) return;
    int columns = blocks * Format::len;
    size_t size = (size_t)blocks * Format::size, at = ((size_t)slot * rows + first) * size;
    const float4 *in = (const float4 *)(x + (size_t)(blockIdx.y / used) * columns);
    float gate[ROWS] = {}, up[ROWS] = {};
    for (int g = threadIdx.x % 32; g < columns / 8; g += 32) {
        float4 a = in[2 * g], b = in[2 * g + 1];
        #pragma unroll
        for (int k = 0; k < ROWS; k++) {
            if (first + k >= rows) continue;
            float w[8];
            if (GATED) {
                Format::unpack(gates + at + k * size, blocks, g, w);
                gate[k] = fmaf(w[3], a.w, fmaf(w[2], a.z, fmaf(w[1], a.y, fmaf(w[0], a.x, gate[k]))));
                gate[k] = fmaf(w[7], b.w, fmaf(w[6], b.z, fmaf(w[5], b.y, fmaf(w[4], b.x, gate[k]))));
            }
            Format::unpack(ups + at + k * size, blocks, g, w);
            up[k] = fmaf(w[3], a.w, fmaf(w[2], a.z, fmaf(w[1], a.y, fmaf(w[0], a.x, up[k]))));
            up[k] = fmaf(w[7], b.w, fmaf(w[6], b.z, fmaf(w[5], b.y, fmaf(w[4], b.x, up[k]))));
        }
    }
    #pragma unroll
    for (int k = 0; k < ROWS; k++) {
        if (first + k >= rows) continue;
        float one = GATED ? warp_sum(gate[k]) : 0, two = warp_sum(up[k]);
        if (threadIdx.x % 32 == 0) out[(size_t)blockIdx.y * rows + first + k] = GATED ? activated(one, two) : clamp_squared(two);
    }
}

// A block has ROWS numbers of the result, and each warp an expert's part of all of them.
template <typename Format, int ROWS>
__global__ void outer_rows(const uint8_t *__restrict__ downs, const uint32_t *__restrict__ slots, const float *__restrict__ shares, const float *__restrict__ x, float *__restrict__ out, int blocks, int rows, int used, int room, int adds) {
    __shared__ float share[8][ROWS];
    int columns = blocks * Format::len, warp = threadIdx.x / 32, warps = blockDim.x / 32, first = blockIdx.x * ROWS;
    size_t size = (size_t)blocks * Format::size;
    float sum[ROWS] = {};
    for (int u = warp; u < used; u += warps) {
        size_t at = (size_t)blockIdx.y * used + u;
        uint32_t slot = slots[at];
        if (slot >= (uint32_t)room) continue;
        const uint8_t *row = downs + ((size_t)slot * rows + first) * size;
        const float4 *in = (const float4 *)(x + at * columns);
        float own[ROWS] = {};
        for (int g = threadIdx.x % 32; g < columns / 8; g += 32) {
            float4 a = in[2 * g], b = in[2 * g + 1];
            #pragma unroll
            for (int k = 0; k < ROWS; k++) {
                if (first + k >= rows) continue;
                float w[8];
                Format::unpack(row + k * size, blocks, g, w);
                own[k] = fmaf(w[3], a.w, fmaf(w[2], a.z, fmaf(w[1], a.y, fmaf(w[0], a.x, own[k]))));
                own[k] = fmaf(w[7], b.w, fmaf(w[6], b.z, fmaf(w[5], b.y, fmaf(w[4], b.x, own[k]))));
            }
        }
        float by = shares[at];
        #pragma unroll
        for (int k = 0; k < ROWS; k++) sum[k] = fmaf(warp_sum(own[k]), by, sum[k]);
    }
    #pragma unroll
    for (int k = 0; k < ROWS; k++) if (threadIdx.x % 32 == 0) share[warp][k] = sum[k];
    __syncthreads();
    int k = threadIdx.x;
    if (k < ROWS && first + k < rows) {
        float all = share[0][k];
        for (int w = 1; w < warps; w++) all += share[w][k];
        size_t at = (size_t)blockIdx.y * rows + first + k;
        out[at] = adds ? out[at] + all : all;
    }
}

// Half a warp has ROWS rows. See pairs.h.
template <typename Format, bool GATED, int ROWS>
__global__ void inner_pairs(const uint8_t *__restrict__ gates, const uint8_t *__restrict__ ups, const uint32_t *__restrict__ slots, const float *__restrict__ x, float *__restrict__ out, int blocks, int rows, int used, int room) {
    typedef Pairs<Format> P;
    uint32_t slot = slots[blockIdx.y];
    int first = (blockIdx.x * (blockDim.x / 16) + threadIdx.x / 16) * ROWS, v = run_of<P::PAIR>(threadIdx.x % 16);
    int columns = blocks * Format::len;
    bool mine = slot < (uint32_t)room && first < rows;
    size_t size = (size_t)blocks * Format::size, at = ((size_t)slot * rows + first) * size;
    const float4 *in = (const float4 *)(x + (size_t)(blockIdx.y / used) * columns) + 2 * v;
    float gate[ROWS][2] = {}, up[ROWS][2] = {};
    if (mine) for (int start = 0; start < columns / 8; start += 32) {
        float4 a = in[2 * start], b = in[2 * start + 1], c = in[2 * start + 2 * P::PAIR], d = in[2 * start + 2 * P::PAIR + 1];
        #pragma unroll
        for (int k = 0; k < ROWS; k++) {
            if (first + k >= rows) continue;
            float low[8], high[8];
            if (GATED) {
                P::unpack(gates + at + k * size, start, v, low, high);
                gate[k][0] = eight(low, a, b, gate[k][0]);
                gate[k][1] = eight(high, c, d, gate[k][1]);
            }
            P::unpack(ups + at + k * size, start, v, low, high);
            up[k][0] = eight(low, a, b, up[k][0]);
            up[k][1] = eight(high, c, d, up[k][1]);
        }
    }
    #pragma unroll
    for (int k = 0; k < ROWS; k++) {
        float one = GATED ? pair_sum<P::PAIR>(gate[k][0], gate[k][1]) : 0, two = pair_sum<P::PAIR>(up[k][0], up[k][1]);
        if (mine && threadIdx.x % 16 == 0 && first + k < rows) out[(size_t)blockIdx.y * rows + first + k] = GATED ? activated(one, two) : clamp_squared(two);
    }
}

// Each warp has an expert, and half of it ROWS numbers of the result.
template <typename Format, int ROWS>
__global__ void outer_pairs(const uint8_t *__restrict__ downs, const uint32_t *__restrict__ slots, const float *__restrict__ shares, const float *__restrict__ x, float *__restrict__ out, int blocks, int rows, int used, int room, int adds) {
    typedef Pairs<Format> P;
    __shared__ float share[8][2 * ROWS];
    int columns = blocks * Format::len, warp = threadIdx.x / 32, warps = blockDim.x / 32, half = threadIdx.x / 16 % 2, first = (blockIdx.x * 2 + half) * ROWS;
    int v = run_of<P::PAIR>(threadIdx.x % 16);
    size_t size = (size_t)blocks * Format::size;
    float sum[ROWS] = {};
    for (int u = warp; u < used; u += warps) {
        size_t at = (size_t)blockIdx.y * used + u;
        uint32_t slot = slots[at];
        if (slot >= (uint32_t)room) continue;
        const uint8_t *row = downs + ((size_t)slot * rows + first) * size;
        const float4 *in = (const float4 *)(x + at * columns) + 2 * v;
        float own[ROWS][2] = {};
        if (first < rows) for (int start = 0; start < columns / 8; start += 32) {
            float4 a = in[2 * start], b = in[2 * start + 1], c = in[2 * start + 2 * P::PAIR], d = in[2 * start + 2 * P::PAIR + 1];
            #pragma unroll
            for (int k = 0; k < ROWS; k++) {
                if (first + k >= rows) continue;
                float low[8], high[8];
                P::unpack(row + k * size, start, v, low, high);
                own[k][0] = eight(low, a, b, own[k][0]);
                own[k][1] = eight(high, c, d, own[k][1]);
            }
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

template <typename Format, bool GATED> void compare(const char *name, int hidden, int inside, int used, int count) {
    int wide = hidden / Format::len, narrow = inside / Format::len;
    size_t one = (size_t)inside * wide * Format::size, two = (size_t)hidden * narrow * Format::size;
    std::vector<uint8_t> bytes((2 * one + two) * count);
    uint64_t seed = 88172645463325252ull;
    for (size_t i = 0; i + 8 <= bytes.size(); i += 8) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; uint64_t v = seed & 0xbfbfbfbfbfbfbfbfull; memcpy(&bytes[i], &v, 8); }
    if (Format::size == 17) for (size_t i = 0; i < bytes.size() / 17; i++) bytes[17 * i] = 120 + bytes[17 * i] % 8;
    std::vector<float> x(hidden), shares(used); std::vector<uint32_t> slots(used);
    for (int i = 0; i < hidden; i++) x[i] = sinf(i * 0.7f); for (int u = 0; u < used; u++) { shares[u] = 0.1f + 0.01f * u; slots[u] = (u * 7 + 3) % count; }
    for (int d = 0; d < 2; d++) {
        T(cudaSetDevice(d));
        uint8_t *w; float *in, *mid, *out, *by; uint32_t *at;
        T(cudaMalloc(&w, bytes.size())); T(cudaMalloc(&in, 4 * hidden)); T(cudaMalloc(&mid, 4 * used * inside)); T(cudaMalloc(&out, 4 * hidden)); T(cudaMalloc(&by, 4 * used)); T(cudaMalloc(&at, 4 * used));
        T(cudaMemcpy(w, bytes.data(), bytes.size(), cudaMemcpyHostToDevice)); T(cudaMemcpy(in, x.data(), 4 * hidden, cudaMemcpyHostToDevice));
        T(cudaMemcpy(by, shares.data(), 4 * used, cudaMemcpyHostToDevice)); T(cudaMemcpy(at, slots.data(), 4 * used, cudaMemcpyHostToDevice));
        const uint8_t *g = w, *u = w + one * count, *down = w + 2 * one * count;
        std::vector<float> first(used * inside), last(hidden), got;
        printf("%s card %d: inner %.1f MB, outer %.1f MB\n", name, d, (GATED + 1) * one * used / 1e6, two * used / 1e6);
        auto time = [&](const char *way, double mb, float *result, std::vector<float> &want, bool keep, auto run) {
            double best = 1e9;
            for (int k = 0; k < 4; k++) { T(cudaDeviceSynchronize()); double t = now(); for (int r = 0; r < 200; r++) run(); T(cudaDeviceSynchronize()); double s = (now() - t) / 200; if (s < best) best = s; }
            T(cudaGetLastError()); got.resize(want.size()); T(cudaMemcpy(got.data(), result, 4 * got.size(), cudaMemcpyDeviceToHost));
            if (keep) want = got;
            size_t other = 0; for (size_t i = 0; i < got.size(); i++) other += memcmp(&got[i], &want[i], 4) != 0;
            printf("  %-26s %6.1f us, %4.0f GB/s, %zu other\n", way, best * 1e6, mb / best / 1e3, other);
        };
        double a = (GATED + 1) * one * used / 1e6, b = two * used / 1e6;
#define INNER(ROWS, WARPS) time("inner " #ROWS " rows " #WARPS " warps", a, mid, first, false, [&] { inner_rows<Format, GATED, ROWS><<<dim3((inside + ROWS * WARPS - 1) / (ROWS * WARPS), used), WARPS * 32>>>(g, u, at, in, mid, wide, inside, used, count); });
#define OUTER(ROWS) time("outer " #ROWS " rows", b, out, last, false, [&] { outer_rows<Format, ROWS><<<dim3((hidden + ROWS - 1) / ROWS, 1), 256>>>(down, at, by, mid, out, narrow, hidden, used, count, 0); });
#define PAIRS(ROWS, WARPS) time("inner pairs " #ROWS " rows " #WARPS " warps", a, mid, first, false, [&] { inner_pairs<Format, GATED, ROWS><<<dim3((inside + 2 * ROWS * WARPS - 1) / (2 * ROWS * WARPS), used), WARPS * 32>>>(g, u, at, in, mid, wide, inside, used, count); });
#define OUTPAIRS(ROWS) time("outer pairs " #ROWS " rows", b, out, last, false, [&] { outer_pairs<Format, ROWS><<<dim3((hidden + 2 * ROWS - 1) / (2 * ROWS), 1), 256>>>(down, at, by, mid, out, narrow, hidden, used, count, 0); });
        time("inner before", a, mid, first, true, [&] { inner_old<Format, GATED><<<dim3((inside + 7) / 8, used), 256>>>(g, u, at, in, mid, wide, inside, used, count); });
        INNER(2, 8)
        PAIRS(1, 4) PAIRS(1, 8) PAIRS(2, 4) PAIRS(2, 8)
        time("outer before", b, out, last, true, [&] { outer_old<Format><<<dim3(hidden, 1), 256>>>(down, at, by, mid, out, narrow, hidden, used, count, 0); });
        OUTER(2) OUTER(4)
        OUTPAIRS(1) OUTPAIRS(2) OUTPAIRS(4)
        for (void *p : {(void *)w, (void *)in, (void *)mid, (void *)out, (void *)by, (void *)at}) T(cudaFree(p));
    }
}

int main(int argc, char **argv) {
    const char *only = argc > 1 ? argv[1] : "";
    if (!*only || !strcmp(only, "Q4_K")) compare<Q45K<false>, true>("Q4_K", 2048, 512, 8, 64);
    if (!*only || !strcmp(only, "IQ4_XS")) compare<IQ4XS, true>("IQ4_XS", 2048, 512, 8, 64);
    if (!*only || !strcmp(only, "Q5_K")) compare<Q45K<true>, true>("Q5_K", 2048, 512, 8, 64);
    if (!*only || !strcmp(only, "Q6_K")) compare<Q6K, true>("Q6_K", 2048, 512, 8, 64);
    if (!*only || !strcmp(only, "MXFP4")) compare<MXFP4, false>("MXFP4", 768, 4096, 10, 64);
}
