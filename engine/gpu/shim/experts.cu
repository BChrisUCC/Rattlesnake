// The mixture of experts. Experts lie in slots, and a map says which slot an expert has, if any.
#include <type_traits>
#include "pairs.h"
#include "readers.h"
#include "parts.h"
#define NOWHERE 0xffffffffu

// The best `used` experts of each token, the best first, and the lower number if two are equal. Their shares add up to 1.
__global__ void route(const float *scores, const uint32_t *map, uint32_t *chosen, uint32_t *slots, float *shares, int experts, int used, float *gate) {
    __shared__ float share[8], cached[512];
    __shared__ uint64_t top[8];
    int tid = threadIdx.x, warp = tid / 32;
    const float *own = scores + (size_t)blockIdx.x * experts;
    float best = -INFINITY;
    for (int e = tid; e < experts; e += 256) {
        float v = own[e];
        if (!isnan(v)) best = fmaxf(best, v);
    }
    for (int far = 16; far; far >>= 1) best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, far));
    if (tid % 32 == 0) share[warp] = best;
    __syncthreads();
    for (int w = 0; w < 8; w++) best = fmaxf(best, share[w]);
    const bool use_cache = experts <= 512;
    if (use_cache) {
        for (int e = tid; e < experts; e += 256) {
            float v = own[e];
            cached[e] = isnan(v) ? 0.0f : (best == -INFINITY ? 0.0f : (best == INFINITY ? (v == INFINITY ? 1.0f : 0.0f) : expf(v - best)));
        }
        __syncthreads();
    }
    uint64_t last = ~0ull;
    float first = 0, total = 0;
    uint32_t *to = chosen + (size_t)blockIdx.x * used;
    // The softmax's sum cancels out, since the shares are divided by the total of those used.
    for (int u = 0; u < used; u++) {
        uint64_t mine = 0;
        for (int e = tid; e < experts; e += 256) {
            float w;
            if (use_cache) {
                w = cached[e];
            } else {
                float v = own[e];
                w = isnan(v) ? 0.0f : (best == -INFINITY ? 0.0f : (best == INFINITY ? (v == INFINITY ? 1.0f : 0.0f) : expf(v - best)));
            }
            uint64_t code = (uint64_t)__float_as_uint(w) << 32 | (uint32_t)(experts - e);
            if (code < last && code > mine) mine = code;
        }
        for (int far = 16; far; far >>= 1) {
            uint64_t other = __shfl_xor_sync(0xffffffffu, (unsigned long long)mine, far);
            if (other > mine) mine = other;
        }
        __syncthreads();
        if (tid % 32 == 0) top[warp] = mine;
        __syncthreads();
        for (int w = 0; w < 8; w++) if (top[w] > mine) mine = top[w];
        last = mine;
        total += __uint_as_float((uint32_t)(mine >> 32));
        if (tid == u) {
            first = __uint_as_float((uint32_t)(mine >> 32));
            uint32_t expert = experts - (uint32_t)mine;
            to[u] = expert;
            slots[(size_t)blockIdx.x * used + u] = map[expert];
        }
    }
    // For one token, the shared expert's score may come after those of the others. This is `gate_share`.
    if (gate && tid == 0) *gate = 1.0f / (1.0f + expf(-own[experts]));
    if (tid < used) shares[(size_t)blockIdx.x * used + tid] = total > 0.0f ? first / total : 1.0f / (float)used;
}

// `route` with one warp for up to 32 * EACH experts: a thread keeps its codes in registers and strikes out what was chosen, so that
// a round takes five exchanges and no wait for other warps. `used` is at most 32. Same bits.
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

// A row of one matrix, times a vector. For a warp.
template <typename Format> __device__ __forceinline__ float row_times(const uint8_t *row, int blocks, int columns, const float *x) {
    float sum = 0;
    for (int g = threadIdx.x % 32; g < columns / 8; g += 32) {
        float w[8];
        Format::unpack(row, blocks, g, w);
        float4 a = ((const float4 *)x)[2 * g], b = ((const float4 *)x)[2 * g + 1];
        sum = fmaf(w[3], a.w, fmaf(w[2], a.z, fmaf(w[1], a.y, fmaf(w[0], a.x, sum))));
        sum = fmaf(w[7], b.w, fmaf(w[6], b.z, fmaf(w[5], b.y, fmaf(w[4], b.x, sum))));
    }
    for (int far = 16; far; far >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, far);
    return sum;
}

// Inner values of one expert: each of 8 warps has a row of the gate and the same row of `up`, so that it loads the input once
// for both, and the warps share it in the cache.
template <typename Format>
__global__ void inner(const uint8_t *gates, const uint8_t *ups, const uint32_t *slots, const float *x, float *out, int blocks, int rows, int used, int room) {
    uint32_t slot = slots[blockIdx.y];
    int row = blockIdx.x * 8 + threadIdx.x / 32;
    if (slot >= (uint32_t)room || row >= rows) return;
    int columns = blocks * Format::len;
    size_t at = ((size_t)slot * rows + row) * blocks * Format::size;
    const float4 *in = (const float4 *)(x + (size_t)(blockIdx.y / used) * columns);
    float gate = 0, up = 0;
    for (int g = threadIdx.x % 32; g < columns / 8; g += 32) {
        float v[8], w[8];
        Format::unpack(gates + at, blocks, g, v);
        Format::unpack(ups + at, blocks, g, w);
        float4 a = in[2 * g], b = in[2 * g + 1];
        gate = fmaf(v[3], a.w, fmaf(v[2], a.z, fmaf(v[1], a.y, fmaf(v[0], a.x, gate))));
        gate = fmaf(v[7], b.w, fmaf(v[6], b.z, fmaf(v[5], b.y, fmaf(v[4], b.x, gate))));
        up = fmaf(w[3], a.w, fmaf(w[2], a.z, fmaf(w[1], a.y, fmaf(w[0], a.x, up))));
        up = fmaf(w[7], b.w, fmaf(w[6], b.z, fmaf(w[5], b.y, fmaf(w[4], b.x, up))));
    }
    for (int far = 16; far; far >>= 1) {
        gate += __shfl_xor_sync(0xffffffffu, gate, far);
        up += __shfl_xor_sync(0xffffffffu, up, far);
    }
    if (threadIdx.x % 32 == 0) out[(size_t)blockIdx.y * rows + row] = gate / (1.0f + expf(-gate)) * up;
}

// The same for experts without a gate.
template <typename Format>
__global__ void inner_square(const uint8_t *ups, const uint32_t *slots, const float *x, float *out, int blocks, int rows, int used, int room) {
    uint32_t slot = slots[blockIdx.y];
    int row = blockIdx.x * 8 + threadIdx.x / 32;
    if (slot >= (uint32_t)room || row >= rows) return;
    int columns = blocks * Format::len;
    float up = row_times<Format>(ups + ((size_t)slot * rows + row) * blocks * Format::size, blocks, columns, x + (size_t)(blockIdx.y / used) * columns);
    if (threadIdx.x % 32 == 0) out[(size_t)blockIdx.y * rows + row] = clamp_squared(up);
}

// One number of a token's result: each warp has an expert.
template <typename Format>
__global__ void outer(const uint8_t *downs, const uint32_t *slots, const float *shares, const float *x, float *out, int blocks, int rows, int used, int room, int adds) {
    __shared__ float share[8];
    int columns = blocks * Format::len, warp = threadIdx.x / 32, warps = blockDim.x / 32;
    float sum = 0;
    for (int u = warp; u < used; u += warps) {
        size_t at = (size_t)blockIdx.y * used + u;
        uint32_t slot = slots[at];
        if (slot < (uint32_t)room) {
            float own = row_times<Format>(downs + ((size_t)slot * rows + blockIdx.x) * blocks * Format::size, blocks, columns, x + at * columns);
            sum = fmaf(own, shares[at], sum);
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
        if (mine && threadIdx.x % 16 == 0 && first + k < rows) out[(size_t)blockIdx.y * rows + first + k] = GATED ? one / (1.0f + expf(-one)) * two : clamp_squared(two);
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

// `inner_pairs` with a `Reader`, and with the same bits: all loads of a step come first. A row starts at a multiple of 16 or 8 bytes, as `can_read` checks.
template <typename Format, bool GATED, int ROWS>
__global__ void inner_first(const uint8_t *__restrict__ gates, const uint8_t *__restrict__ ups, const uint32_t *__restrict__ slots, const float *__restrict__ x, float *__restrict__ out, int blocks, int rows, int used, int room) {
    typedef Reader<Format> R;
    uint32_t slot = slots[blockIdx.y];
    int first = (blockIdx.x * (blockDim.x / 16) + threadIdx.x / 16) * ROWS, v = run_of<R::PAIR>(threadIdx.x % 16), many = min(rows - first, ROWS);
    if (slot >= (uint32_t)room || many <= 0) return;
    int columns = blocks * Format::len;
    size_t size = (size_t)blocks * Format::size, at = ((size_t)slot * rows + first) * size;
    const uint8_t *gate = gates + at, *up = ups + at;
    const float4 *in = (const float4 *)(x + (size_t)(blockIdx.y / used) * columns) + 2 * v;
    R reader(v);
    float sums[2][ROWS][2] = {};
    for (int left = columns / 8; left > 0; left -= 32, gate += R::STEP, up += R::STEP, in += 64) {
        float4 a = in[0], b = in[1], c = in[2 * R::PAIR], d = in[2 * R::PAIR + 1];
        typename R::Raw raw[2][ROWS];
        #pragma unroll
        for (int k = 0; k < ROWS; k++) if (k < many) {
            if (GATED) raw[0][k] = reader.load(gate + k * size);
            raw[1][k] = reader.load(up + k * size);
        }
        #pragma unroll
        for (int k = 0; k < ROWS; k++) if (k < many)
            #pragma unroll
            for (int m = !GATED; m < 2; m++) {
                float low[8], high[8];
                reader.unpack(raw[m][k], (m ? up : gate) + k * size, low, high);
                sums[m][k][0] = eight(low, a, b, sums[m][k][0]);
                sums[m][k][1] = eight(high, c, d, sums[m][k][1]);
            }
    }
    #pragma unroll
    for (int k = 0; k < ROWS; k++) {
        float one = GATED ? pair_sum<R::PAIR>(sums[0][k][0], sums[0][k][1]) : 0, two = pair_sum<R::PAIR>(sums[1][k][0], sums[1][k][1]);
        if (threadIdx.x % 16 == 0 && k < many) out[(size_t)blockIdx.y * rows + first + k] = GATED ? one / (1.0f + expf(-one)) * two : clamp_squared(two);
    }
}

// `outer_pairs` likewise, but with a warp for each of up to 16 experts, so that none has to take turns. The results are added in the same order.
template <typename Format, int ROWS>
__global__ void outer_first(const uint8_t *__restrict__ downs, const uint32_t *__restrict__ slots, const float *__restrict__ shares, const float *__restrict__ x, float *__restrict__ out, int blocks, int rows, int used, int room, int adds) {
    typedef Reader<Format> R;
    __shared__ float share[16][2 * ROWS], parts[16];
    __shared__ bool there[16];
    int columns = blocks * Format::len, n = threadIdx.x / 32, half = threadIdx.x / 16 % 2, first = (blockIdx.x * 2 + half) * ROWS, many = min(rows - first, ROWS);
    int v = run_of<R::PAIR>(threadIdx.x % 16);
    size_t size = (size_t)blocks * Format::size, at = (size_t)blockIdx.y * used + n;
    uint32_t slot = slots[at];
    float by = shares[at], own[ROWS][2] = {};
    if (slot < (uint32_t)room && many > 0) {
        const uint8_t *row = downs + ((size_t)slot * rows + first) * size;
        const float4 *in = (const float4 *)(x + at * columns) + 2 * v;
        R reader(v);
        for (int left = columns / 8; left > 0; left -= 32, row += R::STEP, in += 64) {
            float4 a = in[0], b = in[1], c = in[2 * R::PAIR], d = in[2 * R::PAIR + 1];
            typename R::Raw raw[ROWS];
            #pragma unroll
            for (int k = 0; k < ROWS; k++) if (k < many) raw[k] = reader.load(row + k * size);
            #pragma unroll
            for (int k = 0; k < ROWS; k++) if (k < many) {
                float low[8], high[8];
                reader.unpack(raw[k], row + k * size, low, high);
                own[k][0] = eight(low, a, b, own[k][0]);
                own[k][1] = eight(high, c, d, own[k][1]);
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < ROWS; k++) {
        float all = pair_sum<R::PAIR>(own[k][0], own[k][1]);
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

// The shared expert in Q8_0, for one token, with the bits of `inner` and `outer`: a thread loads AHEAD parts before it computes, and takes
// 8 bytes at a time. A row with a multiple of 4 blocks is a multiple of 8 bytes, so the bytes of all its parts are shifted alike. Any other
// count of blocks would break that. Measured with tools/probe/lastprobe.cu (2026-12-22).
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
template <int ROWS, int AHEAD>
__global__ void outer_q80(const uint8_t *__restrict__ downs, const uint32_t *__restrict__ slots, const float *__restrict__ shares, const float *__restrict__ x, float *__restrict__ out, int blocks, int rows, int room, int adds) {
    uint32_t slot = slots[blockIdx.y];
    int first = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * ROWS, lane = threadIdx.x % 32, many = min(rows - first, ROWS), groups = blocks * 4;
    if (many <= 0) return;
    size_t size = (size_t)blocks * 34;
    bool there = slot < (uint32_t)room;
    const uint8_t *own = there ? downs + ((size_t)slot * rows + first) * size : nullptr;
    const float4 *in = (const float4 *)(x + (size_t)blockIdx.y * blocks * 32);
    int shift = there ? ((uintptr_t)(own + (lane >> 2) * 34 + 2) & 7) : 0;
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

__global__ void gate_share(const float *scores, float *shares, int n) {
    int i = blockIdx.x * 32 + threadIdx.x;
    if (i < n) shares[i] = 1.0f / (1.0f + expf(-scores[i]));
}

// Whether `Pairs` can read a matrix: its runs come in fours of 8 times 8, and its bytes start where 16 can be loaded at once.
template <typename Format> bool can_pair(const uint8_t *at, const Packed *it) {
    return Pairs<Format>::PAIR && it->blocks * it->block_len % 256 == 0 && (uintptr_t)at % 16 == 0;
}

template <typename Format> bool can_read(const uint8_t *at, const Packed *it) {
    return Reader<Format>::PAIR && it->blocks * it->block_len % 256 == 0 && (uintptr_t)at % 16 == 0;
}

// All ways give the same bits.
template <typename Format, bool GATED>
void start_inner(const Allocation *weights, const Packed *gates, const Packed *ups, uint32_t room, const Allocation *slots, const Allocation *x,
                 const Allocation *out, uint32_t n, uint32_t used) {
    const uint8_t *gate = place<uint8_t>(weights, gates->at), *up = place<uint8_t>(weights, ups->at);
    if constexpr (Reader<Format>::PAIR != 0) {
        if (can_read<Format>(gate, gates) && can_read<Format>(up, ups)) {
#define START_FIRST(ROWS) inner_first<Format, GATED, ROWS><<<dim3((ups->rows + 8 * ROWS - 1) / (8 * ROWS), n * used), 128>>>(gate, up, U(slots), F(x), F(out), ups->blocks, ups->rows, used, room)
            if (!has_tensor(weights->device)) START_FIRST(2);
            else if (std::is_same_v<Format, MXFP4>) START_FIRST(4);
            else START_FIRST(1);
#undef START_FIRST
            return;
        }
    }
    // On the 3060 Ti (sm_86) this was no faster than `inner`.
    if constexpr (std::is_same_v<Format, Q80> && GATED) {
        if (n <= 8 && used == 1 && ups->blocks % 4 == 0 && gates->blocks == ups->blocks && !has_tensor(weights->device)) {
            inner_q80<1, 2><<<dim3((ups->rows + 1) / 2, n), 64>>>(gate, up, U(slots), F(x), F(out), ups->blocks, ups->rows, used, room);
            return;
        }
    }
    if constexpr (Pairs<Format>::PAIR != 0) {
        constexpr int ROWS = Rows<Format>::INNER, IN_ALL = 8 * ROWS;
        if (can_pair<Format>(gate, gates) && can_pair<Format>(up, ups)) {
            inner_pairs<Format, GATED, ROWS><<<dim3((ups->rows + IN_ALL - 1) / IN_ALL, n * used), 128>>>(gate, up, U(slots), F(x), F(out), ups->blocks, ups->rows, used, room);
            return;
        }
    }
    dim3 grid((ups->rows + 7) / 8, n * used);
    if constexpr (GATED) inner<Format><<<grid, 256>>>(gate, up, U(slots), F(x), F(out), ups->blocks, ups->rows, used, room);
    else inner_square<Format><<<grid, 256>>>(up, U(slots), F(x), F(out), ups->blocks, ups->rows, used, room);
}

template <typename Format>
void start_outer(const Allocation *weights, const Packed *downs, uint32_t room, const Allocation *slots, const Allocation *shares, const Allocation *x,
                 const Allocation *out, uint32_t n, uint32_t used, uint32_t adds) {
    const uint8_t *down = place<uint8_t>(weights, downs->at);
    static const char *fix_spills = getenv("RATTLE_FIX_SPILLS");
    const bool more_outer = !(fix_spills && *fix_spills == '0');
    if constexpr (std::is_same_v<Format, MXFP4> || std::is_same_v<Format, Q45K<false>> || std::is_same_v<Format, Q45K<true>>) {
        if ((std::is_same_v<Format, MXFP4> || more_outer) && used > 1 && used <= 16 && can_read<Format>(down, downs)) {
            outer_first<Format, 4><<<dim3((downs->rows + 7) / 8, n), used * 32>>>(down, U(slots), F(shares), F(x), F(out), downs->blocks, downs->rows, used, room, adds);
            return;
        }
    }
    if constexpr (std::is_same_v<Format, Q80>) {
        if (n <= 8 && used == 1 && downs->blocks % 4 == 0) {
            outer_q80<2, 1><<<dim3((downs->rows + 7) / 8, n), 128>>>(down, U(slots), F(shares), F(x), F(out), downs->blocks, downs->rows, room, adds);
            return;
        }
    }
    if constexpr (Pairs<Format>::PAIR != 0) {
        constexpr int ROWS = Rows<Format>::OUTER;
        if (used > 1 && can_pair<Format>(down, downs)) {
            outer_pairs<Format, ROWS><<<dim3((downs->rows + 2 * ROWS - 1) / (2 * ROWS), n), 256>>>(down, U(slots), F(shares), F(x), F(out), downs->blocks, downs->rows, used, room, adds);
            return;
        }
    }
    outer<Format><<<dim3(downs->rows, n), used == 1 ? 32 : 256>>>(down, U(slots), F(shares), F(x), F(out), downs->blocks, downs->rows, used, room, adds);
}

// Turned MXFP4 version of `outer_first<MXFP4, 4>` (exact same warp/reduction order and bits, zero `turn_back`).
// Because `rows % 64 == 0` and `first` is a multiple of 4, all 4 rows of a half-warp lie in 4 contiguous bytes (one aligned `uint32_t` load per column!).
template <int ROWS>
__global__ void outer_first_mxfp4_turned(const uint8_t *__restrict__ downs, const uint32_t *__restrict__ slots, const float *__restrict__ shares, const float *__restrict__ x, float *__restrict__ out, int blocks, int rows, int used, int room, int adds) {
    __shared__ float share[16][2 * ROWS], parts[16];
    __shared__ bool there[16];
    int columns = blocks * 32, n = threadIdx.x / 32, half = threadIdx.x / 16 % 2, first = (blockIdx.x * 2 + half) * ROWS;
    int v = run_of<2>(threadIdx.x % 16);
    int half_rows = rows >> 1;
    int rb = ((first >> 5) << 4) + (first & 15);
    int sh = (first & 16) >> 2;
    size_t mat_size = (size_t)rows * blocks * 17, at = (size_t)blockIdx.y * used + n;
    uint32_t slot = slots[at];
    float by = shares[at], own[ROWS][2] = {};
    if (slot < (uint32_t)room && first < rows) {
        const uint8_t *mat = downs + (size_t)slot * mat_size;
        const float4 *in = (const float4 *)(x + at * columns) + 2 * v;
        int col_base = (v & 1) * 8;
        int blk = v >> 2;
        const size_t step = (size_t)8 * rows * 17;
        const uint8_t *grp = mat + (size_t)blk * rows * 17;
        for (int left = columns / 8; left > 0; left -= 32, grp += step, in += 64) {
            float4 a = in[0], b = in[1], c = in[4], d = in[5];
            uint32_t sc4 = *(const uint32_t *)(grp + first);
            const uint8_t *cl = grp + rows + col_base * half_rows + rb;
            const uint8_t *ch = cl + 16 * half_rows;
            uint32_t l0 = (*(const uint32_t *)(cl + 0 * half_rows) >> sh) & 0x0f0f0f0fu;
            uint32_t l1 = (*(const uint32_t *)(cl + 1 * half_rows) >> sh) & 0x0f0f0f0fu;
            uint32_t l2 = (*(const uint32_t *)(cl + 2 * half_rows) >> sh) & 0x0f0f0f0fu;
            uint32_t l3 = (*(const uint32_t *)(cl + 3 * half_rows) >> sh) & 0x0f0f0f0fu;
            uint32_t l4 = (*(const uint32_t *)(cl + 4 * half_rows) >> sh) & 0x0f0f0f0fu;
            uint32_t l5 = (*(const uint32_t *)(cl + 5 * half_rows) >> sh) & 0x0f0f0f0fu;
            uint32_t l6 = (*(const uint32_t *)(cl + 6 * half_rows) >> sh) & 0x0f0f0f0fu;
            uint32_t l7 = (*(const uint32_t *)(cl + 7 * half_rows) >> sh) & 0x0f0f0f0fu;
            uint32_t h0 = (*(const uint32_t *)(ch + 0 * half_rows) >> sh) & 0x0f0f0f0fu;
            uint32_t h1 = (*(const uint32_t *)(ch + 1 * half_rows) >> sh) & 0x0f0f0f0fu;
            uint32_t h2 = (*(const uint32_t *)(ch + 2 * half_rows) >> sh) & 0x0f0f0f0fu;
            uint32_t h3 = (*(const uint32_t *)(ch + 3 * half_rows) >> sh) & 0x0f0f0f0fu;
            uint32_t h4 = (*(const uint32_t *)(ch + 4 * half_rows) >> sh) & 0x0f0f0f0fu;
            uint32_t h5 = (*(const uint32_t *)(ch + 5 * half_rows) >> sh) & 0x0f0f0f0fu;
            uint32_t h6 = (*(const uint32_t *)(ch + 6 * half_rows) >> sh) & 0x0f0f0f0fu;
            uint32_t h7 = (*(const uint32_t *)(ch + 7 * half_rows) >> sh) & 0x0f0f0f0fu;
            #pragma unroll
            for (int k = 0; k < ROWS; k++) {
                int sh8 = 8 * k;
                uint32_t e = (sc4 >> sh8) & 255u;
                float scale = __uint_as_float((e + 4u) << 23), less = -1.5f * scale;
                uint32_t s_lo0 = ((l0 >> sh8) & 15u) | (((l1 >> sh8) & 15u) << 4) | (((l2 >> sh8) & 15u) << 8) | (((l3 >> sh8) & 15u) << 12);
                uint32_t s_lo1 = ((l4 >> sh8) & 15u) | (((l5 >> sh8) & 15u) << 4) | (((l6 >> sh8) & 15u) << 8) | (((l7 >> sh8) & 15u) << 12);
                uint32_t s_hi0 = ((h0 >> sh8) & 15u) | (((h1 >> sh8) & 15u) << 4) | (((h2 >> sh8) & 15u) << 8) | (((h3 >> sh8) & 15u) << 12);
                uint32_t s_hi1 = ((h4 >> sh8) & 15u) | (((h5 >> sh8) & 15u) << 4) | (((h6 >> sh8) & 15u) << 8) | (((h7 >> sh8) & 15u) << 12);
                float low[8], high[8];
                uint32_t lp0 = prmt(0xccc8c4c0u, 0xf0e0d8d0u, s_lo0) & prmt(0xb4b8bcc0u, 0x90a0a8b0u, s_lo0 ^ 0x8888u);
                uint32_t lp1 = prmt(0xccc8c4c0u, 0xf0e0d8d0u, s_lo1) & prmt(0xb4b8bcc0u, 0x90a0a8b0u, s_lo1 ^ 0x8888u);
                uint32_t hp0 = prmt(0xccc8c4c0u, 0xf0e0d8d0u, s_hi0) & prmt(0xb4b8bcc0u, 0x90a0a8b0u, s_hi0 ^ 0x8888u);
                uint32_t hp1 = prmt(0xccc8c4c0u, 0xf0e0d8d0u, s_hi1) & prmt(0xb4b8bcc0u, 0x90a0a8b0u, s_hi1 ^ 0x8888u);
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    low[j]      = fmaf(scale, placed(lp0, j), less);
                    low[4 + j]  = fmaf(scale, placed(lp1, j), less);
                    high[j]     = fmaf(scale, placed(hp0, j), less);
                    high[4 + j] = fmaf(scale, placed(hp1, j), less);
                }
                own[k][0] = eight(low, a, b, own[k][0]);
                own[k][1] = eight(high, c, d, own[k][1]);
            }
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

extern "C" {

uint32_t shim_route(const Allocation *scores, const Allocation *map, const Allocation *chosen, const Allocation *slots, const Allocation *shares,
                    uint32_t n, uint32_t experts, uint32_t used) {
    if (used > 256 || used > experts) return cudaErrorInvalidValue;
    START(scores)
    if (experts <= 256 && used <= 32) route_warp<8><<<n, 32>>>(F(scores), U(map), U(chosen), U(slots), F(shares), experts, used, nullptr);
    else route<<<n, 256>>>(F(scores), U(map), U(chosen), U(slots), F(shares), experts, used, nullptr);
    return cudaGetLastError();
}

// For one token whose scores end with the shared expert's. `gate` gets its share.
uint32_t shim_route_gate(const Allocation *scores, const Allocation *map, const Allocation *chosen, const Allocation *slots, const Allocation *shares,
                         const Allocation *gate, uint32_t experts, uint32_t used) {
    if (used > 256 || used > experts) return cudaErrorInvalidValue;
    START(scores)
    if (experts <= 256 && used <= 32) route_warp<8><<<1, 32>>>(F(scores), U(map), U(chosen), U(slots), F(shares), experts, used, F(gate));
    else route<<<1, 256>>>(F(scores), U(map), U(chosen), U(slots), F(shares), experts, used, F(gate));
    return cudaGetLastError();
}

// The shared expert's share: a sigmoid.
uint32_t shim_gate_share(const Allocation *scores, const Allocation *shares, uint32_t n) {
    START(scores)
    gate_share<<<(n + 31) / 32, 32>>>(F(scores), F(shares), n);
    return cudaGetLastError();
}

// `gates` and `ups` have the same shape and format, and lie in one allocation. Each has `room` experts, one after another.
uint32_t shim_inner(const Allocation *weights, const Packed *gates, const Packed *ups, uint32_t room, const Allocation *slots,
                    const Allocation *x, const Allocation *out, uint32_t n, uint32_t used) {
    if (gates->format != ups->format || gates->block_len != ups->block_len || gates->block_size != ups->block_size || gates->blocks != ups->blocks || gates->rows != ups->rows) return cudaErrorInvalidValue;
    START(weights)
#define RUN(Format) (start_inner<Format, true>(weights, gates, ups, room, slots, x, out, n, used), cudaGetLastError())
    FOR_FORMAT(gates->format, gates->block_len, gates->block_size, RUN)
#undef RUN
}

uint32_t shim_inner_square(const Allocation *weights, const Packed *ups, uint32_t room, const Allocation *slots, const Allocation *x,
                           const Allocation *out, uint32_t n, uint32_t used) {
    START(weights)
#define RUN(Format) (start_inner<Format, false>(weights, ups, ups, room, slots, x, out, n, used), cudaGetLastError())
    FOR_FORMAT(ups->format, ups->block_len, ups->block_size, RUN)
#undef RUN
}

uint32_t shim_outer(const Allocation *weights, const Packed *downs, uint32_t room, const Allocation *slots, const Allocation *shares,
                    const Allocation *x, const Allocation *out, uint32_t n, uint32_t used, uint32_t adds) {
    START(weights)
#define RUN(Format) (start_outer<Format>(weights, downs, room, slots, shares, x, out, n, used, adds), cudaGetLastError())
    FOR_FORMAT(downs->format, downs->block_len, downs->block_size, RUN)
#undef RUN
}

uint32_t shim_outer_turned(const Allocation *weights, const Packed *downs, uint32_t room, const Allocation *slots, const Allocation *shares,
                           const Allocation *x, const Allocation *out, uint32_t n, uint32_t used, uint32_t adds) {
    if (downs->format != 39 || downs->block_len != 32 || downs->block_size != 17 || !downs->blocks || downs->blocks % 16 || downs->rows % 64) return cudaErrorInvalidValue;
    if (used <= 1 || used > 16) return cudaErrorInvalidValue;
    START(weights)
    outer_first_mxfp4_turned<4><<<dim3((downs->rows + 7) / 8, n), used * 32>>>(
        place<uint8_t>(weights, downs->at), U(slots), F(shares), F(x), F(out), downs->blocks, downs->rows, used, room, adds);
    return cudaGetLastError();
}

}
