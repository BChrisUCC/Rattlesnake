// The mixture of experts. Experts lie in slots, and a map says which slot an expert has, if any.
#include <type_traits>
#include "pairs.h"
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
            cached[e] = isnan(v) ? 0.0f : (best == -INFINITY ? 0.0f : expf(v - best));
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
                w = isnan(v) ? 0.0f : (best == -INFINITY ? 0.0f : expf(v - best));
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
__device__ __forceinline__ void unpack_mx(uint2 q, uint32_t e, float *low, float *high) {
    float by = __uint_as_float((e + 4) << 23), less = -1.5f * by;
    #pragma unroll
    for (int w = 0; w < 2; w++) {
        uint32_t word = w ? q.y : q.x, other = word ^ 0x88888888u;
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            uint32_t four = prmt(0xccc8c4c0u, 0xf0e0d8d0u, h ? word >> 16 : word) & prmt(0xb4b8bcc0u, 0x90a0a8b0u, h ? other >> 16 : other);
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                (i & 1 ? high : low)[4 * w + 2 * h + i / 2] = fmaf(by, __uint_as_float(prmt(four, 0x3fu, 0x4055u | i << 8)), less);
            }
        }
    }
}

// `inner_pairs` for MXFP4 without a gate, with the same bits for scales up to 2^123: 30% fewer instructions a weight, which were what
// it waited for. Rows have to start at multiples of 8 bytes, as `can_pair` checks.
template <int ROWS>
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
            unpack_mx(spot.load(own), e, low, high);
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

// `outer_pairs` for MXFP4, likewise, with a warp for each of up to 16 experts, so that none takes turns. The results are added in the order of `outer_pairs`.
template <int ROWS>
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
            unpack_mx(spot.load(row + k * size), e, low, high);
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

__global__ void gate_share(const float *scores, float *shares, int n) {
    int i = blockIdx.x * 32 + threadIdx.x;
    if (i < n) shares[i] = 1.0f / (1.0f + expf(-scores[i]));
}

// Whether `Pairs` can read a matrix: its runs come in fours of 8 times 8, and its bytes start where 16 can be loaded at once.
template <typename Format> bool can_pair(const uint8_t *at, const Packed *it) {
    return Pairs<Format>::PAIR && it->blocks * it->block_len % 256 == 0 && (uintptr_t)at % 16 == 0;
}

// Both ways give the same bits.
template <typename Format, bool GATED>
void start_inner(const Allocation *weights, const Packed *gates, const Packed *ups, uint32_t room, const Allocation *slots, const Allocation *x,
                 const Allocation *out, uint32_t n, uint32_t used) {
    const uint8_t *gate = place<uint8_t>(weights, gates->at), *up = place<uint8_t>(weights, ups->at);
    if constexpr (Pairs<Format>::PAIR != 0) {
        constexpr int ROWS = Rows<Format>::INNER, IN_ALL = 8 * ROWS;
        if (can_pair<Format>(gate, gates) && can_pair<Format>(up, ups)) {
            if constexpr (std::is_same_v<Format, MXFP4> && !GATED) inner_mx<2><<<dim3((ups->rows + 15) / 16, n * used), 128>>>(up, U(slots), F(x), F(out), ups->blocks, ups->rows, used, room);
            else inner_pairs<Format, GATED, ROWS><<<dim3((ups->rows + IN_ALL - 1) / IN_ALL, n * used), 128>>>(gate, up, U(slots), F(x), F(out), ups->blocks, ups->rows, used, room);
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
    if constexpr (Pairs<Format>::PAIR != 0) {
        constexpr int ROWS = Rows<Format>::OUTER;
        if (used > 1 && can_pair<Format>(down, downs)) {
            if constexpr (std::is_same_v<Format, MXFP4>) if (used <= 16) {
                outer_mx<4><<<dim3((downs->rows + 7) / 8, n), used * 32>>>(down, U(slots), F(shares), F(x), F(out), downs->blocks, downs->rows, used, room, adds);
                return;
            }
            outer_pairs<Format, ROWS><<<dim3((downs->rows + 2 * ROWS - 1) / (2 * ROWS), n), 256>>>(down, U(slots), F(shares), F(x), F(out), downs->blocks, downs->rows, used, room, adds);
            return;
        }
    }
    outer<Format><<<dim3(downs->rows, n), used == 1 ? 32 : 256>>>(down, U(slots), F(shares), F(x), F(out), downs->blocks, downs->rows, used, room, adds);
}

extern "C" {

uint32_t shim_route(const Allocation *scores, const Allocation *map, const Allocation *chosen, const Allocation *slots, const Allocation *shares,
                    uint32_t n, uint32_t experts, uint32_t used) {
    if (used > 256 || used > experts) return cudaErrorInvalidValue;
    START(scores)
    route<<<n, 256>>>(F(scores), U(map), U(chosen), U(slots), F(shares), experts, used, nullptr);
    return cudaGetLastError();
}

// For one token whose scores end with the shared expert's. `gate` gets its share.
uint32_t shim_route_gate(const Allocation *scores, const Allocation *map, const Allocation *chosen, const Allocation *slots, const Allocation *shares,
                         const Allocation *gate, uint32_t experts, uint32_t used) {
    if (used > 256 || used > experts) return cudaErrorInvalidValue;
    START(scores)
    route<<<1, 256>>>(F(scores), U(map), U(chosen), U(slots), F(shares), experts, used, F(gate));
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
    if (gates->format != ups->format) return cudaErrorInvalidValue;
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

}
