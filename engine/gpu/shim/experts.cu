// The mixture of experts. Experts lie in slots, and a map says which slot an expert has, if any.
#include "formats.h"
#include "parts.h"
#define NOWHERE 0xffffffffu

// The best `used` experts of each token, the best first, and the lower number if two are equal. Their shares add up to 1.
__global__ void route(const float *scores, const uint32_t *map, uint32_t *chosen, uint32_t *slots, float *shares, int experts, int used) {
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

__global__ void gate_share(const float *scores, float *shares, int n) {
    int i = blockIdx.x * 32 + threadIdx.x;
    if (i < n) shares[i] = 1.0f / (1.0f + expf(-scores[i]));
}

extern "C" {

uint32_t shim_route(const Allocation *scores, const Allocation *map, const Allocation *chosen, const Allocation *slots, const Allocation *shares,
                    uint32_t n, uint32_t experts, uint32_t used) {
    if (used > 256 || used > experts) return cudaErrorInvalidValue;
    START(scores)
    route<<<n, 256>>>(F(scores), U(map), U(chosen), U(slots), F(shares), experts, used);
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
#define RUN(Format)                                                                                            \
    (inner<Format><<<dim3((gates->rows + 7) / 8, n * used), 256>>>(place<uint8_t>(weights, gates->at), place<uint8_t>(weights, ups->at), U(slots), \
         F(x), F(out), gates->blocks, gates->rows, used, room), cudaGetLastError())
    FOR_FORMAT(gates->format, gates->block_len, gates->block_size, RUN)
#undef RUN
}

uint32_t shim_inner_square(const Allocation *weights, const Packed *ups, uint32_t room, const Allocation *slots, const Allocation *x,
                           const Allocation *out, uint32_t n, uint32_t used) {
    START(weights)
#define RUN(Format)                                                                                            \
    (inner_square<Format><<<dim3((ups->rows + 7) / 8, n * used), 256>>>(place<uint8_t>(weights, ups->at), U(slots), F(x), F(out), ups->blocks, \
         ups->rows, used, room), cudaGetLastError())
    FOR_FORMAT(ups->format, ups->block_len, ups->block_size, RUN)
#undef RUN
}

uint32_t shim_outer(const Allocation *weights, const Packed *downs, uint32_t room, const Allocation *slots, const Allocation *shares,
                    const Allocation *x, const Allocation *out, uint32_t n, uint32_t used, uint32_t adds) {
    START(weights)
#define RUN(Format)                                                                                            \
    (outer<Format><<<dim3(downs->rows, n), used == 1 ? 32 : 256>>>(place<uint8_t>(weights, downs->at), U(slots), F(shares), \
         F(x), F(out), downs->blocks, downs->rows, used, room, adds), cudaGetLastError())
    FOR_FORMAT(downs->format, downs->block_len, downs->block_size, RUN)
#undef RUN
}

}
