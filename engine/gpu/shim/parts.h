#pragma once
// What the kernels of the layers share.
#include "shim.h"
#include <cuda_fp16.h>
#include <math.h>
#include <string.h>

#define LANES 32
__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float warp_sum(float x) {
    for (int far = 16; far; far >>= 1) x += __shfl_xor_sync(0xffffffffu, x, far);
    return x;
}
// The sum over a whole block, for each thread. `share` has a float for each warp.
__device__ __forceinline__ float block_sum(float x, float *share) {
    x = warp_sum(x);
    int warps = blockDim.x / LANES;
    if (warps == 1) return x;
    __syncthreads();
    if (threadIdx.x % LANES == 0) share[threadIdx.x / LANES] = x;
    __syncthreads();
    float sum = 0;
    for (int i = 0; i < warps; i++) sum += share[i];
    return sum;
}

// The square of a number that is first kept between 0 and 16, smoothly: 16 tanh(x / 16).
__device__ __forceinline__ float clamp_squared(float x) {
    float clamped = 16.0f * tanhf(fmaxf(x, 0.0f) * 0.0625f);
    return clamped * clamped;
}

#define START(it)                                                                                              \
    cudaError_t error = cudaSetDevice(it->device);                                                             \
    if (error) return error;
#define F(it) ((float *)(it)->address)
#define U(it) ((uint32_t *)(it)->address)
#define REFUSE_IF(what)                                                                                        \
    if (what) return cudaErrorInvalidValue;

// How the keys and values of earlier tokens are kept: as floats, as half floats, or as 8-bit numbers with a half float for
// each 32, which scales them. A row has its 8-bit numbers first and then the scales.
enum { KV_F32, KV_F16, KV_Q8 };
// How many 32-bit words a row of `size` numbers takes. `size` is a multiple of 128.
static __host__ __device__ __forceinline__ uint32_t kv_words(uint32_t kind, uint32_t size) {
    return kind == KV_F32 ? size : kind == KV_F16 ? size / 2 : size / 4 + size / 64;
}
template <int KIND> __device__ __forceinline__ float kv_one(const uint32_t *row, int size, int i) {
    if (KIND == KV_F32) return ((const float *)row)[i];
    if (KIND == KV_F16) return __half2float(__ushort_as_half(((const uint16_t *)row)[i]));
    float scale = __half2float(__ushort_as_half(((const uint16_t *)(row + size / 4))[i / 32]));
    return scale * ((const int8_t *)row)[i];
}
// Four numbers from 4 * i on.
template <int KIND> __device__ __forceinline__ float4 kv_four(const uint32_t *row, int size, int i) {
    if (KIND == KV_F32) return ((const float4 *)row)[i];
    if (KIND == KV_F16) {
        ushort4 x = ((const ushort4 *)row)[i];
        return make_float4(__half2float(__ushort_as_half(x.x)), __half2float(__ushort_as_half(x.y)),
                           __half2float(__ushort_as_half(x.z)), __half2float(__ushort_as_half(x.w)));
    }
    float scale = __half2float(__ushort_as_half(((const uint16_t *)(row + size / 4))[i / 8]));
    char4 x = ((const char4 *)row)[i];
    return make_float4(scale * x.x, scale * x.y, scale * x.z, scale * x.w);
}
