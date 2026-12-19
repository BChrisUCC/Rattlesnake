#pragma once
// What the kernels of the layers share.
#include "shim.h"
#include <math.h>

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
