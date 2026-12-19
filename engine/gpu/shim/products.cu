// Products of packed matrices with vectors, and unpacking for the tests.
#include "formats.h"
#include "shim.h"

// One warp computes one row with up to AT_ONCE inputs, so that it unpacks each weight once for all of them.
template <typename Format, int AT_ONCE>
__global__ void multiply(const uint8_t *weights, int blocks, int rows, const float *x, float *y, int count) {
    int row = blockIdx.x, first = blockIdx.y * AT_ONCE, columns = blocks * Format::len;
    int inputs = min(count - first, AT_ONCE);
    const uint8_t *own = weights + (size_t)row * blocks * Format::size;
    float sums[AT_ONCE] = {};
    for (int g = threadIdx.x; g < columns / 8; g += 32) {
        float w[8];
        Format::unpack(own, g, w);
        for (int i = 0; i < inputs; i++) {
            const float *in = x + (size_t)(first + i) * columns + 8 * g;
            // 16 bytes at a time, since a load of 4 would touch just as many cache lines.
            float4 a = ((const float4 *)in)[0], b = ((const float4 *)in)[1];
            float sum = fmaf(w[0], a.x, sums[i]);
            sum = fmaf(w[1], a.y, sum);
            sum = fmaf(w[2], a.z, sum);
            sum = fmaf(w[3], a.w, sum);
            sum = fmaf(w[4], b.x, sum);
            sum = fmaf(w[5], b.y, sum);
            sum = fmaf(w[6], b.z, sum);
            sums[i] = fmaf(w[7], b.w, sum);
        }
    }
    for (int i = 0; i < inputs; i++) {
        float sum = sums[i];
        for (int far = 16; far; far >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, far);
        if (threadIdx.x == 0) y[(size_t)(first + i) * rows + row] = sum;
    }
}

template <typename Format> __global__ void unpack(const uint8_t *weights, int blocks, float *out) {
    int row = blockIdx.x, columns = blocks * Format::len;
    for (int g = threadIdx.x; g < columns / 8; g += 32)
        Format::unpack(weights + (size_t)row * blocks * Format::size, g, out + (size_t)row * columns + 8 * g);
}

extern "C" {

// Inputs and results are vectors of floats, one after another. The inputs start at a multiple of 16 bytes.
uint32_t shim_multiply(const Allocation *weights, const Packed *it, const Allocation *x, uint64_t x_first,
                       const Allocation *y, uint64_t y_first, uint64_t count) {
    if (x_first % 4) return cudaErrorInvalidValue;
    cudaError_t error = cudaSetDevice(weights->device);
    if (error) return error;
    const uint8_t *w = place<uint8_t>(weights, it->at);
    const float *in = place<float>(x, 4 * x_first);
    float *out = place<float>(y, 4 * y_first);
#define RUN(Format)                                                                                            \
    (count == 1 ? (multiply<Format, 1><<<it->rows, 32>>>(w, it->blocks, it->rows, in, out, 1))                 \
                : (multiply<Format, 8><<<dim3(it->rows, (count + 7) / 8), 32>>>(w, it->blocks, it->rows, in, out, count)), \
     cudaGetLastError())
    FOR_FORMAT(it->format, it->block_len, it->block_size, RUN)
#undef RUN
}

uint32_t shim_unpack(const Allocation *weights, const Packed *it, const Allocation *y, uint64_t y_first) {
    cudaError_t error = cudaSetDevice(weights->device);
    if (error) return error;
#define RUN(Format)                                                                                            \
    (unpack<Format><<<it->rows, 32>>>(place<uint8_t>(weights, it->at), it->blocks, place<float>(y, 4 * y_first)), \
     cudaGetLastError())
    FOR_FORMAT(it->format, it->block_len, it->block_size, RUN)
#undef RUN
}

}
