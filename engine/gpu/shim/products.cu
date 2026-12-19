// Products of packed matrices with vectors, and unpacking for the tests.
#include "formats.h"
#include "shim.h"

// Where the Tensor Cores were faster when measured (tests/gpu:rows speed). They need enough blocks to fill the card.
static bool tensor_pays(uint64_t rows, uint64_t count) { return count > 4 && rows >= 512 && rows * count >= 12288; }

// A block has 8 warps. Each computes one row with up to AT_ONCE inputs, so that it unpacks each weight once for all of them.
// If WIDE, all 8 share one row. That is faster for a few long rows, which would leave most of the card idle.
template <typename Format, int AT_ONCE, bool WIDE>
__global__ void multiply(const uint8_t *weights, int blocks, int rows, const float *x, float *y, int count) {
    __shared__ float share[WIDE ? 8 * AT_ONCE : 1];
    int warp = threadIdx.x / 32, row = WIDE ? blockIdx.x : blockIdx.x * 8 + warp;
    if (row >= rows) return;
    int first = blockIdx.y * AT_ONCE, columns = blocks * Format::len, inputs = min(count - first, AT_ONCE);
    const uint8_t *own = weights + (size_t)row * blocks * Format::size;
    float sums[AT_ONCE] = {};
    for (int g = WIDE ? threadIdx.x : threadIdx.x % 32; g < columns / 8; g += WIDE ? 256 : 32) {
        float w[8];
        Format::unpack(own, blocks, g, w);
        for (int i = 0; i < inputs; i++) {
            const float4 *in = (const float4 *)(x + (size_t)(first + i) * columns) + 2 * g;
            // 16 bytes at a time, since a load of 4 would touch just as many cache lines.
            float4 a = in[0], b = in[1];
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
        for (int far = 16; far; far >>= 1) sums[i] += __shfl_xor_sync(0xffffffffu, sums[i], far);
        if (WIDE && threadIdx.x % 32 == 0) share[i * 8 + warp] = sums[i];
    }
    if (WIDE) __syncthreads();
    if (threadIdx.x % 32 || (WIDE && warp)) return;
    for (int i = 0; i < inputs; i++) {
        float sum = sums[i];
        if (WIDE) for (int w = 1; w < 8; w++) sum += share[i * 8 + w];
        y[(size_t)(first + i) * rows + row] = sum;
    }
}

template <typename Format> __global__ void unpack(const uint8_t *weights, int blocks, float *out) {
    int row = blockIdx.x, columns = blocks * Format::len;
    for (int g = threadIdx.x; g < columns / 8; g += 32)
        Format::unpack(weights + (size_t)row * blocks * Format::size, blocks, g, out + (size_t)row * columns + 8 * g);
}

// In tensor.cu.
cudaError_t tensor_multiply(const uint8_t *weights, uint64_t blocks, uint64_t rows, const float *x, float *y, uint64_t count);

// In tiles.cu.
bool fits_tiles(const Packed *it);
uint32_t tile_multiply(const uint8_t *weights, const Packed *it, const float *x, float *y, uint64_t count);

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
    // Tiles pay off with enough work for a launch. RATTLE_TILES=0 turns them off, and for tests 1 takes them for small products too.
    static const char *tiles = getenv("RATTLE_TILES");
    if (count >= 16 && (it->rows * count >= 65536 || (tiles && *tiles == '1')) && fits_tiles(it) && !(it->format == 108 && tensor_pays(it->rows, count) && has_tensor(weights->device)) && !(tiles && *tiles == '0'))
        return tile_multiply(w, it, in, out, count);
    if (it->format == 108 && it->block_len == 32 && it->block_size == 34 && it->blocks && tensor_pays(it->rows, count) && has_tensor(weights->device))
        return tensor_multiply(w, it->blocks, it->rows, in, out, count);
    bool wide = it->rows <= 1024 && it->blocks * it->block_len >= 2048;
    uint64_t across = wide ? it->rows : (it->rows + 7) / 8;
#define START(Format, AT_ONCE, WIDE)                                                                           \
    multiply<Format, AT_ONCE, WIDE><<<dim3(across, (count + AT_ONCE - 1) / AT_ONCE), 256>>>(w, it->blocks, it->rows, in, out, count)
#define RUN(Format)                                                                                            \
    ((count == 1 ? (wide ? START(Format, 1, true) : START(Format, 1, false))                                   \
                 : (wide ? START(Format, 8, true) : START(Format, 8, false))),                                 \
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
