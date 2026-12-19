// Products of a packed matrix with many vectors. See tiles.h.
#include "tiles.h"
#include "shim.h"

template <typename Format, int VECTORS>
__global__ void tile_product(const uint8_t *weights, int blocks, int rows, const float *x, float *y, int count) {
    __shared__ __align__(16) Strip<VECTORS> strip;
    const int columns = blocks * Format::len, first_row = blockIdx.x * TILE_ROWS, first = blockIdx.y * VECTORS;
    float sums[16] = {};
    for (int start = 0; start < columns; start += STRIP) {
        load_rows<Format>(strip, weights, blocks, rows, first_row, start);
        load_vectors(strip, x, columns, start, [=](int i) { return first + i < count ? first + i : -1; });
        __syncthreads();
        add_strip(strip, sums);
        __syncthreads();
    }
    for (int r = 0; r < 4; r++) for (int i = 0; i < 4; i++) {
        int row = first_row + threadIdx.x % 16 * 4 + r, vector = first + threadIdx.x / 16 * 4 + i;
        if (row < rows && vector < count) y[(size_t)vector * rows + row] = sums[4 * r + i];
    }
}

// Whether rows can be cut into strips of 32 columns.
bool fits_tiles(const Packed *it) { return it->blocks && it->blocks * it->block_len % STRIP == 0; }

uint32_t tile_multiply(const uint8_t *weights, const Packed *it, const float *x, float *y, uint64_t count) {
    uint32_t across = (it->rows + TILE_ROWS - 1) / TILE_ROWS;
#define START(Format, V) tile_product<Format, V><<<dim3(across, (count + V - 1) / V), 4 * V>>>(weights, it->blocks, it->rows, x, y, count)
#define RUN(Format) ((count > 32 ? START(Format, 64) : count > 16 ? START(Format, 32) : START(Format, 16)), cudaGetLastError())
    FOR_FORMAT(it->format, it->block_len, it->block_size, RUN)
#undef RUN
#undef START
}
