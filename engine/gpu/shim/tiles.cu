// Products of a packed matrix with many vectors. See tiles.h.
#include "tiles.h"
#include "readers.h"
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

// How a thread of `ahead_tiles` gets its part of a row: 32 of the 64 columns of a strip, those at 8 * (piece + 2 * k) + 0 to 7 for k from 0 to 3.
// `load` only loads, and `unpack` gives the same floats as the format's own `unpack`.
struct Q4Strip {
    static constexpr int size = 144, len = 256, starts = 16;
    uint4 head;
    uint2 q[2];
    __device__ __forceinline__ void load(const uint8_t *row, int, int strip, int piece) {
        const uint8_t *block = row + (size_t)(strip >> 2) * 144;
        head = *(const uint4 *)block;
        #pragma unroll
        for (int k = 0; k < 2; k++) q[k] = ((const uint2 *)(block + 16 + (strip & 3) * 32))[piece + 2 * k];
    }
    __device__ __forceinline__ void unpack(int strip, int piece, int row, float (*w)[TILE_ROWS]) const {
        uint32_t scales, mins;
        six_bits(head, strip & 3, scales, mins);
        float scale = half_of(head.x) * 16.0f, min = half_of(head.x >> 16);
        float s0 = scale * (float)byte_of(scales, 0), s1 = scale * (float)byte_of(scales, 1);
        // scale * q - min, with q in a float from 1 to 2 (see readers.h). All but the subtraction is exact, as in `Q45K`.
        float m0 = min * (float)byte_of(mins, 0), m1 = min * (float)byte_of(mins, 1);
        #pragma unroll
        for (int k = 0; k < 2; k++)
            #pragma unroll
            for (int e = 0; e < 2; e++) {
                uint32_t word = e ? q[k].y : q[k].x, low = ((word << 3) & 0x78787878u) | 0x80808080u, high = ((word >> 1) & 0x78787878u) | 0x80808080u;
                int at = 8 * (piece + 2 * k) + 4 * e;
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    w[at + j][row] = fmaf(s0, placed(low, j), -s0) - m0;
                    w[32 + at + j][row] = fmaf(s1, placed(high, j), -s1) - m1;
                }
            }
    }
};

struct Q8Strip {
    static constexpr int size = 34, len = 32, starts = 8;
    uint2 q[4];
    uint32_t halves;
    __device__ __forceinline__ void load(const uint8_t *row, int blocks, int strip, int piece) {
        #pragma unroll
        for (int k = 0; k < 4; k++) q[k] = ((const uint2 *)row)[8 * strip + piece + 2 * k];
        halves = ((const uint32_t *)(row + blocks * 32))[strip];
    }
    __device__ __forceinline__ void unpack(int, int piece, int row, float (*w)[TILE_ROWS]) const {
        float scale[2] = {half_of(halves), half_of(halves >> 16)};
        #pragma unroll
        for (int k = 0; k < 4; k++)
            #pragma unroll
            for (int j = 0; j < 8; j++) w[8 * (piece + 2 * k) + j][row] = scale[k / 2] * (float)(int8_t)((j < 4 ? q[k].x : q[k].y) >> (8 * (j % 4)));
    }
};

// `tile_product` for 64 vectors, with the same bits. A strip has 64 columns here, and each thread loads its part of the next one before it computes
// with this one, so that it never waits for the card's memory. It has 4 rows and 8 vectors instead of 4 and 4, so that each number from the shared
// memory is used more often. On the P100 (sm_60) that takes 3 to 50% less time for Q4_K and 11 to 21% for Q8_0 (tools/probe/tileprobe.cu, 2026-12-22). A block has 128 threads and
// needs 32 KB of shared memory. The order of the sums must stay: 32 columns are added up on their own first.
template <typename Part>
__global__ void ahead_tiles(const uint8_t *__restrict__ weights, int blocks, int rows, const float *__restrict__ x, float *__restrict__ y, int count) {
    __shared__ __align__(16) float w[64][TILE_ROWS];
    __shared__ __align__(16) float xs[64][64];
    const int first_row = blockIdx.x * TILE_ROWS, first = blockIdx.y * 64, columns = blocks * Part::len, strips = columns / 64;
    const int row = threadIdx.x % 64, piece = threadIdx.x / 64, mine = threadIdx.x % 16, own = threadIdx.x / 16 * 2;
    // Rows and vectors past the end repeat the last one, and their results are dropped.
    const uint8_t *from = weights + (size_t)min(first_row + row, rows - 1) * blocks * Part::size;
    const float4 *in = (const float4 *)(x + (size_t)min(first + row, count - 1) * columns);
    Part next;
    float4 v[8];
    auto load = [&](int strip) {
        next.load(from, blocks, strip, piece);
        #pragma unroll
        for (int k = 0; k < 8; k++) v[k] = in[16 * strip + 2 * (piece + 2 * (k / 2)) + k % 2];
    };
    float sums[4][8] = {};
    load(0);
    for (int strip = 0; strip < strips; strip++) {
        Part now = next;
        float4 u[8];
        #pragma unroll
        for (int k = 0; k < 8; k++) u[k] = v[k];
        if (strip + 1 < strips) load(strip + 1);
        now.unpack(strip, piece, row, w);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            int at = 8 * (piece + 2 * (k / 2)) + 4 * (k % 2);
            xs[at][row] = u[k].x; xs[at + 1][row] = u[k].y; xs[at + 2][row] = u[k].z; xs[at + 3][row] = u[k].w;
        }
        __syncthreads();
        #pragma unroll
        for (int half = 0; half < 2; half++) {
            float add[4][8] = {};
            #pragma unroll 4
            for (int k = 32 * half; k < 32 * half + 32; k++) {
                float4 f = ((const float4 *)w[k])[mine], a = ((const float4 *)xs[k])[own], b = ((const float4 *)xs[k])[own + 1];
                float g[4] = {f.x, f.y, f.z, f.w}, c[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                #pragma unroll
                for (int r = 0; r < 4; r++)
                    #pragma unroll
                    for (int i = 0; i < 8; i++) add[r][i] = fmaf(g[r], c[i], add[r][i]);
            }
            #pragma unroll
            for (int r = 0; r < 4; r++)
                #pragma unroll
                for (int i = 0; i < 8; i++) sums[r][i] += add[r][i];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < 4; r++)
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int to = first_row + 4 * mine + r, vector = first + 4 * own + i;
            if (to < rows && vector < count) y[(size_t)vector * rows + to] = sums[r][i];
        }
}

template <typename Part> bool fits_ahead(const uint8_t *weights, const Packed *it) {
    return it->block_len == Part::len && it->block_size == Part::size && it->blocks * it->block_len % 256 == 0 && (uintptr_t)weights % Part::starts == 0;
}

// Whether rows can be cut into strips of 32 columns.
bool fits_tiles(const Packed *it) { return it->blocks && it->blocks * it->block_len % STRIP == 0; }

bool has_tensor(int device);

uint32_t tile_multiply(const uint8_t *weights, const Packed *it, const float *x, float *y, uint64_t count) {
    uint32_t across = (it->rows + TILE_ROWS - 1) / TILE_ROWS;
    int device = 0;
    cudaError_t error = cudaGetDevice(&device);
    if (error) return error;
    if (!has_tensor(device)) {
#define AHEAD(Part) return ahead_tiles<Part><<<dim3(across, (count + 63) / 64), 128>>>(weights, it->blocks, it->rows, x, y, count), cudaGetLastError()
        if (it->format == 12 && fits_ahead<Q4Strip>(weights, it)) AHEAD(Q4Strip);
        // For up to 32 vectors `tile_product` takes 25 to 26% less time with Q8_0, since half of the tile would be empty here.
        if (it->format == 108 && count > 32 && fits_ahead<Q8Strip>(weights, it)) AHEAD(Q8Strip);
#undef AHEAD
    }
#define START(Format, V) tile_product<Format, V><<<dim3(across, (count + V - 1) / V), 4 * V>>>(weights, it->blocks, it->rows, x, y, count)
#define RUN(Format) ((count > 32 ? START(Format, 64) : count > 16 ? START(Format, 32) : START(Format, 16)), cudaGetLastError())
    FOR_FORMAT(it->format, it->block_len, it->block_size, RUN)
#undef RUN
#undef START
}
