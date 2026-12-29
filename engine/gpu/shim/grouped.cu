// The experts for many tokens at once. The uses of experts are sorted by expert, and a tile is up to 64 uses of one expert, so that
// each block unpacks its weights once for all of them. See tiles.h.
#include "tiles.h"
#include "halves.h"
#include "parts.h"

struct Tile {
    uint32_t slot, first, count;
};

// One row group of one tile. With a gate, the same block also takes the gate's rows, so that it loads the inputs once for both.
template <typename Format, int VECTORS, bool GATED>
__global__ void grouped_inner(const uint8_t *gates, const uint8_t *ups, const Tile *tiles, const uint32_t *tokens, const float *x, float *out,
                              int blocks, int rows, uint32_t room, uint32_t n, uint32_t uses) {
    __shared__ __align__(16) Strip<VECTORS> strip;
    const Tile tile = tiles[blockIdx.y];
    if (tile.slot >= room || tile.count > VECTORS || tile.first > uses || tile.count > uses - tile.first) return;
    const int columns = blocks * Format::len, first_row = blockIdx.x * TILE_ROWS;
    const size_t at = (size_t)tile.slot * rows * blocks * Format::size;
    auto which = [=](int i) { return (uint32_t)i < tile.count && tokens[tile.first + i] < n ? (int)tokens[tile.first + i] : -1; };
    float up[16] = {}, gate[16] = {};
    for (int start = 0; start < columns; start += STRIP) {
        load_vectors(strip, x, columns, start, which);
        load_rows<Format>(strip, ups + at, blocks, rows, first_row, start);
        __syncthreads();
        add_strip(strip, up);
        __syncthreads();
        if (GATED) {
            load_rows<Format>(strip, gates + at, blocks, rows, first_row, start);
            __syncthreads();
            add_strip(strip, gate);
            __syncthreads();
        }
    }
    for (int r = 0; r < 4; r++) for (int i = 0; i < 4; i++) {
        int row = first_row + threadIdx.x % 16 * 4 + r;
        uint32_t use = threadIdx.x / 16 * 4 + i;
        float u = up[4 * r + i], g = gate[4 * r + i];
        if (row < rows && use < tile.count) out[(size_t)(tile.first + use) * rows + row] = GATED ? g / (1.0f + expf(-g)) * u : clamp_squared(u);
    }
}

// From the inner values of each use to its result.
template <typename Format, int VECTORS>
__global__ void grouped_outer(const uint8_t *downs, const Tile *tiles, const float *x, float *out, int blocks, int rows, uint32_t room, uint32_t uses) {
    __shared__ __align__(16) Strip<VECTORS> strip;
    const Tile tile = tiles[blockIdx.y];
    if (tile.slot >= room || tile.count > VECTORS || tile.first > uses || tile.count > uses - tile.first) return;
    const int columns = blocks * Format::len, first_row = blockIdx.x * TILE_ROWS;
    const size_t at = (size_t)tile.slot * rows * blocks * Format::size;
    float sums[16] = {};
    for (int start = 0; start < columns; start += STRIP) {
        load_vectors(strip, x, columns, start, [=](int i) { return (uint32_t)i < tile.count ? (int)(tile.first + i) : -1; });
        load_rows<Format>(strip, downs + at, blocks, rows, first_row, start);
        __syncthreads();
        add_strip(strip, sums);
        __syncthreads();
    }
    for (int r = 0; r < 4; r++) for (int i = 0; i < 4; i++) {
        int row = first_row + threadIdx.x % 16 * 4 + r;
        uint32_t use = threadIdx.x / 16 * 4 + i;
        if (row < rows && use < tile.count) out[(size_t)(tile.first + use) * rows + row] = sums[4 * r + i];
    }
}

// Each token's results with their shares, in the order of its choice. A place past all uses is left out.
__global__ void combine(const float *results, const uint32_t *places, const float *shares, float *out, int wide, int used, uint32_t uses, int adds) {
    const size_t token = blockIdx.x;
    for (int i = threadIdx.x; i < wide; i += blockDim.x) {
        float sum = 0;
        for (int u = 0; u < used; u++) {
            uint32_t place = places[token * used + u];
            if (place < uses) sum = fmaf(results[(size_t)place * wide + i], shares[token * used + u], sum);
        }
        out[token * wide + i] = adds ? out[token * wide + i] + sum : sum;
    }
}

// The tiles come in four runs: so many for up to 64 uses each, then for up to 32, 16 and 8.
struct Runs {
    const Tile *tiles;
    uint32_t many[4];
};

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define GROUPED_TENSOR 1
#else
#define GROUPED_TENSOR 0
#endif

#if GROUPED_TENSOR
#define G_MMA(KIND)                                                                                              \
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8." KIND ".s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" \
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])                                              \
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1))

static constexpr float G_WHOLE = 8388600.0f;

template <bool FIVE>
__device__ __forceinline__ void q45k_run_u32(const uint8_t *row, int block_idx, int run, int own, uint32_t &lo, uint32_t &hi, float &scale, float &mn) {
    constexpr int size = FIVE ? 176 : 144;
    const uint8_t *block = row + (size_t)block_idx * size;
    scale = half_at(block);
    mn = half_at(block + 2);
    scale_and_min(block + 4, run, scale, mn);
    int part = run >> 1, upper = run & 1;
    const uint8_t *qs = block + (FIVE ? 48 : 16) + part * 32;
    const uint8_t *qh = block + 16;
    uint32_t w0 = word(qs + own * 4);
    uint32_t w1 = word(qs + 16 + own * 4);
    lo = (w0 >> (4 * upper)) & 0x0f0f0f0fu;
    hi = (w1 >> (4 * upper)) & 0x0f0f0f0fu;
    if (FIVE) {
        uint32_t h0 = word(qh + own * 4);
        uint32_t h1 = word(qh + 16 + own * 4);
        lo |= ((h0 >> run) & 0x01010101u) << 4;
        hi |= ((h1 >> run) & 0x01010101u) << 4;
    }
}

__device__ __forceinline__ uint32_t mxfp4_nibble_s8(uint32_t nibbles) {
    uint32_t sel = (nibbles & 7u) | (((nibbles >> 8) & 7u) << 4) | (((nibbles >> 16) & 7u) << 8) | (((nibbles >> 24) & 7u) << 12);
    uint32_t pos = __byte_perm(0x03020100u, 0x0c080604u, sel);
    uint32_t neg = __byte_perm(0xfdfeff00u, 0xf4f8fafcu, sel);
    uint32_t sign = ((nibbles & 0x08080808u) >> 3) * 0xffu;
    return (pos & ~sign) | (neg & sign);
}

__device__ __forceinline__ void mxfp4_run_s8(const uint8_t *row, int block_idx, int own, uint32_t &lo, uint32_t &hi, float &scale) {
    const uint8_t *block = row + (size_t)block_idx * 17;
    uint32_t e = *block;
    scale = __uint_as_float(e < 2 ? 0x00200000u * (e + 1) : (e - 1) << 23);
    const uint8_t *p = block + 1 + own * 4;
    uint32_t w = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    lo = mxfp4_nibble_s8(w);
    hi = mxfp4_nibble_s8(w >> 4);
}
// Reads a turned MXFP4 block's 4 columns for INT8 Tensor Core MMA (exact same values as `mxfp4_run_s8`).
// Turned layout (engine/compute/src/turned.rt): group b starts at b * rows * 17; `rows` scale bytes come first,
// then 32 columns of `rows / 2` bytes where row r's nibble is at `(r / 32) * 16 + (r % 16)` shifted by `(r & 16) ? 4 : 0`.
__device__ __forceinline__ void mxfp4_run_s8_turned(const uint8_t *mat, int rows, int row, int block_idx, int own, uint32_t &lo, uint32_t &hi, float &scale) {
    const uint8_t *grp = mat + (size_t)block_idx * rows * 17;
    uint32_t e = grp[row];
    scale = __uint_as_float(e < 2 ? 0x00200000u * (e + 1) : (e - 1) << 23);
    const int half_rows = rows >> 1;
    const int row_byte = ((row >> 5) << 4) + (row & 15);
    const int shift = (row & 16) >> 2;
    const uint8_t *col_lo = grp + rows + (own * 4) * half_rows + row_byte;
    const uint8_t *col_hi = col_lo + 16 * half_rows;
    uint32_t wl = ((col_lo[0] >> shift) & 15u)
                | (((col_lo[half_rows] >> shift) & 15u) << 8)
                | (((col_lo[2 * half_rows] >> shift) & 15u) << 16)
                | (((col_lo[3 * half_rows] >> shift) & 15u) << 24);
    uint32_t wh = ((col_hi[0] >> shift) & 15u)
                | (((col_hi[half_rows] >> shift) & 15u) << 8)
                | (((col_hi[2 * half_rows] >> shift) & 15u) << 16)
                | (((col_hi[3 * half_rows] >> shift) & 15u) << 24);
    lo = mxfp4_nibble_s8(wl);
    hi = mxfp4_nibble_s8(wh);
}

#endif

// Loads a 32-column strip of 64 rows from a turned MXFP4 matrix into `Strip`.
template <int VECTORS>
__device__ __forceinline__ void load_rows_mxfp4_turned(Strip<VECTORS> &strip, const uint8_t *mat, int rows, int first, int start) {
    const int block_idx = start >> 5;
    const int half_rows = rows >> 1;
    const uint8_t *grp = mat + (size_t)block_idx * rows * 17;
    const uint8_t *codes = grp + rows;
    static constexpr int8_t LUT[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    for (int at = threadIdx.x; at < TILE_ROWS * 4; at += 4 * VECTORS) {
        int r_local = at % TILE_ROWS, part = at / TILE_ROWS;
        int row = first + r_local;
        float scale = 0.0f;
        int row_byte = 0, shift = 0;
        if (row < rows) {
            uint32_t e = grp[row];
            scale = __uint_as_float(e < 2 ? 0x00200000u * (e + 1) : (e - 1) << 23);
            row_byte = ((row >> 5) << 4) + (row & 15);
            shift = (row & 16) >> 2;
        }
        int base_col = part * 8;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            float v = 0.0f;
            if (row < rows) {
                int q = (codes[(base_col + j) * half_rows + row_byte] >> shift) & 15;
                v = scale * (float)LUT[q];
            }
            strip.w[base_col + j][r_local] = v;
        }
    }
}

template <int VECTORS>
__global__ void grouped_outer_mxfp4_turned(const uint8_t *downs, const Tile *tiles, const float *x, float *out, int blocks, int rows, uint32_t room, uint32_t uses) {
    __shared__ __align__(16) Strip<VECTORS> strip;
    const Tile tile = tiles[blockIdx.y];
    if (tile.slot >= room || tile.count > VECTORS || tile.first > uses || tile.count > uses - tile.first) return;
    const int columns = blocks * 32, first_row = blockIdx.x * TILE_ROWS;
    const size_t at = (size_t)tile.slot * rows * blocks * 17;
    float sums[16] = {};
    for (int start = 0; start < columns; start += STRIP) {
        load_vectors(strip, x, columns, start, [=](int i) { return (uint32_t)i < tile.count ? (int)(tile.first + i) : -1; });
        load_rows_mxfp4_turned(strip, downs + at, rows, first_row, start);
        __syncthreads();
        add_strip(strip, sums);
        __syncthreads();
    }
    for (int r = 0; r < 4; r++) for (int i = 0; i < 4; i++) {
        int row = first_row + threadIdx.x % 16 * 4 + r;
        uint32_t use = threadIdx.x / 16 * 4 + i;
        if (row < rows && use < tile.count) out[(size_t)(tile.first + use) * rows + row] = sums[4 * r + i];
    }
}

// INT8 Tensor Core grouped MoE inner (up + optional gate) for MXFP4 on sm_80+.
// Each run of 32 columns is exactly 1 MXFP4 block (17 bytes), with no min term.
template <int EIGHTS, bool GATED>
__global__ void grouped_tensor_mxfp4_inner(const uint8_t *gates, const uint8_t *ups, const Tile *tiles, const uint32_t *tokens, const float *x, float *out,
                                           int blocks, int rows, uint32_t room, uint32_t n, uint32_t uses) {
#if GROUPED_TENSOR
    constexpr int STAGES = 4;
    constexpr int VECTORS = 8 * EIGHTS;
    __shared__ uint32_t bytes[EIGHTS][3][STAGES][8][8];
    __shared__ float scales[EIGHTS][STAGES][8];
    const Tile tile = tiles[blockIdx.y];
    if (tile.slot >= room || tile.count > VECTORS || tile.first > uses || tile.count > uses - tile.first) return;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, group = lane / 4, own = lane % 4;
    const int columns = blocks * 32, runs = blocks;
    const int row_base = blockIdx.x * 64 + warp * 16 + group;
    const size_t row_size = (size_t)blocks * 17;
    const size_t mat_size = (size_t)rows * row_size;
    const uint8_t *up_base = ups + (size_t)tile.slot * mat_size;
    const uint8_t *gate_base = GATED ? gates + (size_t)tile.slot * mat_size : nullptr;
    const uint8_t *up_lo = up_base + min(row_base, rows - 1) * row_size;
    const uint8_t *up_hi = up_base + min(row_base + 8, rows - 1) * row_size;
    const uint8_t *gt_lo = GATED ? gate_base + min(row_base, rows - 1) * row_size : nullptr;
    const uint8_t *gt_hi = GATED ? gate_base + min(row_base + 8, rows - 1) * row_size : nullptr;
    float up_acc[EIGHTS][4] = {};
    float gt_acc[EIGHTS][4] = {};
    for (int rstart = 0; rstart < runs; rstart += STAGES) {
        int my_run = rstart + warp;
        if (my_run < runs) for (int e = 0; e < EIGHTS; e++) {
            int i = 8 * e + group;
            float v[8] = {};
            if ((uint32_t)i < tile.count && tokens[tile.first + i] < n) {
                int tok = (int)tokens[tile.first + i];
                const float4 *in = (const float4 *)(x + (size_t)tok * columns + my_run * 32 + own * 8);
                float4 p = in[0], q = in[1];
                v[0] = p.x; v[1] = p.y; v[2] = p.z; v[3] = p.w; v[4] = q.x; v[5] = q.y; v[6] = q.z; v[7] = q.w;
            }
            uint32_t top = 0;
            for (int k = 0; k < 8; k++) top = max(top, __float_as_uint(v[k]) & 0x7fffffffu);
            top = max(top, __shfl_xor_sync(0xffffffffu, top, 1));
            top = max(top, __shfl_xor_sync(0xffffffffu, top, 2));
            float most = __uint_as_float(top), inverse = most > 1e-30f ? G_WHOLE / most : 0.0f;
            uint32_t parts[3][2] = {};
            for (int k = 0; k < 8; k++) {
                uint32_t whole = (uint32_t)__float2int_rn(v[k] * inverse);
                for (int p = 0; p < 3; p++) parts[p][k / 4] |= ((whole >> (8 * p)) & 255) << (8 * (k % 4));
            }
            for (int p = 0; p < 3; p++) {
                bytes[e][p][warp][group][2 * own] = parts[p][0];
                bytes[e][p][warp][group][2 * own + 1] = parts[p][1];
            }
            if (own == 0) scales[e][warp][group] = most > 1e-30f ? most / G_WHOLE : top > 0x7f800000u ? most : 0.0f;
        }
        __syncthreads();
        for (int r = 0; r < STAGES && rstart + r < runs; r++) {
            int run_abs = rstart + r;
            uint32_t a[4];
            float s_lo, s_hi;
            mxfp4_run_s8(up_lo, run_abs, own, a[0], a[2], s_lo);
            mxfp4_run_s8(up_hi, run_abs, own, a[1], a[3], s_hi);
            for (int e = 0; e < EIGHTS; e++) {
                int c[4] = {}, high[4];
                uint32_t b0 = bytes[e][2][r][group][own], b1 = bytes[e][2][r][group][own + 4];
                G_MMA("s8");
                for (int i = 0; i < 4; i++) { high[i] = c[i]; c[i] = 0; }
                b0 = bytes[e][1][r][group][own]; b1 = bytes[e][1][r][group][own + 4];
                G_MMA("u8");
                for (int i = 0; i < 4; i++) c[i] *= 256;
                b0 = bytes[e][0][r][group][own]; b1 = bytes[e][0][r][group][own + 4];
                G_MMA("u8");
                for (int i = 0; i < 4; i++) {
                    int vi = 2 * own + (i & 1);
                    float dot_q = fmaf((float)high[i], 65536.0f, (float)c[i]);
                    up_acc[e][i] = fmaf((i < 2 ? s_lo : s_hi) * scales[e][r][vi], dot_q, up_acc[e][i]);
                }
            }
            if (GATED) {
                mxfp4_run_s8(gt_lo, run_abs, own, a[0], a[2], s_lo);
                mxfp4_run_s8(gt_hi, run_abs, own, a[1], a[3], s_hi);
                for (int e = 0; e < EIGHTS; e++) {
                    int c[4] = {}, high[4];
                    uint32_t b0 = bytes[e][2][r][group][own], b1 = bytes[e][2][r][group][own + 4];
                    G_MMA("s8");
                    for (int i = 0; i < 4; i++) { high[i] = c[i]; c[i] = 0; }
                    b0 = bytes[e][1][r][group][own]; b1 = bytes[e][1][r][group][own + 4];
                    G_MMA("u8");
                    for (int i = 0; i < 4; i++) c[i] *= 256;
                    b0 = bytes[e][0][r][group][own]; b1 = bytes[e][0][r][group][own + 4];
                    G_MMA("u8");
                    for (int i = 0; i < 4; i++) {
                        int vi = 2 * own + (i & 1);
                        float dot_q = fmaf((float)high[i], 65536.0f, (float)c[i]);
                        gt_acc[e][i] = fmaf((i < 2 ? s_lo : s_hi) * scales[e][r][vi], dot_q, gt_acc[e][i]);
                    }
                }
            }
        }
        __syncthreads();
    }
    for (int e = 0; e < EIGHTS; e++) for (int i = 0; i < 4; i++) {
        uint32_t use = 8 * e + 2 * own + (i & 1);
        int to = i < 2 ? row_base : row_base + 8;
        if (to < rows && use < tile.count) {
            float u = up_acc[e][i], g = gt_acc[e][i];
            out[(size_t)(tile.first + use) * rows + to] = GATED ? g / (1.0f + expf(-g)) * u : clamp_squared(u);
        }
    }
#endif
}

// INT8 Tensor Core grouped MoE outer (down) for MXFP4 on sm_80+. When TURNED=true, reads column-major turned MXFP4 directly.
template <int EIGHTS, bool TURNED = false>
__global__ void grouped_tensor_mxfp4_outer(const uint8_t *downs, const Tile *tiles, const float *x, float *out, int blocks, int rows, uint32_t room, uint32_t uses) {
#if GROUPED_TENSOR
    constexpr int STAGES = 4;
    constexpr int VECTORS = 8 * EIGHTS;
    __shared__ uint32_t bytes[EIGHTS][3][STAGES][8][8];
    __shared__ float scales[EIGHTS][STAGES][8];
    const Tile tile = tiles[blockIdx.y];
    if (tile.slot >= room || tile.count > VECTORS || tile.first > uses || tile.count > uses - tile.first) return;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, group = lane / 4, own = lane % 4;
    const int columns = blocks * 32, runs = blocks;
    const int row_base = blockIdx.x * 64 + warp * 16 + group;
    const size_t row_size = (size_t)blocks * 17;
    const size_t mat_size = (size_t)rows * row_size;
    const uint8_t *dn_base = downs + (size_t)tile.slot * mat_size;
    const int row_lo = min(row_base, rows - 1), row_hi = min(row_base + 8, rows - 1);
    const uint8_t *dn_lo = dn_base + row_lo * row_size;
    const uint8_t *dn_hi = dn_base + row_hi * row_size;
    float acc[EIGHTS][4] = {};
    for (int rstart = 0; rstart < runs; rstart += STAGES) {
        int my_run = rstart + warp;
        if (my_run < runs) for (int e = 0; e < EIGHTS; e++) {
            int i = 8 * e + group;
            float v[8] = {};
            if ((uint32_t)i < tile.count) {
                const float4 *in = (const float4 *)(x + (size_t)(tile.first + i) * columns + my_run * 32 + own * 8);
                float4 p = in[0], q = in[1];
                v[0] = p.x; v[1] = p.y; v[2] = p.z; v[3] = p.w; v[4] = q.x; v[5] = q.y; v[6] = q.z; v[7] = q.w;
            }
            uint32_t top = 0;
            for (int k = 0; k < 8; k++) top = max(top, __float_as_uint(v[k]) & 0x7fffffffu);
            top = max(top, __shfl_xor_sync(0xffffffffu, top, 1));
            top = max(top, __shfl_xor_sync(0xffffffffu, top, 2));
            float most = __uint_as_float(top), inverse = most > 1e-30f ? G_WHOLE / most : 0.0f;
            uint32_t parts[3][2] = {};
            for (int k = 0; k < 8; k++) {
                uint32_t whole = (uint32_t)__float2int_rn(v[k] * inverse);
                for (int p = 0; p < 3; p++) parts[p][k / 4] |= ((whole >> (8 * p)) & 255) << (8 * (k % 4));
            }
            for (int p = 0; p < 3; p++) {
                bytes[e][p][warp][group][2 * own] = parts[p][0];
                bytes[e][p][warp][group][2 * own + 1] = parts[p][1];
            }
            if (own == 0) scales[e][warp][group] = most > 1e-30f ? most / G_WHOLE : top > 0x7f800000u ? most : 0.0f;
        }
        __syncthreads();
        for (int r = 0; r < STAGES && rstart + r < runs; r++) {
            int run_abs = rstart + r;
            uint32_t a[4];
            float s_lo, s_hi;
            if constexpr (TURNED) {
                mxfp4_run_s8_turned(dn_base, rows, row_lo, run_abs, own, a[0], a[2], s_lo);
                mxfp4_run_s8_turned(dn_base, rows, row_hi, run_abs, own, a[1], a[3], s_hi);
            } else {
                mxfp4_run_s8(dn_lo, run_abs, own, a[0], a[2], s_lo);
                mxfp4_run_s8(dn_hi, run_abs, own, a[1], a[3], s_hi);
            }
            for (int e = 0; e < EIGHTS; e++) {
                int c[4] = {}, high[4];
                uint32_t b0 = bytes[e][2][r][group][own], b1 = bytes[e][2][r][group][own + 4];
                G_MMA("s8");
                for (int i = 0; i < 4; i++) { high[i] = c[i]; c[i] = 0; }
                b0 = bytes[e][1][r][group][own]; b1 = bytes[e][1][r][group][own + 4];
                G_MMA("u8");
                for (int i = 0; i < 4; i++) c[i] *= 256;
                b0 = bytes[e][0][r][group][own]; b1 = bytes[e][0][r][group][own + 4];
                G_MMA("u8");
                for (int i = 0; i < 4; i++) {
                    int vi = 2 * own + (i & 1);
                    float dot_q = fmaf((float)high[i], 65536.0f, (float)c[i]);
                    acc[e][i] = fmaf((i < 2 ? s_lo : s_hi) * scales[e][r][vi], dot_q, acc[e][i]);
                }
            }
        }
        __syncthreads();
    }
    for (int e = 0; e < EIGHTS; e++) for (int i = 0; i < 4; i++) {
        uint32_t use = 8 * e + 2 * own + (i & 1);
        int to = i < 2 ? row_base : row_base + 8;
        if (to < rows && use < tile.count) out[(size_t)(tile.first + use) * rows + to] = acc[e][i];
    }
#endif
}

// INT8 Tensor Core grouped MoE inner (up + optional gate) for Q4_K / Q5_K on sm_80+.
// Uses 4 warps per block = 64 rows (16 rows/warp), and EIGHTS * 8 vectors = VECTORS.
// Processes 4 runs of 32 per shared-memory stage (128 columns/stage).
template <bool FIVE, int EIGHTS, bool GATED>
__global__ void grouped_tensor_inner(const uint8_t *gates, const uint8_t *ups, const Tile *tiles, const uint32_t *tokens, const float *x, float *out,
                                     int blocks, int rows, uint32_t room, uint32_t n, uint32_t uses) {
#if GROUPED_TENSOR
    constexpr int STAGES = 4;
    constexpr int VECTORS = 8 * EIGHTS;
    __shared__ uint32_t bytes[EIGHTS][3][STAGES][8][8];
    __shared__ float scales[EIGHTS][STAGES][8];
    __shared__ float xsums[EIGHTS][STAGES][8];
    const Tile tile = tiles[blockIdx.y];
    if (tile.slot >= room || tile.count > VECTORS || tile.first > uses || tile.count > uses - tile.first) return;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, group = lane / 4, own = lane % 4;
    const int columns = blocks * 256, runs = blocks * 8;
    const int row_base = blockIdx.x * 64 + warp * 16 + group;
    const size_t mat_size = (size_t)rows * blocks * (FIVE ? 176 : 144);
    const size_t row_size = (size_t)blocks * (FIVE ? 176 : 144);
    const uint8_t *up_base = ups + (size_t)tile.slot * mat_size;
    const uint8_t *gate_base = GATED ? gates + (size_t)tile.slot * mat_size : nullptr;
    const uint8_t *up_lo = up_base + min(row_base, rows - 1) * row_size;
    const uint8_t *up_hi = up_base + min(row_base + 8, rows - 1) * row_size;
    const uint8_t *gt_lo = GATED ? gate_base + min(row_base, rows - 1) * row_size : nullptr;
    const uint8_t *gt_hi = GATED ? gate_base + min(row_base + 8, rows - 1) * row_size : nullptr;
    float up_acc[EIGHTS][4] = {};
    float gt_acc[EIGHTS][4] = {};
    for (int rstart = 0; rstart < runs; rstart += STAGES) {
        int my_run = rstart + warp;
        if (my_run < runs) for (int e = 0; e < EIGHTS; e++) {
            int i = 8 * e + group;
            float v[8] = {};
            if ((uint32_t)i < tile.count && tokens[tile.first + i] < n) {
                int tok = (int)tokens[tile.first + i];
                const float4 *in = (const float4 *)(x + (size_t)tok * columns + my_run * 32 + own * 8);
                float4 p = in[0], q = in[1];
                v[0] = p.x; v[1] = p.y; v[2] = p.z; v[3] = p.w; v[4] = q.x; v[5] = q.y; v[6] = q.z; v[7] = q.w;
            }
            uint32_t top = 0;
            float xs = 0.0f;
            for (int k = 0; k < 8; k++) {
                top = max(top, __float_as_uint(v[k]) & 0x7fffffffu);
                xs += v[k];
            }
            top = max(top, __shfl_xor_sync(0xffffffffu, top, 1));
            top = max(top, __shfl_xor_sync(0xffffffffu, top, 2));
            xs += __shfl_xor_sync(0xffffffffu, xs, 1);
            xs += __shfl_xor_sync(0xffffffffu, xs, 2);
            float most = __uint_as_float(top), inverse = most > 1e-30f ? G_WHOLE / most : 0.0f;
            uint32_t parts[3][2] = {};
            for (int k = 0; k < 8; k++) {
                uint32_t whole = (uint32_t)__float2int_rn(v[k] * inverse);
                for (int p = 0; p < 3; p++) parts[p][k / 4] |= ((whole >> (8 * p)) & 255) << (8 * (k % 4));
            }
            for (int p = 0; p < 3; p++) {
                bytes[e][p][warp][group][2 * own] = parts[p][0];
                bytes[e][p][warp][group][2 * own + 1] = parts[p][1];
            }
            if (own == 0) {
                scales[e][warp][group] = most > 1e-30f ? most / G_WHOLE : top > 0x7f800000u ? most : 0.0f;
                xsums[e][warp][group] = xs;
            }
        }
        __syncthreads();
        for (int r = 0; r < STAGES && rstart + r < runs; r++) {
            int run_abs = rstart + r, bi = run_abs >> 3, ri = run_abs & 7;
            uint32_t a[4];
            float s_lo, m_lo, s_hi, m_hi;
            q45k_run_u32<FIVE>(up_lo, bi, ri, own, a[0], a[2], s_lo, m_lo);
            q45k_run_u32<FIVE>(up_hi, bi, ri, own, a[1], a[3], s_hi, m_hi);
            for (int e = 0; e < EIGHTS; e++) {
                int c[4] = {}, high[4];
                uint32_t b0 = bytes[e][2][r][group][own], b1 = bytes[e][2][r][group][own + 4];
                G_MMA("s8");
                for (int i = 0; i < 4; i++) { high[i] = c[i]; c[i] = 0; }
                b0 = bytes[e][1][r][group][own]; b1 = bytes[e][1][r][group][own + 4];
                G_MMA("u8");
                for (int i = 0; i < 4; i++) c[i] *= 256;
                b0 = bytes[e][0][r][group][own]; b1 = bytes[e][0][r][group][own + 4];
                G_MMA("u8");
                for (int i = 0; i < 4; i++) {
                    int vi = 2 * own + (i & 1);
                    float dot_q = fmaf((float)high[i], 65536.0f, (float)c[i]);
                    float sc = (i < 2 ? s_lo : s_hi) * scales[e][r][vi];
                    float mn = (i < 2 ? m_lo : m_hi) * xsums[e][r][vi];
                    up_acc[e][i] = fmaf(sc, dot_q, up_acc[e][i] - mn);
                }
            }
            if (GATED) {
                q45k_run_u32<FIVE>(gt_lo, bi, ri, own, a[0], a[2], s_lo, m_lo);
                q45k_run_u32<FIVE>(gt_hi, bi, ri, own, a[1], a[3], s_hi, m_hi);
                for (int e = 0; e < EIGHTS; e++) {
                    int c[4] = {}, high[4];
                    uint32_t b0 = bytes[e][2][r][group][own], b1 = bytes[e][2][r][group][own + 4];
                    G_MMA("s8");
                    for (int i = 0; i < 4; i++) { high[i] = c[i]; c[i] = 0; }
                    b0 = bytes[e][1][r][group][own]; b1 = bytes[e][1][r][group][own + 4];
                    G_MMA("u8");
                    for (int i = 0; i < 4; i++) c[i] *= 256;
                    b0 = bytes[e][0][r][group][own]; b1 = bytes[e][0][r][group][own + 4];
                    G_MMA("u8");
                    for (int i = 0; i < 4; i++) {
                        int vi = 2 * own + (i & 1);
                        float dot_q = fmaf((float)high[i], 65536.0f, (float)c[i]);
                        float sc = (i < 2 ? s_lo : s_hi) * scales[e][r][vi];
                        float mn = (i < 2 ? m_lo : m_hi) * xsums[e][r][vi];
                        gt_acc[e][i] = fmaf(sc, dot_q, gt_acc[e][i] - mn);
                    }
                }
            }
        }
        __syncthreads();
    }
    for (int e = 0; e < EIGHTS; e++) for (int i = 0; i < 4; i++) {
        uint32_t use = 8 * e + 2 * own + (i & 1);
        int to = i < 2 ? row_base : row_base + 8;
        if (to < rows && use < tile.count) {
            float u = up_acc[e][i], g = gt_acc[e][i];
            out[(size_t)(tile.first + use) * rows + to] = GATED ? g / (1.0f + expf(-g)) * u : clamp_squared(u);
        }
    }
#endif
}

template <bool FIVE, int EIGHTS>
__global__ void grouped_tensor_outer(const uint8_t *downs, const Tile *tiles, const float *x, float *out, int blocks, int rows, uint32_t room, uint32_t uses) {
#if GROUPED_TENSOR
    constexpr int STAGES = 4;
    constexpr int VECTORS = 8 * EIGHTS;
    __shared__ uint32_t bytes[EIGHTS][3][STAGES][8][8];
    __shared__ float scales[EIGHTS][STAGES][8];
    __shared__ float xsums[EIGHTS][STAGES][8];
    const Tile tile = tiles[blockIdx.y];
    if (tile.slot >= room || tile.count > VECTORS || tile.first > uses || tile.count > uses - tile.first) return;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, group = lane / 4, own = lane % 4;
    const int columns = blocks * 256, runs = blocks * 8;
    const int row_base = blockIdx.x * 64 + warp * 16 + group;
    const size_t mat_size = (size_t)rows * blocks * (FIVE ? 176 : 144);
    const size_t row_size = (size_t)blocks * (FIVE ? 176 : 144);
    const uint8_t *dn_base = downs + (size_t)tile.slot * mat_size;
    const uint8_t *dn_lo = dn_base + min(row_base, rows - 1) * row_size;
    const uint8_t *dn_hi = dn_base + min(row_base + 8, rows - 1) * row_size;
    float acc[EIGHTS][4] = {};
    for (int rstart = 0; rstart < runs; rstart += STAGES) {
        int my_run = rstart + warp;
        if (my_run < runs) for (int e = 0; e < EIGHTS; e++) {
            int i = 8 * e + group;
            float v[8] = {};
            if ((uint32_t)i < tile.count) {
                const float4 *in = (const float4 *)(x + (size_t)(tile.first + i) * columns + my_run * 32 + own * 8);
                float4 p = in[0], q = in[1];
                v[0] = p.x; v[1] = p.y; v[2] = p.z; v[3] = p.w; v[4] = q.x; v[5] = q.y; v[6] = q.z; v[7] = q.w;
            }
            uint32_t top = 0;
            float xs = 0.0f;
            for (int k = 0; k < 8; k++) {
                top = max(top, __float_as_uint(v[k]) & 0x7fffffffu);
                xs += v[k];
            }
            top = max(top, __shfl_xor_sync(0xffffffffu, top, 1));
            top = max(top, __shfl_xor_sync(0xffffffffu, top, 2));
            xs += __shfl_xor_sync(0xffffffffu, xs, 1);
            xs += __shfl_xor_sync(0xffffffffu, xs, 2);
            float most = __uint_as_float(top), inverse = most > 1e-30f ? G_WHOLE / most : 0.0f;
            uint32_t parts[3][2] = {};
            for (int k = 0; k < 8; k++) {
                uint32_t whole = (uint32_t)__float2int_rn(v[k] * inverse);
                for (int p = 0; p < 3; p++) parts[p][k / 4] |= ((whole >> (8 * p)) & 255) << (8 * (k % 4));
            }
            for (int p = 0; p < 3; p++) {
                bytes[e][p][warp][group][2 * own] = parts[p][0];
                bytes[e][p][warp][group][2 * own + 1] = parts[p][1];
            }
            if (own == 0) {
                scales[e][warp][group] = most > 1e-30f ? most / G_WHOLE : top > 0x7f800000u ? most : 0.0f;
                xsums[e][warp][group] = xs;
            }
        }
        __syncthreads();
        for (int r = 0; r < STAGES && rstart + r < runs; r++) {
            int run_abs = rstart + r, bi = run_abs >> 3, ri = run_abs & 7;
            uint32_t a[4];
            float s_lo, m_lo, s_hi, m_hi;
            q45k_run_u32<FIVE>(dn_lo, bi, ri, own, a[0], a[2], s_lo, m_lo);
            q45k_run_u32<FIVE>(dn_hi, bi, ri, own, a[1], a[3], s_hi, m_hi);
            for (int e = 0; e < EIGHTS; e++) {
                int c[4] = {}, high[4];
                uint32_t b0 = bytes[e][2][r][group][own], b1 = bytes[e][2][r][group][own + 4];
                G_MMA("s8");
                for (int i = 0; i < 4; i++) { high[i] = c[i]; c[i] = 0; }
                b0 = bytes[e][1][r][group][own]; b1 = bytes[e][1][r][group][own + 4];
                G_MMA("u8");
                for (int i = 0; i < 4; i++) c[i] *= 256;
                b0 = bytes[e][0][r][group][own]; b1 = bytes[e][0][r][group][own + 4];
                G_MMA("u8");
                for (int i = 0; i < 4; i++) {
                    int vi = 2 * own + (i & 1);
                    float dot_q = fmaf((float)high[i], 65536.0f, (float)c[i]);
                    float sc = (i < 2 ? s_lo : s_hi) * scales[e][r][vi];
                    float mn = (i < 2 ? m_lo : m_hi) * xsums[e][r][vi];
                    acc[e][i] = fmaf(sc, dot_q, acc[e][i] - mn);
                }
            }
        }
        __syncthreads();
    }
    for (int e = 0; e < EIGHTS; e++) for (int i = 0; i < 4; i++) {
        uint32_t use = 8 * e + 2 * own + (i & 1);
        int to = i < 2 ? row_base : row_base + 8;
        if (to < rows && use < tile.count) out[(size_t)(tile.first + use) * rows + to] = acc[e][i];
    }
#endif
}

// Q6_K on Tensor Cores with the method of halves.h, since its scale changes every 16 weights. A block has 4 warps with 16 rows each. With OUTER it goes from
// the inner values of each use to its result, and `tokens` isn't used.
template <int EIGHTS, bool GATED, bool OUTER>
__global__ void grouped_halves(const uint8_t *gates, const uint8_t *ups, const Tile *tiles, const uint32_t *tokens, const float *x, float *out, int blocks, int rows,
                               uint32_t room, uint32_t n, uint32_t uses) {
#if HALVES_TENSOR
    __shared__ HalfStrip<EIGHTS> strip;
    const Tile tile = tiles[blockIdx.y];
    if (tile.slot >= room || tile.count > 8 * EIGHTS || tile.first > uses || tile.count > uses - tile.first) return;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, group = lane / 4, own = lane % 4, columns = blocks * 256;
    const int row = blockIdx.x * 64 + warp * 16 + group;
    const size_t size = (size_t)blocks * 210, start = (size_t)tile.slot * rows * size;
    const size_t upper = start + min(row, rows - 1) * size, lower = start + min(row + 8, rows - 1) * size;
    auto which = [=](int i) {
        if ((uint32_t)i >= tile.count) return -1;
        if (OUTER) return (int)(tile.first + i);
        return tokens[tile.first + i] < n ? (int)tokens[tile.first + i] : -1;
    };
    float up[EIGHTS][4] = {}, gate[EIGHTS][4] = {};
    for (int part = 0; part < 2 * blocks; part++) {
        load_halves<Q6x16>(strip, x, columns, part * 128, 2 * warp, which);
        load_halves<Q6x16>(strip, x, columns, part * 128, 2 * warp + 1, which);
        __syncthreads();
        add_halves<Q6x16>(strip, ups + upper, ups + lower, blocks, part, up);
        if (GATED) add_halves<Q6x16>(strip, gates + upper, gates + lower, blocks, part, gate);
        __syncthreads();
    }
    #pragma unroll
    for (int e = 0; e < EIGHTS; e++)
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const uint32_t use = 8 * e + 2 * own + i % 2;
            const int to = i < 2 ? row : row + 8;
            if (to >= rows || use >= tile.count) continue;
            const float u = up[e][i], g = gate[e][i];
            out[(size_t)(tile.first + use) * rows + to] = OUTER ? u : GATED ? g / (1.0f + expf(-g)) * u : clamp_squared(u);
        }
#endif
}

template <int EIGHTS, bool OUTER>
static void start_halves(const uint8_t *gates, const uint8_t *ups, const Runs &runs, int run, const uint32_t *tokens, const float *x, float *out, const Packed *it,
                         uint32_t room, uint32_t n, uint32_t uses) {
    const Tile *tiles = runs.tiles;
    for (int before = 0; before < run; before++) tiles += runs.many[before];
    if (!runs.many[run]) return;
    dim3 grid((it->rows + 63) / 64, runs.many[run]);
    if (gates) grouped_halves<EIGHTS, true, OUTER><<<grid, 128>>>(gates, ups, tiles, tokens, x, out, it->blocks, it->rows, room, n, uses);
    else grouped_halves<EIGHTS, false, OUTER><<<grid, 128>>>(nullptr, ups, tiles, tokens, x, out, it->blocks, it->rows, room, n, uses);
}
template <bool OUTER>
static cudaError_t all_halves(const uint8_t *gates, const uint8_t *ups, const Runs &runs, const uint32_t *tokens, const float *x, float *out, const Packed *it,
                              uint32_t room, uint32_t n, uint32_t uses) {
    start_halves<8, OUTER>(gates, ups, runs, 0, tokens, x, out, it, room, n, uses);
    start_halves<4, OUTER>(gates, ups, runs, 1, tokens, x, out, it, room, n, uses);
    start_halves<2, OUTER>(gates, ups, runs, 2, tokens, x, out, it, room, n, uses);
    start_halves<1, OUTER>(gates, ups, runs, 3, tokens, x, out, it, room, n, uses);
    return cudaGetLastError();
}
// RATTLE_Q6_TENSOR=0 turns them off, to compare.
static bool takes_halves(int device, const Packed *it) {
    static const char *wish = getenv("RATTLE_Q6_TENSOR");
    return it->format == 14 && it->block_len == 256 && it->block_size == 210 && has_tensor(device) && !(wish && *wish == '0');
}

template <bool FIVE, int EIGHTS>
static void start_tensor_inner(const uint8_t *gates, const uint8_t *ups, const Runs &runs, int run, const uint32_t *tokens, const float *x, float *out,
                               const Packed *it, uint32_t room, uint32_t n, uint32_t uses) {
    const Tile *tiles = runs.tiles;
    for (int before = 0; before < run; before++) tiles += runs.many[before];
    if (!runs.many[run]) return;
    dim3 grid((it->rows + 63) / 64, runs.many[run]);
    if (gates) grouped_tensor_inner<FIVE, EIGHTS, true><<<grid, 128>>>(gates, ups, tiles, tokens, x, out, it->blocks, it->rows, room, n, uses);
    else grouped_tensor_inner<FIVE, EIGHTS, false><<<grid, 128>>>(gates, ups, tiles, tokens, x, out, it->blocks, it->rows, room, n, uses);
}

template <bool FIVE, int EIGHTS>
static void start_tensor_outer(const uint8_t *downs, const Runs &runs, int run, const float *x, float *out, const Packed *it, uint32_t room, uint32_t uses) {
    const Tile *tiles = runs.tiles;
    for (int before = 0; before < run; before++) tiles += runs.many[before];
    if (!runs.many[run]) return;
    dim3 grid((it->rows + 63) / 64, runs.many[run]);
    grouped_tensor_outer<FIVE, EIGHTS><<<grid, 128>>>(downs, tiles, x, out, it->blocks, it->rows, room, uses);
}

template <int EIGHTS>
static void start_tensor_mxfp4_inner(const uint8_t *gates, const uint8_t *ups, const Runs &runs, int run, const uint32_t *tokens, const float *x, float *out,
                                     const Packed *it, uint32_t room, uint32_t n, uint32_t uses) {
    const Tile *tiles = runs.tiles;
    for (int before = 0; before < run; before++) tiles += runs.many[before];
    if (!runs.many[run]) return;
    dim3 grid((it->rows + 63) / 64, runs.many[run]);
    if (gates) grouped_tensor_mxfp4_inner<EIGHTS, true><<<grid, 128>>>(gates, ups, tiles, tokens, x, out, it->blocks, it->rows, room, n, uses);
    else grouped_tensor_mxfp4_inner<EIGHTS, false><<<grid, 128>>>(gates, ups, tiles, tokens, x, out, it->blocks, it->rows, room, n, uses);
}

template <int EIGHTS, bool TURNED = false>
static void start_tensor_mxfp4_outer(const uint8_t *downs, const Runs &runs, int run, const float *x, float *out, const Packed *it, uint32_t room, uint32_t uses) {
    const Tile *tiles = runs.tiles;
    for (int before = 0; before < run; before++) tiles += runs.many[before];
    if (!runs.many[run]) return;
    dim3 grid((it->rows + 63) / 64, runs.many[run]);
    grouped_tensor_mxfp4_outer<EIGHTS, TURNED><<<grid, 128>>>(downs, tiles, x, out, it->blocks, it->rows, room, uses);
}

template <int VECTORS>
static void start_outer_mxfp4_turned(const uint8_t *downs, const Runs &runs, int run, const float *x, float *out, const Packed *it, uint32_t room, uint32_t uses) {
    const Tile *tiles = runs.tiles;
    for (int before = 0; before < run; before++) tiles += runs.many[before];
    if (!runs.many[run]) return;
    dim3 grid((it->rows + TILE_ROWS - 1) / TILE_ROWS, runs.many[run]);
    grouped_outer_mxfp4_turned<VECTORS><<<grid, 4 * VECTORS>>>(downs, tiles, x, out, it->blocks, it->rows, room, uses);
}

template <typename Format, int VECTORS>
static void start_inner(const uint8_t *gates, const uint8_t *ups, const Runs &runs, int run, const uint32_t *tokens, const float *x, float *out,
                        const Packed *it, uint32_t room, uint32_t n, uint32_t uses) {
    const Tile *tiles = runs.tiles;
    for (int before = 0; before < run; before++) tiles += runs.many[before];
    if (!runs.many[run]) return;
    dim3 grid((it->rows + TILE_ROWS - 1) / TILE_ROWS, runs.many[run]);
    if (gates) grouped_inner<Format, VECTORS, true><<<grid, 4 * VECTORS>>>(gates, ups, tiles, tokens, x, out, it->blocks, it->rows, room, n, uses);
    else grouped_inner<Format, VECTORS, false><<<grid, 4 * VECTORS>>>(gates, ups, tiles, tokens, x, out, it->blocks, it->rows, room, n, uses);
}

template <typename Format, int VECTORS>
static void start_outer(const uint8_t *downs, const Runs &runs, int run, const float *x, float *out, const Packed *it, uint32_t room, uint32_t uses) {
    const Tile *tiles = runs.tiles;
    for (int before = 0; before < run; before++) tiles += runs.many[before];
    if (!runs.many[run]) return;
    dim3 grid((it->rows + TILE_ROWS - 1) / TILE_ROWS, runs.many[run]);
    grouped_outer<Format, VECTORS><<<grid, 4 * VECTORS>>>(downs, tiles, x, out, it->blocks, it->rows, room, uses);
}

static uint32_t inner(const Allocation *weights, const uint8_t *gates, const Packed *ups, uint32_t room, const Runs &runs, const Allocation *tokens,
                      const Allocation *x, const Allocation *out, uint32_t n, uint32_t uses) {
    REFUSE_IF(!ups->blocks || ups->blocks * ups->block_len % STRIP)
    const uint8_t *up = place<uint8_t>(weights, ups->at);
    if (has_tensor(weights->device) && (ups->format == 12 || ups->format == 13) && ups->block_len == 256) {
        if (ups->format == 12 && ups->block_size == 144) {
            start_tensor_inner<false, 8>(gates, up, runs, 0, U(tokens), F(x), F(out), ups, room, n, uses);
            start_tensor_inner<false, 4>(gates, up, runs, 1, U(tokens), F(x), F(out), ups, room, n, uses);
            start_tensor_inner<false, 2>(gates, up, runs, 2, U(tokens), F(x), F(out), ups, room, n, uses);
            start_tensor_inner<false, 1>(gates, up, runs, 3, U(tokens), F(x), F(out), ups, room, n, uses);
            return cudaGetLastError();
        }
        if (ups->format == 13 && ups->block_size == 176) {
            start_tensor_inner<true, 8>(gates, up, runs, 0, U(tokens), F(x), F(out), ups, room, n, uses);
            start_tensor_inner<true, 4>(gates, up, runs, 1, U(tokens), F(x), F(out), ups, room, n, uses);
            start_tensor_inner<true, 2>(gates, up, runs, 2, U(tokens), F(x), F(out), ups, room, n, uses);
            start_tensor_inner<true, 1>(gates, up, runs, 3, U(tokens), F(x), F(out), ups, room, n, uses);
            return cudaGetLastError();
        }
    }
    if (has_tensor(weights->device) && ups->format == 39 && ups->block_len == 32 && ups->block_size == 17) {
        start_tensor_mxfp4_inner<8>(gates, up, runs, 0, U(tokens), F(x), F(out), ups, room, n, uses);
        start_tensor_mxfp4_inner<4>(gates, up, runs, 1, U(tokens), F(x), F(out), ups, room, n, uses);
        start_tensor_mxfp4_inner<2>(gates, up, runs, 2, U(tokens), F(x), F(out), ups, room, n, uses);
        start_tensor_mxfp4_inner<1>(gates, up, runs, 3, U(tokens), F(x), F(out), ups, room, n, uses);
        return cudaGetLastError();
    }
    if (takes_halves(weights->device, ups)) return all_halves<false>(gates, up, runs, U(tokens), F(x), F(out), ups, room, n, uses);
#define ONE(Format, V, run) start_inner<Format, V>(gates, up, runs, run, U(tokens), F(x), F(out), ups, room, n, uses)
#define RUN(Format) (ONE(Format, 64, 0), ONE(Format, 32, 1), ONE(Format, 16, 2), ONE(Format, 8, 3), cudaGetLastError())
    FOR_FORMAT(ups->format, ups->block_len, ups->block_size, RUN)
#undef RUN
#undef ONE
}

extern "C" {

uint32_t shim_grouped_inner(const Allocation *weights, const Packed *gates, const Packed *ups, uint32_t room, const Allocation *tiles, uint32_t first,
                            uint32_t n64, uint32_t n32, uint32_t n16, uint32_t n8, const Allocation *tokens, const Allocation *x, const Allocation *out,
                            uint32_t n, uint32_t uses) {
    REFUSE_IF(gates->format != ups->format || gates->block_len != ups->block_len || gates->block_size != ups->block_size || gates->blocks != ups->blocks || gates->rows != ups->rows)
    START(weights)
    return inner(weights, place<uint8_t>(weights, gates->at), ups, room, {(const Tile *)tiles->address + first, {n64, n32, n16, n8}}, tokens, x, out, n, uses);
}

uint32_t shim_grouped_square(const Allocation *weights, const Packed *ups, uint32_t room, const Allocation *tiles, uint32_t first, uint32_t n64,
                             uint32_t n32, uint32_t n16, uint32_t n8, const Allocation *tokens, const Allocation *x, const Allocation *out, uint32_t n,
                             uint32_t uses) {
    START(weights)
    return inner(weights, nullptr, ups, room, {(const Tile *)tiles->address + first, {n64, n32, n16, n8}}, tokens, x, out, n, uses);
}

uint32_t shim_grouped_outer(const Allocation *weights, const Packed *downs, uint32_t room, const Allocation *tiles, uint32_t first, uint32_t n64,
                            uint32_t n32, uint32_t n16, uint32_t n8, const Allocation *x, const Allocation *out, uint32_t uses) {
    REFUSE_IF(!downs->blocks || downs->blocks * downs->block_len % STRIP)
    START(weights)
    const uint8_t *down = place<uint8_t>(weights, downs->at);
    Runs runs = {(const Tile *)tiles->address + first, {n64, n32, n16, n8}};
    if (has_tensor(weights->device) && (downs->format == 12 || downs->format == 13) && downs->block_len == 256) {
        if (downs->format == 12 && downs->block_size == 144) {
            start_tensor_outer<false, 8>(down, runs, 0, F(x), F(out), downs, room, uses);
            start_tensor_outer<false, 4>(down, runs, 1, F(x), F(out), downs, room, uses);
            start_tensor_outer<false, 2>(down, runs, 2, F(x), F(out), downs, room, uses);
            start_tensor_outer<false, 1>(down, runs, 3, F(x), F(out), downs, room, uses);
            return cudaGetLastError();
        }
        if (downs->format == 13 && downs->block_size == 176) {
            start_tensor_outer<true, 8>(down, runs, 0, F(x), F(out), downs, room, uses);
            start_tensor_outer<true, 4>(down, runs, 1, F(x), F(out), downs, room, uses);
            start_tensor_outer<true, 2>(down, runs, 2, F(x), F(out), downs, room, uses);
            start_tensor_outer<true, 1>(down, runs, 3, F(x), F(out), downs, room, uses);
            return cudaGetLastError();
        }
    }
    if (has_tensor(weights->device) && downs->format == 39 && downs->block_len == 32 && downs->block_size == 17) {
        start_tensor_mxfp4_outer<8>(down, runs, 0, F(x), F(out), downs, room, uses);
        start_tensor_mxfp4_outer<4>(down, runs, 1, F(x), F(out), downs, room, uses);
        start_tensor_mxfp4_outer<2>(down, runs, 2, F(x), F(out), downs, room, uses);
        start_tensor_mxfp4_outer<1>(down, runs, 3, F(x), F(out), downs, room, uses);
        return cudaGetLastError();
    }
    if (takes_halves(weights->device, downs)) return all_halves<true>(nullptr, down, runs, nullptr, F(x), F(out), downs, room, 0, uses);
#define ONE(Format, V, run) start_outer<Format, V>(down, runs, run, F(x), F(out), downs, room, uses)
#define RUN(Format) (ONE(Format, 64, 0), ONE(Format, 32, 1), ONE(Format, 16, 2), ONE(Format, 8, 3), cudaGetLastError())
    FOR_FORMAT(downs->format, downs->block_len, downs->block_size, RUN)
#undef RUN
#undef ONE
}

uint32_t shim_grouped_outer_turned(const Allocation *weights, const Packed *downs, uint32_t room, const Allocation *tiles, uint32_t first, uint32_t n64,
                                   uint32_t n32, uint32_t n16, uint32_t n8, const Allocation *x, const Allocation *out, uint32_t uses) {
    REFUSE_IF(downs->format != 39 || downs->block_len != 32 || downs->block_size != 17 || !downs->blocks || downs->blocks % 16 || downs->rows % 64)
    START(weights)
    const uint8_t *down = place<uint8_t>(weights, downs->at);
    Runs runs = {(const Tile *)tiles->address + first, {n64, n32, n16, n8}};
    if (has_tensor(weights->device)) {
        start_tensor_mxfp4_outer<8, true>(down, runs, 0, F(x), F(out), downs, room, uses);
        start_tensor_mxfp4_outer<4, true>(down, runs, 1, F(x), F(out), downs, room, uses);
        start_tensor_mxfp4_outer<2, true>(down, runs, 2, F(x), F(out), downs, room, uses);
        start_tensor_mxfp4_outer<1, true>(down, runs, 3, F(x), F(out), downs, room, uses);
        return cudaGetLastError();
    }
    start_outer_mxfp4_turned<64>(down, runs, 0, F(x), F(out), downs, room, uses);
    start_outer_mxfp4_turned<32>(down, runs, 1, F(x), F(out), downs, room, uses);
    start_outer_mxfp4_turned<16>(down, runs, 2, F(x), F(out), downs, room, uses);
    start_outer_mxfp4_turned<8>(down, runs, 3, F(x), F(out), downs, room, uses);
    return cudaGetLastError();
}

uint32_t shim_combine(const Allocation *results, const Allocation *places, const Allocation *shares, const Allocation *out, uint32_t n, uint32_t used,
                      uint32_t wide, uint32_t uses, uint32_t adds) {
    START(results)
    combine<<<n, 256>>>(F(results), U(places), F(shares), F(out), wide, used, uses, adds);
    return cudaGetLastError();
}

}
