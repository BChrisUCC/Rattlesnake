// One vector times a matrix in the formats of 256 weights a block that aren't Q4_K, Q6_K or Q8_0. Each lane reads the bytes of 32 weights of a block at
// once, and a warp several blocks. As in `multiply_q4k_one`, a weight's bits go into a float from 1 to 2 without a conversion, so a sum has the form
// a * sum(f * x) + b * sum(x), and sum(x) serves all rows of the warp. All values here fit into the 7 bits that this leaves.
#pragma once
#include "formats.h"
#include "readers.h"

// Eight bytes from an even address. It reads up to 10 bytes from there on.
__device__ __forceinline__ uint2 eight_at(const uint8_t *at) {
    const uint32_t odd = (uint32_t)(uintptr_t)at & 2;
    const uint32_t *from = (const uint32_t *)(at - odd);
    const uint32_t a = from[0], b = from[1], c = odd ? from[2] : 0;
    return make_uint2(__funnelshift_r(a, b, 8 * odd), __funnelshift_r(b, c, 8 * odd));
}
// The same for four bytes.
__device__ __forceinline__ uint32_t four_at(const uint8_t *at) { const uint16_t *own = (const uint16_t *)at; return own[0] | (uint32_t)own[1] << 16; }

__device__ __forceinline__ float dot_placed(uint32_t f, float4 x, float sum) {
    return fmaf(placed(f, 3), x.w, fmaf(placed(f, 2), x.z, fmaf(placed(f, 1), x.y, fmaf(placed(f, 0), x.x, sum))));
}

// A lane's part: LANES of them share a block. `x` are its 32 inputs as 8 fours, four runs of 8, and `sum` has the sum of each run.
// `at` tells where in the block a run of 8 starts.
struct Q2Lane {
    static constexpr int LANES = 8, size = 84;
    __device__ __forceinline__ static int at(int lane, int run) { return (lane >> 2) * 128 + run * 32 + (lane & 3) * 8; }
    __device__ __forceinline__ static float add(const uint8_t *block, int lane, const float4 *x, const float *sum) {
        const int part = lane >> 2, i = lane & 3;
        const uint32_t *words = (const uint32_t *)block;
        const uint2 own = make_uint2(words[2 * part], words[2 * part + 1]);
        const uint2 q = make_uint2(words[4 + 8 * part + 2 * i], words[5 + 8 * part + 2 * i]);
        const uint32_t both = words[20];
        const float scale = half_of(both), min = half_of(both >> 16);
        float out = 0.0f;
        #pragma unroll
        for (int run = 0; run < 4; run++) {
            const uint32_t s = ((run < 2 ? own.x : own.y) >> (16 * (run & 1) + 8 * (i >> 1))) & 255;
            const uint32_t a = ((q.x >> (2 * run)) & 0x03030303u) << 5 | 0x80808080u, b = ((q.y >> (2 * run)) & 0x03030303u) << 5 | 0x80808080u;
            const float by = 4.0f * scale * (float)(s & 15);
            out = fmaf(by, dot_placed(b, x[2 * run + 1], dot_placed(a, x[2 * run], 0.0f)), fmaf(-fmaf(min, (float)(s >> 4), by), sum[run], out));
        }
        return out;
    }
};

struct Q3Lane {
    static constexpr int LANES = 8, size = 110;
    __device__ __forceinline__ static int at(int lane, int run) { return (lane >> 2) * 128 + run * 32 + (lane & 3) * 8; }
    __device__ __forceinline__ static float add(const uint8_t *block, int lane, const float4 *x, const float *sum) {
        const int part = lane >> 2, i = lane & 3;
        const uint2 top = eight_at(block + 8 * i), q = eight_at(block + 32 + 32 * part + 8 * i), low = eight_at(block + 96);
        const uint32_t high = four_at(block + 104) >> (4 * part);
        const float scale = 8.0f * half_at(block + 108);
        float out = 0.0f;
        #pragma unroll
        for (int run = 0; run < 4; run++) {
            // The scale's number in this half of the block is 2 * run + i / 2.
            const uint32_t bottom = ((run < 2 ? low.x : low.y) >> (16 * (run & 1) + 8 * (i >> 1) + 4 * part)) & 15;
            const uint32_t more = (high >> (16 * (run & 1) + 8 * (i >> 1) + 2 * (run >> 1))) & 3;
            const uint32_t a = ((q.x >> (2 * run)) & 0x03030303u) << 4 | ((top.x >> (4 * part + run)) & 0x01010101u) << 6 | 0x80808080u;
            const uint32_t b = ((q.y >> (2 * run)) & 0x03030303u) << 4 | ((top.y >> (4 * part + run)) & 0x01010101u) << 6 | 0x80808080u;
            out = fmaf(scale * (float)((int)(bottom | more << 4) - 32), fmaf(-1.5f, sum[run], dot_placed(b, x[2 * run + 1], dot_placed(a, x[2 * run], 0.0f))), out);
        }
        return out;
    }
};

struct Q5Lane {
    static constexpr int LANES = 8, size = 176;
    // Two runs of 32 at the same bytes, and two places in each.
    __device__ __forceinline__ static int at(int lane, int run) { return (lane >> 1) * 64 + (run >> 1) * 32 + (lane & 1) * 16 + (run & 1) * 8; }
    __device__ __forceinline__ static float add(const uint8_t *block, int lane, const float4 *x, const float *sum) {
        const int p = lane >> 1;
        const uint4 head = *(const uint4 *)block, tops = ((const uint4 *)(block + 16))[lane & 1], q = ((const uint4 *)(block + 48))[2 * p + (lane & 1)];
        uint32_t scales, mins;
        six_bits(head, p, scales, mins);
        const float scale = half_of(head.x) * 32.0f, min = half_of(head.x >> 16);
        float out = 0.0f;
        #pragma unroll
        for (int half = 0; half < 2; half++) {
            const float s = scale * (float)byte_of(scales, half), m = fmaf(min, (float)byte_of(mins, half), s);
            float dot = 0.0f;
            const uint32_t words[4] = {q.x, q.y, q.z, q.w}, more[4] = {tops.x, tops.y, tops.z, tops.w};
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                const uint32_t f = ((words[w] >> (4 * half)) & 0x0f0f0f0fu) << 2 | ((more[w] >> (2 * p + half)) & 0x01010101u) << 6 | 0x80808080u;
                dot = dot_placed(f, x[4 * half + w], dot);
            }
            out = fmaf(s, dot, fmaf(-m, sum[2 * half] + sum[2 * half + 1], out));
        }
        return out;
    }
};

// Four bytes of 64 plus or minus a size below 64, by four signs.
__device__ __forceinline__ uint32_t with_signs(uint32_t sizes, uint32_t signs) {
    const uint32_t minus = ((signs & 15) * 0x00204081u & 0x01010101u) * 255u;
    return (0x40404040u + (sizes & ~minus) - (sizes & minus)) | 0x80808080u;
}
__device__ __forceinline__ float dot_signed(uint32_t low, uint32_t high, uint32_t signs, const float4 *x, float sum) {
    return fmaf(-1.5f, sum, dot_placed(with_signs(high, signs >> 4), x[1], dot_placed(with_signs(low, signs), x[0], 0.0f)));
}

// The formats with grids: a lane has 32 weights in a row, and the four runs of 8 are next to each other.
template <typename Own> struct GridLane {
    static constexpr int LANES = 8, size = Own::size;
    __device__ __forceinline__ static int at(int lane, int run) { return lane * 32 + run * 8; }
    __device__ __forceinline__ static float add(const uint8_t *block, int lane, const float4 *x, const float *sum) { return Own::add(block, lane, x, sum); }
};

struct I2XXS {
    static constexpr int size = 66;
    __device__ __forceinline__ static float add(const uint8_t *block, int lane, const float4 *x, const float *sum) {
        const uint32_t own = four_at(block + 2 + 8 * lane), more = four_at(block + 6 + 8 * lane);
        const float scale = half_at(block) * 16.0f * (float)(2 * (more >> 28) + 1);
        float out = 0.0f;
        uint64_t sizes[4];
        #pragma unroll
        for (int run = 0; run < 4; run++) sizes[run] = IQ2_XXS_GRID[byte_of(own, run)];
        #pragma unroll
        for (int run = 0; run < 4; run++) out += dot_signed((uint32_t)sizes[run], (uint32_t)(sizes[run] >> 32), even_signs(more >> (7 * run)), x + 2 * run, sum[run]);
        return scale * out;
    }
};

struct I2XS {
    static constexpr int size = 74;
    __device__ __forceinline__ static float add(const uint8_t *block, int lane, const float4 *x, const float *sum) {
        const uint16_t *own = (const uint16_t *)(block + 2 + 8 * lane);
        const uint32_t q[4] = {own[0], own[1], own[2], own[3]}, numbers = block[66 + lane];
        const float scale = half_at(block) * 16.0f;
        float out = 0.0f;
        uint64_t sizes[4];
        #pragma unroll
        for (int run = 0; run < 4; run++) sizes[run] = IQ2_XS_GRID[q[run] & 511];
        #pragma unroll
        for (int run = 0; run < 4; run++)
            out = fmaf((float)(2 * ((numbers >> (4 * (run >> 1))) & 15) + 1), dot_signed((uint32_t)sizes[run], (uint32_t)(sizes[run] >> 32), even_signs(q[run] >> 9), x + 2 * run, sum[run]), out);
        return scale * out;
    }
};

struct I2S {
    static constexpr int size = 82;
    __device__ __forceinline__ static float add(const uint8_t *block, int lane, const float4 *x, const float *sum) {
        const uint32_t own = four_at(block + 2 + 4 * lane), signs = four_at(block + 34 + 4 * lane), tops = block[66 + lane], numbers = block[74 + lane];
        const float scale = half_at(block) * 16.0f;
        float out = 0.0f;
        uint64_t sizes[4];
        #pragma unroll
        for (int run = 0; run < 4; run++) sizes[run] = IQ2_S_GRID[byte_of(own, run) | ((tops >> (2 * run)) & 3) << 8];
        #pragma unroll
        for (int run = 0; run < 4; run++)
            out = fmaf((float)(2 * ((numbers >> (4 * (run >> 1))) & 15) + 1), dot_signed((uint32_t)sizes[run], (uint32_t)(sizes[run] >> 32), byte_of(signs, run), x + 2 * run, sum[run]), out);
        return scale * out;
    }
};

struct I3XXS {
    static constexpr int size = 98;
    __device__ __forceinline__ static float add(const uint8_t *block, int lane, const float4 *x, const float *sum) {
        const uint2 own = eight_at(block + 2 + 8 * lane);
        const uint32_t more = four_at(block + 66 + 4 * lane);
        const float scale = half_at(block) * 32.0f * (float)(2 * (more >> 28) + 1);
        float out = 0.0f;
        uint32_t sizes[8];
        #pragma unroll
        for (int k = 0; k < 8; k++) sizes[k] = IQ3_XXS_GRID[byte_of(k < 4 ? own.x : own.y, k & 3)];
        #pragma unroll
        for (int run = 0; run < 4; run++) out += dot_signed(sizes[2 * run], sizes[2 * run + 1], even_signs(more >> (7 * run)), x + 2 * run, sum[run]);
        return scale * out;
    }
};

struct I3S {
    static constexpr int size = 110;
    __device__ __forceinline__ static float add(const uint8_t *block, int lane, const float4 *x, const float *sum) {
        const uint2 own = eight_at(block + 2 + 8 * lane);
        const uint32_t tops = block[66 + lane], signs = four_at(block + 74 + 4 * lane), number = (block[106 + (lane >> 1)] >> (4 * (lane & 1))) & 15;
        const float scale = half_at(block) * 128.0f * (float)(2 * number + 1);
        float out = 0.0f;
        uint32_t sizes[8];
        #pragma unroll
        for (int k = 0; k < 8; k++) sizes[k] = IQ3_S_GRID[byte_of(k < 4 ? own.x : own.y, k & 3) | ((tops >> k) & 1) << 8];
        #pragma unroll
        for (int run = 0; run < 4; run++) out += dot_signed(sizes[2 * run], sizes[2 * run + 1], byte_of(signs, run), x + 2 * run, sum[run]);
        return scale * out;
    }
};

// Eight weights of -1, 0 or 1 as 64 plus 8 times each.
__device__ __forceinline__ float dot_thirds(uint64_t own, const float4 *x, float sum) {
    const uint32_t low = (uint32_t)own, high = (uint32_t)(own >> 32), ones = 0x01010101u;
    const uint32_t a = 0xc0c0c0c0u + 8 * (low & ~(low >> 7) & ones) - 8 * ((low >> 7) & ones), b = 0xc0c0c0c0u + 8 * (high & ~(high >> 7) & ones) - 8 * ((high >> 7) & ones);
    return fmaf(-1.5f, sum, dot_placed(b, x[1], dot_placed(a, x[0], 0.0f)));
}

struct I1S {
    static constexpr int size = 50;
    __device__ __forceinline__ static float add(const uint8_t *block, int lane, const float4 *x, const float *sum) {
        const uint32_t own = four_at(block + 2 + 4 * lane), more = two_at(block + 34 + 2 * lane);
        uint64_t sizes[4];
        #pragma unroll
        for (int run = 0; run < 4; run++) sizes[run] = IQ1_GRID[byte_of(own, run) | ((more >> (3 * run)) & 7) << 8];
        float out = 0.0f;
        #pragma unroll
        for (int run = 0; run < 4; run++) out += dot_thirds(sizes[run], x + 2 * run, sum[run]);
        const float all = (sum[0] + sum[1]) + (sum[2] + sum[3]);
        return half_at(block) * 0.125f * (float)(2 * ((more >> 12) & 7) + 1) * fmaf(128.0f, out, more >> 15 ? -all : all);
    }
};

struct I1M {
    static constexpr int size = 56;
    __device__ __forceinline__ static float add(const uint8_t *block, int lane, const float4 *x, const float *sum) {
        const uint32_t own = four_at(block + 4 * lane), tops = two_at(block + 32 + 2 * lane);
        const uint2 last = eight_at(block + 48);
        const uint32_t scale = (last.x >> 12 & 15) | (last.x >> 24 & 240) | (last.y >> 4 & 0xf00) | (last.y >> 16 & 0xf000);
        const uint32_t numbers = ((lane & 4 ? last.y : last.x) >> (16 * ((lane >> 1) & 1))) >> (6 * (lane & 1));
        uint64_t sizes[4];
        #pragma unroll
        for (int run = 0; run < 4; run++) sizes[run] = IQ1_GRID[byte_of(own, run) | ((tops >> (4 * run)) & 7) << 8];
        float out = 0.0f;
        #pragma unroll
        for (int run = 0; run < 4; run++) {
            const float one = fmaf(128.0f, dot_thirds(sizes[run], x + 2 * run, sum[run]), (tops >> (4 * run + 3)) & 1 ? -sum[run] : sum[run]);
            out = fmaf((float)(2 * ((numbers >> (3 * (run >> 1))) & 7) + 1), one, out);
        }
        return half_from(scale) * 0.125f * out;
    }
};

struct Q4XLane {
    static constexpr int LANES = 8, size = 136;
    __device__ __forceinline__ static int at(int lane, int run) { return lane * 32 + run * 8; }
    __device__ __forceinline__ static float add(const uint8_t *block, int lane, const float4 *x, const float *) {
        const uint2 head = *(const uint2 *)block, a = ((const uint2 *)block)[1 + 2 * lane], b = ((const uint2 *)block)[2 + 2 * lane];
        const uint32_t bottom = (head.y >> (4 * lane)) & 15, top = (head.x >> (16 + 2 * lane)) & 3;
        const uint32_t words[4] = {a.x, a.y, b.x, b.y};
        float out = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; w++) {
            const uint32_t q = words[w & 3] >> (w & 4);
            const float4 in = x[w];
            out = fmaf((float)table(q), in.x, out);
            out = fmaf((float)table(q >> 8), in.y, out);
            out = fmaf((float)table(q >> 16), in.z, out);
            out = fmaf((float)table(q >> 24), in.w, out);
        }
        return half_of(head.x) * (float)((int)(bottom | top << 4) - 32) * out;
    }
    template <uint64_t LOW, uint64_t HIGH> __device__ __forceinline__ static int of(uint32_t q) { return (int8_t)((q & 8 ? HIGH : LOW) >> (8 * (q & 7))); }
    __device__ __forceinline__ static int table(uint32_t q) { return of<IQ4_TABLE>(q); }
};

// ROWS rows a warp and 4 warps a block, for VECTORS vectors. The compiler reads and unpacks the weights once for all of them.
template <typename Lane, int ROWS, int VECTORS>
__global__ void multiply_lanes(const uint8_t *__restrict__ weights, int blocks, int rows, const float *__restrict__ x, float *__restrict__ y) {
    constexpr int ACROSS = 32 / Lane::LANES;
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, row = (blockIdx.x * 4 + warp) * ROWS, mine = lane % Lane::LANES;
    if (row >= rows) return;
    const int many = min(rows - row, ROWS);
    const size_t size = (size_t)blocks * Lane::size, columns = (size_t)blocks * 256;
    // Rows past the end repeat the last one, and their results are dropped.
    const uint8_t *own[ROWS];
    #pragma unroll
    for (int k = 0; k < ROWS; k++) own[k] = weights + (row + min(k, many - 1)) * size;
    float sums[ROWS][VECTORS] = {};
    for (int at = lane / Lane::LANES; at < blocks; at += ACROSS) {
        float4 in[VECTORS][8];
        float sum[VECTORS][4];
        #pragma unroll
        for (int v = 0; v < VECTORS; v++)
            #pragma unroll
            for (int run = 0; run < 4; run++) {
                const float4 *from = (const float4 *)(x + v * columns + (size_t)at * 256 + Lane::at(mine, run));
                in[v][2 * run] = from[0];
                in[v][2 * run + 1] = from[1];
            }
        #pragma unroll
        for (int v = 0; v < VECTORS; v++)
            #pragma unroll
            for (int run = 0; run < 4; run++) {
                const float4 a = in[v][2 * run], b = in[v][2 * run + 1];
                sum[v][run] = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
            }
        #pragma unroll
        for (int k = 0; k < ROWS; k++)
            #pragma unroll
            for (int v = 0; v < VECTORS; v++) sums[k][v] += Lane::add(own[k] + (size_t)at * Lane::size, mine, in[v], sum[v]);
    }
    #pragma unroll
    for (int k = 0; k < ROWS; k++) {
        if (k >= many) continue;
        #pragma unroll
        for (int v = 0; v < VECTORS; v++) {
            for (int far = 16; far; far >>= 1) sums[k][v] += __shfl_xor_sync(0xffffffffu, sums[k][v], far);
            if (!lane) y[(size_t)v * rows + row + k] = sums[k][v];
        }
    }
}

template <typename Lane, int ROWS, int VECTORS>
static void start_lanes(const uint8_t *w, uint64_t blocks, uint64_t rows, const float *in, float *out) {
    multiply_lanes<Lane, ROWS, VECTORS><<<(rows + 4 * ROWS - 1) / (4 * ROWS), 128>>>(w, blocks, rows, in, out);
}
// ROWS is the best of 1, 2, 4 and 8 for one vector, measured with tests/gpu:rows speed for 6656 rows of 6656 weights (2026-12-24).
template <typename Lane, int ROWS>
static cudaError_t lanes(const uint8_t *w, uint64_t blocks, uint64_t rows, const float *in, float *out, uint64_t count) {
    while (count) {
        const uint64_t take = count >= 4 ? 4 : count >= 2 ? 2 : 1;
        if (take == 4) start_lanes<Lane, 4, 4>(w, blocks, rows, in, out);
        else if (take == 2) start_lanes<Lane, ROWS < 4 ? ROWS : 4, 2>(w, blocks, rows, in, out);
        else start_lanes<Lane, ROWS, 1>(w, blocks, rows, in, out);
        in += take * blocks * 256;
        out += take * rows;
        count -= take;
    }
    return cudaGetLastError();
}
