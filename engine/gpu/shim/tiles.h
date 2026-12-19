// Products of 64 rows with up to 64 vectors at a time, for reading many tokens at once.
//
// A block unpacks a strip of 32 columns of its rows into the memory that its threads share, and puts the same 32 numbers of
// each vector beside it. Then each thread multiplies 4 rows with 4 vectors. So a weight is unpacked once for up to 64 vectors,
// and almost all of the time goes into multiplying. Both cards do this in FP32.
#pragma once
#include "formats.h"

static constexpr int TILE_ROWS = 64, STRIP = 32;

template <int VECTORS> struct Strip {
    float w[STRIP][TILE_ROWS], x[STRIP][VECTORS];
};

// For a block of 4 * VECTORS threads. Puts 32 columns from `start` on of rows `first` to `first + 63` into the strip. Rows past the end are 0.
template <typename Format, int VECTORS>
__device__ __forceinline__ void load_rows(Strip<VECTORS> &strip, const uint8_t *weights, int blocks, int rows, int first, int start) {
    for (int at = threadIdx.x; at < TILE_ROWS * STRIP / 8; at += 4 * VECTORS) {
        int row = at % TILE_ROWS, part = at / TILE_ROWS;
        float v[8] = {};
        if (first + row < rows) Format::unpack(weights + (size_t)(first + row) * blocks * Format::size, blocks, start / 8 + part, v);
        for (int j = 0; j < 8; j++) strip.w[8 * part + j][row] = v[j];
    }
}

// The same for the vectors. `which(i)` is the place of the block's vector i among all, or negative for none.
template <int VECTORS, typename Which>
__device__ __forceinline__ void load_vectors(Strip<VECTORS> &strip, const float *x, int columns, int start, Which which) {
    int i = threadIdx.x % VECTORS, part = threadIdx.x / VECTORS;
    int from = which(i);
    float4 a = {}, b = {};
    if (from >= 0) {
        const float4 *in = (const float4 *)(x + (size_t)from * columns + start + 8 * part);
        a = in[0];
        b = in[1];
    }
    strip.x[8 * part][i] = a.x; strip.x[8 * part + 1][i] = a.y; strip.x[8 * part + 2][i] = a.z; strip.x[8 * part + 3][i] = a.w;
    strip.x[8 * part + 4][i] = b.x; strip.x[8 * part + 5][i] = b.y; strip.x[8 * part + 6][i] = b.z; strip.x[8 * part + 7][i] = b.w;
}

// Adds a strip's products to the thread's 16 sums: sums[4 * r + i] is for row 4 * (thread % 16) + r and vector 4 * (thread / 16) + i.
// The strip is added up on its own first, since one long chain of thousands of products would round much more.
template <int VECTORS> __device__ __forceinline__ void add_strip(const Strip<VECTORS> &strip, float *sums) {
    int rows = threadIdx.x % 16, vectors = threadIdx.x / 16;
    float part[16] = {};
    for (int k = 0; k < STRIP; k++) {
        float4 w = ((const float4 *)strip.w[k])[rows], x = ((const float4 *)strip.x[k])[vectors];
        part[0] = fmaf(w.x, x.x, part[0]); part[1] = fmaf(w.x, x.y, part[1]); part[2] = fmaf(w.x, x.z, part[2]); part[3] = fmaf(w.x, x.w, part[3]);
        part[4] = fmaf(w.y, x.x, part[4]); part[5] = fmaf(w.y, x.y, part[5]); part[6] = fmaf(w.y, x.z, part[6]); part[7] = fmaf(w.y, x.w, part[7]);
        part[8] = fmaf(w.z, x.x, part[8]); part[9] = fmaf(w.z, x.y, part[9]); part[10] = fmaf(w.z, x.z, part[10]); part[11] = fmaf(w.z, x.w, part[11]);
        part[12] = fmaf(w.w, x.x, part[12]); part[13] = fmaf(w.w, x.y, part[13]); part[14] = fmaf(w.w, x.z, part[14]); part[15] = fmaf(w.w, x.w, part[15]);
    }
    for (int i = 0; i < 16; i++) sums[i] += part[i];
}
