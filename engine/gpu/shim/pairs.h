// Faster unpacking for kernels where 16 threads share a row. Each unpacks two of the runs of 8 weights that `unpack` in formats.h
// gives to a thread of 32: the two whose numbers differ in the bit PAIR. They lie in the same bytes, so each byte is loaded once.
// `v` is the run's number without that bit, `start` a multiple of 32. The weights have the same bits as those of `unpack`.
// The block layouts follow ggml (MIT, the ggml authors), see THIRD_PARTY_NOTICES.md.
#pragma once
#include "formats.h"

__device__ __forceinline__ float half_of(uint32_t bits) { return __half2float(__ushort_as_half((uint16_t)bits)); }
// Eight bytes from any address, in two loads. The second one is only at another place if it holds some of them.
__device__ __forceinline__ uint2 two_words(const uint8_t *at) {
    uint32_t shift = (uint32_t)(uintptr_t)at & 7, bits = 8 * (shift & 3);
    const uint2 *from = (const uint2 *)(at - shift);
    uint2 a = from[0], b = from[shift != 0];
    uint32_t x = shift & 4 ? a.y : a.x, y = shift & 4 ? b.x : a.y, z = shift & 4 ? b.y : b.x;
    return make_uint2(__funnelshift_r(x, y, bits), __funnelshift_r(y, z, bits));
}

// The formats without a way of their own.
template <typename Format> struct Pairs { static constexpr int PAIR = 0; };
// How many rows a run of 16 threads takes at once: the best of 1, 2 and 4 for an expert's first and second product, measured on both
// cards with tools/probe/expertprobe.cu (2026-12-22).
template <typename Format> struct Rows { static constexpr int INNER = 1, OUTER = 2; };
template <> struct Rows<Q6K> { static constexpr int INNER = 2, OUTER = 2; };

template <bool FIVE> struct Pairs<Q45K<FIVE>> {
    static constexpr int PAIR = 4;
    // A block starts at a multiple of 16 bytes, since its size is one.
    __device__ __forceinline__ static void unpack(const uint8_t *row, int start, int v, float *low, float *high) {
        const uint8_t *block = row + (start >> 5) * Q45K<FIVE>::size;
        int part = v >> 3, i = v & 3;
        uint4 head = *(const uint4 *)block;
        uint2 q = *(const uint2 *)(block + (FIVE ? 48 : 16) + part * 32 + i * 8), top = {};
        if (FIVE) top = *(const uint2 *)(block + 16 + i * 8);
        // Six bits for each of the two runs of 32.
        uint32_t scales, mins, by = 16 * (part & 1), a = head.y >> by, b = head.z >> by, c = head.w >> by;
        if (part < 2) {
            scales = a & 0x3f3f;
            mins = b & 0x3f3f;
        } else {
            scales = (c & 0x0f0f) | ((a >> 2) & 0x3030);
            mins = ((c >> 4) & 0x0f0f) | ((b >> 2) & 0x3030);
        }
        float scale = half_of(head.x), min = half_of(head.x >> 16);
        float s0 = scale * (float)byte_of(scales, 0), s1 = scale * (float)byte_of(scales, 1);
        float m0 = min * (float)byte_of(mins, 0), m1 = min * (float)byte_of(mins, 1);
        #pragma unroll
        for (int w = 0; w < 2; w++) {
            uint32_t word = w ? q.y : q.x, tops = (w ? top.y : top.x) >> (2 * part);
            uint32_t l = word & 0x0f0f0f0f, h = (word >> 4) & 0x0f0f0f0f;
            if (FIVE) { l |= (tops << 4) & 0x10101010; h |= (tops << 3) & 0x10101010; }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                low[4 * w + j] = s0 * (float)byte_of(l, j) - m0;
                high[4 * w + j] = s1 * (float)byte_of(h, j) - m1;
            }
        }
    }
};

template <> struct Pairs<Q6K> {
    static constexpr int PAIR = 8;
    __device__ __forceinline__ static void unpack(const uint8_t *row, int start, int v, float *low, float *high) {
        const uint8_t *block = row + (start >> 5) * Q6K::size;
        int part = v >> 4, run = (v >> 2) & 1, i = v & 3;
        uint2 q = two_words(block + part * 64 + run * 32 + i * 8), top = two_words(block + 128 + part * 32 + i * 8);
        float scale = half_at(block + 208), s0 = scale * (int8_t)block[192 + v / 2], s1 = scale * (int8_t)block[192 + v / 2 + 4];
        #pragma unroll
        for (int w = 0; w < 2; w++) {
            uint32_t word = w ? q.y : q.x, tops = (w ? top.y : top.x) >> (2 * run);
            uint32_t l = (word & 0x0f0f0f0f) | ((tops << 4) & 0x30303030), h = ((word >> 4) & 0x0f0f0f0f) | (tops & 0x30303030);
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                low[4 * w + j] = s0 * (float)(byte_of(l, j) - 32);
                high[4 * w + j] = s1 * (float)(byte_of(h, j) - 32);
            }
        }
    }
};

// The weight for the four bits of `word` from `at` on. A table in the card's constant memory took five times as long.
__device__ __forceinline__ float iq4_one(uint32_t word, int at) {
    const uint64_t table[2] = {IQ4_TABLE};
    uint32_t by = at >= 3 ? word >> (at - 3) : word << 3;
    return (float)(int8_t)(uint32_t)((by & 64 ? table[1] : table[0]) >> (by & 56));
}
template <> struct Pairs<IQ4XS> {
    static constexpr int PAIR = 2;
    __device__ __forceinline__ static void unpack(const uint8_t *row, int start, int v, float *low, float *high) {
        const uint8_t *block = row + (start >> 5) * IQ4XS::size;
        int run = v >> 2;
        // The scale, 16 bits with the upper two of each run's six, and 32 with the lower four.
        uint2 head = *(const uint2 *)block, q = *(const uint2 *)(block + 8 + run * 16 + (v & 1) * 8);
        int bits = ((head.y >> (4 * run)) & 15) | ((head.x >> (16 + 2 * run)) & 3) << 4;
        float scale = half_of(head.x) * (bits - 32);
        #pragma unroll
        for (int w = 0; w < 2; w++) {
            uint32_t word = w ? q.y : q.x;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                low[4 * w + j] = scale * iq4_one(word, 8 * j);
                high[4 * w + j] = scale * iq4_one(word, 8 * j + 4);
            }
        }
    }
};

// The sum over the 16 threads that share a row, and over both sums of each, as `warp_sum` adds those of 32 threads.
template <int PAIR> __device__ __forceinline__ float pair_sum(float low, float high) {
    float sum = low;
    #pragma unroll
    for (int far = 16; far; far >>= 1) {
        if (far == PAIR) { sum += high; continue; }
        int by = far > PAIR ? far / 2 : far;
        sum += __shfl_xor_sync(0xffffffffu, sum, by);
        if (far > PAIR) high += __shfl_xor_sync(0xffffffffu, high, by);
    }
    return sum;
}
// The number of a thread's first run, from its place among the 16.
template <int PAIR> __device__ __forceinline__ int run_of(int place) { return (place & (PAIR - 1)) | (place & ~(PAIR - 1)) << 1; }
// Adds the products of 8 weights with their inputs.
__device__ __forceinline__ float eight(const float *w, float4 a, float4 b, float sum) {
    sum = fmaf(w[3], a.w, fmaf(w[2], a.z, fmaf(w[1], a.y, fmaf(w[0], a.x, sum))));
    return fmaf(w[7], b.w, fmaf(w[6], b.z, fmaf(w[5], b.y, fmaf(w[4], b.x, sum))));
}
