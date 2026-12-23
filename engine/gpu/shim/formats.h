// The packed formats on a card. `unpack` gives 8 weights of a row, starting at the weight 8 * g.
// 32 neighbouring threads read neighbouring bytes, so a warp loads whole cache lines.
#pragma once
#include <cuda_fp16.h>
#include <stdint.h>

// Four bytes from any address. It reads the second word only if it holds some of them.
__device__ __forceinline__ uint32_t word(const uint8_t *at) {
    uint32_t shift = (uint32_t)(uintptr_t)at & 3;
    const uint32_t *words = (const uint32_t *)(at - shift);
    return shift ? __funnelshift_r(words[0], words[1], 8 * shift) : words[0];
}
__device__ __forceinline__ float half_at(const uint8_t *at) { return __half2float(__ushort_as_half(*(const uint16_t *)at)); }
__device__ __forceinline__ int byte_of(uint32_t word, int i) { return (word >> (8 * i)) & 255; }

// The scale and the minimum of one run of 32.
__device__ __forceinline__ void scale_and_min(const uint8_t *s, int run, float &scale, float &min) {
    int a, b;
    if (run < 4) {
        a = s[run] & 63;
        b = s[run + 4] & 63;
    } else {
        a = (s[run + 4] & 15) | ((s[run - 4] >> 6) << 4);
        b = (s[run + 4] >> 4) | ((s[run] >> 6) << 4);
    }
    scale *= a;
    min *= b;
}

template <bool FIVE> struct Q45K {
    static constexpr int len = 256, size = FIVE ? 176 : 144;
    __device__ __forceinline__ static void unpack(const uint8_t *row, int blocks, int g, float *out) {
        const uint8_t *block = row + (g >> 5) * size;
        int in = g & 31, part = in >> 3, upper = (in >> 2) & 1, i = in & 3;
        float scale = half_at(block), min = half_at(block + 2);
        scale_and_min(block + 4, 2 * part + upper, scale, min);
        const uint32_t *words = (const uint32_t *)(block + (FIVE ? 48 : 16) + part * 32 + i * 8);
        const uint32_t *tops = (const uint32_t *)(block + 16 + i * 8);
        for (int w = 0; w < 2; w++) {
            uint32_t q = (words[w] >> (4 * upper)) & 0x0f0f0f0f;
            if (FIVE) q |= ((tops[w] >> (2 * part + upper)) & 0x01010101) << 4;
            for (int j = 0; j < 4; j++) out[4 * w + j] = scale * byte_of(q, j) - min;
        }
    }
};

struct Q6K {
    static constexpr int len = 256, size = 210;
    __device__ __forceinline__ static void unpack(const uint8_t *row, int blocks, int g, float *out) {
        const uint8_t *block = row + (g >> 5) * size;
        int in = g & 31, part = in >> 4, run = (in >> 2) & 3, i = in & 3;
        float scale = half_at(block + 208) * (int8_t)block[192 + in / 2];
        for (int w = 0; w < 2; w++) {
            uint32_t q = (word(block + part * 64 + (run & 1) * 32 + i * 8 + 4 * w) >> (run & 2 ? 4 : 0)) & 0x0f0f0f0f;
            q |= ((word(block + 128 + part * 32 + i * 8 + 4 * w) >> (2 * run)) & 0x03030303) << 4;
            for (int j = 0; j < 4; j++) out[4 * w + j] = scale * (byte_of(q, j) - 32);
        }
    }
};

// 16 signed bytes, as two words of 64 bits.
template <uint64_t LOW, uint64_t HIGH>
__device__ __forceinline__ void looked_up(const uint8_t *bytes, int upper, float scale, float *out) {
    for (int w = 0; w < 2; w++) {
        uint32_t q = word(bytes + 4 * w) >> (4 * upper);
        for (int j = 0; j < 4; j++) {
            int at = (q >> (8 * j)) & 15;
            out[4 * w + j] = scale * (int8_t)((at < 8 ? LOW : HIGH) >> (8 * (at & 7)));
        }
    }
}
// -127, -104, -83, -65, -49, -35, -22, -10, then 1, 13, 25, 38, 53, 69, 89 and 113.
#define IQ4_TABLE 0xf6eaddcfbfad9881ull, 0x7159453526190d01ull
// Twice 0, 0.5, 1, 1.5, 2, 3, 4 and 6, and the same below zero.
#define MXFP4_TABLE 0x0c08060403020100ull, 0xf4f8fafcfdfeff00ull

struct IQ4XS {
    static constexpr int len = 256, size = 136;
    __device__ __forceinline__ static void unpack(const uint8_t *row, int blocks, int g, float *out) {
        const uint8_t *block = row + (g >> 5) * size;
        int in = g & 31, run = in >> 2, upper = (in >> 1) & 1;
        int bottom = (block[4 + run / 2] >> (4 * (run & 1))) & 15, top = (block[2 + run / 4] >> (2 * (run & 3))) & 3;
        looked_up<IQ4_TABLE>(block + 8 + run * 16 + (in & 1) * 8, upper, half_at(block) * ((bottom | top << 4) - 32), out);
    }
};

struct IQ4NL {
    static constexpr int len = 32, size = 18;
    __device__ __forceinline__ static void unpack(const uint8_t *row, int blocks, int g, float *out) {
        const uint8_t *block = row + (g >> 2) * size;
        looked_up<IQ4_TABLE>(block + 2 + (g & 1) * 8, (g >> 1) & 1, half_at(block), out);
    }
};

struct MXFP4 {
    static constexpr int len = 32, size = 17;
    __device__ __forceinline__ static void unpack(const uint8_t *row, int blocks, int g, float *out) {
        const uint8_t *block = row + (g >> 2) * size;
        uint32_t e = *block;
        float scale = __uint_as_float(e < 2 ? 0x00200000u * (e + 1) : (e - 1) << 23);
        looked_up<MXFP4_TABLE>(block + 1 + (g & 1) * 8, (g >> 1) & 1, scale, out);
    }
};

struct Q80 {
    static constexpr int len = 32, size = 34;
    __device__ __forceinline__ static void unpack(const uint8_t *row, int blocks, int g, float *out) {
        const uint8_t *block = row + (g >> 2) * size;
        float scale = half_at(block);
        for (int w = 0; w < 2; w++) {
            uint32_t q = word(block + 2 + (g & 3) * 8 + 4 * w);
            for (int j = 0; j < 4; j++) out[4 * w + j] = scale * (int8_t)(q >> (8 * j));
        }
    }
};

// Q8_0 with all numbers of a row first and then all its scales, so that every load is aligned. It takes the same bytes.
struct Q80Split {
    static constexpr int len = 32, size = 34;
    __device__ __forceinline__ static void unpack(const uint8_t *row, int blocks, int g, float *out) {
        float scale = half_at(row + blocks * 32 + (g >> 2) * 2);
        uint2 q = ((const uint2 *)row)[g];
        for (int j = 0; j < 4; j++) out[j] = scale * (int8_t)(q.x >> (8 * j));
        for (int j = 0; j < 4; j++) out[4 + j] = scale * (int8_t)(q.y >> (8 * j));
    }
};

struct F32 {
    static constexpr int len = 8, size = 32;
    __device__ __forceinline__ static void unpack(const uint8_t *row, int blocks, int g, float *out) {
        for (int j = 0; j < 8; j++) out[j] = ((const float *)row)[8 * g + j];
    }
};
// The same with two loads of 16 bytes for eight of 4, for rows at multiples of 16 bytes. On the P100 (sm_60) that takes 13 to 32% less time
// (tools/probe/lastprobe.cu, 2026-12-23).
struct F32Fours {
    static constexpr int len = 8, size = 32;
    __device__ __forceinline__ static void unpack(const uint8_t *row, int, int g, float *out) {
        float4 a = ((const float4 *)row)[2 * g], b = ((const float4 *)row)[2 * g + 1];
        out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w; out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
    }
};
struct F16 {
    static constexpr int len = 8, size = 16;
    __device__ __forceinline__ static void unpack(const uint8_t *row, int blocks, int g, float *out) {
        for (int j = 0; j < 8; j++) out[j] = half_at(row + 16 * g + 2 * j);
    }
};
struct BF16 {
    static constexpr int len = 8, size = 16;
    __device__ __forceinline__ static void unpack(const uint8_t *row, int blocks, int g, float *out) {
        for (int j = 0; j < 8; j++) out[j] = __uint_as_float((uint32_t)((const uint16_t *)row)[8 * g + j] << 16);
    }
};

// Calls WITH(Format) for a format's ggml number, or 108 for the split Q8_0, and gives an error for any other, or if the block is another one.
#define FOR_FORMAT(number, block_len, block_size, WITH)                                                        \
    switch (number) {                                                                                          \
        FORMAT_CASE(0, F32, block_len, block_size, WITH)                                                       \
        FORMAT_CASE(1, F16, block_len, block_size, WITH)                                                       \
        FORMAT_CASE(30, BF16, block_len, block_size, WITH)                                                     \
        FORMAT_CASE(8, Q80, block_len, block_size, WITH)                                                       \
        FORMAT_CASE(108, Q80Split, block_len, block_size, WITH)                                                \
        FORMAT_CASE(12, Q45K<false>, block_len, block_size, WITH)                                              \
        FORMAT_CASE(13, Q45K<true>, block_len, block_size, WITH)                                               \
        FORMAT_CASE(14, Q6K, block_len, block_size, WITH)                                                      \
        FORMAT_CASE(20, IQ4NL, block_len, block_size, WITH)                                                    \
        FORMAT_CASE(23, IQ4XS, block_len, block_size, WITH)                                                    \
        FORMAT_CASE(39, MXFP4, block_len, block_size, WITH)                                                    \
    }                                                                                                          \
    return cudaErrorInvalidValue;
#define FORMAT_CASE(id, Format, block_len, block_size, WITH)                                                   \
    case id:                                                                                                   \
        if (block_len != Format::len || block_size != Format::size) return cudaErrorInvalidValue;              \
        return WITH(Format);
