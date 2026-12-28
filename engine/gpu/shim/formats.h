// The packed formats on a card. `unpack` gives 8 weights of a row, starting at the weight 8 * g.
// 32 neighbouring threads read neighbouring bytes, so a warp loads whole cache lines.
// The block layouts follow ggml (MIT, the ggml authors), see THIRD_PARTY_NOTICES.md.
#pragma once
#include <cuda_fp16.h>
#include <stdint.h>
#include "grids.h"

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

// The first 16 bytes of a block of Q4_K or Q5_K: the scales and minima of the two runs of 32 in part `p` (0 to 3), as whole numbers of 6 bits.
__device__ __forceinline__ void six_bits(const uint4 &head, int p, uint32_t &scales, uint32_t &mins) {
    uint32_t by = 16 * (p & 1), a = head.y >> by, b = head.z >> by, c = head.w >> by;
    if (p < 2) { scales = a & 0x3f3f; mins = b & 0x3f3f; }
    else { scales = (c & 0x0f0f) | ((a >> 2) & 0x3030); mins = ((c >> 4) & 0x0f0f) | ((b >> 2) & 0x3030); }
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

// What a scale byte of NVFP4 is worth with that table. Its highest bit isn't a part of it, see `carried`.
__device__ __forceinline__ float nvfp4_scale(uint32_t byte) { return __uint_as_float((byte & 127) << 20) * 0x1p119f; }
// The scale of an NVFP4 matrix, whose bits lie in the highest bits of a row's first 32 scale bytes (engine/kernels/src/rows.rt, `carry_scale`).
// The 4 scale bytes of each block come `step` bytes after those of the one before.
__device__ __forceinline__ float carried(const uint8_t *scales, int step) {
    uint32_t bits = 0;
    for (int i = 0; i < 8; i++) bits |= (((*(const uint32_t *)(scales + i * step) >> 7) & 0x01010101) * 0x10204080 >> 28) << (4 * i);
    return __uint_as_float(bits);
}

struct NVFP4 {
    static constexpr int len = 64, size = 36;
    __device__ __forceinline__ static void unpack(const uint8_t *row, int blocks, int g, float *out) {
        const uint8_t *block = row + (g >> 3) * size;
        int run = (g & 7) >> 1;
        looked_up<MXFP4_TABLE>(block + 4 + 8 * run, g & 1, nvfp4_scale(block[run]), out);
        float by = carried(row, size);
        for (int j = 0; j < 8; j++) out[j] *= by;
    }
};
// With all numbers of a row first and then its scales, 4 bytes for each block. It takes the same bytes.
struct NVFP4Split {
    static constexpr int len = 64, size = 36;
    __device__ __forceinline__ static void unpack(const uint8_t *row, int blocks, int g, float *out) {
        const uint8_t *scales = row + blocks * 32;
        looked_up<MXFP4_TABLE>(row + 8 * (g >> 1), g & 1, nvfp4_scale(scales[g >> 1]), out);
        float by = carried(scales, 4);
        for (int j = 0; j < 8; j++) out[j] *= by;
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

// The formats that are seldom used, as in engine/kernels/src/groups.rt.
__device__ __forceinline__ float half_from(uint32_t bits) { return __half2float(__ushort_as_half((uint16_t)bits)); }
__device__ __forceinline__ uint32_t two_at(const uint8_t *at) { return *(const uint16_t *)at; }
// Bit j of `bits` as 16 in byte j, for the first four or the last four of eight.
__device__ __forceinline__ uint32_t top_bits(uint32_t bits, int w) { return (((bits >> (4 * w)) & 15) * 0x00204081u & 0x01010101u) << 4; }

// Q4_0, Q4_1, Q5_0 and Q5_1.
template <bool FIVE, bool MIN> struct Old {
    static constexpr int len = 32, HEAD = MIN ? 4 : 2, size = 16 + HEAD + (FIVE ? 4 : 0);
    __device__ __forceinline__ static void unpack(const uint8_t *row, int blocks, int g, float *out) {
        const uint8_t *block = row + (g >> 2) * size;
        int in = g & 3;
        float scale = half_at(block), min = MIN ? half_at(block + 2) : 0.0f;
        for (int w = 0; w < 2; w++) {
            uint32_t q = (word(block + HEAD + (FIVE ? 4 : 0) + (in & 1) * 8 + 4 * w) >> (4 * (in >> 1))) & 0x0f0f0f0f;
            if (FIVE) q |= top_bits(block[HEAD + in], w);
            for (int j = 0; j < 4; j++) out[4 * w + j] = MIN ? scale * byte_of(q, j) + min : scale * (byte_of(q, j) - (FIVE ? 16 : 8));
        }
    }
};

typedef Old<false, false> Q40;
typedef Old<false, true> Q41;
typedef Old<true, false> Q50;
typedef Old<true, true> Q51;

struct Q2K {
    static constexpr int len = 256, size = 84;
    __device__ __forceinline__ static void unpack(const uint8_t *row, int blocks, int g, float *out) {
        const uint8_t *block = row + (g >> 5) * size;
        int in = g & 31, own = block[in >> 1], shift = 2 * ((in >> 2) & 3);
        float scale = half_at(block + 80) * (own & 15), min = half_at(block + 82) * (own >> 4);
        for (int w = 0; w < 2; w++) {
            uint32_t q = (word(block + 16 + (in >> 4) * 32 + (in & 3) * 8 + 4 * w) >> shift) & 0x03030303;
            for (int j = 0; j < 4; j++) out[4 * w + j] = scale * byte_of(q, j) - min;
        }
    }
};

struct Q3K {
    static constexpr int len = 256, size = 110;
    __device__ __forceinline__ static void unpack(const uint8_t *row, int blocks, int g, float *out) {
        const uint8_t *block = row + (g >> 5) * size;
        int in = g & 31, run = in >> 1, shift = 2 * ((in >> 2) & 3);
        int bottom = (block[96 + (run & 7)] >> (run >= 8 ? 4 : 0)) & 15, top = (block[104 + (run & 3)] >> (2 * (run >> 2))) & 3;
        float scale = half_at(block + 108) * ((bottom | top << 4) - 32);
        for (int w = 0; w < 2; w++) {
            uint32_t q = (word(block + 32 + (in >> 4) * 32 + (in & 3) * 8 + 4 * w) >> shift) & 0x03030303;
            q |= ((word(block + (in & 3) * 8 + 4 * w) >> (in >> 2)) & 0x01010101) << 2;
            for (int j = 0; j < 4; j++) out[4 * w + j] = scale * (byte_of(q, j) - 4);
        }
    }
};

// Eight sizes with a sign for each.
__device__ __forceinline__ void signed_sizes(uint64_t sizes, uint32_t signs, float scale, float *out) {
    for (int j = 0; j < 8; j++) {
        float own = scale * (float)(uint8_t)(sizes >> (8 * j));
        out[j] = (signs >> j) & 1 ? -own : own;
    }
}
// The eighth sign makes the number of minuses even.
__device__ __forceinline__ uint32_t even_signs(uint32_t signs) { signs &= 127; return signs | (__popc(signs) & 1) << 7; }

struct IQ2XXS {
    static constexpr int len = 256, size = 66;
    __device__ __forceinline__ static void unpack(const uint8_t *row, int blocks, int g, float *out) {
        const uint8_t *block = row + (g >> 5) * size, *own = block + 2 + ((g & 31) >> 2) * 8;
        uint32_t more = word(own + 4);
        signed_sizes(IQ2_XXS_GRID[own[g & 3]], even_signs(more >> (7 * (g & 3))), half_at(block) * 0.125f * (2 * (more >> 28) + 1), out);
    }
};

struct IQ2XS {
    static constexpr int len = 256, size = 74;
    __device__ __forceinline__ static void unpack(const uint8_t *row, int blocks, int g, float *out) {
        const uint8_t *block = row + (g >> 5) * size;
        int in = g & 31;
        uint32_t own = two_at(block + 2 + 2 * in), number = (block[66 + (in >> 2)] >> (in & 2 ? 4 : 0)) & 15;
        signed_sizes(IQ2_XS_GRID[own & 511], even_signs(own >> 9), half_at(block) * 0.125f * (2 * number + 1), out);
    }
};

struct IQ2S {
    static constexpr int len = 256, size = 82;
    __device__ __forceinline__ static void unpack(const uint8_t *row, int blocks, int g, float *out) {
        const uint8_t *block = row + (g >> 5) * size;
        int in = g & 31;
        uint32_t top = (block[66 + (in >> 2)] >> (2 * (in & 3))) & 3, number = (block[74 + (in >> 2)] >> (in & 2 ? 4 : 0)) & 15;
        signed_sizes(IQ2_S_GRID[block[2 + in] | top << 8], block[34 + in], half_at(block) * 0.125f * (2 * number + 1), out);
    }
};

struct IQ3XXS {
    static constexpr int len = 256, size = 98;
    __device__ __forceinline__ static void unpack(const uint8_t *row, int blocks, int g, float *out) {
        const uint8_t *block = row + (g >> 5) * size;
        int in = g & 31;
        uint32_t more = word(block + 66 + (in >> 2) * 4);
        uint64_t sizes = IQ3_XXS_GRID[block[2 + 2 * in]] | (uint64_t)IQ3_XXS_GRID[block[3 + 2 * in]] << 32;
        signed_sizes(sizes, even_signs(more >> (7 * (in & 3))), half_at(block) * 0.25f * (2 * (more >> 28) + 1), out);
    }
};

struct IQ3S {
    static constexpr int len = 256, size = 110;
    __device__ __forceinline__ static void unpack(const uint8_t *row, int blocks, int g, float *out) {
        const uint8_t *block = row + (g >> 5) * size;
        int in = g & 31;
        uint32_t tops = block[66 + (in >> 2)] >> (2 * (in & 3)), number = (block[106 + (in >> 3)] >> (in & 4 ? 4 : 0)) & 15;
        uint64_t sizes = IQ3_S_GRID[block[2 + 2 * in] | (tops & 1) << 8] | (uint64_t)IQ3_S_GRID[block[3 + 2 * in] | (tops & 2) << 7] << 32;
        signed_sizes(sizes, block[74 + in], half_at(block) * (2 * number + 1), out);
    }
};

// Eight weights of -1, 0 or 1, all moved up or down by an eighth.
__device__ __forceinline__ void thirds(uint32_t at, bool down, float scale, uint32_t number, float *out) {
    uint64_t own = IQ1_GRID[at];
    scale *= 0.125f * (2 * (number & 7) + 1);
    for (int j = 0; j < 8; j++) out[j] = scale * (8 * (int8_t)(own >> (8 * j)) + (down ? -1 : 1));
}

struct IQ1S {
    static constexpr int len = 256, size = 50;
    __device__ __forceinline__ static void unpack(const uint8_t *row, int blocks, int g, float *out) {
        const uint8_t *block = row + (g >> 5) * size;
        int in = g & 31;
        uint32_t more = two_at(block + 34 + 2 * (in >> 2));
        thirds(block[2 + in] | ((more >> (3 * (in & 3))) & 7) << 8, more >> 15, half_at(block), more >> 12, out);
    }
};

struct IQ1M {
    static constexpr int len = 256, size = 56;
    __device__ __forceinline__ static void unpack(const uint8_t *row, int blocks, int g, float *out) {
        const uint8_t *block = row + (g >> 5) * size;
        int in = g & 31;
        // The scale's 16 bits are the top 4 of each 2 bytes.
        uint32_t scale = block[49] >> 4 | (block[51] & 240) | (block[53] >> 4) << 8 | (block[55] & 240) << 8;
        uint32_t top = (block[32 + (in >> 1)] >> (4 * (in & 1))) & 15, scales = two_at(block + 48 + 2 * (in >> 3)) >> (3 * ((in >> 1) & 3));
        thirds(block[in] | (top & 7) << 8, top >> 3, half_from(scale), scales, out);
    }
};

struct F32 {
    static constexpr int len = 8, size = 32;
    __device__ __forceinline__ static void unpack(const uint8_t *row, int blocks, int g, float *out) {
        for (int j = 0; j < 8; j++) out[j] = ((const float *)row)[8 * g + j];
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

// Calls WITH(Format) for a format's ggml number, or 108 and 140 for the split Q8_0 and NVFP4, and gives an error for any other, or if the block is another one.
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
        FORMAT_CASE(40, NVFP4, block_len, block_size, WITH)                                                    \
        FORMAT_CASE(140, NVFP4Split, block_len, block_size, WITH)                                              \
        FORMAT_CASE(2, Q40, block_len, block_size, WITH)                                                       \
        FORMAT_CASE(3, Q41, block_len, block_size, WITH)                                                       \
        FORMAT_CASE(6, Q50, block_len, block_size, WITH)                                                       \
        FORMAT_CASE(7, Q51, block_len, block_size, WITH)                                                       \
        FORMAT_CASE(10, Q2K, block_len, block_size, WITH)                                                      \
        FORMAT_CASE(11, Q3K, block_len, block_size, WITH)                                                      \
        FORMAT_CASE(16, IQ2XXS, block_len, block_size, WITH)                                                   \
        FORMAT_CASE(17, IQ2XS, block_len, block_size, WITH)                                                    \
        FORMAT_CASE(18, IQ3XXS, block_len, block_size, WITH)                                                   \
        FORMAT_CASE(19, IQ1S, block_len, block_size, WITH)                                                     \
        FORMAT_CASE(22, IQ2S, block_len, block_size, WITH)                                                     \
        FORMAT_CASE(21, IQ3S, block_len, block_size, WITH)                                                     \
        FORMAT_CASE(29, IQ1M, block_len, block_size, WITH)                                                     \
    }                                                                                                          \
    return cudaErrorInvalidValue;
#define FORMAT_CASE(id, Format, block_len, block_size, WITH)                                                   \
    case id:                                                                                                   \
        if (block_len != Format::len || block_size != Format::size) return cudaErrorInvalidValue;              \
        return WITH(Format);
