#pragma once
// Reads the weights of single experts as pairs.h does, with the same bits, but with all loads before all arithmetic, since those then overlap,
// and without conversions from integers. Only for the formats that got faster (tools/probe/readerprobe.cu, 2026-12-22): on the 3060 Ti
// (sm_86) Q4_K stays the same and NemoChonk's MXFP4 takes 15 to 55% less, and on the P100 (sm_60) they take 12 and 17 to 25% less.
// The others got slower on the P100.
// The block layouts follow ggml (MIT, the ggml authors), see THIRD_PARTY_NOTICES.md.
#include "formats.h"
#include "pairs.h"

// PTX's `prmt`, which `__byte_perm` only gives without the selectors' highest bits: with that bit, a byte becomes its own highest bit, 8 times.
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
// Byte `i` as bits 16 to 23 of a float from 1 to 2: 1 + byte % 128 / 128. fmaf(by, this, less) is then a scale times a weight, rounded once. That
// has the bits of a conversion and a product, as long as `less` is exact: here, scales have at most 17 bits.
__device__ __forceinline__ float placed(uint32_t four, int i) { return __uint_as_float(prmt(four, 0x3fu, 0x4055u | i << 8)); }

// Eight bytes from any address, in two loads. The second one is only at another place if it holds some of them.
struct Eight {
    uint2 a, b;
    __device__ __forceinline__ void load(const uint8_t *at) {
        int shift = (uintptr_t)at & 7;
        const uint2 *from = (const uint2 *)(at - shift);
        a = from[0];
        b = from[shift != 0];
    }
    __device__ __forceinline__ uint2 words(int shift) const {
        uint32_t x = shift & 4 ? a.y : a.x, y = shift & 4 ? b.x : a.y, z = shift & 4 ? b.y : b.x;
        return make_uint2(__funnelshift_r(x, y, 8 * (shift & 3)), __funnelshift_r(y, z, 8 * (shift & 3)));
    }
};

// `Raw` is what a thread loads of a row for 32 runs, which take STEP bytes. A row starts at a multiple of 8 bytes, and those of Q4_K and Q5_K
// at one of 16.
template <typename Format> struct Reader { static constexpr int PAIR = 0; };

template <bool FIVE> struct Reader<Q45K<FIVE>> {
    static constexpr int PAIR = 4, STEP = Q45K<FIVE>::size;
    struct Raw { uint4 head; uint2 q, top; };
    int part, at, tops;
    __device__ __forceinline__ Reader(int v) : part(v >> 3), at((FIVE ? 48 : 16) + (v >> 3) * 32 + (v & 3) * 8), tops(16 + (v & 3) * 8) {}
    __device__ __forceinline__ Raw load(const uint8_t *row) const {
        Raw raw;
        raw.head = *(const uint4 *)row;
        raw.q = *(const uint2 *)(row + at);
        if (FIVE) raw.top = *(const uint2 *)(row + tops);
        return raw;
    }
    __device__ __forceinline__ void unpack(const Raw &raw, const uint8_t *, float *low, float *high) const {
        // Six bits for each of the two runs of 32.
        uint32_t scales, mins, by = 16 * (part & 1), a = raw.head.y >> by, b = raw.head.z >> by, c = raw.head.w >> by;
        if (part < 2) { scales = a & 0x3f3f; mins = b & 0x3f3f; }
        else { scales = (c & 0x0f0f) | ((a >> 2) & 0x3030); mins = ((c >> 4) & 0x0f0f) | ((b >> 2) & 0x3030); }
        constexpr int TIMES = FIVE ? 32 : 16;
        float scale = half_of(raw.head.x) * TIMES, min = half_of(raw.head.x >> 16);
        float s0 = scale * (float)byte_of(scales, 0), s1 = scale * (float)byte_of(scales, 1);
        float m0 = min * (float)byte_of(mins, 0), m1 = min * (float)byte_of(mins, 1);
        #pragma unroll
        for (int w = 0; w < 2; w++) {
            uint32_t word = w ? raw.q.y : raw.q.x, l, h;
            if (FIVE) {
                uint32_t top = (w ? raw.top.y : raw.top.x) >> (2 * part);
                l = ((word << 2) & 0x3c3c3c3cu) | ((top << 6) & 0x40404040u) | 0x80808080u;
                h = ((word >> 2) & 0x3c3c3c3cu) | ((top << 5) & 0x40404040u) | 0x80808080u;
            } else {
                l = ((word << 3) & 0x78787878u) | 0x80808080u;
                h = ((word >> 1) & 0x78787878u) | 0x80808080u;
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                low[4 * w + j] = fmaf(s0, placed(l, j), -s0) - m0;
                high[4 * w + j] = fmaf(s1, placed(h, j), -s1) - m1;
            }
        }
    }
};

template <> struct Reader<MXFP4> {
    static constexpr int PAIR = 2, STEP = 8 * MXFP4::size;
    struct Raw { Eight q; uint8_t e; };
    int block, at, shift;
    __device__ __forceinline__ Reader(int v) : block((v >> 2) * 17), at((v >> 2) * 17 + 1 + (v & 1) * 8), shift(((v >> 2) * 17 + 1 + (v & 1) * 8) & 7) {}
    __device__ __forceinline__ Raw load(const uint8_t *row) const {
        Raw raw;
        raw.q.load(row + at);
        raw.e = row[block];
        return raw;
    }
    // Four weights at once from a table: byte i becomes bits 16 to 23 of the float 1.5 + weight / 16. `prmt` gives 0xff for a selector with
    // its highest bit, so each of the two tables leaves the other's weights alone. The scale is 2^(e - 127), and 16 times it is a float
    // for e <= 250. A larger one, for weights above 2^123, would give other bits than formats.h.
    __device__ __forceinline__ void unpack(const Raw &raw, const uint8_t *, float *low, float *high) const {
        uint2 q = raw.q.words(shift);
        float by = __uint_as_float((raw.e + 4u) << 23), less = -1.5f * by;
        #pragma unroll
        for (int w = 0; w < 2; w++) {
            uint32_t word = w ? q.y : q.x, other = word ^ 0x88888888u;
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                uint32_t four = prmt(0xccc8c4c0u, 0xf0e0d8d0u, h ? word >> 16 : word) & prmt(0xb4b8bcc0u, 0x90a0a8b0u, h ? other >> 16 : other);
                #pragma unroll
                for (int i = 0; i < 4; i++) (i & 1 ? high : low)[4 * w + 2 * h + i / 2] = fmaf(by, placed(four, i), less);
            }
        }
    }
};
