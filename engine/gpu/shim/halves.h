#pragma once
// Products of rows whose scale changes every 16 weights, on Tensor Cores (sm_80 and later). The ones for whole numbers add 32 products at once, which would need
// two passes with half of the weights left out. The ones for FP16 add 16. The weights fit FP16 exactly, and an input is the sum of two FP16 numbers, after a power of
// two that all 16 inputs of a run share: 11 bits each, and rounding to the nearest gives one more. The sums are FP32.
#include "formats.h"
#include "readers.h"

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define HALVES_TENSOR 1
// Eight runs of 16 columns for 8 * EIGHTS vectors, as each lane wants them.
template <int EIGHTS> struct HalfStrip {
    uint32_t words[EIGHTS][2][8][8][8];
    float scales[EIGHTS][8][8];
};

// A reader loads a lane's share of 128 weights of a row: `own` is 0 to 3. `get` gives two pairs of a run's weights, each as two FP16 numbers, and what one is worth
// without WORTH. The inputs of a run come in pairs too: a lane loads four, and its pair p (the first and the third, or the second and the fourth) goes to `place`.
struct Nv16 {
    static constexpr int len = 64, size = 36;
    static constexpr float WORTH = 128.0f;
    static constexpr bool CARRIES = true;
    uint32_t q[8];
    uint2 scales;
    __device__ __forceinline__ static int place(int own, int p) { return 2 * own + p; }
    __device__ __forceinline__ void load(const uint8_t *row, int blocks, int part, int own) {
        #pragma unroll
        for (int t = 0; t < 8; t++) q[t] = ((const uint32_t *)(row + part * 64))[2 * t + (own >> 1)];
        scales = ((const uint2 *)(row + blocks * 32))[part];
    }
    // The three lower bits of a number are the exponent and one bit after the point, just as in FP16 but 2^14 times as large.
    __device__ __forceinline__ void get(int t, int own, uint32_t *a, float &s) const {
        const uint32_t two = q[t] >> (8 * (own & 1));
        a[0] = ((two & 0x00070007u) << 9) | ((two & 0x00080008u) << 12);
        a[1] = ((two & 0x00700070u) << 5) | ((two & 0x00800080u) << 8);
        s = __uint_as_float((((t < 4 ? scales.x : scales.y) >> (8 * (t & 3))) & 127) << 20) * 0x1p127f;
    }
    __device__ __forceinline__ static float last(const uint8_t *row, int blocks) { return carried(row + blocks * 32, 4); }
};

struct Q6x16 {
    static constexpr int len = 256, size = 210;
    static constexpr float WORTH = 64.0f;
    static constexpr bool CARRIES = false;
    uint32_t low[2][2], high[2], scales[2];
    float d;
    __device__ __forceinline__ static int place(int own, int p) { return own + 4 * p; }
    __device__ __forceinline__ void load(const uint8_t *row, int, int part, int own) {
        const uint8_t *block = row + (size_t)(part >> 1) * 210;
        const int half = part & 1;
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            low[0][h] = word(block + half * 64 + 16 * h + 4 * own);
            low[1][h] = word(block + half * 64 + 32 + 16 * h + 4 * own);
            high[h] = word(block + 128 + half * 32 + 16 * h + 4 * own);
            scales[h] = word(block + 192 + 8 * half + 4 * h);
        }
        d = half_at(block + 208);
    }
    // 1 + q / 64 and then less 1.5, which is exact.
    __device__ __forceinline__ void get(int t, int, uint32_t *a, float &s) const {
        const int run = t >> 1, h = t & 1;
        const uint32_t q = ((low[run & 1][h] >> (run & 2 ? 4 : 0)) & 0x0f0f0f0fu) | ((high[h] >> (2 * run)) & 0x03030303u) << 4;
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            const uint32_t two = ((q >> (8 * p)) & 0x003f003fu) << 4 | 0x3c003c00u;
            const half2 made = __hsub2(*(const half2 *)&two, __float2half2_rn(1.5f));
            a[p] = *(const uint32_t *)&made;
        }
        s = d * (float)(int8_t)(scales[t >> 2] >> (8 * (t & 3)));
    }
    __device__ __forceinline__ static float last(const uint8_t *, int) { return 1.0f; }
};

// Puts run `t` of the strip that starts at the column `start` there. `which(i)` is the place of the block's vector i among all, or negative for none.
template <typename Reader, int EIGHTS, typename Which>
__device__ __forceinline__ void load_halves(HalfStrip<EIGHTS> &strip, const float *x, int columns, int start, int t, Which which) {
    const int lane = threadIdx.x % 32, group = lane / 4, own = lane % 4;
    #pragma unroll
    for (int e = 0; e < EIGHTS; e++) {
        const int vector = which(8 * e + group);
        float4 in = {};
        if (vector >= 0) in = *(const float4 *)(x + (size_t)vector * columns + start + 16 * t + 4 * own);
        float v[4] = {in.x, in.z, in.y, in.w};
        uint32_t top = 0;
        #pragma unroll
        for (int i = 0; i < 4; i++) top = max(top, __float_as_uint(v[i]) & 0x7fffffffu);
        top = max(top, __shfl_xor_sync(0xffffffffu, top, 1));
        top = max(top, __shfl_xor_sync(0xffffffffu, top, 2));
        // The power of two that brings the largest to 16384 to 32768. Tiny inputs count as 0, and those that aren't finite make the result so.
        const int power = (int)(top >> 23);
        const bool tiny = power < 30, wild = power == 255;
        const float by = tiny ? 0.0f : wild ? 1.0f : __uint_as_float((uint32_t)(127 + 14 + 127 - power) << 23);
        #pragma unroll
        for (int i = 0; i < 4; i++) v[i] *= by;
        if (own == 0) strip.scales[e][t][group] = Reader::WORTH * (tiny || wild ? 1.0f : __uint_as_float((uint32_t)(power - 14) << 23));
        #pragma unroll
        for (int part = 0; part < 2; part++)
            #pragma unroll
            for (int p = 0; p < 2; p++) {
                const uint32_t a = __half_as_ushort(__float2half_rn(v[2 * p])), b = __half_as_ushort(__float2half_rn(v[2 * p + 1]));
                strip.words[e][part][t][group][Reader::place(own, p)] = a | b << 16;
                v[2 * p] -= half_from(a);
                v[2 * p + 1] -= half_from(b);
            }
    }
}

// Adds the strip's products with 16 rows: the lane has a part of the row `upper` and of `lower`, which is 8 further. sums[e][i] is for the vector 8 * e + 2 * own + i % 2
// and the upper row if i < 2.
template <typename Reader, int EIGHTS>
__device__ __forceinline__ void add_halves(const HalfStrip<EIGHTS> &strip, const uint8_t *upper, const uint8_t *lower, int blocks, int part, float (*sums)[4]) {
    const int lane = threadIdx.x % 32, group = lane / 4, own = lane % 4;
    Reader up, down;
    up.load(upper, blocks, part, own);
    down.load(lower, blocks, part, own);
    #pragma unroll
    for (int t = 0; t < 8; t++) {
        uint32_t p[2], q[2];
        float s[2];
        up.get(t, own, p, s[0]);
        down.get(t, own, q, s[1]);
        #pragma unroll
        for (int e = 0; e < EIGHTS; e++) {
            float c[4] = {};
            // The smaller parts first.
            #pragma unroll
            for (int half = 1; half >= 0; half--)
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                             : "r"(p[0]), "r"(q[0]), "r"(p[1]), "r"(q[1]), "r"(strip.words[e][half][t][group][own]), "r"(strip.words[e][half][t][group][own + 4]));
            #pragma unroll
            for (int i = 0; i < 4; i++) sums[e][i] = fmaf(s[i / 2] * strip.scales[e][t][2 * own + i % 2], c[i], sums[e][i]);
        }
    }
}
#else
#define HALVES_TENSOR 0
struct Nv16 {};
struct Q6x16 {};
#endif
