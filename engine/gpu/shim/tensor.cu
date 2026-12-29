// Products of split Q8_0 matrices with several vectors on Tensor Cores (the 3060 Ti has them, the P100 doesn't).
//
// The Tensor Cores multiply whole numbers of 8 bits and add exactly. The weights are such numbers. Each run of 32 inputs is
// written as whole numbers of 24 bits with one scale, and their three bytes are multiplied one after another. So only the 24 bits
// round, about as FP32 does, and the sums of the runs, which are FP32.
#include "formats.h"
#include "halves.h"
#include "lanes.h"
#include "pairs.h"
#include "shim.h"

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define TENSOR 1
#else
#define TENSOR 0
#endif

#if TENSOR
// Adds 16 rows of 32 weights times 8 columns of 32 bytes to `c`. A warp has both in the order that the hardware wants.
#define MMA(OF, KIND)                                                                                              \
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32." #OF "." KIND ".s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" \
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])                                              \
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1))
// The same with 16 columns of FP32's halves, and sums in FP32.
#define HALVES(KIND)                                                                                               \
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32." KIND "." KIND ".f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" \
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])                                              \
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1))
#endif

// The largest whole number. It is a little below 2^23, since rounding could otherwise reach 2^23, which has no place in 24 bits
// and would change its sign.
static constexpr float WHOLE = 8388600.0f;

// A block has WARPS warps with 16 rows each, for EIGHTS times 8 vectors, so that it loads the weights
// once for all of them. It takes as many runs of 32 at a time as it has warps.
template <int WARPS, int EIGHTS>
__global__ void tensor_product(const uint8_t *weights, int blocks, int rows, const float *x, float *y, int count) {
#if TENSOR
    __shared__ uint32_t bytes[EIGHTS][3][WARPS][8][8];
    __shared__ float scales[EIGHTS][WARPS][8];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, group = lane / 4, own = lane % 4;
    const int first = blockIdx.y * 8 * EIGHTS, row = (blockIdx.x * WARPS + warp) * 16 + group;
    const size_t size = (size_t)blocks * 34;
    // Rows past the end repeat the last one, and their results are dropped.
    const uint8_t *upper = weights + min(row, rows - 1) * size, *lower = weights + min(row + 8, rows - 1) * size;
    float sums[EIGHTS][4] = {};
    for (int start = 0; start < blocks; start += WARPS) {
        int mine = start + warp;
        if (mine < blocks) for (int e = 0; e < EIGHTS; e++) {
            int vector = first + 8 * e + group;
            float v[8] = {};
            if (vector < count) {
                const float4 *in = (const float4 *)(x + (size_t)vector * blocks * 32 + mine * 32 + own * 8);
                float4 p = in[0], q = in[1];
                v[0] = p.x; v[1] = p.y; v[2] = p.z; v[3] = p.w; v[4] = q.x; v[5] = q.y; v[6] = q.z; v[7] = q.w;
            }
            // As whole numbers, so that NaN is the largest and reaches the results.
            uint32_t top = 0;
            for (int i = 0; i < 8; i++) top = max(top, __float_as_uint(v[i]) & 0x7fffffffu);
            top = max(top, __shfl_xor_sync(0xffffffffu, top, 1));
            top = max(top, __shfl_xor_sync(0xffffffffu, top, 2));
            float most = __uint_as_float(top), inverse = most > 1e-30f ? WHOLE / most : 0.0f;
            uint32_t parts[3][2] = {};
            for (int i = 0; i < 8; i++) {
                uint32_t whole = (uint32_t)__float2int_rn(v[i] * inverse);
                for (int part = 0; part < 3; part++) parts[part][i / 4] |= ((whole >> (8 * part)) & 255) << (8 * (i % 4));
            }
            for (int part = 0; part < 3; part++) {
                bytes[e][part][warp][group][2 * own] = parts[part][0];
                bytes[e][part][warp][group][2 * own + 1] = parts[part][1];
            }
            if (own == 0) scales[e][warp][group] = most > 1e-30f ? most / WHOLE : top > 0x7f800000u ? most : 0.0f;
        }
        __syncthreads();
        for (int r = 0; r < WARPS && start + r < blocks; r++) {
            int run = start + r;
            const uint32_t *up = (const uint32_t *)(upper + run * 32), *down = (const uint32_t *)(lower + run * 32);
            uint32_t a[4] = {up[own], down[own], up[own + 4], down[own + 4]};
            float scale_up = half_at(upper + blocks * 32 + run * 2), scale_down = half_at(lower + blocks * 32 + run * 2);
            for (int e = 0; e < EIGHTS; e++) {
                int c[4] = {}, high[4];
                uint32_t b0 = bytes[e][2][r][group][own], b1 = bytes[e][2][r][group][own + 4];
                MMA(s8, "s8");
                for (int i = 0; i < 4; i++) { high[i] = c[i]; c[i] = 0; }
                b0 = bytes[e][1][r][group][own]; b1 = bytes[e][1][r][group][own + 4];
                MMA(s8, "u8");
                for (int i = 0; i < 4; i++) c[i] *= 256;
                b0 = bytes[e][0][r][group][own]; b1 = bytes[e][0][r][group][own + 4];
                MMA(s8, "u8");
                for (int i = 0; i < 4; i++) {
                    float whole = fmaf((float)high[i], 65536.0f, (float)c[i]);
                    sums[e][i] = fmaf((i < 2 ? scale_up : scale_down) * scales[e][r][2 * own + i % 2], whole, sums[e][i]);
                }
            }
        }
        __syncthreads();
    }
    for (int e = 0; e < EIGHTS; e++) for (int i = 0; i < 4; i++) {
        int vector = first + 8 * e + 2 * own + i % 2, to = i < 2 ? row : row + 8;
        if (vector < count && to < rows) y[(size_t)vector * rows + to] = sums[e][i];
    }
#endif
}

#if TENSOR
__device__ __forceinline__ void cp_async16(void *smem_ptr, const void *gmem_ptr) {
    uint32_t smem_addr = __cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n");
}
template <int N> __device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

// Double-buffered `cp.async.cg.shared.global` variant of `tensor_product` for sm_80+ when rows are 16-byte aligned (`blocks % 8 == 0`).
// Each warp pipelines its 16 rows x 32 bytes (32 x 16-byte async copies, 1 per lane) behind the previous run's INT8 Tensor Core MMAs.
template <int WARPS, int EIGHTS>
__global__ void tensor_product_cpasync(const uint8_t *__restrict__ weights, int blocks, int rows, const float *__restrict__ x, float *__restrict__ y, int count) {
    __shared__ uint32_t bytes[EIGHTS][3][WARPS][8][8];
    __shared__ float scales[EIGHTS][WARPS][8];
    __shared__ __align__(16) uint8_t wbuf[2][WARPS][16][32];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, group = lane / 4, own = lane % 4;
    const int first = blockIdx.y * 8 * EIGHTS, row0 = (blockIdx.x * WARPS + warp) * 16, row = row0 + group;
    const size_t size = (size_t)blocks * 34;
    const uint8_t *upper = weights + min(row, rows - 1) * size, *lower = weights + min(row + 8, rows - 1) * size;
    const int lr = lane >> 1, lh = lane & 1;
    const uint8_t *my_src_row = weights + min(row0 + lr, rows - 1) * size + lh * 16;
    auto stage_run = [&](int buf, int run) {
        cp_async16(wbuf[buf][warp][lr] + lh * 16, my_src_row + run * 32);
        cp_async_commit();
    };
    float sums[EIGHTS][4] = {};
    for (int start = 0; start < blocks; start += WARPS) {
        // Start fetching run 0 of this stage while warps load and quantize activations `x`.
        stage_run(0, start);
        int mine = start + warp;
        if (mine < blocks) for (int e = 0; e < EIGHTS; e++) {
            int vector = first + 8 * e + group;
            float v[8] = {};
            if (vector < count) {
                const float4 *in = (const float4 *)(x + (size_t)vector * blocks * 32 + mine * 32 + own * 8);
                float4 p = in[0], q = in[1];
                v[0] = p.x; v[1] = p.y; v[2] = p.z; v[3] = p.w; v[4] = q.x; v[5] = q.y; v[6] = q.z; v[7] = q.w;
            }
            uint32_t top = 0;
            for (int i = 0; i < 8; i++) top = max(top, __float_as_uint(v[i]) & 0x7fffffffu);
            top = max(top, __shfl_xor_sync(0xffffffffu, top, 1));
            top = max(top, __shfl_xor_sync(0xffffffffu, top, 2));
            float most = __uint_as_float(top), inverse = most > 1e-30f ? WHOLE / most : 0.0f;
            uint32_t parts[3][2] = {};
            for (int i = 0; i < 8; i++) {
                uint32_t whole = (uint32_t)__float2int_rn(v[i] * inverse);
                for (int part = 0; part < 3; part++) parts[part][i / 4] |= ((whole >> (8 * part)) & 255) << (8 * (i % 4));
            }
            for (int part = 0; part < 3; part++) {
                bytes[e][part][warp][group][2 * own] = parts[part][0];
                bytes[e][part][warp][group][2 * own + 1] = parts[part][1];
            }
            if (own == 0) scales[e][warp][group] = most > 1e-30f ? most / WHOLE : top > 0x7f800000u ? most : 0.0f;
        }
        __syncthreads();
        const int lim = min(WARPS, blocks - start);
        int buf = 0;
        for (int r = 0; r < lim; r++) {
            int run = start + r;
            const bool has_next = (r + 1 < lim);
            if (has_next) {
                stage_run(buf ^ 1, run + 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncwarp();
            const uint32_t *up = (const uint32_t *)wbuf[buf][warp][group];
            const uint32_t *down = (const uint32_t *)wbuf[buf][warp][group + 8];
            uint32_t a[4] = {up[own], down[own], up[own + 4], down[own + 4]};
            float scale_up = half_at(upper + blocks * 32 + run * 2), scale_down = half_at(lower + blocks * 32 + run * 2);
            #pragma unroll
            for (int e = 0; e < EIGHTS; e++) {
                int c[4] = {}, high[4];
                uint32_t b0 = bytes[e][2][r][group][own], b1 = bytes[e][2][r][group][own + 4];
                MMA(s8, "s8");
                for (int i = 0; i < 4; i++) { high[i] = c[i]; c[i] = 0; }
                b0 = bytes[e][1][r][group][own]; b1 = bytes[e][1][r][group][own + 4];
                MMA(s8, "u8");
                for (int i = 0; i < 4; i++) c[i] *= 256;
                b0 = bytes[e][0][r][group][own]; b1 = bytes[e][0][r][group][own + 4];
                MMA(s8, "u8");
                for (int i = 0; i < 4; i++) {
                    float whole = fmaf((float)high[i], 65536.0f, (float)c[i]);
                    sums[e][i] = fmaf((i < 2 ? scale_up : scale_down) * scales[e][r][2 * own + i % 2], whole, sums[e][i]);
                }
            }
            buf ^= 1;
        }
        __syncthreads();
    }
    for (int e = 0; e < EIGHTS; e++) for (int i = 0; i < 4; i++) {
        int vector = first + 8 * e + 2 * own + i % 2, to = i < 2 ? row : row + 8;
        if (vector < count && to < rows) y[(size_t)vector * rows + to] = sums[e][i];
    }
}
#endif

// Q4_K on Tensor Cores, as `tensor_product` does it for Q8_0: the weights are whole numbers from 0 to 15, and each run of 32 inputs becomes whole
// numbers of 24 bits. A run gives scale * sum(q * x) - min * sum(x), and both sums are exact. Needs sm_80 or later, a row that starts at a multiple
// of 16 bytes, and WARPS = 8, a block of 256 weights at a time. On the 3060 Ti it takes 60 to 85% less time than tiles in FP32, and the error is alike:
// 2.0e-7 to 5.7e-7 against 1.7e-7 to 4.3e-7 (tools/probe/tileprobe.cu, 2026-12-22).
template <int WARPS, int EIGHTS>
__global__ void tensor_q4k(const uint8_t *__restrict__ weights, int blocks, int rows, const float *__restrict__ x, float *__restrict__ y, int count) {
#if TENSOR
    __shared__ uint32_t bytes[EIGHTS][3][WARPS][8][8];
    __shared__ float2 scales[EIGHTS][WARPS][8]; // what a whole number is worth, and the sum of the run
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, group = lane / 4, own = lane % 4, runs = blocks * 8;
    const int first = blockIdx.y * 8 * EIGHTS, row = (blockIdx.x * WARPS + warp) * 16 + group;
    const size_t size = (size_t)blocks * 144;
    const uint8_t *of[2] = {weights + min(row, rows - 1) * size, weights + min(row + 8, rows - 1) * size};
    float sums[EIGHTS][4] = {};
    for (int start = 0; start < runs; start += WARPS) {
        int mine = start + warp;
        #pragma unroll
        for (int e = 0; e < EIGHTS; e++) {
            int vector = first + 8 * e + group;
            float v[8] = {};
            if (vector < count) {
                const float4 *in = (const float4 *)(x + (size_t)vector * blocks * 256 + mine * 32 + own * 8);
                float4 p = in[0], q = in[1];
                v[0] = p.x; v[1] = p.y; v[2] = p.z; v[3] = p.w; v[4] = q.x; v[5] = q.y; v[6] = q.z; v[7] = q.w;
            }
            uint32_t top = 0;
            #pragma unroll
            for (int i = 0; i < 8; i++) top = max(top, __float_as_uint(v[i]) & 0x7fffffffu);
            top = max(top, __shfl_xor_sync(0xffffffffu, top, 1));
            top = max(top, __shfl_xor_sync(0xffffffffu, top, 2));
            float most = __uint_as_float(top), inverse = most > 1e-30f ? WHOLE / most : 0.0f;
            uint32_t parts[3][2] = {};
            int all = 0;
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                int whole = __float2int_rn(v[i] * inverse);
                all += whole;
                #pragma unroll
                for (int part = 0; part < 3; part++) parts[part][i / 4] |= (((uint32_t)whole >> (8 * part)) & 255) << (8 * (i % 4));
            }
            #pragma unroll
            for (int part = 0; part < 3; part++) {
                bytes[e][part][warp][group][2 * own] = parts[part][0];
                bytes[e][part][warp][group][2 * own + 1] = parts[part][1];
            }
            all += __shfl_xor_sync(0xffffffffu, all, 1);
            all += __shfl_xor_sync(0xffffffffu, all, 2);
            float worth = most > 1e-30f ? most / WHOLE : top > 0x7f800000u ? most : 0.0f;
            if (own == 0) scales[e][warp][group] = make_float2(worth, worth * (float)all);
        }
        __syncthreads();
        // A block of 256 weights has its 8 runs in 4 parts of 32 bytes: a part's lower halves of the bytes are one run, the upper ones the next.
        for (int b = 0; b < WARPS / 8; b++) {
            const uint8_t *up = of[0] + (size_t)(start / 8 + b) * 144, *down = of[1] + (size_t)(start / 8 + b) * 144;
            uint4 heads[2] = {*(const uint4 *)up, *(const uint4 *)down};
            uint32_t q[4][4];
            #pragma unroll
            for (int p = 0; p < 4; p++) {
                q[p][0] = ((const uint32_t *)(up + 16 + 32 * p))[own]; q[p][1] = ((const uint32_t *)(down + 16 + 32 * p))[own];
                q[p][2] = ((const uint32_t *)(up + 16 + 32 * p))[own + 4]; q[p][3] = ((const uint32_t *)(down + 16 + 32 * p))[own + 4];
            }
            float scale[2] = {half_of(heads[0].x), half_of(heads[1].x)}, least[2] = {half_of(heads[0].x >> 16), half_of(heads[1].x >> 16)};
            #pragma unroll
            for (int p = 0; p < 4; p++) {
                uint32_t six[2][2];
                #pragma unroll
                for (int h = 0; h < 2; h++) six_bits(heads[h], p, six[h][0], six[h][1]);
                #pragma unroll
                for (int n = 0; n < 2; n++) {
                    int r = b * 8 + 2 * p + n;
                    uint32_t a[4];
                    #pragma unroll
                    for (int i = 0; i < 4; i++) a[i] = (q[p][i] >> (4 * n)) & 0x0f0f0f0fu;
                    float s[2], m[2];
                    #pragma unroll
                    for (int h = 0; h < 2; h++) { s[h] = scale[h] * (float)byte_of(six[h][0], n); m[h] = least[h] * (float)byte_of(six[h][1], n); }
                    #pragma unroll
                    for (int e = 0; e < EIGHTS; e++) {
                        int c[4] = {}, high[4];
                        uint32_t b0 = bytes[e][2][r][group][own], b1 = bytes[e][2][r][group][own + 4];
                        MMA(u8, "s8");
                        #pragma unroll
                        for (int i = 0; i < 4; i++) { high[i] = c[i]; c[i] = 0; }
                        b0 = bytes[e][1][r][group][own]; b1 = bytes[e][1][r][group][own + 4];
                        MMA(u8, "u8");
                        #pragma unroll
                        for (int i = 0; i < 4; i++) c[i] *= 256;
                        b0 = bytes[e][0][r][group][own]; b1 = bytes[e][0][r][group][own + 4];
                        MMA(u8, "u8");
                        #pragma unroll
                        for (int i = 0; i < 4; i++) {
                            float2 one = scales[e][r][2 * own + i % 2];
                            float whole = fmaf((float)high[i], 65536.0f, (float)c[i]);
                            sums[e][i] = fmaf(s[i / 2] * one.x, whole, fmaf(-m[i / 2], one.y, sums[e][i]));
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int e = 0; e < EIGHTS; e++)
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int vector = first + 8 * e + 2 * own + i % 2, to = i < 2 ? row : row + 8;
            if (vector < count && to < rows) y[(size_t)vector * rows + to] = sums[e][i];
        }
#endif
}

#if TENSOR
// How a lane reads its 8 weights of a run of 32 as bytes: those from 4 * own on, and those from 16 + 4 * own on. `s` is what one is worth, and
// `m` is what each half's inputs are taken off with, if LEAST. A half's own scale is multiplied into the bytes, which have room for it.
__device__ __forceinline__ uint32_t minus(uint32_t a, uint32_t b) { return ((a | 0x80808080u) - (b & 0x7f7f7f7fu)) ^ ((a ^ ~b) & 0x80808080u); }
__device__ __forceinline__ uint32_t turned(uint32_t sizes, uint32_t signs) {
    const uint32_t ones = (signs & 15) * 0x00204081u & 0x01010101u;
    return (sizes ^ ones * 255u) + ones;
}
__device__ __forceinline__ uint32_t four(uint64_t eight, int own) { return own & 1 ? (uint32_t)(eight >> 32) : (uint32_t)eight; }

struct Q2Runs {
    static constexpr int size = 84;
    static constexpr bool SIGNED = false, LEAST = true;
    __device__ __forceinline__ static void read(const uint8_t *block, int r, int own, uint32_t *a, float &s, float *m) {
        const uint32_t *words = (const uint32_t *)block;
        const uint32_t numbers = words[r >> 1] >> (16 * (r & 1)), both = words[20];
        s = half_of(both);
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            a[h] = ((words[4 + 8 * (r >> 2) + own + 4 * h] >> (2 * (r & 3))) & 0x03030303u) * ((numbers >> (8 * h)) & 15);
            m[h] = half_of(both >> 16) * (float)((numbers >> (8 * h + 4)) & 15);
        }
    }
};
struct Q3Runs {
    static constexpr int size = 110;
    static constexpr bool SIGNED = true, LEAST = false;
    // A scale's number from -32 to 31 times a weight from -4 to 3 can be 128, but never -129, so the bytes are the products times -1.
    __device__ __forceinline__ static void read(const uint8_t *block, int r, int own, uint32_t *a, float &s, float *) {
        s = -half_at(block + 108);
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const int number = 2 * r + h, at = 4 * own + 16 * h;
            const uint32_t bottom = (four_at(block + 96 + (number & 4)) >> (8 * (number & 3) + 4 * (number >> 3))) & 15;
            const uint32_t top = (four_at(block + 104) >> (8 * (number & 3) + 2 * (number >> 2))) & 3;
            const int scale = (int)(bottom | top << 4) - 32;
            const uint32_t size = abs(scale), q = ((four_at(block + 32 + 32 * (r >> 2) + at) >> (2 * (r & 3))) & 0x03030303u) | ((four_at(block + at) >> r) & 0x01010101u) << 2;
            const uint32_t product = q * size, middle = 4 * size * 0x01010101u;
            a[h] = scale > 0 ? minus(middle, product) : minus(product, middle);
        }
    }
};
struct Q5Runs {
    static constexpr int size = 176;
    static constexpr bool SIGNED = false, LEAST = true;
    __device__ __forceinline__ static void read(const uint8_t *block, int r, int own, uint32_t *a, float &s, float *m) {
        const uint4 head = *(const uint4 *)block;
        uint32_t scales, mins;
        six_bits(head, r >> 1, scales, mins);
        s = half_of(head.x) * (float)byte_of(scales, r & 1);
        m[0] = m[1] = half_of(head.x >> 16) * (float)byte_of(mins, r & 1);
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const int at = 4 * own + 16 * h;
            a[h] = ((*(const uint32_t *)(block + 48 + 32 * (r >> 1) + at) >> (4 * (r & 1))) & 0x0f0f0f0fu) | ((*(const uint32_t *)(block + 16 + at) >> r) & 0x01010101u) << 4;
        }
    }
};
struct Q4XRuns {
    static constexpr int size = 136;
    static constexpr bool SIGNED = true, LEAST = false;
    __device__ __forceinline__ static void read(const uint8_t *block, int r, int own, uint32_t *a, float &s, float *) {
        const uint2 head = *(const uint2 *)block;
        s = half_of(head.x) * (float)((int)(((head.y >> (4 * r)) & 15) | ((head.x >> (16 + 2 * r)) & 3) << 4) - 32);
        // Sixteen weights are the lower halves of 16 bytes, and the next ones the upper halves.
        const uint32_t word = *(const uint32_t *)(block + 8 + 16 * r + 4 * own);
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const uint32_t q = word >> (4 * h);
            a[h] = 0;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const uint32_t one = (q >> (8 * j)) & 15;
                a[h] |= (uint32_t)(((one < 8 ? LOW : HIGH) >> (8 * (one & 7))) & 255) << (8 * j);
            }
        }
    }
    static constexpr uint64_t LOW = 0xf6eaddcfbfad9881ull, HIGH = 0x7159453526190d01ull;
};
struct I2XXSRuns {
    static constexpr int size = 66;
    static constexpr bool SIGNED = true, LEAST = false;
    __device__ __forceinline__ static void read(const uint8_t *block, int r, int own, uint32_t *a, float &s, float *) {
        const uint32_t at = four_at(block + 2 + 8 * r), more = four_at(block + 6 + 8 * r);
        s = half_at(block) * 0.125f * (float)(2 * (more >> 28) + 1);
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const int run = 2 * h + (own >> 1);
            a[h] = turned(four(IQ2_XXS_GRID[byte_of(at, run)], own), even_signs(more >> (7 * run)) >> (4 * (own & 1)));
        }
    }
};
struct I3XXSRuns {
    static constexpr int size = 98;
    static constexpr bool SIGNED = true, LEAST = false;
    __device__ __forceinline__ static void read(const uint8_t *block, int r, int own, uint32_t *a, float &s, float *) {
        const uint32_t more = four_at(block + 66 + 4 * r);
        s = half_at(block) * 0.25f * (float)(2 * (more >> 28) + 1);
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const int run = 2 * h + (own >> 1);
            a[h] = turned(IQ3_XXS_GRID[block[2 + 8 * r + 4 * h + own]], even_signs(more >> (7 * run)) >> (4 * (own & 1)));
        }
    }
};
struct I3SRuns {
    static constexpr int size = 110;
    static constexpr bool SIGNED = true, LEAST = false;
    __device__ __forceinline__ static void read(const uint8_t *block, int r, int own, uint32_t *a, float &s, float *) {
        const uint32_t tops = block[66 + r], signs = four_at(block + 74 + 4 * r);
        s = half_at(block) * (float)(2 * ((block[106 + (r >> 1)] >> (4 * (r & 1))) & 15) + 1);
        #pragma unroll
        for (int h = 0; h < 2; h++) a[h] = turned(IQ3_S_GRID[block[2 + 8 * r + 4 * h + own] | ((tops >> (4 * h + own)) & 1) << 8], signs >> (4 * (4 * h + own)));
    }
};
struct I1SRuns {
    static constexpr int size = 50;
    static constexpr bool SIGNED = true, LEAST = false;
    __device__ __forceinline__ static void read(const uint8_t *block, int r, int own, uint32_t *a, float &s, float *) {
        const uint32_t more = two_at(block + 34 + 2 * r);
        s = half_at(block) * 0.125f * (float)(2 * ((more >> 12) & 7) + 1);
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const int run = 2 * h + (own >> 1);
            const uint32_t t = four(IQ1_GRID[block[2 + 4 * r + run] | ((more >> (3 * run)) & 7) << 8], own), down = (t >> 7) & 0x01010101u, up = t & ~down & 0x01010101u;
            // From 128 plus or minus 9 back to a signed byte.
            a[h] = (0x80808080u + 8 * up - 8 * down + (more >> 15 ? -0x01010101u : 0x01010101u)) ^ 0x80808080u;
        }
    }
};
#else
#define EMPTY(Name) struct Name { static constexpr int size = 1; };
EMPTY(Q2Runs) EMPTY(Q3Runs) EMPTY(Q5Runs) EMPTY(Q4XRuns) EMPTY(I2XXSRuns) EMPTY(I3XXSRuns) EMPTY(I3SRuns) EMPTY(I1SRuns)
#endif

// `tensor_q4k` for the other formats of 256 weights a block that fit: the weights of a run of 32 have to be bytes times one scale.
template <typename Runs, int WARPS, int EIGHTS>
__global__ void tensor_runs(const uint8_t *__restrict__ weights, int blocks, int rows, const float *__restrict__ x, float *__restrict__ y, int count) {
#if TENSOR
    __shared__ uint32_t bytes[EIGHTS][3][WARPS][8][8];
    __shared__ float4 scales[EIGHTS][WARPS][8]; // what a whole number is worth, and the sums of the run's two halves
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, group = lane / 4, own = lane % 4, runs = blocks * 8;
    const int first = blockIdx.y * 8 * EIGHTS, row = (blockIdx.x * WARPS + warp) * 16 + group;
    const size_t size = (size_t)blocks * Runs::size;
    const uint8_t *of[2] = {weights + min(row, rows - 1) * size, weights + min(row + 8, rows - 1) * size};
    float sums[EIGHTS][4] = {};
    for (int start = 0; start < runs; start += WARPS) {
        int mine = start + warp;
        #pragma unroll
        for (int e = 0; e < EIGHTS; e++) {
            int vector = first + 8 * e + group;
            float v[8] = {};
            if (vector < count) {
                const float4 *in = (const float4 *)(x + (size_t)vector * blocks * 256 + mine * 32 + own * 8);
                float4 p = in[0], q = in[1];
                v[0] = p.x; v[1] = p.y; v[2] = p.z; v[3] = p.w; v[4] = q.x; v[5] = q.y; v[6] = q.z; v[7] = q.w;
            }
            uint32_t top = 0;
            #pragma unroll
            for (int i = 0; i < 8; i++) top = max(top, __float_as_uint(v[i]) & 0x7fffffffu);
            top = max(top, __shfl_xor_sync(0xffffffffu, top, 1));
            top = max(top, __shfl_xor_sync(0xffffffffu, top, 2));
            float most = __uint_as_float(top), inverse = most > 1e-30f ? WHOLE / most : 0.0f;
            uint32_t parts[3][2] = {};
            int all = 0;
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                int whole = __float2int_rn(v[i] * inverse);
                all += whole;
                #pragma unroll
                for (int part = 0; part < 3; part++) parts[part][i / 4] |= (((uint32_t)whole >> (8 * part)) & 255) << (8 * (i % 4));
            }
            #pragma unroll
            for (int part = 0; part < 3; part++) {
                bytes[e][part][warp][group][2 * own] = parts[part][0];
                bytes[e][part][warp][group][2 * own + 1] = parts[part][1];
            }
            all += __shfl_xor_sync(0xffffffffu, all, 1);
            const int other = __shfl_xor_sync(0xffffffffu, all, 2);
            float worth = most > 1e-30f ? most / WHOLE : top > 0x7f800000u ? most : 0.0f;
            if (own == 0) scales[e][warp][group] = make_float4(worth, worth * (float)all, worth * (float)other, 0.0f);
        }
        __syncthreads();
        const uint8_t *up = of[0] + (size_t)(start / 8) * Runs::size, *down = of[1] + (size_t)(start / 8) * Runs::size;
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            uint32_t p[2], q[2];
            float s[2], m[2][2] = {};
            Runs::read(up, r, own, p, s[0], m[0]);
            Runs::read(down, r, own, q, s[1], m[1]);
            const uint32_t a[4] = {p[0], q[0], p[1], q[1]};
            #pragma unroll
            for (int e = 0; e < EIGHTS; e++) {
                int c[4] = {}, high[4];
                uint32_t b0 = bytes[e][2][r][group][own], b1 = bytes[e][2][r][group][own + 4];
                if (Runs::SIGNED) MMA(s8, "s8"); else MMA(u8, "s8");
                #pragma unroll
                for (int i = 0; i < 4; i++) { high[i] = c[i]; c[i] = 0; }
                b0 = bytes[e][1][r][group][own]; b1 = bytes[e][1][r][group][own + 4];
                if (Runs::SIGNED) MMA(s8, "u8"); else MMA(u8, "u8");
                #pragma unroll
                for (int i = 0; i < 4; i++) c[i] *= 256;
                b0 = bytes[e][0][r][group][own]; b1 = bytes[e][0][r][group][own + 4];
                if (Runs::SIGNED) MMA(s8, "u8"); else MMA(u8, "u8");
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    const float4 one = scales[e][r][2 * own + i % 2];
                    const float whole = fmaf((float)high[i], 65536.0f, (float)c[i]);
                    if (Runs::LEAST) sums[e][i] = fmaf(-m[i / 2][0], one.y, fmaf(-m[i / 2][1], one.z, sums[e][i]));
                    sums[e][i] = fmaf(s[i / 2] * one.x, whole, sums[e][i]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int e = 0; e < EIGHTS; e++)
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int vector = first + 8 * e + 2 * own + i % 2, to = i < 2 ? row : row + 8;
            if (vector < count && to < rows) y[(size_t)vector * rows + to] = sums[e][i];
        }
#endif
}

// F16 and BF16 on Tensor Cores, for the picture parts. The weights go in as they are, 16 columns at a time, and an input as the sum of PARTS numbers of
// the weights' format: the first is the nearest one, and the next ones are what is left. Three of BF16 (8 bits each) hold all 24 bits of the input, and so do two
// of F16 (11 bits, and rounding to the nearest gives one more), but for those the 16 inputs are scaled first, since F16 ends at 65504.
template <bool BRAIN, int WARPS, int EIGHTS>
__global__ void tensor_halves(const uint8_t *__restrict__ weights, int runs, int rows, const float *__restrict__ x, float *__restrict__ y, int count) {
#if TENSOR
    static constexpr int PARTS = BRAIN ? 3 : 2;
    __shared__ uint32_t words[EIGHTS][PARTS][WARPS][8][8];
    __shared__ float scales[BRAIN ? 1 : EIGHTS][WARPS][8];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, group = lane / 4, own = lane % 4;
    const int first = blockIdx.y * 8 * EIGHTS, row = (blockIdx.x * WARPS + warp) * 16 + group;
    const size_t size = (size_t)runs * 32;
    const uint8_t *upper = weights + min(row, rows - 1) * size, *lower = weights + min(row + 8, rows - 1) * size;
    float sums[EIGHTS][4] = {};
    for (int start = 0; start < runs; start += WARPS) {
        const int mine = start + warp;
        if (mine < runs)
            #pragma unroll
            for (int e = 0; e < EIGHTS; e++) {
                const int vector = min(first + 8 * e + group, count - 1);
                const float4 in = *(const float4 *)(x + (size_t)vector * runs * 16 + mine * 16 + own * 4);
                float v[4] = {in.x, in.y, in.z, in.w};
                if (!BRAIN) {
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
                    if (own == 0) scales[e][warp][group] = tiny || wild ? 1.0f : __uint_as_float((uint32_t)(power - 14) << 23);
                }
                #pragma unroll
                for (int part = 0; part < PARTS; part++) {
                    uint32_t two[2];
                    #pragma unroll
                    for (int i = 0; i < 4; i += 2) {
                        uint32_t bits[2];
                        #pragma unroll
                        for (int j = 0; j < 2; j++) {
                            if (BRAIN) {
                                // Cut off instead of rounded for the first two, so that the largest inputs stay finite. The last one has 8 bits left.
                                bits[j] = __float_as_uint(v[i + j]) >> 16;
                                v[i + j] -= __uint_as_float(bits[j] << 16);
                            } else {
                                bits[j] = __half_as_ushort(__float2half_rn(v[i + j]));
                                v[i + j] -= half_from(bits[j]);
                            }
                        }
                        two[i / 2] = bits[0] | bits[1] << 16;
                    }
                    words[e][part][warp][group][2 * own] = two[0];
                    words[e][part][warp][group][2 * own + 1] = two[1];
                }
            }
        __syncthreads();
        // All loads come before the products, since they overlap then.
        uint32_t all[WARPS][4];
        #pragma unroll
        for (int r = 0; r < WARPS; r++) {
            const size_t at = (size_t)min(start + r, runs - 1) * 32;
            const uint32_t *up = (const uint32_t *)(upper + at), *down = (const uint32_t *)(lower + at);
            all[r][0] = up[own]; all[r][1] = down[own]; all[r][2] = up[own + 4]; all[r][3] = down[own + 4];
        }
        #pragma unroll
        for (int r = 0; r < WARPS; r++) {
            if (start + r >= runs) break;
            const uint32_t *a = all[r];
            #pragma unroll
            for (int e = 0; e < EIGHTS; e++) {
                float c[4] = {};
                // The smallest parts first.
                #pragma unroll
                for (int part = PARTS - 1; part >= 0; part--) {
                    const uint32_t b0 = words[e][part][r][group][own], b1 = words[e][part][r][group][own + 4];
                    if (BRAIN) HALVES("bf16"); else HALVES("f16");
                }
                #pragma unroll
                for (int i = 0; i < 4; i++) sums[e][i] = BRAIN ? sums[e][i] + c[i] : fmaf(scales[BRAIN ? 0 : e][r][2 * own + i % 2], c[i], sums[e][i]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int e = 0; e < EIGHTS; e++)
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const int vector = first + 8 * e + 2 * own + i % 2, to = i < 2 ? row : row + 8;
            if (vector < count && to < rows) y[(size_t)vector * rows + to] = sums[e][i];
        }
#endif
}

cudaError_t tensor_multiply_halves(bool brain, const uint8_t *weights, uint64_t columns, uint64_t rows, const float *x, float *y, uint64_t count) {
    // Reading the weights takes the most time, so with 64 vectors at once it is almost twice as fast as with 32: 4.4 against 2.4 thousand billion
    // products a second, and tiles in FP32 do 2.1 (tests/gpu:rows speed, 2026-12-24).
#define START(WARPS, EIGHTS)                                                                                   \
    {                                                                                                          \
        const dim3 grid((rows + 16 * WARPS - 1) / (16 * WARPS), (count + 8 * EIGHTS - 1) / (8 * EIGHTS));        \
        if (brain) tensor_halves<true, WARPS, EIGHTS><<<grid, 32 * WARPS>>>(weights, columns / 16, rows, x, y, count); \
        else tensor_halves<false, WARPS, EIGHTS><<<grid, 32 * WARPS>>>(weights, columns / 16, rows, x, y, count); \
    }
    if (count > 32) START(4, 8) else START(4, 4)
#undef START
    return cudaGetLastError();
}

// Split NVFP4, with the method of halves.h. A block has 8 warps with 16 rows each.
template <int EIGHTS>
__global__ void tensor_nvfp4(const uint8_t *__restrict__ weights, int blocks, int rows, const float *__restrict__ x, float *__restrict__ y, int count) {
#if HALVES_TENSOR
    __shared__ HalfStrip<EIGHTS> strip;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, group = lane / 4, own = lane % 4;
    const int first = blockIdx.y * 8 * EIGHTS, row = (blockIdx.x * 8 + warp) * 16 + group, columns = blocks * 64;
    const size_t size = (size_t)blocks * 36;
    // Rows past the end repeat the last one, and their results are dropped.
    const uint8_t *upper = weights + min(row, rows - 1) * size, *lower = weights + min(row + 8, rows - 1) * size;
    float sums[EIGHTS][4] = {};
    for (int part = 0; part < columns / 128; part++) {
        load_halves<Nv16>(strip, x, columns, part * 128, warp, [=](int i) { return first + i < count ? first + i : -1; });
        __syncthreads();
        add_halves<Nv16>(strip, upper, lower, blocks, part, sums);
        __syncthreads();
    }
    const float by[2] = {Nv16::last(upper, blocks), Nv16::last(lower, blocks)};
    #pragma unroll
    for (int e = 0; e < EIGHTS; e++)
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const int vector = first + 8 * e + 2 * own + i % 2, to = i < 2 ? row : row + 8;
            if (vector < count && to < rows) y[(size_t)vector * rows + to] = sums[e][i] * by[i / 2];
        }
#endif
}

cudaError_t tensor_multiply_nvfp4(const uint8_t *weights, uint64_t blocks, uint64_t rows, const float *x, float *y, uint64_t count) {
    const uint32_t across = (rows + 127) / 128;
#define START(EIGHTS) tensor_nvfp4<EIGHTS><<<dim3(across, (count + 8 * EIGHTS - 1) / (8 * EIGHTS)), 256>>>(weights, blocks, rows, x, y, count)
    if (count > 32) START(8); else if (count > 16) START(4); else if (count > 8) START(2); else START(1);
#undef START
    return cudaGetLastError();
}

// Whether the card has Tensor Cores for whole numbers. The variable RATTLE_TENSOR=0 turns them off, to compare.
bool has_tensor(int device) {
    static int known[8];
    if (device < 0 || device >= 8) return false;
    if (!known[device]) {
        int major = 0;
        const char *off = getenv("RATTLE_TENSOR");
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device)) return false;
        known[device] = major >= 8 && !(off && *off == '0') ? 1 : 2;
    }
    return known[device] == 1;
}

cudaError_t tensor_multiply(const uint8_t *weights, uint64_t blocks, uint64_t rows, const float *x, float *y, uint64_t count) {
    // Blocks that take 32 vectors at once load the weights a quarter as often. They need enough work to keep the card busy.
    bool many = count > 16 && (rows + 127) / 128 * ((count + 31) / 32) >= 47;
    uint64_t across = many ? (count + 31) / 32 : (count + 7) / 8;
#if TENSOR
    static const char *cp_env = getenv("RATTLE_CP_ASYNC");
    const bool use_cp = !(cp_env && *cp_env == '0') && ((uintptr_t)weights & 15) == 0 && (blocks % 8 == 0);
    if (many && use_cp) {
        tensor_product_cpasync<8, 4><<<dim3((rows + 127) / 128, across), 256>>>(weights, blocks, rows, x, y, count);
        return cudaGetLastError();
    }
#endif
    if (many) tensor_product<8, 4><<<dim3((rows + 127) / 128, across), 256>>>(weights, blocks, rows, x, y, count);
    else tensor_product<8, 1><<<dim3((rows + 127) / 128, across), 256>>>(weights, blocks, rows, x, y, count);
    return cudaGetLastError();
}

cudaError_t tensor_multiply_q4k(const uint8_t *weights, uint64_t blocks, uint64_t rows, const float *x, float *y, uint64_t count) {
    bool many = count > 16 && (rows + 127) / 128 * ((count + 31) / 32) >= 47;
    uint32_t across = (rows + 127) / 128;
    if (many) tensor_q4k<8, 4><<<dim3(across, (count + 31) / 32), 256>>>(weights, blocks, rows, x, y, count);
    else tensor_q4k<8, 1><<<dim3(across, (count + 7) / 8), 256>>>(weights, blocks, rows, x, y, count);
    return cudaGetLastError();
}


#define FOR_RUNS(format, WITH)                                                                                 \
    switch (format) {                                                                                          \
        case 10: WITH(Q2Runs) case 11: WITH(Q3Runs) case 13: WITH(Q5Runs) case 16: WITH(I2XXSRuns) case 18: WITH(I3XXSRuns) \
        case 19: WITH(I1SRuns) case 21: WITH(I3SRuns) case 23: WITH(Q4XRuns)                                   \
    }
template <typename Runs>
static cudaError_t start_runs(const uint8_t *weights, uint64_t blocks, uint64_t rows, const float *x, float *y, uint64_t count) {
    bool many = count > 16 && (rows + 127) / 128 * ((count + 31) / 32) >= 47;
    uint32_t across = (rows + 127) / 128;
    if (many) tensor_runs<Runs, 8, 4><<<dim3(across, (count + 31) / 32), 256>>>(weights, blocks, rows, x, y, count);
    else tensor_runs<Runs, 8, 1><<<dim3(across, (count + 7) / 8), 256>>>(weights, blocks, rows, x, y, count);
    return cudaGetLastError();
}
cudaError_t tensor_multiply_runs(uint32_t format, const uint8_t *weights, uint64_t blocks, uint64_t rows, const float *x, float *y, uint64_t count) {
#define START(Runs) return start_runs<Runs>(weights, blocks, rows, x, y, count);
    FOR_RUNS(format, START)
#undef START
    return cudaErrorInvalidValue;
}
bool has_runs(uint32_t format, uint64_t block_size) {
    static const uint64_t sizes[24] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 84, 110, 0, 176, 0, 0, 66, 0, 98, 50, 0, 110, 0, 136};
    return format < 24 && sizes[format] && sizes[format] == block_size;
}
