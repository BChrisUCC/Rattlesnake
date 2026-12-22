// Products of split Q8_0 matrices with several vectors on Tensor Cores (the 3060 Ti has them, the P100 doesn't).
//
// The Tensor Cores multiply whole numbers of 8 bits and add exactly. The weights are such numbers. Each run of 32 inputs is
// written as whole numbers of 24 bits with one scale, and their three bytes are multiplied one after another. So only the 24 bits
// round, about as FP32 does, and the sums of the runs, which are FP32.
#include "formats.h"
#include "shim.h"

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define TENSOR 1
#else
#define TENSOR 0
#endif

#if TENSOR
// Adds 16 rows of 32 weights times 8 columns of 32 bytes to `c`. A warp has both in the order that the hardware wants.
#define MMA(KIND)                                                                                              \
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8." KIND ".s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" \
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])                                              \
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
                MMA("s8");
                for (int i = 0; i < 4; i++) { high[i] = c[i]; c[i] = 0; }
                b0 = bytes[e][1][r][group][own]; b1 = bytes[e][1][r][group][own + 4];
                MMA("u8");
                for (int i = 0; i < 4; i++) c[i] *= 256;
                b0 = bytes[e][0][r][group][own]; b1 = bytes[e][0][r][group][own + 4];
                MMA("u8");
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
    if (many) tensor_product<8, 4><<<dim3((rows + 127) / 128, across), 256>>>(weights, blocks, rows, x, y, count);
    else tensor_product<8, 1><<<dim3((rows + 127) / 128, across), 256>>>(weights, blocks, rows, x, y, count);
    return cudaGetLastError();
}
