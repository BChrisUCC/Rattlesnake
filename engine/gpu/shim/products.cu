// Products of packed matrices with vectors, and unpacking for the tests.
#include "formats.h"
#include "lanes.h"
#include "readers.h"
#include "shim.h"

// Where the Tensor Cores were faster when measured (tests/gpu:rows speed). They need enough blocks to fill the card.
static bool tensor_pays(uint64_t rows, uint64_t count) { return count > 4 && rows >= 512 && rows * count >= 12288; }

// A block has 8 warps. Each computes one row with up to AT_ONCE inputs, so that it unpacks each weight once for all of them.
// If WIDE, all 8 share one row. That is faster for a few long rows, which would leave most of the card idle.
template <typename Format, int AT_ONCE, bool WIDE>
__global__ void multiply(const uint8_t *weights, int blocks, int rows, const float *x, float *y, int count) {
    __shared__ float share[WIDE ? 8 * AT_ONCE : 1];
    int warp = threadIdx.x / 32, row = WIDE ? blockIdx.x : blockIdx.x * 8 + warp;
    if (row >= rows) return;
    int first = blockIdx.y * AT_ONCE, columns = blocks * Format::len, inputs = min(count - first, AT_ONCE);
    const uint8_t *own = weights + (size_t)row * blocks * Format::size;
    float sums[AT_ONCE] = {};
    for (int g = WIDE ? threadIdx.x : threadIdx.x % 32; g < columns / 8; g += WIDE ? 256 : 32) {
        float w[8];
        Format::unpack(own, blocks, g, w);
        for (int i = 0; i < inputs; i++) {
            const float4 *in = (const float4 *)(x + (size_t)(first + i) * columns) + 2 * g;
            // 16 bytes at a time, since a load of 4 would touch just as many cache lines.
            float4 a = in[0], b = in[1];
            float sum = fmaf(w[0], a.x, sums[i]);
            sum = fmaf(w[1], a.y, sum);
            sum = fmaf(w[2], a.z, sum);
            sum = fmaf(w[3], a.w, sum);
            sum = fmaf(w[4], b.x, sum);
            sum = fmaf(w[5], b.y, sum);
            sum = fmaf(w[6], b.z, sum);
            sums[i] = fmaf(w[7], b.w, sum);
        }
    }
    for (int i = 0; i < inputs; i++) {
        for (int far = 16; far; far >>= 1) sums[i] += __shfl_xor_sync(0xffffffffu, sums[i], far);
        if (WIDE && threadIdx.x % 32 == 0) share[i * 8 + warp] = sums[i];
    }
    if (WIDE) __syncthreads();
    if (threadIdx.x % 32 || (WIDE && warp)) return;
    for (int i = 0; i < inputs; i++) {
        float sum = sums[i];
        if (WIDE) for (int w = 1; w < 8; w++) sum += share[i * 8 + w];
        y[(size_t)(first + i) * rows + row] = sum;
    }
}

__device__ __forceinline__ float dot4_swar_f32(uint32_t q4, float4 xv) {
    float xs = xv.x + xv.y + xv.z + xv.w;
    float r = -32.0f * xs;
    r = fmaf((float)(q4 & 0xffu), xv.x, r);
    r = fmaf((float)((q4 >> 8) & 0xffu), xv.y, r);
    r = fmaf((float)((q4 >> 16) & 0xffu), xv.z, r);
    r = fmaf((float)(q4 >> 24), xv.w, r);
    return r;
}

// Fast decode (count == 1) Q6_K matvec: 16 threads per super-block (2 super-blocks/warp),
// SWAR 4-byte extraction with folded -32 bias, KROWS rows per warp to reuse `x` in registers.
// `sm_60` (24 KB L1/Tex) prefers KROWS=8 to eliminate `x` thrashing; `sm_86` (128 KB L1) prefers KROWS=2.
template <int WARPS, int KROWS>
__global__ __launch_bounds__(WARPS * 32)
void multiply_q6k_decode(const uint8_t *__restrict__ weights, int blocks, int rows, const float *__restrict__ x, float *__restrict__ y) {
    int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    int r0 = (blockIdx.x * WARPS + warp) * KROWS;
    if (r0 >= rows) return;
    int sb_off = lane >> 4, t = lane & 15, p = t >> 3, l = t & 7, is = l >> 2;
    float sums[KROWS] = {};
    for (int b = sb_off; b < blocks; b += 2) {
        const float4 *xb = (const float4 *)(x + (size_t)b * 256 + p * 128 + l * 4);
        float4 x0 = __ldg(xb), x1 = __ldg(xb + 8), x2 = __ldg(xb + 16), x3 = __ldg(xb + 24);
        #pragma unroll
        for (int k = 0; k < KROWS; k++) {
            int rk = r0 + k;
            if (rk < rows) {
                const uint8_t *blk = weights + ((size_t)rk * blocks + b) * 210;
                const uint16_t *ql0p = (const uint16_t *)(blk + p * 64 + l * 4);
                const uint16_t *ql1p = (const uint16_t *)(blk + p * 64 + 32 + l * 4);
                const uint16_t *qhp  = (const uint16_t *)(blk + 128 + p * 32 + l * 4);
                uint32_t ql0 = (uint32_t)__ldg(ql0p) | ((uint32_t)__ldg(ql0p + 1) << 16);
                uint32_t ql1 = (uint32_t)__ldg(ql1p) | ((uint32_t)__ldg(ql1p + 1) << 16);
                uint32_t qh0 = (uint32_t)__ldg(qhp)  | ((uint32_t)__ldg(qhp + 1) << 16);
                uint32_t q0 = (ql0 & 0x0f0f0f0fu) | (((qh0     ) & 0x03030303u) << 4);
                uint32_t q1 = (ql1 & 0x0f0f0f0fu) | (((qh0 >> 2) & 0x03030303u) << 4);
                uint32_t q2 = ((ql0 >> 4) & 0x0f0f0f0fu) | (((qh0 >> 4) & 0x03030303u) << 4);
                uint32_t q3 = ((ql1 >> 4) & 0x0f0f0f0fu) | (((qh0 >> 6) & 0x03030303u) << 4);
                float d = __half2float(__ushort_as_half(__ldg((const uint16_t *)(blk + 208))));
                const int8_t *sc = (const int8_t *)(blk + 192 + p * 8 + is);
                float s0 = d * __ldg(sc + 0), s1 = d * __ldg(sc + 2), s2 = d * __ldg(sc + 4), s3 = d * __ldg(sc + 6);
                sums[k] = fmaf(s0, dot4_swar_f32(q0, x0),
                          fmaf(s1, dot4_swar_f32(q1, x1),
                          fmaf(s2, dot4_swar_f32(q2, x2),
                          fmaf(s3, dot4_swar_f32(q3, x3), sums[k]))));
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < KROWS; k++) {
        for (int far = 16; far; far >>= 1) sums[k] += __shfl_xor_sync(0xffffffffu, sums[k], far);
        if (!lane && r0 + k < rows) y[r0 + k] = sums[k];
    }
}

// Coalesced Q6_K matvec for batched / wide shapes.
// Every ql and qh byte is loaded exactly once via 2-byte aligned loads (210 is even), with deferred scaling.
template <int AT_ONCE, bool WIDE>
__global__ void multiply_q6k(const uint8_t *weights, int blocks, int rows, const float *x, float *y, int count) {
    __shared__ float share[WIDE ? 8 * AT_ONCE : 1];
    int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    int row = WIDE ? blockIdx.x : blockIdx.x * 8 + warp;
    if (row >= rows) return;
    int first = blockIdx.y * AT_ONCE, columns = blocks * 256, inputs = min(count - first, AT_ONCE);
    const uint8_t *own = weights + (size_t)row * blocks * 210;
    int p = lane >> 4, l = lane & 15, is = l >> 3;
    float sums[AT_ONCE] = {};
    for (int b = WIDE ? warp : 0; b < blocks; b += WIDE ? 8 : 1) {
        const uint8_t *blk = own + (size_t)b * 210;
        uint16_t ql0 = *(const uint16_t *)(blk + p * 64 + l * 2);
        uint16_t ql1 = *(const uint16_t *)(blk + p * 64 + 32 + l * 2);
        uint16_t qh0 = *(const uint16_t *)(blk + 128 + p * 32 + l * 2);
        float d = half_at(blk + 208);
        const int8_t *sc = (const int8_t *)(blk + 192 + p * 8 + is);
        float s0 = d * sc[0], s1 = d * sc[2], s2 = d * sc[4], s3 = d * sc[6];

        float q0a = (float)((int)((ql0 & 0x0f) | ((qh0 & 0x03) << 4)) - 32);
        float q0b = (float)((int)(((ql0 >> 8) & 0x0f) | (((qh0 >> 8) & 0x03) << 4)) - 32);
        float q1a = (float)((int)((ql1 & 0x0f) | (((qh0 >> 2) & 0x03) << 4)) - 32);
        float q1b = (float)((int)(((ql1 >> 8) & 0x0f) | (((qh0 >> 10) & 0x03) << 4)) - 32);
        float q2a = (float)((int)(((ql0 >> 4) & 0x0f) | (((qh0 >> 4) & 0x03) << 4)) - 32);
        float q2b = (float)((int)(((ql0 >> 12) & 0x0f) | (((qh0 >> 12) & 0x03) << 4)) - 32);
        float q3a = (float)((int)(((ql1 >> 4) & 0x0f) | (((qh0 >> 6) & 0x03) << 4)) - 32);
        float q3b = (float)((int)(((ql1 >> 12) & 0x0f) | (((qh0 >> 14) & 0x03) << 4)) - 32);

        size_t x_off = (size_t)b * 256 + p * 128 + l * 2;
        for (int i = 0; i < inputs; i++) {
            const float *xb = x + (size_t)(first + i) * columns + x_off;
            float2 x0 = *(const float2 *)(xb);
            float2 x1 = *(const float2 *)(xb + 32);
            float2 x2 = *(const float2 *)(xb + 64);
            float2 x3 = *(const float2 *)(xb + 96);
            float v = s0 * fmaf(q0a, x0.x, q0b * x0.y);
            v = fmaf(s1, fmaf(q1a, x1.x, q1b * x1.y), v);
            v = fmaf(s2, fmaf(q2a, x2.x, q2b * x2.y), v);
            sums[i] = fmaf(s3, fmaf(q3a, x3.x, q3b * x3.y), sums[i] + v);
        }
    }
    for (int i = 0; i < inputs; i++) {
        for (int far = 16; far; far >>= 1) sums[i] += __shfl_xor_sync(0xffffffffu, sums[i], far);
        if (WIDE && lane == 0) share[i * 8 + warp] = sums[i];
    }
    if (WIDE) __syncthreads();
    if (lane || (WIDE && warp)) return;
    for (int i = 0; i < inputs; i++) {
        float sum = sums[i];
        if (WIDE) for (int w = 1; w < 8; w++) sum += share[i * 8 + w];
        y[(size_t)(first + i) * rows + row] = sum;
    }
}

// Deferred-scale Q8_0 split matvec: unpacks int8s once and applies the block scale after the 8-element dot product.
template <int AT_ONCE, bool WIDE>
__global__ void multiply_q80split(const uint8_t *weights, int blocks, int rows, const float *x, float *y, int count) {
    __shared__ float share[WIDE ? 8 * AT_ONCE : 1];
    int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    int row = WIDE ? blockIdx.x : blockIdx.x * 8 + warp;
    if (row >= rows) return;
    int first = blockIdx.y * AT_ONCE, columns = blocks * 32, inputs = min(count - first, AT_ONCE);
    const uint8_t *own = weights + (size_t)row * blocks * 34;
    const uint2 *nums = (const uint2 *)own;
    const uint8_t *scales = own + blocks * 32;
    float sums[AT_ONCE] = {};
    for (int g = WIDE ? threadIdx.x : lane; g < columns / 8; g += WIDE ? 256 : 32) {
        float scale = half_at(scales + (g >> 2) * 2);
        uint2 q = nums[g];
        float w0 = (float)(int8_t)(q.x);
        float w1 = (float)(int8_t)(q.x >> 8);
        float w2 = (float)(int8_t)(q.x >> 16);
        float w3 = (float)(int8_t)(q.x >> 24);
        float w4 = (float)(int8_t)(q.y);
        float w5 = (float)(int8_t)(q.y >> 8);
        float w6 = (float)(int8_t)(q.y >> 16);
        float w7 = (float)(int8_t)(q.y >> 24);
        for (int i = 0; i < inputs; i++) {
            const float4 *in = (const float4 *)(x + (size_t)(first + i) * columns) + 2 * g;
            float4 a = in[0], b = in[1];
            float d0 = fmaf(w3, a.w, fmaf(w2, a.z, fmaf(w1, a.y, w0 * a.x)));
            float d1 = fmaf(w7, b.w, fmaf(w6, b.z, fmaf(w5, b.y, w4 * b.x)));
            sums[i] = fmaf(scale, d0 + d1, sums[i]);
        }
    }
    for (int i = 0; i < inputs; i++) {
        for (int far = 16; far; far >>= 1) sums[i] += __shfl_xor_sync(0xffffffffu, sums[i], far);
        if (WIDE && lane == 0) share[i * 8 + warp] = sums[i];
    }
    if (WIDE) __syncthreads();
    if (lane || (WIDE && warp)) return;
    for (int i = 0; i < inputs; i++) {
        float sum = sums[i];
        if (WIDE) for (int w = 1; w < 8; w++) sum += share[i * 8 + w];
        y[(size_t)(first + i) * rows + row] = sum;
    }
}

// `multiply_q80split` for one vector and many rows, with the same bits. A warp has ROWS rows, so that it loads each part of the vector
// once for all of them: the vector's floats take four times the bytes of a row's weights, and the P100 (sm_60) has only 24 KB of L1
// for them. Each thread loads AHEAD of its parts of a row before it computes, as loads that don't wait for each other overlap. That is what
// helps the 3060 Ti (sm_86). The order of the sums in each lane must stay as in `multiply_q80split`. A block has 4 warps.
template <int ROWS, int AHEAD>
__global__ void multiply_q80split_one(const uint8_t *__restrict__ weights, int blocks, int rows, const float *__restrict__ x, float *__restrict__ y) {
    int warp = threadIdx.x / 32, lane = threadIdx.x & 31, row = (blockIdx.x * 4 + warp) * ROWS;
    if (row >= rows) return;
    int groups = blocks * 4, many = min(rows - row, ROWS);
    size_t size = (size_t)blocks * 34;
    const uint8_t *own = weights + row * size;
    float sums[ROWS] = {};
    for (int g = lane; g < groups; g += 32 * AHEAD) {
        float4 a[AHEAD], b[AHEAD];
        uint2 q[ROWS][AHEAD];
        float scale[ROWS][AHEAD];
        #pragma unroll
        for (int u = 0; u < AHEAD; u++) if (g + 32 * u < groups) {
            const float4 *in = (const float4 *)x + 2 * (g + 32 * u);
            a[u] = in[0];
            b[u] = in[1];
        }
        #pragma unroll
        for (int k = 0; k < ROWS; k++) if (k < many)
            #pragma unroll
            for (int u = 0; u < AHEAD; u++) if (g + 32 * u < groups) {
                q[k][u] = ((const uint2 *)(own + k * size))[g + 32 * u];
                scale[k][u] = half_at(own + k * size + blocks * 32 + ((g + 32 * u) >> 2) * 2);
            }
        #pragma unroll
        for (int k = 0; k < ROWS; k++) if (k < many)
            #pragma unroll
            for (int u = 0; u < AHEAD; u++) if (g + 32 * u < groups) {
                uint2 w = q[k][u];
                float d0 = fmaf((float)(int8_t)(w.x >> 24), a[u].w, fmaf((float)(int8_t)(w.x >> 16), a[u].z, fmaf((float)(int8_t)(w.x >> 8), a[u].y, (float)(int8_t)w.x * a[u].x)));
                float d1 = fmaf((float)(int8_t)(w.y >> 24), b[u].w, fmaf((float)(int8_t)(w.y >> 16), b[u].z, fmaf((float)(int8_t)(w.y >> 8), b[u].y, (float)(int8_t)w.y * b[u].x)));
                sums[k] = fmaf(scale[k][u], d0 + d1, sums[k]);
            }
    }
    #pragma unroll
    for (int k = 0; k < ROWS; k++) {
        if (k >= many) continue;
        for (int far = 16; far; far >>= 1) sums[k] += __shfl_xor_sync(0xffffffffu, sums[k], far);
        if (!lane) y[row + k] = sums[k];
    }
}

// Q4_K for one vector and many rows. A warp has ROWS rows and two blocks at a time, and each lane two words of a block: 8 weights of one run of 32
// and 8 of the next. A weight's 4 bits go into a float from 1 to 2, f = 1 + q / 16, with one `prmt` instead of a conversion, so that the sum of
// (scale * q - min) * x is 16 * scale * sum(f * x) - (16 * scale + min) * sum(x), and sum(x) serves all rows of the warp. The bits differ from
// `multiply`'s, the error doesn't (tools/probe/q4kprobe.cu, 2026-12-22: 3e-7 for both). It takes 36 to 45% less time on the 3060 Ti (sm_86) with 2 rows
// and 50 to 64% less on the P100 (sm_60) with 4, or 8 for very long rows. A row has to start at a multiple of 16 bytes, since the heads are loaded as 16. A block has 4 warps.
template <int ROWS>
__global__ void multiply_q4k_one(const uint8_t *__restrict__ weights, int blocks, int rows, const float *__restrict__ x, float *__restrict__ y) {
    int warp = threadIdx.x / 32, lane = threadIdx.x & 31, row = (blockIdx.x * 4 + warp) * ROWS;
    if (row >= rows) return;
    int many = min(rows - row, ROWS), p = (lane & 15) >> 2, i = lane & 3;
    size_t size = (size_t)blocks * 144;
    const uint8_t *own = weights + row * size;
    float sums[ROWS] = {};
    for (int at = lane >> 4; at < blocks; at += 2) {
        const float4 *in = (const float4 *)(x + (size_t)at * 256 + p * 64) + 2 * i;
        float4 a[2] = {in[0], in[1]}, b[2] = {in[8], in[9]};
        uint4 head[ROWS];
        uint2 q[ROWS];
        #pragma unroll
        for (int k = 0; k < ROWS; k++) if (k < many) {
            const uint8_t *block = own + k * size + (size_t)at * 144;
            head[k] = *(const uint4 *)block;
            q[k] = ((const uint2 *)(block + 16 + p * 32))[i];
        }
        float xa = 0, xb = 0;
        #pragma unroll
        for (int e = 0; e < 2; e++) {
            xa += (a[e].x + a[e].y) + (a[e].z + a[e].w);
            xb += (b[e].x + b[e].y) + (b[e].z + b[e].w);
        }
        #pragma unroll
        for (int k = 0; k < ROWS; k++) if (k < many) {
            uint32_t scales, mins;
            six_bits(head[k], p, scales, mins);
            float scale = half_of(head[k].x) * 16.0f, min = half_of(head[k].x >> 16);
            float s0 = scale * (float)byte_of(scales, 0), s1 = scale * (float)byte_of(scales, 1);
            float m0 = fmaf(min, (float)byte_of(mins, 0), s0), m1 = fmaf(min, (float)byte_of(mins, 1), s1);
            float d0 = 0, d1 = 0;
            #pragma unroll
            for (int e = 0; e < 2; e++) {
                uint32_t word = e ? q[k].y : q[k].x, l = ((word << 3) & 0x78787878u) | 0x80808080u, h = ((word >> 1) & 0x78787878u) | 0x80808080u;
                d0 = fmaf(placed(l, 3), a[e].w, fmaf(placed(l, 2), a[e].z, fmaf(placed(l, 1), a[e].y, fmaf(placed(l, 0), a[e].x, d0))));
                d1 = fmaf(placed(h, 3), b[e].w, fmaf(placed(h, 2), b[e].z, fmaf(placed(h, 1), b[e].y, fmaf(placed(h, 0), b[e].x, d1))));
            }
            sums[k] = fmaf(s0, d0, fmaf(-m0, xa, fmaf(s1, d1, fmaf(-m1, xb, sums[k]))));
        }
    }
    #pragma unroll
    for (int k = 0; k < ROWS; k++) {
        if (k >= many) continue;
        for (int far = 16; far; far >>= 1) sums[k] += __shfl_xor_sync(0xffffffffu, sums[k], far);
        if (!lane) y[row + k] = sums[k];
    }
}

// `multiply_q4k_one` for a few vectors at once, with the same bits as one call for each. The weights are loaded and put into floats once for all of them.
template <int ROWS, int VECTORS>
__global__ void multiply_q4k_few(const uint8_t *__restrict__ weights, int blocks, int rows, const float *__restrict__ x, float *__restrict__ y) {
    int warp = threadIdx.x / 32, lane = threadIdx.x & 31, row = (blockIdx.x * 4 + warp) * ROWS;
    if (row >= rows) return;
    int many = min(rows - row, ROWS), p = (lane & 15) >> 2, i = lane & 3;
    size_t size = (size_t)blocks * 144, columns = (size_t)blocks * 256;
    // Rows past the end repeat the last one, and their results are dropped. That takes fewer instructions than leaving them out.
    const uint8_t *own[ROWS];
    #pragma unroll
    for (int k = 0; k < ROWS; k++) own[k] = weights + (row + min(k, many - 1)) * size;
    const float4 *inputs = (const float4 *)(x + p * 64) + 2 * i;
    const int to = 16 + p * 32 + i * 8;
    float sums[ROWS][VECTORS] = {};
    for (int at = lane >> 4; at < blocks; at += 2) {
        const float4 *in = inputs + at * 64;
        float4 a[VECTORS][2], b[VECTORS][2];
        uint4 head[ROWS];
        uint2 q[ROWS];
        #pragma unroll
        for (int v = 0; v < VECTORS; v++) {
            const float4 *from = in + v * (columns / 4);
            a[v][0] = from[0]; a[v][1] = from[1]; b[v][0] = from[8]; b[v][1] = from[9];
        }
        #pragma unroll
        for (int k = 0; k < ROWS; k++) {
            const uint8_t *block = own[k] + at * 144;
            head[k] = *(const uint4 *)block;
            q[k] = *(const uint2 *)(block + to);
        }
        float xa[VECTORS], xb[VECTORS];
        #pragma unroll
        for (int v = 0; v < VECTORS; v++) {
            xa[v] = xb[v] = 0;
            #pragma unroll
            for (int e = 0; e < 2; e++) {
                xa[v] += (a[v][e].x + a[v][e].y) + (a[v][e].z + a[v][e].w);
                xb[v] += (b[v][e].x + b[v][e].y) + (b[v][e].z + b[v][e].w);
            }
        }
        #pragma unroll
        for (int k = 0; k < ROWS; k++) {
            uint32_t scales, mins;
            six_bits(head[k], p, scales, mins);
            float scale = half_of(head[k].x) * 16.0f, min = half_of(head[k].x >> 16);
            float s0 = scale * (float)byte_of(scales, 0), s1 = scale * (float)byte_of(scales, 1);
            float m0 = fmaf(min, (float)byte_of(mins, 0), s0), m1 = fmaf(min, (float)byte_of(mins, 1), s1);
            float d0[VECTORS] = {}, d1[VECTORS] = {};
            #pragma unroll
            for (int e = 0; e < 2; e++) {
                uint32_t word = e ? q[k].y : q[k].x, l = ((word << 3) & 0x78787878u) | 0x80808080u, h = ((word >> 1) & 0x78787878u) | 0x80808080u;
                float f[4], g[4];
                #pragma unroll
                for (int j = 0; j < 4; j++) { f[j] = placed(l, j); g[j] = placed(h, j); }
                #pragma unroll
                for (int v = 0; v < VECTORS; v++) {
                    d0[v] = fmaf(f[3], a[v][e].w, fmaf(f[2], a[v][e].z, fmaf(f[1], a[v][e].y, fmaf(f[0], a[v][e].x, d0[v]))));
                    d1[v] = fmaf(g[3], b[v][e].w, fmaf(g[2], b[v][e].z, fmaf(g[1], b[v][e].y, fmaf(g[0], b[v][e].x, d1[v]))));
                }
            }
            #pragma unroll
            for (int v = 0; v < VECTORS; v++) sums[k][v] = fmaf(s0, d0[v], fmaf(-m0, xa[v], fmaf(s1, d1[v], fmaf(-m1, xb[v], sums[k][v]))));
        }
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

// `multiply_q6k` and `multiply_q80split` for a few vectors and many rows, with the same bits. A warp computes ROWS rows at once,
// so that each part of the vectors is loaded once for all of them. A block has 4 warps.
template <int AT_ONCE, int ROWS>
__global__ void multiply_q6k_rows(const uint8_t *__restrict__ weights, int blocks, int rows, const float *__restrict__ x, float *__restrict__ y, int count) {
    int warp = threadIdx.x / 32, lane = threadIdx.x & 31, row = (blockIdx.x * 4 + warp) * ROWS;
    if (row >= rows) return;
    int first = blockIdx.y * AT_ONCE, columns = blocks * 256, inputs = min(count - first, AT_ONCE), many = min(rows - row, ROWS);
    int p = lane >> 4, l = lane & 15, is = l >> 3;
    float sums[ROWS][AT_ONCE] = {};
    for (int b = 0; b < blocks; b++) {
        float s[ROWS][4], q[ROWS][8];
        #pragma unroll
        for (int k = 0; k < ROWS; k++) {
            if (k >= many) continue;
            const uint8_t *blk = weights + ((size_t)(row + k) * blocks + b) * 210;
            uint32_t ql0 = *(const uint16_t *)(blk + p * 64 + l * 2);
            uint32_t ql1 = *(const uint16_t *)(blk + p * 64 + 32 + l * 2);
            uint32_t qh = *(const uint16_t *)(blk + 128 + p * 32 + l * 2);
            float d = half_at(blk + 208);
            const int8_t *sc = (const int8_t *)(blk + 192 + p * 8 + is);
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                uint32_t low = (j & 1 ? ql1 : ql0) >> (j & 2 ? 4 : 0), high = qh >> (2 * j);
                s[k][j] = d * sc[2 * j];
                q[k][2 * j] = (float)((int)((low & 0x0f) | ((high & 0x03) << 4)) - 32);
                q[k][2 * j + 1] = (float)((int)(((low >> 8) & 0x0f) | (((high >> 8) & 0x03) << 4)) - 32);
            }
        }
        size_t x_off = (size_t)b * 256 + p * 128 + l * 2;
        #pragma unroll
        for (int i = 0; i < AT_ONCE; i++) {
            if (i >= inputs) break;
            const float *xb = x + (size_t)(first + i) * columns + x_off;
            float2 x0 = *(const float2 *)(xb), x1 = *(const float2 *)(xb + 32), x2 = *(const float2 *)(xb + 64), x3 = *(const float2 *)(xb + 96);
            #pragma unroll
            for (int k = 0; k < ROWS; k++) {
                float v = s[k][0] * fmaf(q[k][0], x0.x, q[k][1] * x0.y);
                v = fmaf(s[k][1], fmaf(q[k][2], x1.x, q[k][3] * x1.y), v);
                v = fmaf(s[k][2], fmaf(q[k][4], x2.x, q[k][5] * x2.y), v);
                sums[k][i] = fmaf(s[k][3], fmaf(q[k][6], x3.x, q[k][7] * x3.y), sums[k][i] + v);
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < ROWS; k++)
        #pragma unroll
        for (int i = 0; i < AT_ONCE; i++) {
            if (k >= many || i >= inputs) continue;
            for (int far = 16; far; far >>= 1) sums[k][i] += __shfl_xor_sync(0xffffffffu, sums[k][i], far);
            if (!lane) y[(size_t)(first + i) * rows + row + k] = sums[k][i];
        }
}

template <int AT_ONCE, int ROWS>
__global__ void multiply_q80split_rows(const uint8_t *__restrict__ weights, int blocks, int rows, const float *__restrict__ x, float *__restrict__ y, int count) {
    int warp = threadIdx.x / 32, lane = threadIdx.x & 31, row = (blockIdx.x * 4 + warp) * ROWS;
    if (row >= rows) return;
    int first = blockIdx.y * AT_ONCE, columns = blocks * 32, inputs = min(count - first, AT_ONCE), many = min(rows - row, ROWS);
    float sums[ROWS][AT_ONCE] = {};
    for (int g = lane; g < columns / 8; g += 32) {
        float scale[ROWS], w[ROWS][8];
        #pragma unroll
        for (int k = 0; k < ROWS; k++) {
            if (k >= many) continue;
            const uint8_t *own = weights + (size_t)(row + k) * blocks * 34;
            scale[k] = half_at(own + blocks * 32 + (g >> 2) * 2);
            uint2 q = ((const uint2 *)own)[g];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                w[k][j] = (float)(int8_t)(q.x >> (8 * j));
                w[k][4 + j] = (float)(int8_t)(q.y >> (8 * j));
            }
        }
        #pragma unroll
        for (int i = 0; i < AT_ONCE; i++) {
            if (i >= inputs) break;
            const float4 *in = (const float4 *)(x + (size_t)(first + i) * columns) + 2 * g;
            float4 a = in[0], b = in[1];
            #pragma unroll
            for (int k = 0; k < ROWS; k++) {
                float d0 = fmaf(w[k][3], a.w, fmaf(w[k][2], a.z, fmaf(w[k][1], a.y, w[k][0] * a.x)));
                float d1 = fmaf(w[k][7], b.w, fmaf(w[k][6], b.z, fmaf(w[k][5], b.y, w[k][4] * b.x)));
                sums[k][i] = fmaf(scale[k], d0 + d1, sums[k][i]);
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < ROWS; k++)
        #pragma unroll
        for (int i = 0; i < AT_ONCE; i++) {
            if (k >= many || i >= inputs) continue;
            for (int far = 16; far; far >>= 1) sums[k][i] += __shfl_xor_sync(0xffffffffu, sums[k][i], far);
            if (!lane) y[(size_t)(first + i) * rows + row + k] = sums[k][i];
        }
}

// `multiply_q80split_one` for 2 to 5 vectors at once, with the same bits as one at a time. The weights are loaded and unpacked once for all vectors.
template <int ROWS, int AHEAD, int VECTORS>
__global__ void multiply_q80split_few(const uint8_t *__restrict__ weights, int blocks, int rows, const float *__restrict__ x, float *__restrict__ y) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, row = (blockIdx.x * 4 + warp) * ROWS;
    if (row >= rows) return;
    const int groups = blocks * 4, many = min(rows - row, ROWS);
    const size_t size = (size_t)blocks * 34;
    const uint8_t *own = weights + row * size;
    float sums[ROWS][VECTORS] = {};
    for (int g = lane; g < groups; g += 32 * AHEAD) {
        float4 a[AHEAD][VECTORS], b[AHEAD][VECTORS];
        uint2 q[ROWS][AHEAD];
        float scale[ROWS][AHEAD];
        #pragma unroll
        for (int u = 0; u < AHEAD; u++) if (g + 32 * u < groups)
            #pragma unroll
            for (int i = 0; i < VECTORS; i++) {
                const float4 *in = (const float4 *)(x + (size_t)i * blocks * 32) + 2 * (g + 32 * u);
                a[u][i] = in[0];
                b[u][i] = in[1];
            }
        #pragma unroll
        for (int k = 0; k < ROWS; k++) if (k < many)
            #pragma unroll
            for (int u = 0; u < AHEAD; u++) if (g + 32 * u < groups) {
                q[k][u] = ((const uint2 *)(own + k * size))[g + 32 * u];
                scale[k][u] = half_at(own + k * size + blocks * 32 + ((g + 32 * u) >> 2) * 2);
            }
        #pragma unroll
        for (int k = 0; k < ROWS; k++) if (k < many)
            #pragma unroll
            for (int u = 0; u < AHEAD; u++) if (g + 32 * u < groups) {
                const uint2 w = q[k][u];
                const float w0 = (float)(int8_t)w.x, w1 = (float)(int8_t)(w.x >> 8), w2 = (float)(int8_t)(w.x >> 16), w3 = (float)(int8_t)(w.x >> 24);
                const float w4 = (float)(int8_t)w.y, w5 = (float)(int8_t)(w.y >> 8), w6 = (float)(int8_t)(w.y >> 16), w7 = (float)(int8_t)(w.y >> 24);
                #pragma unroll
                for (int i = 0; i < VECTORS; i++) {
                    const float d0 = fmaf(w3, a[u][i].w, fmaf(w2, a[u][i].z, fmaf(w1, a[u][i].y, w0 * a[u][i].x)));
                    const float d1 = fmaf(w7, b[u][i].w, fmaf(w6, b[u][i].z, fmaf(w5, b[u][i].y, w4 * b[u][i].x)));
                    sums[k][i] = fmaf(scale[k][u], d0 + d1, sums[k][i]);
                }
            }
    }
    #pragma unroll
    for (int k = 0; k < ROWS; k++) if (k < many)
        #pragma unroll
        for (int i = 0; i < VECTORS; i++) {
            for (int far = 16; far; far >>= 1) sums[k][i] += __shfl_xor_sync(0xffffffffu, sums[k][i], far);
            if (!lane) y[(size_t)i * rows + row + k] = sums[k][i];
        }
}

// Split NVFP4 for a few vectors and many rows, with the same bits as one call for each vector. A warp has ROWS rows and 512 columns at a time, and each lane
// one run of 16 weights, which has a scale byte of its own. A weight's 4 bits go into a float f = 1.5 + weight / 16 as in `Reader<MXFP4>`, so that a run's
// sum is 16 * scale * (sum(f * x) - 1.5 * sum(x)), and that second sum serves all rows of the warp. The scale of the matrix lies in the highest bits of a row's
// first 32 scale bytes, one for each lane. A row has to start at a multiple of 16 bytes and have at least 8 blocks. A block has 4 warps.
// With one vector each lane loads its next run before it computes with this one, which takes up to 14% less time on the 3060 Ti and 21% on the P100. With more it gains little or loses.
template <int ROWS, int VECTORS>
__global__ void multiply_nvfp4(const uint8_t *__restrict__ weights, int blocks, int rows, const float *__restrict__ x, float *__restrict__ y) {
    int warp = threadIdx.x / 32, lane = threadIdx.x & 31, row = (blockIdx.x * 4 + warp) * ROWS;
    if (row >= rows) return;
    int many = min(rows - row, ROWS), runs = blocks * 4;
    size_t size = (size_t)blocks * 36, columns = (size_t)blocks * 64;
    // Rows past the end repeat the last one, and their results are dropped. Keep a single base pointer to avoid ROWS*2 pointer registers.
    const uint8_t *base = weights + row * size;
    uint32_t tops[ROWS];
    #pragma unroll
    for (int k = 0; k < ROWS; k++) { tops[k] = 0; }
    float sums[ROWS][VECTORS] = {};
    struct Run { float4 in[VECTORS][4]; uint2 q[ROWS]; uint32_t scales[ROWS]; };
    const auto load = [&](int g, Run &run) {
        #pragma unroll
        for (int v = 0; v < VECTORS; v++)
            #pragma unroll
            for (int e = 0; e < 4; e++) run.in[v][e] = ((const float4 *)(x + v * columns))[4 * g + e];
        #pragma unroll
        for (int k = 0; k < ROWS; k++) {
            const uint8_t *ptr = base + (size_t)min(k, many - 1) * size;
            run.q[k] = ((const uint2 *)ptr)[g];
            run.scales[k] = ptr[blocks * 32 + g];
        }
    };
    Run next;
    if (VECTORS == 1) load(lane, next);
    for (int g = lane; g < runs; g += 32) {
        Run now;
        if (VECTORS == 1) {
            now = next;
            if (g + 32 < runs) load(g + 32, next);
        } else load(g, now);
        const auto &in = now.in;
        const auto &q = now.q;
        const auto &scales = now.scales;
        #pragma unroll
        for (int k = 0; k < ROWS; k++) if (g < 32) tops[k] = scales[k];
        float less[VECTORS];
        #pragma unroll
        for (int v = 0; v < VECTORS; v++) {
            const float4 *a = in[v];
            less[v] = -1.5f * ((((a[0].x + a[0].y) + (a[0].z + a[0].w)) + ((a[1].x + a[1].y) + (a[1].z + a[1].w)))
                             + (((a[2].x + a[2].y) + (a[2].z + a[2].w)) + ((a[3].x + a[3].y) + (a[3].z + a[3].w))));
        }
        #pragma unroll
        for (int k = 0; k < ROWS; k++) {
            float d[VECTORS];
            #pragma unroll
            for (int v = 0; v < VECTORS; v++) d[v] = less[v];
            #pragma unroll
            for (int w = 0; w < 2; w++) {
                uint32_t word = w ? q[k].y : q[k].x, other = word ^ 0x88888888u;
                #pragma unroll
                for (int h = 0; h < 2; h++) {
                    // The weights 4w + 2h, 4w + 2h + 8, 4w + 2h + 1 and 4w + 2h + 9 of the run.
                    uint32_t four = prmt(0xccc8c4c0u, 0xf0e0d8d0u, h ? word >> 16 : word) & prmt(0xb4b8bcc0u, 0x90a0a8b0u, h ? other >> 16 : other);
                    float f0 = placed(four, 0), f1 = placed(four, 1), f2 = placed(four, 2), f3 = placed(four, 3);
                    #pragma unroll
                    for (int v = 0; v < VECTORS; v++) {
                        float4 a = in[v][w], b = in[v][w + 2];
                        d[v] = fmaf(f3, h ? b.w : b.y, fmaf(f2, h ? a.w : a.y, fmaf(f1, h ? b.z : b.x, fmaf(f0, h ? a.z : a.x, d[v]))));
                    }
                }
            }
            float scale = __uint_as_float((scales[k] & 127) << 20) * 0x1p124f;
            #pragma unroll
            for (int v = 0; v < VECTORS; v++) sums[k][v] = fmaf(scale, d[v], sums[k][v]);
        }
    }
    #pragma unroll
    for (int k = 0; k < ROWS; k++) {
        float by = __uint_as_float(__ballot_sync(0xffffffffu, tops[k] & 128));
        #pragma unroll
        for (int v = 0; v < VECTORS; v++) {
            for (int far = 16; far; far >>= 1) sums[k][v] += __shfl_xor_sync(0xffffffffu, sums[k][v], far);
            if (!lane && k < many) y[(size_t)v * rows + row + k] = sums[k][v] * by;
        }
    }
}

template <typename Format> __global__ void unpack(const uint8_t *weights, int blocks, float *out) {
    int row = blockIdx.x, columns = blocks * Format::len;
    for (int g = threadIdx.x; g < columns / 8; g += 32)
        Format::unpack(weights + (size_t)row * blocks * Format::size, blocks, g, out + (size_t)row * columns + 8 * g);
}

// In tensor.cu.
cudaError_t tensor_multiply(const uint8_t *weights, uint64_t blocks, uint64_t rows, const float *x, float *y, uint64_t count);

// In tiles.cu.
bool fits_tiles(const Packed *it);
uint32_t tile_multiply(const uint8_t *weights, const Packed *it, const float *x, float *y, uint64_t count);
cudaError_t tensor_multiply_q4k(const uint8_t *weights, uint64_t blocks, uint64_t rows, const float *x, float *y, uint64_t count);
cudaError_t tensor_multiply_runs(uint32_t format, const uint8_t *weights, uint64_t blocks, uint64_t rows, const float *x, float *y, uint64_t count);
cudaError_t tensor_multiply_halves(bool brain, const uint8_t *weights, uint64_t columns, uint64_t rows, const float *x, float *y, uint64_t count);
bool has_runs(uint32_t format, uint64_t block_size);
cudaError_t tensor_multiply_nvfp4(const uint8_t *weights, uint64_t blocks, uint64_t rows, const float *x, float *y, uint64_t count);

template <int ROWS> static cudaError_t few_q80_of(const uint8_t *w, int blocks, int rows, const float *in, float *out, uint64_t count) {
    const int across = (rows + 4 * ROWS - 1) / (4 * ROWS);
    switch (count) {
        case 2: multiply_q80split_few<ROWS, 1, 2><<<across, 128>>>(w, blocks, rows, in, out); break;
        case 3: multiply_q80split_few<ROWS, 1, 3><<<across, 128>>>(w, blocks, rows, in, out); break;
        case 4: multiply_q80split_few<ROWS, 1, 4><<<across, 128>>>(w, blocks, rows, in, out); break;
        default: multiply_q80split_few<ROWS, 1, 5><<<across, 128>>>(w, blocks, rows, in, out);
    }
    return cudaGetLastError();
}

static cudaError_t few_q80(const uint8_t *w, int blocks, int rows, const float *in, float *out, uint64_t count, bool tensor) {
    return tensor && count < 4 ? few_q80_of<2>(w, blocks, rows, in, out, count) : few_q80_of<4>(w, blocks, rows, in, out, count);
}

extern "C" {

// Inputs and results are vectors of floats, one after another. The inputs start at a multiple of 16 bytes.
// `multiply_q4k_few` in steps of up to 8 vectors, and `multiply_q4k_one` for a last one. The number of rows is the best on each card for Muse Glimmer's shapes.
static cudaError_t few_q4k(const uint8_t *w, int blocks, int rows, const float *in, float *out, uint64_t count, bool tensor) {
    for (uint64_t at = 0; at < count; at += 8) {
        int now = (int)std::min<uint64_t>(count - at, 8);
        const float *x = in + at * blocks * 256;
        float *y = out + at * rows;
        bool eight = (now == 6 || now == 7) && (tensor || rows > 4096);
#define FEW(V) case V: if (eight) multiply_q4k_few<8, V><<<(rows + 31) / 32, 128>>>(w, blocks, rows, x, y); else multiply_q4k_few<4, V><<<(rows + 15) / 16, 128>>>(w, blocks, rows, x, y); break;
        switch (now) {
            case 1: multiply_q4k_one<4><<<(rows + 15) / 16, 128>>>(w, blocks, rows, x, y); break;
            FEW(2) FEW(3) FEW(4) FEW(5) FEW(6) FEW(7) FEW(8)
        }
#undef FEW
    }
    return cudaGetLastError();
}

// `multiply_nvfp4` in steps of up to 4 vectors. The sizes are the best by tools/probe/nvprobe.cu on both cards (2026-12-28): with 8 rows, two to four
// vectors take 11 to 48% less time than with 4, and steps of 8 vectors gain nothing.
static cudaError_t few_nvfp4(const uint8_t *w, int blocks, int rows, const float *in, float *out, uint64_t count) {
    for (uint64_t at = 0; at < count; at += 4) {
        const float *x = in + at * blocks * 64;
        float *y = out + at * rows;
        switch (std::min<uint64_t>(count - at, 4)) {
            case 1: multiply_nvfp4<4, 1><<<(rows + 15) / 16, 128>>>(w, blocks, rows, x, y); break;
            case 2: multiply_nvfp4<8, 2><<<(rows + 31) / 32, 128>>>(w, blocks, rows, x, y); break;
            case 3: multiply_nvfp4<8, 3><<<(rows + 31) / 32, 128>>>(w, blocks, rows, x, y); break;
            default: multiply_nvfp4<8, 4><<<(rows + 31) / 32, 128>>>(w, blocks, rows, x, y);
        }
    }
    return cudaGetLastError();
}

uint32_t shim_multiply(const Allocation *weights, const Packed *it, const Allocation *x, uint64_t x_first,
                       const Allocation *y, uint64_t y_first, uint64_t count) {
    if (x_first % 4) return cudaErrorInvalidValue;
    cudaError_t error = cudaSetDevice(weights->device);
    if (error) return error;
    const uint8_t *w = place<uint8_t>(weights, it->at);
    const float *in = place<float>(x, 4 * x_first);
    float *out = place<float>(y, 4 * y_first);
    bool aligned_q4k = it->format == 12 && it->block_len == 256 && it->block_size == 144 && it->blocks && (uintptr_t)w % 16 == 0;
    // Tensor Cores are faster from 8 vectors on, and from 5 on for short rows. Without them it goes up to 24, since tiles for 64 vectors are nearly empty then.
    if (aligned_q4k && count > 1 && it->rows > 1024 && (has_tensor(weights->device) ? count < (it->blocks > 16 ? 8 : 5) : count <= 24))
        return few_q4k(w, it->blocks, it->rows, in, out, count, has_tensor(weights->device));
    if (it->format == 140 && it->block_len == 64 && it->block_size == 36 && it->blocks >= 8 && it->blocks % 4 == 0 && (uintptr_t)w % 16 == 0) {
        const bool tensor = has_tensor(weights->device);
        if (tensor && count > 8 && it->rows * count >= 12288) return tensor_multiply_nvfp4(w, it->blocks, it->rows, in, out, count);
        if (it->rows > 1024 && count <= (tensor ? 8 : 24)) return few_nvfp4(w, it->blocks, it->rows, in, out, count);
    }
    // Tensor Cores take 45 to 70% less time than tiles for every format that fits them (tests/gpu:rows speed, 2026-12-24).
    if (count > 4 && it->rows * count >= 12288 && it->block_len == 256 && it->blocks && (uintptr_t)w % 16 == 0 && has_tensor(weights->device) && has_runs(it->format, it->block_size))
        return tensor_multiply_runs(it->format, w, it->blocks, it->rows, in, out, count);
    if (aligned_q4k && count > 4 && it->rows * count >= 12288 && has_tensor(weights->device)) return tensor_multiply_q4k(w, it->blocks, it->rows, in, out, count);
    if ((it->format == 1 || it->format == 30) && it->block_len == 8 && it->block_size == 16 && it->blocks && it->blocks % 2 == 0 && count > 4 && it->rows * count >= 12288
        && (uintptr_t)w % 4 == 0 && has_tensor(weights->device))
        return tensor_multiply_halves(it->format == 30, w, it->blocks * 8, it->rows, in, out, count);
    // Tiles pay off with enough work for a launch, but not yet with 16 vectors: Muse Glimmer's blocks took 1.6 times as long as with 15. RATTLE_TILES=0 turns them off, and for tests 1 takes them for small products too.
    static const char *tiles = getenv("RATTLE_TILES");
    if (count >= 16 && ((count > 16 && it->rows * count >= 65536) || (tiles && *tiles == '1')) && fits_tiles(it) && !(it->format == 108 && tensor_pays(it->rows, count) && has_tensor(weights->device)) && !(tiles && *tiles == '0'))
        return tile_multiply(w, it, in, out, count);
    // The best sizes by tools/probe/fewq8probe.cu (2026-12-24). Two vectors take hardly longer than one.
    if (it->format == 108 && it->block_len == 32 && it->block_size == 34 && it->blocks && count > 1 && count <= 5 && it->rows > 1024)
        return few_q80(w, it->blocks, it->rows, in, out, count, has_tensor(weights->device));
    if (it->format == 108 && it->block_len == 32 && it->block_size == 34 && it->blocks && tensor_pays(it->rows, count) && has_tensor(weights->device))
        return tensor_multiply(w, it->blocks, it->rows, in, out, count);
    // A few vectors and many rows: the best of the sizes tried on each card with Muse Glimmer (2026-12-22).
    if (count > 1 && count <= 16 && it->rows > 1024) {
#define START_ROWS(kernel, AT_ONCE, ROWS)                                                                      \
    kernel<AT_ONCE, ROWS><<<dim3((it->rows + 4 * ROWS - 1) / (4 * ROWS), (count + AT_ONCE - 1) / AT_ONCE), 128>>>(w, it->blocks, it->rows, in, out, count)
#define RUN_ROWS(kernel)                                                                                       \
    ((count > 4 ? START_ROWS(kernel, 8, 4) : has_tensor(weights->device) ? START_ROWS(kernel, 4, 2) : START_ROWS(kernel, 4, 4)), cudaGetLastError())
        if (it->format == 14 && it->block_len == 256 && it->block_size == 210) return RUN_ROWS(multiply_q6k_rows);
        if (it->format == 108 && it->block_len == 32 && it->block_size == 34) return RUN_ROWS(multiply_q80split_rows);
#undef RUN_ROWS
#undef START_ROWS
    }
    bool wide = it->rows <= 1024 && it->blocks * it->block_len >= 2048;
    uint64_t across = wide ? it->rows : (it->rows + 7) / 8;
    if (it->format == 14 && it->block_len == 256 && it->block_size == 210) {
        if (count == 1 && !wide) {
            static int cc[8];
            int dev = weights->device;
            if (dev >= 0 && dev < 8 && !__atomic_load_n(&cc[dev], __ATOMIC_RELAXED)) {
                int maj = 0, min = 0;
                if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess
                    && cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
                    __atomic_store_n(&cc[dev], maj * 10 + min, __ATOMIC_RELAXED);
                }
            }
            if (dev >= 0 && dev < 8 && __atomic_load_n(&cc[dev], __ATOMIC_RELAXED) > 0 && __atomic_load_n(&cc[dev], __ATOMIC_RELAXED) < 70) {
                if (it->rows >= 6000) {
                    multiply_q6k_decode<4, 8><<<((it->rows + 7) / 8 + 3) / 4, 128>>>(w, it->blocks, it->rows, in, out);
                } else {
                    multiply_q6k_decode<4, 4><<<((it->rows + 3) / 4 + 3) / 4, 128>>>(w, it->blocks, it->rows, in, out);
                }
            } else {
                multiply_q6k_decode<4, 2><<<((it->rows + 1) / 2 + 3) / 4, 128>>>(w, it->blocks, it->rows, in, out);
            }
            return cudaGetLastError();
        }
#define START_Q6K(AT_ONCE, WIDE)                                                                               \
    multiply_q6k<AT_ONCE, WIDE><<<dim3(across, (count + AT_ONCE - 1) / AT_ONCE), 256>>>(w, it->blocks, it->rows, in, out, count)
        (count == 1 ? (wide ? START_Q6K(1, true) : START_Q6K(1, false))
                    : (wide ? START_Q6K(8, true) : START_Q6K(8, false)));
#undef START_Q6K
        return cudaGetLastError();
    }
    if (it->format == 108 && it->block_len == 32 && it->block_size == 34) {
        if (count == 1 && !wide) {
            // The best on each card for the models' shapes, measured with tools/probe/rowprobe.cu (2026-12-22).
            uint64_t columns = it->blocks * 32;
#define START_ONE(ROWS, AHEAD) multiply_q80split_one<ROWS, AHEAD><<<(it->rows + 4 * ROWS - 1) / (4 * ROWS), 128>>>(w, it->blocks, it->rows, in, out)
            if (has_tensor(weights->device)) { if (columns >= 2048) START_ONE(1, 4); else START_ONE(2, 1); }
            else { if (columns >= 6144) START_ONE(2, 2); else START_ONE(2, 1); }
#undef START_ONE
            return cudaGetLastError();
        }
#define START_Q8S(AT_ONCE, WIDE)                                                                               \
    multiply_q80split<AT_ONCE, WIDE><<<dim3(across, (count + AT_ONCE - 1) / AT_ONCE), 256>>>(w, it->blocks, it->rows, in, out, count)
        (count == 1 ? (wide ? START_Q8S(1, true) : START_Q8S(1, false))
                    : (wide ? START_Q8S(8, true) : START_Q8S(8, false)));
#undef START_Q8S
        return cudaGetLastError();
    }
    if (aligned_q4k && count == 1) {
        static const char *fix_spills = getenv("RATTLE_FIX_SPILLS");
        const bool fast_wide = wide && !(fix_spills && *fix_spills == '0');
        if (!wide || fast_wide) {
#define START_ONE(ROWS) multiply_q4k_one<ROWS><<<(it->rows + 4 * ROWS - 1) / (4 * ROWS), 128>>>(w, it->blocks, it->rows, in, out)
            if (wide) START_ONE(1);
            else if (has_tensor(weights->device)) START_ONE(2);
            else if (it->blocks >= 64) START_ONE(8);
            else START_ONE(4);
#undef START_ONE
            return cudaGetLastError();
        }
    }
    // Three formats with slow tables gain nothing from 6 vectors on.
    if (count <= (it->format == 18 || it->format == 21 || it->format == 29 ? 5 : 16) && !wide && it->block_len == 256 && (uintptr_t)w % 16 == 0) {
        const bool new_card = has_tensor(weights->device);
#define START_LANES(id, Lane, NEW, OLD)                                                                        \
    case id:                                                                                                   \
        if (it->block_size != Lane::size) break;                                                               \
        return new_card ? lanes<Lane, NEW>(w, it->blocks, it->rows, in, out, count) : lanes<Lane, OLD>(w, it->blocks, it->rows, in, out, count);
        switch (it->format) {
            START_LANES(10, Q2Lane, 2, 4)
            START_LANES(11, Q3Lane, 4, 4)
            START_LANES(13, Q5Lane, 8, 8)
            START_LANES(16, GridLane<I2XXS>, 8, 8)
            START_LANES(17, GridLane<I2XS>, 8, 8)
            START_LANES(18, GridLane<I3XXS>, 8, 4)
            START_LANES(19, GridLane<I1S>, 8, 4)
            START_LANES(21, GridLane<I3S>, 8, 8)
            START_LANES(22, GridLane<I2S>, 8, 8)
            START_LANES(23, Q4XLane, 8, 4)
            START_LANES(29, GridLane<I1M>, 8, 4)
        }
#undef START_LANES
    }
#define START(Format, AT_ONCE, WIDE)                                                                           \
    multiply<Format, AT_ONCE, WIDE><<<dim3(across, (count + AT_ONCE - 1) / AT_ONCE), 256>>>(w, it->blocks, it->rows, in, out, count)
#define RUN(Format)                                                                                            \
    ((count == 1 ? (wide ? START(Format, 1, true) : START(Format, 1, false))                                   \
                 : (wide ? START(Format, 8, true) : START(Format, 8, false))),                                 \
     cudaGetLastError())
    FOR_FORMAT(it->format, it->block_len, it->block_size, RUN)
#undef RUN
}

uint32_t shim_unpack(const Allocation *weights, const Packed *it, const Allocation *y, uint64_t y_first) {
    cudaError_t error = cudaSetDevice(weights->device);
    if (error) return error;
#define RUN(Format)                                                                                            \
    (unpack<Format><<<it->rows, 32>>>(place<uint8_t>(weights, it->at), it->blocks, place<float>(y, 4 * y_first)), \
     cudaGetLastError())
    FOR_FORMAT(it->format, it->block_len, it->block_size, RUN)
#undef RUN
}

}
