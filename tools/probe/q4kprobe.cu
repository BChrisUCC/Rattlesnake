// Times ways to multiply a Q4_K matrix with one vector on each card, against the engine's `multiply<Q45K<false>, 1, false>`: Muse Glimmer's shapes.
// Every call takes another matrix out of a large buffer, as in the engine. Compares bits, and the error against sums in FP64.
// nvcc with the flags in engine/gpu/BUILD.bazel, and -Iengine/gpu/shim. Run: q4kprobe [CARD]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "products.cu"
#include "readers.h"
bool has_tensor(int device) { return device == 0; }
cudaError_t tensor_multiply(const uint8_t *, uint64_t, uint64_t, const float *, float *, uint64_t) { return cudaErrorInvalidValue; }
cudaError_t tensor_multiply_q4k(const uint8_t *, uint64_t, uint64_t, const float *, float *, uint64_t) { return cudaErrorInvalidValue; }
bool fits_tiles(const Packed *) { return false; }
uint32_t tile_multiply(const uint8_t *, const Packed *, const float *, float *, uint64_t) { return 1; }
#define T(x) if (int e = (x)) { printf("line %d: %d\n", __LINE__, e); exit(1); }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// The scales and minima of the two runs of 32 in part `p` (0 to 3) of a block, as whole numbers.
__device__ __forceinline__ void six_bits(const uint4 &head, int p, uint32_t &scales, uint32_t &mins) {
    uint32_t by = 16 * (p & 1), a = head.y >> by, b = head.z >> by, c = head.w >> by;
    if (p < 2) { scales = a & 0x3f3f; mins = b & 0x3f3f; }
    else { scales = (c & 0x0f0f) | ((a >> 2) & 0x3030); mins = ((c >> 4) & 0x0f0f) | ((b >> 2) & 0x3030); }
}

// Same bits as `multiply`: half a warp has a block, each thread 16 of its weights: 8 for the lane of `multiply` that has `g`, and 8 for the one
// four further. So a warp of `multiply` (one block) is 16 threads here, each with two sums.
template <int ROWS, int AHEAD>
__global__ void same_bits(const uint8_t *__restrict__ weights, int blocks, int rows, const float *__restrict__ x, float *__restrict__ y) {
    typedef Reader<Q45K<false>> R;
    int half = threadIdx.x / 16, row = (blockIdx.x * (blockDim.x / 16) + half) * ROWS, many = min(rows - row, ROWS), v = run_of<4>(threadIdx.x % 16);
    if (many <= 0) return;
    size_t size = (size_t)blocks * 144;
    const uint8_t *own = weights + row * size;
    const float4 *in = (const float4 *)x + 2 * v;
    R reader(v);
    float sums[ROWS][2] = {};
    for (int at = 0; at < blocks; at += AHEAD, own += 144 * AHEAD, in += 64 * AHEAD) {
        float4 a[AHEAD], b[AHEAD], c[AHEAD], d[AHEAD];
        typename R::Raw raw[ROWS][AHEAD];
        #pragma unroll
        for (int u = 0; u < AHEAD; u++) if (at + u < blocks) { a[u] = in[64 * u]; b[u] = in[64 * u + 1]; c[u] = in[64 * u + 8]; d[u] = in[64 * u + 9]; }
        #pragma unroll
        for (int k = 0; k < ROWS; k++) if (k < many)
            #pragma unroll
            for (int u = 0; u < AHEAD; u++) if (at + u < blocks) raw[k][u] = reader.load(own + k * size + 144 * u);
        #pragma unroll
        for (int k = 0; k < ROWS; k++) if (k < many)
            #pragma unroll
            for (int u = 0; u < AHEAD; u++) if (at + u < blocks) {
                float low[8], high[8];
                reader.unpack(raw[k][u], own, low, high);
                sums[k][0] = eight(low, a[u], b[u], sums[k][0]);
                sums[k][1] = eight(high, c[u], d[u], sums[k][1]);
            }
    }
    #pragma unroll
    for (int k = 0; k < ROWS; k++) {
        float all = pair_sum<4>(sums[k][0], sums[k][1]);
        if (threadIdx.x % 16 == 0 && k < many) y[row + k] = all;
    }
}

// Other bits: a lane has one word of a block, 4 weights of each of two runs. A nibble goes into a float from 1 to 2, f = 1 + q / 16, so that
// scale * q - min over the 4 is 16 * scale * sum(f * x) - (16 * scale + min) * sum(x), with one instruction and one fmaf for each weight.
// sum(x) is the same for all rows of the warp.
template <int ROWS, int AHEAD, bool WORDS2>
__global__ void nibbles(const uint8_t *__restrict__ weights, int blocks, int rows, const float *__restrict__ x, float *__restrict__ y) {
    constexpr int EACH = WORDS2 ? 2 : 1, LANES_ = 32 / EACH;
    int lane = threadIdx.x % 32, row = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * ROWS, many = min(rows - row, ROWS);
    if (many <= 0) return;
    size_t size = (size_t)blocks * 144;
    int own = lane % LANES_, words = LANES_ / 4, p = own / words, i = own % words;
    const uint8_t *from = weights + row * size;
    float sums[ROWS] = {};
    for (int at = lane / LANES_; at < blocks; at += EACH * AHEAD) {
        float4 a[AHEAD][EACH], b[AHEAD][EACH];
        uint4 head[ROWS][AHEAD];
        uint32_t q[ROWS][AHEAD][EACH];
        #pragma unroll
        for (int u = 0; u < AHEAD; u++) if (at + EACH * u < blocks) {
            const float4 *in = (const float4 *)(x + (size_t)(at + EACH * u) * 256 + p * 64) + EACH * i;
            #pragma unroll
            for (int e = 0; e < EACH; e++) { a[u][e] = in[e]; b[u][e] = in[8 + e]; }
        }
        #pragma unroll
        for (int k = 0; k < ROWS; k++) if (k < many)
            #pragma unroll
            for (int u = 0; u < AHEAD; u++) if (at + EACH * u < blocks) {
                const uint8_t *block = from + k * size + (size_t)(at + EACH * u) * 144;
                head[k][u] = *(const uint4 *)block;
                if (WORDS2) { uint2 two = ((const uint2 *)(block + 16 + p * 32))[i]; q[k][u][0] = two.x; q[k][u][EACH - 1] = two.y; }
                else q[k][u][0] = ((const uint32_t *)(block + 16 + p * 32))[i];
            }
        #pragma unroll
        for (int u = 0; u < AHEAD; u++) if (at + EACH * u < blocks) {
            float xa = 0, xb = 0;
            #pragma unroll
            for (int e = 0; e < EACH; e++) { xa += (a[u][e].x + a[u][e].y) + (a[u][e].z + a[u][e].w); xb += (b[u][e].x + b[u][e].y) + (b[u][e].z + b[u][e].w); }
            #pragma unroll
            for (int k = 0; k < ROWS; k++) if (k < many) {
                uint32_t scales, mins;
                six_bits(head[k][u], p, scales, mins);
                float scale = half_of(head[k][u].x) * 16.0f, min = half_of(head[k][u].x >> 16);
                float s0 = scale * (float)byte_of(scales, 0), s1 = scale * (float)byte_of(scales, 1);
                float m0 = fmaf(min, (float)byte_of(mins, 0), s0), m1 = fmaf(min, (float)byte_of(mins, 1), s1);
                float d0 = 0, d1 = 0;
                #pragma unroll
                for (int e = 0; e < EACH; e++) {
                    uint32_t l = ((q[k][u][e] << 3) & 0x78787878u) | 0x80808080u, h = ((q[k][u][e] >> 1) & 0x78787878u) | 0x80808080u;
                    d0 = fmaf(placed(l, 3), a[u][e].w, fmaf(placed(l, 2), a[u][e].z, fmaf(placed(l, 1), a[u][e].y, fmaf(placed(l, 0), a[u][e].x, d0))));
                    d1 = fmaf(placed(h, 3), b[u][e].w, fmaf(placed(h, 2), b[u][e].z, fmaf(placed(h, 1), b[u][e].y, fmaf(placed(h, 0), b[u][e].x, d1))));
                }
                sums[k] = fmaf(s0, d0, fmaf(-m0, xa, fmaf(s1, d1, fmaf(-m1, xb, sums[k]))));
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < ROWS; k++) {
        if (k >= many) continue;
        for (int far = 16; far; far >>= 1) sums[k] += __shfl_xor_sync(0xffffffffu, sums[k], far);
        if (!lane) y[row + k] = sums[k];
    }
}

int main(int argc, char **argv) {
    int from = argc > 1 ? atoi(argv[1]) : 0, to = argc > 1 ? from + 1 : 2;
    // columns, rows. The last has rows that don't fill a block.
    const int shapes[][2] = {{6656, 19968}, {19968, 6656}, {6656, 4096}, {4096, 6656}, {6656, 256}, {6656, 202048}, {2048, 1541}};
    size_t room = (size_t)1536 << 20;
    std::vector<uint8_t> bytes(room);
    uint64_t seed = 88172645463325252ull;
    for (size_t i = 0; i + 8 <= room; i += 8) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; memcpy(&bytes[i], &seed, 8); }
    // Half floats between 0.001 and 0.01, as in the model.
    for (size_t i = 0; i + 144 <= room; i += 144) for (int j = 0; j < 2; j++) { uint16_t *h = (uint16_t *)&bytes[i + 2 * j]; *h = 0x1400 + (*h & 0x07ff) + (*h & 0x400); }
    std::vector<float> in(19968);
    for (auto &v : in) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; v = ((int)(seed >> 40) - (1 << 23)) * 1e-7f; }
    for (int d = from; d < to; d++) {
        T(cudaSetDevice(d));
        uint8_t *w; float *x, *y;
        T(cudaMalloc(&w, room)); T(cudaMalloc(&x, 4 * in.size())); T(cudaMalloc(&y, 4 * 202048));
        T(cudaMemcpy(w, bytes.data(), room, cudaMemcpyHostToDevice)); T(cudaMemcpy(x, in.data(), 4 * in.size(), cudaMemcpyHostToDevice));
        for (auto &s : shapes) {
            int columns = s[0], rows = s[1], blocks = columns / 256;
            size_t size = (size_t)blocks * 144, one = size * rows, places = std::min<size_t>((room - one) / one + 1, 40);
            printf("card %d, %d x %d, %.1f MB\n", d, columns, rows, one / 1e6);
            std::vector<float> want(rows), got(rows); std::vector<double> right(rows);
            for (int r = 0; r < rows; r += std::max(1, rows / 200)) {
                double sum = 0;
                for (int c = 0; c < columns; c++) {
                    const uint8_t *b = &bytes[r * size + c / 256 * 144]; int run = c % 256 / 32, a0, b0; const uint8_t *h = b + 4;
                    if (run < 4) { a0 = h[run] & 63; b0 = h[run + 4] & 63; } else { a0 = (h[run + 4] & 15) | ((h[run - 4] >> 6) << 4); b0 = (h[run + 4] >> 4) | ((h[run] >> 6) << 4); }
                    auto half = [](uint16_t v) { return std::ldexp((double)((v & 1023) | 1024), (v >> 10 & 31) - 25); };
                    int q = b[16 + run / 2 * 32 + c % 32] >> (4 * (run & 1)) & 15;
                    sum += (half(*(const uint16_t *)b) * a0 * q - half(*(const uint16_t *)(b + 2)) * b0) * in[c];
                }
                right[r] = sum;
            }
            double base = 0;
            auto time = [&](const char *name, auto start) {
                std::vector<double> all;
                for (int i = 0; i < 80; i++) {
                    const uint8_t *at = w + (i % places) * one;
                    double t = now(); start(at); T(cudaGetLastError()); T(cudaDeviceSynchronize()); all.push_back((now() - t) * 1e6);
                }
                std::sort(all.begin(), all.end());
                double m = all[40]; if (!base) base = m;
                start(w); T(cudaGetLastError()); T(cudaMemcpy(got.data(), y, 4 * rows, cudaMemcpyDeviceToHost));
                if (base == m) want = got;
                int other = 0; double error = 0, all2 = 0;
                for (int r = 0; r < rows; r++) other += memcmp(&got[r], &want[r], 4) != 0;
                for (int r = 0; r < rows; r += std::max(1, rows / 200)) { error += (got[r] - right[r]) * (got[r] - right[r]); all2 += right[r] * right[r]; }
                printf("  %-26s %7.1f us (%.1f to %.1f), %4.0f GB/s, %+5.1f%%, %d other bits, error %.1e\n", name, m, all[8], all[72], one / m / 1e3, 100 * (m / base - 1), other, sqrt(error / all2));
            };
            bool wide = rows <= 1024;
            if (wide) time("now", [&](const uint8_t *at) { multiply<Q45K<false>, 1, true><<<rows, 256>>>(at, blocks, rows, x, y, 1); });
            else time("now", [&](const uint8_t *at) { multiply<Q45K<false>, 1, false><<<(rows + 7) / 8, 256>>>(at, blocks, rows, x, y, 1); });
#define SAME(R, A) time("same bits, " #R " rows, " #A, [&](const uint8_t *at) { same_bits<R, A><<<(rows + 8 * R - 1) / (8 * R), 128>>>(at, blocks, rows, x, y); })
#define NIB(R, A, W) time("nibbles, " #R " rows, " #A ", " #W, [&](const uint8_t *at) { nibbles<R, A, W><<<(rows + 4 * R - 1) / (4 * R), 128>>>(at, blocks, rows, x, y); })
            SAME(1, 1); SAME(1, 2); SAME(2, 1); SAME(2, 2); SAME(4, 1); SAME(8, 1);
            NIB(1, 1, false); NIB(1, 2, false); NIB(1, 4, false); NIB(2, 1, false); NIB(2, 2, false); NIB(4, 1, false); NIB(4, 2, false); NIB(8, 1, false);
            NIB(1, 1, true); NIB(1, 2, true); NIB(2, 1, true); NIB(2, 2, true); NIB(4, 1, true); NIB(8, 1, true);
        }
        T(cudaFree(w)); T(cudaFree(x)); T(cudaFree(y));
    }
}
