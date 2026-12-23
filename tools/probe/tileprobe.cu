// Times ways to multiply a packed matrix with many vectors at once, against the engine's `tile_product`, on Muse Glimmer's shapes.
// Every call takes another matrix out of a large buffer. Compares bits, and the error against sums in FP64.
// nvcc with the flags in engine/gpu/BUILD.bazel, and -Iengine/gpu/shim. Run: tileprobe [CARD]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "tiles.cu"
#include "tensor.cu"
#include "readers.h"
#define T(x) if (int e = (x)) { printf("line %d: %d\n", __LINE__, e); exit(1); }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// `tile_product` with 4 * R rows and 4 * V vectors for each thread, so that a number loaded from the shared memory is used more often.
// Every sum adds in the same order, so the bits stay.
template <typename Format, int VECTORS, int R, int V, int ROWS = TILE_ROWS>
__global__ void larger(const uint8_t *__restrict__ weights, int blocks, int rows, const float *__restrict__ x, float *__restrict__ y, int count) {
    __shared__ __align__(16) float w[STRIP][ROWS];
    __shared__ __align__(16) float xs[STRIP][VECTORS];
    constexpr int ACROSS = ROWS / (4 * R), THREADS = ACROSS * (VECTORS / (4 * V));
    const int columns = blocks * Format::len, first_row = blockIdx.x * ROWS, first = blockIdx.y * VECTORS;
    const int mine = threadIdx.x % ACROSS * R, own = threadIdx.x / ACROSS * V;
    float sums[4 * R][4 * V] = {};
    for (int start = 0; start < columns; start += STRIP) {
        for (int at = threadIdx.x; at < ROWS * STRIP / 8; at += THREADS) {
            int row = at % ROWS, part = at / ROWS;
            float v[8] = {};
            if (first_row + row < rows) Format::unpack(weights + (size_t)(first_row + row) * blocks * Format::size, blocks, start / 8 + part, v);
            #pragma unroll
            for (int j = 0; j < 8; j++) w[8 * part + j][row] = v[j];
        }
        for (int at = threadIdx.x; at < VECTORS * STRIP / 8; at += THREADS) {
            int i = at % VECTORS, part = at / VECTORS;
            float4 a = {}, b = {};
            if (first + i < count) {
                const float4 *in = (const float4 *)(x + (size_t)(first + i) * columns + start + 8 * part);
                a = in[0]; b = in[1];
            }
            xs[8 * part][i] = a.x; xs[8 * part + 1][i] = a.y; xs[8 * part + 2][i] = a.z; xs[8 * part + 3][i] = a.w;
            xs[8 * part + 4][i] = b.x; xs[8 * part + 5][i] = b.y; xs[8 * part + 6][i] = b.z; xs[8 * part + 7][i] = b.w;
        }
        __syncthreads();
        float part[4 * R][4 * V] = {};
        #pragma unroll 4
        for (int k = 0; k < STRIP; k++) {
            float a[4 * R], b[4 * V];
            #pragma unroll
            for (int r = 0; r < R; r++) { float4 f = ((const float4 *)w[k])[mine + r]; a[4 * r] = f.x; a[4 * r + 1] = f.y; a[4 * r + 2] = f.z; a[4 * r + 3] = f.w; }
            #pragma unroll
            for (int v = 0; v < V; v++) { float4 f = ((const float4 *)xs[k])[own + v]; b[4 * v] = f.x; b[4 * v + 1] = f.y; b[4 * v + 2] = f.z; b[4 * v + 3] = f.w; }
            #pragma unroll
            for (int r = 0; r < 4 * R; r++)
                #pragma unroll
                for (int v = 0; v < 4 * V; v++) part[r][v] = fmaf(a[r], b[v], part[r][v]);
        }
        #pragma unroll
        for (int r = 0; r < 4 * R; r++)
            #pragma unroll
            for (int v = 0; v < 4 * V; v++) sums[r][v] += part[r][v];
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < 4 * R; r++)
        #pragma unroll
        for (int v = 0; v < 4 * V; v++) {
            int row = first_row + 4 * mine + r, vector = first + 4 * own + v;
            if (row < rows && vector < count) y[(size_t)vector * rows + row] = sums[r][v];
        }
}

int main(int argc, char **argv) {
    int from = argc > 1 ? atoi(argv[1]) : 0, to = argc > 1 ? from + 1 : 2;
    // format, columns, rows, vectors
    const int shapes[][4] = {{12, 6656, 19968, 128}, {12, 19968, 6656, 128}, {12, 6656, 4096, 128}, {12, 4096, 6656, 128}, {12, 6656, 256, 128}, {12, 6656, 19968, 44},
                             {12, 2048, 1541, 77}, {12, 6656, 19968, 512}, {108, 2048, 8192, 512}, {108, 2048, 12288, 128}, {12, 6656, 19968, 20}, {12, 19968, 6656, 20}, {12, 4096, 6656, 32}, {12, 6656, 4096, 32}, {108, 2048, 12288, 32}, {108, 2048, 8192, 20}, {108, 8192, 256, 300}, {108, 3072, 9216, 1024}, {108, 1536, 3072, 200}};
    size_t room = (size_t)400 << 20;
    std::vector<uint8_t> bytes(room);
    uint64_t seed = 88172645463325252ull;
    for (size_t i = 0; i + 8 <= room; i += 8) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; memcpy(&bytes[i], &seed, 8); }
    std::vector<uint8_t> q8 = bytes;
    for (size_t i = 0; i + 2 <= room; i += 2) { uint16_t *h = (uint16_t *)&q8[i]; *h = 0x1400 + (*h & 0x07ff); } // any place can be a scale
    for (size_t i = 0; i + 144 <= room; i += 144) for (int j = 0; j < 2; j++) { uint16_t *h = (uint16_t *)&bytes[i + 2 * j]; *h = (j ? 0x0c00 : 0x1400) + (*h & 0x1fff); }
    std::vector<float> in((size_t)19968 * 1024);
    for (auto &v : in) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; v = ((int)(seed >> 40) - (1 << 23)) * 1e-7f; }
    for (int d = from; d < to; d++) {
        T(cudaSetDevice(d));
        uint8_t *w; float *x, *y;
        T(cudaMalloc(&w, room)); T(cudaMalloc(&x, 4 * in.size())); T(cudaMalloc(&y, (size_t)4 * 19968 * 1024));
        T(cudaMemcpy(x, in.data(), 4 * in.size(), cudaMemcpyHostToDevice));
        for (auto &s : shapes) {
            int format = s[0], columns = s[1], rows = s[2], count = s[3], blocks = columns / (format == 12 ? 256 : 32);
            const std::vector<uint8_t> &source = format == 12 ? bytes : q8;
            T(cudaMemcpy(w, source.data(), room, cudaMemcpyHostToDevice));
            size_t size = (size_t)blocks * (format == 12 ? 144 : 34), one = size * rows, places = std::min<size_t>((room - one) / one + 1, 40);
            printf("card %d, format %d, %d x %d, %d vectors\n", d, format, columns, rows, count);
            std::vector<float> want((size_t)rows * count), got((size_t)rows * count);
            std::vector<double> right;
            if (format == 12) for (int r = 0; r < rows; r += std::max(1, rows / 40)) for (int v = 0; v < count; v += std::max(1, count / 5)) {
                double sum = 0;
                for (int c = 0; c < columns; c++) {
                    const uint8_t *b = &bytes[r * size + c / 256 * 144]; int run = c % 256 / 32, a0, b0; const uint8_t *h = b + 4;
                    if (run < 4) { a0 = h[run] & 63; b0 = h[run + 4] & 63; } else { a0 = (h[run + 4] & 15) | ((h[run - 4] >> 6) << 4); b0 = (h[run + 4] >> 4) | ((h[run] >> 6) << 4); }
                    auto half = [](uint16_t v) { return std::ldexp((double)((v & 1023) | 1024), (v >> 10 & 31) - 25); };
                    int q = b[16 + run / 2 * 32 + c % 32] >> (4 * (run & 1)) & 15;
                    sum += (half(*(const uint16_t *)b) * a0 * q - half(*(const uint16_t *)(b + 2)) * b0) * in[(size_t)v * columns + c];
                }
                right.push_back(sum);
            }
            double base = 0;
            auto time = [&](const char *name, auto start) {
                std::vector<double> all;
                int times = count > 200 ? 9 : 21;
                for (int i = 0; i < times; i++) {
                    const uint8_t *at = w + (i % places) * one;
                    double t = now(); start(at); T(cudaGetLastError()); T(cudaDeviceSynchronize()); all.push_back((now() - t) * 1e6);
                }
                std::sort(all.begin(), all.end());
                double m = all[times / 2]; bool first = !base; if (first) base = m;
                T(cudaMemset(y, 0, (size_t)4 * rows * count));
                start(w); T(cudaGetLastError()); T(cudaMemcpy(got.data(), y, (size_t)4 * rows * count, cudaMemcpyDeviceToHost));
                if (first) want = got;
                size_t other = 0; double error = 0, all2 = 0; size_t k = 0;
                for (size_t r = 0; r < got.size(); r++) other += memcmp(&got[r], &want[r], 4) != 0;
                if (format == 12) for (int r = 0; r < rows; r += std::max(1, rows / 40)) for (int v = 0; v < count; v += std::max(1, count / 5)) { double g = got[(size_t)v * rows + r]; error += (g - right[k]) * (g - right[k]); all2 += right[k] * right[k]; k++; }
                printf("  %-26s %8.1f us (%.1f to %.1f), %5.2f TFLOPS, %+5.1f%%, %zu other bits, error %.1e\n", name, m, all[1], all[times - 2], 2.0 * rows * columns * count / m / 1e6, 100 * (m / base - 1), other, format == 12 ? sqrt(error / all2) : 0);
            };
#define TILES(Format, V) time("now, " #V, [&](const uint8_t *at) { tile_product<Format, V><<<dim3((rows + 63) / 64, (count + V - 1) / V), 4 * V>>>(at, blocks, rows, x, y, count); })
#define LARGER(Format, V, R4, V4, ROWS) time(#V " vectors, " #R4 " " #V4 " " #ROWS, [&](const uint8_t *at) { larger<Format, V, R4, V4, ROWS><<<dim3((rows + ROWS - 1) / ROWS, (count + V - 1) / V), ROWS / (4 * R4) * (V / (4 * V4))>>>(at, blocks, rows, x, y, count); })
#define ALL(Format) TILES(Format, 64); TILES(Format, 32); LARGER(Format, 64, 1, 2, 64); LARGER(Format, 64, 2, 1, 64); LARGER(Format, 64, 2, 2, 64); LARGER(Format, 64, 2, 2, 128); LARGER(Format, 128, 2, 2, 64); LARGER(Format, 128, 1, 2, 64); LARGER(Format, 32, 1, 2, 64); LARGER(Format, 32, 2, 2, 64)
            if (format == 12) { TILES(Q45K<false>, 64); TILES(Q45K<false>, 32); LARGER(Q45K<false>, 64, 1, 2, 64);
                time("loads ahead", [&](const uint8_t *at) { ahead_tiles<Q4Strip><<<dim3((rows + 63) / 64, (count + 63) / 64), 128>>>(at, blocks, rows, x, y, count); });
                } else { TILES(Q80Split, 64); TILES(Q80Split, 32); time("loads ahead", [&](const uint8_t *at) { ahead_tiles<Q8Strip><<<dim3((rows + 63) / 64, (count + 63) / 64), 128>>>(at, blocks, rows, x, y, count); }); }
            if (d == 0) {
                if (format == 12) {
                    time("tensor, 8 vectors", [&](const uint8_t *at) { tensor_q4k<8, 1><<<dim3((rows + 127) / 128, (count + 7) / 8), 256>>>(at, blocks, rows, x, y, count); });
                    time("tensor, 16 vectors", [&](const uint8_t *at) { tensor_q4k<8, 2><<<dim3((rows + 127) / 128, (count + 15) / 16), 256>>>(at, blocks, rows, x, y, count); });
                    time("tensor, 32 vectors", [&](const uint8_t *at) { tensor_q4k<8, 4><<<dim3((rows + 127) / 128, (count + 31) / 32), 256>>>(at, blocks, rows, x, y, count); });
                } else time("tensor now", [&](const uint8_t *at) { tensor_multiply(at, blocks, rows, x, y, count); });
            }
        }
        T(cudaFree(w)); T(cudaFree(x)); T(cudaFree(y));
    }
}
