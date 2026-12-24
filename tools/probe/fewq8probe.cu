// Times Q8_0 products of 2 to 5 vectors on each card: `multiply_q80split_few` in several sizes against `multiply_q80split_rows` and `multiply_q80split`. Compares
// the bits with `multiply_q80split_one`, one vector at a time. Qwen4's and NemoChonk's shapes, another matrix each call.
// nvcc with the flags in engine/gpu/BUILD.bazel, and -Iengine/gpu/shim. Run: fewq8probe [CARD]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>
#include "products.cu"
#undef START
#undef RUN
#include "tiles.cu"
#include "tensor.cu"
#define T(x) if (int e = (x)) { printf("line %d: %d\n", __LINE__, e); exit(1); }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
template <int R, int A, int V> void few(const uint8_t *w, int blocks, int rows, const float *x, float *y) {
    multiply_q80split_few<R, A, V><<<(rows + 4 * R - 1) / (4 * R), 128>>>(w, blocks, rows, x, y);
}
template <int V> void few_of(int kind, const uint8_t *w, int b, int r, const float *x, float *y) {
    if (kind == 0) few<1, 1, V>(w, b, r, x, y); else if (kind == 1) few<1, 2, V>(w, b, r, x, y); else if (kind == 2) few<1, 4, V>(w, b, r, x, y);
    else if (kind == 3) few<2, 1, V>(w, b, r, x, y); else if (kind == 4) few<2, 2, V>(w, b, r, x, y); else few<4, 1, V>(w, b, r, x, y);
}
int main(int argc, char **argv) {
    int from = argc > 1 ? atoi(argv[1]) : 0, to = argc > 1 ? from + 1 : 2;
    const int shapes[][2] = {{2048, 248320}, {2048, 12288}, {256, 8192}, {2048, 8192}, {4096, 2048}, {2048, 1541}};   // columns, rows
    const size_t room = (size_t)1100 << 20;
    std::vector<uint8_t> bytes(room);
    uint64_t seed = 88172645463325252ull;
    for (size_t i = 0; i + 8 <= room; i += 8) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; memcpy(&bytes[i], &seed, 8); }
    std::vector<float> in(4096 * 8);
    for (auto &v : in) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; v = ((int)(seed >> 40) - (1 << 23)) * 1e-7f; }
    bool good = true;
    for (int d = from; d < to; d++) {
        T(cudaSetDevice(d));
        uint8_t *w; float *x, *y;
        T(cudaMalloc(&w, room)); T(cudaMalloc(&x, 4 * in.size())); T(cudaMalloc(&y, 4 * 248320 * 8));
        T(cudaMemcpy(x, in.data(), 4 * in.size(), cudaMemcpyHostToDevice));
        for (auto &s : shapes) {
            int columns = s[0], rows = s[1], blocks = columns / 32;
            size_t row = (size_t)blocks * 34, one = row * rows, places = std::min<size_t>((room - one) / one + 1, 24);
            // Scales that are no infinity and no NaN.
            for (size_t at = 0; at < places * rows; at++) for (int b = 0; b < blocks; b++) { uint16_t *h = (uint16_t *)&bytes[at * row + blocks * 32 + 2 * b]; *h = 0x1400 + (*h & 0x07ff); }
            T(cudaMemcpy(w, bytes.data(), room, cudaMemcpyHostToDevice));
            auto time = [&](std::function<void(const uint8_t *)> run) {
                double best = 1e9;
                for (int again = 0; again < 4; again++) {
                    T(cudaDeviceSynchronize());
                    double began = now();
                    for (size_t at = 0; at < places; at++) run(w + at * one);
                    T(cudaGetLastError()); T(cudaDeviceSynchronize());
                    best = std::min(best, (now() - began) / places);
                }
                return best * 1e6;
            };
            auto single = [&](const uint8_t *w, const float *x, float *y) {
                if (d) multiply_q80split_one<2, 1><<<(rows + 7) / 8, 128>>>(w, blocks, rows, x, y);
                else multiply_q80split_one<1, 4><<<(rows + 3) / 4, 128>>>(w, blocks, rows, x, y);
            };
            printf("card %d, %6d rows of %4d: one %.0f us\n", d, rows, columns, time([&](const uint8_t *w) { single(w, x, y); }));
            for (int v = 2; v <= 5; v++) {
                double before = d ? time([&](const uint8_t *w) { if (v > 4) multiply_q80split_rows<8, 4><<<dim3((rows + 15) / 16, 1), 128>>>(w, blocks, rows, x, y, v); else multiply_q80split_rows<4, 4><<<dim3((rows + 15) / 16, 1), 128>>>(w, blocks, rows, x, y, v); })
                                  : time([&](const uint8_t *w) { if (v > 4) { T(tensor_multiply(w, blocks, rows, x, y, v)); } else multiply_q80split_rows<4, 2><<<dim3((rows + 7) / 8, 1), 128>>>(w, blocks, rows, x, y, v); });
                printf("  %d vectors: before %6.0f, few", v, before);
                std::vector<float> right(rows * v), got(rows * v);
                for (int i = 0; i < v; i++) single(w, x + i * columns, y + (size_t)i * rows);
                T(cudaMemcpy(right.data(), y, 4 * right.size(), cudaMemcpyDeviceToHost));
                for (int kind = 0; kind < 6; kind++) {
                    auto run = [&](const uint8_t *w) { if (v == 2) few_of<2>(kind, w, blocks, rows, x, y); else if (v == 3) few_of<3>(kind, w, blocks, rows, x, y); else if (v == 4) few_of<4>(kind, w, blocks, rows, x, y); else few_of<5>(kind, w, blocks, rows, x, y); };
                    double took = time(run);
                    T(cudaMemset(y, 0, 4 * right.size())); run(w);
                    T(cudaMemcpy(got.data(), y, 4 * got.size(), cudaMemcpyDeviceToHost));
                    bool same = !memcmp(right.data(), got.data(), 4 * got.size()); good &= same;
                    printf(" %s%6.0f%s", (const char *[]){"1x1", "1x2", "1x4", "2x1", "2x2", "4x1"}[kind], took, same ? "" : " WRONG");
                }
                printf("\n");
            }
        }
    }
    puts(good ? "all bits the same" : "WRONG BITS");
    return !good;
}
