// Times Q4_K products with 2 to 16 vectors on each card: `multiply_q4k_few` against what the engine used before (`multiply` in steps of 8 vectors, or
// Tensor Cores), and against tiles. Compares the bits with `multiply_q4k_one`, one vector at a time. Muse Glimmer's shapes, another matrix each call.
// nvcc with the flags in engine/gpu/BUILD.bazel, and -Iengine/gpu/shim. Run: fewprobe [CARD [one]], with `one` only a single vector.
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

template <int ROWS, int VECTORS> void few(const uint8_t *w, int blocks, int rows, const float *x, float *y) {
    multiply_q4k_few<ROWS, VECTORS><<<(rows + 4 * ROWS - 1) / (4 * ROWS), 128>>>(w, blocks, rows, x, y);
}
template <int VECTORS> void few_of(int size, const uint8_t *w, int blocks, int rows, const float *x, float *y) {
    if (size == 2) few<2, VECTORS>(w, blocks, rows, x, y); else if (size == 4) few<4, VECTORS>(w, blocks, rows, x, y); else few<8, VECTORS>(w, blocks, rows, x, y);
}
void few_any(int size, int vectors, const uint8_t *w, int blocks, int rows, const float *x, float *y) {
    switch (vectors) {
        case 2: return few_of<2>(size, w, blocks, rows, x, y); case 3: return few_of<3>(size, w, blocks, rows, x, y);
        case 4: return few_of<4>(size, w, blocks, rows, x, y); case 5: return few_of<5>(size, w, blocks, rows, x, y);
        case 6: return few_of<6>(size, w, blocks, rows, x, y); case 7: return few_of<7>(size, w, blocks, rows, x, y);
        default: return few_of<8>(size, w, blocks, rows, x, y);
    }
}

int main(int argc, char **argv) {
    int from = argc > 1 ? atoi(argv[1]) : 0, to = argc > 1 ? from + 1 : 2;
    const int shapes[][2] = {{6656, 19968}, {19968, 6656}, {6656, 4096}, {4096, 6656}, {6656, 202048}, {2048, 1541}};
    const size_t room = (size_t)1536 << 20;
    std::vector<uint8_t> bytes(room);
    uint64_t seed = 88172645463325252ull;
    for (size_t i = 0; i + 8 <= room; i += 8) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; memcpy(&bytes[i], &seed, 8); }
    for (size_t i = 0; i + 144 <= room; i += 144) for (int j = 0; j < 2; j++) { uint16_t *h = (uint16_t *)&bytes[i + 2 * j]; *h = 0x1400 + (*h & 0x07ff) + (*h & 0x400); }
    std::vector<float> in(19968 * 16);
    for (auto &v : in) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; v = ((int)(seed >> 40) - (1 << 23)) * 1e-7f; }
    bool good = true;
    for (int d = from; d < to; d++) {
        T(cudaSetDevice(d));
        uint8_t *w; float *x, *y;
        T(cudaMalloc(&w, room)); T(cudaMalloc(&x, 4 * in.size())); T(cudaMalloc(&y, 4 * 202048 * 2));
        T(cudaMemcpy(w, bytes.data(), room, cudaMemcpyHostToDevice)); T(cudaMemcpy(x, in.data(), 4 * in.size(), cudaMemcpyHostToDevice));
        for (auto &s : shapes) {
            int columns = s[0], rows = s[1], blocks = columns / 256;
            size_t one = (size_t)blocks * 144 * rows, places = std::min<size_t>((room - one) / one + 1, 24);
            double plain = one / (d ? 436e9 : 561e9) * 1e6;
            auto time = [&](std::function<void(const uint8_t *)> run) {
                double best = 1e9;
                for (int again = 0; again < 3; again++) {
                    T(cudaDeviceSynchronize());
                    double began = now();
                    for (size_t at = 0; at < places; at++) run(w + at * one);
                    T(cudaGetLastError()); T(cudaDeviceSynchronize());
                    best = std::min(best, (now() - began) / places * 1e6);
                }
                return best;
            };
            double single = time([&](const uint8_t *m) { if (d == 0) multiply_q4k_one<2><<<(rows + 7) / 8, 128>>>(m, blocks, rows, x, y); else if (blocks >= 64) multiply_q4k_one<8><<<(rows + 31) / 32, 128>>>(m, blocks, rows, x, y); else multiply_q4k_one<4><<<(rows + 15) / 16, 128>>>(m, blocks, rows, x, y); });
            printf("card %d, %d x %d: reading alone %.0f us, one vector %.0f us\n", d, columns, rows, plain, single);
            printf("   1 vector with the kernel for few: 1 row %.0f, 2 rows %.0f, 4 rows %.0f, 8 rows %.0f\n", time([&](const uint8_t *m) { few<1, 1>(m, blocks, rows, x, y); }), time([&](const uint8_t *m) { few<2, 1>(m, blocks, rows, x, y); }),
                   time([&](const uint8_t *m) { few<4, 1>(m, blocks, rows, x, y); }), time([&](const uint8_t *m) { few<8, 1>(m, blocks, rows, x, y); }));
            if (argc > 2 || rows > 19968) continue;
            std::vector<float> want((size_t)rows * 16), got((size_t)rows * 16);
            for (int v = 0; v < 16; v++) multiply_q4k_one<4><<<(rows + 15) / 16, 128>>>(w, blocks, rows, x + (size_t)v * columns, y + (size_t)v * rows);
            T(cudaMemcpy(want.data(), y, 4 * want.size(), cudaMemcpyDeviceToHost));
            for (int count : {2, 3, 4, 5, 6, 7, 8, 16}) {
                printf("  %2d vectors: before %.0f", count, time([&](const uint8_t *m) { multiply<Q45K<false>, 8, false><<<dim3((rows + 7) / 8, (count + 7) / 8), 256>>>(m, blocks, rows, x, y, count); }));
                if (d == 0 && count > 4) printf(", Tensor Cores %.0f", time([&](const uint8_t *m) { tensor_multiply_q4k(m, blocks, rows, x, y, count); }));
                if (count == 16) printf(", tiles %.0f", time([&](const uint8_t *m) { ahead_tiles<Q4Strip><<<dim3((rows + TILE_ROWS - 1) / TILE_ROWS, 1), 128>>>(m, blocks, rows, x, y, count); }));
                for (int size : {2, 4, 8}) {
                    auto run = [&](const uint8_t *m) { for (int v = 0; v < count; v += 8) few_any(size, std::min(count - v, 8), m, blocks, rows, x + (size_t)v * columns, y + (size_t)v * rows); };
                    T(cudaMemset(y, 0xff, 4 * 202048 * 2));
                    run(w); T(cudaGetLastError());
                    T(cudaMemcpy(got.data(), y, 4 * got.size(), cudaMemcpyDeviceToHost));
                    bool same = !memcmp(got.data(), want.data(), 4 * (size_t)rows * count);
                    for (size_t i = (size_t)rows * count; i < got.size(); i++) { uint32_t u; memcpy(&u, &got[i], 4); same &= u == 0xffffffffu; }
                    good &= same;
                    printf(", %d rows %.0f%s", size, time(run), same ? "" : " OTHER BITS");
                }
                printf("\n"); fflush(stdout);
            }
        }
    }
    printf(good ? "all bits the same\n" : "SOME BITS DIFFER\n");
    return !good;
}
