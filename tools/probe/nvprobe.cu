// Times ways to multiply a split NVFP4 matrix with 1 to 8 vectors on each card, against the generic kernel and Q4_K's `multiply_q4k_one`, with Muse Glimmer's shapes.
// Every call takes another matrix out of a large buffer, as in the engine. The error is against sums in FP64.
// nvcc with the flags in engine/gpu/BUILD.bazel, and -Iengine/gpu/shim. Run: nvprobe [CARD]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "products.cu"
bool has_tensor(int device) { return device == 0; }
cudaError_t tensor_multiply(const uint8_t *, uint64_t, uint64_t, const float *, float *, uint64_t) { return cudaErrorInvalidValue; }
cudaError_t tensor_multiply_q4k(const uint8_t *, uint64_t, uint64_t, const float *, float *, uint64_t) { return cudaErrorInvalidValue; }
cudaError_t tensor_multiply_runs(uint32_t, const uint8_t *, uint64_t, uint64_t, const float *, float *, uint64_t) { return cudaErrorInvalidValue; }
cudaError_t tensor_multiply_halves(bool, const uint8_t *, uint64_t, uint64_t, const float *, float *, uint64_t) { return cudaErrorInvalidValue; }
bool has_runs(uint32_t, uint64_t) { return false; }
cudaError_t tensor_multiply_nvfp4(const uint8_t *, uint64_t, uint64_t, const float *, float *, uint64_t) { return cudaErrorInvalidValue; }
bool fits_tiles(const Packed *) { return false; }
uint32_t tile_multiply(const uint8_t *, const Packed *, const float *, float *, uint64_t) { return 1; }
#define T(x) if (int e = (x)) { printf("line %d: %d\n", __LINE__, e); exit(1); }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char **argv) {
    int from = argc > 1 ? atoi(argv[1]) : 0, to = argc > 1 ? from + 1 : 2;
    const int shapes[][2] = {{6656, 19968}, {19968, 6656}, {6656, 4096}, {4096, 6656}};
    const int most = 8;
    size_t room = (size_t)1536 << 20;
    std::vector<uint8_t> bytes(room);
    uint64_t seed = 88172645463325252ull;
    for (size_t i = 0; i + 8 <= room; i += 8) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; memcpy(&bytes[i], &seed, 8); }
    std::vector<float> in(19968 * most);
    for (auto &v : in) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; v = ((int)(seed >> 40) - (1 << 23)) * 1e-7f; }
    const double table[16] = {0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6};
    for (int d = from; d < to; d++) {
        T(cudaSetDevice(d));
        uint8_t *w; float *x, *y;
        T(cudaMalloc(&w, room)); T(cudaMalloc(&x, 4 * in.size())); T(cudaMalloc(&y, (size_t)4 * 19968 * most));
        T(cudaMemcpy(x, in.data(), 4 * in.size(), cudaMemcpyHostToDevice));
        for (auto &s : shapes) {
            int columns = s[0], rows = s[1], blocks = columns / 64;
            size_t size = (size_t)blocks * 36, one = size * rows, places = std::min<size_t>((room - one) / one + 1, 40);
            const float by = 0.0008138f; uint32_t bits; memcpy(&bits, &by, 4);
            std::vector<uint8_t> own = bytes;
            for (size_t r = 0; r < rows * places; r++)
                for (int g = 0; g < blocks * 4; g++) { uint8_t &b = own[r * size + blocks * 32 + g]; b = (44 + (b & 63)) | (g < 32 ? (bits >> g & 1) << 7 : 0); }
            T(cudaMemcpy(w, own.data(), room, cudaMemcpyHostToDevice));
            printf("card %d, %d x %d, %.1f MB\n", d, columns, rows, one / 1e6);
            int step = std::max(1, rows / 100);
            std::vector<double> right(rows);
            for (int r = 0; r < rows; r += step) {
                double sum = 0;
                for (int c = 0; c < columns; c++) {
                    int g = c / 16, i = c % 16, e = own[r * size + blocks * 32 + g] & 127, q = own[r * size + g * 8 + i % 8] >> (i < 8 ? 0 : 4) & 15;
                    sum += (e >> 3 ? std::ldexp(1 + (e & 7) / 8.0, (e >> 3) - 7) : std::ldexp((e & 7) / 8.0, -6)) * table[q] * in[c];
                }
                right[r] = sum * by;
            }
            double base = 0;
            std::vector<float> got(rows);
            auto time = [&](const char *name, bool checked, auto start) {
                std::vector<double> all;
                for (int i = 0; i < 60; i++) {
                    const uint8_t *at = w + (i % places) * one;
                    double t = now(); start(at); T(cudaGetLastError()); T(cudaDeviceSynchronize()); all.push_back((now() - t) * 1e6);
                }
                std::sort(all.begin(), all.end());
                double m = all[30], error = 0, all2 = 0; if (!base) base = m;
                start(w); T(cudaGetLastError()); T(cudaMemcpy(got.data(), y, 4 * rows, cudaMemcpyDeviceToHost));
                for (int r = 0; r < rows; r += step) { error += (got[r] - right[r]) * (got[r] - right[r]); all2 += right[r] * right[r]; }
                printf("  %-22s %7.1f us (%.1f to %.1f), %4.0f GB/s, %+5.1f%%", name, m, all[6], all[54], one / m / 1e3, 100 * (m / base - 1));
                if (checked) printf(", error %.1e", sqrt(error / all2));
                printf("\n");
            };
#define Q4K(R) time("Q4_K, " #R " rows", false, [&](const uint8_t *at) { multiply_q4k_one<R><<<(rows + 4 * R - 1) / (4 * R), 128>>>(at, blocks / 4, rows, x, y); })
#define NV(R, V) time("NVFP4, " #R " rows, " #V, true, [&](const uint8_t *at) { multiply_nvfp4<R, V><<<(rows + 4 * R - 1) / (4 * R), 128>>>(at, blocks, rows, x, y); })
            Q4K(2); Q4K(4); Q4K(8);
            time("NVFP4, generic", true, [&](const uint8_t *at) { multiply<NVFP4Split, 1, false><<<(rows + 7) / 8, 256>>>(at, blocks, rows, x, y, 1); });
            NV(1, 1); NV(2, 1); NV(4, 1); NV(8, 1);
            NV(2, 2); NV(4, 2); NV(8, 2); NV(2, 4); NV(4, 4); NV(8, 4); NV(2, 8); NV(4, 8);
        }
        T(cudaFree(w)); T(cudaFree(x)); T(cudaFree(y));
    }
}
