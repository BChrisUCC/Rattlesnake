// Times the recurrent memories' kernels for a few tokens on each card: with the memory in registers, and without.
// Compile it with the flags in engine/gpu/BUILD.bazel, and -Iengine/gpu/shim.
#include <chrono>
#include <cstdio>
#include <vector>
#include "layers.cu"
namespace nemo {
#include "nemochonk.cu"
}
#define T(x) if (int e = (x)) { printf("line %d: %d\n", __LINE__, e); exit(1); }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static float *numbers(size_t n, float by) {
    std::vector<float> v(n); for (size_t i = 0; i < n; i++) v[i] = by * sinf(i * 0.37f);
    float *p; T(cudaMalloc(&p, 4 * n)); T(cudaMemcpy(p, v.data(), 4 * n, cudaMemcpyHostToDevice)); return p;
}
int main() {
    for (int d = 0; d < 2; d++) for (int n : {1, 2, 4}) {
        T(cudaSetDevice(d));
        float *a = numbers(1 << 20, 1), *rates = numbers(4096, 1), *fade = numbers(256, -0.01f), *bias = numbers(256, 1), *w = numbers(8192, 1), *out = numbers(1 << 18, 0);
        std::vector<float> first, got(n * 32 * 128);
        auto time = [&](const char *way, size_t memory_size, auto run) {
            float *memory = numbers(memory_size, 0.1f);
            run(memory); T(cudaMemcpy(got.data(), out, 4 * got.size(), cudaMemcpyDeviceToHost));
            size_t other = 0; for (size_t i = 0; i < first.size(); i++) other += memcmp(&got[i], &first[i], 4) != 0;
            if (first.empty()) first = got;
            double best = 1; for (int k = 0; k < 4; k++) { T(cudaDeviceSynchronize()); double t = now(); for (int r = 0; r < 200; r++) run(memory); T(cudaDeviceSynchronize()); double s = (now() - t) / 200; if (s < best) best = s; }
            T(cudaGetLastError()); printf("card %d, %d tokens: %-28s %6.1f us, %zu other\n", d, n, way, best * 1e6, other); T(cudaFree(memory));
        };
        // Qwen4: 16 heads of queries and keys, 32 of values.
        time("Qwen4", 32 * 128 * 128, [&](float *m) { delta<<<32, 128>>>(a, a + 65536, 12288, rates, m, fade, bias, w, out, n, 16, 32, 128, 1e-6f); });
        time("Qwen4 in registers", 32 * 128 * 128, [&](float *m) { delta_reg<128><<<32, 128>>>(a, a + 65536, 12288, rates, m, fade, bias, w, out, n, 16, 32, 1e-6f); });
        first.clear();
        // NemoChonk: 24 heads, keys of 128 and values of 64, three updates a token.
        time("NemoChonk", 24 * 128 * 64, [&](float *m) { nemo::delta_product<<<24, 128>>>(a, a + 1000, a + 2000, a + 3000, a + 4000, a + 5000, m, fade, bias, w, out, n, 24, 128, 64, 3, -9.0f, 1e-6f); });
        time("NemoChonk in registers", 24 * 128 * 64, [&](float *m) { nemo::delta_product_reg<128, 64><<<24, 128>>>(a, a + 1000, a + 2000, a + 3000, a + 4000, a + 5000, m, fade, bias, w, out, n, 24, 3, -9.0f, 1e-6f); });
        for (float *p : {a, rates, fade, bias, w, out}) T(cudaFree(p));
    }
}
