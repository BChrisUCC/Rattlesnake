// Times Muse Glimmer's attention on each card: the kernel with a block for each head of each token against tiles of 32 questions and 32 keys.
// Compares both with sums in FP64. nvcc with the flags in engine/gpu/BUILD.bazel, and -Iengine/gpu/shim. Run: attnprobe [CARD]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "muse_glimmer.cu"
#define T(x) if (int e = (x)) { printf("line %d: %d\n", __LINE__, e); exit(1); }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

bool has_tensor(int device) { return device == 0; }

// The same in FP64.
__global__ void right_one(const float *q, const float *k_cache, const float *v_cache, double *out, int start_pos, int window, int is_swa) {
    __shared__ double w[2048], most[4];
    const int head = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x, end = start_pos + tok + 1, lo = is_swa && end > window ? end - window : 0;
    const float *own = q + ((size_t)tok * 32 + head) * 128, *keys = k_cache + head / 16 * 128, *values = v_cache + head / 16 * 128;
    double acc = 0, all = 0;
    for (int first = lo; first < end; first += 2048) {
        int count = min(2048, end - first);
        for (int i = tid; i < count; i += 128) {
            double dot = 0;
            for (int d = 0; d < 128; d++) dot += (double)own[d] * keys[(size_t)(first + i) * 256 + d];
            w[i] = exp(dot / sqrt(128.0));
        }
        __syncthreads();
        for (int i = 0; i < count; i++) { acc += w[i] * values[(size_t)(first + i) * 256 + tid]; all += w[i]; }
        __syncthreads();
    }
    out[((size_t)tok * 32 + head) * 128 + tid] = acc / all;
}

int main(int argc, char **argv) {
    int from = argc > 1 ? atoi(argv[1]) : 0, to = argc > 1 ? from + 1 : 2;
    const int room = 8192 + 128, window = 2048;
    std::vector<float> k((size_t)room * 256), v(k.size()), q(128 * 4096);
    uint64_t seed = 88172645463325252ull;
    auto next = [&]() { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return ((int)(seed >> 40) - (1 << 23)) * (1.0f / (1 << 23)); };
    for (auto &x : k) x = next(); for (auto &x : v) x = next(); for (auto &x : q) x = 8 * next();
    // tokens, place of the first, a window or not
    const int cases[][3] = {{1, 0, 1}, {1, 31, 1}, {1, 333, 1}, {1, 2100, 1}, {1, 2100, 0}, {1, 8000, 0}, {128, 0, 1}, {44, 256, 1}, {5, 300, 1}, {2, 0, 0}, {3, 2047, 1}, {127, 1985, 1}, {128, 2100, 1}, {128, 8000, 0}};
    for (int d = from; d < to; d++) {
        T(cudaSetDevice(d));
        float *kd, *vd, *qd, *y; double *r;
        T(cudaMalloc(&kd, 4 * k.size())); T(cudaMalloc(&vd, 4 * v.size())); T(cudaMalloc(&qd, 4 * q.size())); T(cudaMalloc(&y, (size_t)4 * 8192 * 128)); T(cudaMalloc(&r, 8 * q.size()));
        T(cudaMemcpy(kd, k.data(), 4 * k.size(), cudaMemcpyHostToDevice)); T(cudaMemcpy(vd, v.data(), 4 * v.size(), cudaMemcpyHostToDevice)); T(cudaMemcpy(qd, q.data(), 4 * q.size(), cudaMemcpyHostToDevice));
        for (auto &c : cases) {
            int n = c[0], pos = c[1], swa = c[2], seen = swa ? std::min(pos + n, window) : pos + n;
            printf("card %d, %d tokens at %d%s\n", d, n, pos, swa ? ", window" : "");
            size_t many = (size_t)n * 4096;
            std::vector<double> right(many); std::vector<float> got(many);
            right_one<<<dim3(32, n), 128>>>(qd, kd, vd, r, pos, window, swa);
            T(cudaMemcpy(right.data(), r, 8 * many, cudaMemcpyDeviceToHost));
            double base = 0;
            auto time = [&](const char *name, auto start) {
                std::vector<double> all;
                for (int i = 0; i < 40; i++) { double t = now(); start(); T(cudaGetLastError()); T(cudaDeviceSynchronize()); all.push_back((now() - t) * 1e6); }
                std::sort(all.begin(), all.end());
                double m = all[20], error = 0, sum = 0, worst = 0; if (!base) base = m;
                T(cudaMemset(y, 0x7f, 4 * q.size())); start(); T(cudaMemcpy(got.data(), y, 4 * many, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < many; i++) { double e = got[i] - right[i]; error += e * e; sum += right[i] * right[i]; worst = !(std::abs(e) <= worst) ? std::abs(e) : worst; }
                printf("  %-18s %8.1f us (%.1f to %.1f), %5.1f%% of the time, error %.1e, worst %.1e\n", name, m, all[4], all[36], 100 * m / base, sqrt(error / sum), worst);
            };
            time("now", [&]() { muse_attn_swa<<<dim3(32, n), 128>>>(qd, kd, vd, y, pos, 32, 2, 128, window, swa); });
            time("tiles", [&]() { attn_tiles<false><<<dim3(2, (n + 1) / 2), 128>>>(qd, kd, vd, y, n, pos, window, swa, 0, 0); });
            Allocation aq{(uint64_t)qd, 4 * q.size(), d}, ak{(uint64_t)kd, 4 * k.size(), d}, av{(uint64_t)vd, 4 * v.size(), d}, ay{(uint64_t)y, 4 * q.size(), d};
            time("the engine", [&]() { T(shim_muse_attn_swa(&aq, &ak, &av, &ay, n, pos, 32, 2, 128, window, swa, room)); });
            int runs = (seen + SEEN - 1) / SEEN;
            if (n == 1) for (int most : {28, 38}) {
                int each = (runs + most - 1) / most, parts = (runs + each - 1) / each;
                char name[64]; snprintf(name, 64, "%d parts", parts);
                time(name, [&]() { attn_tiles<true><<<dim3(2, 1, parts), 128>>>(qd, kd, vd, y + 4096, n, pos, window, swa, each, parts); attn_join<<<32, 128>>>(y + 4096, y, parts); });
            }
        }
        for (int size : {6656, 8192, 1000, 77}) for (int n : {1, 128}) {
            size_t many = (size_t)n * size;
            std::vector<float> want(many), got(many);
            for (int add : {0, 1}) {
                double took[2];
                for (int ahead : {0, 1}) {
                    std::vector<double> all;
                    for (int i = 0; i < 40; i++) {
                        T(cudaMemcpy(y, k.data() + 5, 4 * many, cudaMemcpyHostToDevice)); T(cudaDeviceSynchronize());
                        double t = now();
                        if (!ahead && !add) muse_rms_norm_weighted<<<n, 256>>>(kd, vd, y, size, 1e-6f);
                        if (!ahead && add) muse_post_norm_add<<<n, 256>>>(y, kd, vd, size, 1e-8f);
                        if (ahead && !add) norm_ahead<false><<<n, 256>>>(kd, vd, y, size, 1e-6f);
                        if (ahead && add) norm_ahead<true><<<n, 256>>>(kd, vd, y, size, 1e-8f);
                        T(cudaGetLastError()); T(cudaDeviceSynchronize()); all.push_back((now() - t) * 1e6);
                    }
                    std::sort(all.begin(), all.end()); took[ahead] = all[20];
                    T(cudaMemcpy(ahead ? got.data() : want.data(), y, 4 * many, cudaMemcpyDeviceToHost));
                }
                printf("card %d, norm of %d, %d tokens%s: %.1f us, ahead %.1f us, %s\n", d, size, n, add ? ", added" : "", took[0], took[1], memcmp(want.data(), got.data(), 4 * many) ? "OTHER BITS" : "same bits");
            }
        }
        T(cudaFree(kd)); T(cudaFree(vd)); T(cudaFree(qd)); T(cudaFree(y)); T(cudaFree(r));
    }
}
