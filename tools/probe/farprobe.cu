// What it costs to have the P100 calculate one or two small jobs in the middle of one of card 0's blocks: a vector goes there, a kernel runs, and the sum comes
// back. nvcc -O2 -ccbin g++-14 -gencode arch=compute_60,code=sm_60. 2026-12-23: 2.2 us to start, and 33 us until the sum is back, beside the kernel's own time.
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <thread>
#include <atomic>
__global__ void work(const float *in, float *out, const float *weights, int n, int rounds) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; float s = 0;
    for (int r = 0; r < rounds; r++) s += weights[(i * 97 + r * 4099) % (1 << 24)] * in[(i + r) % n];
    out[i % n] = s;
}
using C = std::chrono::steady_clock;
static double us(C::time_point a, C::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); }
int main(int argc, char **argv) {
    int device = 1, n = 1024; cudaSetDevice(device);
    cudaDeviceProp p; cudaGetDeviceProperties(&p, device); printf("%s\n", p.name);
    float *w, *in, *out, *hin, *hout; cudaMalloc(&w, 4ull << 24); cudaMemset(w, 0, 4ull << 24); cudaMalloc(&in, 4 * n + 64); cudaMalloc(&out, 4 * n);
    cudaMallocHost(&hin, 4 * n + 64); cudaMallocHost(&hout, 4 * n);
    cudaStream_t s; cudaStreamCreate(&s); cudaEvent_t e; cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
    for (int rounds : {1, 40, 80}) {
        std::vector<double> start, all, card;
        for (int i = 0; i < 4000; i++) {
            // Some time between two jobs, as between two blocks.
            auto t = C::now(); while (us(t, C::now()) < 300) {}
            auto a = C::now();
            cudaMemcpyAsync(in, hin, 4 * n + 64, cudaMemcpyHostToDevice, s);
            work<<<56 * 8, 128, 0, s>>>(in, out, w, n, rounds);
            cudaMemcpyAsync(hout, out, 4 * n, cudaMemcpyDeviceToHost, s);
            cudaEventRecord(e, s);
            auto b = C::now();
            while (cudaEventQuery(e) == cudaErrorNotReady) {}
            auto c = C::now();
            if (i > 200) { start.push_back(us(a, b)); all.push_back(us(a, c)); }
        }
        auto q = [](std::vector<double> &v, double at) { std::sort(v.begin(), v.end()); return v[(size_t)(at * v.size())]; };
        printf("%3d rounds: to start %.1f us (10/90%%: %.1f/%.1f), until the sum is back %.1f us (%.1f/%.1f)\n", rounds, q(start, .5), q(start, .1), q(start, .9), q(all, .5), q(all, .1), q(all, .9));
    }
}
