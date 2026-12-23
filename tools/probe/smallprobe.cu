// Times Qwen4's first mixer product (`mix_down`) and `inject_norm` with loads that don't wait for each other, and compares their bits.
// nvcc with the flags in engine/gpu/BUILD.bazel, and -Iengine/gpu/shim. Run: smallprobe CARD
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "layers.cu"
#define T(x) if (int e = (x)) { printf("line %d: %d\n", __LINE__, e); exit(1); }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// The engine's kernel before this one.
__global__ void mix_down_before(const uint8_t *weights, int blocks, const float *x, float *low, float *shares, int rank, int streams) {
    __shared__ float share[8];
    int warp = threadIdx.x / 32, lane = threadIdx.x & 31, row = blockIdx.x;
    const uint8_t *own = weights + (size_t)row * blocks * 34;
    const uint2 *nums = (const uint2 *)own;
    const uint8_t *scales = own + blocks * 32;
    float sum = 0;
    for (int g = threadIdx.x; g < blocks * 4; g += 256) {
        float scale = half_at(scales + (g >> 2) * 2);
        uint2 q = nums[g];
        float4 a = ((const float4 *)x)[2 * g], b = ((const float4 *)x)[2 * g + 1];
        float d0 = fmaf((float)(int8_t)(q.x >> 24), a.w, fmaf((float)(int8_t)(q.x >> 16), a.z, fmaf((float)(int8_t)(q.x >> 8), a.y, (float)(int8_t)(q.x) * a.x)));
        float d1 = fmaf((float)(int8_t)(q.y >> 24), b.w, fmaf((float)(int8_t)(q.y >> 16), b.z, fmaf((float)(int8_t)(q.y >> 8), b.y, (float)(int8_t)(q.y) * b.x)));
        sum = fmaf(scale, d0 + d1, sum);
    }
    sum = warp_sum(sum);
    if (lane == 0) share[warp] = sum;
    __syncthreads();
    if (threadIdx.x) return;
    for (int w = 1; w < 8; w++) sum += share[w];
    float v = sum * (1.0f / streams);
    if (row < rank) low[row] = v * sigmoid(v);
    else shares[row - rank] = 2.0f * sigmoid(v);
}

template <int ROWS, int AHEAD>
__global__ void mix_down_ahead(const uint8_t *__restrict__ weights, int blocks, const float *__restrict__ x, float *__restrict__ low, float *__restrict__ shares, int rank, int streams) {
    __shared__ float share[ROWS][8];
    int warp = threadIdx.x / 32, lane = threadIdx.x & 31, first = blockIdx.x * ROWS, rows = rank + streams;
    size_t size = (size_t)blocks * 34;
    const uint8_t *own = weights + first * size;
    float sum[ROWS] = {};
    for (int start = threadIdx.x; start < blocks * 4; start += 256 * AHEAD) {
        float4 a[AHEAD], b[AHEAD];
        uint2 q[ROWS][AHEAD];
        float scale[ROWS][AHEAD];
        #pragma unroll
        for (int u = 0; u < AHEAD; u++) if (start + 256 * u < blocks * 4) {
            int g = start + 256 * u;
            a[u] = ((const float4 *)x)[2 * g]; b[u] = ((const float4 *)x)[2 * g + 1];
            #pragma unroll
            for (int k = 0; k < ROWS; k++) if (first + k < rows) {
                q[k][u] = ((const uint2 *)(own + k * size))[g];
                scale[k][u] = half_at(own + k * size + blocks * 32 + (g >> 2) * 2);
            }
        }
        #pragma unroll
        for (int u = 0; u < AHEAD; u++) if (start + 256 * u < blocks * 4)
            #pragma unroll
            for (int k = 0; k < ROWS; k++) if (first + k < rows) {
                uint2 w = q[k][u];
                float d0 = fmaf((float)(int8_t)(w.x >> 24), a[u].w, fmaf((float)(int8_t)(w.x >> 16), a[u].z, fmaf((float)(int8_t)(w.x >> 8), a[u].y, (float)(int8_t)(w.x) * a[u].x)));
                float d1 = fmaf((float)(int8_t)(w.y >> 24), b[u].w, fmaf((float)(int8_t)(w.y >> 16), b[u].z, fmaf((float)(int8_t)(w.y >> 8), b[u].y, (float)(int8_t)(w.y) * b[u].x)));
                sum[k] = fmaf(scale[k][u], d0 + d1, sum[k]);
            }
    }
    #pragma unroll
    for (int k = 0; k < ROWS; k++) { sum[k] = warp_sum(sum[k]); if (lane == 0) share[k][warp] = sum[k]; }
    __syncthreads();
    int k = threadIdx.x, row = first + k;
    if (k >= ROWS || row >= rows) return;
    float all = share[k][0];
    for (int w = 1; w < 8; w++) all += share[k][w];
    float v = all * (1.0f / streams);
    if (row < rank) low[row] = v * sigmoid(v);
    else shares[row - rank] = 2.0f * sigmoid(v);
}

int main(int argc, char **argv) {
    int d = argc > 1 ? atoi(argv[1]) : 0;
    const int blocks = 256, rank = 256, streams = 4, rows = rank + streams, copies = 48, size = 2048, all = size * streams;
    size_t one = (size_t)rows * blocks * 34;
    std::vector<uint8_t> bytes(one * copies);
    uint32_t s = 4711;
    for (size_t i = 0; i < bytes.size(); i++) { s = s * 1664525u + 1013904223u; bytes[i] = s >> 24; }
    for (size_t r = 0; r < (size_t)rows * copies; r++) for (int b = 0; b < blocks; b++) { uint8_t *at = &bytes[r * blocks * 34 + blocks * 32 + 2 * b + 1]; *at = (*at & 0x83) | 0x18; }
    std::vector<float> in(all), want(2 * all), got(2 * all);
    for (int i = 0; i < all; i++) in[i] = sinf(i * 0.7f);
    T(cudaSetDevice(d));
    uint8_t *w; float *x, *out, *part, *flow, *norms;
    T(cudaMalloc(&w, bytes.size())); T(cudaMalloc(&x, 4 * all)); T(cudaMalloc(&out, 8 * all)); T(cudaMalloc(&part, 64)); T(cudaMalloc(&flow, 4 * all)); T(cudaMalloc(&norms, 4 * all));
    T(cudaMemcpy(w, bytes.data(), bytes.size(), cudaMemcpyHostToDevice)); T(cudaMemcpy(x, in.data(), 4 * all, cudaMemcpyHostToDevice)); T(cudaMemcpy(norms, in.data(), 4 * all, cudaMemcpyHostToDevice));
    for (int i = 0; i < 16; i++) in[i] = 0.01f * i;
    T(cudaMemcpy(part, in.data(), 64, cudaMemcpyHostToDevice));
    double before = 0;
    auto time = [&](const char *way, bool keep, float *result, int many, auto run) {
        std::vector<double> times;
        for (int k = 0; k < 9; k++) { T(cudaDeviceSynchronize()); double t = now(); for (int r = 0; r < 400; r++) run(w + (r % copies) * one); T(cudaDeviceSynchronize()); if (k) times.push_back((now() - t) / 400 * 1e6); }
        std::sort(times.begin(), times.end());
        T(cudaMemset(out, 0, 8 * all)); T(cudaMemcpy(flow, x, 4 * all, cudaMemcpyDeviceToDevice));
        run(w + 7 * one); T(cudaGetLastError()); T(cudaMemcpy(got.data(), result, 4 * many, cudaMemcpyDeviceToHost));
        if (keep) { want = got; before = times[4]; }
        size_t other = 0; for (int i = 0; i < many; i++) other += memcmp(&got[i], &want[i], 4) != 0;
        printf("card %d  %-24s %6.1f us (%.1f to %.1f), %+5.1f%%, %zu other bits of %d\n", d, way, times[4], times[0], times[7], 100 * (times[4] / before - 1), other, many);
    };
    time("mix_down now", true, out, rows, [&](uint8_t *m) { mix_down_before<<<rows, 256>>>(m, blocks, x, out, out + rank, rank, streams); });
#define WAY(ROWS, AHEAD) time("mix_down " #ROWS " rows, " #AHEAD " ahead", false, out, rows, [&](uint8_t *m) { mix_down_ahead<ROWS, AHEAD><<<(rows + ROWS - 1) / ROWS, 256>>>(m, blocks, x, out, out + rank, rank, streams); });
    WAY(1, 1) WAY(1, 2) WAY(1, 4) WAY(2, 1) WAY(2, 2) WAY(2, 4) WAY(4, 1) WAY(4, 2)
    time("mix_down in the engine", false, out, rows, [&](uint8_t *m) { mix_down<<<(rows + 1) / 2, 256>>>(m, blocks, x, out, out + rank, rows, rank, streams); });
    time("inject_norm now", true, out, all, [&](uint8_t *) { inject_norm<<<streams, 512>>>(flow, x, part, norms, out, size, 1e-6f); });
    time("inject_norm 4 ahead", false, out, all, [&](uint8_t *) { inject_norm_ahead<4><<<streams, 512>>>(flow, x, part, norms, out, size, 1e-6f); });
}
