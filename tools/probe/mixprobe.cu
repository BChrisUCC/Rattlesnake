// Times Qwen4's second mixer product with the sum over the streams, as two kernels and as one, and compares their bits.
// nvcc with the flags in engine/gpu/BUILD.bazel, and -Iengine/gpu/shim. Run: mixprobe [CARD]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "layers.cu"
#undef START
#include "products.cu"
bool has_tensor(int device) { return device == 0; }
cudaError_t tensor_multiply(const uint8_t *, uint64_t, uint64_t, const float *, float *, uint64_t) { return cudaErrorInvalidValue; }
bool fits_tiles(const Packed *) { return false; }
uint32_t tile_multiply(const uint8_t *, const Packed *, const float *, float *, uint64_t) { return 1; }
#define T(x) if (int e = (x)) { printf("line %d: %d\n", __LINE__, e); exit(1); }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

template <int STREAMS, int EACH>
__global__ void mix_up(const uint8_t *__restrict__ weights, int blocks, const float *__restrict__ low, const float *__restrict__ normed, float *__restrict__ out, int hidden) {
    int first = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * EACH, lane = threadIdx.x & 31;
    if (first >= hidden) return;
    size_t size = (size_t)blocks * 34;
    float sums[EACH][STREAMS] = {}, others[EACH][STREAMS];
    #pragma unroll
    for (int e = 0; e < EACH; e++)
        #pragma unroll
        for (int s = 0; s < STREAMS; s++) if (first + e < hidden) others[e][s] = lane ? 0.0f : normed[s * hidden + first + e];
    for (int g = lane; g < blocks * 4; g += 32) {
        float4 a = ((const float4 *)low)[2 * g], b = ((const float4 *)low)[2 * g + 1];
        #pragma unroll
        for (int e = 0; e < EACH; e++)
            #pragma unroll
            for (int s = 0; s < STREAMS; s++) if (first + e < hidden) {
                const uint8_t *own = weights + (size_t)(s * hidden + first + e) * size;
                uint2 w = ((const uint2 *)own)[g];
                float scale = half_at(own + blocks * 32 + (g >> 2) * 2);
                float d0 = fmaf((float)(int8_t)(w.x >> 24), a.w, fmaf((float)(int8_t)(w.x >> 16), a.z, fmaf((float)(int8_t)(w.x >> 8), a.y, (float)(int8_t)w.x * a.x)));
                float d1 = fmaf((float)(int8_t)(w.y >> 24), b.w, fmaf((float)(int8_t)(w.y >> 16), b.z, fmaf((float)(int8_t)(w.y >> 8), b.y, (float)(int8_t)w.y * b.x)));
                sums[e][s] = fmaf(scale, d0 + d1, sums[e][s]);
            }
    }
    #pragma unroll
    for (int e = 0; e < EACH; e++) {
        float sum = 0;
        #pragma unroll
        for (int s = 0; s < STREAMS; s++) sum += sigmoid(warp_sum(sums[e][s])) * others[e][s];
        if (!lane && first + e < hidden) out[first + e] = sum * (1.0f / STREAMS);
    }
}

int main(int argc, char **argv) {
    int from = argc > 1 ? atoi(argv[1]) : 0, to = argc > 1 ? from + 1 : 2;
    const int blocks = 8, hidden = 2048, rows = 4 * hidden, copies = 64;
    size_t one = (size_t)rows * blocks * 34;
    std::vector<uint8_t> bytes(one * copies);
    uint32_t s = 4711;
    for (size_t i = 0; i < bytes.size(); i++) { s = s * 1664525u + 1013904223u; bytes[i] = s >> 24; }
    for (size_t r = 0; r < (size_t)rows * copies; r++) for (int b = 0; b < blocks; b++) { uint8_t *at = &bytes[r * blocks * 34 + blocks * 32 + 2 * b + 1]; *at = (*at & 0x83) | 0x1c; }
    std::vector<float> in(256), norms(rows), want(hidden), got(hidden);
    for (int i = 0; i < 256; i++) in[i] = sinf(i * 0.7f);
    for (int i = 0; i < rows; i++) norms[i] = cosf(i * 0.3f);
    for (int d = from; d < to; d++) {
        T(cudaSetDevice(d));
        uint8_t *w; float *low, *normed, *gates, *out;
        T(cudaMalloc(&w, bytes.size())); T(cudaMalloc(&low, 1024)); T(cudaMalloc(&normed, 4 * rows)); T(cudaMalloc(&gates, 4 * rows)); T(cudaMalloc(&out, 4 * hidden));
        T(cudaMemcpy(w, bytes.data(), bytes.size(), cudaMemcpyHostToDevice)); T(cudaMemcpy(low, in.data(), 1024, cudaMemcpyHostToDevice)); T(cudaMemcpy(normed, norms.data(), 4 * rows, cudaMemcpyHostToDevice));
        double before = 0;
        auto time = [&](const char *way, bool keep, auto run) {
            std::vector<double> times;
            for (int k = 0; k < 9; k++) {
                T(cudaDeviceSynchronize());
                double t = now();
                for (int r = 0; r < 400; r++) run(w + (r % copies) * one);
                T(cudaDeviceSynchronize());
                if (k) times.push_back((now() - t) / 400 * 1e6);
            }
            std::sort(times.begin(), times.end());
            run(w + 7 * one);
            T(cudaGetLastError()); T(cudaMemcpy(got.data(), out, 4 * hidden, cudaMemcpyDeviceToHost));
            if (keep) { want = got; before = times[4]; }
            size_t other = 0;
            for (int i = 0; i < hidden; i++) other += memcmp(&got[i], &want[i], 4) != 0;
            printf("card %d  %-26s %6.1f us (%.1f to %.1f), %+5.1f%%, %zu other bits\n", d, way, times[4], times[0], times[7], 100 * (times[4] / before - 1), other);
        };
        time("now, two kernels", true, [&](uint8_t *m) { multiply_q80split<1, false><<<rows / 8, 256>>>(m, blocks, rows, low, gates, 1); mix_sum<<<dim3(8, 1), 256>>>(gates, normed, out, 4, hidden); });
        time("two rows, two kernels", false, [&](uint8_t *m) { multiply_q80split_one<2, 1><<<rows / 8, 128>>>(m, blocks, rows, low, gates); mix_sum<<<dim3(8, 1), 256>>>(gates, normed, out, 4, hidden); });
#define WAY(EACH, WARPS) time("one, " #EACH " each, " #WARPS " warps", false, [&](uint8_t *m) { mix_up<4, EACH><<<hidden / (EACH * WARPS), WARPS * 32>>>(m, blocks, low, normed, out, hidden); });
        WAY(1, 2) WAY(1, 4) WAY(1, 8) WAY(2, 2) WAY(2, 4)
    }
}
