// Times ways to multiply a split Q8_0 matrix with one vector on each card, and compares their bits with the engine's kernel.
// Every call takes another matrix out of a large buffer, as in the engine. With the same one each time, small ones would come from the L2.
// nvcc with the flags in engine/gpu/BUILD.bazel, and -Iengine/gpu/shim. Run: rowprobe [CARD]
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include "products.cu"
bool has_tensor(int device) { return device == 0; }
cudaError_t tensor_multiply(const uint8_t *, uint64_t, uint64_t, const float *, float *, uint64_t) { return cudaErrorInvalidValue; }
cudaError_t tensor_multiply_q4k(const uint8_t *, uint64_t, uint64_t, const float *, float *, uint64_t) { return cudaErrorInvalidValue; }
bool fits_tiles(const Packed *) { return false; }
uint32_t tile_multiply(const uint8_t *, const Packed *, const float *, float *, uint64_t) { return 1; }
#define T(x) if (int e = (x)) { printf("line %d: %d\n", __LINE__, e); exit(1); }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// A warp has ROWS rows, and each thread loads AHEAD of its parts of a row before it computes with them. Each lane adds in the same
// order as in `multiply_q80split`, so the bits are the same.
template <int WARPS, int ROWS, int AHEAD>
__global__ void one_vector(const uint8_t *__restrict__ weights, int blocks, int rows, const float *__restrict__ x, float *__restrict__ y) {
    int warp = threadIdx.x / 32, lane = threadIdx.x & 31, row = (blockIdx.x * WARPS + warp) * ROWS;
    if (row >= rows) return;
    int groups = blocks * 4, many = min(rows - row, ROWS);
    size_t size = (size_t)blocks * 34;
    const uint8_t *own = weights + row * size;
    float sums[ROWS] = {};
    for (int g = lane; g < groups; g += 32 * AHEAD) {
        float4 a[AHEAD], b[AHEAD];
        uint2 q[ROWS][AHEAD];
        float scale[ROWS][AHEAD];
        #pragma unroll
        for (int u = 0; u < AHEAD; u++) if (g + 32 * u < groups) {
            const float4 *in = (const float4 *)x + 2 * (g + 32 * u);
            a[u] = in[0];
            b[u] = in[1];
        }
        #pragma unroll
        for (int k = 0; k < ROWS; k++) if (k < many)
            #pragma unroll
            for (int u = 0; u < AHEAD; u++) if (g + 32 * u < groups) {
                q[k][u] = ((const uint2 *)(own + k * size))[g + 32 * u];
                scale[k][u] = half_at(own + k * size + blocks * 32 + ((g + 32 * u) >> 2) * 2);
            }
        #pragma unroll
        for (int k = 0; k < ROWS; k++) if (k < many)
            #pragma unroll
            for (int u = 0; u < AHEAD; u++) if (g + 32 * u < groups) {
                uint2 w = q[k][u];
                float d0 = fmaf((float)(int8_t)(w.x >> 24), a[u].w, fmaf((float)(int8_t)(w.x >> 16), a[u].z, fmaf((float)(int8_t)(w.x >> 8), a[u].y, (float)(int8_t)w.x * a[u].x)));
                float d1 = fmaf((float)(int8_t)(w.y >> 24), b[u].w, fmaf((float)(int8_t)(w.y >> 16), b[u].z, fmaf((float)(int8_t)(w.y >> 8), b[u].y, (float)(int8_t)w.y * b[u].x)));
                sums[k] = fmaf(scale[k][u], d0 + d1, sums[k]);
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
    const int shapes[][2] = {{2048, 12288}, {256, 8192}, {2048, 8192}, {4096, 2048}, {3072, 9216}, {3072, 4608}, {3072, 3072}, {1536, 3072}, {6656, 19968}, {2048, 248320}, {2048, 2053}};
    size_t room = (size_t)1100 << 20;
    std::vector<uint8_t> bytes(room);
    uint64_t seed = 88172645463325252ull;
    for (size_t i = 0; i + 8 <= room; i += 8) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; memcpy(&bytes[i], &seed, 8); }
    for (int d = from; d < to; d++) {
        T(cudaSetDevice(d));
        uint8_t *w; float *x, *y;
        T(cudaMalloc(&w, room)); T(cudaMalloc(&x, 4 * 8192)); T(cudaMalloc(&y, 4 * 262144));
        std::vector<float> in(8192);
        for (int i = 0; i < 8192; i++) in[i] = sinf(i * 0.7f);
        T(cudaMemcpy(x, in.data(), 4 * 8192, cudaMemcpyHostToDevice));
        for (auto &shape : shapes) {
            int blocks = shape[0] / 32, rows = shape[1];
            size_t row = (size_t)blocks * 34, one = (row * rows + 255) / 256 * 256, copies = room / one;
            // Scales with sane values: random half floats would have infinities.
            std::vector<uint8_t> data(bytes);
            for (size_t c = 0; c < copies; c++) for (int r = 0; r < rows; r++) {
                uint8_t *s = &data[c * one + r * row + blocks * 32];
                for (int b = 0; b < blocks; b++) { uint16_t v; memcpy(&v, s + 2 * b, 2); v = (v & 0x83ff) | 0x1c00; memcpy(s + 2 * b, &v, 2); }
            }
            T(cudaMemcpy(w, data.data(), room, cudaMemcpyHostToDevice));
            double mb = row * rows / 1e6;
            printf("card %d, %d x %d, %.1f MB\n", d, shape[0], rows, mb);
            std::vector<float> want(rows), got(rows);
            int calls = one > 100000000 ? 20 : 200;
            double before = 0;
            auto time = [&](const char *way, bool keep, auto run) {
                size_t other = 0;
                std::vector<double> times;
                for (int k = 0; k < 9; k++) {
                    T(cudaDeviceSynchronize());
                    double t = now();
                    for (int r = 0; r < calls; r++) run(w + (r % copies) * one);
                    T(cudaDeviceSynchronize());
                    if (k) times.push_back((now() - t) / calls * 1e6);
                }
                std::sort(times.begin(), times.end());
                run(w + (copies - 1) * one);
                T(cudaGetLastError());
                T(cudaMemcpy(got.data(), y, 4 * rows, cudaMemcpyDeviceToHost));
                if (keep) { want = got; before = times[4]; }
                for (int i = 0; i < rows; i++) other += memcmp(&got[i], &want[i], 4) != 0;
                printf("  %-26s %7.1f us (%.1f to %.1f), %4.0f GB/s, %+5.1f%%, %zu other bits\n", way, times[4], times[0], times[7], mb / times[4] * 1e3, 100 * (times[4] / before - 1), other);
            };
            time("now", true, [&](uint8_t *m) { multiply_q80split<1, false><<<(rows + 7) / 8, 256>>>(m, blocks, rows, x, y, 1); });
#define WAY(WARPS, ROWS, AHEAD) time(#ROWS " rows, " #AHEAD " ahead, " #WARPS " warps", false, [&](uint8_t *m) { one_vector<WARPS, ROWS, AHEAD><<<(rows + WARPS * ROWS - 1) / (WARPS * ROWS), WARPS * 32>>>(m, blocks, rows, x, y); });
            WAY(8, 1, 2) WAY(4, 1, 2) WAY(4, 1, 4) WAY(4, 2, 1) WAY(4, 2, 2) WAY(4, 2, 4) WAY(4, 4, 1) WAY(4, 4, 2) WAY(8, 4, 1) WAY(4, 8, 1) WAY(2, 4, 2) WAY(2, 8, 1)
        }
        T(cudaFree(w)); T(cudaFree(x)); T(cudaFree(y));
    }
}
