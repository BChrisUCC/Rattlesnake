// Can a card's memory be given back and forth between keys and experts? Times CUDA's virtual memory in pieces of its granularity.
#include <cstdio>
#include <chrono>
#include <vector>
#include <cuda.h>
#include <cuda_runtime.h>
#define T(x) if (int e = (x)) { printf("line %d: %d\n", __LINE__, e); return 1; }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
__global__ void sum(const float *p, size_t n, float *out) { float s = 0; for (size_t i = blockIdx.x * 256ull + threadIdx.x; i < n; i += gridDim.x * 256ull) s += p[i]; if (s == 12345.f) *out = s; }
int main() {
    for (int d = 0; d < 2; d++) {
        T(cudaSetDevice(d)); void *warm; T(cudaMalloc(&warm, 4096)); CUdevice dev; T(cuDeviceGet(&dev, d));
        int ok; T(cuDeviceGetAttribute(&ok, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev));
        CUmemAllocationProp prop = {}; prop.type = CU_MEM_ALLOCATION_TYPE_PINNED; prop.location = {CU_MEM_LOCATION_TYPE_DEVICE, {d}};
        size_t g; T(cuMemGetAllocationGranularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM)); printf("card %d: supported %d, pieces of %zu\n", d, ok, g);
        const int N = 512; std::vector<CUmemGenericAllocationHandle> h(N); CUdeviceptr a, b;
        double t = now(); for (auto &x : h) T(cuMemCreate(&x, g, &prop, 0)); printf("  create %.1f us a piece\n", (now() - t) / N * 1e6);
        T(cuMemAddressReserve(&a, 4 * N * g, 0, 0, 0)); T(cuMemAddressReserve(&b, 4 * N * g, 0, 0, 0));
        CUmemAccessDesc acc = {{CU_MEM_LOCATION_TYPE_DEVICE, {d}}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
        for (int round = 0; round < 2; round++) {
            CUdeviceptr to = round ? b : a;
            t = now(); for (int i = 0; i < N; i++) { T(cuMemMap(to + i * g, g, 0, h[i], 0)); } double m = now(); T(cuMemSetAccess(to, N * g, &acc, 1)); double s = now();
            printf("  map %.1f us, access %.1f us a piece\n", (m - t) / N * 1e6, (s - m) / N * 1e6);
            std::vector<char> host(64 << 20, 1); T(cudaMemcpy((void *)(to + g / 2), host.data(), host.size(), cudaMemcpyHostToDevice)); T(cudaMemcpy(host.data(), (void *)(to + g / 2), host.size(), cudaMemcpyDeviceToHost));
            T(cudaMemset((void *)to, 0, N * g));
            for (int k = 0; k < 3; k++) { T(cudaDeviceSynchronize()); t = now(); for (int r = 0; r < 10; r++) sum<<<8192, 256>>>((float *)to, N * g / 4, (float *)warm); T(cudaDeviceSynchronize()); }
            printf("  read %.0f GB/s\n", 10. * N * g / (now() - t) / 1e9);
            t = now(); T(cuMemUnmap(to, N * g)); printf("  unmap %.1f us a piece\n", (now() - t) / N * 1e6);
        }
        void *plain; T(cudaMalloc(&plain, N * g)); for (int k = 0; k < 3; k++) { T(cudaDeviceSynchronize()); t = now(); for (int r = 0; r < 10; r++) sum<<<8192, 256>>>((float *)plain, N * g / 4, (float *)warm); T(cudaDeviceSynchronize()); }
        printf("  cudaMalloc's memory: read %.0f GB/s\n", 10. * N * g / (now() - t) / 1e9);
        for (auto x : h) cuMemRelease(x);
    }
}
