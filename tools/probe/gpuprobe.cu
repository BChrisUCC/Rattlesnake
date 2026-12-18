// Peer access, free VRAM, PCIe and VRAM bandwidth, and the cost of a GPU-CPU-GPU hop. Usage: gpuprobe
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <chrono>
#define CK(e) do { cudaError_t r_ = (e); if (r_ != cudaSuccess) { \
  fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #e, cudaGetErrorString(r_)); exit(1); } } while (0)
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Reads all of p once and leaves a checksum in out, so the loads can't be removed.
__global__ void read_all(const uint4* p, size_t n, unsigned* out) {
  size_t stride = (size_t)gridDim.x * blockDim.x, i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  unsigned s = 0;
  for (; i < n; i += stride) { uint4 v = p[i]; s += v.x + v.y + v.z + v.w; }
  atomicAdd(out, s);
}
__global__ void fill(uint4* p, size_t n) {
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) p[i] = make_uint4(1, 1, 1, 1);
}
__global__ void touch(float* p, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) p[i] += 1.f; }

int main() {
  int n; CK(cudaGetDeviceCount(&n));
  for (int a = 0; a < n; a++) for (int b = 0; b < n; b++) if (a != b) {
    int ok; CK(cudaDeviceCanAccessPeer(&ok, a, b)); printf("cudaDeviceCanAccessPeer(%d, %d) = %d\n", a, b, ok);
  }
  const size_t H = 256u << 20;
  std::vector<void*> host(n), dev(n); std::vector<cudaStream_t> st(n);
  for (int d = 0; d < n; d++) {
    CK(cudaSetDevice(d));
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, d));
    size_t fr, tot; CK(cudaMemGetInfo(&fr, &tot));
    printf("\nGPU %d %s cc %d.%d, free with a CUDA context %.0f of %.0f MiB\n", d, p.name, p.major, p.minor, fr / 1048576., tot / 1048576.);
    CK(cudaMallocHost(&host[d], H)); memset(host[d], 1, H);
    CK(cudaMalloc(&dev[d], H)); CK(cudaStreamCreate(&st[d]));
    for (int dir = 0; dir < 2; dir++) {
      double best = 1e9;
      for (int r = 0; r < 8; r++) {
        double t = now();
        CK(dir ? cudaMemcpyAsync(host[d], dev[d], H, cudaMemcpyDeviceToHost, st[d]) : cudaMemcpyAsync(dev[d], host[d], H, cudaMemcpyHostToDevice, st[d]));
        CK(cudaStreamSynchronize(st[d])); best = std::min(best, now() - t);
      }
      printf("  pinned %s: %.2f GB/s\n", dir ? "device to host" : "host to device", H / best / 1e9);
    }
    size_t V = (size_t)4 << 30, m = V / 16; uint4* big; unsigned* out;
    CK(cudaMalloc(&big, V)); CK(cudaMalloc(&out, 4)); CK(cudaMemset(out, 0, 4));
    fill<<<2048, 256, 0, st[d]>>>(big, m); CK(cudaStreamSynchronize(st[d]));
    double best = 1e9; const int R = 10;
    for (int r = 0; r < R; r++) { double t = now(); read_all<<<2048, 256, 0, st[d]>>>(big, m, out); CK(cudaStreamSynchronize(st[d])); best = std::min(best, now() - t); }
    unsigned got; CK(cudaMemcpy(&got, out, 4, cudaMemcpyDeviceToHost));
    unsigned want = (unsigned)(m * 4 * R);
    printf("  VRAM read, 4 GiB: %.0f GB/s (checksum %s)\n", V / best / 1e9, got == want ? "ok" : "WRONG");
    CK(cudaFree(big)); CK(cudaFree(out));
    for (int bytes : {8192, 12288, 1 << 20}) {
      int f = bytes / 4; std::vector<double> l;
      for (int r = 0; r < 2000; r++) {
        double t = now();
        touch<<<(f + 255) / 256, 256, 0, st[d]>>>((float*)dev[d], f);
        CK(cudaMemcpyAsync(host[d], dev[d], bytes, cudaMemcpyDeviceToHost, st[d])); CK(cudaStreamSynchronize(st[d]));
        ((volatile float*)host[d])[0] = 1.f;
        CK(cudaMemcpyAsync(dev[d], host[d], bytes, cudaMemcpyHostToDevice, st[d]));
        touch<<<(f + 255) / 256, 256, 0, st[d]>>>((float*)dev[d], f);
        CK(cudaStreamSynchronize(st[d])); l.push_back(now() - t);
      }
      std::sort(l.begin(), l.end());
      printf("  kernel, copy out, copy in, kernel, %7d bytes: p50 %.0f us, p99 %.0f us\n", bytes, l[1000] * 1e6, l[1980] * 1e6);
    }
  }
  double t = now(); const int R = 8;
  for (int r = 0; r < R; r++) for (int d = 0; d < n; d++) { CK(cudaSetDevice(d)); CK(cudaMemcpyAsync(dev[d], host[d], H, cudaMemcpyHostToDevice, st[d])); }
  std::vector<double> end(n); 
  for (int d = 0; d < n; d++) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(st[d])); end[d] = now() - t; }
  printf("\nhost to device on all GPUs at once:");
  for (int d = 0; d < n; d++) printf(" GPU %d done after %.2f s (%.2f GB/s)", d, end[d], R * (double)H / end[d] / 1e9);
  puts("");
}
