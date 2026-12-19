// The CUDA shim. It has no logic of its own: engine/gpu checks every size and address before it calls.
// Each function returns 0 or CUDA's error number.
#include "shim.h"

extern "C" {

uint32_t shim_count(int32_t *count) { return cudaGetDeviceCount(count); }

// Free bytes, all bytes, and the compute capability as 60 or 86.
uint32_t shim_describe(int32_t device, uint64_t *values, size_t) {
    cudaError_t error = cudaSetDevice(device);
    if (error) return error;
    size_t free, total;
    if ((error = cudaMemGetInfo(&free, &total))) return error;
    cudaDeviceProp prop;
    if ((error = cudaGetDeviceProperties(&prop, device))) return error;
    values[0] = free;
    values[1] = total;
    values[2] = prop.major * 10 + prop.minor;
    return 0;
}

uint32_t shim_alloc(int32_t device, uint64_t len, Allocation *made) {
    void *address = nullptr;
    cudaError_t error = cudaSetDevice(device);
    if (!error) error = cudaMalloc(&address, len);
    if (!error) *made = {(uint64_t)address, len, device};
    return error;
}

uint32_t shim_free(const Allocation *it) {
    cudaError_t error = cudaSetDevice(it->device);
    return error ? error : cudaFree((void *)it->address);
}

uint32_t shim_write(const Allocation *to, uint64_t at, const uint8_t *from, size_t len) {
    cudaError_t error = cudaSetDevice(to->device);
    return error ? error : cudaMemcpy((void *)(to->address + at), from, len, cudaMemcpyHostToDevice);
}

uint32_t shim_read(const Allocation *from, uint64_t at, uint8_t *to, size_t len) {
    cudaError_t error = cudaSetDevice(from->device);
    return error ? error : cudaMemcpy(to, (const void *)(from->address + at), len, cudaMemcpyDeviceToHost);
}


uint32_t shim_zero(const Allocation *it) {
    cudaError_t error = cudaSetDevice(it->device);
    return error ? error : cudaMemset((void *)it->address, 0, it->len);
}

// Waits until a card has done all that it was told.
uint32_t shim_wait(int32_t device) {
    cudaError_t error = cudaSetDevice(device);
    return error ? error : cudaDeviceSynchronize();
}

}
