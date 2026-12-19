// The CUDA shim. engine/gpu checks every size and address before it calls. The only logic here is how
// copies go through pinned memory.
// Each function returns 0 or CUDA's error number.
#include <algorithm>
#include <cstring>
#include <mutex>
#include <sched.h>
#include <sys/mman.h>
#include "shim.h"

// Pinned memory of the computer, through which all copies go. Each card has PARTS parts for writing, used in turn, and one for
// reading. A part is used again only after the event that follows its last copy.
static constexpr size_t PART = 8 << 20;
static constexpr int PARTS = 4, CARDS = 8;
struct Staging {
    uint8_t *out, *in;
    cudaEvent_t written[PARTS], read;
    int part;
    size_t used;
};
static Staging stagings[CARDS];
static std::mutex lock;

// Makes the card current, and its pinned memory at the first use.
static cudaError_t staging(int device, Staging **made) {
    if (device < 0 || device >= CARDS) return cudaErrorInvalidDevice;
    cudaError_t error = cudaSetDevice(device);
    if (error) return error;
    Staging *s = *made = &stagings[device];
    if (s->out) return cudaSuccess;
    Staging fresh = {};
    if ((error = cudaHostAlloc((void **)&fresh.out, (PARTS + 1) * PART, cudaHostAllocDefault))) return error;
    fresh.in = fresh.out + PARTS * PART;
    for (int i = 0; i < PARTS && !error; i++) error = cudaEventCreateWithFlags(&fresh.written[i], cudaEventDisableTiming);
    if (!error) error = cudaEventCreateWithFlags(&fresh.read, cudaEventDisableTiming);
    if (error) {
        cudaFreeHost(fresh.out);
        return error;
    }
    *s = fresh;
    return cudaSuccess;
}

extern "C" {

// Keeps this thread, and all that it starts from now on, on these CPUs. 1 if Linux refuses.
uint32_t shim_keep_to(const uint64_t *cpus, size_t count) {
    cpu_set_t set;
    CPU_ZERO(&set);
    for (size_t i = 0; i < count; i++)
        if (cpus[i] < CPU_SETSIZE) CPU_SET(cpus[i], &set);
    return sched_setaffinity(0, sizeof set, &set) != 0;
}

// Keeps all memory that the program uses, now or later, out of swap. 1 if Linux refuses.
uint32_t shim_lock_memory() { return mlockall(MCL_CURRENT | MCL_FUTURE | MCL_ONFAULT) != 0; }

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

// Returns as soon as the bytes are in pinned memory. The card copies them after what it was told before, and before what it
// is told later, so for the caller it is as if they were there already.
uint32_t shim_write(const Allocation *to, uint64_t at, const uint8_t *from, size_t len) {
    std::lock_guard<std::mutex> own(lock);
    Staging *s;
    cudaError_t error = staging(to->device, &s);
    for (size_t done = 0; !error && done < len;) {
        if (s->used == PART) {
            error = cudaEventRecord(s->written[s->part]);
            if (error) break;
            s->part = (s->part + 1) % PARTS;
            s->used = 0;
            // An event that was never recorded counts as done.
            error = cudaEventSynchronize(s->written[s->part]);
            if (error) break;
        }
        size_t take = std::min(len - done, PART - s->used);
        uint8_t *through = s->out + s->part * PART + s->used;
        memcpy(through, from + done, take);
        error = cudaMemcpyAsync((void *)(to->address + at + done), through, take, cudaMemcpyHostToDevice, 0);
        s->used = std::min(PART, (s->used + take + 63) / 64 * 64);
        done += take;
    }
    return error;
}

uint32_t shim_read(const Allocation *from, uint64_t at, uint8_t *to, size_t len) {
    std::lock_guard<std::mutex> own(lock);
    Staging *s;
    cudaError_t error = staging(from->device, &s);
    for (size_t done = 0; !error && done < len;) {
        size_t take = std::min(len - done, PART);
        error = cudaMemcpyAsync(s->in, (const void *)(from->address + at + done), take, cudaMemcpyDeviceToHost, 0);
        if (!error) error = cudaEventRecord(s->read);
        if (!error) error = cudaEventSynchronize(s->read);
        if (error) break;
        memcpy(to + done, s->in, take);
        done += take;
    }
    return error;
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
