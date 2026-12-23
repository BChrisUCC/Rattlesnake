// The CUDA shim. engine/gpu checks every size and address before it calls. The only logic here is how
// copies go through pinned memory.
// Each function returns 0 or CUDA's error number.
#include <algorithm>
#include <cstring>
#include <mutex>
#include <sched.h>
#include <sys/mman.h>
#include <vector>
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
// One for each card, so that a thread that waits for one card doesn't hold up another. A device number out of range shares one.
static std::mutex locks[CARDS];
static std::mutex &lock_of(int device) { return locks[(unsigned)device % CARDS]; }

// Memory of the computer that the cards may read on their own, and for each card a stream that copies while kernels run. The
// slots that it writes to have two halves: a half is written again only after the kernels that read it.
struct Range {
    const uint8_t *from;
    size_t len;
};
static std::vector<Range> pinned;
static std::mutex pinned_lock;
struct Ahead {
    cudaStream_t stream;
    cudaEvent_t ready[2], used[2];
};
static Ahead aheads[CARDS];

static cudaError_t ahead(int device, Ahead **made) {
    if (device < 0 || device >= CARDS) return cudaErrorInvalidDevice;
    cudaError_t error = cudaSetDevice(device);
    if (error) return error;
    Ahead *a = *made = &aheads[device];
    if (a->stream) return cudaSuccess;
    Ahead fresh = {};
    for (int half = 0; half < 2; half++) {
        if ((error = cudaEventCreateWithFlags(&fresh.ready[half], cudaEventDisableTiming))) return error;
        if ((error = cudaEventCreateWithFlags(&fresh.used[half], cudaEventDisableTiming))) return error;
    }
    // Without this flag, it would wait for the kernels.
    if ((error = cudaStreamCreateWithFlags(&fresh.stream, cudaStreamNonBlocking))) return error;
    *a = fresh;
    return cudaSuccess;
}

// For copies to the computer while kernels run: a stream of its own, and pinned memory with PLACES places.
static constexpr size_t PLACE = 1 << 20;
static constexpr uint32_t PLACES = 8;
struct Early {
    cudaStream_t stream;
    uint8_t *in;
    cudaEvent_t made, read[PLACES];
    size_t len[PLACES];
};
static Early earlies[CARDS];

static cudaError_t early(int device, Early **made) {
    if (device < 0 || device >= CARDS) return cudaErrorInvalidDevice;
    cudaError_t error = cudaSetDevice(device);
    if (error) return error;
    Early *e = *made = &earlies[device];
    if (e->stream) return cudaSuccess;
    Early fresh = {};
    if ((error = cudaHostAlloc((void **)&fresh.in, PLACES * PLACE, cudaHostAllocDefault))) return error;
    error = cudaEventCreateWithFlags(&fresh.made, cudaEventDisableTiming);
    for (uint32_t i = 0; i < PLACES && !error; i++) error = cudaEventCreateWithFlags(&fresh.read[i], cudaEventDisableTiming);
    // Without this flag, it would wait for the kernels.
    if (!error) error = cudaStreamCreateWithFlags(&fresh.stream, cudaStreamNonBlocking);
    if (error) {
        cudaFreeHost(fresh.in);
        return error;
    }
    *e = fresh;
    return cudaSuccess;
}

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
    std::lock_guard<std::mutex> own(lock_of(to->device));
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

// Lets all cards read this memory on their own. It has to stay as it is until `shim_unpin`.
uint32_t shim_pin(const uint8_t *from, size_t len) {
    std::lock_guard<std::mutex> own(pinned_lock);
    cudaError_t error = cudaHostRegister((void *)from, len, cudaHostRegisterPortable);
    if (!error) pinned.push_back({from, len});
    return error;
}

// Waits for all copies before.
uint32_t shim_unpin(const uint8_t *from, size_t len) {
    cudaError_t error = cudaSuccess;
    for (int device = 0; device < CARDS; device++) {
        std::lock_guard<std::mutex> own(locks[device]);
        if (!aheads[device].stream) continue;
        cudaError_t other = cudaStreamSynchronize(aheads[device].stream);
        if (other) error = other;
    }
    std::lock_guard<std::mutex> own(pinned_lock);
    for (size_t i = 0; i < pinned.size(); i++)
        if (pinned[i].from == from && pinned[i].len == len) {
            pinned.erase(pinned.begin() + i);
            cudaError_t other = cudaHostUnregister((void *)from);
            return other ? other : error;
        }
    return cudaErrorInvalidValue;
}

// The copies to a half that follow wait until the kernels before the last `shim_half_used` are done with it.
uint32_t shim_half_begin(int32_t device, uint32_t half) {
    std::lock_guard<std::mutex> own(lock_of(device));
    if (half > 1) return cudaErrorInvalidValue;
    Ahead *a;
    cudaError_t error = ahead(device, &a);
    return error ? error : cudaStreamWaitEvent(a->stream, a->used[half], 0);
}

// Copies while kernels run. Memory that isn't pinned goes the usual way instead, in order with the kernels.
uint32_t shim_write_ahead(const Allocation *to, uint64_t at, const uint8_t *from, size_t len) {
    bool found = false;
    {
        std::lock_guard<std::mutex> own(pinned_lock);
        for (const Range &range : pinned) {
            uintptr_t p = (uintptr_t)from, base = (uintptr_t)range.from;
            found |= p >= base && (size_t)(p - base) <= range.len && len <= range.len - (size_t)(p - base);
        }
    }
    if (!found) return shim_write(to, at, from, len);
    std::lock_guard<std::mutex> own(lock_of(to->device));
    Ahead *a;
    cudaError_t error = ahead(to->device, &a);
    return error ? error : cudaMemcpyAsync((void *)(to->address + at), from, len, cudaMemcpyHostToDevice, a->stream);
}

// All copies to a half were started.
uint32_t shim_half_written(int32_t device, uint32_t half) {
    std::lock_guard<std::mutex> own(lock_of(device));
    if (half > 1) return cudaErrorInvalidValue;
    Ahead *a;
    cudaError_t error = ahead(device, &a);
    return error ? error : cudaEventRecord(a->ready[half], a->stream);
}

// The kernels that follow wait for the copies before the last `shim_half_written`.
uint32_t shim_half_ready(int32_t device, uint32_t half) {
    std::lock_guard<std::mutex> own(lock_of(device));
    if (half > 1) return cudaErrorInvalidValue;
    Ahead *a;
    cudaError_t error = ahead(device, &a);
    return error ? error : cudaStreamWaitEvent(nullptr, a->ready[half], 0);
}

uint32_t shim_half_used(int32_t device, uint32_t half) {
    std::lock_guard<std::mutex> own(lock_of(device));
    if (half > 1) return cudaErrorInvalidValue;
    Ahead *a;
    cudaError_t error = ahead(device, &a);
    return error ? error : cudaEventRecord(a->used[half], nullptr);
}

uint32_t shim_read(const Allocation *from, uint64_t at, uint8_t *to, size_t len) {
    std::lock_guard<std::mutex> own(lock_of(from->device));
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

// The copies of `shim_early_copy` that follow wait for all that the card was told before, and kernels started later don't wait for them.
uint32_t shim_early_begin(int32_t device) {
    std::lock_guard<std::mutex> own(lock_of(device));
    Early *e;
    cudaError_t error = early(device, &e);
    if (!error) error = cudaEventRecord(e->made, nullptr);
    return error ? error : cudaStreamWaitEvent(e->stream, e->made, 0);
}

// Starts a copy to a place in pinned memory. The caller sees to it that no kernel writes to those bytes before `shim_early_end`.
uint32_t shim_early_copy(const Allocation *from, uint64_t at, uint64_t len, uint32_t place) {
    std::lock_guard<std::mutex> own(lock_of(from->device));
    if (place >= PLACES || !len || len > PLACE) return cudaErrorInvalidValue;
    Early *e;
    cudaError_t error = early(from->device, &e);
    if (error) return error;
    e->len[place] = 0;
    error = cudaMemcpyAsync(e->in + place * PLACE, (const void *)(from->address + at), len, cudaMemcpyDeviceToHost, e->stream);
    if (!error) error = cudaEventRecord(e->read[place], e->stream);
    if (!error) e->len[place] = len;
    return error;
}

// Waits for the copy to this place, and so for the copies started before it. It has to have been this long.
static uint32_t early_end(int32_t device, uint32_t place, void *to, size_t len) {
    std::lock_guard<std::mutex> own(lock_of(device));
    if (place >= PLACES) return cudaErrorInvalidValue;
    Early *e;
    cudaError_t error = early(device, &e);
    if (error) return error;
    if (e->len[place] != len) return cudaErrorInvalidValue;
    if ((error = cudaEventSynchronize(e->read[place]))) return error;
    memcpy(to, e->in + place * PLACE, len);
    e->len[place] = 0; // each copy is read once, so a second read is an error and not old bytes
    return 0;
}
uint32_t shim_early_end(int32_t device, uint32_t place, uint8_t *to, size_t len) { return early_end(device, place, to, len); }
uint32_t shim_early_floats(int32_t device, uint32_t place, float *to, size_t len) { return early_end(device, place, to, len * 4); }

uint32_t shim_copy(const Allocation *to, const Allocation *from) {
    if (to->device != from->device || to->len != from->len) return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> own(lock_of(to->device));
    cudaError_t error = cudaSetDevice(to->device);
    if (error) return error;
    return cudaMemcpyAsync((void *)to->address, (const void *)from->address, to->len, cudaMemcpyDeviceToDevice, 0);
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
