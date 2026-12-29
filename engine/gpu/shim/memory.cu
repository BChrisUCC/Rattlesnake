// The CUDA shim. engine/gpu checks every size and address before it calls. The only logic here is how
// copies go through pinned memory.
// Each function returns 0 or CUDA's error number.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <map>
#include <mutex>
#include <nvtx3/nvToolsExt.h>
#include <sched.h>
#include <signal.h>
#include <sys/mman.h>
#include <type_traits>
#include <unistd.h>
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
static bool is_pinned(const uint8_t *from, size_t len) {
    std::lock_guard<std::mutex> own(pinned_lock);
    for (const Range &range : pinned) {
        uintptr_t p = (uintptr_t)from, base = (uintptr_t)range.from;
        if (p >= base && (size_t)(p - base) <= range.len && len <= range.len - (size_t)(p - base)) return true;
    }
    return false;
}

// Puts 64 rows of 16 blocks of a turned MXFP4 matrix where they are in rows: a block's scale and then its 16 bytes. A turned matrix has for
// each block of a row, all rows' scales and then 32 columns, with the weights of 32 rows in 16 bytes.
__global__ void turn_back(const uint8_t *from, uint8_t *to, uint64_t rows, uint64_t groups) {
    __shared__ uint32_t codes[512][8], scales[16][16];
    uint32_t tid = threadIdx.x, first = blockIdx.y * 64, group = blockIdx.x * 16;
    scales[tid / 16][tid % 16] = ((const uint32_t *)(from + (group + tid / 16) * rows * 17 + first))[tid % 16];
    for (uint32_t i = tid; i < 512 * 8; i += 256) {
        uint32_t column = i / 8;
        const uint8_t *own = from + (group + column / 32) * rows * 17 + rows + column % 32 * (rows / 2) + first / 2;
        codes[column][i % 8] = ((const uint32_t *)own)[i % 8];
    }
    __syncthreads();
    for (uint32_t i = tid; i < 64 * 68; i += 256) {
        uint32_t row = i / 68, word = 0;
        #pragma unroll
        for (uint32_t b = 0; b < 4; b++) {
            uint32_t place = i % 68 * 4 + b, block = place / 17, at = place % 17, byte;
            if (at == 0) {
                byte = ((const uint8_t *)scales[block])[row];
            } else {
                // The low half is column `at - 1` of the block, and the high half the one 16 further.
                uint32_t half = row / 32 * 16 + row % 16, shift = row % 32 / 16 * 4;
                uint32_t low = ((const uint8_t *)codes[block * 32 + at - 1])[half] >> shift & 15;
                uint32_t high = ((const uint8_t *)codes[block * 32 + at + 15])[half] >> shift & 15;
                byte = low | high << 4;
            }
            word |= byte << (8 * b);
        }
        ((uint32_t *)(to + (first + row) * groups * 17 + group * 17))[i % 68] = word;
    }
}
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

// Memory that is handed from one buffer to another while the program runs. A card's stock are pieces of PIECE bytes, taken once at the
// start. A reserved buffer has all its addresses from the start, and pieces lie behind some of them. A kernel that reads an address
// without a piece fails with an error, and later calls to that card fail too, but no other memory is touched.
static constexpr uint64_t PIECE = 2 << 20;
struct Reserved {
    uint64_t len;
    std::vector<CUmemGenericAllocationHandle> pieces; // 0 where none is
};
// The driver's calls for this. They are looked up when the program runs, so that it also starts on a computer without a card.
struct Driver {
    decltype(&cuMemGetAllocationGranularity) granularity;
    decltype(&cuMemCreate) create;
    decltype(&cuMemAddressReserve) reserve;
    decltype(&cuMemAddressFree) free;
    decltype(&cuMemMap) map;
    decltype(&cuMemUnmap) unmap;
    decltype(&cuMemSetAccess) access;
    bool whole;
};
static const Driver &driver() {
    static const Driver found = [] {
        Driver d = {};
        d.whole = true;
        auto find = [&](const char *name, auto &call) {
            void *address = nullptr;
            cudaDriverEntryPointQueryResult result;
            cudaError_t error = cudaGetDriverEntryPoint(name, &address, cudaEnableDefault, &result);
            d.whole = d.whole && !error && result == cudaDriverEntryPointSuccess && address;
            call = (std::decay_t<decltype(call)>)address;
        };
        find("cuMemGetAllocationGranularity", d.granularity);
        find("cuMemCreate", d.create);
        find("cuMemAddressReserve", d.reserve);
        find("cuMemAddressFree", d.free);
        find("cuMemMap", d.map);
        find("cuMemUnmap", d.unmap);
        find("cuMemSetAccess", d.access);
        return d;
    }();
    return found;
}
struct Stock {
    std::vector<CUmemGenericAllocationHandle> spare;
    std::map<uint64_t, Reserved> buffers; // by their address
};
static Stock stocks[CARDS];
static std::mutex stock_locks[CARDS];

// Takes away the pieces from `first` on, before `end`. The card has to be idle.
static uint32_t take_away(Stock &stock, uint64_t address, Reserved &it, size_t first, size_t end) {
    uint32_t error = 0;
    for (size_t i = first; i < end; i++) {
        if (!it.pieces[i]) continue;
        uint32_t other = driver().unmap(address + i * PIECE, PIECE);
        if (other) { error = other; continue; }
        stock.spare.push_back(it.pieces[i]);
        it.pieces[i] = 0;
    }
    return error;
}

extern "C" {

// Adds pieces of together at most `len` bytes to a card's stock, and says how many it has to spare now.
uint32_t shim_stock(int32_t device, uint64_t len, uint64_t *spare) {
    if (device < 0 || device >= CARDS) return cudaErrorInvalidDevice;
    cudaError_t failed = cudaSetDevice(device);
    if (failed) return failed;
    if (len >= PIECE && !driver().whole) return cudaErrorNotSupported;
    std::lock_guard<std::mutex> own(stock_locks[device]);
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location = {CU_MEM_LOCATION_TYPE_DEVICE, {device}};
    uint32_t error = 0;
    if (len >= PIECE) {
        size_t least;
        error = driver().granularity(&least, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
        if (!error && PIECE % least) error = cudaErrorNotSupported;
    }
    for (uint64_t done = 0; !error && done + PIECE <= len; done += PIECE) {
        CUmemGenericAllocationHandle piece;
        error = driver().create(&piece, PIECE, &prop, 0);
        if (!error) stocks[device].spare.push_back(piece);
    }
    *spare = stocks[device].spare.size();
    return error;
}

// Addresses for `len` bytes, with nothing behind them yet.
uint32_t shim_reserve(int32_t device, uint64_t len, Allocation *made) {
    if (device < 0 || device >= CARDS) return cudaErrorInvalidDevice;
    cudaError_t failed = cudaSetDevice(device);
    if (failed) return failed;
    if (!driver().whole) return cudaErrorNotSupported;
    if (!len || len > UINT64_MAX - PIECE) return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> own(stock_locks[device]);
    size_t count = (len + PIECE - 1) / PIECE;
    CUdeviceptr address;
    uint32_t error = driver().reserve(&address, count * PIECE, PIECE, 0, 0);
    if (error) return error;
    stocks[device].buffers[address] = {count * PIECE, std::vector<CUmemGenericAllocationHandle>(count, 0)};
    *made = {(uint64_t)address, len, device};
    return 0;
}

// Puts pieces from the stock behind these bytes of a reserved buffer, where none are. If the stock has too few, `enough` is 0 and nothing changes.
uint32_t shim_back(const Allocation *it, uint64_t at, uint64_t len, uint32_t *enough) {
    *enough = 0;
    cudaError_t failed = cudaSetDevice(it->device);
    if (failed) return failed;
    std::lock_guard<std::mutex> own(stock_locks[(unsigned)it->device % CARDS]);
    Stock &stock = stocks[(unsigned)it->device % CARDS];
    auto found = stock.buffers.find(it->address);
    if (found == stock.buffers.end()) return cudaErrorInvalidValue;
    Reserved &own_pieces = found->second;
    size_t first = at / PIECE, end = len ? (at + len + PIECE - 1) / PIECE : first, needs = 0;
    for (size_t i = first; i < end; i++) needs += !own_pieces.pieces[i];
    if (needs > stock.spare.size()) return 0;
    CUmemAccessDesc access = {{CU_MEM_LOCATION_TYPE_DEVICE, {it->device}}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
    for (size_t i = first; i < end; i++) {
        if (own_pieces.pieces[i]) continue;
        CUmemGenericAllocationHandle piece = stock.spare.back();
        uint32_t error = driver().map(it->address + i * PIECE, PIECE, 0, piece, 0);
        if (error) return error;
        stock.spare.pop_back();
        own_pieces.pieces[i] = piece;
        if ((error = driver().access(it->address + i * PIECE, PIECE, &access, 1))) return error;
    }
    *enough = 1;
    return 0;
}

// Gives the pieces that lie wholly in these bytes back to the stock, after all that the card was told before. What was in them is lost.
uint32_t shim_unback(const Allocation *it, uint64_t at, uint64_t len) {
    cudaError_t failed = cudaSetDevice(it->device);
    if (!failed) failed = cudaDeviceSynchronize();
    if (failed) return failed;
    std::lock_guard<std::mutex> own(stock_locks[(unsigned)it->device % CARDS]);
    Stock &stock = stocks[(unsigned)it->device % CARDS];
    auto found = stock.buffers.find(it->address);
    if (found == stock.buffers.end()) return cudaErrorInvalidValue;
    // The last piece may go past the buffer's end, where nothing is.
    uint64_t until = at + len == it->len ? found->second.len : at + len;
    size_t first = (at + PIECE - 1) / PIECE, end = until / PIECE;
    return first < end ? take_away(stock, it->address, found->second, first, end) : 0;
}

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

// How often Linux or the user asked the program to end. The second time, it ends at once.
static volatile sig_atomic_t ends_asked = 0;

static void on_end(int) {
    if (ends_asked) _exit(130);
    ends_asked = 1;
}

// From now on, SIGTERM and Ctrl+C are only noted. 1 if Linux refuses.
uint32_t shim_watch_end() {
    struct sigaction action = {};
    action.sa_handler = on_end;
    sigemptyset(&action.sa_mask);
    action.sa_flags = SA_RESTART;
    return sigaction(SIGTERM, &action, nullptr) != 0 || sigaction(SIGINT, &action, nullptr) != 0;
}

uint32_t shim_end_asked() { return ends_asked != 0; }

// The cards as a plan shall see them that is made while a model is still on them: `FREE:ALL:CAPABILITY,...` in RATTLESNAKE_PLAN_CARDS, in the order of
// their numbers. The driver isn't asked then. Gives how many there are, or -1 without this.
static int32_t planned_cards(int32_t device, uint64_t *values) {
    const char *own = getenv("RATTLESNAKE_PLAN_CARDS");
    if (!own) return -1;
    int32_t count = 0;
    unsigned long long card[3];
    for (int size = 0; sscanf(own, "%llu:%llu:%llu%n", &card[0], &card[1], &card[2], &size) == 3; own += size + (own[size] == ',')) {
        if (count == device) for (int i = 0; i < 3; i++) values[i] = card[i];
        count++;
    }
    return count;
}

uint32_t shim_count(int32_t *count) {
    if ((*count = planned_cards(-1, nullptr)) >= 0) return 0;
    return cudaGetDeviceCount(count);
}

// Free bytes, all bytes, and the compute capability as 60 or 86.
uint32_t shim_describe(int32_t device, uint64_t *values, size_t) {
    if (planned_cards(device, values) > device) return 0;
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
    if (error) return error;
    {
        std::lock_guard<std::mutex> own(stock_locks[(unsigned)it->device % CARDS]);
        Stock &stock = stocks[(unsigned)it->device % CARDS];
        auto found = stock.buffers.find(it->address);
        if (found != stock.buffers.end()) {
            if ((error = cudaDeviceSynchronize())) return error;
            uint32_t failed = take_away(stock, it->address, found->second, 0, found->second.pieces.size());
            if (!failed) failed = driver().free(it->address, found->second.len);
            stock.buffers.erase(found);
            return failed;
        }
    }
    return cudaFree((void *)it->address);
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
    cudaError_t error = cudaHostRegister((void *)from, len, cudaHostRegisterPortable);
    if (!error) {
        std::lock_guard<std::mutex> own(pinned_lock);
        pinned.push_back({from, len});
    }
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
    if (!is_pinned(from, len)) return shim_write(to, at, from, len);
    std::lock_guard<std::mutex> own(lock_of(to->device));
    Ahead *a;
    cudaError_t error = ahead(to->device, &a);
    return error ? error : cudaMemcpyAsync((void *)(to->address + at), from, len, cudaMemcpyHostToDevice, a->stream);
}

// For a turned matrix (engine/compute/src/turned.rt): room on each card where it arrives, before a kernel puts it into its slot in rows.
// One for the copies in order with the kernels, and one for those ahead, since each has its own stream.
struct Turning {
    uint8_t *room;
    uint64_t len;
};
static Turning turnings[CARDS][2];
static std::mutex turning_locks[CARDS];

// Copies an MXFP4 matrix that lies column by column, and puts it at `at` in rows. With `ahead`, as `shim_write_ahead` does.
uint32_t shim_write_turned(const Allocation *to, uint64_t at, const uint8_t *from, size_t len, uint64_t rows, uint64_t groups, uint32_t ahead_too) {
    int device = to->device;
    if (device < 0 || device >= CARDS || !len || rows > 1 << 20 || groups > 1 << 20 || rows % 64 || groups % 16 || rows * groups * 17 != len || at % 4) return cudaErrorInvalidValue;
    bool aside = ahead_too && is_pinned(from, len);
    std::lock_guard<std::mutex> turning(turning_locks[device]);
    cudaError_t error = cudaSetDevice(device);
    Turning &own = turnings[device][aside];
    if (!error && own.len < len) {
        // Nothing may still use the smaller one.
        if (own.room) {
            error = cudaDeviceSynchronize();
            if (!error) error = cudaFree(own.room);
        }
        if (!error) own = {};
        void *made = nullptr;
        if (!error) error = cudaMalloc(&made, len);
        if (!error) own = {(uint8_t *)made, len};
    }
    if (error) return error;
    cudaStream_t stream = nullptr;
    if (!aside) {
        Allocation room = {(uint64_t)own.room, own.len, device};
        if (uint32_t failed = shim_write(&room, 0, from, len)) return failed;
    }
    std::lock_guard<std::mutex> lock(lock_of(device));
    if (aside) {
        Ahead *a;
        if ((error = ahead(device, &a))) return error;
        stream = a->stream;
        if ((error = cudaMemcpyAsync(own.room, from, len, cudaMemcpyHostToDevice, stream))) return error;
    }
    turn_back<<<dim3(groups / 16, rows / 64), 256, 0, stream>>>(own.room, (uint8_t *)(to->address + at), rows, groups);
    return cudaGetLastError();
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

// Marks in a recording by nsys (tools/timeline.sh) what the processor does. Without a recording, they do nothing.
uint32_t shim_span_begin(const uint8_t *name, size_t len) {
    char text[64];
    if (len >= sizeof text) len = sizeof text - 1;
    memcpy(text, name, len);
    text[len] = 0;
    nvtxRangePushA(text);
    return 0;
}
uint32_t shim_span_end() {
    nvtxRangePop();
    return 0;
}

// Waits until a card has done all that it was told.
uint32_t shim_wait(int32_t device) {
    cudaError_t error = cudaSetDevice(device);
    return error ? error : cudaDeviceSynchronize();
}

}
