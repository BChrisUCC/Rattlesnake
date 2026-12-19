#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

struct Allocation {
    uint64_t address;
    uint64_t len;
    int32_t device;
};

// A packed matrix in an allocation. A row has `blocks` blocks of `block_len` weights and `block_size` bytes.
struct Packed {
    uint64_t at;
    uint64_t blocks;
    uint64_t block_len;
    uint64_t block_size;
    uint64_t rows;
    uint32_t format;
};

template <typename T> T *place(const Allocation *it, uint64_t bytes) { return (T *)(it->address + bytes); }
