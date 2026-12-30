// What LoRA adapters add to routed experts: each expert has its own A and B, in tables that have all of them in the order of their numbers. The
// uses are the ones that the other kernels for experts have, either `used` for each token, or in any order with a list of their tokens.
#include "formats.h"
#include "parts.h"

// The lists of the uses, and what is allowed in them. A use of an expert that isn't in one of the `room` slots is somebody else's.
struct Uses {
    const uint32_t *slots, *numbers, *tokens;
    uint32_t used, first, room, experts;
    __device__ __forceinline__ bool has(uint32_t use) const { return slots[use] < room && numbers[use] < experts; }
    __device__ __forceinline__ uint32_t token(uint32_t use) const { return used ? use / used : tokens[use]; }
};

// The products of A with what goes into a matrix, times the scales. `each` says that every use has its own x. A block has a use, or with
// a few uses one of its ranks, since a single block reads slowly.
__global__ void low_in(const float *a, const float *scales, Uses uses, const float *x, uint32_t x_rows, int each, float *low, int columns, int rank, int step) {
    __shared__ float share[16];
    const uint32_t use = uses.first + blockIdx.x;
    if (!uses.has(use)) return;
    const uint32_t row = each ? use : uses.token(use);
    if (row >= x_rows) return;
    a += (size_t)uses.numbers[use] * rank * columns;
    x += (size_t)row * columns;
    low += (size_t)use * step;
    a += (size_t)blockIdx.y * columns;
    for (int k = blockIdx.y; k < rank; k += gridDim.y, a += (size_t)gridDim.y * columns) {
        float sum = 0;
        for (int i = threadIdx.x; i < columns; i += blockDim.x) sum = fmaf(a[i], x[i], sum);
        sum = block_sum(sum, share);
        if (threadIdx.x == 0) low[k] = scales[k] * sum;
        // The next sum writes to `share` again.
        __syncthreads();
    }
}

__device__ __forceinline__ float lane_part(const float *b, const float *low, int rank, float sum) {
    for (int k = threadIdx.x % 32; k < rank; k += 32) sum = fmaf(b[k], low[k], sum);
    return sum;
}

// The kernels `inner` and `inner_square` of experts.cu with B times those products added before the gate's curve or the square. `low` has first
// those of the gate and then those of `up`. A block has 8 rows of a use.
template <typename Format, bool GATED>
__global__ void inner_low(const uint8_t *gates, const uint8_t *ups, const float *gate_b, const float *up_b, Uses uses, const float *x, uint32_t x_rows, const float *low,
                          float *out, int blocks, int rows, int gate_rank, int up_rank) {
    const uint32_t use = uses.first + blockIdx.y;
    const int row = blockIdx.x * 8 + threadIdx.x / 32;
    if (!uses.has(use) || uses.token(use) >= x_rows || row >= rows) return;
    const int columns = blocks * Format::len;
    const size_t at = ((size_t)uses.slots[use] * rows + row) * blocks * Format::size, own = (size_t)uses.numbers[use] * rows + row;
    const float *in = x + (size_t)uses.token(use) * columns;
    low += (size_t)use * (gate_rank + up_rank);
    float gate = 0, up = 0;
    for (int g = threadIdx.x % 32; g < columns / 8; g += 32) {
        float v[8], w[8];
        if (GATED) Format::unpack(gates + at, blocks, g, v);
        Format::unpack(ups + at, blocks, g, w);
        for (int i = 0; i < 8; i++) {
            if (GATED) gate = fmaf(v[i], in[8 * g + i], gate);
            up = fmaf(w[i], in[8 * g + i], up);
        }
    }
    if (GATED) gate = warp_sum(lane_part(gate_b + own * gate_rank, low, gate_rank, gate));
    up = warp_sum(lane_part(up_b + own * up_rank, low + gate_rank, up_rank, up));
    if (threadIdx.x % 32 == 0) out[(size_t)use * rows + row] = GATED ? gate / (1.0f + expf(-gate)) * up : clamp_squared(up);
}

// Adds B times the products to the results, either of each use, or of each token with the shares of its uses. A block has one result, or 256 numbers
// of it if there are only a few.
__global__ void outer_low(const float *b, Uses uses, const float *shares, const float *low, float *out, int rows, int rank, uint32_t per, uint32_t end) {
    const uint32_t to = uses.first + blockIdx.x;
    out += (size_t)to * rows;
    for (int row = blockIdx.y * blockDim.x + threadIdx.x; row < rows; row += gridDim.y * blockDim.x) {
        float all = 0;
        for (uint32_t u = 0; u < per; u++) {
            const uint32_t use = to * per + u;
            if (use >= end || !uses.has(use)) continue;
            const float *own = b + ((size_t)uses.numbers[use] * rows + row) * rank, *mine = low + (size_t)use * rank;
            float sum = 0;
            for (int k = 0; k < rank; k++) sum = fmaf(own[k], mine[k], sum);
            all = shares ? fmaf(shares[use], sum, all) : all + sum;
        }
        out[row] += all;
    }
}

// A grid has at most 65535 blocks in the second direction.
#define MOST_USES 32768u
#define FEW_USES 64u

extern "C" {

uint32_t shim_low_in(const Allocation *table, uint64_t a, uint64_t scales, uint32_t rank, uint32_t columns, uint32_t experts, const Allocation *slots,
                     const Allocation *numbers, const Allocation *tokens, uint32_t used, uint32_t first, uint32_t end, uint32_t room, const Allocation *x,
                     uint32_t x_rows, uint32_t each, const Allocation *low, uint32_t step, uint32_t offset) {
    START(table)
    Uses uses = {U(slots), U(numbers), U(tokens), used, first, room, experts};
    if (first < end && rank) low_in<<<dim3(end - first, end - first <= FEW_USES ? rank : 1), 256>>>(F(table) + a, F(table) + scales, uses, F(x), x_rows, each, F(low) + offset, columns, rank, step);
    return cudaGetLastError();
}

uint32_t shim_inner_low(const Allocation *weights, const Packed *gates, const Packed *ups, uint32_t gated, uint32_t room, const Allocation *table, uint64_t gate_b,
                        uint64_t up_b, uint32_t gate_rank, uint32_t up_rank, uint32_t experts, const Allocation *slots, const Allocation *numbers,
                        const Allocation *tokens, uint32_t used, uint32_t first, uint32_t end, const Allocation *x, uint32_t x_rows, const Allocation *low,
                        const Allocation *out) {
    REFUSE_IF(gates->format != ups->format || gates->block_len != ups->block_len || gates->block_size != ups->block_size || gates->blocks != ups->blocks || gates->rows != ups->rows)
    START(weights)
    for (; first < end; first += min(MOST_USES, end - first)) {
        Uses uses = {U(slots), U(numbers), U(tokens), used, first, room, experts};
        dim3 grid((ups->rows + 7) / 8, min(MOST_USES, end - first));
#define ONE(Format, GATED) inner_low<Format, GATED><<<grid, 256>>>(place<uint8_t>(weights, gates->at), place<uint8_t>(weights, ups->at), F(table) + gate_b, F(table) + up_b, uses, F(x), x_rows, F(low), F(out), ups->blocks, ups->rows, gate_rank, up_rank)
#define RUN(Format) ((gated ? ONE(Format, true) : ONE(Format, false)), cudaGetLastError())
        uint32_t error = [&]() -> uint32_t { FOR_FORMAT(ups->format, ups->block_len, ups->block_size, RUN) }();
#undef RUN
#undef ONE
        if (error) return error;
    }
    return cudaGetLastError();
}

// `per` uses for each of the results from `first` to `last`. With 1 the results are those of the uses.
uint32_t shim_outer_low(const Allocation *table, uint64_t b, uint32_t rank, uint32_t rows, uint32_t experts, const Allocation *slots, const Allocation *numbers,
                        uint32_t room, uint32_t per, uint32_t first, uint32_t last, uint32_t end, const Allocation *shares, uint32_t shared, const Allocation *low,
                        const Allocation *out) {
    START(table)
    Uses uses = {U(slots), U(numbers), nullptr, per, first, room, experts};
    if (first < last && rank) outer_low<<<dim3(last - first, last - first <= FEW_USES ? (rows + 255) / 256 : 1), 256>>>(F(table) + b, uses, shared ? F(shares) : nullptr, F(low), F(out), rows, rank, per, end);
    return cudaGetLastError();
}

}
