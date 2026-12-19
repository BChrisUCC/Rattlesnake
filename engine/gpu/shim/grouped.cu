// The experts for many tokens at once. The uses of experts are sorted by expert, and a tile is up to 64 uses of one expert, so that
// each block unpacks its weights once for all of them. See tiles.h.
#include "tiles.h"
#include "parts.h"

struct Tile {
    uint32_t slot, first, count;
};

// One row group of one tile. With a gate, the same block also takes the gate's rows, so that it loads the inputs once for both.
template <typename Format, int VECTORS, bool GATED>
__global__ void grouped_inner(const uint8_t *gates, const uint8_t *ups, const Tile *tiles, const uint32_t *tokens, const float *x, float *out,
                              int blocks, int rows, uint32_t room, uint32_t n, uint32_t uses) {
    __shared__ __align__(16) Strip<VECTORS> strip;
    const Tile tile = tiles[blockIdx.y];
    if (tile.slot >= room || tile.count > VECTORS || tile.first > uses || tile.count > uses - tile.first) return;
    const int columns = blocks * Format::len, first_row = blockIdx.x * TILE_ROWS;
    const size_t at = (size_t)tile.slot * rows * blocks * Format::size;
    auto which = [=](int i) { return (uint32_t)i < tile.count && tokens[tile.first + i] < n ? (int)tokens[tile.first + i] : -1; };
    float up[16] = {}, gate[16] = {};
    for (int start = 0; start < columns; start += STRIP) {
        load_vectors(strip, x, columns, start, which);
        load_rows<Format>(strip, ups + at, blocks, rows, first_row, start);
        __syncthreads();
        add_strip(strip, up);
        __syncthreads();
        if (GATED) {
            load_rows<Format>(strip, gates + at, blocks, rows, first_row, start);
            __syncthreads();
            add_strip(strip, gate);
            __syncthreads();
        }
    }
    for (int r = 0; r < 4; r++) for (int i = 0; i < 4; i++) {
        int row = first_row + threadIdx.x % 16 * 4 + r;
        uint32_t use = threadIdx.x / 16 * 4 + i;
        float u = up[4 * r + i], g = gate[4 * r + i];
        if (row < rows && use < tile.count) out[(size_t)(tile.first + use) * rows + row] = GATED ? g / (1.0f + expf(-g)) * u : clamp_squared(u);
    }
}

// From the inner values of each use to its result.
template <typename Format, int VECTORS>
__global__ void grouped_outer(const uint8_t *downs, const Tile *tiles, const float *x, float *out, int blocks, int rows, uint32_t room, uint32_t uses) {
    __shared__ __align__(16) Strip<VECTORS> strip;
    const Tile tile = tiles[blockIdx.y];
    if (tile.slot >= room || tile.count > VECTORS || tile.first > uses || tile.count > uses - tile.first) return;
    const int columns = blocks * Format::len, first_row = blockIdx.x * TILE_ROWS;
    const size_t at = (size_t)tile.slot * rows * blocks * Format::size;
    float sums[16] = {};
    for (int start = 0; start < columns; start += STRIP) {
        load_vectors(strip, x, columns, start, [=](int i) { return (uint32_t)i < tile.count ? (int)(tile.first + i) : -1; });
        load_rows<Format>(strip, downs + at, blocks, rows, first_row, start);
        __syncthreads();
        add_strip(strip, sums);
        __syncthreads();
    }
    for (int r = 0; r < 4; r++) for (int i = 0; i < 4; i++) {
        int row = first_row + threadIdx.x % 16 * 4 + r;
        uint32_t use = threadIdx.x / 16 * 4 + i;
        if (row < rows && use < tile.count) out[(size_t)(tile.first + use) * rows + row] = sums[4 * r + i];
    }
}

// Each token's results with their shares, in the order of its choice. A place past all uses is left out.
__global__ void combine(const float *results, const uint32_t *places, const float *shares, float *out, int wide, int used, uint32_t uses, int adds) {
    const size_t token = blockIdx.x;
    for (int i = threadIdx.x; i < wide; i += blockDim.x) {
        float sum = 0;
        for (int u = 0; u < used; u++) {
            uint32_t place = places[token * used + u];
            if (place < uses) sum = fmaf(results[(size_t)place * wide + i], shares[token * used + u], sum);
        }
        out[token * wide + i] = adds ? out[token * wide + i] + sum : sum;
    }
}

// The tiles come in four runs: so many for up to 64 uses each, then for up to 32, 16 and 8.
struct Runs {
    const Tile *tiles;
    uint32_t many[4];
};

template <typename Format, int VECTORS>
static void start_inner(const uint8_t *gates, const uint8_t *ups, const Runs &runs, int run, const uint32_t *tokens, const float *x, float *out,
                        const Packed *it, uint32_t room, uint32_t n, uint32_t uses) {
    const Tile *tiles = runs.tiles;
    for (int before = 0; before < run; before++) tiles += runs.many[before];
    if (!runs.many[run]) return;
    dim3 grid((it->rows + TILE_ROWS - 1) / TILE_ROWS, runs.many[run]);
    if (gates) grouped_inner<Format, VECTORS, true><<<grid, 4 * VECTORS>>>(gates, ups, tiles, tokens, x, out, it->blocks, it->rows, room, n, uses);
    else grouped_inner<Format, VECTORS, false><<<grid, 4 * VECTORS>>>(gates, ups, tiles, tokens, x, out, it->blocks, it->rows, room, n, uses);
}

template <typename Format, int VECTORS>
static void start_outer(const uint8_t *downs, const Runs &runs, int run, const float *x, float *out, const Packed *it, uint32_t room, uint32_t uses) {
    const Tile *tiles = runs.tiles;
    for (int before = 0; before < run; before++) tiles += runs.many[before];
    if (!runs.many[run]) return;
    dim3 grid((it->rows + TILE_ROWS - 1) / TILE_ROWS, runs.many[run]);
    grouped_outer<Format, VECTORS><<<grid, 4 * VECTORS>>>(downs, tiles, x, out, it->blocks, it->rows, room, uses);
}

static uint32_t inner(const Allocation *weights, const uint8_t *gates, const Packed *ups, uint32_t room, const Runs &runs, const Allocation *tokens,
                      const Allocation *x, const Allocation *out, uint32_t n, uint32_t uses) {
    REFUSE_IF(!ups->blocks || ups->blocks * ups->block_len % STRIP)
    const uint8_t *up = place<uint8_t>(weights, ups->at);
#define ONE(Format, V, run) start_inner<Format, V>(gates, up, runs, run, U(tokens), F(x), F(out), ups, room, n, uses)
#define RUN(Format) (ONE(Format, 64, 0), ONE(Format, 32, 1), ONE(Format, 16, 2), ONE(Format, 8, 3), cudaGetLastError())
    FOR_FORMAT(ups->format, ups->block_len, ups->block_size, RUN)
#undef RUN
#undef ONE
}

extern "C" {

uint32_t shim_grouped_inner(const Allocation *weights, const Packed *gates, const Packed *ups, uint32_t room, const Allocation *tiles, uint32_t first,
                            uint32_t n64, uint32_t n32, uint32_t n16, uint32_t n8, const Allocation *tokens, const Allocation *x, const Allocation *out,
                            uint32_t n, uint32_t uses) {
    REFUSE_IF(gates->format != ups->format || gates->block_len != ups->block_len || gates->block_size != ups->block_size)
    START(weights)
    return inner(weights, place<uint8_t>(weights, gates->at), ups, room, {(const Tile *)tiles->address + first, {n64, n32, n16, n8}}, tokens, x, out, n, uses);
}

uint32_t shim_grouped_square(const Allocation *weights, const Packed *ups, uint32_t room, const Allocation *tiles, uint32_t first, uint32_t n64,
                             uint32_t n32, uint32_t n16, uint32_t n8, const Allocation *tokens, const Allocation *x, const Allocation *out, uint32_t n,
                             uint32_t uses) {
    START(weights)
    return inner(weights, nullptr, ups, room, {(const Tile *)tiles->address + first, {n64, n32, n16, n8}}, tokens, x, out, n, uses);
}

uint32_t shim_grouped_outer(const Allocation *weights, const Packed *downs, uint32_t room, const Allocation *tiles, uint32_t first, uint32_t n64,
                            uint32_t n32, uint32_t n16, uint32_t n8, const Allocation *x, const Allocation *out, uint32_t uses) {
    REFUSE_IF(!downs->blocks || downs->blocks * downs->block_len % STRIP)
    START(weights)
    const uint8_t *down = place<uint8_t>(weights, downs->at);
    Runs runs = {(const Tile *)tiles->address + first, {n64, n32, n16, n8}};
#define ONE(Format, V, run) start_outer<Format, V>(down, runs, run, F(x), F(out), downs, room, uses)
#define RUN(Format) (ONE(Format, 64, 0), ONE(Format, 32, 1), ONE(Format, 16, 2), ONE(Format, 8, 3), cudaGetLastError())
    FOR_FORMAT(downs->format, downs->block_len, downs->block_size, RUN)
#undef RUN
#undef ONE
}

uint32_t shim_combine(const Allocation *results, const Allocation *places, const Allocation *shares, const Allocation *out, uint32_t n, uint32_t used,
                      uint32_t wide, uint32_t uses, uint32_t adds) {
    START(results)
    combine<<<n, 256>>>(F(results), U(places), F(shares), F(out), wide, used, uses, adds);
    return cudaGetLastError();
}

}
