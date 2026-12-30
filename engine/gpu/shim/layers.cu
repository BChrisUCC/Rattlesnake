// The parts of the layers that aren't products with packed matrices. `n` is always the number of tokens.
#include "formats.h"
#include "parts.h"

// Divides each run of `size` by the root of its mean square. The weights repeat after `groups` runs.
__global__ void norm(const float *x, const float *weights, float *out, int groups, int size, float epsilon) {
    __shared__ float share[16];
    size_t at = ((size_t)blockIdx.y * groups + blockIdx.x) * size;
    float sum = 0;
    for (int i = threadIdx.x; i < size; i += blockDim.x) sum = fmaf(x[at + i], x[at + i], sum);
    float by = 1.0f / sqrtf(block_sum(sum, share) / size + epsilon);
    for (int i = threadIdx.x; i < size; i += blockDim.x) out[at + i] = x[at + i] * by * weights[blockIdx.x * size + i];
}

// Hyper-connections: the low rank's input to the second product, and what share of the result each stream gets.
__global__ void mix_low(const float *both, float *low, float *shares, int rank, int streams) {
    const float *own = both + (size_t)blockIdx.x * (rank + (shares ? streams : 0));
    float by = 1.0f / streams;
    for (int i = threadIdx.x; i < rank; i += blockDim.x) {
        float x = own[i] * by;
        low[(size_t)blockIdx.x * rank + i] = x * sigmoid(x);
    }
    if (shares && threadIdx.x < streams) shares[(size_t)blockIdx.x * streams + threadIdx.x] = 2.0f * sigmoid(own[rank + threadIdx.x] * by);
}

// `multiply_q80split<1, true>` and then `mix_low` in one kernel, with the same bits: any change there belongs here too. A block
// has two rows, which share the loads of the vector, four times the bytes of a row's weights. `rows` is `rank`, or `rank` and `streams` with shares.
__global__ void mix_down(const uint8_t *__restrict__ weights, int blocks, const float *__restrict__ x, float *__restrict__ low, float *__restrict__ shares, int rows, int rank, int streams) {
    constexpr int ROWS = 2;
    __shared__ float share[ROWS][8];
    int warp = threadIdx.x / 32, lane = threadIdx.x & 31, first = blockIdx.x * ROWS;
    size_t size = (size_t)blocks * 34;
    const uint8_t *own = weights + first * size;
    x += (size_t)blockIdx.y * blocks * 32;
    low += (size_t)blockIdx.y * rank;
    if (shares) shares += (size_t)blockIdx.y * streams;
    float sum[ROWS] = {};
    for (int g = threadIdx.x; g < blocks * 4; g += 256) {
        float4 a = ((const float4 *)x)[2 * g], b = ((const float4 *)x)[2 * g + 1];
        uint2 nums[ROWS];
        float scales[ROWS];
        // All loads first, so that no row waits for the one before.
        #pragma unroll
        for (int k = 0; k < ROWS; k++) if (first + k < rows) {
            nums[k] = ((const uint2 *)(own + k * size))[g];
            scales[k] = half_at(own + k * size + blocks * 32 + (g >> 2) * 2);
        }
        #pragma unroll
        for (int k = 0; k < ROWS; k++) if (first + k < rows) {
            uint2 q = nums[k];
            float scale = scales[k], d0 = fmaf((float)(int8_t)(q.x >> 24), a.w, fmaf((float)(int8_t)(q.x >> 16), a.z, fmaf((float)(int8_t)(q.x >> 8), a.y, (float)(int8_t)(q.x) * a.x)));
            float d1 = fmaf((float)(int8_t)(q.y >> 24), b.w, fmaf((float)(int8_t)(q.y >> 16), b.z, fmaf((float)(int8_t)(q.y >> 8), b.y, (float)(int8_t)(q.y) * b.x)));
            sum[k] = fmaf(scale, d0 + d1, sum[k]);
        }
    }
    #pragma unroll
    for (int k = 0; k < ROWS; k++) {
        sum[k] = warp_sum(sum[k]);
        if (lane == 0) share[k][warp] = sum[k];
    }
    __syncthreads();
    int k = threadIdx.x, row = first + k;
    if (k >= ROWS || row >= rows) return;
    float all = share[k][0];
    for (int w = 1; w < 8; w++) all += share[k][w];
    float v = all * (1.0f / streams);
    if (row < rank) low[row] = v * sigmoid(v);
    else shares[row - rank] = 2.0f * sigmoid(v);
}

__global__ void mix_sum(const float *gates, const float *normed, float *out, int streams, int hidden) {
    size_t at = (size_t)blockIdx.y * streams * hidden;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < hidden; i += gridDim.x * blockDim.x) {
        float sum = 0;
        for (int s = 0; s < streams; s++) sum += sigmoid(gates[at + s * hidden + i]) * normed[at + s * hidden + i];
        out[(size_t)blockIdx.y * hidden + i] = sum * (1.0f / streams);
    }
}

// `multiply_q80split` for one vector and then `mix_sum` in one kernel, with the same bits: any change there belongs here too. A warp has the
// STREAMS rows whose results are added, so it loads the vector once for them, and needs no memory in between. A block has 8 warps.
template <int STREAMS>
__global__ void mix_up(const uint8_t *__restrict__ weights, int blocks, const float *__restrict__ low, const float *__restrict__ normed, float *__restrict__ out, int hidden) {
    int i = blockIdx.x * 8 + threadIdx.x / LANES, lane = threadIdx.x % LANES;
    if (i >= hidden) return;
    size_t size = (size_t)blocks * 34;
    float sums[STREAMS] = {}, others[STREAMS];
    low += (size_t)blockIdx.y * blocks * 32;
    normed += (size_t)blockIdx.y * STREAMS * hidden;
    out += (size_t)blockIdx.y * hidden;
    #pragma unroll
    for (int s = 0; s < STREAMS; s++) others[s] = lane ? 0.0f : normed[s * hidden + i];
    for (int g = lane; g < blocks * 4; g += LANES) {
        float4 a = ((const float4 *)low)[2 * g], b = ((const float4 *)low)[2 * g + 1];
        uint2 nums[STREAMS];
        float scales[STREAMS];
        // All loads first, so that no row waits for the one before.
        #pragma unroll
        for (int s = 0; s < STREAMS; s++) {
            const uint8_t *own = weights + (size_t)(s * hidden + i) * size;
            nums[s] = ((const uint2 *)own)[g];
            scales[s] = half_at(own + blocks * 32 + (g >> 2) * 2);
        }
        #pragma unroll
        for (int s = 0; s < STREAMS; s++) {
            uint2 q = nums[s];
            float d0 = fmaf((float)(int8_t)(q.x >> 24), a.w, fmaf((float)(int8_t)(q.x >> 16), a.z, fmaf((float)(int8_t)(q.x >> 8), a.y, (float)(int8_t)(q.x) * a.x)));
            float d1 = fmaf((float)(int8_t)(q.y >> 24), b.w, fmaf((float)(int8_t)(q.y >> 16), b.z, fmaf((float)(int8_t)(q.y >> 8), b.y, (float)(int8_t)(q.y) * b.x)));
            sums[s] = fmaf(scales[s], d0 + d1, sums[s]);
        }
    }
    float sum = 0;
    #pragma unroll
    for (int s = 0; s < STREAMS; s++) sum += sigmoid(warp_sum(sums[s])) * others[s];
    if (lane == 0) out[i] = sum * (1.0f / STREAMS);
}

__global__ void inject(float *streams_of, const float *results, const float *shares, int streams, int hidden) {
    float share = shares[(size_t)blockIdx.y * streams + blockIdx.x];
    float *to = streams_of + ((size_t)blockIdx.y * streams + blockIdx.x) * hidden;
    for (int i = blockIdx.z * blockDim.x + threadIdx.x; i < hidden; i += gridDim.z * blockDim.x) to[i] = fmaf(results[(size_t)blockIdx.y * hidden + i], share, to[i]);
}

// `inject` and then `norm` of the streams in one kernel, with the same bits: a block has as many threads as for `norm`.
__global__ void inject_norm(float *streams_of, const float *results, const float *shares, const float *weights, float *out, int size, float epsilon) {
    __shared__ float share[16];
    size_t at = (size_t)blockIdx.x * size;
    results += (size_t)blockIdx.y * size;
    shares += (size_t)blockIdx.y * gridDim.x;
    streams_of += (size_t)blockIdx.y * gridDim.x * size;
    out += (size_t)blockIdx.y * gridDim.x * size;
    float part = shares[blockIdx.x], sum = 0;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        float v = fmaf(results[i], part, streams_of[at + i]);
        streams_of[at + i] = v;
        sum = fmaf(v, v, sum);
    }
    float by = 1.0f / sqrtf(block_sum(sum, share) / size + epsilon);
    for (int i = threadIdx.x; i < size; i += blockDim.x) out[at + i] = streams_of[at + i] * by * weights[at + i];
}

// The same for at most AHEAD numbers a thread, with all of a thread's loads at once, since they don't wait for each other.
template <int AHEAD>
__global__ void inject_norm_ahead(float *streams_of, const float *results, const float *shares, const float *weights, float *out, int size, float epsilon) {
    __shared__ float share[16];
    size_t at = (size_t)blockIdx.x * size;
    results += (size_t)blockIdx.y * size;
    shares += (size_t)blockIdx.y * gridDim.x;
    streams_of += (size_t)blockIdx.y * gridDim.x * size;
    out += (size_t)blockIdx.y * gridDim.x * size;
    float part = shares[blockIdx.x], sum = 0, v[AHEAD], r[AHEAD], w[AHEAD];
    #pragma unroll
    for (int u = 0; u < AHEAD; u++) {
        int i = threadIdx.x + u * blockDim.x;
        if (i < size) { v[u] = streams_of[at + i]; r[u] = results[i]; w[u] = weights[at + i]; }
    }
    #pragma unroll
    for (int u = 0; u < AHEAD; u++) {
        int i = threadIdx.x + u * blockDim.x;
        if (i < size) { v[u] = fmaf(r[u], part, v[u]); streams_of[at + i] = v[u]; sum = fmaf(v[u], v[u], sum); }
    }
    float by = 1.0f / sqrtf(block_sum(sum, share) / size + epsilon);
    #pragma unroll
    for (int u = 0; u < AHEAD; u++) {
        int i = threadIdx.x + u * blockDim.x;
        if (i < size) out[at + i] = v[u] * by * w[u];
    }
}

// Each thread has one channel. `recent` holds the inputs of the (kernel - 1) * step tokens before, the oldest first.
__global__ void convolve(const float *x, int stride, float *recent, const float *weights, float *out, int n, int wide, int kernel, int step) {
    int c = blockIdx.x * blockDim.x + threadIdx.x, before = (kernel - 1) * step;
    if (c >= wide) return;
    for (int t = 0; t < n; t++) {
        float sum = 0;
        for (int k = 0; k < kernel; k++) {
            int at = t + k * step - before;
            float in = at < 0 ? recent[(size_t)(at + before) * wide + c] : x[(size_t)at * stride + c];
            sum = fmaf(in, weights[c * kernel + k], sum);
        }
        out[(size_t)t * wide + c] = sum * sigmoid(sum);
    }
    // Goes upwards, so no row is overwritten before it is read.
    for (int r = 0; r < before; r++) {
        int at = n + r - before;
        recent[(size_t)r * wide + c] = at < 0 ? recent[(size_t)(at + before) * wide + c] : x[(size_t)at * stride + c];
    }
}

// Register-cached specialization of delta for size == 128: keeps each thread's column of memory
// entirely in registers across the whole token loop, loading and storing global memory only once.
template <int SIZE>
__global__ void delta_reg(const float *qkv, const float *gates, int gate_stride, const float *rates, float *memory, const float *fade,
                          const float *bias, const float *weights, float *out, int n, int key_heads, int value_heads, float epsilon) {
    __shared__ float query[2][SIZE], key[2][SIZE], share[8];
    int head = blockIdx.x, j = threadIdx.x;
    float *own = memory + (size_t)head * SIZE * SIZE;
    float col[SIZE];
    #pragma unroll
    for (int i = 0; i < SIZE; i++) col[i] = own[i * SIZE + j];
    float change = 0, kept = 0;
    for (int t = -1; t < n; t++) {
        const float *next_query = query[(t + 1) & 1], *next_key = key[(t + 1) & 1], *own_query = query[t & 1], *own_key = key[t & 1];
        float next_change = 0, next_kept = 0;
        bool more = t + 1 < n;
        __syncthreads();
        if (more) {
            const float *in = qkv + (size_t)(t + 1) * (2 * key_heads + value_heads) * SIZE;
            float q = in[(head % key_heads) * SIZE + j], k = in[(key_heads + head % key_heads) * SIZE + j];
            next_change = in[(2 * key_heads + head) * SIZE + j];
            q *= 1.0f / sqrtf(block_sum(q * q, share) + 1e-6f);
            k *= 1.0f / sqrtf(block_sum(k * k, share) + 1e-6f);
            q *= 1.0f / sqrtf((float)SIZE);
            __syncthreads();
            query[(t + 1) & 1][j] = q;
            key[(t + 1) & 1][j] = k;
            __syncthreads();
            float y = rates[(size_t)(t + 1) * 2 * value_heads + value_heads + head] + bias[head];
            next_kept = expf(fade[head] * (fmaxf(y, 0.0f) + log1pf(expf(-fabsf(y)))));
        }
        if (t < 0) {
            #pragma unroll
            for (int i = 0; i < SIZE; i++) next_change = fmaf(col[i] * next_kept, -next_key[i], next_change);
        } else {
            float read = 0;
            #pragma unroll
            for (int i = 0; i < SIZE; i++) {
                float m = fmaf(change, own_key[i], col[i] * kept);
                col[i] = m;
                read = fmaf(m, own_query[i], read);
                if (more) next_change = fmaf(m * next_kept, -next_key[i], next_change);
            }
            float by = 1.0f / sqrtf(block_sum(read * read, share) / SIZE + epsilon);
            out[((size_t)t * value_heads + head) * SIZE + j] = read * by * weights[j] * sigmoid(gates[(size_t)t * gate_stride + head * SIZE + j]);
        }
        if (more) change = next_change * sigmoid(rates[(size_t)(t + 1) * 2 * value_heads + head]);
        kept = next_kept;
    }
    #pragma unroll
    for (int i = 0; i < SIZE; i++) own[i * SIZE + j] = col[i];
}

// One block has one value head, and a thread for each column of its memory. The tokens follow each other.
__global__ void delta(const float *qkv, const float *gates, int gate_stride, const float *rates, float *memory, const float *fade,
                      const float *bias, const float *weights, float *out, int n, int key_heads, int value_heads, int size, float epsilon) {
    // Two of each, for a token and the next one.
    __shared__ float query[2][256], key[2][256], share[8];
    int head = blockIdx.x, j = threadIdx.x;
    float *own = memory + (size_t)head * size * size;
    float change = 0, kept = 0;
    for (int t = -1; t < n; t++) {
        const float *next_query = query[(t + 1) & 1], *next_key = key[(t + 1) & 1], *own_query = query[t & 1], *own_key = key[t & 1];
        float next_change = 0, next_kept = 0;
        bool more = t + 1 < n;
        __syncthreads();
        if (more) {
            const float *in = qkv + (size_t)(t + 1) * (2 * key_heads + value_heads) * size;
            float q = in[(head % key_heads) * size + j], k = in[(key_heads + head % key_heads) * size + j];
            next_change = in[(2 * key_heads + head) * size + j];
            q *= 1.0f / sqrtf(block_sum(q * q, share) + 1e-6f);
            k *= 1.0f / sqrtf(block_sum(k * k, share) + 1e-6f);
            q *= 1.0f / sqrtf((float)size);
            __syncthreads();
            query[(t + 1) & 1][j] = q;
            key[(t + 1) & 1][j] = k;
            __syncthreads();
            float y = rates[(size_t)(t + 1) * 2 * value_heads + value_heads + head] + bias[head];
            next_kept = expf(fade[head] * (fmaxf(y, 0.0f) + log1pf(expf(-fabsf(y)))));
        }
        if (t < 0) {
            for (int i = 0; i < size; i++) next_change = fmaf(own[i * size + j] * next_kept, -next_key[i], next_change);
        } else {
            float read = 0;
            for (int i = 0; i < size; i++) {
                float m = fmaf(change, own_key[i], own[i * size + j] * kept);
                own[i * size + j] = m;
                read = fmaf(m, own_query[i], read);
                if (more) next_change = fmaf(m * next_kept, -next_key[i], next_change);
            }
            float by = 1.0f / sqrtf(block_sum(read * read, share) / size + epsilon);
            out[((size_t)t * value_heads + head) * size + j] = read * by * weights[j] * sigmoid(gates[(size_t)t * gate_stride + head * size + j]);
        }
        if (more) change = next_change * sigmoid(rates[(size_t)(t + 1) * 2 * value_heads + head]);
        kept = next_kept;
    }
}

// Normalizes runs of `size` and turns them by their token's angles. With `gated`, after each run comes a gate, which gets
// a sigmoid. `turns` has the cosines and then the sines of each token.
__global__ void turn(float *x, const float *weights, const float *turns, int runs, int size, int pairs, int gated, float epsilon) {
    __shared__ float own[1024], share[32];
    int i = threadIdx.x;
    float *run = x + ((size_t)blockIdx.y * runs + blockIdx.x) * size * (1 + gated);
    const float *angle = turns + (size_t)blockIdx.y * 2 * pairs;
    float v = run[i];
    v = v * (1.0f / sqrtf(block_sum(v * v, share) / size + epsilon)) * weights[i];
    __syncthreads();
    own[i] = v;
    __syncthreads();
    if (i < pairs) v = own[i] * angle[i] - own[i + pairs] * angle[pairs + i];
    else if (i < 2 * pairs) v = own[i] * angle[i - pairs] + own[i - pairs] * angle[i];
    run[i] = v;
    if (gated) run[size + i] = sigmoid(run[size + i]);
}

// Appends the tokens' keys and values to those of their head.
__global__ void append(const float *x, float *cache, int heads, int size, int before, int capacity) {
    cache[((size_t)blockIdx.x * capacity + before + blockIdx.y) * size + threadIdx.x] =
        x[((size_t)blockIdx.y * heads + blockIdx.x) * size + threadIdx.x];
}

// The mean of each whole group's keys, normalized and turned by its first token's angles. `sum` has the unfinished group.
__global__ void group_keys(const float *x, const float *weights, const float *turns, float *groups, float *sums, int n, int before,
                           int size, int pairs, int group, float epsilon) {
    __shared__ float own[1024], share[32];
    int i = threadIdx.x, done = 0;
    float sum = sums[i];
    for (int t = 0; t < n; t++) {
        sum += x[(size_t)t * size + i];
        if ((before + t + 1) % group) continue;
        const float *angle = turns + (size_t)done++ * 2 * pairs;
        float v = sum * (1.0f / group);
        v = v * (1.0f / sqrtf(block_sum(v * v, share) / size + epsilon)) * weights[i];
        __syncthreads();
        own[i] = v;
        __syncthreads();
        if (i < pairs) v = own[i] * angle[i] - own[i + pairs] * angle[pairs + i];
        else if (i < 2 * pairs) v = own[i] * angle[i - pairs] + own[i - pairs] * angle[i];
        groups[(size_t)((before + t + 1) / group - 1) * size + i] = v;
        sum = 0;
    }
    sums[i] = sum;
}

// How well each group fits a token: a warp for each group.
__global__ void score(const float *queries, const float *groups, float *scores, int heads, int size, int before, int group, int most, int room) {
    int token = blockIdx.y, whole = (before + token + 1) / group;
    int g = blockIdx.x * (blockDim.x / LANES) + threadIdx.x / LANES, lane = threadIdx.x % LANES;
    if (whole <= most || g >= whole) return;
    float total = 0;
    for (int h = 0; h < heads; h++) {
        float sum = 0;
        for (int i = lane; i < size; i += LANES) sum = fmaf(queries[((size_t)token * heads + h) * size + i], groups[(size_t)g * size + i], sum);
        total += fmaxf(warp_sum(sum), 0.0f);
    }
    if (lane == 0) scores[(size_t)token * room + g] = total;
}

// The same for single tokens, where each head has a weight. A score may be below 0 then, so its bits are changed such that
// they have the order of the numbers.
__global__ void score_weighted(const float *queries, const float *keys, const float *weights, uint32_t *scores, int heads, int size, int before,
                               int most, int room, float scale) {
    int token = blockIdx.y, tokens = before + token + 1;
    int at = blockIdx.x * (blockDim.x / LANES) + threadIdx.x / LANES, lane = threadIdx.x % LANES;
    if (tokens <= most || at >= tokens) return;
    float total = 0;
    for (int h = 0; h < heads; h++) {
        float sum = 0;
        for (int i = lane; i < size; i += LANES) sum = fmaf(queries[((size_t)token * heads + h) * size + i], keys[(size_t)at * size + i], sum);
        total = fmaf(fmaxf(warp_sum(sum), 0.0f), weights[(size_t)token * heads + h] * scale, total);
    }
    uint32_t bits = __float_as_uint(total);
    if (lane == 0) scores[(size_t)token * room + at] = bits >> 31 ? ~bits : bits | 0x80000000u;
}

// Lists the `most` best groups in their order. The earlier group wins a tie. Scores aren't negative, so that their bits
// have the same order. The first number of a token's list says how many there are.
__global__ void choose(const float *scores, uint32_t *chosen, int before, int group, int most, int room) {
    __shared__ uint32_t counts[256], threshold, ties, marks[8];
    int token = blockIdx.x, whole = (before + token + 1) / group, tid = threadIdx.x;
    uint32_t *list = chosen + (size_t)token * (most + 1);
    if (whole <= most) {
        if (tid == 0) list[0] = whole;
        for (int i = tid; i < whole; i += 256) list[1 + i] = i;
        return;
    }
    const uint32_t *bits = (const uint32_t *)scores + (size_t)token * room;
    uint32_t prefix = 0, need = most;
    for (int shift = 24; shift >= 0; shift -= 8) {
        counts[tid] = 0;
        __syncthreads();
        for (int i = tid; i < whole; i += 256) {
            uint32_t b = bits[i];
            if (shift == 24 || b >> (shift + 8) == prefix) atomicAdd(&counts[(b >> shift) & 255], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int digit = 255;
            while (digit > 0 && counts[digit] < need) need -= counts[digit--];
            threshold = (prefix << 8) | digit;
            ties = need;
        }
        __syncthreads();
        prefix = threshold;
        need = ties;
        __syncthreads();
    }
    uint32_t written = 0, equal = 0, lane = 1u << (tid % LANES), under = lane - 1;
    for (int start = 0; start < whole; start += 256) {
        int i = start + tid;
        uint32_t b = i < whole ? bits[i] : 0;
        bool same = i < whole && b == prefix;
        // Two counts over the threads before this one: first of ties, then of all that are taken.
        uint32_t ranks[2], totals[2];
        bool flag = same;
        for (int round = 0; round < 2; round++) {
            uint32_t mask = __ballot_sync(0xffffffffu, flag);
            __syncthreads();
            if (tid % LANES == 0) marks[tid / LANES] = __popc(mask);
            __syncthreads();
            ranks[round] = __popc(mask & under);
            totals[round] = 0;
            for (int w = 0; w < 8; w++) {
                if (w < tid / LANES) ranks[round] += marks[w];
                totals[round] += marks[w];
            }
            if (round == 0) flag = i < whole && (b > prefix || (same && equal + ranks[0] < need));
        }
        if (flag) list[1 + written + ranks[1]] = i;
        equal += totals[0];
        written += totals[1];
    }
    if (tid == 0) list[0] = written;
}

// The place of a token's j-th chosen token, or -1 after the last. The tokens after the last whole group always count.
__device__ __forceinline__ int chosen_at(const uint32_t *list, int j, int tokens, int group) {
    int grouped = list[0] * group;
    if (j < grouped) return list[1 + j / group] * group + j % group;
    int at = tokens / group * group + j - grouped;
    return at < tokens ? at : -1;
}
#define KEYS 64

// The products of 64 keys with the queries of all heads that share them. A warp has a key.
// Puts keys or values behind those that each head has. Each thread does 32 numbers.
// Coalesced store for F32/F16 using up to 256 threads per block.
template <int KIND>
__global__ void store_coalesced(const float *x, uint32_t *cache, int heads, int size, int before, int capacity) {
    const float *from = x + ((size_t)blockIdx.y * heads + blockIdx.x) * size;
    uint32_t *row = cache + ((size_t)blockIdx.x * capacity + before + blockIdx.y) * kv_words(KIND, size);
    if (KIND == KV_F32) {
        float *to = (float *)row;
        for (int i = threadIdx.x; i < size; i += blockDim.x) to[i] = from[i];
    } else {
        uint16_t *to = (uint16_t *)row;
        for (int i = threadIdx.x; i < size; i += blockDim.x) to[i] = __half_as_ushort(__float2half_rn(from[i]));
    }
}

template <int KIND>
__global__ void store(const float *x, uint32_t *cache, int heads, int size, int before, int capacity) {
    const float *from = x + ((size_t)blockIdx.y * heads + blockIdx.x) * size + threadIdx.x * 32;
    uint32_t *row = cache + ((size_t)blockIdx.x * capacity + before + blockIdx.y) * kv_words(KIND, size);
    if (KIND == KV_F32) {
        for (int i = 0; i < 32; i++) ((float *)row)[threadIdx.x * 32 + i] = from[i];
        return;
    }
    if (KIND == KV_F16) {
        for (int i = 0; i < 32; i++) ((uint16_t *)row)[threadIdx.x * 32 + i] = __half_as_ushort(__float2half_rn(from[i]));
        return;
    }
    float most = 0;
    for (int i = 0; i < 32; i++) most = fmaxf(most, fabsf(from[i]));
    // With the scale as it is stored. The 8-bit numbers could go past 127 if it was rounded down.
    uint16_t stored = __half_as_ushort(__float2half_rn(most / 127.0f));
    float scale = __half2float(__ushort_as_half(stored)), inverse = scale > 0 ? 1.0f / scale : 0.0f;
    for (int i = 0; i < 32; i++)
        ((int8_t *)row)[threadIdx.x * 32 + i] = (int8_t)fminf(fmaxf(roundf(from[i] * inverse), -127.0f), 127.0f);
    ((uint16_t *)(row + size / 4))[threadIdx.x] = stored;
}
template <int KIND>
__global__ void match(const float *queries, const uint32_t *cache, const uint32_t *chosen, float *weights, int before, int heads,
                      int shared, int size, int capacity, int group, int most, int room, int gated) {
    int token = blockIdx.z, kv = blockIdx.y, lane = threadIdx.x % LANES;
    const uint32_t *list = chosen + (size_t)token * (most + 1);
    float root = 1.0f / sqrtf((float)size);
    for (int j = blockIdx.x * KEYS + threadIdx.x / LANES; j < (blockIdx.x + 1) * KEYS; j += blockDim.x / LANES) {
        int at = chosen_at(list, j, before + token + 1, group);
        if (at < 0) return;
        const uint32_t *key = cache + ((size_t)kv * capacity + at) * kv_words(KIND, size);
        // All heads that share a key use the same numbers of it, so the first ones are read once.
        float4 own = kv_four<KIND>(key, size, lane);
        for (int h = kv * shared; h < (kv + 1) * shared; h++) {
            const float4 *query = (const float4 *)(queries + ((size_t)token * heads + h) * (1 + gated) * size);
            float sum = 0;
            for (int i = lane; i < size / 4; i += LANES) {
                float4 a = i == lane ? own : kv_four<KIND>(key, size, i), b = query[i];
                sum = fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, fmaf(a.x, b.x, sum))));
            }
            sum = warp_sum(sum);
            if (lane == 0) weights[((size_t)token * heads + h) * room + j] = sum * root;
        }
    }
}

__global__ void soften(const uint32_t *chosen, float *weights, int before, int heads, int group, int most, int room) {
    __shared__ float share[8];
    int token = blockIdx.y, tokens = before + token + 1;
    int count = chosen[(size_t)token * (most + 1)] * group + tokens % group;
    float *own = weights + ((size_t)token * heads + blockIdx.x) * room;
    float best = -INFINITY;
    for (int j = threadIdx.x; j < count; j += blockDim.x) best = fmaxf(best, own[j]);
    for (int far = 16; far; far >>= 1) best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, far));
    if (threadIdx.x % LANES == 0) share[threadIdx.x / LANES] = best;
    __syncthreads();
    for (int w = 0; w < blockDim.x / LANES; w++) best = fmaxf(best, share[w]);
    float sum = 0;
    for (int j = threadIdx.x; j < count; j += blockDim.x) sum += own[j] = expf(own[j] - best);
    float by = 1.0f / block_sum(sum, share);
    for (int j = threadIdx.x; j < count; j += blockDim.x) own[j] *= by;
}

// What 64 values add to each head. A thread has one number of them.
template <int KIND>
__global__ void collect(const uint32_t *cache, const uint32_t *chosen, const float *weights, float *parts, int before, int heads,
                        int shared, int size, int capacity, int group, int most, int room) {
    __shared__ float own[16][KEYS];
    __shared__ int places[KEYS];
    int token = blockIdx.z, kv = blockIdx.y, first = blockIdx.x * KEYS, i = threadIdx.x;
    const uint32_t *list = chosen + (size_t)token * (most + 1);
    for (int at = i; at < KEYS * shared; at += blockDim.x)
        own[at / KEYS][at % KEYS] = weights[((size_t)token * heads + kv * shared + at / KEYS) * room + first + at % KEYS];
    if (i < KEYS) places[i] = chosen_at(list, first + i, before + token + 1, group);
    __syncthreads();
    float sums[16] = {};
    for (int j = 0; j < KEYS && places[j] >= 0; j++) {
        float value = kv_one<KIND>(cache + ((size_t)kv * capacity + places[j]) * kv_words(KIND, size), size, i);
        for (int h = 0; h < shared; h++) sums[h] = fmaf(own[h][j], value, sums[h]);
    }
    for (int h = 0; h < shared; h++) parts[(((size_t)token * heads + kv * shared + h) * gridDim.x + blockIdx.x) * size + i] = sums[h];
}

// `match` and `collect` for one token, with the same bits. The ones above keep most of the card idle then: they have a few blocks, whose
// threads load one number after another and wait for each. Loads that don't depend on each other overlap on both cards (sm_60 and sm_86),
// so these have more blocks, and load several numbers before they compute. The order of the sums must stay as above.
// A warp has one key, and loads all queries that share it.
template <int KIND, int SHARED>
__global__ void match_one(const float *__restrict__ queries, const uint32_t *__restrict__ cache, const uint32_t *__restrict__ list, float *__restrict__ weights,
                          int tokens, int size, int capacity, int group, int room, int gated) {
    int j = blockIdx.x * (blockDim.x / LANES) + threadIdx.x / LANES, kv = blockIdx.y, lane = threadIdx.x % LANES;
    int at = chosen_at(list, j, tokens, group);
    if (at < 0) return;
    const uint32_t *key = cache + ((size_t)kv * capacity + at) * kv_words(KIND, size);
    float root = 1.0f / sqrtf((float)size), sums[SHARED] = {};
    for (int i = lane; i < size / 4; i += LANES) {
        float4 a = kv_four<KIND>(key, size, i), b[SHARED];
        #pragma unroll
        for (int h = 0; h < SHARED; h++) b[h] = ((const float4 *)(queries + (size_t)(kv * SHARED + h) * (1 + gated) * size))[i];
        #pragma unroll
        for (int h = 0; h < SHARED; h++) sums[h] = fmaf(a.w, b[h].w, fmaf(a.z, b[h].z, fmaf(a.y, b[h].y, fmaf(a.x, b[h].x, sums[h]))));
    }
    #pragma unroll
    for (int h = 0; h < SHARED; h++) {
        sums[h] = warp_sum(sums[h]);
        if (lane == 0) weights[(size_t)(kv * SHARED + h) * room + j] = sums[h] * root;
    }
}

// A block has blockDim.x of the `size` numbers. AHEAD has to divide KEYS.
template <int KIND, int SHARED, int AHEAD>
__global__ void collect_one(const uint32_t *__restrict__ cache, const uint32_t *__restrict__ list, const float *__restrict__ weights, float *__restrict__ parts,
                            int tokens, int size, int capacity, int group, int room, int count) {
    __shared__ float own[SHARED][KEYS];
    __shared__ int places[KEYS];
    int kv = blockIdx.y, first = blockIdx.x * KEYS, tid = threadIdx.x, i = blockIdx.z * blockDim.x + tid;
    for (int at = tid; at < KEYS * SHARED; at += blockDim.x) own[at / KEYS][at % KEYS] = weights[(size_t)(kv * SHARED + at / KEYS) * room + first + at % KEYS];
    for (int j = tid; j < KEYS; j += blockDim.x) places[j] = chosen_at(list, first + j, tokens, group);
    __syncthreads();
    float sums[SHARED] = {};
    for (int j = 0; j < KEYS && places[j] >= 0; j += AHEAD) {
        float values[AHEAD];
        #pragma unroll
        for (int u = 0; u < AHEAD; u++) {
            int at = places[j + u];
            values[u] = at >= 0 ? kv_one<KIND>(cache + ((size_t)kv * capacity + at) * kv_words(KIND, size), size, i) : 0.0f;
        }
        #pragma unroll
        for (int u = 0; u < AHEAD; u++) if (places[j + u] >= 0)
            #pragma unroll
            for (int h = 0; h < SHARED; h++) sums[h] = fmaf(own[h][j + u], values[u], sums[h]);
    }
    #pragma unroll
    for (int h = 0; h < SHARED; h++) parts[((size_t)(kv * SHARED + h) * count + blockIdx.x) * size + i] = sums[h];
}

__global__ void gather(const float *parts, const float *queries, float *out, int heads, int size, int count, int gated) {
    size_t head = (size_t)blockIdx.y * heads + blockIdx.x;
    float sum = 0;
    for (int p = 0; p < count; p++) sum += parts[(head * count + p) * size + threadIdx.x];
    out[head * size + threadIdx.x] = gated ? sum * queries[(head * 2 + 1) * size + threadIdx.x] : sum;
}

// The lookup table: each stream takes as much of the value as its key fits its query. `gated` is added to the streams later.
__global__ void table_gate(const float *keys, const float *queries, const float *values, float *gated, int streams, int hidden) {
    __shared__ float share[8];
    size_t at = ((size_t)blockIdx.y * streams + blockIdx.x) * hidden;
    float sum = 0;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) sum = fmaf(keys[at + i], queries[at + i], sum);
    float fits = block_sum(sum, share) / sqrtf((float)hidden), root = sqrtf(fmaxf(fabsf(fits), 1e-6f));
    float gate = sigmoid(fits > 0 ? root : fits < 0 ? -root : 0.0f);
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) gated[at + i] = values[(size_t)blockIdx.y * hidden + i] * gate;
}

__global__ void add(float *to, const float *from, uint64_t count) {
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (uint64_t)gridDim.x * blockDim.x) to[i] += from[i];
}

__global__ void copy_part(const float *from, float *to, uint64_t count) {
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (uint64_t)gridDim.x * blockDim.x) to[i] = from[i];
}

// For each stream of each token, the token's own `size` floats and then the stream's.
__global__ void pair_up(const float *own, const float *streams, float *out, int count, int size) {
    size_t row = (size_t)blockIdx.y * count + blockIdx.x;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        out[row * 2 * size + i] = own[(size_t)blockIdx.y * size + i];
        out[(row * 2 + 1) * size + i] = streams[row * size + i];
    }
}

// Adds scale * B (A x) to some results of a matrix's product with `count` vectors. A has `rank` rows of `columns` numbers, and B has `rank` numbers for
// each of the `rows` results from `first` on. `y` has `step` results for each vector.
constexpr int MOST_RANK = 1024;
__global__ void add_low(const float *a, const float *b, const float *x, float *y, uint64_t step, int columns, int rank, int rows, float scale) {
    __shared__ float low[MOST_RANK], share[16];
    x += (size_t)blockIdx.x * columns;
    y += blockIdx.x * step;
    for (int k = 0; k < rank; k++, a += columns) {
        float sum = 0;
        for (int i = threadIdx.x; i < columns; i += blockDim.x) sum = fmaf(a[i], x[i], sum);
        sum = block_sum(sum, share);
        if (threadIdx.x == 0) low[k] = sum;
        // The next sum writes to `share` again.
        __syncthreads();
    }
    for (int row = threadIdx.x; row < rows; row += blockDim.x) {
        const float *own = b + (size_t)row * rank;
        float sum = 0;
        for (int k = 0; k < rank; k++) sum = fmaf(own[k], low[k], sum);
        y[row] = fmaf(scale, sum, y[row]);
    }
}

// The same in two kernels, with the same bits, for a few vectors: a block of `add_low` would then read both halves alone, with a small part of the
// card's speed. Here a block has a row of A, and then 256 results. `low` has `rank` numbers for each vector.
__global__ void low_first(const float *a, const float *x, float *low, int columns, int rank) {
    __shared__ float share[16];
    const int k = blockIdx.x;
    a += (size_t)k * columns;
    x += (size_t)blockIdx.y * columns;
    float sum = 0;
    for (int i = threadIdx.x; i < columns; i += blockDim.x) sum = fmaf(a[i], x[i], sum);
    sum = block_sum(sum, share);
    if (threadIdx.x == 0) low[(size_t)blockIdx.y * rank + k] = sum;
}

__global__ void low_then(const float *b, const float *low, float *y, uint64_t step, int rank, int rows, float scale) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    b += (size_t)row * rank;
    low += (size_t)blockIdx.y * rank;
    y += blockIdx.y * step + row;
    float sum = 0;
    for (int k = 0; k < rank; k++) sum = fmaf(b[k], low[k], sum);
    *y = fmaf(scale, sum, *y);
}

// Changes `rows` rows of `size` numbers along one direction: y -= strength * (y . v - center) * v. With `adds`, y += strength * v instead.
__global__ void steer(float *y, const float *v, int size, float strength, float center, int adds) {
    __shared__ float share[16];
    y += (size_t)blockIdx.x * size;
    float by = strength;
    if (!adds) {
        float sum = 0;
        for (int i = threadIdx.x; i < size; i += blockDim.x) sum = fmaf(y[i], v[i], sum);
        by = -strength * (block_sum(sum, share) - center);
        // No thread may write before all have read.
        __syncthreads();
    }
    for (int i = threadIdx.x; i < size; i += blockDim.x) y[i] = fmaf(by, v[i], y[i]);
}

extern "C" {

uint32_t shim_norm(const Allocation *x, const Allocation *weights, const Allocation *out, uint32_t n, uint32_t groups, uint32_t size, float epsilon) {
    START(x)
    norm<<<dim3(groups, n), 512>>>(F(x), F(weights), F(out), groups, size, epsilon);
    return cudaGetLastError();
}

uint32_t shim_mix_low(const Allocation *both, const Allocation *low, const Allocation *shares, uint32_t n, uint32_t rank, uint32_t streams) {
    REFUSE_IF(streams > 256)
    START(both)
    mix_low<<<n, 256>>>(F(both), F(low), F(shares), rank, streams);
    return cudaGetLastError();
}

// The last mixer makes no shares.
uint32_t shim_mix_low_last(const Allocation *both, const Allocation *low, uint32_t n, uint32_t rank, uint32_t streams) {
    START(both)
    mix_low<<<n, 256>>>(F(both), F(low), nullptr, rank, streams);
    return cudaGetLastError();
}

// For a few vectors and a wide matrix of split Q8_0. All its rows are `rank`, and then `streams` if there are shares.
static uint32_t start_mix_down(const Allocation *weights, const Packed *it, const Allocation *x, const Allocation *low, float *shares,
                               uint32_t n, uint32_t rank, uint32_t streams) {
    REFUSE_IF(it->format != 108 || it->block_len != 32 || it->block_size != 34 || it->blocks < 64 || it->rows > 1024 || !it->rows || !streams)
    START(weights)
    mix_down<<<dim3((it->rows + 1) / 2, n), 256>>>(place<uint8_t>(weights, it->at), it->blocks, F(x), F(low), shares, it->rows, rank, streams);
    return cudaGetLastError();
}

uint32_t shim_mix_down(const Allocation *weights, const Packed *it, const Allocation *x, const Allocation *low, const Allocation *shares,
                       uint32_t n, uint32_t rank, uint32_t streams) {
    REFUSE_IF(it->rows != (uint64_t)rank + streams)
    return start_mix_down(weights, it, x, low, F(shares), n, rank, streams);
}

uint32_t shim_mix_down_last(const Allocation *weights, const Packed *it, const Allocation *x, const Allocation *low, uint32_t n, uint32_t rank, uint32_t streams) {
    REFUSE_IF(it->rows != rank)
    return start_mix_down(weights, it, x, low, nullptr, n, rank, streams);
}

uint32_t shim_mix_sum(const Allocation *gates, const Allocation *normed, const Allocation *out, uint32_t n, uint32_t streams, uint32_t hidden) {
    START(gates)
    mix_sum<<<dim3(8, n), 256>>>(F(gates), F(normed), F(out), streams, hidden);
    return cudaGetLastError();
}

// For a few vectors and 4 streams. The matrix has a row for each number of each stream.
uint32_t shim_mix_up(const Allocation *weights, const Packed *it, const Allocation *low, const Allocation *normed, const Allocation *out,
                     uint32_t n, uint32_t streams, uint32_t hidden) {
    REFUSE_IF(it->format != 108 || it->block_len != 32 || it->block_size != 34 || !it->blocks || streams != 4 || it->rows != (uint64_t)streams * hidden)
    START(weights)
    mix_up<4><<<dim3((hidden + 7) / 8, n), 256>>>(place<uint8_t>(weights, it->at), it->blocks, F(low), F(normed), F(out), hidden);
    return cudaGetLastError();
}

uint32_t shim_inject(const Allocation *to, const Allocation *results, const Allocation *shares, uint32_t n, uint32_t streams, uint32_t hidden) {
    START(to)
    inject<<<dim3(streams, n, 8), 256>>>(F(to), F(results), F(shares), streams, hidden);
    return cudaGetLastError();
}

uint32_t shim_inject_norm(const Allocation *to, const Allocation *results, const Allocation *shares, const Allocation *weights,
                          const Allocation *out, uint32_t n, uint32_t streams, uint32_t hidden, float epsilon) {
    START(to)
    if (hidden <= 2048) inject_norm_ahead<4><<<dim3(streams, n), 512>>>(F(to), F(results), F(shares), F(weights), F(out), hidden, epsilon);
    else inject_norm<<<dim3(streams, n), 512>>>(F(to), F(results), F(shares), F(weights), F(out), hidden, epsilon);
    return cudaGetLastError();
}

uint32_t shim_convolve(const Allocation *x, uint32_t stride, const Allocation *recent, const Allocation *weights, const Allocation *out,
                       uint32_t n, uint32_t wide, uint32_t kernel, uint32_t step) {
    START(x)
    convolve<<<(wide + 255) / 256, 256>>>(F(x), stride, F(recent), F(weights), F(out), n, wide, kernel, step);
    return cudaGetLastError();
}

// `projected` has the queries, keys and values and then the gates of each token.
uint32_t shim_delta(const Allocation *qkv, const Allocation *projected, const Allocation *rates, const Allocation *memory,
                    const Allocation *fade, const Allocation *bias, const Allocation *weights, const Allocation *out, uint32_t n,
                    uint32_t key_heads, uint32_t value_heads, uint32_t size, float epsilon) {
    REFUSE_IF(size % LANES || size > 256)
    REFUSE_IF(!key_heads)
    START(qkv)
    uint32_t wide = (2 * key_heads + value_heads) * size;
    if (size == 128) {
        delta_reg<128><<<value_heads, 128>>>(F(qkv), F(projected) + wide, wide + value_heads * size, F(rates), F(memory), F(fade), F(bias),
                                             F(weights), F(out), n, key_heads, value_heads, epsilon);
    } else {
        delta<<<value_heads, size>>>(F(qkv), F(projected) + wide, wide + value_heads * size, F(rates), F(memory), F(fade), F(bias),
                                     F(weights), F(out), n, key_heads, value_heads, size, epsilon);
    }
    return cudaGetLastError();
}

uint32_t shim_turn(const Allocation *x, const Allocation *weights, const Allocation *turns, uint32_t n, uint32_t runs, uint32_t size,
                   uint32_t pairs, uint32_t gated, float epsilon) {
    REFUSE_IF(size % LANES || size > 1024)
    START(x)
    turn<<<dim3(runs, n), size>>>(F(x), F(weights), F(turns), runs, size, pairs, gated, epsilon);
    return cudaGetLastError();
}

uint32_t shim_append(const Allocation *x, const Allocation *cache, uint32_t n, uint32_t heads, uint32_t size, uint32_t before, uint32_t capacity) {
    REFUSE_IF(size > 1024)
    START(x)
    append<<<dim3(heads, n), size>>>(F(x), F(cache), heads, size, before, capacity);
    return cudaGetLastError();
}

// `x` starts at the float `x_first`.
uint32_t shim_group_keys(const Allocation *x, uint64_t x_first, const Allocation *weights, const Allocation *turns, const Allocation *groups,
                         const Allocation *sums, uint32_t n, uint32_t before, uint32_t size, uint32_t pairs, uint32_t group, uint32_t rooms, float epsilon) {
    REFUSE_IF(size % LANES || size > 1024 || !group || !rooms)
    START(x)
    group_keys<<<1, size>>>(F(x) + x_first, F(weights), F(turns), F(groups), F(sums), n, before, size, pairs, group, epsilon);
    return cudaGetLastError();
}

// `room` is how many groups `scores` can hold for each token.
uint32_t shim_choose(const Allocation *queries, const Allocation *groups, const Allocation *scores, const Allocation *chosen, uint32_t n,
                     uint32_t before, uint32_t heads, uint32_t size, uint32_t group, uint32_t most, uint32_t room, uint32_t at_once) {
    REFUSE_IF(!group || !at_once)
    START(queries)
    // `scores` only has room for `at_once` tokens.
    for (uint32_t done = 0; done < n; done += at_once) {
        uint32_t here = n - done < at_once ? n - done : at_once, at = before + done, whole = (at + here) / group;
        if (whole > most) score<<<dim3((whole + 7) / 8, here), 256>>>(F(queries) + (size_t)done * heads * size, F(groups), F(scores), heads, size, at, group, most, room);
        choose<<<here, 256>>>(F(scores), U(chosen) + (size_t)done * (most + 1), at, group, most, room);
    }
    return cudaGetLastError();
}

uint32_t shim_choose_weighted(const Allocation *queries, const Allocation *keys, const Allocation *weights, const Allocation *scores,
                              const Allocation *chosen, uint32_t n, uint32_t before, uint32_t heads, uint32_t size, uint32_t most, uint32_t room,
                              float scale, uint32_t at_once) {
    REFUSE_IF(!at_once)
    START(queries)
    for (uint32_t done = 0; done < n; done += at_once) {
        uint32_t here = n - done < at_once ? n - done : at_once, at = before + done, tokens = at + here;
        if (tokens > most)
            score_weighted<<<dim3((tokens + 7) / 8, here), 256>>>(F(queries) + (size_t)done * heads * size, F(keys), F(weights) + (size_t)done * heads, U(scores), heads, size, at, most, room, scale);
        choose<<<here, 256>>>(F(scores), U(chosen) + (size_t)done * (most + 1), at, 1, most, room);
    }
    return cudaGetLastError();
}

// `shared` heads of queries share a head of keys and values. `chunks` times 64 is how many tokens a head can attend to.
uint32_t shim_attend(const Allocation *queries, const Allocation *keys, const Allocation *values, const Allocation *chosen,
                     const Allocation *weights, const Allocation *parts, const Allocation *out, uint32_t n, uint32_t before, uint32_t kv_heads,
                     uint32_t shared, uint32_t size, uint32_t capacity, uint32_t group, uint32_t most, uint32_t chunks,
                     uint32_t gated, uint32_t at_once, uint32_t key_kind, uint32_t key_words, uint32_t value_kind, uint32_t value_words) {
    REFUSE_IF(size % 128 || size > 1024 || shared > 16 || gated > 1 || !group || key_kind > KV_Q8 || value_kind > KV_Q8)
    REFUSE_IF(key_words != kv_words(key_kind, size) || value_words != kv_words(value_kind, size))
    REFUSE_IF(!at_once)
    START(queries)
    // A few tokens one after another are faster with the kernels for one.
    if (n <= 3 && (shared == 8 || shared == 16)) at_once = 1;
    uint32_t heads = kv_heads * shared, room = chunks * KEYS, count = (before + n + KEYS - 1) / KEYS;
    if (count > chunks) count = chunks;
    // `weights` and `parts` only have room for `at_once` tokens, so the tokens come in groups. Each group waits for the one before.
    for (uint32_t done = 0; done < n; done += at_once) {
        uint32_t here = n - done < at_once ? n - done : at_once, at = before + done;
        const float *q = F(queries) + (size_t)done * heads * (1 + gated) * size;
        const uint32_t *list = U(chosen) + (size_t)done * (most + 1);
        float *to = F(out) + (size_t)done * heads * size;
        dim3 grid(count, kv_heads, here);
        if (here == 1 && (shared == 8 || shared == 16)) {
#define MATCH_ONE(KIND, SHARED) match_one<KIND, SHARED><<<dim3(count * KEYS / 4, kv_heads), 4 * LANES>>>(q, U(keys), list, F(weights), at + 1, size, capacity, group, room, gated)
#define COLLECT_ONE(KIND, SHARED) collect_one<KIND, SHARED, 16><<<dim3(count, kv_heads, size / 128), 128>>>(U(values), list, F(weights), F(parts), at + 1, size, capacity, group, room, count)
#define OF_KIND(kind, START_ONE)                                                                               \
    if (kind == KV_F32) { if (shared == 8) START_ONE(KV_F32, 8); else START_ONE(KV_F32, 16); }                 \
    else if (kind == KV_F16) { if (shared == 8) START_ONE(KV_F16, 8); else START_ONE(KV_F16, 16); }            \
    else { if (shared == 8) START_ONE(KV_Q8, 8); else START_ONE(KV_Q8, 16); }
            OF_KIND(key_kind, MATCH_ONE)
            soften<<<dim3(heads, 1), 256>>>(list, F(weights), at, heads, group, most, room);
            OF_KIND(value_kind, COLLECT_ONE)
#undef OF_KIND
#undef COLLECT_ONE
#undef MATCH_ONE
            gather<<<dim3(heads, 1), size>>>(F(parts), q, to, heads, size, count, gated);
            continue;
        }
#define MATCH(KIND) match<KIND><<<grid, 256>>>(q, U(keys), list, F(weights), at, heads, shared, size, capacity, group, most, room, gated)
        if (key_kind == KV_F32) MATCH(KV_F32); else if (key_kind == KV_F16) MATCH(KV_F16); else MATCH(KV_Q8);
        soften<<<dim3(heads, here), 256>>>(list, F(weights), at, heads, group, most, room);
#define COLLECT(KIND) collect<KIND><<<grid, size>>>(U(values), list, F(weights), F(parts), at, heads, shared, size, capacity, group, most, room)
        if (value_kind == KV_F32) COLLECT(KV_F32); else if (value_kind == KV_F16) COLLECT(KV_F16); else COLLECT(KV_Q8);
        gather<<<dim3(heads, here), size>>>(F(parts), q, to, heads, size, count, gated);
    }
    return cudaGetLastError();
}

// `x` starts at the float `x_first`.
uint32_t shim_store(const Allocation *x, uint64_t x_first, const Allocation *cache, uint32_t n, uint32_t heads, uint32_t size, uint32_t before, uint32_t capacity,
                    uint32_t kind, uint32_t words) {
    REFUSE_IF(size % 128 || size > 8192 || kind > KV_Q8 || words != kv_words(kind, size))
    START(x)
    dim3 grid(heads, n);
    uint32_t threads = size < 256 ? size : 256;
    if (kind == KV_F32) store_coalesced<KV_F32><<<grid, threads>>>(F(x) + x_first, U(cache), heads, size, before, capacity);
    else if (kind == KV_F16) store_coalesced<KV_F16><<<grid, threads>>>(F(x) + x_first, U(cache), heads, size, before, capacity);
    else store<KV_Q8><<<grid, size / 32>>>(F(x) + x_first, U(cache), heads, size, before, capacity);
    return cudaGetLastError();
}

uint32_t shim_table_gate(const Allocation *keys, const Allocation *queries, const Allocation *values, const Allocation *gated, uint32_t n,
                         uint32_t streams, uint32_t hidden) {
    START(keys)
    table_gate<<<dim3(streams, n), 256>>>(F(keys), F(queries), F(values), F(gated), streams, hidden);
    return cudaGetLastError();
}

uint32_t shim_copy_part(const Allocation *from, uint64_t from_first, const Allocation *to, uint64_t to_first, uint64_t count) {
    START(from)
    copy_part<<<(count + 255) / 256 < 4096 ? (count + 255) / 256 : 4096, 256>>>(F(from) + from_first, F(to) + to_first, count);
    return cudaGetLastError();
}

uint32_t shim_pair_up(const Allocation *own, const Allocation *streams, const Allocation *out, uint32_t n, uint32_t count, uint32_t size) {
    START(own)
    pair_up<<<dim3(count, n), 256>>>(F(own), F(streams), F(out), count, size);
    return cudaGetLastError();
}

uint32_t shim_add(const Allocation *to, const Allocation *from, uint32_t count) {
    START(to)
    add<<<(count + 255) / 256 < 4096 ? (count + 255) / 256 : 4096, 256>>>(F(to), F(from), count);
    return cudaGetLastError();
}

// One block for each vector, or for up to 8 vectors several, unless the halves are so small that a second start would cost more.
uint32_t shim_add_low(
    const Allocation *low, uint64_t a, uint64_t b, uint64_t mid, uint32_t rank, uint32_t columns, const Allocation *x, uint64_t x_first, const Allocation *y, uint64_t y_first,
    uint64_t step, uint32_t first, uint32_t rows, uint32_t count, float scale
) {
    START(y)
    if (rows && count && count <= 8 && (uint64_t)rank * (columns + rows) >= 8192) {
        low_first<<<dim3(rank, count), 256>>>(F(low) + a, F(x) + x_first, F(low) + mid, columns, rank);
        low_then<<<dim3((rows + 255) / 256, count), 256>>>(F(low) + b, F(low) + mid, F(y) + y_first + first, step, rank, rows, scale);
    } else if (rows && count) add_low<<<count, 256>>>(F(low) + a, F(low) + b, F(x) + x_first, F(y) + y_first + first, step, columns, rank, rows, scale);
    return cudaGetLastError();
}

uint32_t shim_steer(const Allocation *y, const Allocation *v, uint64_t v_first, uint32_t rows, uint32_t size, float strength, float center, uint32_t adds) {
    START(y)
    if (rows) steer<<<rows, 256>>>(F(y), F(v) + v_first, size, strength, center, adds);
    return cudaGetLastError();
}

}
