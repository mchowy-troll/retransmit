// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marcin Gluziński
#include "core/encoder.cuh"

#include "core/bf16.cuh"

#include <initializer_list>

namespace retransmit {
namespace {

constexpr uint32_t block = 256;
constexpr uint32_t scan_threads = 1024;
constexpr uint32_t max_blocks = 4096;
// A pair costs at most three rANS steps, each emitting at most one 16-bit word.
constexpr uint32_t words_per_pair = 3;

uint32_t grid_for(size_t items) {
    const size_t wanted = (items + block - 1) / block;
    return uint32_t(wanted < max_blocks ? (wanted ? wanted : 1) : max_blocks);
}

__global__ void residual_kernel(const uint32_t * pairs, uint32_t count, uint16_t * residual) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        residual[i] = bf16_pair_residual(pairs[i]);
    }
}

struct stream_encoder {
    uint32_t state;
    uint32_t count;
    uint16_t * words;
    uint32_t capacity;

    __device__ __forceinline__ void push(uint32_t freq, uint32_t cum) {
        require(freq != 0);
        if (state >= (freq << renorm_shift)) {
            require(count < capacity);
            words[count++] = uint16_t(state);
            state >>= 16;
        }
        state = (state / freq) * rans_scale + state % freq + cum;
        require(state < 0x80000000u);
    }
};

// One thread per stream. Columns are encoded from the last to the first so that the decoder reads
// them in their original order; the lane's last column becomes the dense terminal state.
__global__ void encode_kernel(const uint32_t * pairs, uint32_t k, uint32_t rows, uint32_t threads, const model * m,
                              const uint32_t * rank_of_pair, uint16_t * words, uint32_t stride, uint32_t * heads,
                              uint32_t * lengths) {
    const uint32_t warps = threads / lanes;
    const uint32_t streams = rows * warps * lanes;
    const uint32_t half = k / 2;
    const uint32_t iterations = ceil_div(half, threads);
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < streams; i += gridDim.x * blockDim.x) {
        const uint32_t group = i / lanes;
        const uint32_t lane = i % lanes;
        const uint32_t row = group / warps;
        const uint32_t warp = group % warps;
        stream_encoder e{0, 0, words + size_t(i) * stride, stride};
        for (uint32_t it = iterations; it; --it) {
            const uint32_t column = (it - 1) * threads + warp * lanes + lane;
            if (column >= half) {
                continue;
            }
            const uint32_t exponents = bf16_pair_exponents(pairs[size_t(row) * half + column]);
            const uint32_t rank = rank_of_pair[exponents];
            if (column + threads >= half) {
                require(e.state == 0 && e.count == 0);
                e.state = rank < dictionary_size ? rank : dictionary_size + exponents;
                continue;
            }
            if (rank == escape_rank) {
                e.push(m->single_freq[exponents >> 8], m->single_cum[exponents >> 8]);
                e.push(m->single_freq[exponents & 255u], m->single_cum[exponents & 255u]);
            }
            e.push(m->pair_freq[rank], m->pair_cum[rank]);
        }
        const uint32_t length = bit_width(e.state) + 16 * e.count;
        require(length <= 65535);
        heads[i] = e.state;
        lengths[i] = length;
    }
}

// Adaptive search: a few window anchors per short code width, chosen only if the group gets smaller.
__device__ uint32_t plan_group(const uint32_t * lengths, uint32_t lo, uint32_t hi, uint32_t sum, bool adaptive) {
    const uint32_t width = bit_width(hi - lo);
    uint32_t best = lo | (width << 16);
    if (!adaptive) {
        return best;
    }
    uint32_t best_words = ceil_div(plan_header_bits(best, true) + lanes * width + sum, 32);
    const uint32_t escape_bits = bit_width(hi);
    if (width < 2 || !escape_bits) {
        return best;
    }
    for (uint32_t code_bits = 1; code_bits < width && code_bits <= 6; ++code_bits) {
        const uint32_t span = low_mask(code_bits) - 1u;
        const uint32_t mean = sum / lanes;
        const uint32_t mid = mean > span / 2 ? mean - span / 2 : 0;
        const uint32_t anchors[3] = {lo, mid < lo ? lo : mid, hi > span ? hi - span : 0};
#pragma unroll
        for (uint32_t j = 0; j < 3; ++j) {
            const uint32_t base = anchors[j];
            if (base > 2047) {
                continue;
            }
            uint32_t escapes = 0;
            for (uint32_t l = 0; l < lanes; ++l) {
                escapes += window_code(lengths[l], base, code_bits) == low_mask(code_bits);
            }
            const uint32_t words = ceil_div(window_header_bits + lanes * code_bits + escapes * escape_bits + sum, 32);
            if (words < best_words) {
                best_words = words;
                best = window_flag | base | (code_bits << 11) | (escape_bits << 14) | (escapes << 19);
            }
        }
    }
    return best;
}

__global__ void plan_kernel(const uint32_t * lengths, uint32_t groups, bool adaptive, uint32_t * plans,
                            uint32_t * sizes, uint32_t * window_counts) {
    for (uint32_t g = blockIdx.x * blockDim.x + threadIdx.x; g < groups; g += gridDim.x * blockDim.x) {
        const uint32_t * group = lengths + size_t(g) * lanes;
        uint32_t lo = 65535;
        uint32_t hi = 0;
        uint32_t sum = 0;
        for (uint32_t l = 0; l < lanes; ++l) {
            lo = min(lo, group[l]);
            hi = max(hi, group[l]);
            sum += group[l];
        }
        const uint32_t plan = plan_group(group, lo, hi, sum, adaptive);
        plans[g] = plan;
        sizes[g] = ceil_div(plan_header_bits(plan, adaptive) + plan_length_bits(plan) + sum, 32);
        if (plan_is_window(plan)) {
            atomicAdd(window_counts, 1u);
            atomicAdd(window_counts + 1, plan_escapes(plan));
        }
    }
}

// Exclusive prefix sum of the group sizes in one block, chunk by chunk, with the one-past-end
// entry written explicitly; the payload must fit 32-bit word offsets.
__global__ void __launch_bounds__(scan_threads)
offsets_kernel(const uint32_t * sizes, uint32_t groups, uint32_t * offsets) {
    __shared__ uint32_t warp_sums[scan_threads / lanes];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid % lanes;
    const uint32_t warp = tid / lanes;
    uint64_t carry = 0;
    for (uint32_t base = 0; base < groups; base += scan_threads) {
        const uint32_t i = base + tid;
        const uint32_t size = i < groups ? sizes[i] : 0;
        uint32_t inclusive = size;
        for (uint32_t delta = 1; delta < lanes; delta *= 2) {
            const uint32_t previous = __shfl_up_sync(0xffffffffu, inclusive, delta);
            if (lane >= delta) {
                inclusive += previous;
            }
        }
        if (lane == lanes - 1) {
            warp_sums[warp] = inclusive;
        }
        __syncthreads();
        if (warp == 0) {
            uint32_t total = warp_sums[lane];
            for (uint32_t delta = 1; delta < lanes; delta *= 2) {
                const uint32_t previous = __shfl_up_sync(0xffffffffu, total, delta);
                if (lane >= delta) {
                    total += previous;
                }
            }
            warp_sums[lane] = total;
        }
        __syncthreads();
        const uint64_t offset = carry + (warp ? warp_sums[warp - 1] : 0u) + inclusive - size;
        if (i < groups) {
            require(offset <= 0xffffffffu);
            offsets[i] = uint32_t(offset);
        }
        carry += warp_sums[lanes - 1];
        __syncthreads();
    }
    if (tid == 0) {
        require(carry <= 0xffffffffu);
        offsets[groups] = uint32_t(carry);
    }
}

__global__ void verify_offsets(const uint32_t * sizes, const uint32_t * offsets, uint32_t groups) {
    for (uint32_t g = blockIdx.x * blockDim.x + threadIdx.x; g < groups; g += gridDim.x * blockDim.x) {
        const uint32_t a = offsets[g];
        const uint32_t b = offsets[g + 1];
        require(sizes[g] > 0 && b >= a && b - a == sizes[g] && (g != 0 || a == 0));
    }
}

// The packing pass must see the plans and sizes of the sizing pass.
__global__ void verify_plans(const uint32_t * plans, const uint32_t * sizes, const uint32_t * expected_plans,
                             const uint32_t * expected_sizes, uint32_t groups) {
    for (uint32_t g = blockIdx.x * blockDim.x + threadIdx.x; g < groups; g += gridDim.x * blockDim.x) {
        require(plans[g] == expected_plans[g] && sizes[g] == expected_sizes[g]);
    }
}

__device__ __forceinline__ void put_bits(uint32_t * words, uint32_t position, uint32_t count, uint32_t value) {
    if (!count) {
        return;
    }
    require((value & ~low_mask(count)) == 0);
    const uint32_t shift = position & 31u;
    atomicOr(words + (position >> 5), value << shift);
    if (count > 32u - shift) {
        atomicOr(words + (position >> 5) + 1, value >> (32u - shift));
    }
}

// Group layout: header, lane lengths, then the streams in lane order. A stream is its final state
// followed by the renormalisation words, last emitted first.
__global__ void pack_kernel(const uint16_t * words, uint32_t stride, const uint32_t * heads, const uint32_t * lengths,
                            const uint32_t * plans, const uint32_t * offsets, uint32_t groups, bool adaptive,
                            uint32_t * payload) {
    const uint32_t streams = groups * lanes;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < streams; i += gridDim.x * blockDim.x) {
        const uint32_t g = i / lanes;
        const uint32_t lane = i % lanes;
        const uint32_t plan = plans[g];
        const uint32_t length = lengths[i];
        const uint32_t * group = lengths + size_t(g) * lanes;
        uint32_t * dst = payload + offsets[g];
        const uint32_t header = plan_header_bits(plan, adaptive);
        if (lane == 0) {
            put_bits(dst, 0, header, plan_header_word(plan, adaptive));
        }
        uint32_t position = header + plan_length_bits(plan);
        for (uint32_t j = 0; j < lane; ++j) {
            position += group[j];
        }
        if (plan_is_window(plan)) {
            const uint32_t code_bits = plan_code_bits(plan);
            const uint32_t escape_bits = plan_escape_bits(plan);
            const uint32_t base = plan_base(plan);
            const uint32_t code = window_code(length, base, code_bits);
            put_bits(dst, window_header_bits + lane * code_bits, code_bits, code);
            if (code == low_mask(code_bits)) {
                uint32_t rank = 0;
                for (uint32_t j = 0; j < lane; ++j) {
                    rank += window_code(group[j], base, code_bits) == low_mask(code_bits);
                }
                require(rank < plan_escapes(plan));
                put_bits(dst, window_header_bits + lanes * code_bits + rank * escape_bits, escape_bits, length);
            }
        } else {
            const uint32_t width = plan >> 16;
            put_bits(dst, header + lane * width, width, length - (plan & 65535u));
        }
        const uint32_t head = heads[i];
        const uint32_t head_width = bit_width(head);
        put_bits(dst, position, head_width, head);
        position += head_width;
        for (uint32_t j = (length - head_width) / 16; j; --j) {
            put_bits(dst, position, 16, words[size_t(i) * stride + j - 1]);
            position += 16;
        }
        require(position <= 32 * (offsets[g + 1] - offsets[g]));
    }
}

__global__ void index_kernel(const uint32_t * offsets, uint32_t rows, uint32_t warps, uint32_t * row_base,
                             uint16_t * group_offset) {
    for (uint32_t row = blockIdx.x * blockDim.x + threadIdx.x; row < rows; row += gridDim.x * blockDim.x) {
        const uint32_t base = offsets[row * warps];
        row_base[row] = base;
        for (uint32_t w = 0; w < warps; ++w) {
            const uint32_t delta = offsets[row * warps + w] - base;
            require(delta <= 65535);
            group_offset[row * warps + w] = uint16_t(delta);
        }
        if (row == rows - 1) {
            row_base[rows] = offsets[rows * warps];
        }
    }
}

template <class T> cudaError_t allocate(T ** p, size_t count, size_t & bytes) {
    const cudaError_t err = cudaMalloc(reinterpret_cast<void **>(p), count * sizeof(T));
    if (err == cudaSuccess) {
        bytes += count * sizeof(T);
    }
    return err;
}

bool valid_shape(const matrix_shape & shape, length_format format) {
    const uint64_t pair_count = uint64_t(shape.rows) * (shape.k / 2);
    return shape.rows != 0 && shape.k != 0 && shape.k % 2 == 0 && shape.threads >= 32 && shape.threads <= 256 &&
           shape.threads % 32 == 0 && pair_count <= max_pair_count &&
           uint64_t(shape.rows) * shape.threads <= max_pair_count &&
           (format == length_format::fixed || format == length_format::adaptive);
}

uint32_t stride_of(const matrix_shape & shape) {
    return words_per_pair * ((shape.k / 2 + shape.threads - 1) / shape.threads);
}

void release(chunked_encoder & e) {
    for (void * p : {static_cast<void *>(e.words), static_cast<void *>(e.heads), static_cast<void *>(e.lengths),
                     static_cast<void *>(e.chunk_plans), static_cast<void *>(e.chunk_sizes),
                     static_cast<void *>(e.chunk_counts), static_cast<void *>(e.plans), static_cast<void *>(e.sizes),
                     static_cast<void *>(e.offsets), static_cast<void *>(e.counts)}) {
        cudaFree(p);
    }
    e.words = nullptr;
    e.heads = nullptr;
    e.lengths = nullptr;
    e.chunk_plans = nullptr;
    e.chunk_sizes = nullptr;
    e.chunk_counts = nullptr;
    e.plans = nullptr;
    e.sizes = nullptr;
    e.offsets = nullptr;
    e.counts = nullptr;
    e.temporary_bytes = 0;
}

// The next portion of the current pass: rows must be the expected size and out the session's matrix.
bool expected_portion(const chunked_encoder & e, encoding_pass pass, const uint32_t * pairs, uint32_t rows,
                      const model_output & model, const encoded_matrix & out) {
    if (e.pass != pass || !pairs || !model.stats || !model.rank_of_pair || e.next_row >= e.shape.rows) {
        return false;
    }
    const uint32_t remaining = e.shape.rows - e.next_row;
    const uint32_t expected = remaining < e.max_chunk_rows ? remaining : e.max_chunk_rows;
    return rows == expected && out.shape.rows == e.shape.rows && out.shape.k == e.shape.k &&
           out.shape.threads == e.shape.threads && out.format == e.format && out.residual && out.row_base &&
           out.group_offset && (pass != encoding_pass::pack || out.payload);
}

cudaError_t fail(chunked_encoder & e, encoded_matrix & out, cudaError_t err) {
    e.pass = encoding_pass::failed;
    free_encoded_matrix(out);
    return err;
}

#define RETRANSMIT_TRY(call)                \
    do {                                    \
        const cudaError_t err_ = (call);    \
        if (err_ != cudaSuccess) {          \
            return fail(encoder, out, err_); \
        }                                   \
    } while (0)

} // namespace

cudaError_t begin_chunked_encoding(const matrix_shape & shape, length_format format, uint32_t max_chunk_rows,
                                   chunked_encoder & encoder, encoded_matrix & out) {
    out = encoded_matrix{shape, format, 0, 0, 0, nullptr, nullptr, nullptr, nullptr};
    encoder = chunked_encoder{};
    encoder.shape = shape;
    encoder.format = format;
    encoder.pass = encoding_pass::failed;
    if (!valid_shape(shape, format) || max_chunk_rows == 0) {
        return cudaErrorInvalidValue;
    }
    const uint32_t chunk_rows = max_chunk_rows < shape.rows ? max_chunk_rows : shape.rows;
    const uint64_t pair_count = uint64_t(shape.rows) * (shape.k / 2);
    const uint32_t warps = shape.threads / lanes;
    const uint32_t groups = shape.rows * warps;
    const uint32_t chunk_groups = chunk_rows * warps;
    const uint32_t chunk_streams = chunk_groups * lanes;
    size_t out_bytes = 0;
    size_t & bytes = encoder.temporary_bytes;
    cudaError_t err = cudaSuccess;
    const auto step = [&err](cudaError_t e) {
        if (err == cudaSuccess) {
            err = e;
        }
    };
    step(allocate(&out.residual, pair_count, out_bytes));
    step(allocate(&out.row_base, size_t(shape.rows) + 1, out_bytes));
    step(allocate(&out.group_offset, groups, out_bytes));
    step(allocate(&encoder.words, size_t(chunk_streams) * stride_of(shape), bytes));
    step(allocate(&encoder.heads, chunk_streams, bytes));
    step(allocate(&encoder.lengths, chunk_streams, bytes));
    step(allocate(&encoder.chunk_plans, chunk_groups, bytes));
    step(allocate(&encoder.chunk_sizes, chunk_groups, bytes));
    step(allocate(&encoder.chunk_counts, 2, bytes));
    step(allocate(&encoder.plans, groups, bytes));
    step(allocate(&encoder.sizes, groups, bytes));
    step(allocate(&encoder.offsets, size_t(groups) + 1, bytes));
    step(allocate(&encoder.counts, 2, bytes));
    if (err != cudaSuccess) {
        release(encoder);
        free_encoded_matrix(out);
        return err;
    }
    encoder.max_chunk_rows = chunk_rows;
    encoder.next_row = 0;
    encoder.pass = encoding_pass::size;
    return cudaSuccess;
}

cudaError_t size_chunk(chunked_encoder & encoder, const uint32_t * pairs, uint32_t rows, const model_output & model,
                       encoded_matrix & out, cudaStream_t stream) {
    if (!expected_portion(encoder, encoding_pass::size, pairs, rows, model, out)) {
        return fail(encoder, out, cudaErrorInvalidValue);
    }
    const matrix_shape & shape = encoder.shape;
    const uint32_t half = shape.k / 2;
    const uint32_t warps = shape.threads / lanes;
    const uint32_t groups = rows * warps;
    const uint32_t streams = groups * lanes;
    const uint32_t first_group = encoder.next_row * warps;
    const uint32_t pair_count = rows * half;
    if (encoder.next_row == 0) {
        RETRANSMIT_TRY(cudaMemsetAsync(encoder.counts, 0, 2 * sizeof(uint32_t), stream));
        RETRANSMIT_TRY(cudaMemsetAsync(encoder.chunk_counts, 0, 2 * sizeof(uint32_t), stream));
    }
    residual_kernel<<<grid_for(pair_count), block, 0, stream>>>(pairs, pair_count,
                                                                out.residual + size_t(encoder.next_row) * half);
    encode_kernel<<<grid_for(streams), block, 0, stream>>>(pairs, shape.k, rows, shape.threads, model.stats,
                                                           model.rank_of_pair, encoder.words, stride_of(shape),
                                                           encoder.heads, encoder.lengths);
    plan_kernel<<<grid_for(groups), block, 0, stream>>>(encoder.lengths, groups,
                                                        encoder.format == length_format::adaptive,
                                                        encoder.plans + first_group, encoder.sizes + first_group,
                                                        encoder.counts);
    RETRANSMIT_TRY(cudaGetLastError());
    encoder.next_row += rows;
    if (encoder.next_row == shape.rows) {
        encoder.pass = encoding_pass::allocate;
    }
    return cudaSuccess;
}

cudaError_t allocate_payload(chunked_encoder & encoder, encoded_matrix & out, cudaStream_t stream) {
    if (encoder.pass != encoding_pass::allocate || out.payload || !out.row_base || !out.group_offset) {
        return fail(encoder, out, cudaErrorInvalidValue);
    }
    const matrix_shape & shape = encoder.shape;
    const uint32_t warps = shape.threads / lanes;
    const uint32_t groups = shape.rows * warps;
    offsets_kernel<<<1, scan_threads, 0, stream>>>(encoder.sizes, groups, encoder.offsets);
    verify_offsets<<<grid_for(groups), block, 0, stream>>>(encoder.sizes, encoder.offsets, groups);
    RETRANSMIT_TRY(cudaGetLastError());

    uint32_t counts[2] = {};
    RETRANSMIT_TRY(cudaMemcpyAsync(&out.payload_words, encoder.offsets + groups, sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, stream));
    RETRANSMIT_TRY(cudaMemcpyAsync(counts, encoder.counts, sizeof(counts), cudaMemcpyDeviceToHost, stream));
    RETRANSMIT_TRY(cudaStreamSynchronize(stream));
    out.window_groups = counts[0];
    out.window_escapes = counts[1];

    size_t out_bytes = 0;
    RETRANSMIT_TRY(allocate(&out.payload, out.payload_words, out_bytes));
    RETRANSMIT_TRY(cudaMemsetAsync(out.payload, 0, size_t(out.payload_words) * sizeof(uint32_t), stream));
    index_kernel<<<grid_for(shape.rows), block, 0, stream>>>(encoder.offsets, shape.rows, warps, out.row_base,
                                                             out.group_offset);
    RETRANSMIT_TRY(cudaGetLastError());
    encoder.next_row = 0;
    encoder.pass = encoding_pass::pack;
    return cudaSuccess;
}

cudaError_t pack_chunk(chunked_encoder & encoder, const uint32_t * pairs, uint32_t rows, const model_output & model,
                       encoded_matrix & out, cudaStream_t stream) {
    if (!expected_portion(encoder, encoding_pass::pack, pairs, rows, model, out)) {
        return fail(encoder, out, cudaErrorInvalidValue);
    }
    const matrix_shape & shape = encoder.shape;
    const bool adaptive = encoder.format == length_format::adaptive;
    const uint32_t warps = shape.threads / lanes;
    const uint32_t groups = rows * warps;
    const uint32_t streams = groups * lanes;
    const uint32_t first_group = encoder.next_row * warps;
    const uint32_t stride = stride_of(shape);
    encode_kernel<<<grid_for(streams), block, 0, stream>>>(pairs, shape.k, rows, shape.threads, model.stats,
                                                           model.rank_of_pair, encoder.words, stride, encoder.heads,
                                                           encoder.lengths);
    plan_kernel<<<grid_for(groups), block, 0, stream>>>(encoder.lengths, groups, adaptive, encoder.chunk_plans,
                                                        encoder.chunk_sizes, encoder.chunk_counts);
    verify_plans<<<grid_for(groups), block, 0, stream>>>(encoder.chunk_plans, encoder.chunk_sizes,
                                                         encoder.plans + first_group, encoder.sizes + first_group,
                                                         groups);
    pack_kernel<<<grid_for(streams), block, 0, stream>>>(encoder.words, stride, encoder.heads, encoder.lengths,
                                                         encoder.plans + first_group, encoder.offsets + first_group,
                                                         groups, adaptive, out.payload);
    RETRANSMIT_TRY(cudaGetLastError());
    encoder.next_row += rows;
    if (encoder.next_row == shape.rows) {
        RETRANSMIT_TRY(cudaStreamSynchronize(stream));
        encoder.pass = encoding_pass::done;
    }
    return cudaSuccess;
}

cudaError_t end_chunked_encoding(chunked_encoder & encoder) {
    release(encoder);
    encoder = chunked_encoder{};
    encoder.pass = encoding_pass::failed;
    return cudaSuccess;
}

#undef RETRANSMIT_TRY

cudaError_t encode_matrix(const uint32_t * pairs, const matrix_shape & shape, length_format format,
                          const model_output & model, encoded_matrix & out, cudaStream_t stream) {
    out = encoded_matrix{shape, format, 0, 0, 0, nullptr, nullptr, nullptr, nullptr};
    if (!pairs || !model.stats || !model.rank_of_pair || !valid_shape(shape, format)) {
        return cudaErrorInvalidValue;
    }
    chunked_encoder encoder;
    cudaError_t err = begin_chunked_encoding(shape, format, shape.rows, encoder, out);
    if (err == cudaSuccess) {
        err = size_chunk(encoder, pairs, shape.rows, model, out, stream);
    }
    if (err == cudaSuccess) {
        err = allocate_payload(encoder, out, stream);
    }
    if (err == cudaSuccess) {
        err = pack_chunk(encoder, pairs, shape.rows, model, out, stream);
    }
    end_chunked_encoding(encoder);
    return err;
}

cudaError_t free_encoded_matrix(encoded_matrix & m) {
    cudaError_t first = cudaSuccess;
    for (void * p : {static_cast<void *>(m.payload), static_cast<void *>(m.row_base),
                     static_cast<void *>(m.group_offset), static_cast<void *>(m.residual)}) {
        const cudaError_t err = cudaFree(p);
        if (first == cudaSuccess) {
            first = err;
        }
    }
    m.payload = nullptr;
    m.row_base = nullptr;
    m.group_offset = nullptr;
    m.residual = nullptr;
    return first;
}

} // namespace retransmit
