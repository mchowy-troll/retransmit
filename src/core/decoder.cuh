// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marcin Gluziński
// Device-side decoder: every lane of a group decodes its own stream, in the original column order.
#pragma once

#include "core/bf16.cuh"
#include "core/format.cuh"
#include "core/model.cuh"

#include <cstdint>

namespace retransmit {

// Device pointers of one encoded matrix.
struct encoded_view {
    const uint32_t * payload;
    const uint32_t * row_base;     // rows + 1 entries, in payload words
    const uint16_t * group_offset; // one per group, in payload words relative to row_base
    const uint16_t * residual;     // one per pair: sign/mantissa bytes of both weights
    uint32_t payload_words;
};

struct stream_reader {
    const uint32_t * data;
    uint32_t position;
    uint32_t end;
    uint32_t state;
};

__device__ __forceinline__ uint32_t take_bits(stream_reader & r, uint32_t count) {
    require(r.position <= r.end && count <= r.end - r.position);
    const uint32_t value = read_bits(r.data, r.position, count);
    r.position += count;
    return value;
}

__device__ __forceinline__ uint32_t decode_step(stream_reader & r, lut_entry e) {
    r.state = (e.fd & 2047u) * (r.state >> 10) + (e.fd >> 11);
    if (r.state < state_lower && r.position < r.end) {
        require(r.state > 0);
        r.state = (r.state << 16) | take_bits(r, 16);
    }
    return e.symbol;
}

// All lanes exchange the prefetched words before any lane takes the global fallback.
template <bool allow_fallback>
__device__ __forceinline__ uint32_t read_open_bits(const uint32_t * data, uint32_t prefetched, uint32_t position,
                                                   uint32_t count) {
    const uint32_t word = position >> 5;
    const uint32_t shift = position & 31u;
    uint32_t lo = __shfl_sync(0xffffffffu, prefetched, word & 31u);
    uint32_t hi = __shfl_sync(0xffffffffu, prefetched, (word + 1) & 31u);
    if constexpr (allow_fallback) {
        if (count && word >= lanes) {
            lo = data[word];
        }
        if (count > 32u - shift && word + 1 >= lanes) {
            hi = data[word + 1];
        }
    }
    return __funnelshift_r(lo, hi, shift) & low_mask(count);
}

// Opens the stream of lane threadIdx % 32 in group (row, threadIdx / 32). All 32 lanes of the warp
// must call it together. threads is the block size the matrix was encoded for.
__device__ __forceinline__ stream_reader open_stream(const encoded_view & v, uint32_t row, uint32_t threads,
                                                     uint32_t tid) {
    const uint32_t lane = tid & 31u;
    const uint32_t group = row * (threads / lanes) + tid / lanes;
    const uint32_t base = v.row_base[row];
    const uint32_t offset = v.group_offset[group];
    require(base < v.payload_words && offset < v.payload_words - base);
    const uint32_t available = v.payload_words - base - offset;
    const uint32_t * data = v.payload + base + offset;
    const uint32_t prefetched = lane < available ? data[lane] : 0;
    const group_header header = read_group_header(__shfl_sync(0xffffffffu, prefetched, 0));
    require(header.width <= 16);
    const uint32_t body = header.bits + lanes * header.width;
    require(((body - 1) >> 5) < available);
    // At most 17 words hold the header and all 32 length fields.
    const uint32_t length = header.lo +
        read_open_bits<false>(data, prefetched, header.bits + lane * header.width, header.width);
    uint32_t inclusive = length;
    for (uint32_t delta = 1; delta < lanes; delta *= 2) {
        const uint32_t previous = __shfl_up_sync(0xffffffffu, inclusive, delta);
        if (lane >= delta) {
            inclusive += previous;
        }
    }
    const uint32_t start = body + inclusive - length;
    stream_reader r{data, start, start + length, 0};
    const uint32_t head = head_bits(length);
    require(!length || ((r.end - 1) >> 5) < available);
    require(r.position <= r.end && head <= r.end - r.position);
    r.state = read_open_bits<true>(data, prefetched, start, head);
    r.position += head;
    require(bit_width(r.state) == head);
    return r;
}

// BF16 exponent bits of every pair of the lane except its last one.
__device__ __forceinline__ uint32_t decode_exponent_bits(stream_reader & r, const lut_entry * lut) {
    uint32_t symbol = decode_step(r, lut[lut_pair_base + (r.state & (rans_scale - 1))]);
    if (symbol == escape_symbol) {
        const uint32_t lo = decode_step(r, lut[lut_single_base + (r.state & (rans_scale - 1))]);
        const uint32_t hi = decode_step(r, lut[lut_single_base + (r.state & (rans_scale - 1))]);
        symbol = bf16_pair_exponent_bits(lo | (hi << 8));
    }
    return symbol;
}

// BF16 exponent bits of the lane's last pair, held densely in the remaining state.
__device__ __forceinline__ uint32_t decode_terminal_bits(stream_reader & r, const lut_entry * lut) {
    require(r.position == r.end && r.state < dictionary_size + pair_symbols);
    const uint32_t seed = r.state;
    r.state = 0;
    return seed < dictionary_size ? lut[lut_terminal_base + seed].symbol
                                  : bf16_pair_exponent_bits(seed - dictionary_size);
}

__device__ __forceinline__ uint32_t decode_pair_exponent_bits(stream_reader & r, const lut_entry * lut, bool last) {
    return last ? decode_terminal_bits(r, lut) : decode_exponent_bits(r, lut);
}

// BF16 bits of the pair at col2 in the lane's stream, first weight in the low half.
__device__ __forceinline__ uint32_t decode_pair(stream_reader & r, const lut_entry * lut, const uint16_t * residual_row,
                                               uint32_t col2, uint32_t ncols2, uint32_t threads) {
    const uint32_t exponent_bits = decode_pair_exponent_bits(r, lut, col2 + threads >= ncols2);
    return exponent_bits | bf16_pair_residual_bits(residual_row[col2]);
}

__device__ __forceinline__ void close_stream(const stream_reader & r) {
    require(r.state == 0 && r.position == r.end);
}

} // namespace retransmit
