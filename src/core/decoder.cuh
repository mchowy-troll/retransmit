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
};

// LUT read through ordinary global or shared memory.
struct memory_lut {
    const lut_entry * table;

    __device__ __forceinline__ lut_entry operator()(uint32_t index) const {
        return table[index];
    }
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

// Opens the stream of lane threadIdx % 32 in group (row, threadIdx / 32). All 32 lanes of the warp
// must call it together. threads is the block size the matrix was encoded for.
template <bool Adaptive>
__device__ __forceinline__ stream_reader open_stream(const encoded_view & v, uint32_t row, uint32_t threads,
                                                     uint32_t tid) {
    const uint32_t lane = tid & 31u;
    const uint32_t group = row * (threads / lanes) + tid / lanes;
    const uint32_t * data = v.payload + v.row_base[row] + v.group_offset[group];
    const group_header header = read_group_header(data[0]);
    require(header.width <= 16);
    uint32_t length;
    uint32_t body = header.bits + lanes * header.width;
    if (Adaptive && header.bits == 16 && header.width == 15) {
        const uint32_t control = read_bits(data, 16, 8);
        const uint32_t code_bits = (control & 7u) + 1u;
        const uint32_t escape_bits = ((control >> 3) & 15u) + 1u;
        require((control & 128u) == 0 && code_bits <= 6);
        const uint32_t code = read_bits(data, window_header_bits + lane * code_bits, code_bits);
        const bool escaped = code == low_mask(code_bits);
        const uint32_t escapes = __ballot_sync(0xffffffffu, escaped);
        const uint32_t rank = __popc(escapes & ((1u << lane) - 1u));
        const uint32_t extension = window_header_bits + lanes * code_bits;
        body = extension + __popc(escapes) * escape_bits;
        length = escaped ? read_bits(data, extension + rank * escape_bits, escape_bits) : header.lo + code;
    } else {
        length = header.lo + read_bits(data, header.bits + lane * header.width, header.width);
    }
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
    r.state = take_bits(r, head);
    require(bit_width(r.state) == head);
    return r;
}

// Exponent pair of every column of the lane except its last one.
template <class Lut> __device__ __forceinline__ uint32_t decode_exponents(stream_reader & r, const Lut & lut) {
    uint32_t symbol = decode_step(r, lut(lut_pair_base + (r.state & (rans_scale - 1))));
    if (symbol == escape_symbol) {
        const uint32_t lo = decode_step(r, lut(lut_single_base + (r.state & (rans_scale - 1))));
        const uint32_t hi = decode_step(r, lut(lut_single_base + (r.state & (rans_scale - 1))));
        symbol = lo | (hi << 8);
    }
    return symbol;
}

// Exponent pair of the lane's last column, held densely in the remaining state.
template <class Lut> __device__ __forceinline__ uint32_t decode_terminal(stream_reader & r, const Lut & lut) {
    require(r.position == r.end && r.state < dictionary_size + pair_symbols);
    const uint32_t seed = r.state;
    r.state = 0;
    return seed < dictionary_size ? lut(lut_terminal_base + seed).symbol : seed - dictionary_size;
}

// decode_exponents for an expanded LUT (hardware/lut.cuh): the pair as bf16_pair_exponent_bits.
template <class Lut> __device__ __forceinline__ uint32_t decode_exponent_bits(stream_reader & r, const Lut & lut) {
    uint32_t symbol = decode_step(r, lut(lut_pair_base + (r.state & (rans_scale - 1))));
    if (symbol == escape_symbol) {
        const uint32_t lo = decode_step(r, lut(lut_single_base + (r.state & (rans_scale - 1))));
        const uint32_t hi = decode_step(r, lut(lut_single_base + (r.state & (rans_scale - 1))));
        symbol = bf16_pair_exponent_bits(lo | (hi << 8));
    }
    return symbol;
}

// decode_terminal for an expanded LUT: the pair as bf16_pair_exponent_bits.
template <class Lut> __device__ __forceinline__ uint32_t decode_terminal_bits(stream_reader & r, const Lut & lut) {
    require(r.position == r.end && r.state < dictionary_size + pair_symbols);
    const uint32_t seed = r.state;
    r.state = 0;
    return seed < dictionary_size ? lut(lut_terminal_base + seed).symbol
                                  : bf16_pair_exponent_bits(seed - dictionary_size);
}

__device__ __forceinline__ void close_stream(const stream_reader & r) {
    require(r.state == 0 && r.position == r.end);
}

} // namespace retransmit
