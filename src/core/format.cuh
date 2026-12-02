// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marcin Gluziński
// Bit layout of the compressed stream format shared by the encoder and the decoder.
#pragma once

#ifndef __CUDACC__
#error "retrANSMIT codec math is device-only; compile with nvcc"
#endif

#include <cstdint>

namespace retransmit {

// One group is one warp of one matrix row: 32 independent rANS streams, one per lane.
inline constexpr uint32_t lanes = 32;
// rANS state stays below 2^31; the decoder renormalises with 16-bit words below state_lower.
inline constexpr uint32_t state_lower = 32768;
inline constexpr uint32_t renorm_shift = 21;

__device__ __forceinline__ void require(bool condition) {
    if (!condition) {
        __trap();
    }
}

__device__ __forceinline__ uint32_t bit_width(uint32_t v) {
    return v ? 32u - uint32_t(__clz(v)) : 0u;
}

__device__ __forceinline__ uint32_t low_mask(uint32_t n) {
    return n == 32 ? 0xffffffffu : (1u << n) - 1u;
}

__device__ __forceinline__ uint32_t ceil_div(uint32_t a, uint32_t b) {
    return a / b + (a % b != 0);
}

// Bits are numbered from the least significant bit of word 0 upwards.
__device__ __forceinline__ uint32_t read_bits(const uint32_t * words, uint32_t position, uint32_t count) {
    if (!count) {
        return 0;
    }
    const uint32_t shift = position & 31u;
    uint32_t value = words[position >> 5] >> shift;
    if (count > 32u - shift) {
        value |= words[(position >> 5) + 1] << (32u - shift);
    }
    return value & low_mask(count);
}

// A stream of n bits starts with the final encoder state; its width follows from n alone.
__device__ __forceinline__ uint32_t head_bits(uint32_t n) {
    return n <= 15 ? n : 16 + (n - 16) % 16;
}

// Group header: 16 bits = minimum (11 bits) | width << 11 (4 bits), or
// 32 bits = minimum (15 bits) | 1 << 15 | width << 16.
__device__ __forceinline__ uint32_t group_header_bits(uint32_t lo, uint32_t width) {
    require(lo < 32768 && width <= 16);
    return lo <= 2047 && width <= 15 ? 16 : 32;
}

__device__ __forceinline__ uint32_t group_header_word(uint32_t lo, uint32_t width) {
    return group_header_bits(lo, width) == 16 ? lo | (width << 11) : lo | 32768u | (width << 16);
}

struct group_header {
    uint32_t lo;
    uint32_t width;
    uint32_t bits;
};

__device__ __forceinline__ group_header read_group_header(uint32_t word) {
    if (word & 32768u) {
        return group_header{word & 32767u, word >> 16, 32};
    }
    return group_header{word & 2047u, (word >> 11) & 15u, 16};
}

} // namespace retransmit
