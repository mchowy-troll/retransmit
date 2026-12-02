// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marcin Gluziński
// Splitting BF16 into a compressible exponent and a raw sign/mantissa residual
// follows the approach of DietGPU (Meta Platforms, Inc. and affiliates), see LICENSES/DietGPU.txt.
#pragma once

#ifndef __CUDACC__
#error "retrANSMIT codec math is device-only; compile with nvcc"
#endif

#include <cstdint>

namespace retransmit {

// Residual layout: bits 0-6 mantissa, bit 7 sign. A pair holds the first weight in the low half.

__device__ __forceinline__ uint32_t bf16_exponent(uint16_t w) {
    return (uint32_t(w) >> 7) & 0xffu;
}

__device__ __forceinline__ uint32_t bf16_residual(uint16_t w) {
    return (uint32_t(w) & 0x7fu) | ((uint32_t(w) >> 8) & 0x80u);
}

__device__ __forceinline__ uint16_t bf16_join(uint32_t exponent, uint32_t residual) {
    return uint16_t(((exponent & 0xffu) << 7) | (residual & 0x7fu) | ((residual & 0x80u) << 8));
}

__device__ __forceinline__ uint32_t bf16_pair_exponents(uint32_t pair) {
    return bf16_exponent(uint16_t(pair)) | (bf16_exponent(uint16_t(pair >> 16)) << 8);
}

__device__ __forceinline__ uint16_t bf16_pair_residual(uint32_t pair) {
    return uint16_t(bf16_residual(uint16_t(pair)) | (bf16_residual(uint16_t(pair >> 16)) << 8));
}

__device__ __forceinline__ uint32_t bf16_pair_join(uint32_t exponents, uint32_t residual) {
    return uint32_t(bf16_join(exponents, residual)) | (uint32_t(bf16_join(exponents >> 8, residual >> 8)) << 16);
}

// Exponent pair at its bit positions in the BF16 pair; bf16_pair_exponent_bits(e) | bf16_pair_residual_bits(r)
// equals bf16_pair_join(e, r).
__device__ __forceinline__ uint32_t bf16_pair_exponent_bits(uint32_t exponents) {
    return ((exponents & 0xffu) << 7) | ((exponents & 0xff00u) << 15);
}

// Residual pair at its sign and mantissa bit positions in the BF16 pair.
__device__ __forceinline__ uint32_t bf16_pair_residual_bits(uint32_t residual) {
    return (residual & 0x7fu) | ((residual & 0x80u) << 8) | ((residual & 0x7f00u) << 8) | ((residual & 0x8000u) << 16);
}

} // namespace retransmit
