// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marcin Gluziński
#pragma once

#ifndef __CUDACC__
#error "retrANSMIT codec math is device-only; compile with nvcc"
#endif

#include <cuda_runtime.h>

#include <cstdint>

namespace retransmit {

// P10 rANS model: probabilities are integers summing to rans_scale.
inline constexpr uint32_t rans_scale = 1024;
inline constexpr uint32_t dictionary_size = 128;
inline constexpr uint32_t escape_rank = dictionary_size;
inline constexpr uint32_t escape_symbol = 0x10000u;
inline constexpr uint32_t pair_symbols = 65536;
inline constexpr uint32_t single_symbols = 256;
inline constexpr uint32_t histogram_partitions = 32;
inline constexpr uint32_t max_pair_count = 0x7fffffffu;

// LUT layout: single-exponent table, pair table, then one terminal entry per dictionary rank.
inline constexpr uint32_t lut_single_base = 0;
inline constexpr uint32_t lut_pair_base = rans_scale;
inline constexpr uint32_t lut_terminal_base = 2 * rans_scale;
inline constexpr uint32_t lut_entries = 2 * rans_scale + dictionary_size;

// fd = frequency | (slot offset within the symbol's interval) << 11.
struct lut_entry {
    uint32_t fd;
    uint32_t symbol;
};
static_assert(sizeof(lut_entry) == 8, "lut_entry must be 8 bytes");

struct model {
    uint32_t single_freq[single_symbols];
    uint32_t single_cum[single_symbols];
    uint32_t pair_freq[dictionary_size + 1];
    uint32_t pair_cum[dictionary_size + 1];
    uint32_t pair_keys[dictionary_size];
    uint32_t dictionary_hits;
};

// Device buffers owned by the caller. The workspace is overwritten.
struct model_workspace {
    uint32_t * partitions; // histogram_partitions * pair_symbols
    uint32_t * histogram;  // pair_symbols
};

struct model_output {
    model * stats;
    uint32_t * rank_of_pair; // pair_symbols entries: dictionary rank or escape_rank
    lut_entry * lut;         // lut_entries
};

// Builds the model of one matrix from its BF16 weights viewed as pairs. Host code only launches kernels.
// build_model is begin_histogram, add_to_histogram over all pairs and finish_model.
cudaError_t build_model(const uint32_t * pairs, uint32_t pair_count, const model_workspace & workspace,
                        const model_output & output, cudaStream_t stream);

// The same model from the pairs of a matrix given in portions: begin_histogram clears the workspace,
// add_to_histogram counts one portion (counts add up across calls), finish_model builds the model of
// total_pair_count pairs, which must equal the sum of the portions.
cudaError_t begin_histogram(const model_workspace & workspace, cudaStream_t stream);
cudaError_t add_to_histogram(const uint32_t * pairs, uint32_t pair_count, const model_workspace & workspace,
                             cudaStream_t stream);
cudaError_t finish_model(const model_workspace & workspace, uint32_t total_pair_count, const model_output & output,
                         cudaStream_t stream);

// Moves pair exponents to their BF16 bit positions; lut and expanded are distinct device buffers.
cudaError_t expand_lut(const lut_entry * lut, lut_entry * expanded, cudaStream_t stream);

} // namespace retransmit
