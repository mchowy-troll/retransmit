// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marcin Gluziński
#pragma once

#include "core/decoder.cuh"
#include "core/format.cuh"
#include "core/model.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace retransmit {

// rows x k BF16 weights stored as rows x k/2 pairs; threads is the block size of the consuming
// kernel (one block per row, 32 to 256 threads in steps of 32). Lane t of the block owns the pair
// columns t, t + threads, t + 2 * threads, ...
struct matrix_shape {
    uint32_t rows;
    uint32_t k;
    uint32_t threads;
};

// Device buffers allocated by encode_matrix and released by free_encoded_matrix.
struct encoded_matrix {
    matrix_shape shape;
    length_format format;
    uint32_t payload_words;
    uint32_t window_groups;
    uint32_t window_escapes;
    uint32_t * payload;
    uint32_t * row_base;
    uint16_t * group_offset;
    uint16_t * residual;
};

inline encoded_view view_of(const encoded_matrix & m) {
    return encoded_view{m.payload, m.row_base, m.group_offset, m.residual};
}

// Encodes one matrix with a model built for it by build_model. Host code only allocates memory,
// launches kernels and reads the payload size and window counts computed on the GPU.
cudaError_t encode_matrix(const uint32_t * pairs, const matrix_shape & shape, length_format format,
                          const model_output & model, encoded_matrix & out, cudaStream_t stream);

cudaError_t free_encoded_matrix(encoded_matrix & m);

} // namespace retransmit
