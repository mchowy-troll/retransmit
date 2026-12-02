// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marcin Gluziński
// Integration API: one BF16 weight matrix compressed into the form read by mul_mat_vec.
#pragma once

#include "kernels/mul_mat_vec.cuh"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace retransmit {

// A BF16 weight matrix compressed for mul_mat_vec. All buffers are owned device memory.
struct compressed_weights {
    mmvf_weights weights;   // what mul_mat_vec reads
    encoded_matrix encoded; // payload, index and residual
    lut_entry * lut;        // LUT of weights.path (the expanded LUT for both expanded paths)
    size_t device_bytes;    // device memory held: payload, row_base, group_offset, residual, LUT
};

// raw: rows x k BF16 weights in device memory, row-major (k consecutive weights per row), 4-byte aligned.
// Builds the model, encodes the matrix for the block size of mul_mat_vec and prepares the LUT of path.
// All temporary device memory is released before returning. On any error out is zeroed and nothing is held.
cudaError_t compress_weights(const uint16_t * raw, uint32_t rows, uint32_t k, length_format format, lut_path path,
                             compressed_weights & out, cudaStream_t stream);

// Releases everything held by w and zeroes it; a zeroed structure is released with cudaSuccess.
cudaError_t free_compressed_weights(compressed_weights & w);

} // namespace retransmit
