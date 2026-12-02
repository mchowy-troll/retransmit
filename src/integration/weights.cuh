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
    mmvf_weights weights;         // what mul_mat_vec reads
    encoded_matrix encoded;       // payload, index and residual
    lut_entry * lut;              // expanded LUT
    size_t device_bytes;          // device memory held: payload, row_base, group_offset, residual, LUT
    size_t peak_temporary_bytes;  // largest sum of temporary device allocations held at the same time
};

struct compressed_experts {
    compressed_weights * matrices; // owned host metadata and device allocations, one per expert
    mmvf_operand * operands;      // owned device table
    mmvf_experts experts;         // what mul_mat_vec_experts reads
    size_t device_bytes;
    size_t peak_temporary_bytes;
};

// host_raw: rows x k BF16 weights in host memory, row-major (k consecutive weights per row). The matrix is
// copied to the device in portions of max(1, max_chunk_bytes / (2 k)) rows through one portion buffer, three
// times: for the model histogram, for sizing the encoding and for packing it; the raw matrix is never on the
// device as a whole. Then the expanded LUT is prepared. All temporary device memory is released before
// returning. On any error out is zeroed and nothing is held.
cudaError_t compress_weights(const void * host_raw, uint32_t rows, uint32_t k,
                              size_t max_chunk_bytes, compressed_weights & out, cudaStream_t stream,
                              size_t max_temporary_bytes = SIZE_MAX);

// Releases everything held by w and zeroes it; a zeroed structure is released with cudaSuccess.
cudaError_t free_compressed_weights(compressed_weights & w);

// Compress count consecutive row-major BF16 matrices. Temporary device memory is limited to 64 MiB.
cudaError_t compress_experts(const void * host_raw, uint32_t rows, uint32_t k, uint32_t count,
                              size_t max_chunk_bytes, compressed_experts & out, cudaStream_t stream);
cudaError_t free_compressed_experts(compressed_experts & w);

} // namespace retransmit
