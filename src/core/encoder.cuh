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
// encode_matrix is a chunked encoding with a single portion holding all rows.
cudaError_t encode_matrix(const uint32_t * pairs, const matrix_shape & shape, length_format format,
                          const model_output & model, encoded_matrix & out, cudaStream_t stream);

enum class encoding_pass : uint32_t { size = 0, allocate = 1, pack = 2, done = 3, failed = 4 };

// State of a chunked encoding. The portion buffers hold max_chunk_rows rows; the per-group buffers hold
// 12 bytes per group of the matrix (plan, size, offset) plus one offset. Nothing else is proportional to
// the matrix. All buffers are device memory owned by the session.
struct chunked_encoder {
    matrix_shape shape;
    length_format format;
    uint32_t max_chunk_rows;
    uint32_t next_row;      // first row of the next portion of the current pass
    encoding_pass pass;
    size_t temporary_bytes; // device bytes held by the buffers below
    uint16_t * words;       // portion: renormalisation words of every stream
    uint32_t * heads;       // portion: final states
    uint32_t * lengths;     // portion: stream lengths in bits
    uint32_t * chunk_plans; // portion: plans and sizes recomputed by the packing pass
    uint32_t * chunk_sizes;
    uint32_t * chunk_counts; // window counters of the packing pass (not used)
    uint32_t * plans;       // matrix: plan of every group, from the sizing pass
    uint32_t * sizes;       // matrix: size in words of every group, from the sizing pass
    uint32_t * offsets;     // matrix: first word of every group, plus the payload size
    uint32_t * counts;      // window groups and escapes, counted by the sizing pass
};

// Chunked encoding of one matrix with a model built for it. The matrix is given twice, portion by portion:
// size_chunk for rows 0, max_chunk_rows, 2 * max_chunk_rows, ... (every portion has max_chunk_rows rows
// except a shorter last one), then allocate_payload, then pack_chunk for the same portions in the same order.
// pairs points to the rows x k / 2 pairs of the portion. After the last pack_chunk out is complete.
// begin_chunked_encoding allocates out except its payload and the session buffers. A call out of order or
// with a wrong portion size returns cudaErrorInvalidValue. On any error out is released and the session
// fails; end_chunked_encoding releases the session buffers in every state and never touches out.
cudaError_t begin_chunked_encoding(const matrix_shape & shape, length_format format, uint32_t max_chunk_rows,
                                   chunked_encoder & encoder, encoded_matrix & out);
cudaError_t size_chunk(chunked_encoder & encoder, const uint32_t * pairs, uint32_t rows, const model_output & model,
                       encoded_matrix & out, cudaStream_t stream);
cudaError_t allocate_payload(chunked_encoder & encoder, encoded_matrix & out, cudaStream_t stream);
cudaError_t pack_chunk(chunked_encoder & encoder, const uint32_t * pairs, uint32_t rows, const model_output & model,
                       encoded_matrix & out, cudaStream_t stream);
cudaError_t end_chunked_encoding(chunked_encoder & encoder);

cudaError_t free_encoded_matrix(encoded_matrix & m);

} // namespace retransmit
