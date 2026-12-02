// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marcin Gluziński
#pragma once

#include "core/encoder.cuh"

namespace retransmit {

// Decodes [first_row, first_row + rows) into rows x shape.k consecutive BF16 weights.
// lut is expanded. One block per row; each lane decodes its own stream.
cudaError_t decode_rows(const encoded_view & view, const lut_entry * lut, const matrix_shape & shape,
                        uint32_t first_row, uint32_t rows, void * dst, cudaStream_t stream);

} // namespace retransmit
