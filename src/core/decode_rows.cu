// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marcin Gluziński
#include "core/decode_rows.cuh"

namespace retransmit {
namespace {

__global__ void __launch_bounds__(256)
decode_rows_kernel(encoded_view view, const lut_entry * lut, uint32_t first_row, uint32_t k, uint32_t * dst) {
    const uint32_t row = first_row + blockIdx.x;
    const uint32_t ncols2 = k / 2;
    const uint32_t threads = blockDim.x;
    const uint32_t tid = threadIdx.x;
    const uint16_t * residual_row = view.residual + size_t(row) * ncols2;
    uint32_t * dst_row = dst + size_t(blockIdx.x) * ncols2;
    stream_reader r = open_stream(view, row, threads, tid);
    for (uint32_t col2 = tid; col2 < ncols2; col2 += threads) {
        dst_row[col2] = decode_pair(r, lut, residual_row, col2, ncols2, threads);
    }
    close_stream(r);
}

} // namespace

cudaError_t decode_rows(const encoded_view & view, const lut_entry * lut, const matrix_shape & shape,
                        uint32_t first_row, uint32_t rows, void * dst, cudaStream_t stream) {
    if (!lut || !dst || reinterpret_cast<uintptr_t>(dst) % alignof(uint32_t) != 0 || !rows ||
        first_row > shape.rows || rows > shape.rows - first_row || !shape.k || shape.k % 2 != 0 ||
        shape.threads < lanes || shape.threads > 256 || shape.threads % lanes != 0) {
        return cudaErrorInvalidValue;
    }
    decode_rows_kernel<<<rows, shape.threads, 0, stream>>>(view, lut, first_row, shape.k, static_cast<uint32_t *>(dst));
    return cudaGetLastError();
}

} // namespace retransmit
