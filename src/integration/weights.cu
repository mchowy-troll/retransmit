// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marcin Gluziński
#include "integration/weights.cuh"

#include "core/encoder.cuh"
#include "core/model.cuh"
#include "hardware/lut.cuh"

#include <cstdint>

namespace retransmit {
namespace {

template <class T> cudaError_t allocate(T ** p, size_t count) {
    return cudaMalloc(reinterpret_cast<void **>(p), count * sizeof(T));
}

// Model buffers needed only while the matrix is compressed.
struct temporaries {
    model_workspace workspace{};
    model_output model{};

    ~temporaries() {
        cudaFree(workspace.partitions);
        cudaFree(workspace.histogram);
        cudaFree(model.stats);
        cudaFree(model.rank_of_pair);
        cudaFree(model.lut);
    }
};

#define RETRANSMIT_TRY(call)                 \
    do {                                     \
        const cudaError_t err_ = (call);     \
        if (err_ != cudaSuccess) {           \
            free_compressed_weights(out);    \
            return err_;                     \
        }                                    \
    } while (0)

} // namespace

cudaError_t compress_weights(const uint16_t * raw, uint32_t rows, uint32_t k, length_format format, lut_path path,
                             compressed_weights & out, cudaStream_t stream) {
    out = compressed_weights{};
    const uint64_t pair_count = uint64_t(rows) * k / 2;
    if (!raw || reinterpret_cast<uintptr_t>(raw) % 4 != 0 || rows == 0 || k == 0 || k % 2 != 0 ||
        pair_count > max_pair_count || (format != length_format::fixed && format != length_format::adaptive) ||
        (path != lut_path::global && path != lut_path::expanded_global && path != lut_path::expanded_texture)) {
        return cudaErrorInvalidValue;
    }
    const uint32_t * pairs = reinterpret_cast<const uint32_t *>(raw);
    const matrix_shape shape{rows, k, mmvf_block_size(k)};

    temporaries t;
    RETRANSMIT_TRY(allocate(&t.workspace.partitions, size_t(histogram_partitions) * pair_symbols));
    RETRANSMIT_TRY(allocate(&t.workspace.histogram, pair_symbols));
    RETRANSMIT_TRY(allocate(&t.model.stats, 1));
    RETRANSMIT_TRY(allocate(&t.model.rank_of_pair, pair_symbols));
    RETRANSMIT_TRY(allocate(&t.model.lut, lut_entries));
    RETRANSMIT_TRY(build_model(pairs, uint32_t(pair_count), t.workspace, t.model, stream));
    RETRANSMIT_TRY(encode_matrix(pairs, shape, format, t.model, out.encoded, stream));

    RETRANSMIT_TRY(allocate(&out.lut, lut_entries));
    if (path == lut_path::global) {
        RETRANSMIT_TRY(cudaMemcpyAsync(out.lut, t.model.lut, lut_entries * sizeof(lut_entry), cudaMemcpyDeviceToDevice,
                                       stream));
    } else {
        RETRANSMIT_TRY(expand_lut(t.model.lut, out.lut, stream));
    }
    if (path == lut_path::expanded_texture) {
        RETRANSMIT_TRY(create_lut_texture(out.lut, &out.weights.operand.lut_texture));
    }
    RETRANSMIT_TRY(cudaStreamSynchronize(stream));

    out.weights.operand.view = view_of(out.encoded);
    out.weights.operand.lut = path == lut_path::expanded_texture ? nullptr : out.lut;
    out.weights.shape = shape;
    out.weights.format = format;
    out.weights.path = path;
    const uint64_t groups = uint64_t(rows) * shape.threads / lanes;
    out.device_bytes = size_t(out.encoded.payload_words) * sizeof(uint32_t) + (size_t(rows) + 1) * sizeof(uint32_t) +
                       size_t(groups) * sizeof(uint16_t) + size_t(pair_count) * sizeof(uint16_t) +
                       size_t(lut_entries) * sizeof(lut_entry);
    return cudaSuccess;
}

cudaError_t free_compressed_weights(compressed_weights & w) {
    cudaError_t first = free_encoded_matrix(w.encoded);
    if (w.weights.operand.lut_texture) {
        const cudaError_t err = destroy_lut_texture(w.weights.operand.lut_texture);
        if (first == cudaSuccess) {
            first = err;
        }
    }
    const cudaError_t err = cudaFree(w.lut);
    if (first == cudaSuccess) {
        first = err;
    }
    w = compressed_weights{};
    return first;
}

} // namespace retransmit
