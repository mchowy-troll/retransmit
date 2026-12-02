// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marcin Gluziński
#include "integration/weights.cuh"

#include "core/encoder.cuh"
#include "core/model.cuh"

#include <cstdint>
#include <new>

namespace retransmit {
namespace {

// Temporary device memory of one compression with the bookkeeping of its peak.
struct temporaries {
    model_workspace workspace{};
    model_output model{};
    uint32_t * chunk = nullptr;
    chunked_encoder encoder{};
    size_t workspace_bytes = 0;
    size_t held = 0;
    size_t peak = 0;

    template <class T> cudaError_t allocate(T ** p, size_t count, size_t * bytes = nullptr) {
        const cudaError_t err = cudaMalloc(reinterpret_cast<void **>(p), count * sizeof(T));
        if (err == cudaSuccess) {
            add(count * sizeof(T));
            if (bytes) {
                *bytes += count * sizeof(T);
            }
        }
        return err;
    }

    void add(size_t bytes) {
        held += bytes;
        peak = held > peak ? held : peak;
    }

    cudaError_t free_workspace() {
        const cudaError_t a = cudaFree(workspace.partitions);
        const cudaError_t b = cudaFree(workspace.histogram);
        workspace = model_workspace{};
        held -= workspace_bytes;
        workspace_bytes = 0;
        return a != cudaSuccess ? a : b;
    }

    ~temporaries() {
        end_chunked_encoding(encoder);
        cudaFree(workspace.partitions);
        cudaFree(workspace.histogram);
        cudaFree(model.stats);
        cudaFree(model.rank_of_pair);
        cudaFree(model.lut);
        cudaFree(chunk);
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

cudaError_t compress_weights(const void * host_raw, uint32_t rows, uint32_t k,
                              size_t max_chunk_bytes, compressed_weights & out, cudaStream_t stream,
                              size_t max_temporary_bytes) {
    out = compressed_weights{};
    const uint64_t pair_count = uint64_t(rows) * k / 2;
    if (!host_raw || rows == 0 || k == 0 || k % 2 != 0 || pair_count > max_pair_count ||
        max_chunk_bytes == 0) {
        return cudaErrorInvalidValue;
    }
    const matrix_shape shape{rows, k, mmvf_block_size(k)};
    const size_t row_bytes = size_t(k) * sizeof(uint16_t);
    const size_t fitting_rows = max_chunk_bytes / row_bytes;
    const uint32_t chunk_rows = fitting_rows == 0 ? 1u : fitting_rows < rows ? uint32_t(fitting_rows) : rows;
    const uint32_t half = k / 2;
    const size_t chunk_bytes = size_t(chunk_rows) * row_bytes;
    const size_t model_bytes = sizeof(model) + size_t(pair_symbols) * sizeof(uint32_t) +
                               size_t(lut_entries) * sizeof(lut_entry);
    const size_t histogram_bytes = (size_t(histogram_partitions) + 1) * pair_symbols * sizeof(uint32_t);
    if (chunk_bytes + model_bytes + histogram_bytes > max_temporary_bytes) {
        return cudaErrorInvalidValue;
    }
    const unsigned char * host = static_cast<const unsigned char *>(host_raw);
    // Copies the portion starting at row first to the portion buffer; returns its row count.
    const auto load = [&](temporaries & t, uint32_t first, uint32_t & portion) {
        portion = rows - first < chunk_rows ? rows - first : chunk_rows;
        return cudaMemcpyAsync(t.chunk, host + size_t(first) * row_bytes, size_t(portion) * row_bytes,
                               cudaMemcpyHostToDevice, stream);
    };

    temporaries t;
    RETRANSMIT_TRY(t.allocate(&t.chunk, size_t(chunk_rows) * half));
    RETRANSMIT_TRY(t.allocate(&t.workspace.partitions, size_t(histogram_partitions) * pair_symbols, &t.workspace_bytes));
    RETRANSMIT_TRY(t.allocate(&t.workspace.histogram, pair_symbols, &t.workspace_bytes));
    RETRANSMIT_TRY(t.allocate(&t.model.stats, 1));
    RETRANSMIT_TRY(t.allocate(&t.model.rank_of_pair, pair_symbols));
    RETRANSMIT_TRY(t.allocate(&t.model.lut, lut_entries));

    // Pass 1: the model histogram.
    RETRANSMIT_TRY(begin_histogram(t.workspace, stream));
    for (uint32_t first = 0, portion = 0; first < rows; first += portion) {
        RETRANSMIT_TRY(load(t, first, portion));
        RETRANSMIT_TRY(add_to_histogram(t.chunk, portion * half, t.workspace, stream));
    }
    RETRANSMIT_TRY(finish_model(t.workspace, uint32_t(pair_count), t.model, stream));
    RETRANSMIT_TRY(cudaStreamSynchronize(stream));
    RETRANSMIT_TRY(t.free_workspace());

    // Pass 2: sizes of the encoded groups; pass 3: packing.
    RETRANSMIT_TRY(begin_chunked_encoding(shape, chunk_rows, t.encoder, out.encoded, max_temporary_bytes - t.held));
    t.add(t.encoder.temporary_bytes);
    for (uint32_t first = 0, portion = 0; first < rows; first += portion) {
        RETRANSMIT_TRY(load(t, first, portion));
        RETRANSMIT_TRY(size_chunk(t.encoder, t.chunk, portion, t.model, out.encoded, stream));
    }
    RETRANSMIT_TRY(allocate_payload(t.encoder, out.encoded, stream));
    for (uint32_t first = 0, portion = 0; first < rows; first += portion) {
        RETRANSMIT_TRY(load(t, first, portion));
        RETRANSMIT_TRY(pack_chunk(t.encoder, t.chunk, portion, t.model, out.encoded, stream));
    }

    RETRANSMIT_TRY(cudaMalloc(reinterpret_cast<void **>(&out.lut), lut_entries * sizeof(lut_entry)));
    RETRANSMIT_TRY(expand_lut(t.model.lut, out.lut, stream));
    RETRANSMIT_TRY(cudaStreamSynchronize(stream));

    out.weights.operand.view = view_of(out.encoded);
    out.weights.operand.lut = out.lut;
    out.weights.shape = shape;
    const uint64_t groups = uint64_t(rows) * shape.threads / lanes;
    out.device_bytes = size_t(out.encoded.payload_words) * sizeof(uint32_t) + (size_t(rows) + 1) * sizeof(uint32_t) +
                       size_t(groups) * sizeof(uint16_t) + size_t(pair_count) * sizeof(uint16_t) +
                       size_t(lut_entries) * sizeof(lut_entry);
    out.peak_temporary_bytes = t.peak;
    return cudaSuccess;
}

cudaError_t free_compressed_weights(compressed_weights & w) {
    cudaError_t first = free_encoded_matrix(w.encoded);
    const cudaError_t err = cudaFree(w.lut);
    if (first == cudaSuccess) {
        first = err;
    }
    w = compressed_weights{};
    return first;
}

cudaError_t compress_experts(const void * host_raw, uint32_t rows, uint32_t k, uint32_t count,
                              size_t max_chunk_bytes, compressed_experts & out, cudaStream_t stream) {
    out = compressed_experts{};
    const uint64_t pairs = uint64_t(rows) * k / 2;
    if (!host_raw || rows == 0 || k == 0 || k % 2 != 0 || pairs > max_pair_count ||
        count == 0 || max_chunk_bytes == 0 || count > SIZE_MAX / (pairs * sizeof(uint32_t))) {
        return cudaErrorInvalidValue;
    }
    out.matrices = new (std::nothrow) compressed_weights[count]{};
    if (!out.matrices) {
        return cudaErrorMemoryAllocation;
    }
    out.experts.count = count;
    out.device_bytes = size_t(count) * sizeof(mmvf_operand);
    cudaError_t err = cudaMalloc(reinterpret_cast<void **>(&out.operands), out.device_bytes);
    const auto * raw = static_cast<const unsigned char *>(host_raw);
    const size_t matrix_bytes = size_t(pairs) * sizeof(uint32_t);
    const size_t temporary_limit = size_t(64) << 20;
    for (uint32_t i = 0; i < count && err == cudaSuccess; ++i) {
        auto & matrix = out.matrices[i];
        err = compress_weights(raw + size_t(i) * matrix_bytes, rows, k, max_chunk_bytes, matrix, stream, temporary_limit);
        if (err == cudaSuccess) {
            out.device_bytes += matrix.device_bytes;
            if (out.peak_temporary_bytes < matrix.peak_temporary_bytes) {
                out.peak_temporary_bytes = matrix.peak_temporary_bytes;
            }
            err = cudaMemcpyAsync(out.operands + i, &matrix.weights.operand, sizeof(mmvf_operand),
                                  cudaMemcpyHostToDevice, stream);
        }
    }
    if (err == cudaSuccess) {
        err = cudaStreamSynchronize(stream);
    }
    if (err != cudaSuccess) {
        free_compressed_experts(out);
        return err;
    }
    out.experts = mmvf_experts{out.operands, count, out.matrices[0].weights.shape};
    return cudaSuccess;
}

cudaError_t free_compressed_experts(compressed_experts & w) {
    cudaError_t first = cudaFree(w.operands);
    for (uint32_t i = 0; i < w.experts.count; ++i) {
        const cudaError_t err = free_compressed_weights(w.matrices[i]);
        if (first == cudaSuccess) {
            first = err;
        }
    }
    delete[] w.matrices;
    w = compressed_experts{};
    return first;
}

} // namespace retransmit
