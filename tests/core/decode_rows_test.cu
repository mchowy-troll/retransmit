// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marcin Gluziński
#include "core/decode_rows.cuh"

#include <algorithm>
#include <cstdio>
#include <limits>

namespace {

using retransmit::matrix_shape;
constexpr uint32_t guard = 0xa5a5a5a5u;

__global__ void generate(uint32_t * pairs, uint32_t count) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        // The first 32768 pairs span every BF16 bit pattern, in a permuted order.
        const uint32_t lo = (2 * i * 40503u + 17u) & 0xffffu;
        const uint32_t hi = ((2 * i + 1) * 40503u + 17u) & 0xffffu;
        pairs[i] = lo | (hi << 16);
    }
}

__global__ void compare(const uint32_t * raw, const uint32_t * dst, size_t first, size_t count, size_t row_pairs,
                        unsigned int * errors) {
    const size_t end = row_pairs + count;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < end + row_pairs; i += gridDim.x * blockDim.x) {
        const uint32_t expected = i < row_pairs || i >= end ? guard : raw[first + i - row_pairs];
        if (dst[i] != expected) {
            atomicAdd(errors, 1u);
        }
    }
}

#define RETRANSMIT_CHECK(call)                                                                              \
    do {                                                                                                    \
        const cudaError_t err_ = (call);                                                                    \
        if (err_ != cudaSuccess) {                                                                          \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); \
            return false;                                                                                   \
        }                                                                                                   \
    } while (0)

bool run(const matrix_shape & shape, bool & pass) {
    const uint32_t row_pairs = shape.k / 2;
    const uint32_t count = shape.rows * row_pairs;
    uint32_t * raw = nullptr;
    uint32_t * dst = nullptr;
    unsigned int * errors = nullptr;
    retransmit::model_workspace workspace{};
    retransmit::model_output model{};
    retransmit::lut_entry * lut = nullptr;
    retransmit::encoded_matrix encoded{};

    RETRANSMIT_CHECK(cudaMalloc(&raw, size_t(count) * sizeof(*raw)));
    RETRANSMIT_CHECK(cudaMalloc(&dst, (size_t(shape.rows) + 2) * row_pairs * sizeof(*dst)));
    RETRANSMIT_CHECK(cudaMalloc(&errors, sizeof(*errors)));
    RETRANSMIT_CHECK(cudaMalloc(&workspace.partitions,
                                size_t(retransmit::histogram_partitions) * retransmit::pair_symbols * sizeof(uint32_t)));
    RETRANSMIT_CHECK(cudaMalloc(&workspace.histogram, retransmit::pair_symbols * sizeof(uint32_t)));
    RETRANSMIT_CHECK(cudaMalloc(&model.stats, sizeof(*model.stats)));
    RETRANSMIT_CHECK(cudaMalloc(&model.rank_of_pair, retransmit::pair_symbols * sizeof(uint32_t)));
    RETRANSMIT_CHECK(cudaMalloc(&model.lut, retransmit::lut_entries * sizeof(*model.lut)));
    RETRANSMIT_CHECK(cudaMalloc(&lut, retransmit::lut_entries * sizeof(*lut)));

    generate<<<256, 256>>>(raw, count);
    RETRANSMIT_CHECK(cudaGetLastError());
    RETRANSMIT_CHECK(retransmit::build_model(raw, count, workspace, model, nullptr));
    RETRANSMIT_CHECK(retransmit::encode_matrix(raw, shape, model, encoded, nullptr));
    RETRANSMIT_CHECK(retransmit::expand_lut(model.lut, lut, nullptr));

    const uint32_t third = shape.rows / 3;
    const uint32_t ranges[][2] = {{0, shape.rows}, {0, 1}, {shape.rows - 1, 1}, {third, std::max(1u, third)}};
    for (const auto & range : ranges) {
        const uint32_t first = range[0];
        const uint32_t rows = range[1];
        RETRANSMIT_CHECK(cudaMemset(dst, 0xa5, (size_t(rows) + 2) * row_pairs * sizeof(*dst)));
        RETRANSMIT_CHECK(cudaMemset(errors, 0, sizeof(*errors)));
        RETRANSMIT_CHECK(retransmit::decode_rows(retransmit::view_of(encoded), lut, shape, first, rows,
                                                dst + row_pairs, nullptr));
        compare<<<256, 256>>>(raw, dst, size_t(first) * row_pairs, size_t(rows) * row_pairs, row_pairs, errors);
        RETRANSMIT_CHECK(cudaGetLastError());
        unsigned int mismatches = 0;
        RETRANSMIT_CHECK(cudaMemcpy(&mismatches, errors, sizeof(mismatches), cudaMemcpyDeviceToHost));
        std::printf("DECODE_ROWS_%s %u %u %u %u\n", mismatches == 0 ? "PASS" : "FAIL", shape.rows, shape.k, first, rows);
        pass = pass && mismatches == 0;
    }

    RETRANSMIT_CHECK(retransmit::free_encoded_matrix(encoded));
    RETRANSMIT_CHECK(cudaFree(lut));
    RETRANSMIT_CHECK(cudaFree(model.lut));
    RETRANSMIT_CHECK(cudaFree(model.rank_of_pair));
    RETRANSMIT_CHECK(cudaFree(model.stats));
    RETRANSMIT_CHECK(cudaFree(workspace.histogram));
    RETRANSMIT_CHECK(cudaFree(workspace.partitions));
    RETRANSMIT_CHECK(cudaFree(errors));
    RETRANSMIT_CHECK(cudaFree(dst));
    RETRANSMIT_CHECK(cudaFree(raw));
    return true;
}

bool rejects() {
    const retransmit::encoded_view view{};
    const auto * lut = reinterpret_cast<const retransmit::lut_entry *>(16);
    auto * dst = reinterpret_cast<void *>(32);
    const matrix_shape shape{4, 64, 32};
    const auto invalid = [&](const retransmit::lut_entry * table, const matrix_shape & dims, uint32_t first,
                             uint32_t rows, void * output) {
        return retransmit::decode_rows(view, table, dims, first, rows, output, nullptr) == cudaErrorInvalidValue;
    };
    const struct {
        const char * name;
        bool ok;
    } cases[] = {
        {"null_lut", invalid(nullptr, shape, 0, 1, dst)},
        {"null_dst", invalid(lut, shape, 0, 1, nullptr)},
        {"unaligned_dst", invalid(lut, shape, 0, 1, reinterpret_cast<void *>(34))},
        {"zero_rows", invalid(lut, shape, 0, 0, dst)},
        {"row_range", invalid(lut, shape, 3, 2, dst) &&
                      invalid(lut, shape, std::numeric_limits<uint32_t>::max(), 2, dst)},
        {"invalid_k", invalid(lut, {4, 0, 32}, 0, 1, dst) && invalid(lut, {4, 63, 32}, 0, 1, dst)},
        {"invalid_threads", invalid(lut, {4, 64, 0}, 0, 1, dst) && invalid(lut, {4, 64, 48}, 0, 1, dst) &&
                            invalid(lut, {4, 64, 288}, 0, 1, dst)},
    };
    bool pass = cudaDeviceSynchronize() == cudaSuccess;
    for (const auto & test : cases) {
        std::printf("DECODE_ROWS_REJECT_%s %s\n", test.ok ? "PASS" : "FAIL", test.name);
        pass = pass && test.ok;
    }
    return pass;
}

} // namespace

int main() {
    const matrix_shape shapes[] = {{1, 2, 32}, {3, 96, 64}, {32, 2560, 256}, {257, 4096, 256},
                                   {64, 9216, 256}, {1024, 2560, 160}};
    bool pass = true;
    for (const matrix_shape & shape : shapes) {
        if (!run(shape, pass)) {
            return 2;
        }
    }
    const bool rejected = rejects();
    return pass && rejected ? 0 : 1;
}
