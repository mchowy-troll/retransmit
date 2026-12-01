// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marcin Gluziński
// GPU round trip of src/core/encoder.cu and src/core/decoder.cuh in both length formats:
// every weight decodes bit-exactly, the index is consistent, every group ends exactly where its
// streams end and all padding bits are zero, encoding is deterministic, bad shapes are rejected.
#include "core/bf16.cuh"
#include "core/decoder.cuh"
#include "core/encoder.cuh"
#include "core/model.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <initializer_list>

namespace {

using retransmit::encoded_matrix;
using retransmit::encoded_view;
using retransmit::length_format;
using retransmit::matrix_shape;

enum Check : int { kMismatch, kTailBits, kIndex, kRebuild, kCheckCount };

__device__ __forceinline__ uint32_t mix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

enum Dataset : int { kConcentrated, kUniform, kOutlier, kFew, kConstant, kAllBf16 };

__device__ __forceinline__ uint32_t weight(uint32_t h, uint32_t exponent) {
    return (h & 0x807fu) | (exponent << 7);
}

__global__ void generate(uint32_t * pairs, uint32_t count, uint32_t half, int dataset) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        const uint32_t a = mix(i * 2u + 1u);
        const uint32_t b = mix(i * 2u + 2u);
        const uint32_t column = i % half;
        uint32_t lo = 0;
        uint32_t hi = 0;
        switch (dataset) {
            case kConcentrated:
                lo = weight(a, a % 7u == 0 ? 110u + (a >> 8) % 21u : 124u);
                hi = weight(b, b % 7u == 0 ? 110u + (b >> 8) % 21u : 124u);
                break;
            case kUniform:
                lo = a & 0xffffu;
                hi = b & 0xffffu;
                break;
            case kOutlier:
                lo = weight(a, column % 32u == 0 ? (a >> 8) & 255u : 125u);
                hi = weight(b, column % 32u == 0 ? (b >> 8) & 255u : 125u);
                break;
            case kFew:
                lo = weight(a, 100u + a % 7u);
                hi = weight(b, 100u + (a >> 3) % 7u);
                break;
            case kConstant:
                lo = 0x3f80u;
                hi = 0xbf80u;
                break;
            default:
                lo = (2u * i) & 0xffffu;
                hi = (2u * i + 1u) & 0xffffu;
                break;
        }
        pairs[i] = lo | (hi << 16);
    }
}

__device__ __forceinline__ void fail(unsigned long long * errors, int check) {
    atomicAdd(errors + check, 1ull);
}

template <bool Adaptive>
__global__ void decode_kernel(encoded_view v, const retransmit::lut_entry * lut, uint32_t k, const uint32_t * expected,
                              unsigned long long * errors) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t threads = blockDim.x;
    const uint32_t half = k / 2;
    const retransmit::memory_lut table{lut};
    retransmit::stream_reader r = retransmit::open_stream<Adaptive>(v, row, threads, tid);
    for (uint32_t column = tid; column < half; column += threads) {
        const uint32_t exponents = column + threads >= half ? retransmit::decode_terminal(r, table)
                                                            : retransmit::decode_exponents(r, table);
        const size_t i = size_t(row) * half + column;
        if (retransmit::bf16_pair_join(exponents, v.residual[i]) != expected[i]) {
            fail(errors, kMismatch);
        }
    }
    retransmit::close_stream(r);
    if ((tid & 31u) == 31u) {
        const uint32_t warps = threads / 32;
        const uint32_t warp = tid / 32;
        const uint32_t group = row * warps + warp;
        const uint32_t start = v.row_base[row] + v.group_offset[group];
        const uint32_t next = warp + 1 < warps ? v.row_base[row] + v.group_offset[group + 1] : v.row_base[row + 1];
        if (next <= start || r.end > 32u * (next - start)) {
            fail(errors, kIndex);
            return;
        }
        const uint32_t bits = 32u * (next - start);
        for (uint32_t p = r.end; p < bits;) {
            const uint32_t n = min(32u - (p & 31u), bits - p);
            if (retransmit::read_bits(v.payload + start, p, n) != 0) {
                fail(errors, kTailBits);
            }
            p += n;
        }
    }
}

__global__ void index_kernel(encoded_view v, uint32_t rows, uint32_t warps, uint32_t payload_words,
                             unsigned long long * errors) {
    for (uint32_t row = blockIdx.x * blockDim.x + threadIdx.x; row < rows; row += gridDim.x * blockDim.x) {
        if (v.row_base[row] >= v.row_base[row + 1] || (row == 0 && v.row_base[0] != 0) ||
            (row == rows - 1 && v.row_base[rows] != payload_words) || v.group_offset[row * warps] != 0) {
            fail(errors, kIndex);
        }
        for (uint32_t w = 1; w < warps; ++w) {
            if (v.group_offset[row * warps + w] <= v.group_offset[row * warps + w - 1]) {
                fail(errors, kIndex);
            }
        }
    }
}

__global__ void count_differences(const uint32_t * a, const uint32_t * b, size_t words, unsigned long long * out) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < words; i += size_t(gridDim.x) * blockDim.x) {
        if (a[i] != b[i]) {
            atomicAdd(out, 1ull);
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

struct Model {
    retransmit::model_workspace workspace{};
    retransmit::model_output out{};
};

bool build(Model & m, const uint32_t * pairs, uint32_t count) {
    RETRANSMIT_CHECK(cudaMalloc(&m.workspace.partitions, size_t(retransmit::histogram_partitions) *
                                                             retransmit::pair_symbols * sizeof(uint32_t)));
    RETRANSMIT_CHECK(cudaMalloc(&m.workspace.histogram, retransmit::pair_symbols * sizeof(uint32_t)));
    RETRANSMIT_CHECK(cudaMalloc(&m.out.stats, sizeof(retransmit::model)));
    RETRANSMIT_CHECK(cudaMalloc(&m.out.rank_of_pair, retransmit::pair_symbols * sizeof(uint32_t)));
    RETRANSMIT_CHECK(cudaMalloc(&m.out.lut, retransmit::lut_entries * sizeof(retransmit::lut_entry)));
    RETRANSMIT_CHECK(retransmit::build_model(pairs, count, m.workspace, m.out, nullptr));
    return true;
}

bool release(Model & m) {
    RETRANSMIT_CHECK(cudaFree(m.workspace.partitions));
    RETRANSMIT_CHECK(cudaFree(m.workspace.histogram));
    RETRANSMIT_CHECK(cudaFree(m.out.stats));
    RETRANSMIT_CHECK(cudaFree(m.out.rank_of_pair));
    RETRANSMIT_CHECK(cudaFree(m.out.lut));
    return true;
}

struct Case {
    const char * name;
    int dataset;
    uint32_t rows;
    uint32_t k;
    uint32_t threads;
};

bool run(const Case & c, length_format format, bool & pass) {
    const matrix_shape shape{c.rows, c.k, c.threads};
    const uint32_t count = c.rows * (c.k / 2);
    const bool adaptive = format == length_format::adaptive;
    uint32_t * pairs = nullptr;
    unsigned long long * errors = nullptr;
    RETRANSMIT_CHECK(cudaMalloc(&pairs, size_t(count) * sizeof(uint32_t)));
    RETRANSMIT_CHECK(cudaMalloc(&errors, kCheckCount * sizeof(unsigned long long)));
    RETRANSMIT_CHECK(cudaMemset(errors, 0, kCheckCount * sizeof(unsigned long long)));
    generate<<<1024, 256>>>(pairs, count, c.k / 2, c.dataset);
    RETRANSMIT_CHECK(cudaGetLastError());

    Model m;
    if (!build(m, pairs, count)) {
        return false;
    }
    encoded_matrix a{};
    encoded_matrix b{};
    RETRANSMIT_CHECK(retransmit::encode_matrix(pairs, shape, format, m.out, a, nullptr));
    RETRANSMIT_CHECK(retransmit::encode_matrix(pairs, shape, format, m.out, b, nullptr));
    const encoded_view v = retransmit::view_of(a);
    if (adaptive) {
        decode_kernel<true><<<c.rows, c.threads>>>(v, m.out.lut, c.k, pairs, errors);
    } else {
        decode_kernel<false><<<c.rows, c.threads>>>(v, m.out.lut, c.k, pairs, errors);
    }
    index_kernel<<<64, 256>>>(v, c.rows, c.threads / 32, a.payload_words, errors);
    if (a.payload_words != b.payload_words || a.window_groups != b.window_groups ||
        a.window_escapes != b.window_escapes) {
        RETRANSMIT_CHECK(cudaMemset(errors + kRebuild, 0xff, sizeof(unsigned long long)));
    } else {
        count_differences<<<256, 256>>>(a.payload, b.payload, a.payload_words, errors + kRebuild);
        count_differences<<<64, 256>>>(a.row_base, b.row_base, c.rows + 1, errors + kRebuild);
    }
    RETRANSMIT_CHECK(cudaGetLastError());
    RETRANSMIT_CHECK(cudaDeviceSynchronize());

    unsigned long long got[kCheckCount];
    RETRANSMIT_CHECK(cudaMemcpy(got, errors, sizeof(got), cudaMemcpyDeviceToHost));
    const bool stats_ok = adaptive ? (c.dataset != kOutlier || a.window_groups > 0)
                                   : (a.window_groups == 0 && a.window_escapes == 0);
    const bool ok = got[kMismatch] == 0 && got[kTailBits] == 0 && got[kIndex] == 0 && got[kRebuild] == 0 && stats_ok;
    const uint64_t bytes = 4ull * a.payload_words + 4ull * (c.rows + 1) + 2ull * c.rows * (c.threads / 32) +
                           2ull * count + 8ull * retransmit::lut_entries;
    std::printf("RETRANSMIT_CODEC_%s,%s,rows=%u,k=%u,threads=%u,payload_words=%u,bytes=%llu,raw_bytes=%llu,"
                "window_groups=%u,window_escapes=%u,mismatch=%llu,tail_bits=%llu,index=%llu,rebuild=%llu,%s\n",
                adaptive ? "ADAPTIVE" : "FIXED", c.name, c.rows, c.k, c.threads, a.payload_words,
                (unsigned long long) bytes, 4ull * count, a.window_groups, a.window_escapes, got[kMismatch],
                got[kTailBits], got[kIndex], got[kRebuild], ok ? "PASS" : "FAIL");
    pass = pass && ok;
    RETRANSMIT_CHECK(retransmit::free_encoded_matrix(a));
    RETRANSMIT_CHECK(retransmit::free_encoded_matrix(b));
    RETRANSMIT_CHECK(cudaFree(pairs));
    RETRANSMIT_CHECK(cudaFree(errors));
    return release(m);
}

} // namespace

int main() {
    int device = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&device) != cudaSuccess || cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
        std::fprintf(stderr, "CUDA device query failed\n");
        return 2;
    }
    std::printf("RETRANSMIT_DEVICE,%s,cc=%d.%d,sm=%d\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    const Case cases[] = {
        {"CONCENTRATED", kConcentrated, 64, 4096, 256}, {"UNIFORM", kUniform, 16, 2560, 160},
        {"OUTLIER", kOutlier, 24, 2560, 256},           {"FEW", kFew, 19, 64, 32},
        {"CONSTANT", kConstant, 7, 130, 64},            {"ALL_BF16", kAllBf16, 16, 4096, 256},
        {"MINIMAL", kUniform, 3, 2, 32},                {"ODD_WIDTH", kUniform, 5, 1000, 96},
        {"WIDE", kConcentrated, 2, 22016, 256},
    };
    bool pass = true;
    for (const Case & c : cases) {
        for (length_format f : {length_format::fixed, length_format::adaptive}) {
            if (!run(c, f, pass)) {
                return 2;
            }
        }
    }

    const retransmit::model_output any{reinterpret_cast<retransmit::model *>(16),
                                       reinterpret_cast<uint32_t *>(16), nullptr};
    const uint32_t * pairs = reinterpret_cast<const uint32_t *>(16);
    encoded_matrix out{};
    const matrix_shape bad[] = {{0, 64, 32}, {4, 63, 32}, {4, 64, 48}, {4, 64, 512}, {4, 0, 32}};
    bool rejects = true;
    for (const matrix_shape & s : bad) {
        rejects = rejects && retransmit::encode_matrix(pairs, s, length_format::fixed, any, out, nullptr) ==
                                 cudaErrorInvalidValue;
    }
    std::printf("RETRANSMIT_CODEC_ARGUMENTS,rejects_bad_shapes=%d,%s\n", rejects, rejects ? "PASS" : "FAIL");
    pass = pass && rejects;
    std::printf("RETRANSMIT_CODEC_%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
