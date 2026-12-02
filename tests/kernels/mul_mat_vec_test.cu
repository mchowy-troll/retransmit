// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marcin Gluziński
// GPU qualification of src/kernels/mul_mat_vec.cu: the original llama.cpp mul_mat_vec_f on the raw BF16
// weights and retransmit_mul_mat_vec_f on the encoded weights get identical inputs and launch geometry;
// the whole destination buffers, padding included, must be bit-identical, in both length formats and all
// three LUT read paths.
// upstream_mmvf_kernel.cuh is generated at configure time from llama.cpp ggml/src/ggml-cuda/mmvf.cu.
#include "upstream_mmvf_kernel.cuh"

#include "core/bf16.cuh"
#include "core/encoder.cuh"
#include "core/model.cuh"
#include "integration/weights.cuh"
#include "kernels/mul_mat_vec.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <type_traits>
#include <vector>

namespace {


__device__ __forceinline__ uint32_t mix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

enum Dataset : int { kConcentrated, kUniform, kAllBf16 };

__global__ void generate_weights(uint32_t * pairs, uint32_t count, int dataset, uint32_t seed) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        const uint32_t a = mix(i * 2u + 1u + seed);
        const uint32_t b = mix(i * 2u + 2u + seed);
        uint32_t lo = 0;
        uint32_t hi = 0;
        if (dataset == kConcentrated) {
            lo = (a & 0x807fu) | ((a % 7u == 0 ? 110u + (a >> 8) % 21u : 120u + (a >> 9) % 5u) << 7);
            hi = (b & 0x807fu) | ((b % 7u == 0 ? 110u + (b >> 8) % 21u : 120u + (b >> 9) % 5u) << 7);
        } else if (dataset == kUniform) {
            lo = a & 0xffffu;
            hi = b & 0xffffu;
        } else {
            lo = (2u * i) & 0xffffu;
            hi = (2u * i + 1u) & 0xffffu;
        }
        pairs[i] = lo | (hi << 16);
    }
}

__global__ void generate_floats(float * v, uint32_t count, uint32_t seed) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        v[i] = float(int32_t(mix(i + seed) & 0xffffu) - 32768) / 16384.0f;
    }
}

__global__ void compare(const uint32_t * a, const uint32_t * b, size_t n, uint32_t sentinel,
                        unsigned long long * mismatches, unsigned long long * written) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        if (a[i] != b[i]) {
            atomicAdd(mismatches, 1ull);
        }
        if (a[i] != sentinel) {
            atomicAdd(written, 1ull);
        }
    }
}

template <int block_size, int columns, bool has_fusion>
void upstream_launch(const nv_bfloat16 * x, const ggml_cuda_mm_fusion_args_device & fusion, const float * y, float * dst,
                     uint32_t rows, uint32_t k, int stride_col_y, int stride_col_dst) {
    const int nbytes_shared = 32 * sizeof(float) + (has_fusion ? 32 * sizeof(float) : 0);
    mul_mat_vec_f<nv_bfloat16, float, columns, block_size, has_fusion, false, float>
        <<<dim3(rows, 1, 1), dim3(block_size, 1, 1), nbytes_shared>>>(
            x, y, nullptr, fusion, dst, int(k / 2), make_uint3(0, 0, 0), int(k), stride_col_y / 2, stride_col_dst,
            make_uint3(1, 0, 1), 0, 0, 0, make_uint3(1, 0, 1), 0, 0, 0, 0);
}

template <int columns, bool has_fusion>
bool upstream_by_block(uint32_t threads, const nv_bfloat16 * x, const ggml_cuda_mm_fusion_args_device & fusion,
                       const float * y, float * dst, uint32_t rows, uint32_t k, int stride_col_y, int stride_col_dst) {
    switch (threads) {
        case 32: upstream_launch<32, columns, has_fusion>(x, fusion, y, dst, rows, k, stride_col_y, stride_col_dst); return true;
        case 64: upstream_launch<64, columns, has_fusion>(x, fusion, y, dst, rows, k, stride_col_y, stride_col_dst); return true;
        case 96: upstream_launch<96, columns, has_fusion>(x, fusion, y, dst, rows, k, stride_col_y, stride_col_dst); return true;
        case 128: upstream_launch<128, columns, has_fusion>(x, fusion, y, dst, rows, k, stride_col_y, stride_col_dst); return true;
        case 160: upstream_launch<160, columns, has_fusion>(x, fusion, y, dst, rows, k, stride_col_y, stride_col_dst); return true;
        case 192: upstream_launch<192, columns, has_fusion>(x, fusion, y, dst, rows, k, stride_col_y, stride_col_dst); return true;
        case 224: upstream_launch<224, columns, has_fusion>(x, fusion, y, dst, rows, k, stride_col_y, stride_col_dst); return true;
        case 256: upstream_launch<256, columns, has_fusion>(x, fusion, y, dst, rows, k, stride_col_y, stride_col_dst); return true;
        default: return false;
    }
}

bool upstream(uint32_t threads, uint32_t columns, bool has_fusion, const nv_bfloat16 * x,
              const ggml_cuda_mm_fusion_args_device & fusion, const float * y, float * dst, uint32_t rows, uint32_t k,
              int stride_col_y, int stride_col_dst) {
    if (has_fusion) {
        return columns == 1 && upstream_by_block<1, true>(threads, x, fusion, y, dst, rows, k, stride_col_y, stride_col_dst);
    }
    switch (columns) {
        case 1: return upstream_by_block<1, false>(threads, x, fusion, y, dst, rows, k, stride_col_y, stride_col_dst);
        case 2: return upstream_by_block<2, false>(threads, x, fusion, y, dst, rows, k, stride_col_y, stride_col_dst);
        case 3: return upstream_by_block<3, false>(threads, x, fusion, y, dst, rows, k, stride_col_y, stride_col_dst);
        case 4: return upstream_by_block<4, false>(threads, x, fusion, y, dst, rows, k, stride_col_y, stride_col_dst);
        case 5: return upstream_by_block<5, false>(threads, x, fusion, y, dst, rows, k, stride_col_y, stride_col_dst);
        case 6: return upstream_by_block<6, false>(threads, x, fusion, y, dst, rows, k, stride_col_y, stride_col_dst);
        case 7: return upstream_by_block<7, false>(threads, x, fusion, y, dst, rows, k, stride_col_y, stride_col_dst);
        case 8: return upstream_by_block<8, false>(threads, x, fusion, y, dst, rows, k, stride_col_y, stride_col_dst);
        default: return false;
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

// Raw weights, their model, expanded LUT and encoding.
struct Weights {
    uint32_t * pairs = nullptr;
    retransmit::model_workspace workspace{};
    retransmit::model_output model{};
    retransmit::lut_entry * expanded = nullptr;
    retransmit::encoded_matrix encoded{};
    retransmit::mmvf_weights mmvf{};
};

bool make(Weights & w, uint32_t rows, uint32_t k, int dataset, uint32_t seed) {
    const uint32_t count = rows * (k / 2);
    RETRANSMIT_CHECK(cudaMalloc(&w.pairs, size_t(count) * sizeof(uint32_t)));
    generate_weights<<<1024, 256>>>(w.pairs, count, dataset, seed);
    RETRANSMIT_CHECK(cudaGetLastError());
    RETRANSMIT_CHECK(cudaMalloc(&w.workspace.partitions, size_t(retransmit::histogram_partitions) *
                                                             retransmit::pair_symbols * sizeof(uint32_t)));
    RETRANSMIT_CHECK(cudaMalloc(&w.workspace.histogram, retransmit::pair_symbols * sizeof(uint32_t)));
    RETRANSMIT_CHECK(cudaMalloc(&w.model.stats, sizeof(retransmit::model)));
    RETRANSMIT_CHECK(cudaMalloc(&w.model.rank_of_pair, retransmit::pair_symbols * sizeof(uint32_t)));
    RETRANSMIT_CHECK(cudaMalloc(&w.model.lut, retransmit::lut_entries * sizeof(retransmit::lut_entry)));
    RETRANSMIT_CHECK(cudaMalloc(&w.expanded, retransmit::lut_entries * sizeof(retransmit::lut_entry)));
    RETRANSMIT_CHECK(retransmit::build_model(w.pairs, count, w.workspace, w.model, nullptr));
    RETRANSMIT_CHECK(retransmit::expand_lut(w.model.lut, w.expanded, nullptr));
    const retransmit::matrix_shape shape{rows, k, retransmit::mmvf_block_size(k)};
    RETRANSMIT_CHECK(retransmit::encode_matrix(w.pairs, shape, w.model, w.encoded, nullptr));
    w.mmvf = retransmit::mmvf_weights{{retransmit::view_of(w.encoded), w.expanded}, shape};
    return true;
}

bool release(Weights & w) {
    RETRANSMIT_CHECK(retransmit::free_encoded_matrix(w.encoded));
    for (void * p : {static_cast<void *>(w.pairs), static_cast<void *>(w.workspace.partitions),
                     static_cast<void *>(w.workspace.histogram), static_cast<void *>(w.model.stats),
                     static_cast<void *>(w.model.rank_of_pair), static_cast<void *>(w.model.lut),
                     static_cast<void *>(w.expanded)}) {
        RETRANSMIT_CHECK(cudaFree(p));
    }
    return true;
}

struct Case {
    const char * name;
    int dataset;
    uint32_t rows;
    uint32_t k;
    uint32_t columns;
    bool gate;
    bool x_bias;
    bool gate_bias;
    ggml_glu_op glu;
    uint32_t pad_y;
    uint32_t pad_dst;
};

// Both destination buffers start as 0x7f7f7f7f words; every word must end identical.
constexpr uint32_t kUntouched = 0x7f7f7f7fu;

bool run(const Case & c, bool & pass) {
    const uint32_t stride_y = c.k + c.pad_y;
    const uint32_t stride_dst = c.rows + c.pad_dst;
    const size_t y_count = size_t(c.columns) * stride_y;
    const size_t dst_count = size_t(c.columns) * stride_dst;
    Weights x;
    Weights gate;
    if (!make(x, c.rows, c.k, c.dataset, 0) ||
        (c.gate && !make(gate, c.rows, c.k, kConcentrated, 77u))) {
        return false;
    }
    float * y = nullptr;
    float * bias = nullptr;
    float * dst = nullptr;
    unsigned long long * counts = nullptr;
    RETRANSMIT_CHECK(cudaMalloc(&y, y_count * sizeof(float)));
    RETRANSMIT_CHECK(cudaMalloc(&bias, 2 * size_t(stride_dst) * sizeof(float)));
    RETRANSMIT_CHECK(cudaMalloc(&dst, 2 * dst_count * sizeof(float)));
    RETRANSMIT_CHECK(cudaMalloc(&counts, 2 * sizeof(unsigned long long)));
    RETRANSMIT_CHECK(cudaMemset(counts, 0, 2 * sizeof(unsigned long long)));
    generate_floats<<<256, 256>>>(y, uint32_t(y_count), 1234u);
    generate_floats<<<64, 256>>>(bias, 2 * stride_dst, 999u);
    RETRANSMIT_CHECK(cudaMemset(dst, 0x7f, 2 * dst_count * sizeof(float)));

    ggml_cuda_mm_fusion_args_device upstream_fusion{};
    upstream_fusion.glu_op = c.glu;
    upstream_fusion.gate = c.gate ? gate.pairs : nullptr;
    upstream_fusion.x_bias = c.x_bias ? bias : nullptr;
    upstream_fusion.gate_bias = c.gate_bias ? bias + stride_dst : nullptr;
    const bool has_fusion = c.gate || c.x_bias || c.gate_bias;
    const retransmit::mmvf_fusion fusion{c.gate ? &gate.mmvf : nullptr, c.x_bias ? bias : nullptr,
                                         c.gate_bias ? bias + stride_dst : nullptr, c.glu, 0.0f};

    if (!upstream(x.mmvf.shape.threads, c.columns, has_fusion, reinterpret_cast<const nv_bfloat16 *>(x.pairs),
                  upstream_fusion, y, dst, c.rows, c.k, int(stride_y), int(stride_dst))) {
        std::fprintf(stderr, "unsupported upstream launch\n");
        return false;
    }
    RETRANSMIT_CHECK(cudaGetLastError());
    RETRANSMIT_CHECK(retransmit::mul_mat_vec(x.mmvf, has_fusion ? &fusion : nullptr, y, dst + dst_count, c.columns,
                                             stride_y, stride_dst, nullptr, false));
    compare<<<256, 256>>>(reinterpret_cast<const uint32_t *>(dst), reinterpret_cast<const uint32_t *>(dst + dst_count),
                          dst_count, kUntouched, counts, counts + 1);
    RETRANSMIT_CHECK(cudaGetLastError());
    RETRANSMIT_CHECK(cudaDeviceSynchronize());
    unsigned long long got[2];
    RETRANSMIT_CHECK(cudaMemcpy(got, counts, sizeof(got), cudaMemcpyDeviceToHost));
    const unsigned long long expected_written = uint64_t(c.columns) * c.rows;
    const bool ok = got[0] == 0 && got[1] == expected_written;
    std::printf("RETRANSMIT_MMVF,%s,rows=%u,k=%u,threads=%u,columns=%u,gate=%d,x_bias=%d,gate_bias=%d,glu=%d,"
                "mismatch=%llu,written=%llu,expected_written=%llu,%s\n",
                c.name, c.rows, c.k,
                x.mmvf.shape.threads, c.columns, c.gate, c.x_bias, c.gate_bias, int(c.glu), got[0], got[1],
                expected_written, ok ? "PASS" : "FAIL");
    pass = pass && ok;
    RETRANSMIT_CHECK(cudaFree(y));
    RETRANSMIT_CHECK(cudaFree(bias));
    RETRANSMIT_CHECK(cudaFree(dst));
    RETRANSMIT_CHECK(cudaFree(counts));
    return release(x) && (!c.gate || release(gate));
}

bool arguments(bool & pass) {
    Weights x;
    if (!make(x, 8, 512, kConcentrated, 0)) {
        return false;
    }
    float * buffer = nullptr;
    RETRANSMIT_CHECK(cudaMalloc(&buffer, 8 * 1024 * sizeof(float)));
    retransmit::mmvf_weights wrong_threads = x.mmvf;
    wrong_threads.shape.threads = 32;
    const retransmit::mmvf_fusion biased{nullptr, buffer, nullptr, GGML_GLU_OP_SWIGLU, 0.0f};
    retransmit::mmvf_weights no_lut = x.mmvf;
    no_lut.operand.lut = nullptr;
    const bool ok =
        retransmit::mul_mat_vec(wrong_threads, nullptr, buffer, buffer, 1, 512, 8, nullptr, false) == cudaErrorInvalidValue &&
        retransmit::mul_mat_vec(x.mmvf, nullptr, buffer, buffer, 9, 512, 8, nullptr, false) == cudaErrorInvalidValue &&
        retransmit::mul_mat_vec(x.mmvf, nullptr, buffer, buffer, 1, 511, 8, nullptr, false) == cudaErrorInvalidValue &&
        retransmit::mul_mat_vec(x.mmvf, nullptr, buffer, buffer, 1, 512, 7, nullptr, false) == cudaErrorInvalidValue &&
        retransmit::mul_mat_vec(x.mmvf, &biased, buffer, buffer, 2, 512, 8, nullptr, false) == cudaErrorInvalidValue &&
        retransmit::mul_mat_vec(no_lut, nullptr, buffer, buffer, 1, 512, 8, nullptr, false) == cudaErrorInvalidValue;
    std::printf("RETRANSMIT_MMVF_ARGUMENTS,rejects_bad_calls=%d,%s\n", ok, ok ? "PASS" : "FAIL");
    pass = pass && ok;
    RETRANSMIT_CHECK(cudaFree(buffer));
    return release(x);
}

constexpr uint32_t kExpertCount = 9;

struct ExpertCase {
    const char * name;
    uint32_t tokens;
    uint32_t used;
    uint32_t channels_y;
    bool repeated;
    bool gate;
    bool bias;
};

struct ExpertInputs {
    uint32_t rows;
    uint32_t k;
    uint32_t stride_channel_y;
    uint32_t stride_channel_dst;
    uint32_t stride_col_y;
    uint32_t stride_col_dst;
    uint32_t ids_stride;
    const nv_bfloat16 * raw;
    const float * y;
    const int32_t * ids;
    const ggml_cuda_mm_fusion_args_device & fusion;
};

__global__ void generate_ids(int32_t * ids, uint32_t tokens, uint32_t used, uint32_t stride, bool repeated) {
    const uint32_t i = threadIdx.x;
    if (i < tokens * used) {
        const uint32_t token = i / used;
        const uint32_t slot = i % used;
        ids[token * stride + slot] = (2 * token + 7 * (repeated ? slot / 2 : slot) + 8) % kExpertCount;
    }
}

template <int block_size, bool has_fusion, bool multi_token>
void original_expert_kernel(const ExpertCase & c, const ExpertInputs & in, float * dst) {
    const int shared = 32 * sizeof(float) * (has_fusion ? 2 : 1);
    uint32_t shift = 0;
    while ((1u << shift) < c.channels_y) {
        ++shift;
    }
    const uint32_t multiplier = uint32_t((uint64_t{1} << 32) * ((1u << shift) - c.channels_y) / c.channels_y + 1);
    const uint3 divisor = make_uint3(multiplier, shift, c.channels_y);
    mul_mat_vec_f<nv_bfloat16, float, 1, block_size, has_fusion, multi_token>
        <<<dim3(in.rows, c.used, c.tokens), dim3(block_size), shared>>>(
            in.raw, in.y, in.ids, in.fusion, dst, in.k / 2, divisor, in.k,
            in.stride_col_y / 2, in.stride_col_dst, make_uint3(0, 0, 0), in.rows * in.k, in.stride_channel_y,
            in.stride_channel_dst, make_uint3(1, 0, 1), 0, 0, 0, in.ids_stride);
}

bool run_experts(const ExpertCase & c, const uint32_t * raw, const uint32_t * raw_gate,
                 const retransmit::mmvf_experts & x, const retransmit::mmvf_experts & gate, bool & pass) {
    const uint32_t rows = x.shape.rows;
    const uint32_t k = x.shape.k;
    const uint32_t stride_channel_y = k + 2;
    const uint32_t stride_channel_dst = rows + 7;
    const uint32_t stride_col_y = stride_channel_y * c.channels_y + 6;
    const uint32_t stride_col_dst = stride_channel_dst * c.used + 3;
    const uint32_t ids_stride = c.used + 2;
    const uint32_t dst_count = c.tokens * stride_col_dst;
    const uint32_t bias_count = kExpertCount * stride_channel_dst;
    float * y = nullptr;
    float * dst = nullptr;
    float * bias = nullptr;
    int32_t * ids = nullptr;
    unsigned long long * counts = nullptr;
    RETRANSMIT_CHECK(cudaMalloc(&y, c.tokens * stride_col_y * sizeof(float)));
    RETRANSMIT_CHECK(cudaMalloc(&dst, 2 * dst_count * sizeof(float)));
    RETRANSMIT_CHECK(cudaMalloc(&ids, c.tokens * ids_stride * sizeof(int32_t)));
    RETRANSMIT_CHECK(cudaMalloc(&counts, 2 * sizeof(unsigned long long)));
    RETRANSMIT_CHECK(cudaMemset(dst, 0x7f, 2 * dst_count * sizeof(float)));
    RETRANSMIT_CHECK(cudaMemset(counts, 0, 2 * sizeof(unsigned long long)));
    generate_floats<<<128, 256>>>(y, c.tokens * stride_col_y, 437);
    generate_ids<<<1, 64>>>(ids, c.tokens, c.used, ids_stride, c.repeated);
    if (c.bias) {
        RETRANSMIT_CHECK(cudaMalloc(&bias, 2 * bias_count * sizeof(float)));
        generate_floats<<<128, 256>>>(bias, 2 * bias_count, 301);
    }

    ggml_cuda_mm_fusion_args_device fusion{};
    fusion.gate = c.gate ? raw_gate : nullptr;
    fusion.x_bias = bias;
    fusion.gate_bias = c.gate && c.bias ? bias + bias_count : nullptr;
    fusion.glu_op = GGML_GLU_OP_SWIGLU;
    const ExpertInputs in{rows, k, stride_channel_y, stride_channel_dst, stride_col_y, stride_col_dst, ids_stride,
                          reinterpret_cast<const nv_bfloat16 *>(raw), y, ids, fusion};
    // The test shapes use the 32-, 224- and 256-thread instances.
    const auto original = [&](auto block) {
        if (c.tokens > 1) {
            original_expert_kernel<block.value, false, true>(c, in, dst);
        } else if (c.gate || c.bias) {
            original_expert_kernel<block.value, true, false>(c, in, dst);
        } else {
            original_expert_kernel<block.value, false, false>(c, in, dst);
        }
    };
    switch (x.shape.threads) {
        case 32: original(std::integral_constant<int, 32>{}); break;
        case 224: original(std::integral_constant<int, 224>{}); break;
        case 256: original(std::integral_constant<int, 256>{}); break;
        default: std::fprintf(stderr, "missing reference for %u threads\n", x.shape.threads); return false;
    }
    RETRANSMIT_CHECK(cudaGetLastError());
    RETRANSMIT_CHECK(retransmit::mul_mat_vec_experts(x, c.gate ? &gate : nullptr, bias,
        static_cast<const float *>(fusion.gate_bias), fusion.glu_op, 0.0f, ids, y, dst + dst_count, c.tokens,
        c.channels_y, c.used, stride_col_y, stride_col_dst, stride_channel_y, stride_channel_dst, ids_stride,
        nullptr, false));
    compare<<<256, 256>>>(reinterpret_cast<const uint32_t *>(dst), reinterpret_cast<const uint32_t *>(dst + dst_count),
                          dst_count, kUntouched, counts, counts + 1);
    unsigned long long got[2];
    RETRANSMIT_CHECK(cudaMemcpy(got, counts, sizeof(got), cudaMemcpyDeviceToHost));
    const uint64_t expected = uint64_t(rows) * c.tokens * c.used;
    const bool ok = got[0] == 0 && got[1] == expected;
    std::printf("RETRANSMIT_MMVF_MOE,%s,rows=%u,k=%u,tokens=%u,used=%u,y_channels=%u,mismatch=%llu,written=%llu,"
                "expected_written=%llu,%s\n", c.name, rows, k, c.tokens, c.used, c.channels_y, got[0], got[1],
                static_cast<unsigned long long>(expected), ok ? "PASS" : "FAIL");
    pass = pass && ok;
    RETRANSMIT_CHECK(cudaFree(y));
    RETRANSMIT_CHECK(cudaFree(dst));
    RETRANSMIT_CHECK(cudaFree(ids));
    RETRANSMIT_CHECK(cudaFree(counts));
    RETRANSMIT_CHECK(cudaFree(bias));
    return true;
}

void expert_rejections(const retransmit::mmvf_experts & x, const uint32_t * raw, bool & pass) {
    const float * y = reinterpret_cast<const float *>(raw);
    float * dst = const_cast<float *>(y);
    const int32_t * ids = reinterpret_cast<const int32_t *>(raw);
    const auto call = [&](const retransmit::mmvf_experts & w, const retransmit::mmvf_experts * gate,
                          const int32_t * selection, uint32_t columns, uint32_t used, uint32_t ids_stride) {
        return retransmit::mul_mat_vec_experts(w, gate, nullptr, nullptr, GGML_GLU_OP_SWIGLU, 0.0f, selection,
            y, dst, columns, 1, used, x.shape.k, x.shape.rows, x.shape.k, x.shape.rows, ids_stride, nullptr, false);
    };
    auto no_table = x;
    no_table.operands = nullptr;
    auto empty = x;
    empty.count = 0;
    auto bad_threads = x;
    bad_threads.shape.threads += 32;
    auto different_gate = x;
    different_gate.shape.rows++;
    const struct { const char * name; cudaError_t status; } rejects[] = {
        {"null_operands", call(no_table, nullptr, ids, 1, 1, 1)},
        {"zero_expert_count", call(empty, nullptr, ids, 1, 1, 1)},
        {"bad_threads", call(bad_threads, nullptr, ids, 1, 1, 1)},
        {"different_gate_shape", call(x, &different_gate, ids, 1, 1, 1)},
        {"different_gate_count", call(x, &empty, ids, 1, 1, 1)},
        {"null_ids", call(x, nullptr, nullptr, 1, 1, 1)},
        {"zero_tokens", call(x, nullptr, ids, 0, 1, 1)},
        {"too_many_tokens", call(x, nullptr, ids, 9, 1, 1)},
        {"multi_token_fusion", call(x, &x, ids, 2, 1, 1)},
        {"zero_used", call(x, nullptr, ids, 1, 0, 1)},
        {"short_ids_stride", call(x, nullptr, ids, 1, 1, 0)},
    };
    for (const auto & reject : rejects) {
        const bool ok = reject.status == cudaErrorInvalidValue;
        std::printf("RETRANSMIT_MMVF_MOE_REJECT,%s,%s\n", reject.name, ok ? "PASS" : "FAIL");
        pass = pass && ok;
    }
}

bool expert_shape(uint32_t rows, uint32_t k, std::initializer_list<ExpertCase> cases, bool & pass,
                  bool check_rejections = false) {
    const uint32_t pairs = rows * (k / 2) * kExpertCount;
    std::vector<uint32_t> host(pairs);
    uint32_t * raw = nullptr;
    uint32_t * raw_gate = nullptr;
    retransmit::compressed_experts x{};
    retransmit::compressed_experts gate{};
    RETRANSMIT_CHECK(cudaMalloc(&raw, pairs * sizeof(uint32_t)));
    generate_weights<<<1024, 256>>>(raw, pairs, kConcentrated, 101);
    RETRANSMIT_CHECK(cudaMemcpy(host.data(), raw, pairs * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    RETRANSMIT_CHECK(retransmit::compress_experts(host.data(), rows, k, kExpertCount, size_t(8) << 20, x, nullptr));
    for (const auto & c : cases) {
        if (c.gate && !raw_gate) {
            RETRANSMIT_CHECK(cudaMalloc(&raw_gate, pairs * sizeof(uint32_t)));
            generate_weights<<<1024, 256>>>(raw_gate, pairs, kConcentrated, 199);
            RETRANSMIT_CHECK(cudaMemcpy(host.data(), raw_gate, pairs * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            RETRANSMIT_CHECK(retransmit::compress_experts(host.data(), rows, k, kExpertCount, size_t(8) << 20, gate, nullptr));
        }
        if (!run_experts(c, raw, raw_gate, x.experts, gate.experts, pass)) {
            return false;
        }
    }
    if (check_rejections) {
        expert_rejections(x.experts, raw, pass);
    }
    RETRANSMIT_CHECK(retransmit::free_compressed_experts(gate));
    RETRANSMIT_CHECK(retransmit::free_compressed_experts(x));
    RETRANSMIT_CHECK(cudaFree(raw));
    RETRANSMIT_CHECK(cudaFree(raw_gate));
    return true;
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
        {"CONCENTRATED", kConcentrated, 64, 4096, 1, false, false, false, GGML_GLU_OP_SWIGLU, 0, 0},
        {"GATE_SWIGLU", kConcentrated, 37, 2560, 1, true, false, false, GGML_GLU_OP_SWIGLU, 0, 0},
        {"GATE_GEGLU_BIAS", kConcentrated, 16, 22016, 1, true, true, true, GGML_GLU_OP_GEGLU, 0, 0},
        {"BIAS_ONLY", kConcentrated, 24, 1024, 1, false, true, false, GGML_GLU_OP_SWIGLU, 0, 0},
        {"COLUMNS_3_PADDED", kConcentrated, 5, 130, 3, false, false, false, GGML_GLU_OP_SWIGLU, 2, 3},
        {"COLUMNS_4", kConcentrated, 33, 2048, 4, false, false, false, GGML_GLU_OP_SWIGLU, 0, 0},
        {"COLUMNS_5_PADDED", kUniform, 17, 1536, 5, false, false, false, GGML_GLU_OP_SWIGLU, 4, 2},
        {"COLUMNS_6", kConcentrated, 40, 5120, 6, false, false, false, GGML_GLU_OP_SWIGLU, 0, 0},
        {"COLUMNS_7_PADDED", kConcentrated, 9, 770, 7, false, false, false, GGML_GLU_OP_SWIGLU, 2, 5},
        {"COLUMNS_8", kConcentrated, 128, 1024, 8, false, false, false, GGML_GLU_OP_SWIGLU, 0, 0},
        {"MINIMAL", kUniform, 3, 2, 1, false, false, false, GGML_GLU_OP_SWIGLU, 0, 0},
        {"ALL_BF16", kAllBf16, 16, 4096, 1, false, false, false, GGML_GLU_OP_SWIGLU, 0, 0},
        {"UNIFORM_COLUMNS_2", kUniform, 32, 8192, 2, false, false, false, GGML_GLU_OP_SWIGLU, 0, 0},
    };
    bool pass = true;
    for (const Case & c : cases) {
        if (!run(c, pass)) {
            return 2;
        }
    }
    if (!arguments(pass) ||
        !expert_shape(896, 2304, {{"1x1", 1, 1, 1, false, false, false}, {"1x2", 1, 2, 1, false, false, false},
                                 {"1x8", 1, 8, 1, false, false, false}, {"SWIGLU", 1, 8, 1, false, true, false},
                                 {"SWIGLU_BIASED", 1, 8, 1, true, true, true}}, pass) ||
        !expert_shape(2304, 896, {{"2x8", 2, 8, 8, false, false, false}, {"4x8", 4, 8, 8, true, false, false},
                                 {"8x8", 8, 8, 8, false, false, false}}, pass) ||
        !expert_shape(9, 34, {{"SMALL_BIAS", 1, 8, 3, true, false, true}}, pass, true)) {
        return 2;
    }
    std::printf("RETRANSMIT_MMVF_%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
