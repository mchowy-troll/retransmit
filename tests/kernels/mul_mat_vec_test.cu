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
#include "hardware/lut.cuh"
#include "kernels/mul_mat_vec.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <initializer_list>

namespace {

using retransmit::length_format;
using retransmit::lut_path;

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

const char * path_name(lut_path path) {
    switch (path) {
        case lut_path::global: return "global";
        case lut_path::expanded_global: return "expanded_global";
        default: return "expanded_texture";
    }
}

// Raw weights, their model, its expanded LUT with a texture over it, and their encoding in one format.
struct Weights {
    uint32_t * pairs = nullptr;
    retransmit::model_workspace workspace{};
    retransmit::model_output model{};
    retransmit::lut_entry * expanded = nullptr;
    cudaTextureObject_t texture = 0;
    retransmit::encoded_matrix encoded{};
    retransmit::mmvf_weights mmvf{};
};

bool make(Weights & w, uint32_t rows, uint32_t k, int dataset, uint32_t seed, length_format format, lut_path path) {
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
    RETRANSMIT_CHECK(retransmit::create_lut_texture(w.expanded, &w.texture));
    const retransmit::matrix_shape shape{rows, k, retransmit::mmvf_block_size(k)};
    RETRANSMIT_CHECK(retransmit::encode_matrix(w.pairs, shape, format, w.model, w.encoded, nullptr));
    w.mmvf = retransmit::mmvf_weights{{retransmit::view_of(w.encoded), w.model.lut}, shape, format};
    if (path == lut_path::expanded_global) {
        w.mmvf.operand.lut = w.expanded;
    } else if (path == lut_path::expanded_texture) {
        w.mmvf.operand.lut = nullptr;
        w.mmvf.operand.lut_texture = w.texture;
    }
    w.mmvf.path = path;
    return true;
}

bool release(Weights & w) {
    RETRANSMIT_CHECK(retransmit::free_encoded_matrix(w.encoded));
    RETRANSMIT_CHECK(retransmit::destroy_lut_texture(w.texture));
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

bool run(const Case & c, length_format format, lut_path path, bool & pass) {
    const uint32_t stride_y = c.k + c.pad_y;
    const uint32_t stride_dst = c.rows + c.pad_dst;
    const size_t y_count = size_t(c.columns) * stride_y;
    const size_t dst_count = size_t(c.columns) * stride_dst;
    Weights x;
    Weights gate;
    if (!make(x, c.rows, c.k, c.dataset, 0, format, path) ||
        (c.gate && !make(gate, c.rows, c.k, kConcentrated, 77u, format, path))) {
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
    std::printf("RETRANSMIT_MMVF_%s,%s,path=%s,rows=%u,k=%u,threads=%u,columns=%u,gate=%d,x_bias=%d,gate_bias=%d,glu=%d,"
                "mismatch=%llu,written=%llu,expected_written=%llu,%s\n",
                format == length_format::adaptive ? "ADAPTIVE" : "FIXED", c.name, path_name(path), c.rows, c.k,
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
    Weights other;
    if (!make(x, 8, 512, kConcentrated, 0, length_format::fixed, lut_path::global) ||
        !make(other, 8, 512, kConcentrated, 5u, length_format::adaptive, lut_path::global)) {
        return false;
    }
    float * buffer = nullptr;
    RETRANSMIT_CHECK(cudaMalloc(&buffer, 8 * 1024 * sizeof(float)));
    retransmit::mmvf_weights wrong_threads = x.mmvf;
    wrong_threads.shape.threads = 32;
    const retransmit::mmvf_fusion mismatched{&other.mmvf, nullptr, nullptr, GGML_GLU_OP_SWIGLU, 0.0f};
    const retransmit::mmvf_fusion biased{nullptr, buffer, nullptr, GGML_GLU_OP_SWIGLU, 0.0f};
    retransmit::mmvf_weights no_texture = x.mmvf;
    no_texture.path = lut_path::expanded_texture;
    retransmit::mmvf_weights bad_path = x.mmvf;
    bad_path.path = lut_path(3);
    retransmit::mmvf_weights other_path = x.mmvf;
    other_path.path = lut_path::expanded_global;
    other_path.operand.lut = x.expanded;
    const retransmit::mmvf_fusion gate_other_path{&other_path, nullptr, nullptr, GGML_GLU_OP_SWIGLU, 0.0f};
    const bool ok =
        retransmit::mul_mat_vec(wrong_threads, nullptr, buffer, buffer, 1, 512, 8, nullptr, false) == cudaErrorInvalidValue &&
        retransmit::mul_mat_vec(x.mmvf, nullptr, buffer, buffer, 9, 512, 8, nullptr, false) == cudaErrorInvalidValue &&
        retransmit::mul_mat_vec(x.mmvf, nullptr, buffer, buffer, 1, 511, 8, nullptr, false) == cudaErrorInvalidValue &&
        retransmit::mul_mat_vec(x.mmvf, nullptr, buffer, buffer, 1, 512, 7, nullptr, false) == cudaErrorInvalidValue &&
        retransmit::mul_mat_vec(x.mmvf, &mismatched, buffer, buffer, 1, 512, 8, nullptr, false) == cudaErrorInvalidValue &&
        retransmit::mul_mat_vec(x.mmvf, &biased, buffer, buffer, 2, 512, 8, nullptr, false) == cudaErrorInvalidValue &&
        retransmit::mul_mat_vec(no_texture, nullptr, buffer, buffer, 1, 512, 8, nullptr, false) == cudaErrorInvalidValue &&
        retransmit::mul_mat_vec(bad_path, nullptr, buffer, buffer, 1, 512, 8, nullptr, false) == cudaErrorInvalidValue &&
        retransmit::mul_mat_vec(x.mmvf, &gate_other_path, buffer, buffer, 1, 512, 8, nullptr, false) == cudaErrorInvalidValue;
    std::printf("RETRANSMIT_MMVF_ARGUMENTS,rejects_bad_calls=%d,%s\n", ok, ok ? "PASS" : "FAIL");
    pass = pass && ok;
    RETRANSMIT_CHECK(cudaFree(buffer));
    return release(x) && release(other);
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
        for (length_format f : {length_format::fixed, length_format::adaptive}) {
            for (lut_path p : {lut_path::global, lut_path::expanded_global, lut_path::expanded_texture}) {
                if (!run(c, f, p, pass)) {
                    return 2;
                }
            }
        }
    }
    if (!arguments(pass)) {
        return 2;
    }
    std::printf("RETRANSMIT_MMVF_%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
