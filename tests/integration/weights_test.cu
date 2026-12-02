// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marcin Gluziński
// GPU qualification of src/integration/weights.cu: compress_weights on row-major BF16 matrices, then
// mul_mat_vec on the result against the original llama.cpp mul_mat_vec_f on the raw weights; the whole
// destination buffers, padding included, must be bit-identical, in both length formats and all three LUT
// read paths. Also the memory accounting, the rejected arguments and the release of a zeroed structure.
// upstream_mmvf_kernel.cuh is generated at configure time from llama.cpp ggml/src/ggml-cuda/mmvf.cu.
#include "upstream_mmvf_kernel.cuh"

#include "integration/weights.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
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

// About 90% of the weights have exponents in a narrow range (dictionary hits), about 10% are arbitrary
// 16-bit patterns: NaN, infinities, zeros and subnormals among them (escapes).
__global__ void generate_weights(uint16_t * w, uint32_t count, uint32_t seed) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        const uint32_t a = mix(i * 2u + 1u + seed);
        const uint32_t b = mix(i * 2u + 2u + seed);
        w[i] = uint16_t(a % 10u == 0 ? b & 0xffffu : (b & 0x807fu) | ((116u + (a >> 8) % 12u) << 7));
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

template <int block_size>
void upstream_launch(const nv_bfloat16 * x, const float * y, float * dst, uint32_t rows, uint32_t k) {
    const ggml_cuda_mm_fusion_args_device fusion{};
    mul_mat_vec_f<nv_bfloat16, float, 1, block_size, false, false, float>
        <<<dim3(rows, 1, 1), dim3(block_size, 1, 1), 32 * sizeof(float)>>>(
            x, y, nullptr, fusion, dst, int(k / 2), make_uint3(0, 0, 0), int(k), int(k / 2), int(rows),
            make_uint3(1, 0, 1), 0, 0, 0, make_uint3(1, 0, 1), 0, 0, 0, 0);
}

bool upstream(uint32_t threads, const nv_bfloat16 * x, const float * y, float * dst, uint32_t rows, uint32_t k) {
    switch (threads) {
        case 32: upstream_launch<32>(x, y, dst, rows, k); return true;
        case 64: upstream_launch<64>(x, y, dst, rows, k); return true;
        case 96: upstream_launch<96>(x, y, dst, rows, k); return true;
        case 128: upstream_launch<128>(x, y, dst, rows, k); return true;
        case 160: upstream_launch<160>(x, y, dst, rows, k); return true;
        case 192: upstream_launch<192>(x, y, dst, rows, k); return true;
        case 224: upstream_launch<224>(x, y, dst, rows, k); return true;
        case 256: upstream_launch<256>(x, y, dst, rows, k); return true;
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

const char * format_name(length_format format) {
    return format == length_format::adaptive ? "adaptive" : "fixed";
}

const char * path_name(lut_path path) {
    switch (path) {
        case lut_path::global: return "global";
        case lut_path::expanded_global: return "expanded_global";
        default: return "expanded_texture";
    }
}

bool is_zero(const retransmit::compressed_weights & w) {
    const retransmit::compressed_weights zero{};
    return std::memcmp(&w, &zero, sizeof(w)) == 0;
}

// Destination words beyond the rows of the single column.
constexpr uint32_t kPadding = 7;
// Both destination buffers start as 0x7f7f7f7f words; every word must end identical.
constexpr uint32_t kUntouched = 0x7f7f7f7fu;

bool run(uint32_t rows, uint32_t k, length_format format, lut_path path, uint32_t seed, bool & pass) {
    const size_t count = size_t(rows) * k;
    const size_t dst_count = size_t(rows) + kPadding;
    uint16_t * raw = nullptr;
    float * y = nullptr;
    float * dst = nullptr;
    unsigned long long * counts = nullptr;
    RETRANSMIT_CHECK(cudaMalloc(&raw, count * sizeof(uint16_t)));
    RETRANSMIT_CHECK(cudaMalloc(&y, size_t(k) * sizeof(float)));
    RETRANSMIT_CHECK(cudaMalloc(&dst, 2 * dst_count * sizeof(float)));
    RETRANSMIT_CHECK(cudaMalloc(&counts, 2 * sizeof(unsigned long long)));
    RETRANSMIT_CHECK(cudaMemset(counts, 0, 2 * sizeof(unsigned long long)));
    RETRANSMIT_CHECK(cudaMemset(dst, 0x7f, 2 * dst_count * sizeof(float)));
    generate_weights<<<1024, 256>>>(raw, uint32_t(count), seed);
    generate_floats<<<256, 256>>>(y, k, 1234u + seed);
    RETRANSMIT_CHECK(cudaGetLastError());

    retransmit::compressed_weights w{};
    RETRANSMIT_CHECK(retransmit::compress_weights(raw, rows, k, format, path, w, nullptr));
    const uint32_t threads = retransmit::mmvf_block_size(k);
    const size_t expected_bytes = size_t(w.encoded.payload_words) * 4 + (size_t(rows) + 1) * 4 +
                                  size_t(rows) * threads / 32 * 2 + size_t(rows) * k / 2 * 2 +
                                  size_t(retransmit::lut_entries) * 8;
    const bool layout_ok = w.device_bytes == expected_bytes && w.weights.shape.rows == rows && w.weights.shape.k == k &&
                           w.weights.shape.threads == threads && w.weights.format == format && w.weights.path == path &&
                           w.lut != nullptr &&
                           (path == lut_path::expanded_texture
                                ? w.weights.operand.lut == nullptr && w.weights.operand.lut_texture != 0
                                : w.weights.operand.lut == w.lut && w.weights.operand.lut_texture == 0);

    if (!upstream(threads, reinterpret_cast<const nv_bfloat16 *>(raw), y, dst, rows, k)) {
        std::fprintf(stderr, "unsupported upstream launch\n");
        return false;
    }
    RETRANSMIT_CHECK(cudaGetLastError());
    RETRANSMIT_CHECK(retransmit::mul_mat_vec(w.weights, nullptr, y, dst + dst_count, 1, k, rows, nullptr));
    compare<<<256, 256>>>(reinterpret_cast<const uint32_t *>(dst), reinterpret_cast<const uint32_t *>(dst + dst_count),
                          dst_count, kUntouched, counts, counts + 1);
    RETRANSMIT_CHECK(cudaGetLastError());
    RETRANSMIT_CHECK(cudaDeviceSynchronize());
    unsigned long long got[2];
    RETRANSMIT_CHECK(cudaMemcpy(got, counts, sizeof(got), cudaMemcpyDeviceToHost));
    const size_t device_bytes = w.device_bytes;
    const bool freed = retransmit::free_compressed_weights(w) == cudaSuccess && is_zero(w);
    const bool ok = layout_ok && freed && got[0] == 0 && got[1] == rows;
    std::printf("WEIGHTS_%s %u %u %s %s threads=%u mismatch=%llu written=%llu device_bytes=%zu expected_bytes=%zu "
                "raw_bytes=%zu\n",
                ok ? "PASS" : "FAIL", rows, k, format_name(format), path_name(path), threads, got[0], got[1],
                device_bytes, expected_bytes, count * sizeof(uint16_t));
    pass = pass && ok;
    RETRANSMIT_CHECK(cudaFree(raw));
    RETRANSMIT_CHECK(cudaFree(y));
    RETRANSMIT_CHECK(cudaFree(dst));
    RETRANSMIT_CHECK(cudaFree(counts));
    return true;
}

struct Reject {
    const char * name;
    uint32_t offset; // in uint16_t elements from a 4-byte aligned buffer
    bool null_raw;
    uint32_t rows;
    uint32_t k;
    length_format format;
    lut_path path;
};

bool rejects(bool & pass) {
    uint16_t * raw = nullptr;
    RETRANSMIT_CHECK(cudaMalloc(&raw, 64 * sizeof(uint16_t)));
    RETRANSMIT_CHECK(cudaMemset(raw, 0, 64 * sizeof(uint16_t)));
    const Reject cases[] = {
        {"null_raw", 0, true, 4, 8, length_format::fixed, lut_path::global},
        {"misaligned_raw", 1, false, 4, 8, length_format::fixed, lut_path::global},
        {"zero_rows", 0, false, 0, 8, length_format::fixed, lut_path::global},
        {"zero_k", 0, false, 4, 0, length_format::fixed, lut_path::global},
        {"odd_k", 0, false, 4, 7, length_format::fixed, lut_path::global},
        {"too_many_pairs", 0, false, 65536, 65536, length_format::fixed, lut_path::global},
        {"unknown_format", 0, false, 4, 8, length_format(2), lut_path::global},
        {"unknown_path", 0, false, 4, 8, length_format::adaptive, lut_path(3)},
    };
    for (const Reject & c : cases) {
        retransmit::compressed_weights w;
        std::memset(&w, 0xa5, sizeof(w));
        const cudaError_t err =
            retransmit::compress_weights(c.null_raw ? nullptr : raw + c.offset, c.rows, c.k, c.format, c.path, w, nullptr);
        const bool ok = err == cudaErrorInvalidValue && is_zero(w);
        std::printf("WEIGHTS_REJECT_%s %s error=%s\n", ok ? "PASS" : "FAIL", c.name, cudaGetErrorName(err));
        pass = pass && ok;
    }
    retransmit::compressed_weights zero{};
    const cudaError_t err = retransmit::free_compressed_weights(zero);
    const bool ok = err == cudaSuccess && is_zero(zero);
    std::printf("WEIGHTS_FREE_ZEROED_%s error=%s\n", ok ? "PASS" : "FAIL", cudaGetErrorName(err));
    pass = pass && ok;
    RETRANSMIT_CHECK(cudaFree(raw));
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
    const uint32_t shapes[][2] = {{1, 2}, {3, 96}, {32, 2560}, {257, 4096}, {64, 9216}, {1024, 2560}};
    bool pass = true;
    uint32_t seed = 0;
    for (const auto & s : shapes) {
        for (length_format f : {length_format::fixed, length_format::adaptive}) {
            for (lut_path p : {lut_path::global, lut_path::expanded_global, lut_path::expanded_texture}) {
                if (!run(s[0], s[1], f, p, seed++, pass)) {
                    return 2;
                }
            }
        }
    }
    if (!rejects(pass)) {
        return 2;
    }
    std::printf("WEIGHTS_%s\n", pass ? "ALL_PASS" : "ALL_FAIL");
    return pass ? 0 : 1;
}
