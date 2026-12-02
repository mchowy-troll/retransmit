// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marcin Gluziński
// GPU qualification of src/integration/weights.cu: compress_weights on row-major BF16 matrices in host memory,
// in portions of one row, about a third of the rows and the whole matrix. The encoded matrix must be
// bit-identical to encode_matrix on the whole matrix in device memory; mul_mat_vec on the result, launched with
// programmatic stream serialization on a stream of its own, against the original llama.cpp mul_mat_vec_f on the
// raw weights: the whole destination buffers, padding included, must be bit-identical.
// Also checks memory accounting, rejected arguments and release of a zeroed structure.
// upstream_mmvf_kernel.cuh is generated at configure time from llama.cpp ggml/src/ggml-cuda/mmvf.cu.
#include "upstream_mmvf_kernel.cuh"

#include "core/decode_rows.cuh"
#include "core/encoder.cuh"
#include "core/model.cuh"
#include "integration/weights.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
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

bool is_zero(const retransmit::compressed_weights & w) {
    const retransmit::compressed_weights zero{};
    return std::memcmp(&w, &zero, sizeof(w)) == 0;
}

// Destination words beyond the rows of the single column.
constexpr uint32_t kPadding = 7;
// Both destination buffers start as 0x7f7f7f7f words; every word must end identical.
constexpr uint32_t kUntouched = 0x7f7f7f7fu;

template <class T> bool same_device_bytes(const T * a, const T * b, size_t count) {
    if (count == 0) {
        return true;
    }
    if (!a || !b) {
        return false;
    }
    std::vector<unsigned char> ha(count * sizeof(T));
    std::vector<unsigned char> hb(count * sizeof(T));
    if (cudaMemcpy(ha.data(), a, ha.size(), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(hb.data(), b, hb.size(), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return false;
    }
    return std::memcmp(ha.data(), hb.data(), ha.size()) == 0;
}

// The reference encoding: build_model and encode_matrix on the whole matrix in device memory.
bool reference(const uint16_t * raw, uint32_t rows, uint32_t k, retransmit::encoded_matrix & ref) {
    retransmit::model_workspace workspace{};
    retransmit::model_output model{};
    RETRANSMIT_CHECK(cudaMalloc(&workspace.partitions,
                                size_t(retransmit::histogram_partitions) * retransmit::pair_symbols * sizeof(uint32_t)));
    RETRANSMIT_CHECK(cudaMalloc(&workspace.histogram, retransmit::pair_symbols * sizeof(uint32_t)));
    RETRANSMIT_CHECK(cudaMalloc(&model.stats, sizeof(retransmit::model)));
    RETRANSMIT_CHECK(cudaMalloc(&model.rank_of_pair, retransmit::pair_symbols * sizeof(uint32_t)));
    RETRANSMIT_CHECK(cudaMalloc(&model.lut, retransmit::lut_entries * sizeof(retransmit::lut_entry)));
    const uint32_t * pairs = reinterpret_cast<const uint32_t *>(raw);
    const retransmit::matrix_shape shape{rows, k, retransmit::mmvf_block_size(k)};
    RETRANSMIT_CHECK(retransmit::build_model(pairs, uint32_t(uint64_t(rows) * k / 2), workspace, model, nullptr));
    RETRANSMIT_CHECK(retransmit::encode_matrix(pairs, shape, model, ref, nullptr));
    RETRANSMIT_CHECK(cudaFree(workspace.partitions));
    RETRANSMIT_CHECK(cudaFree(workspace.histogram));
    RETRANSMIT_CHECK(cudaFree(model.stats));
    RETRANSMIT_CHECK(cudaFree(model.rank_of_pair));
    RETRANSMIT_CHECK(cudaFree(model.lut));
    return true;
}

// Bound on the temporary device memory: the chunked encoder (portion buffers and 12 bytes per group plus one
// offset), the portion buffer of raw weights, the model workspace and the model output.
size_t temporary_bound(uint32_t rows, uint32_t k, uint32_t chunk_rows) {
    const size_t threads = retransmit::mmvf_block_size(k);
    const size_t warps = threads / 32;
    const size_t groups = size_t(rows) * warps;
    const size_t chunk_streams = size_t(chunk_rows) * threads;
    const size_t stride = 3 * ((k / 2 + threads - 1) / threads);
    const size_t encoder = chunk_streams * stride * 2 + chunk_streams * 4 * 2 + size_t(chunk_rows) * warps * 4 * 2 +
                           groups * 12 + 4;
    const size_t chunk = size_t(chunk_rows) * k * 2;
    const size_t workspace = (size_t(retransmit::histogram_partitions) + 1) * retransmit::pair_symbols * 4;
    const size_t model = sizeof(retransmit::model) + size_t(retransmit::pair_symbols) * 4 +
                         size_t(retransmit::lut_entries) * sizeof(retransmit::lut_entry);
    return encoder + chunk + workspace + model;
}

bool run(uint32_t rows, uint32_t k, size_t chunk_bytes, uint32_t seed, bool & pass) {
    const size_t count = size_t(rows) * k;
    const size_t dst_count = size_t(rows) + kPadding;
    const size_t fitting_rows = chunk_bytes / (size_t(k) * 2);
    const uint32_t chunk_rows = fitting_rows == 0 ? 1u : fitting_rows < rows ? uint32_t(fitting_rows) : rows;
    uint16_t * raw = nullptr;
    float * y = nullptr;
    float * dst = nullptr;
    unsigned long long * counts = nullptr;
    cudaStream_t stream = nullptr;
    RETRANSMIT_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    RETRANSMIT_CHECK(cudaMalloc(&raw, count * sizeof(uint16_t)));
    RETRANSMIT_CHECK(cudaMalloc(&y, size_t(k) * sizeof(float)));
    RETRANSMIT_CHECK(cudaMalloc(&dst, 2 * dst_count * sizeof(float)));
    RETRANSMIT_CHECK(cudaMalloc(&counts, 2 * sizeof(unsigned long long)));
    RETRANSMIT_CHECK(cudaMemset(counts, 0, 2 * sizeof(unsigned long long)));
    RETRANSMIT_CHECK(cudaMemset(dst, 0x7f, 2 * dst_count * sizeof(float)));
    generate_weights<<<1024, 256>>>(raw, uint32_t(count), seed);
    generate_floats<<<256, 256>>>(y, k, 1234u + seed);
    RETRANSMIT_CHECK(cudaGetLastError());
    std::vector<uint16_t> host(count);
    RETRANSMIT_CHECK(cudaMemcpy(host.data(), raw, count * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    RETRANSMIT_CHECK(cudaDeviceSynchronize());

    retransmit::encoded_matrix ref{};
    if (!reference(raw, rows, k, ref)) {
        return false;
    }
    retransmit::compressed_weights w{};
    RETRANSMIT_CHECK(retransmit::compress_weights(host.data(), rows, k, chunk_bytes, w, stream));
    const uint32_t threads = retransmit::mmvf_block_size(k);
    const size_t groups = size_t(rows) * threads / 32;
    const retransmit::encoded_matrix & e = w.encoded;
    const bool encoded_ok = e.payload_words == ref.payload_words && e.shape.rows == rows && e.shape.k == k &&
                            e.shape.threads == threads &&
                            same_device_bytes(e.payload, ref.payload, ref.payload_words) &&
                            same_device_bytes(e.row_base, ref.row_base, size_t(rows) + 1) &&
                            same_device_bytes(e.group_offset, ref.group_offset, groups) &&
                            same_device_bytes(e.residual, ref.residual, count / 2);
    RETRANSMIT_CHECK(retransmit::free_encoded_matrix(ref));
    const size_t expected_bytes = size_t(w.encoded.payload_words) * 4 + (size_t(rows) + 1) * 4 +
                                  size_t(rows) * threads / 32 * 2 + size_t(rows) * k / 2 * 2 +
                                  size_t(retransmit::lut_entries) * 8;
    const size_t bound = temporary_bound(rows, k, chunk_rows);
    const bool layout_ok = w.device_bytes == expected_bytes && w.weights.shape.rows == rows && w.weights.shape.k == k &&
                           w.weights.shape.threads == threads &&
                           w.lut != nullptr && w.peak_temporary_bytes > 0 && w.peak_temporary_bytes <= bound &&
                           w.weights.operand.lut == w.lut;

    if (!upstream(threads, reinterpret_cast<const nv_bfloat16 *>(raw), y, dst, rows, k)) {
        std::fprintf(stderr, "unsupported upstream launch\n");
        return false;
    }
    RETRANSMIT_CHECK(cudaGetLastError());
    RETRANSMIT_CHECK(cudaDeviceSynchronize());
    RETRANSMIT_CHECK(retransmit::mul_mat_vec(w.weights, nullptr, y, dst + dst_count, 1, k, rows, stream, true));
    RETRANSMIT_CHECK(cudaStreamSynchronize(stream));
    compare<<<256, 256>>>(reinterpret_cast<const uint32_t *>(dst), reinterpret_cast<const uint32_t *>(dst + dst_count),
                          dst_count, kUntouched, counts, counts + 1);
    RETRANSMIT_CHECK(cudaGetLastError());
    RETRANSMIT_CHECK(cudaDeviceSynchronize());
    unsigned long long got[2];
    RETRANSMIT_CHECK(cudaMemcpy(got, counts, sizeof(got), cudaMemcpyDeviceToHost));
    const size_t device_bytes = w.device_bytes;
    const size_t peak = w.peak_temporary_bytes;
    const bool freed = retransmit::free_compressed_weights(w) == cudaSuccess && is_zero(w);
    const bool ok = encoded_ok && layout_ok && freed && got[0] == 0 && got[1] == rows;
    std::printf("WEIGHTS_%s %u %u %u threads=%u encoded_identical=%d mismatch=%llu written=%llu device_bytes=%zu "
                "expected_bytes=%zu raw_bytes=%zu chunk_bytes=%zu peak_temporary_bytes=%zu temporary_bound=%zu\n",
                ok ? "PASS" : "FAIL", rows, k, chunk_rows, threads,
                int(encoded_ok), got[0], got[1], device_bytes, expected_bytes, count * sizeof(uint16_t), chunk_bytes,
                peak, bound);
    pass = pass && ok;
    RETRANSMIT_CHECK(cudaFree(raw));
    RETRANSMIT_CHECK(cudaFree(y));
    RETRANSMIT_CHECK(cudaFree(dst));
    RETRANSMIT_CHECK(cudaFree(counts));
    RETRANSMIT_CHECK(cudaStreamDestroy(stream));
    return true;
}

struct Reject {
    const char * name;
    bool null_raw;
    uint32_t rows;
    uint32_t k;
    size_t chunk_bytes;
};

bool rejects(bool & pass) {
    std::vector<uint16_t> raw(64, 0);
    const Reject cases[] = {
        {"null_raw", true, 4, 8, 64},
        {"zero_rows", false, 0, 8, 64},
        {"zero_k", false, 4, 0, 64},
        {"odd_k", false, 4, 7, 64},
        {"too_many_pairs", false, 65536, 65536, 64},
        {"zero_chunk_bytes", false, 4, 8, 0},
    };
    for (const Reject & c : cases) {
        retransmit::compressed_weights w;
        std::memset(&w, 0xa5, sizeof(w));
        const cudaError_t err = retransmit::compress_weights(c.null_raw ? nullptr : raw.data(), c.rows, c.k,
                                                             c.chunk_bytes, w, nullptr);
        const bool ok = err == cudaErrorInvalidValue && is_zero(w);
        std::printf("WEIGHTS_REJECT_%s %s error=%s\n", ok ? "PASS" : "FAIL", c.name, cudaGetErrorName(err));
        pass = pass && ok;
    }
    retransmit::compressed_weights zero{};
    const cudaError_t err = retransmit::free_compressed_weights(zero);
    const bool ok = err == cudaSuccess && is_zero(zero);
    std::printf("WEIGHTS_FREE_ZEROED_%s error=%s\n", ok ? "PASS" : "FAIL", cudaGetErrorName(err));
    pass = pass && ok;
    return true;
}

bool empty(const retransmit::compressed_experts & w) {
    return !w.matrices && !w.operands && !w.experts.operands && w.experts.count == 0 &&
           w.experts.shape.rows == 0 && w.experts.shape.k == 0 && w.experts.shape.threads == 0 &&
           w.device_bytes == 0 && w.peak_temporary_bytes == 0;
}

bool run_experts(uint32_t rows, uint32_t k, bool & pass) {
    constexpr uint32_t count = 4;
    constexpr size_t chunk = size_t(8) << 20;
    constexpr size_t limit = size_t(64) << 20;
    const uint32_t elements = rows * k;
    uint16_t * raw = nullptr;
    uint16_t * decoded = nullptr;
    cudaStream_t stream = nullptr;
    RETRANSMIT_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    RETRANSMIT_CHECK(cudaMalloc(&raw, size_t(count) * elements * sizeof(uint16_t)));
    RETRANSMIT_CHECK(cudaMalloc(&decoded, size_t(elements) * sizeof(uint16_t)));
    for (uint32_t i = 0; i < count; ++i) {
        generate_weights<<<1024, 256, 0, stream>>>(raw + size_t(i) * elements, elements, 7 + i);
    }
    RETRANSMIT_CHECK(cudaStreamSynchronize(stream));
    std::vector<uint16_t> host(size_t(count) * elements);
    RETRANSMIT_CHECK(cudaMemcpy(host.data(), raw, host.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

    retransmit::compressed_experts w{};
    RETRANSMIT_CHECK(retransmit::compress_experts(host.data(), rows, k, count, chunk, w, stream));
    size_t bytes = count * sizeof(retransmit::mmvf_operand);
    size_t peak = 0;
    bool layout = w.matrices && w.operands && w.experts.operands == w.operands && w.experts.count == count &&
                  w.experts.shape.rows == rows && w.experts.shape.k == k &&
                  w.experts.shape.threads == retransmit::mmvf_block_size(k);
    retransmit::mmvf_operand table[count];
    RETRANSMIT_CHECK(cudaMemcpy(table, w.operands, sizeof(table), cudaMemcpyDeviceToHost));
    for (uint32_t i = 0; i < count; ++i) {
        const auto & matrix = w.matrices[i];
        const auto & operand = matrix.weights.operand;
        bytes += matrix.device_bytes;
        if (peak < matrix.peak_temporary_bytes) {
            peak = matrix.peak_temporary_bytes;
        }
        layout = layout && table[i].lut == operand.lut && table[i].view.payload == operand.view.payload &&
                 table[i].view.payload_words == operand.view.payload_words && table[i].view.row_base == operand.view.row_base &&
                 table[i].view.group_offset == operand.view.group_offset && table[i].view.residual == operand.view.residual;
        RETRANSMIT_CHECK(retransmit::decode_rows(table[i].view, table[i].lut, w.experts.shape, 0, rows, decoded, stream));
        RETRANSMIT_CHECK(cudaStreamSynchronize(stream));
        const bool ok = same_device_bytes(raw + size_t(i) * elements, decoded, elements);
        std::printf("EXPERT_WEIGHTS_DECODE_%s rows=%u k=%u expert=%u bf16_words=%u\n",
                    ok ? "PASS" : "FAIL", rows, k, i, elements);
        pass = pass && ok;
    }
    const bool accounting = layout && bytes == w.device_bytes && peak == w.peak_temporary_bytes && peak > 0 && peak <= limit;
    RETRANSMIT_CHECK(retransmit::free_compressed_experts(w));
    const bool ok = accounting && empty(w);
    std::printf("EXPERT_WEIGHTS_%s rows=%u k=%u experts=%u device_bytes=%zu peak_temporary=%zu zeroed=%d\n",
                ok ? "PASS" : "FAIL", rows, k, count, bytes, peak, empty(w));
    pass = pass && ok;
    RETRANSMIT_CHECK(cudaFree(raw));
    RETRANSMIT_CHECK(cudaFree(decoded));
    RETRANSMIT_CHECK(cudaStreamDestroy(stream));
    return true;
}

bool reject_experts(bool & pass) {
    const uint16_t raw[8]{};
    const struct { const char * name; const void * data; uint32_t rows, k, count; size_t chunk; } invalid[] = {
        {"null_raw", nullptr, 1, 2, 4, 64},
        {"zero_rows", raw, 0, 2, 4, 64},
        {"zero_k", raw, 1, 0, 4, 64},
        {"odd_k", raw, 1, 3, 4, 64},
        {"zero_count", raw, 1, 2, 0, 64},
        {"zero_chunk", raw, 1, 2, 4, 0},
        {"too_many_pairs", raw, 65536, 65536, 4, 64},
        {"temporary_limit", raw, 1, 40'000'000, 4, size_t(8) << 20},
    };
    for (const auto & c : invalid) {
        retransmit::compressed_experts w;
        std::memset(&w, 0xa5, sizeof(w));
        const auto err = retransmit::compress_experts(c.data, c.rows, c.k, c.count, c.chunk, w, nullptr);
        const bool ok = err == cudaErrorInvalidValue && empty(w);
        std::printf("EXPERT_WEIGHTS_REJECT_%s %s error=%s\n", ok ? "PASS" : "FAIL", c.name, cudaGetErrorName(err));
        pass = pass && ok;
    }
    retransmit::compressed_experts w{};
    RETRANSMIT_CHECK(retransmit::free_compressed_experts(w));
    const bool ok = empty(w);
    std::printf("EXPERT_WEIGHTS_FREE_ZEROED_%s\n", ok ? "PASS" : "FAIL");
    pass = pass && ok;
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
    // Keep the seeds of the three retained cases for each shape.
    uint32_t seed = 3;
    for (const auto & s : shapes) {
        // One row per portion; about three portions; the whole matrix.
        const size_t row_bytes = size_t(s[1]) * 2;
        const size_t third = (s[0] + 2) / 3;
        for (size_t chunk_bytes : {size_t(1), third * row_bytes + row_bytes / 2, size_t(s[0]) * row_bytes}) {
            if (!run(s[0], s[1], chunk_bytes, seed++, pass)) {
                return 2;
            }
        }
        seed += 15;
    }
    if (!rejects(pass) || !run_experts(9, 34, pass) || !run_experts(896, 2304, pass) ||
        !run_experts(2304, 896, pass) || !reject_experts(pass)) {
        return 2;
    }
    std::printf("WEIGHTS_%s\n", pass ? "ALL_PASS" : "ALL_FAIL");
    return pass ? 0 : 1;
}
