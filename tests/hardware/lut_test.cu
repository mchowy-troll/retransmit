// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marcin Gluziński
// GPU qualification of src/hardware/lut.cu: every entry of the expanded LUT against its definition, with the
// exponent bits taken from bf16_pair_join(symbol, 0), and every texture read against the read from memory.
#include "hardware/lut.cuh"

#include "core/bf16.cuh"
#include "core/decoder.cuh"
#include "core/model.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <initializer_list>

namespace {

using retransmit::lut_entry;

__device__ __forceinline__ uint32_t mix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// kNarrow draws both exponents from 8 values: 64 pairs, all in the dictionary, no escapes.
enum Dataset : int { kConcentrated, kNarrow, kUniform, kAllBf16 };

__global__ void generate_weights(uint32_t * pairs, uint32_t count, int dataset) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        const uint32_t a = mix(i * 2u + 1u);
        const uint32_t b = mix(i * 2u + 2u);
        uint32_t lo = 0;
        uint32_t hi = 0;
        if (dataset == kConcentrated) {
            lo = (a & 0x807fu) | ((a % 7u == 0 ? 110u + (a >> 8) % 21u : 120u + (a >> 9) % 5u) << 7);
            hi = (b & 0x807fu) | ((b % 7u == 0 ? 110u + (b >> 8) % 21u : 120u + (b >> 9) % 5u) << 7);
        } else if (dataset == kNarrow) {
            lo = (a & 0x807fu) | ((120u + (a >> 9) % 8u) << 7);
            hi = (b & 0x807fu) | ((120u + (b >> 9) % 8u) << 7);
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

enum Counter : int {
    kChecked,
    kEscapeEntries,
    kSingleMismatch,
    kPairMismatch,
    kTerminalMismatch,
    kTextureMismatch,
    kCounterCount
};

__global__ void check_kernel(const lut_entry * lut, const lut_entry * expanded, cudaTextureObject_t texture,
                             unsigned long long * counters) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= retransmit::lut_entries) {
        return;
    }
    const lut_entry original = lut[i];
    const lut_entry got = retransmit::memory_lut{expanded}(i);
    const lut_entry fetched = retransmit::texture_lut{texture}(i);
    const bool escape = i >= retransmit::lut_pair_base && i < retransmit::lut_terminal_base &&
                        original.symbol == retransmit::escape_symbol;
    const uint32_t expected = i < retransmit::lut_pair_base || escape ? original.symbol
                                                                      : retransmit::bf16_pair_join(original.symbol, 0);
    const bool wrong = got.fd != original.fd || got.symbol != expected;
    const int region = i < retransmit::lut_pair_base     ? kSingleMismatch
                       : i < retransmit::lut_terminal_base ? kPairMismatch
                                                           : kTerminalMismatch;
    atomicAdd(counters + kChecked, 1ull);
    if (escape) {
        atomicAdd(counters + kEscapeEntries, 1ull);
    }
    if (wrong) {
        atomicAdd(counters + region, 1ull);
    }
    if (fetched.fd != got.fd || fetched.symbol != got.symbol) {
        atomicAdd(counters + kTextureMismatch, 1ull);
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

struct Set {
    const char * name;
    int dataset;
    uint32_t pair_count;
    bool escapes;
};

bool run(const Set & set, bool & pass) {
    uint32_t * pairs = nullptr;
    retransmit::model_workspace workspace{};
    retransmit::model_output model{};
    lut_entry * expanded = nullptr;
    unsigned long long * counters = nullptr;
    RETRANSMIT_CHECK(cudaMalloc(&pairs, size_t(set.pair_count) * sizeof(uint32_t)));
    RETRANSMIT_CHECK(cudaMalloc(&workspace.partitions, size_t(retransmit::histogram_partitions) *
                                                           retransmit::pair_symbols * sizeof(uint32_t)));
    RETRANSMIT_CHECK(cudaMalloc(&workspace.histogram, retransmit::pair_symbols * sizeof(uint32_t)));
    RETRANSMIT_CHECK(cudaMalloc(&model.stats, sizeof(retransmit::model)));
    RETRANSMIT_CHECK(cudaMalloc(&model.rank_of_pair, retransmit::pair_symbols * sizeof(uint32_t)));
    RETRANSMIT_CHECK(cudaMalloc(&model.lut, retransmit::lut_entries * sizeof(lut_entry)));
    RETRANSMIT_CHECK(cudaMalloc(&expanded, retransmit::lut_entries * sizeof(lut_entry)));
    RETRANSMIT_CHECK(cudaMalloc(&counters, kCounterCount * sizeof(unsigned long long)));
    RETRANSMIT_CHECK(cudaMemset(counters, 0, kCounterCount * sizeof(unsigned long long)));
    generate_weights<<<1024, 256>>>(pairs, set.pair_count, set.dataset);
    RETRANSMIT_CHECK(cudaGetLastError());
    RETRANSMIT_CHECK(retransmit::build_model(pairs, set.pair_count, workspace, model, nullptr));
    RETRANSMIT_CHECK(retransmit::expand_lut(model.lut, expanded, nullptr));
    cudaTextureObject_t texture = 0;
    RETRANSMIT_CHECK(retransmit::create_lut_texture(expanded, &texture));
    check_kernel<<<(retransmit::lut_entries + 255) / 256, 256>>>(model.lut, expanded, texture, counters);
    RETRANSMIT_CHECK(cudaGetLastError());
    RETRANSMIT_CHECK(cudaDeviceSynchronize());
    unsigned long long got[kCounterCount];
    RETRANSMIT_CHECK(cudaMemcpy(got, counters, sizeof(got), cudaMemcpyDeviceToHost));
    const bool ok = got[kChecked] == retransmit::lut_entries && (got[kEscapeEntries] != 0) == set.escapes &&
                    got[kSingleMismatch] == 0 && got[kPairMismatch] == 0 && got[kTerminalMismatch] == 0 &&
                    got[kTextureMismatch] == 0;
    std::printf("RETRANSMIT_LUT_%s,pairs=%u,checked=%llu,escape_entries=%llu,single_mismatch=%llu,pair_mismatch=%llu,"
                "terminal_mismatch=%llu,texture_mismatch=%llu,%s\n",
                set.name, set.pair_count, got[kChecked], got[kEscapeEntries], got[kSingleMismatch], got[kPairMismatch],
                got[kTerminalMismatch], got[kTextureMismatch], ok ? "PASS" : "FAIL");
    pass = pass && ok;
    RETRANSMIT_CHECK(retransmit::destroy_lut_texture(texture));
    for (void * p : {static_cast<void *>(pairs), static_cast<void *>(workspace.partitions),
                     static_cast<void *>(workspace.histogram), static_cast<void *>(model.stats),
                     static_cast<void *>(model.rank_of_pair), static_cast<void *>(model.lut),
                     static_cast<void *>(expanded), static_cast<void *>(counters)}) {
        RETRANSMIT_CHECK(cudaFree(p));
    }
    return true;
}

bool arguments(bool & pass) {
    lut_entry * buffer = nullptr;
    RETRANSMIT_CHECK(cudaMalloc(&buffer, 2 * retransmit::lut_entries * sizeof(lut_entry)));
    cudaTextureObject_t texture = 0;
    const bool ok = retransmit::expand_lut(nullptr, buffer, nullptr) == cudaErrorInvalidValue &&
                    retransmit::expand_lut(buffer, nullptr, nullptr) == cudaErrorInvalidValue &&
                    retransmit::expand_lut(buffer, buffer, nullptr) == cudaErrorInvalidValue &&
                    retransmit::create_lut_texture(nullptr, &texture) == cudaErrorInvalidValue &&
                    retransmit::create_lut_texture(buffer, nullptr) == cudaErrorInvalidValue &&
                    retransmit::destroy_lut_texture(0) == cudaErrorInvalidValue && texture == 0;
    std::printf("RETRANSMIT_LUT_ARGUMENTS,rejects_bad_calls=%d,%s\n", ok, ok ? "PASS" : "FAIL");
    pass = pass && ok;
    RETRANSMIT_CHECK(cudaGetLastError());
    RETRANSMIT_CHECK(cudaFree(buffer));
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
    const Set sets[] = {
        {"CONCENTRATED", kConcentrated, 1u << 20, true},
        {"NARROW", kNarrow, 1u << 20, false},
        {"UNIFORM", kUniform, 1u << 18, true},
        {"ALL_BF16", kAllBf16, 1u << 15, true},
        {"SINGLE_PAIR", kNarrow, 1, false},
    };
    bool pass = true;
    for (const Set & set : sets) {
        if (!run(set, pass)) {
            return 2;
        }
    }
    if (!arguments(pass)) {
        return 2;
    }
    std::printf("RETRANSMIT_LUT_%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
