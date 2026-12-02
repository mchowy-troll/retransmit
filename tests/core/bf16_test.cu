// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marcin Gluziński
// Exhaustive GPU qualification of src/core/bf16.cuh: all 2^16 words, all 2^32 pairs and all 2^32
// (exponent pair, residual pair) combinations of the bit-position helpers.
// The oracle uses PTX bit-field extraction instead of the shifts and masks under test.
#include "core/bf16.cuh"

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace {

enum Counter : int {
    kChecked,
    kRoundTrip,
    kOracle,
    kRange,
    kMaskedInput,
    kNegativeUndetected,
    kNan,
    kInf,
    kZero,
    kSubnormal,
    kCounterCount
};

const char * const kCounterNames[kCounterCount] = {
    "checked", "round_trip_mismatch", "oracle_mismatch", "range_violation", "masked_input_mismatch",
    "negative_undetected", "nan", "inf", "zero", "subnormal",
};

__device__ __forceinline__ uint32_t oracle_field(uint32_t v, uint32_t pos, uint32_t len) {
    uint32_t r;
    asm("bfe.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(v), "r"(pos), "r"(len));
    return r;
}

__device__ __forceinline__ void add(unsigned long long * counters, int i, unsigned long long v) {
    if (v) {
        atomicAdd(counters + i, v);
    }
}

__global__ void single_kernel(unsigned long long * counters) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i > 0xffffu) {
        return;
    }
    const uint16_t w = uint16_t(i);
    const uint32_t e = retransmit::bf16_exponent(w);
    const uint32_t r = retransmit::bf16_residual(w);
    const uint32_t e_oracle = oracle_field(i, 7, 8);
    const uint32_t r_oracle = oracle_field(i, 0, 7) | (oracle_field(i, 15, 1) << 7);
    const float f = __uint_as_float(i << 16);

    add(counters, kChecked, 1);
    add(counters, kRoundTrip, retransmit::bf16_join(e, r) != w);
    add(counters, kOracle, e != e_oracle || r != r_oracle);
    add(counters, kRange, e > 0xffu || r > 0xffu);
    add(counters, kMaskedInput, retransmit::bf16_join(e | 0xffffff00u, r | 0xffffff00u) != w);
    add(counters, kNegativeUndetected,
        (unsigned long long) (retransmit::bf16_join(e ^ 1u, r) == w) +
        (unsigned long long) (retransmit::bf16_join(e, r ^ 1u) == w) +
        (unsigned long long) (retransmit::bf16_join(e, r ^ 0x80u) == w));
    add(counters, kNan, isnan(f));
    add(counters, kInf, isinf(f));
    add(counters, kZero, f == 0.0f);
    add(counters, kSubnormal, f != 0.0f && fabsf(f) < FLT_MIN);
}

__global__ void pair_kernel(unsigned long long * counters) {
    unsigned long long checked = 0;
    unsigned long long round_trip = 0;
    unsigned long long oracle = 0;
    unsigned long long range = 0;
    unsigned long long negative = 0;
    const unsigned long long stride = (unsigned long long) gridDim.x * blockDim.x;
    for (unsigned long long i = (unsigned long long) blockIdx.x * blockDim.x + threadIdx.x; i < (1ull << 32); i += stride) {
        const uint32_t x = uint32_t(i);
        const uint32_t e = retransmit::bf16_pair_exponents(x);
        const uint32_t r = retransmit::bf16_pair_residual(x);
        const uint32_t e_oracle = oracle_field(x, 7, 8) | (oracle_field(x, 23, 8) << 8);
        const uint32_t r_oracle = oracle_field(x, 0, 7) | (oracle_field(x, 15, 1) << 7) |
                                  (oracle_field(x, 16, 7) << 8) | (oracle_field(x, 31, 1) << 15);
        const uint32_t bit = 1u << ((x >> 7) & 15u);

        ++checked;
        round_trip += retransmit::bf16_pair_join(e, r) != x;
        oracle += e != e_oracle || r != r_oracle;
        range += e > 0xffffu;
        negative += (retransmit::bf16_pair_join(e ^ bit, r) == x) + (retransmit::bf16_pair_join(e, r ^ bit) == x);
    }
    add(counters, kChecked, checked);
    add(counters, kRoundTrip, round_trip);
    add(counters, kOracle, oracle);
    add(counters, kRange, range);
    add(counters, kNegativeUndetected, negative);
}

// bf16_pair_exponent_bits(e) | bf16_pair_residual_bits(r) == bf16_pair_join(e, r) for all 16-bit e and r.
__global__ void split_bits_kernel(unsigned long long * counters) {
    unsigned long long checked = 0;
    unsigned long long mismatch = 0;
    const unsigned long long stride = (unsigned long long) gridDim.x * blockDim.x;
    for (unsigned long long i = (unsigned long long) blockIdx.x * blockDim.x + threadIdx.x; i < (1ull << 32); i += stride) {
        const uint32_t e = uint32_t(i) & 0xffffu;
        const uint32_t r = uint32_t(i >> 16);
        ++checked;
        mismatch += (retransmit::bf16_pair_exponent_bits(e) | retransmit::bf16_pair_residual_bits(r)) !=
                    retransmit::bf16_pair_join(e, r);
    }
    add(counters, 0, checked);
    add(counters, 1, mismatch);
}

#define RETRANSMIT_CHECK(call)                                                                      \
    do {                                                                                            \
        const cudaError_t err_ = (call);                                                            \
        if (err_ != cudaSuccess) {                                                                  \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); \
            return 2;                                                                               \
        }                                                                                           \
    } while (0)

bool report(const char * name, const unsigned long long * got, const unsigned long long * expected) {
    bool pass = true;
    std::printf("RETRANSMIT_BF16_%s", name);
    for (int i = 0; i < kCounterCount; ++i) {
        std::printf(",%s=%llu", kCounterNames[i], got[i]);
        pass = pass && got[i] == expected[i];
    }
    std::printf(",%s\n", pass ? "PASS" : "FAIL");
    return pass;
}

} // namespace

int main() {
    int device = 0;
    cudaDeviceProp prop{};
    RETRANSMIT_CHECK(cudaGetDevice(&device));
    RETRANSMIT_CHECK(cudaGetDeviceProperties(&prop, device));
    std::printf("RETRANSMIT_DEVICE,%s,cc=%d.%d,sm=%d\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    unsigned long long * d_counters = nullptr;
    RETRANSMIT_CHECK(cudaMalloc(&d_counters, (2 * kCounterCount + 2) * sizeof(unsigned long long)));
    RETRANSMIT_CHECK(cudaMemset(d_counters, 0, (2 * kCounterCount + 2) * sizeof(unsigned long long)));

    single_kernel<<<256, 256>>>(d_counters);
    RETRANSMIT_CHECK(cudaGetLastError());
    pair_kernel<<<prop.multiProcessorCount * 16, 256>>>(d_counters + kCounterCount);
    RETRANSMIT_CHECK(cudaGetLastError());
    split_bits_kernel<<<prop.multiProcessorCount * 16, 256>>>(d_counters + 2 * kCounterCount);
    RETRANSMIT_CHECK(cudaGetLastError());
    RETRANSMIT_CHECK(cudaDeviceSynchronize());

    unsigned long long got[2 * kCounterCount + 2];
    RETRANSMIT_CHECK(cudaMemcpy(got, d_counters, sizeof(got), cudaMemcpyDeviceToHost));
    RETRANSMIT_CHECK(cudaFree(d_counters));

    const unsigned long long expected_single[kCounterCount] = {65536, 0, 0, 0, 0, 0, 254, 2, 2, 254};
    const unsigned long long expected_pair[kCounterCount] = {1ull << 32, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    const bool single_pass = report("SINGLE", got, expected_single);
    const bool pair_pass = report("PAIR", got + kCounterCount, expected_pair);
    const unsigned long long * split = got + 2 * kCounterCount;
    const bool split_pass = split[0] == (1ull << 32) && split[1] == 0;
    std::printf("RETRANSMIT_BF16_SPLIT_BITS,checked=%llu,mismatch=%llu,%s\n", split[0], split[1],
                split_pass ? "PASS" : "FAIL");
    const bool pass = single_pass && pair_pass && split_pass;
    std::printf("RETRANSMIT_BF16_%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
