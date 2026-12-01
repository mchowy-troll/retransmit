// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marcin Gluziński
// GPU qualification of src/core/model.cu by properties that hold for any correct model:
// dictionary order and coverage, frequency sums, exchange optimality of the quantisation,
// a decode table that tiles every slot exactly once, terminal entries and determinism.
#include "core/model.cuh"

#include "core/bf16.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>

namespace {

using retransmit::dictionary_size;
using retransmit::escape_rank;
using retransmit::escape_symbol;
using retransmit::lut_entries;
using retransmit::lut_entry;
using retransmit::pair_symbols;
using retransmit::rans_scale;
using retransmit::single_symbols;

enum Check : int {
    kHistogramSum,
    kDictionaryOrder,
    kDictionaryCoverage,
    kUnusedRanks,
    kRankOfPair,
    kHits,
    kFrequencySupport,
    kFrequencySum,
    kOptimality,
    kTableTiling,
    kTableOrder,
    kTerminal,
    kCheckCount
};

const char * const kCheckNames[kCheckCount] = {
    "histogram_sum", "dictionary_order", "dictionary_coverage", "unused_ranks", "rank_of_pair", "hits",
    "frequency_support", "frequency_sum", "optimality", "table_tiling", "table_order", "terminal",
};

__device__ __forceinline__ uint32_t mix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

enum Dataset : int { kConcentrated, kUniform, kFew, kConstant, kSingle, kTies, kDatasetCount };

__global__ void generate(uint32_t * pairs, uint32_t count, int dataset) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        const uint32_t a = mix(i * 2u + 1u);
        const uint32_t b = mix(i * 2u + 2u);
        uint32_t lo = 0;
        uint32_t hi = 0;
        switch (dataset) {
            case kConcentrated:
                lo = (a & 0x807fu) | ((a % 7u == 0 ? 110u + (a >> 8) % 21u : 124u) << 7);
                hi = (b & 0x807fu) | ((b % 7u == 0 ? 110u + (b >> 8) % 21u : 124u) << 7);
                break;
            case kUniform:
                lo = a & 0xffffu;
                hi = b & 0xffffu;
                break;
            case kFew:
                lo = (a & 0x807fu) | ((100u + a % 7u) << 7);
                hi = (b & 0x807fu) | ((100u + (a >> 3) % 7u) << 7);
                break;
            case kConstant:
            case kSingle:
                lo = 0x3f80u;
                hi = 0xbf80u;
                break;
            default:
                lo = (a & 0x807fu) | ((i & 255u) << 7);
                hi = (b & 0x807fu) | (((i >> 8) & 255u) << 7);
                break;
        }
        pairs[i] = lo | (hi << 16);
    }
}

__global__ void oracle_histogram(const uint32_t * pairs, uint32_t count, uint32_t * histogram) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        atomicAdd(histogram + retransmit::bf16_pair_exponents(pairs[i]), 1u);
    }
}

__device__ __forceinline__ void fail(unsigned long long * errors, int check) {
    atomicAdd(errors + check, 1ull);
}

__device__ __forceinline__ void atomic_min_double(double * address, double value) {
    unsigned long long * bits = reinterpret_cast<unsigned long long *>(address);
    unsigned long long old = *bits;
    while (value < __longlong_as_double(old)) {
        const unsigned long long seen = atomicCAS(bits, old, __double_as_longlong(value));
        if (seen == old) {
            break;
        }
        old = seen;
    }
}

__device__ __forceinline__ void atomic_max_double(double * address, double value) {
    unsigned long long * bits = reinterpret_cast<unsigned long long *>(address);
    unsigned long long old = *bits;
    while (value > __longlong_as_double(old)) {
        const unsigned long long seen = atomicCAS(bits, old, __double_as_longlong(value));
        if (seen == old) {
            break;
        }
        old = seen;
    }
}

// count: per-symbol training counts; freq/cum: model under test; table: its decode table.
__device__ void check_quantisation(const uint32_t * count, uint32_t symbols, const uint32_t * freq,
                                   const uint32_t * cum, const lut_entry * table, const uint32_t * rank_of_pair,
                                   bool pair, unsigned long long * errors, double * next_max, double * last_min,
                                   unsigned int * sum) {
    const uint32_t tid = threadIdx.x;
    if (tid == 0) {
        *next_max = 0.0;
        *last_min = INFINITY;
        *sum = 0;
    }
    __syncthreads();
    for (uint32_t i = tid; i < symbols; i += blockDim.x) {
        if ((freq[i] != 0) != (count[i] != 0)) {
            fail(errors, kFrequencySupport);
        }
        atomicAdd(sum, freq[i]);
        if (count[i]) {
            atomic_max_double(next_max, double(count[i]) * log1p(1.0 / double(freq[i])));
            if (freq[i] >= 2) {
                atomic_min_double(last_min, double(count[i]) * log1p(1.0 / double(freq[i] - 1)));
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        if (*sum != rans_scale) {
            fail(errors, kFrequencySum);
        }
        if (*next_max > *last_min) {
            fail(errors, kOptimality);
        }
    }
    for (uint32_t slot = tid; slot < rans_scale; slot += blockDim.x) {
        const lut_entry e = table[slot];
        const uint32_t f = e.fd & 2047u;
        const uint32_t d = e.fd >> 11;
        const uint32_t i = pair ? (e.symbol == escape_symbol ? escape_rank
                                   : e.symbol < pair_symbols ? rank_of_pair[e.symbol]
                                                             : 0xffffffffu)
                                : e.symbol;
        if (i >= symbols || f == 0 || d >= f || freq[i] != f || cum[i] + d != slot) {
            fail(errors, kTableTiling);
            continue;
        }
        if (slot > 0) {
            const lut_entry p = table[slot - 1];
            const uint32_t pf = p.fd & 2047u;
            const uint32_t pi = pair ? (p.symbol == escape_symbol ? escape_rank
                                        : p.symbol < pair_symbols ? rank_of_pair[p.symbol]
                                                                  : 0xffffffffu)
                                     : p.symbol;
            if (pi != i && !(pf > f || (pf == f && pi > i))) {
                fail(errors, kTableOrder);
            }
        }
    }
    __syncthreads();
}

__global__ void check_model(const uint32_t * histogram, uint32_t pair_count, const retransmit::model * m,
                            const uint32_t * rank_of_pair, const lut_entry * lut, unsigned long long * errors) {
    __shared__ unsigned long long histogram_sum;
    __shared__ unsigned long long hits;
    __shared__ unsigned int distinct;
    __shared__ unsigned int ranked;
    __shared__ unsigned int sum;
    __shared__ uint32_t pair_count_of_rank[dictionary_size + 1];
    __shared__ uint32_t single_count[single_symbols];
    __shared__ double next_max;
    __shared__ double last_min;
    const uint32_t tid = threadIdx.x;
    if (tid == 0) {
        histogram_sum = 0;
        hits = 0;
        distinct = 0;
        ranked = 0;
    }
    for (uint32_t i = tid; i < single_symbols; i += blockDim.x) {
        single_count[i] = 0;
    }
    __syncthreads();

    for (uint32_t key = tid; key < pair_symbols; key += blockDim.x) {
        const uint32_t c = histogram[key];
        atomicAdd(&histogram_sum, (unsigned long long) c);
        if (c) {
            atomicAdd(&distinct, 1u);
        }
        const uint32_t r = rank_of_pair[key];
        if (r < dictionary_size) {
            atomicAdd(&ranked, 1u);
            if (m->pair_keys[r] != key || c == 0) {
                fail(errors, kRankOfPair);
            }
        } else if (r != escape_rank) {
            fail(errors, kRankOfPair);
        } else if (c) {
            atomicAdd(&single_count[key & 255u], c);
            atomicAdd(&single_count[key >> 8], c);
        }
    }
    __syncthreads();
    const uint32_t used = distinct < dictionary_size ? distinct : dictionary_size;
    if (tid == 0 && histogram_sum != pair_count) {
        fail(errors, kHistogramSum);
    }
    if (tid == 0 && ranked != used) {
        fail(errors, kRankOfPair);
    }
    for (uint32_t r = tid; r < dictionary_size; r += blockDim.x) {
        const uint32_t key = m->pair_keys[r];
        if (r < used) {
            const uint32_t c = histogram[key];
            pair_count_of_rank[r] = c;
            atomicAdd(&hits, (unsigned long long) c);
            if (rank_of_pair[key] != r) {
                fail(errors, kRankOfPair);
            }
            if (r > 0) {
                const uint32_t pk = m->pair_keys[r - 1];
                const uint32_t pc = histogram[pk];
                if (!(pc > c || (pc == c && pk < key))) {
                    fail(errors, kDictionaryOrder);
                }
            }
        } else {
            pair_count_of_rank[r] = 0;
            if (key != 0 || m->pair_freq[r] != 0) {
                fail(errors, kUnusedRanks);
            }
        }
    }
    __syncthreads();
    if (used == dictionary_size) {
        const uint32_t last = m->pair_keys[dictionary_size - 1];
        const uint32_t last_count = histogram[last];
        for (uint32_t key = tid; key < pair_symbols; key += blockDim.x) {
            const uint32_t c = histogram[key];
            if (c && rank_of_pair[key] == escape_rank && !(c < last_count || (c == last_count && key > last))) {
                fail(errors, kDictionaryCoverage);
            }
        }
    }
    if (tid == 0) {
        if (hits != m->dictionary_hits) {
            fail(errors, kHits);
        }
        pair_count_of_rank[escape_rank] = pair_count - uint32_t(hits);
        if (hits == pair_count) {
            single_count[0] = 1;
        }
    }
    __syncthreads();

    check_quantisation(single_count, single_symbols, m->single_freq, m->single_cum, lut + retransmit::lut_single_base,
                       rank_of_pair, false, errors, &next_max, &last_min, &sum);
    check_quantisation(pair_count_of_rank, dictionary_size + 1, m->pair_freq, m->pair_cum,
                       lut + retransmit::lut_pair_base, rank_of_pair, true, errors, &next_max, &last_min, &sum);
    for (uint32_t r = tid; r < dictionary_size; r += blockDim.x) {
        const lut_entry e = lut[retransmit::lut_terminal_base + r];
        if (e.fd != 0 || e.symbol != m->pair_keys[r]) {
            fail(errors, kTerminal);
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

__global__ void corrupt(lut_entry * lut) {
    lut[retransmit::lut_pair_base + 3].symbol ^= 1u;
}

#define RETRANSMIT_CHECK(call)                                                                              \
    do {                                                                                                    \
        const cudaError_t err_ = (call);                                                                    \
        if (err_ != cudaSuccess) {                                                                          \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); \
            return false;                                                                                   \
        }                                                                                                   \
    } while (0)

// Error words: checks of the model under test, checks of the corrupted copy, rebuild differences.
constexpr int kErrorWords = 2 * kCheckCount + 1;

struct Buffers {
    uint32_t * pairs = nullptr;
    uint32_t * oracle = nullptr;
    retransmit::model_workspace workspace{};
    retransmit::model_output out[2]{};
    unsigned long long * errors = nullptr;
};

bool allocate(Buffers & b, uint32_t count) {
    RETRANSMIT_CHECK(cudaMalloc(&b.pairs, size_t(count) * sizeof(uint32_t)));
    RETRANSMIT_CHECK(cudaMalloc(&b.oracle, pair_symbols * sizeof(uint32_t)));
    RETRANSMIT_CHECK(cudaMalloc(&b.workspace.partitions,
                                size_t(retransmit::histogram_partitions) * pair_symbols * sizeof(uint32_t)));
    RETRANSMIT_CHECK(cudaMalloc(&b.workspace.histogram, pair_symbols * sizeof(uint32_t)));
    for (auto & o : b.out) {
        RETRANSMIT_CHECK(cudaMalloc(&o.stats, sizeof(retransmit::model)));
        RETRANSMIT_CHECK(cudaMalloc(&o.rank_of_pair, pair_symbols * sizeof(uint32_t)));
        RETRANSMIT_CHECK(cudaMalloc(&o.lut, lut_entries * sizeof(lut_entry)));
    }
    RETRANSMIT_CHECK(cudaMalloc(&b.errors, kErrorWords * sizeof(unsigned long long)));
    RETRANSMIT_CHECK(cudaMemset(b.errors, 0, kErrorWords * sizeof(unsigned long long)));
    return true;
}

bool release(Buffers & b) {
    RETRANSMIT_CHECK(cudaFree(b.pairs));
    RETRANSMIT_CHECK(cudaFree(b.oracle));
    RETRANSMIT_CHECK(cudaFree(b.workspace.partitions));
    RETRANSMIT_CHECK(cudaFree(b.workspace.histogram));
    for (auto & o : b.out) {
        RETRANSMIT_CHECK(cudaFree(o.stats));
        RETRANSMIT_CHECK(cudaFree(o.rank_of_pair));
        RETRANSMIT_CHECK(cudaFree(o.lut));
    }
    RETRANSMIT_CHECK(cudaFree(b.errors));
    return true;
}

// Returns true when the dataset passes every check, the rebuild is identical and the corruption is detected.
bool run(int dataset, uint32_t count, const char * name, bool & pass) {
    Buffers b;
    if (!allocate(b, count)) {
        return false;
    }
    generate<<<1024, 256>>>(b.pairs, count, dataset);
    RETRANSMIT_CHECK(cudaGetLastError());
    RETRANSMIT_CHECK(cudaMemset(b.oracle, 0, pair_symbols * sizeof(uint32_t)));
    oracle_histogram<<<1024, 256>>>(b.pairs, count, b.oracle);
    RETRANSMIT_CHECK(cudaGetLastError());
    for (const auto & o : b.out) {
        RETRANSMIT_CHECK(retransmit::build_model(b.pairs, count, b.workspace, o, nullptr));
    }
    check_model<<<1, 1024>>>(b.oracle, count, b.out[0].stats, b.out[0].rank_of_pair, b.out[0].lut, b.errors);
    RETRANSMIT_CHECK(cudaGetLastError());
    unsigned long long * diff = b.errors + 2 * kCheckCount;
    count_differences<<<64, 256>>>(reinterpret_cast<const uint32_t *>(b.out[0].stats),
                                   reinterpret_cast<const uint32_t *>(b.out[1].stats),
                                   sizeof(retransmit::model) / sizeof(uint32_t), diff);
    count_differences<<<64, 256>>>(b.out[0].rank_of_pair, b.out[1].rank_of_pair, pair_symbols, diff);
    count_differences<<<64, 256>>>(reinterpret_cast<const uint32_t *>(b.out[0].lut),
                                   reinterpret_cast<const uint32_t *>(b.out[1].lut), 2 * lut_entries, diff);
    corrupt<<<1, 1>>>(b.out[1].lut);
    check_model<<<1, 1024>>>(b.oracle, count, b.out[1].stats, b.out[1].rank_of_pair, b.out[1].lut,
                             b.errors + kCheckCount);
    RETRANSMIT_CHECK(cudaGetLastError());
    RETRANSMIT_CHECK(cudaDeviceSynchronize());

    unsigned long long got[kErrorWords];
    RETRANSMIT_CHECK(cudaMemcpy(got, b.errors, sizeof(got), cudaMemcpyDeviceToHost));
    unsigned long long detected = 0;
    for (int i = 0; i < kCheckCount; ++i) {
        detected += got[kCheckCount + i];
    }
    const unsigned long long rebuild_differences = got[2 * kCheckCount];
    bool ok = rebuild_differences == 0 && detected > 0;
    std::printf("RETRANSMIT_MODEL_%s,pairs=%u", name, count);
    for (int i = 0; i < kCheckCount; ++i) {
        std::printf(",%s=%llu", kCheckNames[i], got[i]);
        ok = ok && got[i] == 0;
    }
    std::printf(",rebuild_differences=%llu,corruption_detected=%llu,%s\n", rebuild_differences, detected,
                ok ? "PASS" : "FAIL");
    pass = pass && ok;
    return release(b);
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

    bool pass = true;
    const struct {
        int dataset;
        uint32_t count;
        const char * name;
    } cases[kDatasetCount] = {
        {kConcentrated, 1u << 20, "CONCENTRATED"}, {kUniform, 1u << 22, "UNIFORM"},
        {kFew, 1u << 16, "FEW"},                   {kConstant, 1000, "CONSTANT"},
        {kSingle, 1, "SINGLE"},                    {kTies, 1u << 18, "TIES"},
    };
    for (const auto & c : cases) {
        if (!run(c.dataset, c.count, c.name, pass)) {
            return 2;
        }
    }

    const retransmit::model_workspace none{};
    const retransmit::model_output nothing{};
    const bool rejects_empty = retransmit::build_model(nullptr, 0, none, nothing, nullptr) == cudaErrorInvalidValue;
    const bool rejects_large =
        retransmit::build_model(reinterpret_cast<const uint32_t *>(16), retransmit::max_pair_count + 1u, none,
                                nothing, nullptr) == cudaErrorInvalidValue;
    std::printf("RETRANSMIT_MODEL_ARGUMENTS,rejects_empty=%d,rejects_too_large=%d,%s\n", rejects_empty, rejects_large,
                rejects_empty && rejects_large ? "PASS" : "FAIL");
    pass = pass && rejects_empty && rejects_large;
    std::printf("RETRANSMIT_MODEL_%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
