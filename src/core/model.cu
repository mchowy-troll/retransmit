// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marcin Gluziński
#include "core/model.cuh"

#include "core/bf16.cuh"
#include "core/format.cuh"

#include <cmath>

namespace retransmit {
namespace {

constexpr uint32_t build_threads = 1024;
constexpr uint32_t histogram_threads = 256;
constexpr uint32_t histogram_max_blocks = 4096;

template <class V> __device__ __forceinline__ bool better(V a, uint32_t ai, V b, uint32_t bi) {
    return a > b || (a == b && ai < bi);
}

// Block-wide maximum; ties resolve to the smallest index. Every thread receives the result.
template <class V>
__device__ void block_argmax(V & value, uint32_t & index, V sentinel, V * shared_value, uint32_t * shared_index) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    for (uint32_t offset = 16; offset; offset >>= 1) {
        const V other = __shfl_down_sync(0xffffffffu, value, offset);
        const uint32_t other_index = __shfl_down_sync(0xffffffffu, index, offset);
        if (better(other, other_index, value, index)) {
            value = other;
            index = other_index;
        }
    }
    if (lane == 0) {
        shared_value[warp] = value;
        shared_index[warp] = index;
    }
    __syncthreads();
    if (warp == 0) {
        const bool active = lane < (blockDim.x >> 5);
        value = active ? shared_value[lane] : sentinel;
        index = active ? shared_index[lane] : 0xffffffffu;
        for (uint32_t offset = 16; offset; offset >>= 1) {
            const V other = __shfl_down_sync(0xffffffffu, value, offset);
            const uint32_t other_index = __shfl_down_sync(0xffffffffu, index, offset);
            if (better(other, other_index, value, index)) {
                value = other;
                index = other_index;
            }
        }
        if (lane == 0) {
            shared_value[0] = value;
            shared_index[0] = index;
        }
    }
    __syncthreads();
    value = shared_value[0];
    index = shared_index[0];
    __syncthreads();
}

__global__ void histogram_kernel(const uint32_t * pairs, uint32_t count, uint32_t * partitions) {
    uint32_t * partition = partitions + size_t(blockIdx.x % histogram_partitions) * pair_symbols;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
        atomicAdd(partition + bf16_pair_exponents(pairs[i]), 1u);
    }
}

__global__ void reduce_kernel(const uint32_t * partitions, uint32_t * histogram) {
    for (uint32_t key = blockIdx.x * blockDim.x + threadIdx.x; key < pair_symbols; key += gridDim.x * blockDim.x) {
        uint32_t sum = 0;
        for (uint32_t p = 0; p < histogram_partitions; ++p) {
            sum += partitions[size_t(p) * pair_symbols + key];
        }
        histogram[key] = sum;
    }
}

// Greedy optimal quantisation of counts to integer frequencies summing to rans_scale, then the
// decode table in order of decreasing frequency, equal frequencies by decreasing index.
__device__ void normalize(const uint32_t * count, uint32_t symbols, const uint32_t * pair_keys, uint32_t * freq,
                          double * gain, double * shared_value, uint32_t * shared_index, uint32_t * freq_out,
                          uint32_t * cum_out, lut_entry * table) {
    const uint32_t tid = threadIdx.x;
    if (tid < symbols) {
        freq[tid] = count[tid] ? 1u : 0u;
        gain[tid] = count[tid] ? double(count[tid]) * log1p(1.0) : 0.0;
    }
    uint32_t sum = __syncthreads_count(tid < symbols && count[tid] != 0);
    while (sum < rans_scale) {
        double value = tid < symbols ? gain[tid] : -1.0;
        uint32_t index = tid < symbols ? tid : 0xffffffffu;
        block_argmax<double>(value, index, -1.0, shared_value, shared_index);
        require(value > 0.0);
        if (tid == 0) {
            const uint32_t f = ++freq[index];
            gain[index] = double(count[index]) * log1p(1.0 / double(f));
        }
        __syncthreads();
        ++sum;
    }
    if (tid < symbols) {
        const uint32_t f = freq[tid];
        uint32_t start = 0;
        for (uint32_t j = 0; j < symbols; ++j) {
            const uint32_t g = freq[j];
            if (g > f || (g == f && j > tid)) {
                start += g;
            }
        }
        freq_out[tid] = f;
        cum_out[tid] = start;
        const uint32_t symbol = pair_keys ? (tid == escape_rank ? escape_symbol : pair_keys[tid]) : tid;
        for (uint32_t d = 0; d < f; ++d) {
            table[start + d] = lut_entry{f | (d << 11), symbol};
        }
    }
    __syncthreads();
}

__global__ void __launch_bounds__(build_threads)
model_kernel(uint32_t * histogram, uint32_t pair_count, model * out, uint32_t * rank_of_pair, lut_entry * lut) {
    __shared__ uint32_t pair_count_of_rank[dictionary_size + 1];
    __shared__ uint32_t single_count[single_symbols];
    __shared__ uint32_t freq[single_symbols];
    __shared__ double gain[single_symbols];
    __shared__ double shared_double[32];
    __shared__ uint32_t shared_count[32];
    __shared__ uint32_t shared_index[32];
    __shared__ uint32_t covered;

    const uint32_t tid = threadIdx.x;
    require(blockDim.x == build_threads);
    for (uint32_t key = tid; key < pair_symbols; key += blockDim.x) {
        rank_of_pair[key] = escape_rank;
    }
    if (tid < single_symbols) {
        single_count[tid] = 0;
    }
    if (tid == 0) {
        covered = 0;
    }
    __syncthreads();

    // Dictionary: the most frequent pairs, ties to the smaller key; unused ranks keep key 0.
    for (uint32_t rank = 0; rank < dictionary_size; ++rank) {
        uint32_t value = histogram[tid];
        uint32_t index = tid;
        for (uint32_t key = tid + blockDim.x; key < pair_symbols; key += blockDim.x) {
            if (histogram[key] > value) {
                value = histogram[key];
                index = key;
            }
        }
        block_argmax<uint32_t>(value, index, 0u, shared_count, shared_index);
        if (tid == 0) {
            out->pair_keys[rank] = value ? index : 0u;
            pair_count_of_rank[rank] = value;
            if (value) {
                rank_of_pair[index] = rank;
                histogram[index] = 0;
                covered += value;
            }
        }
        __syncthreads();
    }

    // The single-exponent model is trained only on pairs outside the dictionary.
    for (uint32_t key = tid; key < pair_symbols; key += blockDim.x) {
        const uint32_t value = histogram[key];
        if (value) {
            atomicAdd(&single_count[key & 255u], value);
            atomicAdd(&single_count[key >> 8], value);
        }
    }
    __syncthreads();
    if (tid == 0) {
        require(covered <= pair_count);
        pair_count_of_rank[escape_rank] = pair_count - covered;
        out->dictionary_hits = covered;
        if (covered == pair_count) {
            single_count[0] = 1;
        }
    }
    __syncthreads();

    normalize(single_count, single_symbols, nullptr, freq, gain, shared_double, shared_index, out->single_freq,
              out->single_cum, lut + lut_single_base);
    normalize(pair_count_of_rank, dictionary_size + 1, out->pair_keys, freq, gain, shared_double, shared_index,
              out->pair_freq, out->pair_cum, lut + lut_pair_base);
    if (tid < dictionary_size) {
        lut[lut_terminal_base + tid] = lut_entry{0, out->pair_keys[tid]};
    }
}

bool valid(const model_workspace & workspace) {
    return workspace.partitions && workspace.histogram;
}

bool valid(const model_output & output) {
    return output.stats && output.rank_of_pair && output.lut;
}

constexpr uint32_t expand_threads = 256;

__global__ void expand_kernel(const lut_entry * lut, lut_entry * expanded) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= lut_entries) {
        return;
    }
    lut_entry e = lut[i];
    if (i >= lut_terminal_base || (i >= lut_pair_base && e.symbol != escape_symbol)) {
        e.symbol = bf16_pair_exponent_bits(e.symbol);
    }
    expanded[i] = e;
}

} // namespace

cudaError_t begin_histogram(const model_workspace & workspace, cudaStream_t stream) {
    if (!valid(workspace)) {
        return cudaErrorInvalidValue;
    }
    return cudaMemsetAsync(workspace.partitions, 0, size_t(histogram_partitions) * pair_symbols * sizeof(uint32_t),
                           stream);
}

cudaError_t add_to_histogram(const uint32_t * pairs, uint32_t pair_count, const model_workspace & workspace,
                             cudaStream_t stream) {
    if (!pairs || pair_count == 0 || pair_count > max_pair_count || !valid(workspace)) {
        return cudaErrorInvalidValue;
    }
    const uint32_t wanted = (pair_count + histogram_threads - 1) / histogram_threads;
    const uint32_t blocks = wanted < histogram_max_blocks ? wanted : histogram_max_blocks;
    histogram_kernel<<<blocks, histogram_threads, 0, stream>>>(pairs, pair_count, workspace.partitions);
    return cudaGetLastError();
}

cudaError_t finish_model(const model_workspace & workspace, uint32_t total_pair_count, const model_output & output,
                         cudaStream_t stream) {
    if (total_pair_count == 0 || total_pair_count > max_pair_count || !valid(workspace) || !valid(output)) {
        return cudaErrorInvalidValue;
    }
    reduce_kernel<<<pair_symbols / 256, 256, 0, stream>>>(workspace.partitions, workspace.histogram);
    model_kernel<<<1, build_threads, 0, stream>>>(workspace.histogram, total_pair_count, output.stats,
                                                  output.rank_of_pair, output.lut);
    return cudaGetLastError();
}

cudaError_t build_model(const uint32_t * pairs, uint32_t pair_count, const model_workspace & workspace,
                        const model_output & output, cudaStream_t stream) {
    if (!pairs || pair_count == 0 || pair_count > max_pair_count || !valid(workspace) || !valid(output)) {
        return cudaErrorInvalidValue;
    }
    cudaError_t err = begin_histogram(workspace, stream);
    if (err == cudaSuccess) {
        err = add_to_histogram(pairs, pair_count, workspace, stream);
    }
    if (err == cudaSuccess) {
        err = finish_model(workspace, pair_count, output, stream);
    }
    return err;
}

cudaError_t expand_lut(const lut_entry * lut, lut_entry * expanded, cudaStream_t stream) {
    if (!lut || !expanded || lut == expanded) {
        return cudaErrorInvalidValue;
    }
    expand_kernel<<<(lut_entries + expand_threads - 1) / expand_threads, expand_threads, 0, stream>>>(lut, expanded);
    return cudaGetLastError();
}

} // namespace retransmit
