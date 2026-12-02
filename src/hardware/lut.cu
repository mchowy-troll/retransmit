// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marcin Gluziński
#include "hardware/lut.cuh"

#include "core/bf16.cuh"

namespace retransmit {
namespace {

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

cudaError_t expand_lut(const lut_entry * lut, lut_entry * expanded, cudaStream_t stream) {
    if (!lut || !expanded || lut == expanded) {
        return cudaErrorInvalidValue;
    }
    expand_kernel<<<(lut_entries + expand_threads - 1) / expand_threads, expand_threads, 0, stream>>>(lut, expanded);
    return cudaGetLastError();
}

cudaError_t create_lut_texture(const lut_entry * lut, cudaTextureObject_t * texture) {
    if (!lut || !texture) {
        return cudaErrorInvalidValue;
    }
    *texture = 0;
    cudaResourceDesc resource{};
    resource.resType = cudaResourceTypeLinear;
    resource.res.linear.devPtr = const_cast<lut_entry *>(lut);
    resource.res.linear.desc = cudaCreateChannelDesc<uint2>();
    resource.res.linear.sizeInBytes = lut_entries * sizeof(lut_entry);
    cudaTextureDesc description{};
    description.readMode = cudaReadModeElementType;
    description.filterMode = cudaFilterModePoint;
    description.normalizedCoords = 0;
    return cudaCreateTextureObject(texture, &resource, &description, nullptr);
}

cudaError_t destroy_lut_texture(cudaTextureObject_t texture) {
    if (!texture) {
        return cudaErrorInvalidValue;
    }
    return cudaDestroyTextureObject(texture);
}

} // namespace retransmit
