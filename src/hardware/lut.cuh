// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marcin Gluziński
// LUT delivery through GPU hardware: the expanded LUT and its read through the texture unit.
#pragma once

#ifndef __CUDACC__
#error "retrANSMIT codec math is device-only; compile with nvcc"
#endif

#include "core/model.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace retransmit {

// Expanded LUT: the LUT of build_model with every pair symbol except escape_symbol, and every terminal symbol,
// replaced by bf16_pair_exponent_bits of it. Single entries and all fd fields are unchanged.
cudaError_t expand_lut(const lut_entry * lut, lut_entry * expanded, cudaStream_t stream);

// Linear texture over the lut_entries entries of lut (uint2 elements, no filtering, unnormalised).
cudaError_t create_lut_texture(const lut_entry * lut, cudaTextureObject_t * texture);

cudaError_t destroy_lut_texture(cudaTextureObject_t texture);

// LUT read through the texture unit.
struct texture_lut {
    cudaTextureObject_t texture;

    __device__ __forceinline__ lut_entry operator()(uint32_t index) const {
        const uint2 v = tex1Dfetch<uint2>(texture, int(index));
        return lut_entry{v.x, v.y};
    }
};

} // namespace retransmit
