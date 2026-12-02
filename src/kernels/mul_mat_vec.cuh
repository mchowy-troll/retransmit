// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Marcin Gluziński
#pragma once

#include "core/decoder.cuh"
#include "core/encoder.cuh"
#include "ggml.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace retransmit {

// Largest number of activation columns handled by the vector kernel (MMVF_MAX_BATCH_SIZE upstream).
inline constexpr uint32_t mmvf_max_columns = 8;

// How the decoder reads the LUT. global: lut is the LUT from build_model. expanded_global: lut points to the
// result of expand_lut. expanded_texture: lut_texture was created by create_lut_texture over the result of
// expand_lut (lut may be nullptr).
enum class lut_path : uint32_t { global = 0, expanded_global = 1, expanded_texture = 2 };

struct mmvf_operand {
    encoded_view view;
    const lut_entry * lut;
    cudaTextureObject_t lut_texture;
};

// One encoded BF16 weight matrix; shape.threads must equal mmvf_block_size(shape.k).
struct mmvf_weights {
    mmvf_operand operand;
    matrix_shape shape;
    length_format format;
    lut_path path;
};

// Fused epilogue of the original kernel, available for a single activation column. The gate uses the same path.
struct mmvf_fusion {
    const mmvf_weights * gate;
    const float * x_bias;
    const float * gate_bias;
    ggml_glu_op glu_op;
    float glu_limit;
};

// Block size the original mul_mat_vec_f uses for rows of k weights on NVIDIA GPUs (launch geometry).
uint32_t mmvf_block_size(uint32_t k);

// dst[c * stride_col_dst + r] = sum over j of x[r][j] * y[c * stride_col_y + j], for columns c < columns,
// computed by the original llama.cpp kernel with the weights decoded on the fly. programmatic_launch: launch
// with programmatic stream serialization (cudaLaunchKernelEx), as llama.cpp launches the original kernel when
// PDL is enabled; otherwise an ordinary launch.
cudaError_t mul_mat_vec(const mmvf_weights & x, const mmvf_fusion * fusion, const float * y, float * dst,
                        uint32_t columns, uint32_t stride_col_y, uint32_t stride_col_dst, cudaStream_t stream,
                        bool programmatic_launch);

} // namespace retransmit
