// SPDX-License-Identifier: MIT
// Copyright (c) 2023-2026 The ggml authors
// Copyright (c) 2026 Marcin Gluziński
// retransmit_mul_mat_vec_f is mul_mat_vec_f from llama.cpp b12900 (ggml/src/ggml-cuda/mmvf.cu, commit
// 441d0459869d534e94919e61c2193b4b7e8ef4a4), MIT license, see LICENSES/llama.cpp.txt. The delivery of the
// BF16 weights differs: each thread decodes the pairs it would have loaded, in the same columns and order.
// The final sumf[tid] is selected without a run-time index (same value, no arithmetic) because the longer
// kernel otherwise moves sumf to local memory for 4, 6 and 8 columns. Arithmetic, thread mapping, block
// geometry and accumulation order are those of the original.
#include "kernels/mul_mat_vec.cuh"

#include "ggml.h"
#include "common.cuh"
#include "unary.cuh"
#include "mmvf.cuh"
#include "mmf.cuh"
#include "convert.cuh"

namespace retransmit {
namespace {

__device__ __forceinline__ nv_bfloat162 decode_operand(stream_reader & r, const mmvf_operand & op, int row, int col2,
                                                       int ncols2, int threads) {
    const uint16_t * residual = op.view.residual + size_t(row) * uint32_t(ncols2) + uint32_t(col2);
    // Let the residual load overlap the dependent exponent loads.
    const uint32_t residual_value = *residual;
    const bool last = col2 + threads >= ncols2;
    const uint32_t pair = decode_pair_exponent_bits(r, op.lut, last) | bf16_pair_residual_bits(residual_value);
    return __halves2bfloat162(__ushort_as_bfloat16(uint16_t(pair)), __ushort_as_bfloat16(uint16_t(pair >> 16)));
}

} // namespace
} // namespace retransmit

template <typename T, typename type_acc, int ncols_dst, int block_size, bool has_fusion = false, bool is_multi_token_id = false,
    typename T_y = float, bool has_experts = false>
static __global__ void retransmit_mul_mat_vec_f(
        const T * x_ptr, const T_y * y_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const int ncols2, const uint3 nchannels_y, const int stride_row, const int stride_col_y2, const int stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, retransmit::mmvf_operand x_op, retransmit::mmvf_operand gate_op,
        const retransmit::mmvf_operand * x_experts, const retransmit::mmvf_operand * gate_experts,
        const uint32_t expert_count) {
    static_assert(std::is_same_v<T_y, float> || (std::is_same_v<T_y, nv_bfloat16> &&
        (std::is_same_v<T, nv_bfloat16> || std::is_same_v<T, ggml_fp8_e4m3_t>)), "a BF16 src1 needs BF16 or FP8 weights");
    using T_y2 = std::conditional_t<std::is_same_v<T_y, nv_bfloat16>, nv_bfloat162, float2>; // a pair of src1 values

    const T       * GGML_CUDA_RESTRICT x   = x_ptr;
    const T_y     * GGML_CUDA_RESTRICT y   = y_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;
    const int row         = blockIdx.x;
    // for MUL_MAT_ID - blockIdx.y = n_expert_used, blockIdx.z = ncols_dst (tokens)
    const int channel_dst = blockIdx.y;
    const int tid         = threadIdx.x;

    int token_idx;
    int channel_x;
    int channel_y;
    int sample_dst;

    ggml_cuda_pdl_sync();
    if constexpr (is_multi_token_id) {
        // Multi-token MUL_MAT_ID path, adding these in the normal path causes a perf regression for n_tokens=1 case
        token_idx  = blockIdx.z;
        channel_x  = ids[channel_dst + token_idx * ids_stride];
        channel_y  = fastmodulo(channel_dst, nchannels_y);
        sample_dst = 0;
    } else {
        token_idx  = ids ? blockIdx.z                                          : 0;
        channel_x  = ids ? ids[blockIdx.y + token_idx * ids_stride]            : fastdiv((uint32_t) channel_dst, channel_ratio);
        channel_y  = ids ? fastmodulo(blockIdx.y, nchannels_y)                 : channel_dst;
        sample_dst = ids ? 0                                                   : blockIdx.z;
    }

    const int sample_x    = fastdiv((uint32_t) sample_dst, sample_ratio);
    const int sample_y    = sample_dst;

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();

    // retrANSMIT: select the compressed matrix before opening its streams.
    static_assert(std::is_same_v<T, nv_bfloat16>, "retrANSMIT supports contiguous BF16 weights");
    retransmit::require(x_ptr == nullptr && sample_x == 0 && stride_row == 2*ncols2);
    if constexpr (has_experts) {
        retransmit::require(ids != nullptr && x_experts != nullptr && uint32_t(channel_x) < expert_count &&
                            fusion.x_scale == nullptr && fusion.gate_scale == nullptr);
        x_op = x_experts[channel_x];
        if constexpr (has_fusion) {
            if (gate_experts != nullptr) {
                gate_op = gate_experts[channel_x];
                retransmit::require(gate_op.view.payload != nullptr);
            }
        }
    } else {
        retransmit::require(ids == nullptr && channel_x == 0);
    }
    y   += int64_t(sample_y)  *stride_sample_y   + int64_t(channel_y)  *stride_channel_y;
    dst += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst;
    if constexpr (is_multi_token_id) {
        y   += token_idx*stride_col_y2*2;
        dst += token_idx*stride_col_dst;
    }

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    ggml_glu_op glu_op = ggml_glu_op::GGML_GLU_OP_SWIGLU;
    float glu_limit = 0.0f;
    const T * gate_x = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;

    if constexpr (has_fusion) {
        use_gate = gate_op.view.payload != nullptr;
        use_bias = fusion.x_bias != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr;
        if constexpr (std::is_same_v<T, ggml_fp8_e4m3_t>) {
            use_scale = fusion.x_scale != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
        }
        glu_op = fusion.glu_op;
        glu_limit = fusion.glu_limit;

        if (use_gate) {
            gate_x = static_cast<const T *>(fusion.gate);
        }
        if (use_bias) {
            x_bias = static_cast<const float *>(fusion.x_bias);
        }
        if (use_gate_bias) {
            gate_bias = static_cast<const float *>(fusion.gate_bias);
            use_gate_bias = use_gate;
        } else {
            use_gate_bias = false;
        }
        if (use_scale) {
            x_scale = static_cast<const float *>(fusion.x_scale);
        }
        if (use_gate_scale) {
            gate_scale = static_cast<const float *>(fusion.gate_scale);
        }
    }

    if (use_gate) {
        retransmit::require(fusion.gate == nullptr); // the gate weights come from gate_op
    }

    if constexpr (has_fusion) {
        const int channel_bias = ids ? channel_x : channel_dst;
        if (use_bias) {
            x_bias += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_bias)*stride_channel_dst;
        }
        if (use_gate_bias) {
            gate_bias += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_bias)*stride_channel_dst;
        }
    }

    extern __shared__ char data_mmv[];
    float * buf_iw = (float *) data_mmv;
    [[maybe_unused]] float * buf_iw_gate = nullptr;
    if constexpr (has_fusion) {
        buf_iw_gate = (float *) (data_mmv + warp_size*sizeof(float));
    }

    if (block_size > warp_size) {
        if (tid < warp_size) {
            buf_iw[tid] = 0.0f;
            if constexpr (has_fusion) {
                if (use_gate) {
                    buf_iw_gate[tid] = 0.0f;
                }
            }
        }
        __syncthreads();
    }

    float sumf[ncols_dst] = {0.0f};
    float sumf_gate[ncols_dst];
    if constexpr (has_fusion) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            sumf_gate[j] = 0.0f;
        }
    }

    if constexpr (std::is_same_v<T, float>) {
        const float2 * y2 = (const float2 *) y;
        const float2 * x2 = (const float2 *) x;
        [[maybe_unused]] const float2 * gate_x2 = nullptr;
        if constexpr (has_fusion) {
            if (use_gate) {
                gate_x2 = (const float2 *) gate_x;
            }
        }

        for (int col2 = tid; col2 < ncols2; col2 += block_size) {
            const float2 tmpx = x2[col2];
            float2 tmpx_gate = make_float2(0.0f, 0.0f);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmpx_gate = gate_x2[col2];
                }
            }

#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float2 tmpy = y2[j*stride_col_y2 + col2];
                ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                if constexpr (has_fusion) {
                    if (use_gate) {
                        ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                        ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                    }
                }
            }
        }
    } else if constexpr (std::is_same_v<T, half>) {
        const float2 * y2 = (const float2 *) y;
        const half2 * x2 = (const half2 *) x;
        [[maybe_unused]] const half2 * gate_x2 = nullptr;
        if constexpr (has_fusion) {
            if (use_gate) {
                gate_x2 = (const half2 *) gate_x;
            }
        }

        if (std::is_same_v<type_acc, float>) {
            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const float2 tmpx = __half22float2(x2[col2]);
                float2 tmpx_gate = make_float2(0.0f, 0.0f);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = __half22float2(gate_x2[col2]);
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = y2[j*stride_col_y2 + col2];
                    ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                    ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                        }
                    }
                }
            }
        } else {
#ifdef FP16_AVAILABLE
            half2 sumh2[ncols_dst] = {{0.0f, 0.0f}};
            half2 sumh2_gate[ncols_dst] = {{0.0f, 0.0f}};

            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const half2 tmpx = x2[col2];
                half2 tmpx_gate = make_half2(0.0f, 0.0f);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = gate_x2[col2];
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = y2[j*stride_col_y2 + col2];
                    sumh2[j] += tmpx * make_half2(tmpy.x, tmpy.y);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            sumh2_gate[j] += tmpx_gate * make_half2(tmpy.x, tmpy.y);
                        }
                    }
                }
            }

#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                sumf[j] = __low2float(sumh2[j]) + __high2float(sumh2[j]);
            }

            if constexpr (has_fusion) {
                if (use_gate) {
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        sumf_gate[j] = __low2float(sumh2_gate[j]) + __high2float(sumh2_gate[j]);
                    }
                }
            }
#else
            NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
        }
    } else if constexpr (std::is_same_v<T, nv_bfloat16>) {
        const T_y2 * y2 = (const T_y2 *) y;
//TODO: add support for ggml_cuda_mad for hip_bfloat162
#if defined(GGML_USE_HIP)
        const int * x2 = (const int *) x;
        const int * gate_x2 = nullptr;
        if constexpr (has_fusion) {
            if (use_gate) {
                gate_x2 = (const int *) gate_x;
            }
        }
        for (int col2 = tid; col2 < ncols2; col2 += block_size) {
            const int tmpx = x2[col2];
            int tmpx_gate = 0;
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmpx_gate = gate_x2[col2];
                }
            }
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float2 tmpy = ggml_cuda_cast<float2>(y2[j*stride_col_y2 + col2]);
                const float tmpx0 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[0]);
                const float tmpx1 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[1]);
                ggml_cuda_mad(sumf[j], tmpx0, tmpy.x);
                ggml_cuda_mad(sumf[j], tmpx1, tmpy.y);

                if constexpr (has_fusion) {
                    if (use_gate) {
                        const float tmpx0_gate = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx_gate)[0]);
                        const float tmpx1_gate = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx_gate)[1]);
                        ggml_cuda_mad(sumf_gate[j], tmpx0_gate, tmpy.x);
                        ggml_cuda_mad(sumf_gate[j], tmpx1_gate, tmpy.y);
                    }
                }
            }
        }
#else
        retransmit::stream_reader x_stream = retransmit::open_stream(x_op.view, row, block_size, tid);
        [[maybe_unused]] retransmit::stream_reader gate_stream{};
        if constexpr (has_fusion) {
            if (use_gate) {
                gate_stream = retransmit::open_stream(gate_op.view, row, block_size, tid);
            }
        }
        for (int col2 = tid; col2 < ncols2; col2 += block_size) {
            const nv_bfloat162 tmpx = retransmit::decode_operand(x_stream, x_op, row, col2, ncols2, block_size);
            [[maybe_unused]] nv_bfloat162 tmpx_gate;
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmpx_gate = retransmit::decode_operand(gate_stream, gate_op, row, col2, ncols2, block_size);
                }
            }
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float2 tmpy = ggml_cuda_cast<float2>(y2[j*stride_col_y2 + col2]);
                ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                if constexpr (has_fusion) {
                    if (use_gate) {
                        ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                        ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                    }
                }
            }
        }
        retransmit::close_stream(x_stream);
        if constexpr (has_fusion) {
            if (use_gate) {
                retransmit::close_stream(gate_stream);
            }
        }
#endif
    } else if constexpr (std::is_same_v<T, ggml_fp8_e4m3_t>) {
        const T_y2 * y2 = (const T_y2 *) y;
        for (int col2 = tid; col2 < ncols2; col2 += block_size) {
            const float2 tmpx = mmvf_load_fp8x2(x, col2);
            float2 tmpx_gate = {};
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmpx_gate = mmvf_load_fp8x2(gate_x, col2);
                }
            }
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float2 tmpy = ggml_cuda_cast<float2>(y2[j*stride_col_y2 + col2]);
                ggml_cuda_mad(sumf[j], tmpx, tmpy);

                if constexpr (has_fusion) {
                    if (use_gate) {
                        ggml_cuda_mad(sumf_gate[j], tmpx_gate, tmpy);
                    }
                }
            }
        }
    } else {
        static_assert(std::is_same_v<T, void>, "unsupported type");
    }

    ggml_cuda_pdl_lc();
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sumf[j] = warp_reduce_sum<warp_size, (block_size > warp_size || ncols_dst == 1)>(sumf[j]);

        if constexpr (has_fusion) {
            if (use_gate) {
                sumf_gate[j] = warp_reduce_sum<warp_size, (block_size > warp_size || ncols_dst == 1)>(sumf_gate[j]);
            }
        }

        if (block_size > warp_size) {
            // one write per warp
            if (tid % warp_size == 0) {
                buf_iw[tid/warp_size] = sumf[j];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        buf_iw_gate[tid/warp_size] = sumf_gate[j];
                    }
                }
            }
            __syncthreads();
            if (tid < warp_size) {
                sumf[j] = buf_iw[tid];
                sumf[j] = warp_reduce_sum<warp_size, ncols_dst == 1>(sumf[j]);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        sumf_gate[j] = buf_iw_gate[tid];
                        sumf_gate[j] = warp_reduce_sum<warp_size, ncols_dst == 1>(sumf_gate[j]);
                    }
                }
            }

            if (j < ncols_dst) {
                __syncthreads();
            }
        }
    }

    if (tid >= ncols_dst) {
        return;
    }

    // retrANSMIT: the value of sumf[tid], selected without a run-time array index so that sumf stays in registers.
    float value = sumf[0];
#pragma unroll
    for (int j = 1; j < ncols_dst; ++j) {
        if (tid == j) {
            value = sumf[j];
        }
    }

    if constexpr (has_fusion) {
        if (use_scale) {
            value *= x_scale[ids ? channel_x : 0];
        }
        if (use_bias) {
            value += x_bias[tid*stride_col_dst + row];
        }

        if (use_gate) {
            float gate_value = sumf_gate[tid];
            if (use_gate_scale) {
                gate_value *= gate_scale[ids ? channel_x : 0];
            }
            if (use_gate_bias) {
                gate_value += gate_bias[tid*stride_col_dst + row];
            }
            switch (glu_op) {
                case GGML_GLU_OP_SWIGLU:
                    value *= ggml_cuda_op_silu_single(gate_value);
                    break;
                case GGML_GLU_OP_GEGLU:
                    value *= ggml_cuda_op_gelu_single(gate_value);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI: {
                    value = ggml_cuda_op_swiglu_oai_single(gate_value, value);
                    break;
                }
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    value = ggml_cuda_op_swiglu_clamp_single(gate_value, value, glu_limit);
                    break;
                default:
                    break;
            }
        }
    }

    dst[tid*stride_col_dst + row] = value;

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, glu_op, glu_limit, gate_x, x_bias, gate_bias,
            x_scale, gate_scale, sumf_gate);
    }
    if constexpr (!std::is_same_v<T, ggml_fp8_e4m3_t>) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale);
    }
}


namespace retransmit {
namespace {

constexpr int warp_size = 32;

// init_fastdiv_values(1) of the original host code, without its assertion path.
uint3 fastdiv_one() {
    return make_uint3(1, 0, 1);
}

template <int block_size, int columns, bool has_fusion>
cudaError_t launch(const mmvf_weights & x, const mmvf_operand & gate, const ggml_cuda_mm_fusion_args_device & fusion,
                   const float * y, float * dst, int stride_col_y, int stride_col_dst, cudaStream_t stream,
                   bool programmatic_launch) {
    const int nbytes_shared = warp_size * sizeof(float) + (has_fusion ? warp_size * sizeof(float) : 0);
    const dim3 block_nums(x.shape.rows, 1, 1);
    const dim3 block_dims(block_size, 1, 1);
    const auto kernel = retransmit_mul_mat_vec_f<nv_bfloat16, float, columns, block_size, has_fusion, false, float>;
    if (programmatic_launch) {
        // The launch configuration of ggml_cuda_pdl_config.
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = block_nums;
        cfg.blockDim = block_dims;
        cfg.dynamicSmemBytes = size_t(nbytes_shared);
        cfg.stream = stream;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        const cudaError_t err = cudaLaunchKernelEx(
            &cfg, kernel, nullptr, y, nullptr, fusion, dst, int(x.shape.k / 2), make_uint3(0, 0, 0), int(x.shape.k),
            stride_col_y / 2, stride_col_dst, fastdiv_one(), 0, 0, 0, fastdiv_one(), 0, 0, 0, 0, x.operand, gate,
            nullptr, nullptr, 0u);
        const cudaError_t last = cudaGetLastError();
        return err != cudaSuccess ? err : last;
    }
    kernel<<<block_nums, block_dims, nbytes_shared, stream>>>(
        nullptr, y, nullptr, fusion, dst, int(x.shape.k / 2), make_uint3(0, 0, 0), int(x.shape.k), stride_col_y / 2,
        stride_col_dst, fastdiv_one(), 0, 0, 0, fastdiv_one(), 0, 0, 0, 0, x.operand, gate, nullptr, nullptr, 0);
    return cudaGetLastError();
}

template <int columns, bool has_fusion>
cudaError_t by_block(const mmvf_weights & x, const mmvf_operand & gate, const ggml_cuda_mm_fusion_args_device & fusion,
                     const float * y, float * dst, int stride_col_y, int stride_col_dst, cudaStream_t stream,
                     bool pdl) {
    switch (x.shape.threads) {
        case 32: return launch<32, columns, has_fusion>(x, gate, fusion, y, dst, stride_col_y, stride_col_dst, stream, pdl);
        case 64: return launch<64, columns, has_fusion>(x, gate, fusion, y, dst, stride_col_y, stride_col_dst, stream, pdl);
        case 96: return launch<96, columns, has_fusion>(x, gate, fusion, y, dst, stride_col_y, stride_col_dst, stream, pdl);
        case 128: return launch<128, columns, has_fusion>(x, gate, fusion, y, dst, stride_col_y, stride_col_dst, stream, pdl);
        case 160: return launch<160, columns, has_fusion>(x, gate, fusion, y, dst, stride_col_y, stride_col_dst, stream, pdl);
        case 192: return launch<192, columns, has_fusion>(x, gate, fusion, y, dst, stride_col_y, stride_col_dst, stream, pdl);
        case 224: return launch<224, columns, has_fusion>(x, gate, fusion, y, dst, stride_col_y, stride_col_dst, stream, pdl);
        case 256: return launch<256, columns, has_fusion>(x, gate, fusion, y, dst, stride_col_y, stride_col_dst, stream, pdl);
        default: return cudaErrorInvalidValue;
    }
}

cudaError_t by_columns(const mmvf_weights & x, const mmvf_operand & gate, const ggml_cuda_mm_fusion_args_device & fusion,
                       bool has_fusion, uint32_t columns, const float * y, float * dst, int stride_col_y,
                       int stride_col_dst, cudaStream_t stream, bool pdl) {
    if (has_fusion) {
        return by_block<1, true>(x, gate, fusion, y, dst, stride_col_y, stride_col_dst, stream, pdl);
    }
    switch (columns) {
        case 1: return by_block<1, false>(x, gate, fusion, y, dst, stride_col_y, stride_col_dst, stream, pdl);
        case 2: return by_block<2, false>(x, gate, fusion, y, dst, stride_col_y, stride_col_dst, stream, pdl);
        case 3: return by_block<3, false>(x, gate, fusion, y, dst, stride_col_y, stride_col_dst, stream, pdl);
        case 4: return by_block<4, false>(x, gate, fusion, y, dst, stride_col_y, stride_col_dst, stream, pdl);
        case 5: return by_block<5, false>(x, gate, fusion, y, dst, stride_col_y, stride_col_dst, stream, pdl);
        case 6: return by_block<6, false>(x, gate, fusion, y, dst, stride_col_y, stride_col_dst, stream, pdl);
        case 7: return by_block<7, false>(x, gate, fusion, y, dst, stride_col_y, stride_col_dst, stream, pdl);
        case 8: return by_block<8, false>(x, gate, fusion, y, dst, stride_col_y, stride_col_dst, stream, pdl);
        default: return cudaErrorInvalidValue;
    }
}

struct expert_launch {
    const mmvf_experts & x;
    const mmvf_operand * gate;
    const ggml_cuda_mm_fusion_args_device & fusion;
    const int32_t * ids;
    const float * y;
    float * dst;
    dim3 grid;
    uint3 channels_y;
    int stride_col_y;
    int stride_col_dst;
    int stride_channel_y;
    int stride_channel_dst;
    int ids_stride;
    cudaStream_t stream;
    bool pdl;
};

template <int block_size, bool has_fusion, bool multi_token>
cudaError_t launch_experts(const expert_launch & a) {
    const dim3 block_dims(block_size, 1, 1);
    const size_t shared = warp_size * sizeof(float) * (has_fusion ? 2 : 1);
    const auto kernel = retransmit_mul_mat_vec_f<nv_bfloat16, float, 1, block_size, has_fusion, multi_token, float, true>;
    const int k = int(a.x.shape.k);
    const uint3 no_ratio = make_uint3(0, 0, 0);
    const uint3 sample_ratio = fastdiv_one();
    mmvf_operand unused{};
    if (a.pdl) {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = a.grid;
        cfg.blockDim = block_dims;
        cfg.dynamicSmemBytes = shared;
        cfg.stream = a.stream;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        const cudaError_t err = cudaLaunchKernelEx(
            &cfg, kernel, nullptr, a.y, a.ids, a.fusion, a.dst, k / 2, a.channels_y, k, a.stride_col_y / 2, a.stride_col_dst,
            no_ratio, 0, a.stride_channel_y, a.stride_channel_dst, sample_ratio, 0, 0, 0, a.ids_stride, unused, unused,
            a.x.operands, a.gate, a.x.count);
        const cudaError_t last = cudaGetLastError();
        return err != cudaSuccess ? err : last;
    }
    kernel<<<a.grid, block_dims, shared, a.stream>>>(
        nullptr, a.y, a.ids, a.fusion, a.dst, k / 2, a.channels_y, k, a.stride_col_y / 2, a.stride_col_dst, no_ratio,
        0, a.stride_channel_y, a.stride_channel_dst, sample_ratio, 0, 0, 0, a.ids_stride, unused, unused,
        a.x.operands, a.gate, a.x.count);
    return cudaGetLastError();
}

template <int block_size>
cudaError_t launch_expert_variant(const expert_launch & a, bool has_fusion) {
    if (a.grid.z > 1) {
        return launch_experts<block_size, false, true>(a);
    }
    if (has_fusion) {
        return launch_experts<block_size, true, false>(a);
    }
    return launch_experts<block_size, false, false>(a);
}

uint3 channel_divisor(uint32_t d) {
    uint32_t shift = 0;
    while ((1u << shift) < d) {
        ++shift;
    }
    const uint32_t multiplier = uint32_t((uint64_t{1} << 32) * ((uint64_t{1} << shift) - d) / d + 1);
    return make_uint3(multiplier, shift, d);
}

bool valid(const matrix_shape & shape) {
    return shape.rows > 0 && shape.rows <= 0x7fffffffu && shape.k > 0 && shape.k <= 0x7fffffffu &&
           shape.k % 2 == 0 && shape.threads == mmvf_block_size(shape.k);
}

bool valid(const mmvf_weights & w) {
    return w.operand.view.payload && w.operand.view.row_base && w.operand.view.group_offset &&
           w.operand.view.residual && w.operand.lut && valid(w.shape);
}

} // namespace

uint32_t mmvf_block_size(uint32_t k) {
    uint32_t best = warp_size;
    uint64_t iterations_best = (uint64_t(k) + 2 * warp_size - 1) / (2 * warp_size);
    for (uint32_t block_size = 2 * warp_size; block_size <= 256; block_size += warp_size) {
        const uint64_t iterations = (uint64_t(k) + 2 * block_size - 1) / (2 * block_size);
        if (iterations < iterations_best) {
            iterations_best = iterations;
            best = block_size;
        }
    }
    return best;
}

cudaError_t mul_mat_vec(const mmvf_weights & x, const mmvf_fusion * fusion, const float * y, float * dst,
                        uint32_t columns, uint32_t stride_col_y, uint32_t stride_col_dst, cudaStream_t stream,
                        bool programmatic_launch) {
    if (!valid(x) || !y || !dst || columns == 0 || columns > mmvf_max_columns || stride_col_y < x.shape.k ||
        stride_col_y % 2 != 0 || stride_col_y > 0x7fffffffu || stride_col_dst < x.shape.rows ||
        stride_col_dst > 0x7fffffffu) {
        return cudaErrorInvalidValue;
    }
    ggml_cuda_mm_fusion_args_device args{};
    args.glu_op = GGML_GLU_OP_SWIGLU;
    mmvf_operand gate{};
    bool has_fusion = false;
    if (fusion) {
        if (fusion->gate) {
            const mmvf_weights & g = *fusion->gate;
            if (!valid(g) || g.shape.rows != x.shape.rows || g.shape.k != x.shape.k) {
                return cudaErrorInvalidValue;
            }
            gate = g.operand;
        }
        args.x_bias = fusion->x_bias;
        args.gate_bias = fusion->gate_bias;
        args.glu_op = fusion->glu_op;
        args.glu_limit = fusion->glu_limit;
        has_fusion = fusion->gate || fusion->x_bias || fusion->gate_bias;
        if (has_fusion && columns != 1) {
            return cudaErrorInvalidValue;
        }
    }
    return by_columns(x, gate, args, has_fusion, columns, y, dst, int(stride_col_y), int(stride_col_dst), stream,
                      programmatic_launch);
}

cudaError_t mul_mat_vec_experts(const mmvf_experts & x, const mmvf_experts * gate, const float * x_bias,
                                const float * gate_bias, ggml_glu_op glu_op, float glu_limit, const int32_t * ids,
                                const float * y, float * dst, uint32_t ncols_dst, uint32_t nchannels_y,
                                uint32_t nchannels_dst, uint32_t stride_col_y, uint32_t stride_col_dst,
                                uint32_t stride_channel_y, uint32_t stride_channel_dst, uint32_t ids_stride,
                                cudaStream_t stream, bool programmatic_launch) {
    const bool has_fusion = gate || x_bias || gate_bias;
    if (!x.operands || x.count == 0 || !valid(x.shape) || !ids || !y || !dst ||
        ncols_dst == 0 || ncols_dst > mmvf_max_columns || (has_fusion && ncols_dst != 1) ||
        nchannels_dst == 0 || nchannels_dst > 65535 || nchannels_y == 0 || nchannels_y > nchannels_dst ||
        stride_channel_y < x.shape.k || stride_channel_y % 2 != 0 || stride_channel_y > 0x7fffffffu ||
        stride_channel_dst < x.shape.rows || stride_channel_dst > 0x7fffffffu ||
        stride_col_y % 2 != 0 || stride_col_y < uint64_t(nchannels_y - 1) * stride_channel_y + x.shape.k ||
        stride_col_dst < uint64_t(nchannels_dst - 1) * stride_channel_dst + x.shape.rows ||
        ids_stride < nchannels_dst || uint64_t(ncols_dst) * stride_col_y > 0x7fffffffu ||
        uint64_t(ncols_dst) * stride_col_dst > 0x7fffffffu || uint64_t(ncols_dst) * ids_stride > 0x7fffffffu) {
        return cudaErrorInvalidValue;
    }
    if (gate && (!gate->operands || gate->count != x.count || gate->shape.rows != x.shape.rows ||
                 gate->shape.k != x.shape.k || gate->shape.threads != x.shape.threads)) {
        return cudaErrorInvalidValue;
    }

    ggml_cuda_mm_fusion_args_device fusion{};
    fusion.x_bias = x_bias;
    fusion.gate_bias = gate_bias;
    fusion.glu_op = glu_op;
    fusion.glu_limit = glu_limit;
    const expert_launch args{x, gate ? gate->operands : nullptr, fusion, ids, y, dst,
                             dim3(x.shape.rows, nchannels_dst, ncols_dst), channel_divisor(nchannels_y), int(stride_col_y),
                             int(stride_col_dst), int(stride_channel_y), int(stride_channel_dst), int(ids_stride),
                             stream, programmatic_launch};
    switch (x.shape.threads) {
        case 32: return launch_expert_variant<32>(args, has_fusion);
        case 64: return launch_expert_variant<64>(args, has_fusion);
        case 96: return launch_expert_variant<96>(args, has_fusion);
        case 128: return launch_expert_variant<128>(args, has_fusion);
        case 160: return launch_expert_variant<160>(args, has_fusion);
        case 192: return launch_expert_variant<192>(args, has_fusion);
        case 224: return launch_expert_variant<224>(args, has_fusion);
        case 256: return launch_expert_variant<256>(args, has_fusion);
        default: return cudaErrorInvalidValue;
    }
}

} // namespace retransmit
