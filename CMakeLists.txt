cmake_minimum_required(VERSION 3.18)

if (NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 120a-real)
endif()

project(retransmit LANGUAGES CUDA)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

add_library(retransmit_core STATIC src/core/model.cu src/core/encoder.cu src/core/decode_rows.cu)
target_include_directories(retransmit_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)

# Standalone tests need the unmodified b12900 kernel for comparison.
if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(RETRANSMIT_LLAMA_CPP_DIR "" CACHE PATH "llama.cpp b12900 source tree")
    set(upstream_mmvf "${RETRANSMIT_LLAMA_CPP_DIR}/ggml/src/ggml-cuda/mmvf.cu")
    if (NOT EXISTS "${upstream_mmvf}")
        message(FATAL_ERROR "RETRANSMIT_LLAMA_CPP_DIR must point to a llama.cpp b12900 source tree")
    endif()
    file(SHA256 "${upstream_mmvf}" upstream_mmvf_sha256)
    if (NOT upstream_mmvf_sha256 STREQUAL "400c96bfa0fc2a039f9b3fcf5b63cb2824bf3ba91eafdba39873b9dccd712d70")
        message(FATAL_ERROR "unexpected ggml-cuda/mmvf.cu: ${upstream_mmvf_sha256}")
    endif()
else()
    set(RETRANSMIT_LLAMA_CPP_DIR "${CMAKE_SOURCE_DIR}")
endif()
set(ggml_include_dirs "${RETRANSMIT_LLAMA_CPP_DIR}/ggml/include" "${RETRANSMIT_LLAMA_CPP_DIR}/ggml/src"
                      "${RETRANSMIT_LLAMA_CPP_DIR}/ggml/src/ggml-cuda")
# Compiler options of the ggml CUDA backend that change generated code for these kernels.
set(ggml_cuda_options --use_fast_math --extended-lambda)

add_library(retransmit_kernels STATIC src/kernels/mul_mat_vec.cu)
target_include_directories(retransmit_kernels PUBLIC ${ggml_include_dirs})
target_link_libraries(retransmit_kernels PUBLIC retransmit_core)
target_compile_options(retransmit_kernels PRIVATE ${ggml_cuda_options})

if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    # init_fastdiv_values uses the upstream assertion handler.
    add_subdirectory("${RETRANSMIT_LLAMA_CPP_DIR}/ggml" "${CMAKE_CURRENT_BINARY_DIR}/ggml" EXCLUDE_FROM_ALL)
endif()
target_link_libraries(retransmit_kernels PRIVATE ggml-base)

add_library(retransmit_integration STATIC src/integration/weights.cu)
target_link_libraries(retransmit_integration PUBLIC retransmit_kernels)
target_compile_options(retransmit_integration PRIVATE ${ggml_cuda_options})

# The libraries are linked into shared libraries such as libggml-cuda.
set_target_properties(retransmit_core retransmit_kernels retransmit_integration
                      PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Tests only when retrANSMIT is the top-level project, not when it is included with add_subdirectory.
if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)

enable_testing()

add_executable(retransmit_bf16_test tests/core/bf16_test.cu)
target_link_libraries(retransmit_bf16_test PRIVATE retransmit_core)
add_test(NAME bf16 COMMAND retransmit_bf16_test)

add_executable(retransmit_model_test tests/core/model_test.cu)
target_link_libraries(retransmit_model_test PRIVATE retransmit_core)
add_test(NAME model COMMAND retransmit_model_test)

add_executable(retransmit_codec_test tests/core/codec_test.cu)
target_link_libraries(retransmit_codec_test PRIVATE retransmit_core)
add_test(NAME codec COMMAND retransmit_codec_test)

add_executable(retransmit_lut_test tests/core/lut_test.cu)
target_link_libraries(retransmit_lut_test PRIVATE retransmit_core)
add_test(NAME lut COMMAND retransmit_lut_test)

add_executable(retransmit_decode_rows_test tests/core/decode_rows_test.cu)
target_link_libraries(retransmit_decode_rows_test PRIVATE retransmit_core)
add_test(NAME decode_rows COMMAND retransmit_decode_rows_test)

# The original kernel for the tests: mmvf.cu up to its host-side launch code, unmodified.
file(READ "${upstream_mmvf}" upstream_mmvf_text)
string(FIND "${upstream_mmvf_text}"
       "template<typename T, typename type_acc, int ncols_dst, int block_size, bool is_multi_token_id = false, typename T_y = float>\nstatic void mul_mat_vec_f_switch_fusion("
       upstream_mmvf_end)
if (upstream_mmvf_end EQUAL -1)
    message(FATAL_ERROR "ggml-cuda/mmvf.cu: end of the original kernel not found")
endif()
string(SUBSTRING "${upstream_mmvf_text}" 0 ${upstream_mmvf_end} upstream_mmvf_kernel)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/generated/upstream_mmvf_kernel.cuh" "${upstream_mmvf_kernel}")

add_executable(retransmit_mul_mat_vec_test tests/kernels/mul_mat_vec_test.cu)
target_include_directories(retransmit_mul_mat_vec_test PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_link_libraries(retransmit_mul_mat_vec_test PRIVATE retransmit_integration)
target_compile_options(retransmit_mul_mat_vec_test PRIVATE ${ggml_cuda_options})
add_test(NAME mul_mat_vec COMMAND retransmit_mul_mat_vec_test)

add_executable(retransmit_weights_test tests/integration/weights_test.cu)
target_include_directories(retransmit_weights_test PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_link_libraries(retransmit_weights_test PRIVATE retransmit_integration)
target_compile_options(retransmit_weights_test PRIVATE ${ggml_cuda_options})
add_test(NAME weights COMMAND retransmit_weights_test)

add_executable(retransmit_bf16_host_call EXCLUDE_FROM_ALL tests/core/bf16_host_call.cu)
target_link_libraries(retransmit_bf16_host_call PRIVATE retransmit_core)
add_test(NAME bf16_host_call_rejected
         COMMAND ${CMAKE_COMMAND} --build ${CMAKE_CURRENT_BINARY_DIR} --target retransmit_bf16_host_call)
set_tests_properties(bf16_host_call_rejected PROPERTIES
    PASS_REGULAR_EXPRESSION "calling a __device__ function.*from a __host__ function.*is not allowed")

endif()
