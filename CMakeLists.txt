cmake_minimum_required(VERSION 3.18)

if (NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 120a-real)
endif()

project(retransmit LANGUAGES CUDA)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

add_library(retransmit_core STATIC src/core/model.cu src/core/encoder.cu)
target_include_directories(retransmit_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)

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

add_executable(retransmit_bf16_host_call EXCLUDE_FROM_ALL tests/core/bf16_host_call.cu)
target_link_libraries(retransmit_bf16_host_call PRIVATE retransmit_core)
add_test(NAME bf16_host_call_rejected
         COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target retransmit_bf16_host_call)
set_tests_properties(bf16_host_call_rejected PROPERTIES
    PASS_REGULAR_EXPRESSION "calling a __device__ function.*from a __host__ function.*is not allowed")
