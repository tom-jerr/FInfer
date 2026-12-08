cmake_minimum_required(VERSION 3.20)
project(FInfer VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_library(finfer_warnings INTERFACE)
target_compile_options(finfer_warnings INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Werror>)

add_library(finfer_core STATIC
  src/core/json.cpp
  src/core/state_pool.cpp
  src/core/prefix_cache.cpp
  src/core/parallel_topology.cpp
  src/core/scheduler.cpp
)
target_include_directories(finfer_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(finfer_core PUBLIC
  FINFER_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
  FINFER_BINARY_DIR="${CMAKE_CURRENT_BINARY_DIR}"
)
target_link_libraries(finfer_core PUBLIC finfer_warnings)

add_library(finfer_graph STATIC
  src/graph/graph_verifier.cpp
)
target_link_libraries(finfer_graph PUBLIC finfer_core)

add_library(finfer_sim STATIC
  src/sim/hw_profile.cpp
  src/sim/cost_model.cpp
  src/sim/parallel_advisor.cpp
  src/sim/sim_backend.cpp
  src/sim/trace_driver.cpp
)
target_link_libraries(finfer_sim PUBLIC finfer_graph)

add_library(finfer_models STATIC
  models/toy_hybrid_moe.cpp
  models/qwen35_35b_a3b.cpp
  models/qwen35_08b.cpp
  models/qwen4_35b_a3b_fp8.cpp
)
target_include_directories(finfer_models PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(finfer_models PUBLIC finfer_graph)

add_library(finfer_runtime STATIC
  src/runtime/safetensors.cpp
  src/runtime/shm_ipc.cpp
  src/runtime/bpe_tokenizer.cpp
  src/models/qwen4_checkpoint.cpp
  src/models/qwen4/qwen4_placement.cpp
)
target_link_libraries(finfer_runtime PUBLIC finfer_core rt pthread)

add_executable(finfer-qwen4-inspect apps/finfer_qwen4_inspect.cpp)
target_link_libraries(finfer-qwen4-inspect PRIVATE finfer_runtime)

option(FINFER_ENABLE_CUDA "Build CUDA 13 HAL and GPU engines" ON)
if(FINFER_ENABLE_CUDA)
  if(NOT DEFINED CMAKE_CUDA_COMPILER AND EXISTS "/usr/local/cuda/bin/nvcc")
    set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc" CACHE FILEPATH "" FORCE)
  endif()
  if(NOT DEFINED CMAKE_CUDA_HOST_COMPILER AND EXISTS "/usr/bin/g++")
    set(CMAKE_CUDA_HOST_COMPILER "/usr/bin/g++" CACHE FILEPATH "" FORCE)
  endif()
  set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING "" FORCE)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)

  add_library(finfer_hal_cuda STATIC
    src/hal/cuda/cuda_backend.cu
    src/models/qwen35_08b_cuda.cu
    src/models/qwen4/qwen4_gdn.cu
    src/models/qwen4/qwen4_weights.cpp
  )
  set_target_properties(finfer_hal_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED OFF)
  target_compile_options(finfer_hal_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>)
  target_include_directories(finfer_hal_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(finfer_hal_cuda PUBLIC finfer_core finfer_runtime CUDA::cudart CUDA::cublas CUDA::cublasLt)
  add_executable(finfer-serve apps/finfer_serve_main.cpp)
  target_link_libraries(finfer-serve PRIVATE finfer_hal_cuda)

  add_executable(finfer-profile apps/finfer_profile_main.cpp)
  target_link_libraries(finfer-profile PRIVATE finfer_hal_cuda)

  add_executable(finfer-bench apps/finfer_bench_main.cpp)
  target_link_libraries(finfer-bench PRIVATE finfer_hal_cuda)

  add_executable(finfer-test apps/finfer_test_main.cpp)
  target_link_libraries(finfer-test PRIVATE finfer_hal_cuda)

  add_executable(finfer-agentx apps/finfer_agentx_main.cpp)
  target_link_libraries(finfer-agentx PRIVATE finfer_hal_cuda)
endif()

add_executable(finfer-sim apps/finfer_sim_main.cpp)
target_link_libraries(finfer-sim PRIVATE finfer_sim finfer_models)

enable_testing()

function(finfer_add_test name src)
  add_executable(${name} ${src})
  target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(${name} PRIVATE finfer_warnings ${ARGN})
  add_test(NAME ${name} COMMAND ${name})
endfunction()

finfer_add_test(test_json_and_types tests/test_json_and_types.cpp finfer_core)
finfer_add_test(test_state_pool tests/test_state_pool.cpp finfer_core)
finfer_add_test(test_prefix_cache tests/test_prefix_cache.cpp finfer_core)
finfer_add_test(test_scheduler tests/test_scheduler.cpp finfer_core)
finfer_add_test(test_graph_verifier tests/test_graph_verifier.cpp finfer_graph)
finfer_add_test(test_cost_and_advisor tests/test_cost_and_advisor.cpp finfer_sim)
finfer_add_test(test_trace_sim tests/test_trace_sim.cpp finfer_sim)
finfer_add_test(test_reference_models tests/test_reference_models.cpp finfer_sim finfer_models)
finfer_add_test(test_finfer_sim_cli tests/test_finfer_sim_cli.cpp finfer_core)
add_dependencies(test_finfer_sim_cli finfer-sim)
finfer_add_test(test_rtx4060_qwen35_08b_calibration tests/test_rtx4060_qwen35_08b_calibration.cpp finfer_sim finfer_models)
finfer_add_test(test_rtx4090_qwen4_35b_calibration tests/test_rtx4090_qwen4_35b_calibration.cpp finfer_sim finfer_models)

set(FINFER_QWEN4_MODEL_DIR "/root/public-storage/model/Qwen/Qwen4-35B-A3B-FP8"
    CACHE PATH "Qwen4-35B-A3B-FP8 checkpoint for layout validation")
if(EXISTS "${FINFER_QWEN4_MODEL_DIR}/config.json")
  finfer_add_test(test_qwen4_checkpoint tests/test_qwen4_checkpoint.cpp finfer_runtime)
  target_compile_definitions(test_qwen4_checkpoint PRIVATE
    FINFER_QWEN4_MODEL_DIR="${FINFER_QWEN4_MODEL_DIR}")
  finfer_add_test(test_qwen4_placement tests/test_qwen4_placement.cpp finfer_runtime)
  target_compile_definitions(test_qwen4_placement PRIVATE
    FINFER_QWEN4_MODEL_DIR="${FINFER_QWEN4_MODEL_DIR}")
endif()
finfer_add_test(test_shm_ipc tests/test_shm_ipc.cpp finfer_runtime)
if(FINFER_ENABLE_CUDA)
  finfer_add_test(test_cuda_hal_and_safetensors tests/test_cuda_hal_and_safetensors.cpp finfer_hal_cuda)
  finfer_add_test(test_qwen35_08b_cuda tests/test_qwen35_08b_cuda.cpp finfer_hal_cuda)

  set(FINFER_QWEN4_GDN_REF_DIR "/tmp/qwen4_gdn_ref"
      CACHE PATH "PyTorch GDN layer-0 reference dumps (scripts/qwen4_gdn_ref.py)")
  if(EXISTS "${FINFER_QWEN4_MODEL_DIR}/config.json"
     AND EXISTS "${FINFER_QWEN4_GDN_REF_DIR}/t1/y.bin"
     AND EXISTS "${FINFER_QWEN4_GDN_REF_DIR}/t512/y.bin")
    finfer_add_test(test_qwen4_gdn tests/test_qwen4_gdn.cu finfer_hal_cuda finfer_runtime)
    set_target_properties(test_qwen4_gdn PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    target_compile_options(test_qwen4_gdn PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>)
    target_compile_definitions(test_qwen4_gdn PRIVATE
      FINFER_QWEN4_MODEL_DIR="${FINFER_QWEN4_MODEL_DIR}"
      FINFER_QWEN4_GDN_REF_DIR="${FINFER_QWEN4_GDN_REF_DIR}")
  endif()

  set(FINFER_QWEN4_WEIGHTS_REF_DIR "/tmp/qwen4_weights_slice"
      CACHE PATH "Rank-slice dumps from scripts/qwen4_dump_slice.py")
  # Layer 3 is the first full_attention layer of this checkpoint; layer 0 has no
  # self_attn.q_proj. Run the script before configuring for these to be present.
  if(EXISTS "${FINFER_QWEN4_MODEL_DIR}/config.json"
     AND EXISTS "${FINFER_QWEN4_WEIGHTS_REF_DIR}/model.language_model.layers.3.self_attn.q_proj.weight/slice.bin"
     AND EXISTS "${FINFER_QWEN4_WEIGHTS_REF_DIR}/model.language_model.layers.3.self_attn.o_proj.weight/slice.bin"
     AND EXISTS "${FINFER_QWEN4_WEIGHTS_REF_DIR}/model.language_model.layers.0.mlp.experts.128.gate_proj.weight/slice.bin")
    finfer_add_test(test_qwen4_weights tests/test_qwen4_weights.cu finfer_hal_cuda finfer_runtime)
    set_target_properties(test_qwen4_weights PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    target_compile_options(test_qwen4_weights PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>)
    target_compile_definitions(test_qwen4_weights PRIVATE
      FINFER_QWEN4_MODEL_DIR="${FINFER_QWEN4_MODEL_DIR}"
      FINFER_QWEN4_WEIGHTS_REF_DIR="${FINFER_QWEN4_WEIGHTS_REF_DIR}")
  endif()
endif()
