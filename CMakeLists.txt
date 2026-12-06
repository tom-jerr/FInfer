cmake_minimum_required(VERSION 3.20)
project(FInfer VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_library(finfer_warnings INTERFACE)
target_compile_options(finfer_warnings INTERFACE -Wall -Wextra -Werror)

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
)
target_include_directories(finfer_models PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(finfer_models PUBLIC finfer_graph)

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
