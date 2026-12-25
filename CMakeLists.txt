cmake_minimum_required(VERSION 3.24)
project(solver_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(SOLVER_ENABLE_CUDA "Enable CUDA GPU backend" ON)

if(SOLVER_ENABLE_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(SOLVER_HAS_CUDA TRUE)
    message(STATUS "CUDA enabled: ${CMAKE_CUDA_COMPILER} (arch=${CMAKE_CUDA_ARCHITECTURES})")
  else()
    set(SOLVER_HAS_CUDA FALSE)
    message(STATUS "CUDA compiler not found; building CPU-only backend")
  endif()
else()
  set(SOLVER_HAS_CUDA FALSE)
endif()

set(ENGINE_SOURCES
  src/hand_eval.cpp
  src/isomorphism.cpp
  src/showdown_cpu.cpp
  src/game_tree.cpp
  src/river_solver_cpu.cpp
  src/turn_solver.cpp
  src/range_parser.cpp
  src/semantic_query.cpp
  src/preflop_session.cpp
  src/c_api.cpp
)

if(SOLVER_HAS_CUDA)
  list(APPEND ENGINE_SOURCES
    src/showdown_cuda.cu
    src/river_solver_cuda.cu
    src/turn_solver_cuda.cu
    src/flop_solver_cuda.cu
    src/plo4_depth2_flop_cuda.cu
    src/plo4_depth3_flop_cuda.cu
    src/plo5_solver_cuda.cu
    src/preflop_solver_cuda.cu
  )
endif()

add_library(solver_engine STATIC ${ENGINE_SOURCES})
set_target_properties(solver_engine PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(solver_engine PUBLIC include)

add_library(solver_engine_shared SHARED ${ENGINE_SOURCES})
target_include_directories(solver_engine_shared PUBLIC include)
target_compile_options(solver_engine_shared PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=native -Wall -Wextra -Wpedantic>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>
)
if(SOLVER_HAS_CUDA)
  target_compile_definitions(solver_engine_shared PUBLIC SOLVER_HAS_CUDA=1)
endif()

target_compile_options(solver_engine PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=native -Wall -Wextra -Wpedantic>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>
)

if(SOLVER_HAS_CUDA)
  target_compile_definitions(solver_engine PUBLIC SOLVER_HAS_CUDA=1)
endif()

add_executable(test_phase0 tests/test_phase0.cpp)
target_link_libraries(test_phase0 PRIVATE solver_engine)
target_compile_options(test_phase0 PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)

add_executable(test_phase1 tests/test_phase1.cpp)
target_link_libraries(test_phase1 PRIVATE solver_engine)
target_compile_options(test_phase1 PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)

add_executable(test_phase2_semantic tests/test_phase2_semantic.cpp)
target_link_libraries(test_phase2_semantic PRIVATE solver_engine)
target_compile_options(test_phase2_semantic PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)

add_executable(test_interface tests/test_interface.cpp)
target_link_libraries(test_interface PRIVATE solver_engine_shared)
target_compile_options(test_interface PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)

add_executable(solver_engine_daemon src/daemon_main.cpp)
target_link_libraries(solver_engine_daemon PRIVATE solver_engine)
target_compile_options(solver_engine_daemon PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)

if(SOLVER_HAS_CUDA)
  add_executable(test_phase1_turn tests/test_phase1_turn.cpp)
  target_link_libraries(test_phase1_turn PRIVATE solver_engine)
  target_compile_options(test_phase1_turn PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)

  add_executable(test_phase3_flop tests/test_phase3_flop.cpp)
  target_link_libraries(test_phase3_flop PRIVATE solver_engine)
  target_compile_options(test_phase3_flop PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)

  add_executable(test_plo5_gpu tests/test_plo5_gpu.cpp)
  target_link_libraries(test_plo5_gpu PRIVATE solver_engine)
  target_compile_options(test_plo5_gpu PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)

  add_executable(test_preflop_invariants tests/test_preflop_invariants.cpp)
  target_link_libraries(test_preflop_invariants PRIVATE solver_engine)
  target_compile_options(test_preflop_invariants PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)

  add_executable(train_river_cfvnet tools/train_river_cfvnet.cpp)
  target_link_libraries(train_river_cfvnet PRIVATE solver_engine)
  target_compile_options(train_river_cfvnet PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)

  add_executable(solve_plo4_preflop tools/solve_plo4_preflop.cpp)
  target_link_libraries(solve_plo4_preflop PRIVATE solver_engine)
  target_compile_options(solve_plo4_preflop PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)

  add_executable(solve_plo4_preflop_coupled tools/solve_plo4_preflop_coupled.cpp)
  target_include_directories(solve_plo4_preflop_coupled PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(solve_plo4_preflop_coupled PRIVATE solver_engine pthread)
  target_compile_options(solve_plo4_preflop_coupled PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)

  add_executable(solve_plo4_postflop_pack tools/solve_plo4_postflop_pack.cpp)
  target_include_directories(solve_plo4_postflop_pack PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(solve_plo4_postflop_pack PRIVATE solver_engine pthread)
  target_compile_options(solve_plo4_postflop_pack PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)

  add_executable(plo4_cache_daemon tools/plo4_cache_daemon.cpp)
  target_include_directories(plo4_cache_daemon PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(plo4_cache_daemon PRIVATE solver_engine pthread zstd)
  target_compile_options(plo4_cache_daemon PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)

  add_executable(solve_nlhe_preflop tools/solve_nlhe_preflop.cpp)
  target_link_libraries(solve_nlhe_preflop PRIVATE solver_engine)
  target_compile_options(solve_nlhe_preflop PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)

  add_executable(solve_nlhe_pack tools/solve_nlhe_pack.cpp)
  target_include_directories(solve_nlhe_pack PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(solve_nlhe_pack PRIVATE solver_engine pthread)
  target_compile_options(solve_nlhe_pack PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)

  add_executable(grade_hunl_hand tools/grade_hunl_hand.cpp)
  target_include_directories(grade_hunl_hand PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(grade_hunl_hand PRIVATE solver_engine pthread)
  target_compile_options(grade_hunl_hand PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)

  add_executable(sim_gto_selfplay tools/sim_gto_selfplay.cpp)
  target_include_directories(sim_gto_selfplay PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(sim_gto_selfplay PRIVATE solver_engine pthread)
  target_compile_options(sim_gto_selfplay PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)

  add_executable(solve_mtt_preflop tools/solve_mtt_preflop.cpp)
  target_include_directories(solve_mtt_preflop PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(solve_mtt_preflop PRIVATE solver_engine pthread)
  target_compile_options(solve_mtt_preflop PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)

  add_executable(bench_plo5_srp tools/bench_plo5_srp.cu)
  target_link_libraries(bench_plo5_srp PRIVATE solver_engine)
  target_compile_options(bench_plo5_srp PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=native -Wall -Wextra -Wpedantic>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>
  )
endif()

add_executable(bench_phase0 bench/bench_phase0.cpp)
target_link_libraries(bench_phase0 PRIVATE solver_engine)
target_compile_options(bench_phase0 PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)

if(SOLVER_HAS_CUDA)
  add_executable(bench_vs_texassolver bench/bench_vs_texassolver.cpp)
  target_link_libraries(bench_vs_texassolver PRIVATE solver_engine)
  target_compile_options(bench_vs_texassolver PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)
endif()
