cmake_minimum_required(VERSION 3.20)
project(MetalAV1 VERSION 0.2.0 LANGUAGES C CXX OBJCXX)

if(NOT APPLE)
    message(FATAL_ERROR "MetalAV1 targets macOS on Apple Silicon with the Apple Metal compute API.")
endif()

if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
    message(FATAL_ERROR
        "MetalAV1 requires Apple Clang for Objective-C++ and Metal framework support.\n"
        "Detected compiler: ${CMAKE_CXX_COMPILER_ID} (${CMAKE_CXX_COMPILER}).\n"
        "Re-run CMake with:\n"
        "  -DCMAKE_C_COMPILER=/usr/bin/clang -DCMAKE_CXX_COMPILER=/usr/bin/clang++")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

option(METALAV1_ENABLE_TESTS "Build automated correctness tests" ON)
option(METALAV1_ENABLE_BENCHMARKS "Build CPU vs GPU benchmark suite" ON)
option(METALAV1_BUILD_ENCODER "Build Metal-accelerated SVT-AV1 encoder (SvtAv1EncApp)" ON)

# --- Metal Shader Compilation (.metal -> .air -> .metallib) ---
find_program(XCRUN_EXECUTABLE xcrun REQUIRED)

set(METAL_SHADERS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/sad.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/motion_estimation.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/hierarchical_search.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/svt_open_loop_me.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/gpu_lookahead_brain.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/av1_recon.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/av1_intra.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/gpu_intra_part.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/svt_sad_loop.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/svt_cdef_search.metal"
)

set(METAL_AIR_DIR "${CMAKE_BINARY_DIR}/metal_air")
file(MAKE_DIRECTORY "${METAL_AIR_DIR}")

set(METAL_AIR_FILES "")
foreach(SHADER_SRC ${METAL_SHADERS})
    get_filename_component(SHADER_NAME "${SHADER_SRC}" NAME_WE)
    set(AIR_FILE "${METAL_AIR_DIR}/${SHADER_NAME}.air")
    add_custom_command(
        OUTPUT "${AIR_FILE}"
        COMMAND ${XCRUN_EXECUTABLE} -sdk macosx metal
                -O3 -std=metal3.1 -Wall
                -I "${CMAKE_CURRENT_SOURCE_DIR}/src/metal"
                -c "${SHADER_SRC}" -o "${AIR_FILE}"
        DEPENDS "${SHADER_SRC}" "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/common.h"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/av1_inv_txfm_1d.h"
        COMMENT "Compiling Metal shader ${SHADER_NAME}.metal"
        VERBATIM
    )
    list(APPEND METAL_AIR_FILES "${AIR_FILE}")
endforeach()

set(METAL_LIB_OUTPUT "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/metalav1_kernels.metallib")
add_custom_command(
    OUTPUT "${METAL_LIB_OUTPUT}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}"
    COMMAND ${XCRUN_EXECUTABLE} -sdk macosx metallib ${METAL_AIR_FILES} -o "${METAL_LIB_OUTPUT}"
    DEPENDS ${METAL_AIR_FILES}
    COMMENT "Linking Metal compute library metalav1_kernels.metallib"
    VERBATIM
)

add_custom_target(metalav1_shaders ALL DEPENDS "${METAL_LIB_OUTPUT}")

# --- Core Library: Metal Runtime + SVT ME Pipeline + CPU/NEON Kernels + Scheduler ---
add_library(metalav1_core STATIC
    src/backend/memory_manager.mm
    src/backend/command_queue.mm
    src/backend/metal_backend.mm
    src/backend/svt_me_pipeline.mm
    src/backend/svt_exact_hme_core.cpp
    src/backend/svt_exact_hme.mm
    src/backend/svt_exact_cdef.mm
    src/backend/scheduler.cpp
    src/encoder/cpu_kernels.cpp
    src/encoder/svt_capture.cpp
)

add_dependencies(metalav1_core metalav1_shaders)

target_include_directories(metalav1_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_compile_definitions(metalav1_core PUBLIC
    METALAV1_DEFAULT_METALLIB_PATH="${METAL_LIB_OUTPUT}"
)

target_compile_options(metalav1_core PRIVATE
    -Wall -Wextra
    $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>
    $<$<CONFIG:Release>:-O3 -mcpu=native>
    $<$<CONFIG:RelWithDebInfo>:-O3 -g -mcpu=native>
)

find_library(METAL_FRAMEWORK Metal REQUIRED)
find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
find_library(VIDEOTOOLBOX_FRAMEWORK VideoToolbox REQUIRED)
find_library(COREVIDEO_FRAMEWORK CoreVideo REQUIRED)
find_library(COREMEDIA_FRAMEWORK CoreMedia REQUIRED)
find_package(Threads REQUIRED)

target_link_libraries(metalav1_core PUBLIC
    ${METAL_FRAMEWORK}
    ${FOUNDATION_FRAMEWORK}
    ${VIDEOTOOLBOX_FRAMEWORK}
    ${COREVIDEO_FRAMEWORK}
    ${COREMEDIA_FRAMEWORK}
    Threads::Threads
)

# --- Integrated Metal-Accelerated SVT-AV1 Encoder (Phase 2 + Phase 3) ---
# Upstream SVT-AV1 is a git submodule pinned to GitHub main (997cac9c); MetalAV1's integration hooks live in
# patches/svt-av1/*.patch (all METALAV1_ENABLE-guarded). Apply them on configure if not yet applied.
set(_SVT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/SVT-AV1")
if(METALAV1_BUILD_ENCODER AND NOT EXISTS "${_SVT_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "third_party/SVT-AV1 is missing. Run: git submodule update --init --recursive")
endif()
if(METALAV1_BUILD_ENCODER)
    file(GLOB _SVT_PATCHES "${CMAKE_CURRENT_SOURCE_DIR}/patches/svt-av1/*.patch")
    list(SORT _SVT_PATCHES)
    foreach(_patch ${_SVT_PATCHES})
        execute_process(COMMAND git apply --reverse --check "${_patch}"
                        WORKING_DIRECTORY "${_SVT_DIR}" RESULT_VARIABLE _already OUTPUT_QUIET ERROR_QUIET)
        execute_process(COMMAND git diff --quiet
                        WORKING_DIRECTORY "${_SVT_DIR}" RESULT_VARIABLE _svt_dirty OUTPUT_QUIET ERROR_QUIET)
        if(NOT _already EQUAL 0 AND NOT _svt_dirty EQUAL 0)
            # A developer tree with SVT edits that are not in the patch yet: build what is there.
            message(WARNING "third_party/SVT-AV1 has local edits that differ from ${_patch}; building the working "
                            "tree as is. Run scripts/sync_svt_patch.sh before committing.")
        elseif(NOT _already EQUAL 0)
            execute_process(COMMAND git apply "${_patch}" WORKING_DIRECTORY "${_SVT_DIR}" RESULT_VARIABLE _applied)
            if(NOT _applied EQUAL 0)
                message(FATAL_ERROR "Failed to apply ${_patch} to third_party/SVT-AV1 (is the submodule at 997cac9c?)")
            endif()
            message(STATUS "Applied ${_patch}")
        endif()
    endforeach()
endif()

if(METALAV1_BUILD_ENCODER AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/SVT-AV1/CMakeLists.txt")
    set(METALAV1_ENABLE ON CACHE BOOL "Enable MetalAV1 GPU hooks in SVT-AV1" FORCE)
    set(METALAV1_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include" CACHE PATH "MetalAV1 headers" FORCE)
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build static SVT-AV1 library" FORCE)
    set(BUILD_TESTING OFF CACHE BOOL "Disable upstream SVT-AV1 tests" FORCE)
    set(SVT_AV1_LTO ON CACHE BOOL "Enable Apple Clang ThinLTO for honest peak baseline & MetalAV1" FORCE)
    set(BUILD_APPS ON CACHE BOOL "Build SvtAv1EncApp" FORCE)
    # SVT-AV1's own CMake only adds -march=<flavor> to its SIMD sources; without an explicit
    # -mcpu the scalar library/RTCD code is built for generic armv8-a (no M4 scheduling and no
    # LSE atomics on the M4's 128-byte lines). Propagate to the subdirectory's targets.
    add_compile_options(
        "$<$<CONFIG:Release>:-mcpu=native>"
        "$<$<CONFIG:RelWithDebInfo>:-mcpu=native>")
    add_subdirectory(third_party/SVT-AV1)

    # Ensure C++ stdlib is linked into SvtAv1EncApp since metalav1_core uses C++20/ObjC++
    target_link_libraries(SvtAv1Enc PUBLIC "-lc++")

    # Copy built encoder binary into build/bin/metalav1_enc next to metalav1_kernels.metallib
    add_custom_target(metalav1_enc ALL
        COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}"
        COMMAND ${CMAKE_COMMAND} -E copy "$<TARGET_FILE:SvtAv1EncApp>" "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/metalav1_enc"
        DEPENDS SvtAv1EncApp metalav1_shaders
        COMMENT "Installing MetalAV1 encoder binary to ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/metalav1_enc"
    )
endif()

# Shim library linking upstream SVT-AV1 NEON DotProd baseline into tests & benchmarks (non-circular)
add_library(metalav1_svt_baseline STATIC src/encoder/svt_baseline.cpp)
target_link_libraries(metalav1_svt_baseline PUBLIC metalav1_core)
if(TARGET SvtAv1Enc)
    target_compile_definitions(metalav1_svt_baseline PRIVATE METALAV1_HAS_SVT_AV1=1)
    target_link_libraries(metalav1_svt_baseline PRIVATE SvtAv1Enc)
else()
    target_compile_definitions(metalav1_svt_baseline PRIVATE METALAV1_HAS_SVT_AV1=0)
endif()

# C shim exposing upstream SVT-AV1 reconstruction primitives (C reference + shipped NEON/dav1d
# kernels) for bit-exactness tests and fair CPU baselines. Built against SVT internal headers.
if(TARGET SvtAv1Enc)
    set(_SVT_SRC "${CMAKE_CURRENT_SOURCE_DIR}/third_party/SVT-AV1/Source")
    add_library(metalav1_svt_ref STATIC src/encoder/svt_recon_ref.c)
    target_include_directories(metalav1_svt_ref PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${_SVT_SRC}/API" "${_SVT_SRC}/Lib/Codec" "${_SVT_SRC}/Lib/C_DEFAULT" "${_SVT_SRC}/Lib/ASM_NEON")
    target_compile_definitions(metalav1_svt_ref PRIVATE ARCH_AARCH64=1)
    target_compile_options(metalav1_svt_ref PRIVATE -Wall -Wextra)
    target_link_libraries(metalav1_svt_ref PUBLIC SvtAv1Enc)
endif()

# --- Tests ---
if(METALAV1_ENABLE_TESTS)
    enable_testing()
    add_executable(metalav1_tests tests/test_kernels.cpp)
    target_link_libraries(metalav1_tests PRIVATE metalav1_svt_baseline)
    target_compile_options(metalav1_tests PRIVATE -Wall -Wextra $<$<CONFIG:Release>:-O3>)
    add_test(NAME metalav1_kernel_correctness COMMAND metalav1_tests)
    if(TARGET metalav1_svt_ref)
        add_executable(metalav1_recon_tests tests/test_recon.cpp)
        target_link_libraries(metalav1_recon_tests PRIVATE metalav1_core metalav1_svt_ref)
        target_compile_options(metalav1_recon_tests PRIVATE -Wall -Wextra $<$<CONFIG:Release>:-O3>)
        add_test(NAME metalav1_recon_bitexact COMMAND metalav1_recon_tests)
        add_executable(metalav1_intra_tests tests/test_intra.cpp)
        target_link_libraries(metalav1_intra_tests PRIVATE metalav1_core metalav1_svt_ref)
        target_compile_options(metalav1_intra_tests PRIVATE -Wall -Wextra $<$<CONFIG:Release>:-O3>)
        add_test(NAME metalav1_intra_bitexact COMMAND metalav1_intra_tests)
        add_executable(metalav1_sad_loop_tests tests/test_sad_loop.cpp)
        target_link_libraries(metalav1_sad_loop_tests PRIVATE metalav1_core metalav1_svt_ref)
        target_compile_options(metalav1_sad_loop_tests PRIVATE -Wall -Wextra $<$<CONFIG:Release>:-O3>)
        add_test(NAME metalav1_hme_exact COMMAND metalav1_sad_loop_tests)
        set_tests_properties(metalav1_hme_exact PROPERTIES SKIP_RETURN_CODE 77)
        add_executable(metalav1_cdef_search_tests tests/test_cdef_search.cpp)
        target_link_libraries(metalav1_cdef_search_tests PRIVATE metalav1_core metalav1_svt_ref)
        target_compile_options(metalav1_cdef_search_tests PRIVATE -Wall -Wextra $<$<CONFIG:Release>:-O3>)
        add_test(NAME metalav1_cdef_exact COMMAND metalav1_cdef_search_tests)
        set_tests_properties(metalav1_cdef_exact PROPERTIES SKIP_RETURN_CODE 77)
        add_executable(metalav1_rdoq_ctx_tests tests/test_rdoq_ctx.cpp)
        target_link_libraries(metalav1_rdoq_ctx_tests PRIVATE metalav1_core metalav1_svt_ref)
        target_compile_options(metalav1_rdoq_ctx_tests PRIVATE -Wall -Wextra $<$<CONFIG:Release>:-O3>)
        add_test(NAME metalav1_rdoq_ctx_exact COMMAND metalav1_rdoq_ctx_tests)
        add_executable(metalav1_neon_arm_tests tests/test_neon_arm.cpp)
        target_link_libraries(metalav1_neon_arm_tests PRIVATE metalav1_core metalav1_svt_ref)
        target_compile_options(metalav1_neon_arm_tests PRIVATE -Wall -Wextra $<$<CONFIG:Release>:-O3>)
        add_test(NAME metalav1_neon_arm_exact COMMAND metalav1_neon_arm_tests)
        add_test(NAME metalav1_exact_me_encode
                 COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/scripts/verify_exact_me.sh" "$<TARGET_FILE_DIR:metalav1_sad_loop_tests>/metalav1_enc")
        set_tests_properties(metalav1_exact_me_encode PROPERTIES SKIP_RETURN_CODE 77)
        # Real-data decoder match (needs build/test_clips/real_*.y4m and dav1d on PATH).
        add_test(NAME metalav1_decoder_match
                 COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/scripts/verify_decoder_match.sh"
                 WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
        set_tests_properties(metalav1_decoder_match PROPERTIES ENVIRONMENT "BIN=${CMAKE_RUNTIME_OUTPUT_DIRECTORY}"
                             SKIP_RETURN_CODE 77)
    endif()
endif()

# --- Benchmarks ---
if(METALAV1_ENABLE_BENCHMARKS)
    add_executable(metalav1_bench benchmarks/bench_me.cpp)
    target_link_libraries(metalav1_bench PRIVATE metalav1_svt_baseline)
    target_compile_options(metalav1_bench PRIVATE -Wall -Wextra $<$<CONFIG:Release>:-O3 -mcpu=native>)
    add_executable(metalav1_replay_capture tools/replay_capture.cpp)
    target_link_libraries(metalav1_replay_capture PRIVATE metalav1_core)
    target_compile_options(metalav1_replay_capture PRIVATE -Wall -Wextra $<$<CONFIG:Release>:-O3>)
    add_executable(metalav1_bench_svt_me benchmarks/bench_svt_me.cpp)
    target_link_libraries(metalav1_bench_svt_me PRIVATE metalav1_core)
    target_compile_options(metalav1_bench_svt_me PRIVATE -Wall -Wextra $<$<CONFIG:Release>:-O3 -mcpu=native>)
    if(TARGET metalav1_svt_ref)
        add_executable(metalav1_bench_recon benchmarks/bench_recon.cpp)
        target_link_libraries(metalav1_bench_recon PRIVATE metalav1_core metalav1_svt_ref)
        target_compile_options(metalav1_bench_recon PRIVATE -Wall -Wextra $<$<CONFIG:Release>:-O3 -mcpu=native>)
    endif()
endif()
