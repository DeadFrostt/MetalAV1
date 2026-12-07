# MetalAV1 host emulator build (Linux/macOS, no Metal): SVT-AV1 with the MetalAV1 hooks and a CPU
# implementation of the exact-HME executor. See tools/host_emu/README.md.
cmake_minimum_required(VERSION 3.20)
project(MetalAV1HostEmu LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

get_filename_component(_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(_SVT_DIR "${_ROOT}/third_party/SVT-AV1")
if(NOT EXISTS "${_SVT_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "third_party/SVT-AV1 is missing. Run: git submodule update --init --recursive")
endif()

# Apply the integration patch exactly like the main build does.
file(GLOB _SVT_PATCHES "${_ROOT}/patches/svt-av1/*.patch")
list(SORT _SVT_PATCHES)
foreach(_patch ${_SVT_PATCHES})
    execute_process(COMMAND git apply --reverse --check "${_patch}"
                    WORKING_DIRECTORY "${_SVT_DIR}" RESULT_VARIABLE _already OUTPUT_QUIET ERROR_QUIET)
    execute_process(COMMAND git diff --quiet
                    WORKING_DIRECTORY "${_SVT_DIR}" RESULT_VARIABLE _svt_dirty OUTPUT_QUIET ERROR_QUIET)
    if(NOT _already EQUAL 0 AND NOT _svt_dirty EQUAL 0)
        message(WARNING "third_party/SVT-AV1 has local edits that differ from ${_patch}; building the working tree.")
    elseif(NOT _already EQUAL 0)
        execute_process(COMMAND git apply "${_patch}" WORKING_DIRECTORY "${_SVT_DIR}" RESULT_VARIABLE _applied)
        if(NOT _applied EQUAL 0)
            message(FATAL_ERROR "Failed to apply ${_patch} to third_party/SVT-AV1")
        endif()
    endif()
endforeach()

find_package(Threads REQUIRED)
add_library(metalav1_core STATIC
    "${_ROOT}/src/backend/svt_exact_hme_core.cpp"
    host_emu.cpp
)
target_include_directories(metalav1_core PUBLIC "${_ROOT}/include" PRIVATE "${_ROOT}/src/backend")
target_compile_options(metalav1_core PRIVATE -Wall -Wextra)
target_link_libraries(metalav1_core PUBLIC Threads::Threads)

set(METALAV1_ENABLE ON CACHE BOOL "" FORCE)
set(METALAV1_INCLUDE_DIR "${_ROOT}/include" CACHE PATH "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(BUILD_APPS ON CACHE BOOL "" FORCE)
# x86 hosts: C kernels only, so every SAD path (SVT's and the emulator's) has the C reference's
# tie-breaking, and no NASM is needed. aarch64 hosts may turn this off to compare against NEON.
option(METALAV1_EMU_C_ONLY "Build SVT-AV1 with C kernels only" ON)
if(METALAV1_EMU_C_ONLY)
    set(COMPILE_C_ONLY ON CACHE BOOL "" FORCE)
endif()
add_subdirectory("${_SVT_DIR}" svt)
target_link_libraries(SvtAv1Enc PUBLIC "$<BUILD_INTERFACE:stdc++>")  # metalav1_core is linked by the patch

# Runtime test (the same source as the Metal kernel test; here it checks the runtime + CPU executor).
add_executable(metalav1_emu_hme_test "${_ROOT}/tests/test_sad_loop.cpp")
target_link_libraries(metalav1_emu_hme_test PRIVATE SvtAv1Enc)
