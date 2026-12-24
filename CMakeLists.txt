cmake_minimum_required(VERSION 3.24)
set(CMAKE_POLICY_VERSION_MINIMUM "3.5.0" CACHE STRING "" FORCE)
project(SubQuadraticAudioTransformer LANGUAGES CXX)

if(POLICY CMP0148)
  cmake_policy(SET CMP0148 NEW)
endif()
if(POLICY CMP0091)
  cmake_policy(SET CMP0091 NEW)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Optimization Flags
if(MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/bigobj> $<$<COMPILE_LANGUAGE:CXX>:/EHsc> $<$<COMPILE_LANGUAGE:CXX>:/MP>)
endif()

# Fast-math is confined to the numeric kernels. Everywhere else (parsers, validation, tests,
# bindings) NaN/inf checks must keep IEEE semantics.
if(MSVC)
    set(SUBQ_KERNEL_FAST_MATH $<$<COMPILE_LANGUAGE:CXX>:/fp:fast>)
else()
    # Keep NaN and inf observable: with finite-math-only, Clang marks every float parameter as never
    # NaN, so input validation inlined into a kernel file is optimised away.
    set(SUBQ_KERNEL_FAST_MATH $<$<COMPILE_LANGUAGE:CXX>:-ffast-math> $<$<COMPILE_LANGUAGE:CXX>:-fno-finite-math-only>)
endif()

# Build Options
option(USE_ROCM "Use AMD ROCm/HIP instead of NVIDIA CUDA" OFF)
option(FORCE_CPU "Force CPU fallback, disabling GPU support" OFF)
option(BUILD_TESTS "Build C++ unit tests" ON)
option(BUILD_CLI "Build standalone C++ CLI tool" ON)
option(SUBQ_ENABLE_WEBSOCKET_INGEST "Enable optional WebSocket live network streaming ingestion" ON)
set(SUBQ_CUDA_ARCHITECTURES "native" CACHE STRING "CUDA architectures to build for, e.g. 75;86. 'native' needs a GPU at configure time")
option(SUBQ_ENABLE_TLS "Build IXWebSocket with TLS (wss:// listeners); needs OpenSSL or mbedTLS" OFF)
option(SUBQ_ENABLE_SANITIZERS "Build with AddressSanitizer (plus UBSan on GCC/Clang)" OFF)
option(SUBQ_BUILD_FUZZERS "Build libFuzzer targets for the untrusted-input parsers" OFF)

# Set before any target or FetchContent dependency so everything is instrumented.
if(SUBQ_ENABLE_SANITIZERS)
    if(MSVC)
        # MSVC ships ASan only; UBSan needs GCC/Clang. ASan is incompatible with incremental linking.
        add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/fsanitize=address> $<$<COMPILE_LANGUAGE:CXX>:/Zi>)
        add_link_options(/INCREMENTAL:NO /DEBUG)
    else()
        add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer)
        add_link_options(-fsanitize=address,undefined)
    endif()
endif()

if(SUBQ_BUILD_FUZZERS)
    if(MSVC)
        add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/fsanitize=fuzzer>)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        # Coverage instrumentation everywhere; the fuzz drivers add the runtime at link time.
        add_compile_options(-fsanitize=fuzzer-no-link)
    else()
        message(FATAL_ERROR "SUBQ_BUILD_FUZZERS requires Clang or MSVC (libFuzzer).")
    endif()
endif()

include(CheckLanguage)

if(FORCE_CPU)
    message(STATUS "CPU Fallback explicitly enabled.")
    set(GPU_BACKEND "CPU")
else()
    if(USE_ROCM)
        check_language(HIP)
        if(CMAKE_HIP_COMPILER)
            enable_language(HIP)
            add_compile_definitions(USE_HIP)
            set(GPU_BACKEND "HIP")
            set(CMAKE_HIP_STANDARD 20)
            set(CMAKE_HIP_STANDARD_REQUIRED ON)
            set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -O3 -mllvm -amdgpu-early-inline-all=true")
        else()
            message(WARNING "HIP compiler not found. Falling back to CPU.")
            set(GPU_BACKEND "CPU")
        endif()
    else()
        check_language(CUDA)
        if(CMAKE_CUDA_COMPILER)
            enable_language(CUDA)
            set(CMAKE_CUDA_STANDARD 20)
            set(CMAKE_CUDA_STANDARD_REQUIRED ON)
            set(CMAKE_CUDA_ARCHITECTURES "${SUBQ_CUDA_ARCHITECTURES}")
            set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -ftz=true")
            add_compile_definitions(USE_CUDA)
            set(GPU_BACKEND "CUDA")
        else()
            check_language(HIP)
            if(CMAKE_HIP_COMPILER)
                enable_language(HIP)
                add_compile_definitions(USE_HIP)
                set(GPU_BACKEND "HIP")
                set(CMAKE_HIP_STANDARD 20)
                set(CMAKE_HIP_STANDARD_REQUIRED ON)
                set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -O3 -mllvm -amdgpu-early-inline-all=true")
            else()
                message(WARNING "Neither CUDA nor HIP compilers found. Falling back to CPU.")
                set(GPU_BACKEND "CPU")
            endif()
        endif()
    endif()
endif()

include(FetchContent)
# Dependencies are pinned to full commit hashes (tag in the trailing comment) so a moved
# tag cannot change the build; the nlohmann tarball is verified by SHA-256. See ADR-0004.

# 1. Fetch pybind11
set(PYBIND11_FINDPYTHON ON CACHE BOOL "Use modern FindPython instead of legacy" FORCE)
FetchContent_Declare(
  pybind11
  GIT_REPOSITORY https://github.com/pybind/pybind11.git
  GIT_TAG        3e9dfa2866941655c56877882565e7577de6fc7b # v2.12.0
)
FetchContent_MakeAvailable(pybind11)

# 2. Fetch nlohmann_json
FetchContent_Declare(
    json
    URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
    URL_HASH SHA256=d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d
)
FetchContent_MakeAvailable(json)

# 3. Fetch libsndfile
FetchContent_Declare(
  libsndfile
  GIT_REPOSITORY https://github.com/libsndfile/libsndfile.git
  GIT_TAG        72f6af15e8f85157bd622ed45b979025828b7001 # 1.2.2
)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build static libsndfile" FORCE)
set(BUILD_PROGRAMS OFF CACHE BOOL "Don't build libsndfile programs" FORCE)
set(BUILD_EXAMPLES OFF CACHE BOOL "Don't build libsndfile examples" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "Don't build libsndfile tests" FORCE)
set(ENABLE_CPU_CLIP OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(libsndfile)

# 4. Fetch CLI11 (Command Line Argument Parser for C++20)
FetchContent_Declare(
    cli11
    GIT_REPOSITORY https://github.com/CLIUtils/CLI11.git
    GIT_TAG        6c7b07a878ad834957b98d0f9ce1dbe0cb204fc9 # v2.4.2
)
FetchContent_MakeAvailable(cli11)

# 5. Fetch IXWebSocket (Live Network Data Ingestion - Optional Component)
if(SUBQ_ENABLE_WEBSOCKET_INGEST)
    set(USE_TLS ${SUBQ_ENABLE_TLS} CACHE BOOL "Enable TLS/SSL support in IXWebSocket" FORCE)
    set(USE_ZLIB OFF CACHE BOOL "Disable ZLIB in IXWebSocket for low latency raw PCM streaming" FORCE)
    set(USE_WS OFF CACHE BOOL "Do not build IXWebSocket CLI tool" FORCE)

    FetchContent_Declare(
      ixwebsocket
      GIT_REPOSITORY https://github.com/machinezone/IXWebSocket.git
      GIT_TAG        64fae7676bd8fe31f7cb4bcde7a6841892dad65e # v12.0.1
      PATCH_COMMAND  ${CMAKE_COMMAND} -DIX_SOURCE_DIR=<SOURCE_DIR> -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/patch_ixwebsocket.cmake
    )
    FetchContent_MakeAvailable(ixwebsocket)
    add_compile_definitions(SUBQ_ENABLE_WEBSOCKET_INGEST=1)
    set(WEBSOCKET_SRC src/network_ingest.cpp)
    set(WEBSOCKET_LIB ixwebsocket::ixwebsocket)
else()
    set(WEBSOCKET_SRC "")
    set(WEBSOCKET_LIB "")
endif()

# Include directories
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# Define core library
set(SRC_FILES
    src/sha256.cpp
    src/audio_ingest.cpp
    src/arena.cpp
    src/kernels/feature_map.cpp
    src/kernels/attention_forward.cpp
    src/kernels/attention_backward.cpp
    src/engine.cpp
    src/safetensors.cpp
    ${WEBSOCKET_SRC}
)

if(GPU_BACKEND STREQUAL "HIP")
    set_source_files_properties(src/arena.cpp src/kernels/feature_map.cpp src/kernels/attention_forward.cpp src/kernels/attention_backward.cpp PROPERTIES LANGUAGE HIP)
elseif(GPU_BACKEND STREQUAL "CUDA")
    set_source_files_properties(src/arena.cpp src/kernels/feature_map.cpp src/kernels/attention_forward.cpp src/kernels/attention_backward.cpp PROPERTIES LANGUAGE CUDA)
endif()

set_source_files_properties(src/kernels/feature_map.cpp src/kernels/attention_forward.cpp src/kernels/attention_backward.cpp
    PROPERTIES COMPILE_OPTIONS "${SUBQ_KERNEL_FAST_MATH}")

add_library(subq_core STATIC ${SRC_FILES})
target_link_libraries(subq_core PUBLIC 
    sndfile 
    nlohmann_json::nlohmann_json 
    ${WEBSOCKET_LIB}
)

if(WIN32)
    target_link_libraries(subq_core PUBLIC ws2_32 crypt32)
endif()

# libFuzzer targets (not part of ctest; run by CI with a time budget)
if(SUBQ_BUILD_FUZZERS)
    set(SUBQ_FUZZ_TARGETS fuzz_safetensors)
    add_executable(fuzz_safetensors tests/fuzz/fuzz_safetensors.cpp)
    target_link_libraries(fuzz_safetensors PRIVATE subq_core)
    if(SUBQ_ENABLE_WEBSOCKET_INGEST)
        add_executable(fuzz_packet tests/fuzz/fuzz_packet.cpp)
        target_link_libraries(fuzz_packet PRIVATE subq_core)
        list(APPEND SUBQ_FUZZ_TARGETS fuzz_packet)
        add_executable(fuzz_listen_url tests/fuzz/fuzz_listen_url.cpp)
        target_link_libraries(fuzz_listen_url PRIVATE subq_core)
        list(APPEND SUBQ_FUZZ_TARGETS fuzz_listen_url)
    endif()
    if(NOT MSVC)
        foreach(fuzz_target IN LISTS SUBQ_FUZZ_TARGETS)
            target_link_options(${fuzz_target} PRIVATE -fsanitize=fuzzer)
        endforeach()
    endif()
endif()

# Standalone Native C++ CLI Binary
if(BUILD_CLI)
    add_executable(subq_cli src/main.cpp)
    target_link_libraries(subq_cli PRIVATE 
        subq_core 
        CLI11::CLI11 
        sndfile 
        nlohmann_json::nlohmann_json
    )
    target_include_directories(subq_cli PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
endif()

# Python Extension Module (_C)
pybind11_add_module(_C python/bindings.cpp)
if(SUBQ_BUILD_FUZZERS AND MSVC)
    # A DLL has no main(), so MSVC links libFuzzer's driver into it and fails on the missing
    # LLVMFuzzerTestOneInput. Build it explicitly (without fuzzing) if needed.
    set_target_properties(_C PROPERTIES EXCLUDE_FROM_ALL ON)
endif()
target_link_libraries(_C PRIVATE subq_core)

if(MSVC)
    target_compile_options(_C PRIVATE /bigobj /EHsc /MP)
else()
    target_compile_options(_C PRIVATE -fPIC)
endif()

# Fallback output directory for direct CMake build when NOT building via scikit-build
if(NOT SKBUILD)
    set_target_properties(_C PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/python/subq_audio"
        LIBRARY_OUTPUT_DIRECTORY_DEBUG "${CMAKE_SOURCE_DIR}/python/subq_audio"
        LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_SOURCE_DIR}/python/subq_audio"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/python/subq_audio"
        RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CMAKE_SOURCE_DIR}/python/subq_audio"
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_SOURCE_DIR}/python/subq_audio"
    )
endif()

install(TARGETS _C DESTINATION subq_audio)

# Unit Tests (Conditional)
if(BUILD_TESTS)
    FetchContent_Declare(
      Catch2
      GIT_REPOSITORY https://github.com/catchorg/Catch2.git
      GIT_TAG        8ac8190e494a381072c89f5e161b92a08d98b37b # v3.5.3
    )
    FetchContent_MakeAvailable(Catch2)

    enable_testing()
    add_executable(test_arena tests/test_arena.cpp)
    target_link_libraries(test_arena PRIVATE subq_core Catch2::Catch2WithMain)

    add_executable(test_attention tests/test_attention.cpp)
    target_link_libraries(test_attention PRIVATE subq_core Catch2::Catch2WithMain)

    add_executable(test_safetensors tests/test_safetensors.cpp)
    target_link_libraries(test_safetensors PRIVATE subq_core Catch2::Catch2WithMain)

    add_executable(test_benchmark_audio tests/benchmark_audio.cpp)
    target_link_libraries(test_benchmark_audio PRIVATE subq_core Catch2::Catch2WithMain)

    if(SUBQ_ENABLE_WEBSOCKET_INGEST)
        add_executable(test_network_ingest tests/test_network_ingest.cpp)
        target_link_libraries(test_network_ingest PRIVATE subq_core Catch2::Catch2WithMain)
    endif()

    include(CTest)
    include(Catch)
    catch_discover_tests(test_arena)
    catch_discover_tests(test_attention)
    catch_discover_tests(test_safetensors)
    catch_discover_tests(test_benchmark_audio)
    if(SUBQ_ENABLE_WEBSOCKET_INGEST)
        catch_discover_tests(test_network_ingest)
    endif()
endif()
