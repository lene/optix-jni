cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(optixjni LANGUAGES CXX)

# Export compile commands for clang-tidy and IDE tooling
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Suppress verbose install messages
set(CMAKE_INSTALL_MESSAGE LAZY)

#=============================================================================
# Detect CUDA Availability (REQUIRED)
#=============================================================================
include(CheckLanguage)
check_language(CUDA)

if(NOT CMAKE_CUDA_COMPILER)
  message(WARNING "CUDA compiler not found — building stub target only (Scala-only CI mode)")
  find_package(JNI REQUIRED)
  add_library(optixjni SHARED)
  target_sources(optixjni PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/stub_no_cuda.cpp)
  target_include_directories(optixjni PRIVATE ${JNI_INCLUDE_DIRS})
  install(TARGETS optixjni DESTINATION .)
  return()
endif()

# CUDA architectures for NVIDIA GPUs
# IMPORTANT: Must be set BEFORE enable_language(CUDA)
#
# Build a "fat binary" containing native code for multiple architectures
# plus PTX for forward compatibility. CUDA runtime automatically selects
# the best version for the actual GPU at runtime.
#
# Architectures included:
# - 75-real: Turing   (RTX 20xx, Tesla T4, 2018)
# - 86-real: Ampere   (RTX 30xx, A100, 2020)
# - 89-real: Ada      (RTX 40xx, L40, 2022)
# - 75-virtual: PTX intermediate code for forward compatibility with future GPUs
#
# NOTE: Maxwell (compute_52, 2014) is NOT supported - removed in CUDA 12.0+
# That architecture is over a decade old. Do not re-add it.
# Minimum supported: Turing (compute_75, 2018) - 7 years old is reasonable.
set(CMAKE_CUDA_ARCHITECTURES "75-real;86-real;89-real;75-virtual")

enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Find CUDA Toolkit (REQUIRED)
#
# Pinned to the CUDA 13.x major version. Published artifacts link the CUDA runtime
# (libcudart.so.<major>); the consuming Menger project standardized on CUDA 13 (driver
# >= 580.65). Building against a different major would silently change the runtime ABI
# and the minimum driver requirement of every downstream release. Fail loudly instead.
find_package(CUDAToolkit 13.0 REQUIRED)
if(CUDAToolkit_VERSION VERSION_LESS 13.0 OR CUDAToolkit_VERSION VERSION_GREATER_EQUAL 14.0)
  message(FATAL_ERROR
    "optix-jni pins CUDA Toolkit to the 13.x major version for a reproducible runtime ABI "
    "(libcudart.so.13). Found ${CUDAToolkit_VERSION}. Install a CUDA 13.x toolkit or update "
    "this pin deliberately together with the downstream minimum-driver documentation.")
endif()
message(STATUS "✓ CUDA enabled: ${CUDAToolkit_VERSION} (${CMAKE_CUDA_COMPILER})")

#=============================================================================
# Detect OptiX Availability (REQUIRED)
#=============================================================================
# OptiX SDK paths - check in order of preference:
# 1. CMake variable: -DOptiX_INSTALL_DIR=/custom/path
# 2. Environment variable: OPTIX_ROOT
# 3. Common installation locations

if(NOT DEFINED OptiX_INSTALL_DIR)
  if(DEFINED ENV{OPTIX_ROOT})
    set(OptiX_INSTALL_DIR "$ENV{OPTIX_ROOT}")
    message(STATUS "Using OptiX from OPTIX_ROOT: ${OptiX_INSTALL_DIR}")
  else()
    # Try common locations (check specific common paths first, then glob patterns)
    set(OPTIX_COMMON_PATHS
      "/usr/local/optix"
      "/opt/optix"
      "/usr/local/OptiX"
    )

    # Check specific common paths
    foreach(PATH ${OPTIX_COMMON_PATHS})
      if(EXISTS "${PATH}/include/optix.h")
        set(OptiX_INSTALL_DIR "${PATH}")
        message(STATUS "Found OptiX at: ${OptiX_INSTALL_DIR}")
        break()
      endif()
    endforeach()

    # If not found in common paths, try glob patterns for versioned SDK directories
    if(NOT DEFINED OptiX_INSTALL_DIR)
      file(GLOB OPTIX_CANDIDATES
        "/usr/local/NVIDIA-OptiX-SDK-*"
        "/opt/NVIDIA-OptiX-SDK-*"
        "$ENV{HOME}/NVIDIA-OptiX-SDK-*"
        "$ENV{HOME}/Downloads/NVIDIA-OptiX-SDK-*"
      )
      if(OPTIX_CANDIDATES)
        # Sort in descending order to get highest version first
        list(SORT OPTIX_CANDIDATES ORDER DESCENDING)
        list(GET OPTIX_CANDIDATES 0 OptiX_INSTALL_DIR)
        message(STATUS "Auto-detected OptiX at: ${OptiX_INSTALL_DIR}")
      else()
        message(FATAL_ERROR "OptiX SDK not found. Set OPTIX_ROOT environment variable or use -DOptiX_INSTALL_DIR=/path/to/sdk")
      endif()
    endif()
  endif()
endif()

set(OptiX_INCLUDE_DIR "${OptiX_INSTALL_DIR}/include")

# Verify OptiX installation (REQUIRED)
if(NOT EXISTS "${OptiX_INCLUDE_DIR}/optix.h")
  message(FATAL_ERROR "OptiX header not found at ${OptiX_INCLUDE_DIR}/optix.h. Set OPTIX_ROOT environment variable or use -DOptiX_INSTALL_DIR=/path/to/sdk")
endif()

message(STATUS "✓ OptiX enabled: ${OptiX_INSTALL_DIR}")

# Extract OptiX version from SDK path and warn about version 8.0
string(REGEX MATCH "SDK-([0-9]+)\\.([0-9]+)" OPTIX_VERSION_MATCH "${OptiX_INSTALL_DIR}")
if(CMAKE_MATCH_1)
  set(OPTIX_MAJOR_VERSION ${CMAKE_MATCH_1})
  set(OPTIX_MINOR_VERSION ${CMAKE_MATCH_2})
  message(STATUS "  OptiX Version:  ${OPTIX_MAJOR_VERSION}.${OPTIX_MINOR_VERSION}")

  if(OPTIX_MAJOR_VERSION LESS 9)
    message(WARNING "")
    message(WARNING "═══════════════════════════════════════════════════════")
    message(WARNING "OptiX SDK ${OPTIX_MAJOR_VERSION}.${OPTIX_MINOR_VERSION} detected - COMPATIBILITY WARNING")
    message(WARNING "═══════════════════════════════════════════════════════")
    message(WARNING "OptiX ${OPTIX_MAJOR_VERSION}.x is NOT compatible with modern NVIDIA drivers (580.x+)")
    message(WARNING "Driver 580.x+ includes OptiX 9.0 runtime - version mismatch")
    message(WARNING "will cause CUDA error 718 ('invalid program counter')")
    message(WARNING "")
    message(WARNING "Download OptiX SDK 9.0+ from:")
    message(WARNING "https://developer.nvidia.com/optix")
    message(WARNING "═══════════════════════════════════════════════════════")
    message(WARNING "")
  endif()
endif()

#=============================================================================
# Find JNI (always required)
#=============================================================================
find_package(JNI REQUIRED)
message(STATUS "✓ JNI: ${JNI_INCLUDE_DIRS}")

# Generated JNI headers (sbt JniJavah, passed as -DJAVAH_INCLUDE_DIR): the JNI .cpp files
# #include these so a Scala @native / C++ signature mismatch becomes a compile error
# (Sprint 35 Task 1.4).
if(DEFINED JAVAH_INCLUDE_DIR)
  include_directories(${JAVAH_INCLUDE_DIR})
  message(STATUS "✓ Generated JNI headers: ${JAVAH_INCLUDE_DIR}")
else()
  message(WARNING "JAVAH_INCLUDE_DIR not set — JNI signature checks disabled for this build")
endif()

#=============================================================================
# Build Configuration Summary
#=============================================================================
message(STATUS "")
message(STATUS "========================================")
message(STATUS "OptiX JNI Build Configuration:")
message(STATUS "  CUDA Version:   ${CUDAToolkit_VERSION}")
message(STATUS "  OptiX SDK:      ${OptiX_INSTALL_DIR}")
message(STATUS "========================================")
message(STATUS "")

#=============================================================================
# stb_image (header-only, MIT) — HDR texture loading
#=============================================================================
# Pinned (optix-jni#119): every build and every published artifact compiles the same reviewed
# stb_image. Commit 9600522 of 2026-11-12 (stb_image v2.32), the one the HDR hardening of
# optix-jni#103 was tested against. Bump deliberately; also update PROVENANCE.yaml.
include(FetchContent)
FetchContent_Declare(stb
    GIT_REPOSITORY https://github.com/nothings/stb.git
    GIT_TAG        9600522de53973336fa033a289858a4354cbb04c
)
FetchContent_MakeAvailable(stb)

#=============================================================================
# Compile PTX Shaders
#=============================================================================
add_library(optix_shaders OBJECT
    shaders/optix_shaders.cu
)

target_include_directories(optix_shaders PRIVATE
    ${OptiX_INCLUDE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# OptiX PTX shaders can only target ONE architecture at a time
# Use virtual architecture (PTX) for forward compatibility
#
# Using virtual architecture 75 for PTX intermediate representation
# JIT-compiled at runtime for forward compatibility with any GPU >= sm_75
# (covers T4/g4dn=sm_75, A10G/g5=sm_86, H100=sm_90, etc.)
set_target_properties(optix_shaders PROPERTIES
    CUDA_PTX_COMPILATION ON
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES "75-virtual"
)

# Custom-geometry SPI test fixture (Task 1.1d): a minimal external primitive
# compiled to its OWN PTX module, used by CustomGeometrySpiSuite to regression-
# test the managed-pipeline registration path.
add_library(spi_test_stub_shaders OBJECT
    shaders/spi_test_stub.cu
)
target_include_directories(spi_test_stub_shaders PRIVATE
    ${OptiX_INCLUDE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
set_target_properties(spi_test_stub_shaders PROPERTIES
    CUDA_PTX_COMPILATION ON
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES "75-virtual"
)

#=============================================================================
# Main JNI Library
#=============================================================================
add_library(optixjni SHARED
    OptiXContext.cpp
    OptiXWrapper.cpp
    SceneParameters.cpp
    RenderConfig.cpp
    PipelineManager.cpp
    BufferManager.cpp
    DenoiserManager.cpp
    CausticsRenderer.cpp
    HdrLoader.cpp
    JNIBindings.cpp
    OptiXApiBindings.cpp
    project4d.cu
    denoise_postprocess.cu
    stb_image_impl.cpp
)

target_include_directories(optixjni PRIVATE
    ${JNI_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CUDAToolkit_INCLUDE_DIRS}
    ${OptiX_INCLUDE_DIR}
    ${stb_SOURCE_DIR}
)

target_link_libraries(optixjni PRIVATE
    CUDA::cuda_driver
    CUDA::cudart
)

#=============================================================================
# Installation
#=============================================================================
install(TARGETS optixjni LIBRARY DESTINATION .)

# Install PTX files
install(FILES "${CMAKE_BINARY_DIR}/CMakeFiles/optix_shaders.dir/shaders/optix_shaders.ptx"
        DESTINATION .
        RENAME "optix_shaders.ptx"
)

# SPI test-fixture stub PTX (Task 1.1d)
install(FILES "${CMAKE_BINARY_DIR}/CMakeFiles/spi_test_stub_shaders.dir/shaders/spi_test_stub.ptx"
        DESTINATION .
        RENAME "spi_test_stub.ptx"
)

# Cylinder programs are now included in optix_shaders.ptx via hit_cylinder.cu

# Set output directory for development
set_target_properties(optixjni PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
# Set SONAME so the dynamic linker can match this library by name when
# libmengergeometry.so lists it as DT_NEEDED, regardless of the file path
# from which liboptixjni.so was loaded (e.g. a JVM temp file).
target_link_options(optixjni PRIVATE "LINKER:-soname,liboptixjni.so")

#=============================================================================
# Google Test for Unit Tests
#=============================================================================
# Only build tests if this is the main project or explicitly requested
option(BUILD_OPTIX_TESTS "Build OptiX unit tests" ON)

if(BUILD_OPTIX_TESTS)
    include(FetchContent)
    FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/release-1.12.1.zip
        URL_HASH SHA256=24564e3b712d3eb30ac9a85d92f7d720f60cc0173730ac166f27dda7fed76cb2
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )

    # For Windows: Prevent overriding the parent project's compiler/linker settings
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)

    FetchContent_MakeAvailable(googletest)

    enable_testing()

    # Create test executable
    add_executable(optixcontext_test
        tests/OptiXContextTest.cpp
        tests/EnvMapCDFTest.cpp
        tests/HdrLoaderTest.cpp  # Radiance .hdr loader: size cap and truncation (optix-jni#103), host-only
        tests/CustomGeometryRegistryTest.cpp  # SPI (Task 1.1a) runtime type-id allocator
        tests/MaterialPayloadTest.cpp  # F2 packed-material layout fitness (Sprint 35 Task 3.1)
        tests/VectorMathTest.cpp  # reflect() formula, host-testable (Sprint 36 H3.2)
        tests/EnvMapMappingTest.cpp  # env-map uv <-> direction shared by background and IBL (optix-jni#112)
        tests/TraceDepthPackingTest.cpp  # payload 3 layout: bounce, nesting, ray weight (optix-jni#118), host-testable
        tests/SpectralColorTest.cpp  # mean of the hero-wavelength tint is white (optix-jni#126), host-testable
        tests/LaunchFailureFormatTest.cpp  # launch-failure messages, host-testable
        tests/ContextLostTest.cpp  # sticky CUDA error latch (optix-jni#73), host-testable
        tests/AllocationFaultsTest.cpp  # allocation fault-injection counter, host-testable
        tests/NestedDagTest.cpp  # nested-IAS DAG validation and traversals (lene/menger#210), host-testable
        tests/OcclusionRaysTest.cpp  # which scenes may end occlusion rays at the first hit (optix-jni#145), host-testable
        tests/optix_function_table.cpp  # Define optix function table for tests
        OptiXContext.cpp  # Need to compile OptiXContext again for tests
        HdrLoader.cpp  # Under test by HdrLoaderTest
        stb_image_impl.cpp  # stb_image, with the dimension cap HdrLoaderTest checks
    )

    target_include_directories(optixcontext_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${stb_SOURCE_DIR}
        ${CUDAToolkit_INCLUDE_DIRS}
        ${OptiX_INCLUDE_DIR}
    )

    target_link_libraries(optixcontext_test PRIVATE
        gtest
        CUDA::cuda_driver
        CUDA::cudart
    )

    # Host-only target for the Radiance loader: no CUDA or OptiX, so it can run under the
    # sanitizers. HdrLoaderTest also runs inside optixcontext_test above; this target exists for
    #   cmake -S src/main/native -B build-asan -DOPTIX_SANITIZE=ON
    #   cmake --build build-asan --target hdr_loader_test ; ./build-asan/hdr_loader_test
    option(OPTIX_SANITIZE "Build hdr_loader_test with AddressSanitizer and UBSan" OFF)
    add_executable(hdr_loader_test
        tests/HdrLoaderTest.cpp
        HdrLoader.cpp
        stb_image_impl.cpp
    )
    target_include_directories(hdr_loader_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${stb_SOURCE_DIR}
    )
    target_link_libraries(hdr_loader_test PRIVATE gtest gtest_main)
    if(OPTIX_SANITIZE)
        set(OPTIX_SANITIZER_FLAGS -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_compile_options(hdr_loader_test PRIVATE ${OPTIX_SANITIZER_FLAGS})
        target_link_options(hdr_loader_test PRIVATE ${OPTIX_SANITIZER_FLAGS})
        target_compile_definitions(hdr_loader_test PRIVATE OPTIX_SANITIZE)  # the test skips timing
    endif()
    # One CTest entry: gtest_discover_tests would clash with optixcontext_test's HdrLoaderTest.*
    add_test(NAME hdr_loader_test COMMAND hdr_loader_test)

    # Discover and register tests with CTest
    # PRE_TEST defers test discovery to run time, avoiding failures on hosts
    # where libcuda.so.1 is absent (e.g. non-GPU CI runners).
    include(GoogleTest)
    gtest_discover_tests(optixcontext_test DISCOVERY_MODE PRE_TEST)

    message(STATUS "✓ Google Test enabled for OptiXContext unit tests")
endif()
