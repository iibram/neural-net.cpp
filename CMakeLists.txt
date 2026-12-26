cmake_minimum_required(VERSION 3.25)

project(neural_net VERSION 0.0.1 LANGUAGES C CXX)

# Optional: ccache, if available
find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
    set(CMAKE_C_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
    set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
    message(STATUS "ccache active: ${CCACHE_PROGRAM}")
endif()

# ==============================================================================
# 1. Language Standards (C++23 bevorzugt, C++20 Fallback)
# ==============================================================================
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

include(CheckCXXCompilerFlag)
set(NEURAL_NET_CXX_FEATURE "cxx_std_20")

if(MSVC)
    check_cxx_compiler_flag("/std:c++23" COMPILER_SUPPORTS_CXX23)
    if(COMPILER_SUPPORTS_CXX23)
        set(NEURAL_NET_CXX_FEATURE "cxx_std_23")
    endif()
else()
    check_cxx_compiler_flag("-std=c++23" COMPILER_SUPPORTS_CXX23)
    if(COMPILER_SUPPORTS_CXX23)
        set(NEURAL_NET_CXX_FEATURE "cxx_std_23")
    endif()
endif()

set(CMAKE_CXX_STANDARD_REQUIRED OFF)
set(CMAKE_CXX_EXTENSIONS OFF)

# ==============================================================================
# 2. Build Type & Output Paths
# ==============================================================================
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()

message(STATUS "Current Build Type: ${CMAKE_BUILD_TYPE}")

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# LTO only in release builds (keeps debug builds clean for CodeLLDB/GDB)
include(CheckIPOSupported)
check_ipo_supported(RESULT IPO_SUPPORTED OUTPUT IPO_ERROR)
if(IPO_SUPPORTED)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_DEBUG OFF)
endif()

# ==============================================================================
# 3. Target & Sources
# ==============================================================================
set(NEURAL_NET_SOURCES
    src/main.cpp
    src/net.cpp
)

set(NEURAL_NET_HEADERS
    include/net.hpp
    include/random_device.hpp
)

add_executable(neural_net
    ${NEURAL_NET_SOURCES}
    ${NEURAL_NET_HEADERS}
)

set_target_properties(neural_net PROPERTIES
    OUTPUT_NAME "neural-net.cpp"
)

target_compile_features(neural_net PRIVATE "${NEURAL_NET_CXX_FEATURE}")

target_include_directories(neural_net PRIVATE
    include
)

target_compile_definitions(neural_net PRIVATE
    APP_NAME="neural-net.cpp"
    APP_VERSION="${PROJECT_VERSION}"
    "PROJECT_ROOT_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}\""
)

# ==============================================================================
# 4. Central Compiler Flags (MSVC vs. GCC/Clang/MinGW)
# ==============================================================================
if(MSVC)
    target_compile_options(neural_net PRIVATE
        /utf-8
        /Zc:trigraphs-
        $<$<CONFIG:Release>:/O2 /DNDEBUG>
        $<$<CONFIG:Debug>:/Od /Zi>
    )
else()
    target_compile_options(neural_net PRIVATE
        -Wno-trigraphs
        $<$<CONFIG:Release>:-O3 -march=native -DNDEBUG>
        $<$<CONFIG:Debug>:-O0 -g>
    )
endif()