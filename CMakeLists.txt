cmake_minimum_required(VERSION 3.25)

# ==============================================================================
# 0. COMPILER PATHS (MUST APPEAR BEFORE THE PROJECT COMMAND!)
# ==============================================================================
set(CMAKE_C_COMPILER "C:/msys64/clang64/bin/clang.exe")
set(CMAKE_CXX_COMPILER "C:/msys64/clang64/bin/clang++.exe")

# Projekt-Initialisierung
project(neural-net.cpp VERSION 0.0.1 LANGUAGES C CXX)

# Force the use of ccache, if available
find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
    set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
    set(CMAKE_C_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
    message(STATUS "ccache active: ${CCACHE_PROGRAM}")
endif()

# ==============================================================================
# 1. MSVC UTF-8 Enforcement (Globally) + Compiler Flags & Warning Suppression
# ==============================================================================
if(MSVC)
    add_compile_options(/utf-8)
    add_compile_options(/Zc:trigraphs-) # disables trigraphs in MSVC
else()
    add_compile_options(-Wno-trigraphs)	# suppresses the warning in Clang & GCC
endif()

# ==============================================================================
# 2. STRICT LANGUAGE STANDARDS (ENFORCED GLOBALLY WITH CACHE)
# ==============================================================================
# Forces absolutely every subfolder (incl. GGML) to use C17 and C++23.
set(CMAKE_C_STANDARD 17 CACHE STRING "C standard" FORCE)
set(CMAKE_C_STANDARD_REQUIRED ON CACHE BOOL "C standard required" FORCE)
set(CMAKE_C_EXTENSIONS OFF CACHE BOOL "C extensions off" FORCE)

set(CMAKE_CXX_STANDARD 23 CACHE STRING "C++ standard" FORCE)
set(CMAKE_CXX_STANDARD_REQUIRED ON CACHE BOOL "C++ standard required" FORCE)
set(CMAKE_CXX_EXTENSIONS OFF CACHE BOOL "C++ extensions off" FORCE)

# ==============================================================================
# 3. BUILD TYPE, CONFIGURATION & STANDARD LIBRARY (-stdlib=libc++)
# ==============================================================================
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()

message(STATUS "Current Build Type: ${CMAKE_BUILD_TYPE}")

# Build-specific flags
if(CMAKE_BUILD_TYPE STREQUAL "Release")
	# RELEASE: Aggressive hardware optimizations & LTO ONLY for Release
    set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -DNDEBUG")
    set(CMAKE_C_FLAGS_RELEASE "-O3 -march=native -DNDEBUG")
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)
else()
	# DEBUG: Explicitly turn off LTO for Debug so CodeLLDB sees all symbols clean
    set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g")
    set(CMAKE_C_FLAGS_DEBUG "-O0 -g")
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION OFF)
	# LLVM libc++ for MSYS2 Clang64
	set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -stdlib=libc++")
	set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -stdlib=libc++ -lc++abi")
endif()

# Export compile_commands.json for clangd (IntelliSense in VS Code)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Central output folder (ends up in build/bin/ or build_debug/bin/)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# ==============================================================================
# 4. MY OWN PROJECT (neural-net.cpp)
# ==============================================================================
set(NEURAL-NET.CPP_SOURCES
    src/main.cpp
	src/net.cpp
)

set(NEURAL-NET.CPP_HEADERS
	include/net.hpp
	include/random_device.hpp
)

# Create executable
add_executable(neural-net.cpp
    ${NEURAL-NET.CPP_SOURCES}
    ${NEURAL-NET.CPP_HEADERS}
)

# Defines the project path as a preprocessor macro for the C++ compiler
target_compile_definitions(neural-net.cpp PRIVATE
	APP_NAME="${PROJECT_NAME}"
    APP_VERSION="${PROJECT_VERSION}"
	# PROJECT_ROOT_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
	"PROJECT_ROOT_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}\""
)

# Custom include paths for your project
target_include_directories(neural-net.cpp PRIVATE
    include
)
