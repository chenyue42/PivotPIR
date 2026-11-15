cmake_minimum_required(VERSION 3.13)

# Set build type to Benchmark if not specified
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Benchmark)
endif()

# Compiler picked up from PATH. Load the desired toolchain before running
# cmake (e.g. `module load gcc/13.3.0`). Override with -DCMAKE_CXX_COMPILER=...
# if you want to pin a specific binary.

# Ask every target in this project to compile as C++20
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)   # fail if the compiler can't do C++20
set(CMAKE_CXX_EXTENSIONS  OFF)        # use -std=c++20, not gnu++20


# Option to enable Intel HEXL optimizations. Default is ON.
# HEXL is a required dependency: the NTT and element-wise modular kernels call
# it directly. It is portable itself -- every kernel has a native C++
# implementation chosen at runtime when AVX-512 is absent, and upstream tests
# cover Linux and macOS -- so portability work belongs in the AVX guards of
# THIS repo's own kernels (see the NOAVX option below), not in removing HEXL.
option(USE_HEXL "Enable Intel HEXL (required; kept as an option for clarity)" ON)
if (NOT USE_HEXL)
    message(FATAL_ERROR "USE_HEXL=OFF is unsupported: the library kernels call "
            "HEXL directly. HEXL itself builds without AVX-512 (native C++ "
            "fallbacks, Linux and macOS); install it and keep USE_HEXL=ON.")
endif()
message(STATUS "HEXL support enabled.")
# Where HEXL is looked for, in this order: -DHEXL_DIR=<prefix>/lib/cmake/hexl-<version>,
# then third_party/hexl inside this repository (scripts/get_hexl.sh builds it
# there), then CMake's standard search path.
if(NOT DEFINED HEXL_DIR)
    file(GLOB HEXL_LOCAL_CONFIGS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/hexl/lib*/cmake/hexl-*")
    if(HEXL_LOCAL_CONFIGS)
        list(GET HEXL_LOCAL_CONFIGS 0 HEXL_DIR)
    endif()
endif()
find_package(HEXL QUIET)
if(NOT HEXL_FOUND)
    message(FATAL_ERROR "Intel HEXL was not found. Run scripts/get_hexl.sh, or pass "
            "-DHEXL_DIR=<prefix>/lib/cmake/hexl-<version> for an existing installation.")
endif()
message(STATUS "HEXL found at: ${HEXL_DIR}")


set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -D_DEBUG")
set(IS_BENCHMARK_BUILD CMAKE_BUILD_TYPE STREQUAL "Benchmark")
if (${IS_BENCHMARK_BUILD})
    add_compile_definitions(_BENCHMARK)
    # Extreme performance: strip all assert() in the optimized benchmark build
    # (asserts stay live in Debug). Tests use CHECK/throw, not assert, so they
    # keep their teeth regardless.
    add_compile_definitions(NDEBUG)
endif ()
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
project(PivotPIR)

# Host-tuned optimization flags. -march=native exists only on x86; on other
# architectures (e.g. Apple Silicon ARM) the compiler's default target is
# already the host, so no arch flag is added there. CMAKE_SYSTEM_PROCESSOR is
# only known after project(), so this block must stay below it: read earlier it
# is empty, the x86 branch is skipped, and every AVX-512 kernel guarded by
# __AVX512F__ compiles out.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set(ARCH_FLAGS "-march=native -mtune=native")
else()
    set(ARCH_FLAGS "")
endif()
set(CMAKE_CXX_FLAGS "-O3 ${ARCH_FLAGS}")

# Narrower instruction sets, for testing the fallback kernels on a wider host.
# These come after -march=native on the command line, so they win. They must
# stay below project() for the same reason as ARCH_FLAGS: before it,
# CMAKE_SYSTEM_PROCESSOR is empty and NOAVX would silently do nothing.
option(NOAVX512 "Disable AVX-512" OFF)
option(NOAVX2 "Disable AVX2" OFF)
option(NOAVX "Disable AVX entirely (baseline x86-64; exercises every scalar fallback)" OFF)
if (NOAVX512)
    message("Disabling AVX-512")
    add_compile_options(-mno-avx512f)
endif()
if (NOAVX2)
    message("Disabling AVX2")
    add_compile_options(-mno-avx2)
endif()
if (NOAVX)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
        message("Disabling AVX entirely (baseline x86-64)")
        add_compile_options(-mno-avx -mno-avx2 -mno-avx512f)
    else()
        message(STATUS "NOAVX requested on a non-x86 host: nothing to disable")
    endif()
endif()

# Add perf when building in Debug mode (-pg: Linux/x86 profiling builds).
if (CMAKE_BUILD_TYPE MATCHES Debug)
    set(CMAKE_CXX_FLAGS "-O2 -pg ${ARCH_FLAGS}")
endif()

# Automatically find all source files in src/
file(GLOB_RECURSE SRC_FILES src/*.cpp)
add_executable(PivotPIR ${SRC_FILES})

# Link HEXL if enabled
if (USE_HEXL AND HEXL_FOUND)
    target_link_libraries(PivotPIR PUBLIC HEXL::hexl)
endif()

# OpenSSL libcrypto backs the cryptographic RNG (rng::Csprng, ChaCha20).
find_package(OpenSSL REQUIRED)
target_link_libraries(PivotPIR PUBLIC OpenSSL::Crypto)

# Include directories
target_include_directories(PivotPIR PUBLIC src/includes src/tests)
