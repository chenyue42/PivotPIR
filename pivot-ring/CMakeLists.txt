cmake_minimum_required(VERSION 3.13)
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Benchmark)
endif()
project(PivotRing CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# The same flags as PivotPIR's own build.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set(ARCH_FLAGS "-march=native -mtune=native")
endif()
set(CMAKE_CXX_FLAGS "-O3 ${ARCH_FLAGS}")
if (CMAKE_BUILD_TYPE STREQUAL "Benchmark")
    add_compile_definitions(_BENCHMARK NDEBUG)
endif()

# HEXL must be built for the machine that runs the binary. It is looked for in
# this order: -DHEXL_DIR=<prefix>/lib/cmake/hexl-<version>, then third_party/hexl
# at the top of the repository (scripts/get_hexl.sh builds it there), then
# CMake's standard search path.
if(NOT DEFINED HEXL_DIR)
    file(GLOB HEXL_LOCAL_CONFIGS "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/hexl/lib*/cmake/hexl-*")
    if(HEXL_LOCAL_CONFIGS)
        list(GET HEXL_LOCAL_CONFIGS 0 HEXL_DIR)
    endif()
endif()
find_package(HEXL QUIET)
if(NOT HEXL_FOUND)
    message(FATAL_ERROR "Intel HEXL was not found. Run scripts/get_hexl.sh, or pass "
            "-DHEXL_DIR=<prefix>/lib/cmake/hexl-<version> for an existing installation.")
endif()
find_package(OpenSSL REQUIRED)

# The PivotPIR library, from the top of the repository, unmodified. Its own
# CMake builds one test executable, so the library sources are compiled here.
get_filename_component(PIVOTPIR_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
if (NOT EXISTS ${PIVOTPIR_DIR}/src/includes/params.h)
    message(FATAL_ERROR "The PivotPIR sources were not found in ${PIVOTPIR_DIR}")
endif()
file(GLOB PIVOTPIR_SOURCES ${PIVOTPIR_DIR}/src/lib/*.cpp)
add_library(pivotpir STATIC ${PIVOTPIR_SOURCES})
target_include_directories(pivotpir PUBLIC ${PIVOTPIR_DIR}/src/includes)
target_link_libraries(pivotpir PUBLIC HEXL::hexl OpenSSL::Crypto)

# Pivot-Ring: the library layer and the test and benchmark executable.
add_library(pivotring STATIC src/client.cpp src/server.cpp src/ring_kernels.cpp)
target_include_directories(pivotring PUBLIC src)
target_link_libraries(pivotring PUBLIC pivotpir)

file(GLOB TEST_SOURCES src/tests/*.cpp)
add_executable(PivotRing src/main.cpp ${TEST_SOURCES})
target_link_libraries(PivotRing PRIVATE pivotring)
