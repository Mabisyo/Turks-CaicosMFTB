cmake_minimum_required(VERSION 3.20)
project(etf_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(MSVC)
  add_compile_options(/W4 /O2)
else()
  add_compile_options(-Wall -Wextra -Wpedantic -O3)
endif()

find_package(Python 3.9 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

add_library(etf_core_lib STATIC
  src/indicators.cpp
  src/stats.cpp
  src/stochastic.cpp
  src/order_book.cpp
  src/risk.cpp
  src/oms.cpp
  src/execution.cpp
)
target_include_directories(etf_core_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

pybind11_add_module(etf_core bindings/pybind_module.cpp)
target_link_libraries(etf_core PRIVATE etf_core_lib)
target_compile_definitions(etf_core PRIVATE PYBIND11_DETAILED_ERROR_MESSAGES=1)

# Native unit tests (no Python dependency beyond the interpreter needed by CMake).
add_executable(etf_core_tests tests/test_core.cpp)
target_link_libraries(etf_core_tests PRIVATE etf_core_lib)
if(MINGW)
  # Statically link the GCC runtime so the extension and test binary do not
  # depend on MSYS2 DLLs being on PATH (and survive App Control policies that
  # block loading DLLs from user-writable toolchain directories).
  target_link_options(etf_core PRIVATE -static-libgcc -static-libstdc++ -static)
  target_link_options(etf_core_tests PRIVATE -static-libgcc -static-libstdc++ -static)
endif()
enable_testing()
add_test(NAME etf_core_tests COMMAND etf_core_tests)
