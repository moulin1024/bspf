# SPDX-License-Identifier: GPL-3.0-or-later
cmake_minimum_required(VERSION 3.20)
project(bspf_cpp VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(BSPF_TESTS "Build the C++ tests" ON)
option(BSPF_NATIVE "Compile for the host CPU (-march=native / -mcpu=native)" ON)
option(BSPF_BLAS "Use CBLAS dgemm / BLAS (Accelerate, OpenBLAS, ...) if found" ON)
option(BSPF_BUILD_UNIFORM "Build bspf::uniform (requires FFTW3)" ON)
option(BSPF_BUILD_SEM "Build bspf::sem (no FFTW3 or Boost required)" ON)

find_package(Eigen3 REQUIRED NO_MODULE)
find_package(Threads REQUIRED)

set(_bspf_have_cblas OFF)
set(_bspf_blas_libs "")
if(BSPF_BLAS)
  if(NOT APPLE AND NOT DEFINED BLA_VENDOR)
    set(BLA_VENDOR OpenBLAS)
    find_package(BLAS QUIET)
    if(NOT BLAS_FOUND)
      unset(BLA_VENDOR)
      find_package(BLAS)
    endif()
  else()
    find_package(BLAS)
  endif()
  if(BLAS_FOUND)
    include(CheckCXXSourceCompiles)
    set(CMAKE_REQUIRED_LIBRARIES ${BLAS_LIBRARIES})
    check_cxx_source_compiles("
      extern \"C\" void cblas_dgemm(int, int, int, int, int, int, double, const double*, int,
                                     const double*, int, double, double*, int);
      int main() { double a = 2, b = 3, c = 0; cblas_dgemm(102, 111, 111, 1, 1, 1, 1.0, &a, 1, &b, 1, 0.0, &c, 1);
                   return c == 6 ? 0 : 1; }" BSPF_HAVE_CBLAS)
    unset(CMAKE_REQUIRED_LIBRARIES)
    if(BSPF_HAVE_CBLAS)
      set(_bspf_have_cblas ON)
      set(_bspf_blas_libs ${BLAS_LIBRARIES})
    endif()
  endif()
endif()
message(STATUS "bspf: CBLAS dgemm ${_bspf_have_cblas}")

set(_bspf_native_flag "")
if(BSPF_NATIVE)
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag(-march=native HAS_MARCH_NATIVE)
  check_cxx_compiler_flag(-mcpu=native HAS_MCPU_NATIVE)
  if(HAS_MARCH_NATIVE)
    set(_bspf_native_flag -march=native)
  elseif(HAS_MCPU_NATIVE)
    set(_bspf_native_flag -mcpu=native)
  endif()
endif()

# ---- bspf::core (zero FFTW, zero Boost) ----
add_library(bspf_core STATIC
  src/core/parallel.cpp
  src/core/bspline.cpp
  src/core/quadrature.cpp
  src/core/geometry.cpp
  src/core/tensor_solver.cpp
)
add_library(bspf::core ALIAS bspf_core)
target_include_directories(bspf_core PUBLIC include)
target_link_libraries(bspf_core PUBLIC Eigen3::Eigen Threads::Threads)
target_compile_options(bspf_core PRIVATE -Wall -Wextra)
if(_bspf_native_flag)
  target_compile_options(bspf_core PUBLIC ${_bspf_native_flag})
endif()
if(_bspf_have_cblas)
  target_link_libraries(bspf_core PUBLIC ${_bspf_blas_libs})
  target_compile_definitions(bspf_core PRIVATE BSPF_HAVE_CBLAS)
endif()

# ---- bspf::uniform (uniform-grid FFT-BSPF) ----
if(BSPF_BUILD_UNIFORM)
  find_path(FFTW3_INCLUDE_DIR fftw3.h REQUIRED)
  find_library(FFTW3_LIBRARY fftw3 REQUIRED)
  find_library(FFTW3F_LIBRARY fftw3f)

  add_library(bspf_uniform STATIC
    src/uniform/endpoints.cpp
    src/uniform/fft.cpp
    src/uniform/line.cpp
    src/uniform/op.cpp
    src/uniform/galerkin_line.cpp
    src/uniform/grid.cpp
    src/uniform/solver.cpp
    src/uniform/mapped.cpp
    src/uniform/multipatch.cpp
  )
  add_library(bspf::uniform ALIAS bspf_uniform)
  target_include_directories(bspf_uniform PUBLIC ${FFTW3_INCLUDE_DIR})
  target_link_libraries(bspf_uniform PUBLIC bspf_core ${FFTW3_LIBRARY})
  target_compile_options(bspf_uniform PRIVATE -Wall -Wextra)
  if(FFTW3F_LIBRARY)
    target_link_libraries(bspf_uniform PUBLIC ${FFTW3F_LIBRARY})
    target_compile_definitions(bspf_uniform PRIVATE BSPF_HAVE_FFTWF)
  endif()
  if(_bspf_have_cblas)
    target_compile_definitions(bspf_uniform PRIVATE BSPF_HAVE_CBLAS)
  endif()
  message(STATUS "bspf::uniform: FFTW3 float (mixed FFT) ${FFTW3F_LIBRARY}")
endif()

# ---- bspf::sem (modal-harmonic spectral-element BSPF, no FFTW or Boost) ----
if(BSPF_BUILD_SEM)
  add_library(bspf_sem STATIC
    src/sem/axis.cpp
    src/sem/patch.cpp
    src/sem/solver.cpp
    src/sem/curved_poisson.cpp
    src/sem/multi_element.cpp
  )
  add_library(bspf::sem ALIAS bspf_sem)
  target_link_libraries(bspf_sem PUBLIC bspf_core)
  target_compile_options(bspf_sem PRIVATE -Wall -Wextra)
  target_compile_definitions(bspf_sem PRIVATE EIGEN_DONT_PARALLELIZE)
endif()

# ---- Aggregate target bspf::bspf ----
add_library(bspf INTERFACE)
add_library(bspf::bspf ALIAS bspf)
target_link_libraries(bspf INTERFACE bspf_core)
if(TARGET bspf_uniform)
  target_link_libraries(bspf INTERFACE bspf_uniform)
endif()
if(TARGET bspf_sem)
  target_link_libraries(bspf INTERFACE bspf_sem)
endif()

# ---- Tests & benchmarks ----
if(BSPF_TESTS)
  enable_testing()
  if(TARGET bspf_uniform)
    add_executable(test_uniform tests/test_uniform.cpp)
    target_link_libraries(test_uniform PRIVATE bspf::uniform)
    target_compile_options(test_uniform PRIVATE -Wall -Wextra)
    add_test(NAME test_uniform COMMAND test_uniform)

    add_executable(test_differentiate tests/test_differentiate.cpp)
    target_link_libraries(test_differentiate PRIVATE bspf::uniform)
    target_compile_options(test_differentiate PRIVATE -Wall -Wextra)
    add_test(NAME test_differentiate COMMAND test_differentiate)

    add_executable(test_integrate tests/test_integrate.cpp)
    target_link_libraries(test_integrate PRIVATE bspf::uniform)
    target_compile_options(test_integrate PRIVATE -Wall -Wextra)
    add_test(NAME test_integrate COMMAND test_integrate)

    add_executable(bench_bspf bench/bench_bspf.cpp)
    target_link_libraries(bench_bspf PRIVATE bspf::uniform)
    target_compile_options(bench_bspf PRIVATE -Wall -Wextra)
  endif()
  if(TARGET bspf_sem)
    add_executable(test_sem tests/test_sem.cpp)
    target_link_libraries(test_sem PRIVATE bspf::sem)
    target_compile_options(test_sem PRIVATE -Wall -Wextra)
    add_test(NAME test_sem COMMAND test_sem)
  endif()
endif()
