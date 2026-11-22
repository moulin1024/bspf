# SPDX-License-Identifier: GPL-3.0-or-later
# Shared by the main library and the standalone Poisson benchmark.
option(BSPF_POISSON_DIRECT_LAYOUT "Experiment: permutation-free tensor layout (not faster on RTX 3070)" OFF)
add_library(bspf_cuda_poisson STATIC "${CMAKE_CURRENT_LIST_DIR}/poisson3d.cu")
target_include_directories(bspf_cuda_poisson PUBLIC "${CMAKE_CURRENT_LIST_DIR}/../../include")
target_link_libraries(bspf_cuda_poisson PUBLIC CUDA::cudart CUDA::cublas)
set_target_properties(bspf_cuda_poisson PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
if(BSPF_POISSON_DIRECT_LAYOUT)
  target_compile_definitions(bspf_cuda_poisson PRIVATE BSPF_POISSON_DIRECT_LAYOUT)
endif()
