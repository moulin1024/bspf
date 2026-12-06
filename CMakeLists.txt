# SPDX-License-Identifier: GPL-3.0-or-later
cmake_minimum_required(VERSION 3.20)
project(bspf VERSION 0.2.0 LANGUAGES CXX)

option(BSPF_TESTS "Build the C++ tests" ON)
if(BSPF_TESTS)
  enable_testing()
endif()

add_subdirectory(cpp)
