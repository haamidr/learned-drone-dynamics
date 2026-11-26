# C++ unit tests of the planner (ilqr.hpp), GoogleTest, no Python involved. The Python module is
# built by setup.py, not here.
#
#   cmake -S ilqr_cpp -B ilqr_cpp/build/cmake -DCMAKE_BUILD_TYPE=Release
#   cmake --build ilqr_cpp/build/cmake -j
#   ctest --test-dir ilqr_cpp/build/cmake --output-on-failure
#
# Eigen 3: its CMake package (apt: libeigen3-dev), or -DEIGEN3_INCLUDE_DIR=<folder with Eigen/>.
# GoogleTest: the installed package (apt: libgtest-dev), or else downloaded at configure time.
cmake_minimum_required(VERSION 3.16)
project(ilqr_cpp_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ILQR_WERROR "Treat compiler warnings as errors" OFF)
option(ILQR_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

# Eigen
find_package(Eigen3 3.3 QUIET NO_MODULE)
if(NOT TARGET Eigen3::Eigen)
  find_path(EIGEN3_INCLUDE_DIR Eigen/Dense PATHS /usr/include/eigen3 /usr/local/include/eigen3
            /opt/homebrew/include/eigen3)
  if(NOT EIGEN3_INCLUDE_DIR)
    message(FATAL_ERROR "Eigen 3 not found: install it (apt install libeigen3-dev) or set EIGEN3_INCLUDE_DIR")
  endif()
  add_library(Eigen3::Eigen INTERFACE IMPORTED)
  set_target_properties(Eigen3::Eigen PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${EIGEN3_INCLUDE_DIR}")
endif()

# GoogleTest
find_package(GTest 1.10 QUIET)
if(NOT TARGET GTest::gtest_main)
  include(FetchContent)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
  if(NOT TARGET GTest::gtest_main)
    add_library(GTest::gtest_main ALIAS gtest_main)
  endif()
endif()

enable_testing()
add_executable(ilqr_tests tests/test_ilqr.cpp)
target_include_directories(ilqr_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(ilqr_tests PRIVATE Eigen3::Eigen GTest::gtest_main)

if(MSVC)
  target_compile_options(ilqr_tests PRIVATE /W4 /bigobj $<$<BOOL:${ILQR_WERROR}>:/WX>)
else()
  target_compile_options(ilqr_tests PRIVATE -Wall -Wextra -Wpedantic $<$<BOOL:${ILQR_WERROR}>:-Werror>)
  if(WIN32)
    target_compile_options(ilqr_tests PRIVATE -Wa,-mbig-obj)  # MinGW: AutoDiff makes a big object file
  endif()
endif()
if(ILQR_SANITIZE)
  target_compile_options(ilqr_tests PRIVATE -fsanitize=address,undefined -fno-sanitize-recover=all
                         -fno-omit-frame-pointer)
  target_link_options(ilqr_tests PRIVATE -fsanitize=address,undefined)
endif()

include(GoogleTest)
gtest_discover_tests(ilqr_tests)
