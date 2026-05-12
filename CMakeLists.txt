cmake_minimum_required(VERSION 3.18)
project(BlockFastNMS CUDA CXX)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80")

# Find CUDA
find_package(CUDA REQUIRED)

# TensorRT paths
set(TensorRT_INCLUDE_DIR /usr/include/x86_64-linux-gnu CACHE STRING "TensorRT include path")
set(TensorRT_LIB_DIR /usr/local/lib CACHE STRING "TensorRT library path")

# Include directories
include_directories(${CUDA_INCLUDE_DIRS})
include_directories(${TensorRT_INCLUDE_DIR})
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
link_directories(${TensorRT_LIB_DIR})

# Source files
set(PLUGIN_SOURCES
    src/block_fastnms_kernel.cu
    src/block_fastnms_plugin.cpp
)

set(BENCHMARK_SOURCES
    src/nms_benchmark_kernel.cu
)

# Create the plugin library
add_library(block_fastnms_plugin SHARED ${PLUGIN_SOURCES})

target_link_libraries(block_fastnms_plugin
    ${CUDA_LIBRARIES}
    nvinfer
    nvinfer_plugin
)

set_target_properties(block_fastnms_plugin PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)

# Create test executable
add_executable(test_inference examples/test_inference.cpp)
target_link_libraries(test_inference
    block_fastnms_plugin
    ${CUDA_LIBRARIES}
    nvinfer
    nvinfer_plugin
)
set_target_properties(test_inference PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# Create benchmark executable (分块 vs 不分块对比)
cuda_add_executable(benchmark_comparison examples/benchmark_comparison.cpp ${BENCHMARK_SOURCES})
target_link_libraries(benchmark_comparison
    ${CUDA_LIBRARIES}
)
set_target_properties(benchmark_comparison PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

# Installation
install(TARGETS block_fastnms_plugin DESTINATION lib)
install(FILES include/block_fastnms_plugin.h DESTINATION include)
