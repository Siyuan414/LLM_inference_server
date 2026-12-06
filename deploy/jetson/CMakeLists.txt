# Jetson deployment build: the chunked-prefill server only (CUDA + cuBLAS, no
# TensorRT). Sources are copied here by tools/package_jetson.py.
cmake_minimum_required(VERSION 3.18)

# Orin (Nano / NX / AGX) is sm_87. Override with -DCMAKE_CUDA_ARCHITECTURES=...
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 87)
endif()

project(llm_server_jetson LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

add_executable(serve_chunked src/serve_chunked.cpp)
set_source_files_properties(src/serve_chunked.cpp PROPERTIES LANGUAGE CUDA)
target_compile_options(serve_chunked PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)
target_include_directories(serve_chunked PRIVATE
    ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/kernels)
target_link_libraries(serve_chunked CUDA::cudart CUDA::cublas Threads::Threads)
