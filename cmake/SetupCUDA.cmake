find_package(CUDAToolkit REQUIRED)

if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 13)
  # Older Clang includes a header and passes a fatbinary option that CUDA 13 removed.
  if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 22)
    message(FATAL_ERROR
      "CUDA ${CUDAToolkit_VERSION} requires LLVM 22 or newer, "
      "but ${CMAKE_CXX_COMPILER} is version ${CMAKE_CXX_COMPILER_VERSION}")
  endif()
  # Older CMake identifies Clang by compiling for architectures that CUDA 13 removed.
  if(CMAKE_VERSION VERSION_LESS 3.31.8 OR
     (CMAKE_VERSION VERSION_GREATER_EQUAL 4.0 AND CMAKE_VERSION VERSION_LESS 4.0.3))
    message(FATAL_ERROR
      "CUDA ${CUDAToolkit_VERSION} requires CMake 3.31.8 or newer, or 4.0.3 or newer in the 4.x series, "
      "but this is CMake ${CMAKE_VERSION}")
  endif()
endif()

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "native" CACHE STRING "CUDA architectures to build for")
endif()

# CMake's native detection with Clang compiles for architectures that CUDA 13 removed.
if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 13 AND CMAKE_CUDA_ARCHITECTURES STREQUAL "native")
  execute_process(
    COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
    OUTPUT_VARIABLE _compute_caps
    RESULT_VARIABLE _nvidia_smi_result
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
  if(NOT _nvidia_smi_result EQUAL 0 OR NOT _compute_caps MATCHES "^[0-9]+\\.[0-9]+(\n[0-9]+\\.[0-9]+)*$")
    message(FATAL_ERROR
      "Could not detect the native CUDA architecture with nvidia-smi. "
      "Set CMAKE_CUDA_ARCHITECTURES, e.g., -DCMAKE_CUDA_ARCHITECTURES=90")
  endif()
  string(REPLACE "." "" _architectures "${_compute_caps}")
  string(REPLACE "\n" ";" _architectures "${_architectures}")
  list(REMOVE_DUPLICATES _architectures)
  set(CMAKE_CUDA_ARCHITECTURES "${_architectures}" CACHE STRING "CUDA architectures to build for" FORCE)
endif()

enable_language(CUDA)
