function(BUILD_DEVICE_UNIT_TEST exe)
  add_executable(${exe} ${CMAKE_SOURCE_DIR}/src/MnemeDeviceCode.cpp  ${CMAKE_SOURCE_DIR}/src/MnemeAnnotationInternal.cpp ${ARGN})
  target_link_libraries(${exe} PRIVATE mnemert)
  target_include_directories(${exe} PRIVATE ${CMAKE_SOURCE_DIR}/src/ ${CMAKE_SOURCE_DIR}/include/ ${LLVM_INCLUDE_DIRS})
  if (MNEME_ENABLE_HIP)
    set_source_files_properties(${CMAKE_SOURCE_DIR}/src/MnemeDeviceCode.cpp PROPERTIES LANGUAGE HIP)
    target_link_libraries(${exe} PRIVATE hip::host proteus)
  elseif(MNEME_ENABLE_CUDA)
    set_source_files_properties(${CMAKE_SOURCE_DIR}/src/MnemeDeviceCode.cpp PROPERTIES LANGUAGE CUDA)
    target_link_libraries(${exe} PRIVATE CUDA::cudart CUDA::cuda_driver proteus)
  endif()

  if (LLVM_LINK_LLVM_DYLIB)
	llvm_config(${exe} USE_SHARED)
	target_link_libraries(${exe} PRIVATE ${CMAKE_DL_LIBS})
   else()
	target_link_libraries(${exe} PRIVATE ${MNEME_LLVM_LIBS} ${CMAKE_DL_LIBS})
   endif()


if (MNEME_ENABLE_LOGGER)
target_link_libraries(${exe} PRIVATE spdlog::spdlog_header_only)
target_compile_definitions(${exe} PRIVATE MNEME_ENABLE_LOGGER)
endif()

endfunction()


function(BUILD_UNIT_TEST exe)
  message(STATUS "Building test ${exe} ${ARGN}")
  add_executable(${exe} ${CMAKE_SOURCE_DIR}/src/MnemeAnnotationInternal.cpp ${ARGN})
  target_link_libraries(${exe} PRIVATE mnemert)
  target_include_directories(${exe} PRIVATE ${CMAKE_SOURCE_DIR}/src/ ${CMAKE_SOURCE_DIR}/include/ ${LLVM_INCLUDE_DIRS})
  if (MNEME_ENABLE_HIP)
    target_link_libraries(${exe} PRIVATE hip::host proteus)
  elseif(MNEME_ENABLE_CUDA)
    target_link_libraries(${exe} PRIVATE CUDA::cudart CUDA::cuda_driver proteus)
  endif()
  if (LLVM_LINK_LLVM_DYLIB)
	llvm_config(${exe} USE_SHARED)
	target_link_libraries(${exe} PRIVATE ${CMAKE_DL_LIBS})
   else()
	target_link_libraries(${exe} PRIVATE ${MNEME_LLVM_LIBS} ${CMAKE_DL_LIBS})
   endif()

if (MNEME_ENABLE_LOGGER)
target_link_libraries(${exe} PRIVATE spdlog::spdlog_header_only)
target_compile_definitions(${exe} PRIVATE MNEME_ENABLE_LOGGER)
endif()

endfunction()

BUILD_UNIT_TEST("Config" Config.cpp)
add_test(NAME Config::Runtime COMMAND Config)

BUILD_UNIT_TEST("RecordingPolicy" RecordingPolicy.cpp ${CMAKE_SOURCE_DIR}/src/MnemeRecordingPolicy.cpp)
add_test(NAME RecordingPolicy::Runtime COMMAND RecordingPolicy)

# Exercise the shared scope runtime without preloading the recorder or using a GPU.
find_package(Threads REQUIRED)
add_executable(LaunchOccurrence LaunchOccurrence.cpp)
target_include_directories(LaunchOccurrence PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(LaunchOccurrence PRIVATE Threads::Threads)
add_test(NAME LaunchOccurrence::Runtime COMMAND LaunchOccurrence)

add_executable(RecordScope RecordScope.cpp)
target_link_libraries(RecordScope PRIVATE mnemert Threads::Threads)
add_test(NAME RecordScope::Runtime COMMAND RecordScope)

BUILD_UNIT_TEST("SerializeGlobals" SerializeGlobals.cpp)
add_test(NAME Serialize::Globals COMMAND SerializeGlobals)

BUILD_UNIT_TEST("SerializeBlob" SerializeBlob.cpp)
add_test(NAME Serialize::Blob COMMAND SerializeBlob)

add_executable(RecordingEnabled RecordingEnabled.cpp)
target_link_libraries(RecordingEnabled PRIVATE mnemert)
# The preloaded recorder needs the LLVM toolchain's C++ runtime on Matrix.
set_property(TARGET RecordingEnabled APPEND PROPERTY BUILD_RPATH "${LLVM_INSTALL_DIR}/lib")
add_dependencies(RecordingEnabled record)
add_test(NAME RecordingEnabled::Unloaded COMMAND RecordingEnabled disabled)
add_test(NAME RecordingEnabled::Excluded COMMAND RecordingEnabled disabled)
add_test(NAME RecordingEnabled::Included COMMAND RecordingEnabled enabled)
set_tests_properties(RecordingEnabled::Unloaded PROPERTIES ENVIRONMENT "LD_PRELOAD=")
set_tests_properties(RecordingEnabled::Excluded PROPERTIES
  ENVIRONMENT "LD_PRELOAD=$<TARGET_FILE:record>;FLUX_TASK_RANK=1;MNEME_RECORD_RANKS=0")
set_tests_properties(RecordingEnabled::Included PROPERTIES
  ENVIRONMENT "LD_PRELOAD=$<TARGET_FILE:record>;FLUX_TASK_RANK=1;MNEME_RECORD_RANKS=1")

BUILD_UNIT_TEST("NamedViews" NamedViews.cpp)
add_test(NAME Serialize::NamedViews COMMAND NamedViews)

BUILD_UNIT_TEST("ReadWriteSnapshot" ReadWriteSnapshot.cpp)
add_test(NAME Serialize::RWSnapshot COMMAND ReadWriteSnapshot)

BUILD_DEVICE_UNIT_TEST("CompareMemoryBlob" DeviceKernels.cpp)
add_test(NAME DeviceKernel::CompareMemory COMMAND CompareMemoryBlob)

BUILD_UNIT_TEST("VASpace" VASpace.cpp)
add_test(NAME VASpace::FirstFree COMMAND VASpace)

BUILD_UNIT_TEST("ReservedChunks" ReservedChunks.cpp)
add_test(NAME ChunkAllocator::Reserved COMMAND ReservedChunks)
