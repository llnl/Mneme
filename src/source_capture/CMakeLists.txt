# Both plugins run in the same clang process. Resolve Clang and LLVM symbols
# there so the frontend registry and pass manager use the compiler's instances.
add_library(MnemeSourceCapture MODULE SourceCapture.cpp)
target_include_directories(MnemeSourceCapture SYSTEM PRIVATE ${LLVM_INCLUDE_DIRS})
foreach(dir IN LISTS LLVM_INCLUDE_DIRS)
  if(EXISTS "${dir}/llvm/Plugins/PassPlugin.h")
    target_compile_definitions(MnemeSourceCapture PRIVATE MNEME_LLVM_HAS_PLUGINS_PASSPLUGIN)
  endif()
endforeach()
