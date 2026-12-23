function(add_mneme target)
    cmake_parse_arguments(MNEME "CAPTURE_SOURCE" "" "" ${ARGN})
    if(DEFINED MNEME_UNPARSED_ARGUMENTS)
      message(FATAL_ERROR "Unknown arguments to add_mneme(${target}): ${MNEME_UNPARSED_ARGUMENTS}")
    endif()

    # Link proteus as a shared library for preloading.
    # TODO: Change to static linking and use linker wrapper flags for interposing.
    add_proteus(${target} FORCE_JIT_ANNOTATE_ALL)
    if(MNEME_CAPTURE_SOURCE)
      if(TARGET Mneme::MnemeSourceCapture)
        set(_capture_plugin Mneme::MnemeSourceCapture)
      else()
        set(_capture_plugin MnemeSourceCapture)
      endif()
      add_dependencies(${target} ${_capture_plugin})
      target_compile_options(${target} PRIVATE
        "-fplugin=$<TARGET_FILE:${_capture_plugin}>"
        "-fpass-plugin=$<TARGET_FILE:${_capture_plugin}>"
      )
    endif()
    string(TOLOWER "${CMAKE_CXX_COMPILER}" _cxx)
    set(_looks_like_clang FALSE)
    if(_cxx MATCHES "clang|amdclang|hipcc")
      set(_looks_like_clang TRUE)
    endif()

    if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" OR _looks_like_clang)
      target_compile_options(${target}
        PRIVATE
          -fno-discard-value-names
          -ftrivial-auto-var-init=zero
          -gline-tables-only
      )
    endif()

    # Link the user runtime for annotations and recording scopes.
    if(TARGET mnemert)
      target_link_libraries(${target} PUBLIC mnemert)
    elseif(TARGET Mneme::mnemert)
      target_link_libraries(${target} PUBLIC Mneme::mnemert)
    endif()

endfunction()
