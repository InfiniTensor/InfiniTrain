# FindCUDNN.cmake - locate cuDNN library and header
#
# Defines:
#   CUDNN_FOUND          - true if cuDNN is found
#   CUDNN_INCLUDE_DIRS   - directory containing cudnn.h
#   CUDNN_LIBRARIES      - full path to libcudnn
#   CUDNN::cudnn         - imported target
#
# Override automatic search with:
#   -DCUDNN_ROOT=/path/to/cudnn (or CUDNN_INCLUDE_DIR / CUDNN_LIBRARY)

set(_CUDNN_HINTS)
if(CUDNN_ROOT)
    list(APPEND _CUDNN_HINTS "${CUDNN_ROOT}")
endif()
if(DEFINED ENV{CUDNN_ROOT})
    list(APPEND _CUDNN_HINTS "$ENV{CUDNN_ROOT}")
endif()
if(CUDAToolkit_ROOT)
    list(APPEND _CUDNN_HINTS "${CUDAToolkit_ROOT}")
endif()
if(CUDAToolkit_INCLUDE_DIRS)
    foreach(_inc_dir IN LISTS CUDAToolkit_INCLUDE_DIRS)
        get_filename_component(_parent_dir "${_inc_dir}" DIRECTORY)
        list(APPEND _CUDNN_HINTS "${_parent_dir}" "${_inc_dir}")
    endforeach()
endif()
list(APPEND _CUDNN_HINTS
    /usr
    /usr/local
    /usr/local/cuda
    /usr/lib/x86_64-linux-gnu
    /usr/include/x86_64-linux-gnu
    /opt/cudnn
)

find_path(CUDNN_INCLUDE_DIR
    NAMES cudnn.h
    HINTS ${_CUDNN_HINTS}
    PATH_SUFFIXES
        include
        include/x86_64-linux-gnu
        cuda/include
)

find_library(CUDNN_LIBRARY
    NAMES cudnn libcudnn.so libcudnn.so.9 libcudnn.so.8
    HINTS ${_CUDNN_HINTS}
    PATH_SUFFIXES
        lib
        lib64
        lib/x86_64-linux-gnu
        cuda/lib64
)

if(CUDNN_INCLUDE_DIR)
    set(_cudnn_version_header "${CUDNN_INCLUDE_DIR}/cudnn_version.h")
    if(NOT EXISTS "${_cudnn_version_header}")
        set(_cudnn_version_header "${CUDNN_INCLUDE_DIR}/cudnn.h")
    endif()
    if(EXISTS "${_cudnn_version_header}")
        file(READ "${_cudnn_version_header}" _cudnn_header_contents)
        string(REGEX MATCH "#define[ \t]+CUDNN_MAJOR[ \t]+([0-9]+)" _ "${_cudnn_header_contents}")
        set(_cudnn_major "${CMAKE_MATCH_1}")
        string(REGEX MATCH "#define[ \t]+CUDNN_MINOR[ \t]+([0-9]+)" _ "${_cudnn_header_contents}")
        set(_cudnn_minor "${CMAKE_MATCH_1}")
        string(REGEX MATCH "#define[ \t]+CUDNN_PATCHLEVEL[ \t]+([0-9]+)" _ "${_cudnn_header_contents}")
        set(_cudnn_patch "${CMAKE_MATCH_1}")
        if(NOT _cudnn_major STREQUAL "")
            set(CUDNN_VERSION "${_cudnn_major}.${_cudnn_minor}.${_cudnn_patch}")
        endif()
    endif()
endif()

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(CUDNN
    REQUIRED_VARS CUDNN_INCLUDE_DIR CUDNN_LIBRARY
    VERSION_VAR CUDNN_VERSION
)

if(CUDNN_FOUND)
    set(CUDNN_INCLUDE_DIRS "${CUDNN_INCLUDE_DIR}")
    set(CUDNN_LIBRARIES "${CUDNN_LIBRARY}")
    if(NOT TARGET CUDNN::cudnn)
        add_library(CUDNN::cudnn UNKNOWN IMPORTED)
        set_target_properties(CUDNN::cudnn PROPERTIES
            IMPORTED_LOCATION "${CUDNN_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${CUDNN_INCLUDE_DIR}"
        )
    endif()
endif()

mark_as_advanced(CUDNN_INCLUDE_DIR CUDNN_LIBRARY)
