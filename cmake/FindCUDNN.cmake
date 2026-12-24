# FindCUDNN.cmake - locate cuDNN library and header
#
# This will define:
#   CUDNN_FOUND          - true if cuDNN found
#   CUDNN_INCLUDE_DIRS   - where to find cudnn.h
#   CUDNN_LIBRARIES      - full path to libcudnn.so / .a
#
# You can override automatic search with:
#   -DCUDNN_ROOT=/your/cudnn/root

if(CUDNN_ROOT)
  set(_CUDNN_PATHS "${CUDNN_ROOT}")
elseif(DEFINED ENV{CUDNN_ROOT} AND NOT "$ENV{CUDNN_ROOT}" STREQUAL "")
  set(_CUDNN_PATHS "$ENV{CUDNN_ROOT}")
else()
  set(_CUDNN_PATHS
    /usr
    /usr/local
    /usr/local/cuda
    /opt/cudnn
  )
endif()

find_path(CUDNN_INCLUDE_DIR
  NAMES cudnn.h
  PATHS ${_CUDNN_PATHS} ${CUDAToolkit_INCLUDE_DIRS}
  PATH_SUFFIXES include include/x86_64-linux-gnu include/aarch64-linux-gnu
)

find_library(CUDNN_LIBRARY
  NAMES cudnn
  PATHS ${_CUDNN_PATHS} ${CUDAToolkit_LIBRARY_DIR}
  PATH_SUFFIXES lib lib64 lib/x86_64-linux-gnu lib/aarch64-linux-gnu
)

include(FindPackageHandleStandardArgs)

find_package_handle_standard_args(CUDNN
  REQUIRED_VARS CUDNN_INCLUDE_DIR CUDNN_LIBRARY
)

if(CUDNN_FOUND)
  set(CUDNN_INCLUDE_DIRS ${CUDNN_INCLUDE_DIR})
  set(CUDNN_LIBRARIES ${CUDNN_LIBRARY})
endif()
