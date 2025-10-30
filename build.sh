#!/bin/bash


# #################################################
# global variables
# #################################################
MACA_PATH=${MACA_PATH:="/opt/maca"}
MACA_CLANG_PATH=$MACA_PATH/mxgpu_llvm/bin/
BUILD_TYPE=${BUILD_TYPE:="Debug"}

mkdir -p build; cd build

cmake_executable=cmake

cmake_common_options="-DCMAKE_CXX_COMPILER=${MACA_CLANG_PATH}/mxcc -DCMAKE_BUILD_TYPE=${BUILD_TYPE} -DCMAKE_INSTALL_PREFIX=${MACA_PATH} -DMCCL_BUILD_ONLY=1"

#cmake_common_options="${cmake_common_options} -D "
echo ${cmake_common_options}
${cmake_executable} ${cmake_common_options} ..
make -j