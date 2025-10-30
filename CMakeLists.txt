# Copyright (c) 2019-2023 Advanced Micro Devices, Inc. All rights reserved.
# Modifications Copyright (c) Microsoft Corporation. Licensed under the MIT License.

# CMake version minimum requirements
#==================================================================================================
cmake_minimum_required(VERSION 3.5)

# CMake Toolchain file to define compilers and path to MACA
#==================================================================================================
if (NOT CMAKE_TOOLCHAIN_FILE)
  set(CMAKE_TOOLCHAIN_FILE "${CMAKE_CURRENT_SOURCE_DIR}/toolchain-linux.cmake")
  message(STATUS "CMAKE_TOOLCHAIN_FILE: ${CMAKE_TOOLCHAIN_FILE}")
endif()

# MXCCL project
#==================================================================================================
project(mccl CXX)

# Build options
#==================================================================================================
option(BUILD_ADDRESS_SANITIZER                 "Enable address sanitizer"                      OFF)
option(BUILD_BFD                               "Enable custom backtrace (if bfd.h exists)"     OFF)
option(BUILD_FILE_REORG_BACKWARD_COMPATIBILITY "File/folder reorg with backward compatibility" OFF)
option(BUILD_LOCAL_GPU_TARGET_ONLY             "Build only for GPUs detected on this machine"  OFF)
option(BUILD_SHARED_LIBS                       "Build as shared library"                       ON)
option(BUILD_TESTS                             "Build unit test programs"                      OFF)
option(COLLTRACE                               "Collective Trace Option"                       ON)
option(ENABLE_MSCCL_KERNEL                     "Enable MSCCL while compiling"                  OFF)
option(ENABLE_IFC                              "Enable indirect function call"                 ON)
option(INSTALL_DEPENDENCIES                    "Force install dependencies"                    OFF)
option(NVTX                                    "Enable NVTX"                                   OFF)
option(PROFILE                                 "Enable profiling"                              OFF)
option(TIMETRACE                               "Enable time-trace during compilation"          OFF)
option(TRACE                                   "Enable additional tracing"                     OFF)
option(FLOAT8                                  "Enable data type float8/bfloat8"               OFF)

# Default GPU architectures to build
#==================================================================================================
set(DEFAULT_GPUS
      mxc500)

# Load CMake modules
#==================================================================================================
include(CheckIncludeFiles)
include(CheckSymbolExists)
include(cmake/Dependencies.cmake) # GTest, maca-cmake, maca_local_targets
include(cmake/Generator.cmake)    # Configure functions that goes into MCCL

# Build only for local GPU architecture
if (BUILD_LOCAL_GPU_TARGET_ONLY)
  message(STATUS "Building only for local GPU target")
  if (COMMAND maca_local_targets)
    maca_local_targets(DEFAULT_GPUS)
  else()
    message(WARNING "Unable to determine local GPU targets. Falling back to default GPUs.")
  endif()
endif()

# Determine which GPU architectures to build for
set(METAXGPU_TARGETS "${DEFAULT_GPUS}" CACHE STRING "Target default GPUs if METAXGPU_TARGETS is not defined.")
if (COMMAND maca_check_target_ids)
  message(STATUS "Checking for MACA support for GPU targets:")
  maca_check_target_ids(SUPPORTED_GPUS TARGETS ${METAXGPU_TARGETS})
else()
  message(STATUS "Unable to check for supported GPU targets. Falling back to default GPUs.")
  set(SUPPORTED_GPUS ${DEFAULT_GPUS})
endif()
set(GPU_TARGETS "${SUPPORTED_GPUS}" CACHE STRING "GPU targets to compile for.")
message(STATUS "Compiling for ${GPU_TARGETS}")

## NOTE: Reload maca-cmake in order to update GPU_TARGETS
include(cmake/Dependencies.cmake) # Reloading to use desired GPU_TARGETS instead of defaults

# Try to establish MACA_PATH (for find_package)
#==================================================================================================
if(NOT DEFINED MACA_PATH)
  if("${CMAKE_CXX_COMPILER}" MATCHES ".*mxcc$")
    # Guess based on provided compiler location
    get_filename_component(_real_path ${CMAKE_CXX_COMPILER} REALPATH)
    get_filename_component(_new_path "${_real_path}" DIRECTORY)
    get_filename_component(MACA_PATH "${_new_path}/../../" REALPATH)
    message(STATUS "Setting MACA_PATH based on hipcc location to ${MACA_PATH}")
  else()
    # Guess default location
    set(MACA_PATH "/opt/maca")
    message(WARNING "Unable to find MACA_PATH: Falling back to ${MACA_PATH}")
  endif()
else()
  message(STATUS "MACA_PATH found: ${MACA_PATH}")
endif()


# Set CMAKE flags
#==================================================================================================
set(CMAKE_CXX_STANDARD   14)   # We use C++14 features, this will add compile option: -std=c++14
set(CMAKE_CXX_EXTENSIONS OFF)  # Without this line, it will add -std=gnu++14 instead, which has some issues.
set(CMAKE_CXX_COMPILER_WORKS TRUE) # Skip cmake check for --maca-path of mxcc
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} --maca-path=${CMAKE_INSTALL_PREFIX} -fPIC -w")



list(APPEND CMAKE_PREFIX_PATH  # Add MACA_PATH to CMake search paths (for finding MACA / MXCC
            ${MACA_PATH}
            ${MACA_PATH}/include
            ${MACA_PATH}/lib
            ${MACA_PATH}/mxgpu_llvm/bin)

# Check for required dependencies
#==================================================================================================
## Check for Threads
set(THREADS_PREFER_PTHREAD_FLAG ON)
#find_package(Threads REQUIRED)
find_program(mxcc_executable mxcc)
message(STATUS "mxcc executable: ${mxcc_executable}")
execute_process(
  COMMAND         bash "-c" "${mxcc_executable} --version | grep 'mxcc version' | awk -F\" \" '{ printf $3}'"
  OUTPUT_VARIABLE mxcc_version_string)
message(STATUS "mxcc version:    ${mxcc_version_string}")

## Check for MACA version
execute_process(
  COMMAND         bash "-c" "cat ${MACA_PATH}/Version.txt"
  OUTPUT_VARIABLE maca_version_string
)
message(STATUS "MACA version:    ${maca_version_string}")

add_definitions("-DMACA_VERSION=60000") # disable graph
### Check for mcDeviceMallocUncached support
check_symbol_exists("mcDeviceMallocUncached" "mcr/mc_runtime_api.h" MC_UNCACHED_MEMORY)

### Check for mcDeviceMallocContiguous support
check_symbol_exists("mcDeviceMallocContiguous" "mcr/mc_runtime_api.h" MC_CONTIGUOUS_MEMORY)

### Check for indirect function call support
if(ENABLE_IFC) # disable by default
#  if(${mxcc_version_string} VERSION_GREATER_EQUAL "5.5.30201")
    set(IFC_ENABLED ON)
    message(STATUS "Indirect function call enabled")
#  else()
#    set(IFC_ENABLED OFF)
#    message(WARNING "Indirect function call disabled - requires mxcc version >= 5.5.30201")
#  endif()
endif()

## Check for mcruntime
set(MCR_INCLUDE_PATH "${MACA_PATH}/include/mcr")
message(STATUS "MC runtime: ${MCR_INCLUDE_PATH}")

# Determine version from makefiles/version.mk and fill in templates
#==================================================================================================
## parse version from Makefile NCCL_MAJOR, NCCL_MINOR, NCCL_PATCH must exist
## NCCL_SUFFIX is optional
## NCCL_VERSION formatting is ((X) * 1000 + (Y) * 100 + (Z)) so we must first detect one or two digits first
file(READ makefiles/version.mk version_mk_text)
if("${version_mk_text}" MATCHES "NCCL_MAJOR *:= *([0-9]*)")
  set(NCCL_MAJOR ${CMAKE_MATCH_1})
else()
  message(FATAL_ERROR "Failed to parse NCCL_MAJOR")
endif()
if("${version_mk_text}" MATCHES "NCCL_MINOR *:= *([0-9]*)")
  set(NCCL_MINOR ${CMAKE_MATCH_1})
else()
  message(FATAL_ERROR "Failed to parse NCCL_MINOR")
endif()
if("${version_mk_text}" MATCHES "NCCL_PATCH *:= *([0-9]*)")
  set(NCCL_PATCH ${CMAKE_MATCH_1})
else()
  message(FATAL_ERROR "Failed to parse NCCL_PATCH")
endif()
if("${version_mk_text}" MATCHES "NCCL_SUFFIX *:= *([0-9]*)")
  set(NCCL_SUFFIX ${CMAKE_MATCH_1})
else()
  set(NCCL_SUFFIX)
endif()
if("${version_mk_text}" MATCHES "PKG_REVISION *:= *([0-9]*)")
  set(PKG_REVISION ${CMAKE_MATCH_1})
else()
  message(FATAL_ERROR "Failed to parse PKG_REVISION")
endif()
if("${NCCL_PATCH}" MATCHES "[0-9][0-9]")
  set(NCCL_VERSION "${NCCL_MAJOR}${NCCL_MINOR}${NCCL_PATCH}")
else()
  set(NCCL_VERSION "${NCCL_MAJOR}${NCCL_MINOR}0${NCCL_PATCH}")
endif()

## Fill in version information for main header file
configure_file(src/mxccl.h.in ${PROJECT_BINARY_DIR}/include/mxccl/mxccl.h) # For external linking
configure_file(src/mxccl.h.in ${PROJECT_BINARY_DIR}/include/mccl.h)      # Used by some internal files

# Collect list of all source files
#==================================================================================================
# E.g: find src -type f \( -name "*.cc" -o -name "*.h" -o -name "*.hpp" \) | sort
set(SRC_FILES
  src/bootstrap.cc
  src/channel.cc
  src/collectives.cc
  src/debug.cc
  src/enqueue.cc
  src/group.cc
  src/init.cc
  src/mxccl.cc
  src/init_nvtx.cc
  src/net.cc
#  src/msccl.cc
  src/proxy.cc
  src/register.cc
  src/transport.cc
# src/clique/AllReduceCliqueKernel.h
# src/clique/CliqueCommon.h
# src/clique/CliqueManager.cc
# src/clique/CliqueManager.h
# src/clique/CliqueShmNames.h
# src/clique/HandleCache.cc
# src/clique/HandleCache.h
# src/clique/HandleShm.cc
# src/clique/HandleShm.h
# src/clique/Hash.cc
# src/clique/Hash.h
# src/clique/MsgQueue.cc
# src/clique/MsgQueue.h
# src/clique/SharedMemHelper.h
# src/clique/ShmObject.cc
# src/clique/ShmObject.h
  src/device/all_gather.h
  src/device/all_reduce.h
  src/device/alltoall_pivot.h
  src/device/broadcast.h
  src/device/common.h
  src/device/common_kernel.h
  src/device/op128.h
  src/device/primitives.h
  src/device/prims_ll128.h
  src/device/prims_ll.h
  src/device/prims_simple.h
  src/device/reduce.h
  src/device/reduce_kernel.h
  src/device/reduce_scatter.h
  src/device/sendrecv.h
  src/device/common.cu
  src/device/onerank.cu
  src/device/network/unpack/unpack_defs.h
  src/device/network/unpack/unpack.h
  src/graph/connect.cc
  src/graph/paths.cc
  src/graph/rings.cc
  src/graph/rings.h
  src/graph/rome_models.cc
  src/graph/rome_models.h
  src/graph/search.cc
  src/graph/topo.cc
  src/graph/topo.h
  src/graph/trees.cc
  src/graph/tuning.cc
  src/graph/xml.cc
  src/graph/xml.h
  src/include/align.h
  src/include/alloc.h
  src/include/archinfo.h
  src/include/argcheck.h
  src/include/BfdBacktrace.hpp
  src/include/bootstrap.h
  src/include/channel.h
  src/include/checks.h
  src/include/collectives.h
  src/include/coll_net.h
  src/include/comm.h
  src/include/core.h
  src/include/cpuset.h
# src/include/cudawrap.h
  src/include/debug.h
  src/include/device.h
  src/include/enqueue.h
  src/include/gdrwrap.h
  src/include/git_version.h
  src/include/graph.h
  src/include/group.h
  src/include/ibvcore.h
  src/include/ibvsymbols.h
  src/include/ibvwrap.h
  src/include/info.h
  src/include/ipcsocket.h
  src/include/mccl_common.h
  src/include/mccl_net.h
  src/include/mccl_tuner.h
  src/include/net_device.h
  src/include/net.h
  src/include/nvmlwrap.h
  src/include/nvtx.h
  src/include/nvtx_stub.h
  src/include/p2p.h
  src/include/param.h
  src/include/profiler.h
  src/include/proxy.h
  src/include/mccl_vars.h
  src/include/register.h
  src/include/mxccl_bfloat16.h
  src/include/maca_smi_wrap.h
  src/include/macawrap.h
#  src/include/roctx.h
  src/include/shm.h
  src/include/signals.h
  src/include/socket.h
  src/include/strongstream.h
  src/include/timer.h
  src/include/transport.h
  src/include/trees.h
  src/include/tuner.h
  src/include/utils.h
  src/include/npkit/npkit.h
  src/include/npkit/npkit_event.h
  src/include/npkit/npkit_struct.h
  src/include/nvtx3/nvToolsExtCuda.h
  src/include/nvtx3/nvToolsExtCudaRt.h
  src/include/nvtx3/nvToolsExt.h
  src/include/nvtx3/nvToolsExtOpenCL.h
  src/include/nvtx3/nvToolsExtPayload.h
  src/include/nvtx3/nvToolsExtSync.h
  src/include/nvtx3/nvtx3.hpp
  src/include/nvtx3/nvtxDetail/nvtxImplCore.h
  src/include/nvtx3/nvtxDetail/nvtxImplCudaRt_v3.h
  src/include/nvtx3/nvtxDetail/nvtxImplCuda_v3.h
  src/include/nvtx3/nvtxDetail/nvtxImpl.h
  src/include/nvtx3/nvtxDetail/nvtxImplOpenCL_v3.h
  src/include/nvtx3/nvtxDetail/nvtxImplSync_v3.h
  src/include/nvtx3/nvtxDetail/nvtxInitDecls.h
  src/include/nvtx3/nvtxDetail/nvtxInitDefs.h
  src/include/nvtx3/nvtxDetail/nvtxInit.h
  src/include/nvtx3/nvtxDetail/nvtxLinkOnce.h
  src/include/nvtx3/nvtxDetail/nvtxTypes.h
  src/include/nvtx3/nvtxExtDetail/nvtxExtImpl.h
  src/include/nvtx3/nvtxExtDetail/nvtxExtImplPayload_v1.h
  src/include/nvtx3/nvtxExtDetail/nvtxExtInit.h
  src/include/nvtx3/nvtxExtDetail/nvtxExtPayloadTypeInfo.h
  src/include/nvtx3/nvtxExtDetail/nvtxExtTypes.h
  src/include/alt_mxsmi.h
  src/misc/alt_mxsmi.cc
  src/misc/archinfo.cc
  src/misc/argcheck.cc
# src/misc/cudawrap.cc
# src/misc/gdrwrap.cc
  src/misc/ibvsymbols.cc
  src/misc/ibvwrap.cc
  src/misc/ipcsocket.cc
  src/misc/npkit.cc
# src/misc/nvmlwrap.cc
  src/misc/nvmlwrap_stub.cc
  src/misc/param.cc
  src/misc/profiler.cc
  src/misc/maca_smi_wrap.cc
  src/misc/macawrap.cc
#  src/misc/roctx.cc
  src/misc/shmutils.cc
  src/misc/signals.cc
  src/misc/socket.cc
  src/misc/strongstream.cc
  src/misc/tuner.cc
  src/misc/utils.cc
  src/transport/coll_net.cc
  src/transport/net.cc
  src/transport/net_ib.cc
  src/transport/net_socket.cc
  src/transport/nvls.cc
  src/transport/p2p.cc
  src/transport/shm.cc
)

if (ENABLE_MSCCL_KERNEL)
  set(MSCCL_KERNEL_SOURCES
    src/device/msccl_kernel_impl.h
    src/include/msccl/msccl_kernel.h
  )
  list(APPEND SRC_FILES ${MSCCL_KERNEL_SOURCES})
endif()

# Macaify source files (copy of source generated into macafy directory)
#==================================================================================================
set(MACAFY_DIR "${CMAKE_CURRENT_BINARY_DIR}/macafy")

## Loop over each source file to macafy
foreach(SRC_FILE ${SRC_FILES})
  # Check that file exists
  if (NOT EXISTS ${CMAKE_SOURCE_DIR}/${SRC_FILE})
    message(FATAL_ERROR "Unable to find file listed in CMakeLists.txt: ${CMAKE_SOURCE_DIR}/${SRC_FILE}")
  endif()

  # Establish macafied copy of the source file
  set(MACA_FILE "${MACAFY_DIR}/${SRC_FILE}")
  get_filename_component(MACA_FILE_DIR ${MACA_FILE} DIRECTORY)

  # Make sure the file name is unique and there is no duplicate
  add_file_unique(MACA_SOURCES ${MACA_FILE})

  # Convert .cu files to .cpp so that they get processed properly
  string(REPLACE "\.cu" "\.cu.cpp" MACA_FILE ${MACA_FILE})
  list(APPEND MACA_SOURCES ${MACA_FILE})

  # Create a custom command to create mcified source code
  add_custom_command(
    OUTPUT ${MACA_FILE}
    COMMAND mkdir -p ${MACA_FILE_DIR} && cp ${CMAKE_SOURCE_DIR}/${SRC_FILE}  ${MACA_FILE}
    MAIN_DEPENDENCY ${SRC_FILE}
    COMMENT "Macaifying ${SRC_FILE} -> ${MACA_FILE}"
  )
endforeach()

#include_directories(${PROJECT_BINARY_DIR}/include) # for generated mxccl.h header
#include_directories(${PROJECT_BINARY_DIR}/src/device) # for generated device_table.h header
#include_directories(src)
#include_directories(src/include)
#include_directories(src/device)
#include_directories(src/device/network/unpack)


# Generate device/host tables and all the collective functions that are going to be in libmccl.so
#==================================================================================================
if(ONLY_FUNCS)
  ## Generate only the specified functions
  gen_functions(${ONLY_FUNCS})
else()
  # Generate all the functions
  gen_functions("AllGather|AllReduce|AllToAllPivot|Broadcast|Reduce|ReduceScatter|SendRecv")
endif()

# Create an initial git_version.cpp file (that will be updated with latest git version)
#==================================================================================================
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/git_version.cpp "")
list(APPEND MACA_SOURCES ${CMAKE_CURRENT_BINARY_DIR}/git_version.cpp)

# Create a custom target that updates git_version.cpp and executes whenever mccl is built
add_custom_target(git_version_check
  COMMENT "Updating git_version.cpp if necessary"
  COMMAND ${CMAKE_COMMAND} -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/scripts/git_version.cmake
  VERBATIM
)

# Set up mccl library
#==================================================================================================
## Set mccl source files
add_library(mccl SHARED ${MACA_SOURCES})
set_target_properties(mccl PROPERTIES LINK_FLAGS "-Wl,--disable-new-dtags,-rpath,$ORIGIN;$ORIGIN/../../lib;$ORIGIN/../../lib64;$ORIGIN/../lib64;/opt/maca-${MACA_VERSION}/lib")

## Set NCCL PLUGIN dependencies
#add_dependencies(mccl git_version_check)                                      # Execute git_version_check during build

## Set NCCL PLUGIN include directories
target_include_directories(mccl PRIVATE ${PROJECT_BINARY_DIR}/include)        # for generated mccl.h header
target_include_directories(mccl PRIVATE ${MACAFY_DIR}/src)                    # for macafied headers
target_include_directories(mccl PRIVATE ${MACAFY_DIR}/src/include)
target_include_directories(mccl PRIVATE ${MACAFY_DIR}/src/device)
target_include_directories(mccl PRIVATE ${MACAFY_DIR}/src/device/network/unpack)
target_include_directories(mccl PRIVATE ${MCR_INCLUDE_PATH})
target_include_directories(mccl PRIVATE src)
#if(DEMANGLE_DIR)
#  target_include_directories(mccl PRIVATE ${DEMANGLE_DIR})
#endif()

## Set NCCL PLUGIN compile definitions
add_definitions("-O3 -w -lpthread -x maca -std=c++14 -mllvm -disable-args-check")
target_compile_definitions(mccl PRIVATE MN_MIXED)
target_compile_definitions(mccl PRIVATE "__MC_PLATFORM_METAX__=1")
target_compile_definitions(mccl PRIVATE "__MC_PLATFORM_MXCC__=1")
target_compile_definitions(mccl PRIVATE "ENABLE_TRACE=1")
target_compile_definitions(mccl PRIVATE mxccl_EXPORTS)
target_compile_definitions(mccl PRIVATE __MC_DEVICE_COMPILE__)

if(COLLTRACE)
  target_compile_definitions(mccl PRIVATE ENABLE_COLLTRACE)
endif()
if(ENABLE_MSCCL_KERNEL)
  target_compile_definitions(mccl PRIVATE COMPILE_MSCCL_KERNEL)
endif()
#if(HAVE_MACA_SMI64CONFIG)
#  target_compile_definitions(mccl PRIVATE USE_ROCM_SMI64CONFIG)
#endif()
#if(HAVE_MACA_SMI_THREAD_ONLY_MUTEX)
#  target_compile_definitions(mccl PRIVATE USE_ROCM_SMI_THREAD_ONLY_MUTEX)
#endif()
if(NPKIT_FLAGS)
  target_compile_definitions(mccl PRIVATE ${NPKIT_FLAGS})
endif()
if(PROFILE)
  target_compile_definitions(mccl PRIVATE ENABLE_PROFILING)
endif()
if(NOT NVTX)
  target_compile_definitions(mccl PRIVATE NVTX_NO_IMPL)
  target_compile_definitions(mccl PRIVATE NVTX_DISABLE)
endif()
if(TRACE)
  target_compile_definitions(mccl PRIVATE ENABLE_TRACE)
endif()
if(${HIP_CONTIGUOUS_MEMORY})
  target_compile_definitions(mccl PRIVATE HIP_CONTIGUOUS_MEMORY)
endif()
if(${mxcc_version_string} VERSION_GREATER_EQUAL "5.7.31920")
  target_compile_definitions(mccl PRIVATE MACA_UNCACHED_MEMORY)
  message(STATUS "MACA_UNCACHED_MEMORY enabled")
endif()
if (BUILD_BFD)
  if (HAVE_BFD)
    target_compile_definitions(mccl PRIVATE HAVE_BFD)
  endif()
  if (HAVE_DECL_BFD_GET_SECTION_FLAGS)
    target_compile_definitions(mccl PRIVATE HAVE_DECL_BFD_GET_SECTION_FLAGS)
  endif()
  if (HAVE_DECL_BFD_GET_SECTION_VMA)
    target_compile_definitions(mccl PRIVATE HAVE_DECL_BFD_GET_SECTION_VMA)
  endif()
  if (HAVE_TWO_ARG_BFD_SECTION_SIZE)
    target_compile_definitions(mccl PRIVATE HAVE_TWO_ARG_BFD_SECTION_SIZE)
  endif()
endif()
if (IFC_ENABLED)
  target_compile_definitions(mccl PRIVATE USE_INDIRECT_FUNCTION_CALL)
endif()
if(DEMANGLE_DIR)
  target_compile_definitions(mccl PRIVATE "HAVE_CPLUS_DEMANGLE=1")
  target_compile_definitions(mccl PRIVATE "HAVE_DECL_BASENAME=1")
endif()
if(${mxcc_version_string} VERSION_GREATER_EQUAL "6.1.33591")
  set(LL128_ENABLED ON)
  target_compile_definitions(mccl PRIVATE ENABLE_LL128)
  message(STATUS "LL128 protocol enabled")
endif()

## Set MXCCL compile options
#target_compile_options(mccl PRIVATE -parallel-jobs=12)
target_compile_options(mccl PRIVATE -Werror=uninitialized -Werror=sometimes-uninitialized)
target_compile_options(mccl PRIVATE -Wno-format-nonliteral)
target_compile_options(mccl PRIVATE -fgpu-rdc)               # Generate relocatable device code (required for extern __shared__)
target_compile_options(mccl PRIVATE --maca-link)

## NOTE: This is currently being handled by maca-cmake, however may need to be re-enabled in the future
#foreach(target ${GPU_TARGETS})
#  target_compile_options(mccl PRIVATE --offload-arch=${target})
#endforeach()

if(BUILD_ADDRESS_SANITIZER)
  target_compile_options(mccl PRIVATE -fsanitize=address -shared-libasan)
endif()
if(TIMETRACE)
  target_compile_options(mccl PRIVATE -ftime-trace)
endif()

## Set MCCL linked library directories
# target_link_directories(mccl PRIVATE ${MACA_SMI_LIB_DIR})

## Set MCCL linked libraries
if (HAVE_BFD)
  target_link_libraries(mccl PRIVATE bfd)
  if(HAVE_IBERTY)
    target_link_libraries(mccl PRIVATE iberty z)
  endif()
endif()
if (MCTX)
  target_link_libraries(mccl PRIVATE -lmctx)
endif()
# link configurations
link_directories(${CMAKE_INSTALL_PREFIX}/lib)
target_link_libraries(mccl PRIVATE -fgpu-rdc)             # Required when linking relocatable device code
#target_link_libraries(mccl PRIVATE   Threads::Threads)
target_link_libraries(mccl PRIVATE   dl)
# target_link_libraries(mccl PRIVATE   ${MACA_SMI_LIBRARIES})
# target_link_libraries(mccl INTERFACE mcr::host)
# target_link_libraries(mccl PRIVATE   mcr::device)

## Set MXCCL link options
set(LINK_FLAGS "--maca-link")
set(CMAKE_SHARED_LINKER_FLAGS "${LINK_FLAGS}")
set(CMAKE_EXE_LINKER_FLAGS    "${LINK_FLAGS}")
target_link_options(mccl PRIVATE --maca-link)
#target_link_options(mccl PRIVATE -parallel-jobs=16)       # Use multiple threads to link
if(BUILD_ADDRESS_SANITIZER)
  target_link_options(mccl PRIVATE -fuse-ld=lld)
endif()
if(TIMETRACE)
  target_link_options(mccl PRIVATE -ftime-trace)
endif()

if(NOT BUILD_SHARED_LIBS)
  message(STATUS "Building static MCCL library")
else()
  message(STATUS "Building shared MCCL library")
endif()

## Track linking time
set_property(TARGET mccl PROPERTY RULE_LAUNCH_LINK "${CMAKE_COMMAND} -E time")

# Install settings
#==================================================================================================
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/include/mxccl/mxccl.h DESTINATION include/mxccl)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/libmccl.so DESTINATION lib)

if(NOT DEFINED MCCL_BUILD_ONLY)
  if(${PACKAGE_LOCATION} STREQUAL "package")
    include(cmake/CPack_1.cmake)
  else()
    include(cmake/CPack.cmake)
  endif()
endif()