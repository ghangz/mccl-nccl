/*************************************************************************
 * Copyright (c) 2015-2021, NVIDIA CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "device.h"
#include "collectives.h"
#include "common.h"

__shared__ mcclShmemData mcclShmem;
#if __CUDA_ARCH__ < 700
  __shared__ ulong2 mcclShmemPerWarp[mcclShmemScratchWarpSize()*(NCCL_MAX_NTHREADS/WARP_SIZE)/sizeof(ulong2)];
#endif

struct RunWorkNop {
  __device__ void run(mcclWork *w) {}
};

__launch_bounds__(NCCL_MAX_NTHREADS, 1) __global__ void mcclDevKernel_Generic(struct mcclDevComm* comm, uint64_t channelMask, struct mcclWork* workHead) {
  mcclKernelMain<-1, RunWorkNop, false>(comm, channelMask, workHead);
}
#ifdef ENABLE_COLLTRACE
__launch_bounds__(NCCL_MAX_NTHREADS, 1) __global__ void mcclDevKernelDebug_Generic(struct mcclDevComm* comm, uint64_t channelMask, struct mcclWork* workHead) {
  mcclKernelMain<-1, RunWorkNop, true>(comm, channelMask, workHead);
}
#endif

#ifdef USE_INDIRECT_FUNCTION_CALL
__device__ void mcclDevFunc_Nop();
#else
__device__ __attribute__((noinline)) void mcclDevFunc_Nop();
#endif
