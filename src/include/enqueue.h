/*************************************************************************
 * Copyright (c) 2015-2022, NVIDIA CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef NCCL_ENQUEUE_H_
#define NCCL_ENQUEUE_H_

#include "comm.h"
#include "group.h"
#include "collectives.h"
#include "utils.h"

#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__))
struct tuningNode {
  uint64_t nBytes;
  int16_t algo;
  int16_t proto;
};
#endif

#define NCCL_LL_ALIGNMENT_PER_THREAD sizeof(uint64_t)
#define NCCL_LL128_ALIGNMENT_PER_WARP 480
#define NCCL_SIMPLE_ALIGNMENT (32 * 8LL * 16LL)
#define NCCL_BYTES_ALIGNMENT 16

mcclResult_t mcclInitKernelsForDevice(int cudaArch, size_t* maxStackSize);
mcclResult_t mcclEnqueueCheck(struct mcclInfo* info);
mcclResult_t mcclLaunchPrepare(struct mcclComm* comm);
mcclResult_t mcclLaunchKernelBefore_NoUncapturedCuda(struct mcclComm* comm, struct mcclKernelPlan* plan);
mcclResult_t mcclLaunchKernel(struct mcclComm* comm, struct mcclKernelPlan* plan);
mcclResult_t mcclLaunchKernelAfter_NoCuda(struct mcclComm* comm, struct mcclKernelPlan* plan);
mcclResult_t mcclLaunchFinish(struct mcclComm* comm);

#endif // End include guard
