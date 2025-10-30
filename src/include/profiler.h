/*************************************************************************
 * Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef NCCL_PROFILER_H_
#define NCCL_PROFILER_H_

#include "proxy.h"

enum mcclProxyProfileState {
  mcclProxyProfileBegin = 0,

  mcclProxyProfileSendGPUWait = 1,
  mcclProxyProfileSendWait = 2,

  mcclProxyProfileRecvWait = 1,
  mcclProxyProfileRecvFlushWait = 2,
  mcclProxyProfileRecvGPUWait = 3,

  mcclProxyProfileEnd = 4,

  mcclProxyProfileSleep = 8,
  mcclProxyProfileWakeup = 9,

  mcclProxyProfileIdle = 16,
  mcclProxyProfileActive = 17,

  mcclProxyProfileAppend = 24,
  mcclProxyProfileAppendEnd = 25
};

mcclResult_t mcclProfilingRecord(struct mcclProxyArgs* args, int sub, int step, int state);
void mcclProfilingDump();

#endif
