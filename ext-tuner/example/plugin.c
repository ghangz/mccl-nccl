/*************************************************************************
 * Copyright (c) 2015-2019, NVIDIA CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "tuner.h"

#define __hidden __attribute__ ((visibility("hidden")))

__hidden mcclResult_t pluginInit(size_t nRanks, size_t nNodes, mcclDebugLogger_t logFunction) { return mcclSuccess; }

__hidden mcclResult_t pluginGetCollInfo(mcclFunc_t collType, size_t nBytes,
                              int collNetSupport, int nvlsSupport, int numPipeOps,
                              int *algorithm, int *protocol, int* nChannels) { *algorithm = NCCL_ALGO_RING; *protocol = NCCL_PROTO_SIMPLE; return mcclSuccess; }

__hidden mcclResult_t pluginDestroy() { return mcclSuccess; }

#define PLUGIN_NAME "Example"

const mcclTuner_v1_t mcclTunerPlugin_v1 = {
  .name = PLUGIN_NAME,
  .init = pluginInit,
  .getCollInfo = pluginGetCollInfo,
  .destroy = pluginDestroy
};
