/*************************************************************************
 * Copyright (c) 2017-2022, NVIDIA CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef NCCL_DEBUG_H_
#define NCCL_DEBUG_H_

typedef enum {NCCL_LOG_NONE=0, NCCL_LOG_VERSION=1, NCCL_LOG_WARN=2, NCCL_LOG_INFO=3, NCCL_LOG_ABORT=4, NCCL_LOG_TRACE=5} mcclDebugLogLevel;
typedef enum {NCCL_INIT=1, NCCL_COLL=2, NCCL_P2P=4, NCCL_SHM=8, NCCL_NET=16, NCCL_GRAPH=32, NCCL_TUNING=64, NCCL_ENV=128, NCCL_ALLOC=256, NCCL_CALL=512, NCCL_PROXY=1024, NCCL_NVLS=2048, NCCL_ALL=~0} mcclDebugLogSubSys;

typedef void (*mcclDebugLogger_t)(mcclDebugLogLevel level, unsigned long flags, const char *file, int line, const char *fmt, ...);

// NOTE: MUST align with the list in generated files(device_table.h && host_table.cpp)
#define NCCL_NUM_ONERANK 10
#define FUNC_INDEX_TOTAL 836 + NCCL_NUM_ONERANK

#define NCCL_NUM_FUNCTIONS 5 // Send/Recv not included for now
typedef enum {
  mcclFuncBroadcast = 0,
  mcclFuncReduce = 1,
  mcclFuncAllGather = 2,
  mcclFuncReduceScatter = 3,
  mcclFuncAllReduce = 4,
  mcclFuncSendRecv = 5,
  mcclFuncSend = 6,
  mcclFuncRecv = 7,
  mcclFuncAllToAllPivot = 8,
  mcclNumFuncs = 9
} mcclFunc_t;

#define NCCL_NUM_ALGORITHMS 6 // Tree/Ring/CollNet*
#define NCCL_ALGO_UNDEF -1
#define NCCL_ALGO_TREE 0
#define NCCL_ALGO_RING 1
#define NCCL_ALGO_COLLNET_DIRECT 2
#define NCCL_ALGO_COLLNET_CHAIN 3
#define NCCL_ALGO_NVLS 4
#define NCCL_ALGO_NVLS_TREE 5

#define NCCL_NUM_PROTOCOLS 3 // Simple/LL/LL128
#define NCCL_PROTO_UNDEF -1
#define NCCL_PROTO_LL 0
#define NCCL_PROTO_LL128 1
#define NCCL_PROTO_SIMPLE 2

#define NCCL_NUM_FLOATS 4 // half/float/double/mccl_bfloat16

#endif