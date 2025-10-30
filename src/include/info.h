/*************************************************************************
 * Copyright (c) 2019-2022, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) 2019-2022 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef NCCL_INFO_H_
#define NCCL_INFO_H_

#include "mccl.h"
#include "device.h"
#include "collectives.h"
#include "core.h"
#include "utils.h"
#include "strongstream.h"
#define NCCL_MAX_LOCAL_RANKS 64

typedef enum : uint8_t {
  mcclPatternRing,
  mcclPatternRingTwice,
  mcclPatternPipelineFrom,
  mcclPatternPipelineTo,
  mcclPatternTreeUp,
  mcclPatternTreeDown,
  mcclPatternTreeUpDown,
  mcclPatternCollnetChain,
  mcclPatternCollnetDirect,
  mcclPatternNvls,
  mcclPatternNvlsTree,
  mcclPatternSend,
  mcclPatternRecv
} mcclPattern_t;

enum mcclRegBufferType {
  NCCL_REGULAR_BUFFER = 0,
  NCCL_IPC_REG_BUFFER = 1,
  NCCL_NVLS_REG_BUFFER = 2,
  NCCL_REG_BUFFER_NUM = 3
};

// Used to pass NCCL call information between functions
struct mcclInfo {
  mcclFunc_t coll;
  const char* opName;
  // NCCL Coll Args
  const void* sendbuff;
  void* recvbuff;
  size_t count;
  mcclDataType_t datatype;
  mcclRedOp_t op;
  int root; // peer for p2p operations
  mcclComm_t comm;
  mcStream_t stream;
  // Algorithm details
  int chunkSteps;
  int sliceSteps;
  // Computed later
  mcclDevRedOpFull opFull;
  mcclPattern_t pattern;
  size_t nBytes;
  size_t aggnBytes;
  size_t workBytes;
  size_t sendbuffSize;
  size_t recvbuffSize;
  int stepSize;
  int chunkCount;
  int chunkSize;
  int channelId;
  int workFuncIndex;
  mcclRegBufferType regBufType;
  void* regBufSend[NCCL_MAX_LOCAL_RANKS];
  void* regBufRecv[NCCL_MAX_LOCAL_RANKS];
  // Need to initialize
  int nThreads;
  int nChannels;
  int algorithm;
  int protocol;
  bool userTuned;
  struct mcclInfo *next;
};

inline mcclResult_t mcclInfoSetDerived(struct mcclInfo* info, int nRanks) {
  info->nBytes = info->workBytes = info->count * mcclTypeSize(info->datatype);
  if (info->coll == mcclFuncAllGather || info->coll == mcclFuncBroadcast || info->coll == mcclFuncAllToAllPivot) {
    info->count = info->workBytes;
    info->datatype = mcclInt8;
  }
  if (info->coll == mcclFuncAllGather || info->coll == mcclFuncReduceScatter) info->nBytes *= nRanks; // count is per rank

  /* compute buffer size for NVLS buffer registration */
  if (info->coll == mcclFuncAllGather) {
    info->sendbuffSize = info->workBytes;
    info->recvbuffSize = info->sendbuffSize * nRanks;
  } else if (info->coll == mcclFuncReduceScatter) {
    info->recvbuffSize = info->workBytes;
    info->sendbuffSize = info->recvbuffSize * nRanks;
  } else {
    info->sendbuffSize = info->recvbuffSize = info->workBytes;
  }
  return mcclSuccess;
}

struct mcclTaskColl {
  struct mcclTaskColl* next;
  mcclFunc_t func;
  void const* sendbuff;
  void* recvbuff;
  size_t count;
  int root;
  mcclDataType_t datatype;
  mcclDevRedOpFull op;
  int chunkSteps, sliceSteps;
  struct mcclInfo info;
};
struct mcclTaskP2p {
  mcclTaskP2p *next;
  void *buff;
  size_t bytes;
  // Stateful chunk index. If a p2p gets "cut" over two plans this keeps track
  // of where it left off.
  int chunk;
};

struct mcclCudaStreamList {
  struct mcclCudaStreamList *next;
  mcStream_t stream;
};
struct mcclTasks {
  struct Peer {
    bool sendSeen, recvSeen;
    struct mcclIntruQueue<struct mcclTaskP2p, &mcclTaskP2p::next> sendQueue;
    struct mcclIntruQueue<struct mcclTaskP2p, &mcclTaskP2p::next> recvQueue;
  };
  struct mcclIntruQueue<struct mcclInfo, &mcclInfo::next> collQueue;
  // Queue for user-tuned executed collectives
  struct mcclIntruQueue<struct mcclInfo, &mcclInfo::next> collTunedQueue;
  // Queue for continuous bytes distribution (CBD) collectives
  struct mcclIntruQueue<struct mcclInfo, &mcclInfo::next> collCBDQueue;
  // Queue for collnet
  struct mcclIntruQueue<struct mcclInfo, &mcclInfo::next> collnetQueue;
  size_t workBytesTotal;
  int usableChannels;
  bool sorted;
  struct Peer* peers/*[nRanks]*/;
  int *p2pSendOrder, *p2pRecvOrder;
  int p2pOrderSteps;
  int nTasksColl, nTasksP2p;

  // The list of user streams aggregated over all tasks present.
  struct mcclCudaStreamList* streams;
  // Keep track of the number of user streams
  int numStreams;
  // The most recent user stream. Ignored if streams==nullptr
  mcStream_t streamRecent;
  // The graph capturing all user streams or invalid if none. Thus we restrict the
  // user that all streams must be captured in the same graph or not captured
  // at all. Technically we could probably relax this, but that would mean
  // collecting a different `mcclTasks` per graph and one for non-graph.
  struct mcclCudaGraph capturingGraph;
};

#endif