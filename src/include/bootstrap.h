/*************************************************************************
 * Copyright (c) 2015-2022, NVIDIA CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef NCCL_BOOTSTRAP_H_
#define NCCL_BOOTSTRAP_H_

#include "mccl.h"
#include "comm.h"

struct mcclBootstrapHandle {
  uint64_t magic;
  union mcclSocketAddress addr;
};
static_assert(sizeof(struct mcclBootstrapHandle) <= sizeof(mcclUniqueId), "Bootstrap handle is too large to fit inside NCCL unique ID");

mcclResult_t bootstrapNetInit();
mcclResult_t bootstrapCreateRoot(struct mcclBootstrapHandle* handle, bool idFromEnv);
mcclResult_t bootstrapGetUniqueId(struct mcclBootstrapHandle* handle);
#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__)) && !defined(MN_MIXED)
mcclResult_t bootstrapInit(struct mcclBootstrapHandle* handle, struct mcclComm* comm, int* rootPid);
#else
mcclResult_t bootstrapInit(struct mcclBootstrapHandle* handle, struct mcclComm* comm);
#endif
mcclResult_t bootstrapSplit(struct mcclBootstrapHandle* handle, struct mcclComm* comm, struct mcclComm* parent, int color, int key, int* parentRanks);
mcclResult_t bootstrapAllGather(void* commState, void* allData, int size);
mcclResult_t bootstrapSend(void* commState, int peer, int tag, void* data, int size);
mcclResult_t bootstrapRecv(void* commState, int peer, int tag, void* data, int size);
mcclResult_t bootstrapBarrier(void* commState, int *ranks, int rank, int nranks, int tag);
mcclResult_t bootstrapIntraNodeAllGather(void* commState, int *ranks, int rank, int nranks, void* allData, int size);
mcclResult_t bootstrapIntraNodeBroadcast(void* commState, int *ranks, int rank, int nranks, int root, void* bcastData, int size);
mcclResult_t bootstrapClose(void* commState);
mcclResult_t bootstrapAbort(void* commState);
#endif
