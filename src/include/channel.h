/*************************************************************************
 * Copyright (c) 2015-2019, NVIDIA CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef NCCL_CHANNEL_H_
#define NCCL_CHANNEL_H_
#include "comm.h"

mcclResult_t initChannel(struct mcclComm* comm, int channelid);
mcclResult_t initNvlsChannel(struct mcclComm* comm, int channelId, struct mcclComm* parent, bool share);
mcclResult_t initCollnetChannel(struct mcclComm* comm, int channelId, struct mcclComm* parent, bool share);
mcclResult_t freeChannel(struct mcclChannel* channel, int nRanks, int collnetNRanks, int nvlsNRanks);
static mcclResult_t mcclChannelComputeBase(struct mcclComm* comm, int peer, int coll, int*channelBase) {
  int p2pGroupSize = NCCL_MAX_WORK_ELEMENTS_P2P/2;
  int peerNode = comm->rankToNode[peer];
  int peerIndex = comm->rankToLocalRank[peer];
  int nsteps = comm->maxLocalRanks;
  int rankIndex = comm->rankToLocalRank[comm->rank];
  int step, delta;
  if (coll == mcclFuncSend) {
    step = (nsteps + peerIndex - rankIndex)%nsteps;
    delta = (comm->nNodes + peerNode - comm->node) % comm->nNodes;
  } else if (coll == mcclFuncRecv) {
    step = (nsteps + rankIndex - peerIndex)%nsteps;
    delta = (comm->nNodes + comm->node - peerNode) % comm->nNodes;
  } else {
    return mcclInternalError;
  }
  *channelBase = comm->nNodes > 1 ? delta+(step/p2pGroupSize) : step;
  return mcclSuccess;
}

static mcclResult_t mcclChannelComputeFromBase(struct mcclComm* comm, int base, int channelInc, int*channelId) {
  //*channelId = (base+comm->p2pChannels[channelInc]) % comm->p2pnChannels;
  *channelId = (comm->p2pChannels[base%comm->p2pnChannels]+channelInc) % comm->p2pnChannels;
  return mcclSuccess;
}

static mcclResult_t mcclChannelCompute(struct mcclComm* comm, int peer, int channelInc, int coll, int*channelId) {
  int base;
  NCCLCHECK(mcclChannelComputeBase(comm, peer, coll, &base));
  NCCLCHECK(mcclChannelComputeFromBase(comm, base, channelInc, channelId));
  return mcclSuccess;
}

#endif
