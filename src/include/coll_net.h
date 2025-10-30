/*************************************************************************
 * Copyright (c) 2016-2022, NVIDIA CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef COLL_NET_H_
#define COLL_NET_H_

#include "mccl.h"
#include "mccl_net.h"

typedef char collNetHandle_t[NCCL_NET_HANDLE_MAXSIZE];

// Translation to external API
static const char* collNetName(struct mcclComm* comm) { return comm->mcclCollNet->name; }
static mcclResult_t collNetDevices(struct mcclComm* comm, int* ndev) { NCCLCHECK(comm->mcclCollNet->devices(ndev)); return mcclSuccess; }
static mcclResult_t collNetGetProperties(struct mcclComm* comm, int dev, mcclNetProperties_t* props) { NCCLCHECK(comm->mcclCollNet->getProperties(dev, props)); return mcclSuccess; }
static mcclResult_t collNetListen(struct mcclComm* comm, int dev, void* handle, void** listenComm) { NCCLCHECK(comm->mcclCollNet->listen(dev, handle, listenComm)); return mcclSuccess; }
static mcclResult_t collNetConnect(struct mcclComm* comm, void* handles[], int nranks, int rank, void* listenComm, void** collComm) { NCCLCHECK(comm->mcclCollNet->connect(handles, nranks, rank, listenComm, collComm)); return mcclSuccess; }
static mcclResult_t collNetReduceSupport(struct mcclComm* comm, mcclDataType_t dataType, mcclRedOp_t redOp, int* supported) { NCCLCHECK(comm->mcclCollNet->reduceSupport(dataType, redOp, supported)); return mcclSuccess; }
static mcclResult_t collNetRegMr(struct mcclComm* comm, void* collComm, void* data, size_t size, int type, void** mhandle) { NCCLCHECK(comm->mcclCollNet->regMr(collComm, data, size, type, mhandle)); return mcclSuccess; }
/* DMA-BUF support */
static mcclResult_t collNetRegMrDmaBuf(struct mcclComm* comm, void* collComm, void* data, size_t size, int type, uint64_t offset, int fd, void** mhandle) { NCCLCHECK(comm->mcclCollNet->regMrDmaBuf(collComm, data, size, type, offset, fd, mhandle)); return mcclSuccess; }
static mcclResult_t collNetDeregMr(struct mcclComm* comm, void* collComm, void* mhandle) { NCCLCHECK(comm->mcclCollNet->deregMr(collComm, mhandle)); return mcclSuccess; }
static mcclResult_t collNetIallreduce(struct mcclComm* comm, void* collComm, void* sendData, void* recvData, int count, mcclDataType_t dataType, mcclRedOp_t redOp, void* sendMhandle, void* recvMhandle,  void** request) {
  NCCLCHECK(comm->mcclCollNet->iallreduce(collComm, sendData, recvData, count, dataType, redOp, sendMhandle, recvMhandle, request)); return mcclSuccess; }
static mcclResult_t collNetIflush(struct mcclComm* comm, void* collComm, void* data, int size, void* mhandle, void** request) { NCCLCHECK(comm->mcclCollNet->iflush(collComm, data, size, mhandle, request)); return mcclSuccess; }
static mcclResult_t collNetTest(struct mcclComm* comm, void* request, int* done, int* size) { NCCLCHECK(comm->mcclCollNet->test(request, done, size)); return mcclSuccess; }
static mcclResult_t collNetCloseColl(struct mcclComm* comm, void* collComm) { NCCLCHECK(comm->mcclCollNet->closeColl(collComm)); return mcclSuccess; }
static mcclResult_t collNetCloseListen(struct mcclComm* comm, void* listenComm) { NCCLCHECK(comm->mcclCollNet->closeListen(listenComm)); return mcclSuccess; }

static int collNetSupport(struct mcclComm* comm) { return comm->mcclCollNet != nullptr ? 1 : 0; }

#endif
