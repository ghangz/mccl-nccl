/*************************************************************************
 * Copyright (c) 2016-2022, NVIDIA CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef NCCL_INT_NET_H_
#define NCCL_INT_NET_H_

#include "mccl.h"
#include "mccl_net.h"
#include "comm.h"
#include "checks.h"

typedef char mcclNetHandle_t[NCCL_NET_HANDLE_MAXSIZE];

mcclResult_t mcclNetPluginInit();
mcclResult_t mcclNetInit(struct mcclComm* comm);
int mcclNetVersion(struct mcclComm* comm);

// Test whether the current GPU support GPU Direct RDMA.
mcclResult_t mcclGpuGdrSupport(struct mcclComm* comm, int* gdrSupport);

extern mcclNet_t mcclNetIb;
extern mcclNet_t mcclNetSocket;

#endif
