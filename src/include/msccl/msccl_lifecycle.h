/*************************************************************************
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT License.
 ************************************************************************/

#ifndef MSCCL_LIFECYCLE_H_
#define MSCCL_LIFECYCLE_H_

#include "enqueue.h"

#include "msccl/msccl_struct.h"

bool mscclEnabled();
bool mscclForceEnabled();

void mscclSetIsCallerFlag();
void mscclClearIsCallerFlag();
bool mscclIsCaller();

bool mscclAvailable();

mcclResult_t mscclSchedulerInit(mcclComm_t comm, int* numChannelsRequired);

mcclResult_t mscclInit(mcclComm_t comm);

mcclResult_t mscclGroupStart();

mcclResult_t mscclEnqueueCheck(
    const void* sendbuff, const size_t sendcounts[], const size_t sdispls[],
    void* recvbuff, const size_t recvcounts[], const size_t rdispls[],
    size_t count, mcclDataType_t datatype, int root, int peer, mcclRedOp_t op,
    mscclFunc_t mscclFunc, mcclComm_t comm, mcStream_t stream);

mcclResult_t mscclGroupEnd();

mcclResult_t mscclTeardown();

size_t mscclKernMaxLocalSize();

#endif
