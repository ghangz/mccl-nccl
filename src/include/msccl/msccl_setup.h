/*************************************************************************
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT License.
 ************************************************************************/

#ifndef MSCCL_SETUP_H_
#define MSCCL_SETUP_H_

#include <mcr/mc_runtime.h>

#include "comm.h"
#include "msccl/msccl_struct.h"

mcclResult_t mscclGetCaptureStatus(mcStream_t stream);

mcclResult_t mscclSetupScratch(struct mscclAlgo* hostAlgo, mcStream_t stream);

mcclResult_t mscclSetupSyncFlags(mcStream_t stream);

mcclResult_t mscclSetupConnections(struct mscclAlgo* hostAlgo, mcclComm_t comm);

mcclResult_t mscclSetupCount(struct mscclAlgo* hostAlgo, mcclComm_t comm, size_t count, mcclDataType_t dataType);

mcclResult_t mscclSetupProxy(struct mscclAlgo* hostAlgo, mcclComm_t comm, mcStream_t stream);

mcclResult_t mscclSetupKernel(const void* sendBuff, void* recvBuff, size_t count,
    mcclDataType_t dataType, mcclRedOp_t op, struct mscclAlgo* hostAlgo, struct mscclAlgo* devAlgo,
    mcclComm_t comm, mcStream_t stream);

mcclResult_t mscclInitWorkFifoStatus(mscclWorkFifoStatus* workFifoStatus);

mcclResult_t mscclDestroyWorkFifoStatus(mscclWorkFifoStatus* workFifoStatus);

#endif
