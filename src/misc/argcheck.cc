/*************************************************************************
 * Copyright (c) 2019-2022, NVIDIA CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "argcheck.h"
#include "comm.h"

mcclResult_t CudaPtrCheck(const void* pointer, struct mcclComm* comm, const char* ptrname, const char* opname) {
  mcPointerAttribute_t attr;
  mcError_t err = mcPointerGetAttributes(&attr, pointer);
  if (err != mcSuccess || attr.devicePointer == NULL) {
    WARN("%s : %s %p is not a valid pointer", opname, ptrname, pointer);
    return mcclInvalidArgument;
  }
#if CUDART_VERSION >= 10000
  if (attr.type == mcMemoryTypeDevice && attr.device != comm->cudaDev) {
#else
  if (attr.memoryType == mcMemoryTypeDevice && attr.device != comm->cudaDev) {
#endif
    WARN("%s : %s allocated on device %d mismatchs with NCCL device %d", opname, ptrname, attr.device, comm->cudaDev);
    return mcclInvalidArgument;
  }
  return mcclSuccess;
}

mcclResult_t PtrCheck(void* ptr, const char* opname, const char* ptrname) {
  if (ptr == NULL) {
    WARN("%s : %s argument is NULL", opname, ptrname);
    return mcclInvalidArgument;
  }
  return mcclSuccess;
}

mcclResult_t ArgsCheck(struct mcclInfo* info) {
  // First, the easy ones
  if (info->root < 0 || info->root >= info->comm->nRanks) {
    WARN("%s : invalid root %d (root should be in the 0..%d range)", info->opName, info->root, info->comm->nRanks);
    return mcclInvalidArgument;
  }
  if (info->datatype < 0 || info->datatype >= mcclNumTypes) {
    WARN("%s : invalid type %d", info->opName, info->datatype);
    return mcclInvalidArgument;
  }
  // Type is OK, compute nbytes. Convert Allgather/Broadcast/P2P calls to chars.
  NCCLCHECK(mcclInfoSetDerived(info, info->comm->nRanks));

  if (info->op < 0 || mcclMaxRedOp < info->op) {
    WARN("%s : invalid reduction operation %d", info->opName, info->op);
    return mcclInvalidArgument;
  }
  int opIx = int(mcclUserRedOpMangle(info->comm, info->op)) - int(mcclNumOps);
  if (mcclNumOps <= info->op &&
      (info->comm->userRedOpCapacity <= opIx || info->comm->userRedOps[opIx].freeNext != -1)) {
    WARN("%s : reduction operation %d unknown to this communicator", info->opName, info->op);
    return mcclInvalidArgument;
  }

  if (info->comm->checkPointers) {
    if ((info->coll == mcclFuncSend || info->coll == mcclFuncRecv)) {
      if (info->count >0)
        NCCLCHECK(CudaPtrCheck(info->recvbuff, info->comm, "buff", info->opName));
    } else {
      // Check CUDA device pointers
      if (info->coll != mcclFuncBroadcast || info->comm->rank == info->root) {
        NCCLCHECK(CudaPtrCheck(info->sendbuff, info->comm, "sendbuff", info->opName));
      }
      if (info->coll != mcclFuncReduce || info->comm->rank == info->root) {
        NCCLCHECK(CudaPtrCheck(info->recvbuff, info->comm, "recvbuff", info->opName));
      }
    }
  }
  return mcclSuccess;
}
