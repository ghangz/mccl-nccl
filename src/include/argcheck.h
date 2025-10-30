/*************************************************************************
 * Copyright (c) 2019, NVIDIA CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef NCCL_ARGCHECK_H_
#define NCCL_ARGCHECK_H_

#include "core.h"
#include "info.h"

mcclResult_t PtrCheck(void* ptr, const char* opname, const char* ptrname);
mcclResult_t ArgsCheck(struct mcclInfo* info);
mcclResult_t CudaPtrCheck(const void* pointer, struct mcclComm* comm, const char* ptrname, const char* opname);

#endif
