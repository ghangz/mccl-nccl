/*************************************************************************
 * Copyright (c) 2016-2022, NVIDIA CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef NCCL_SHM_H_
#define NCCL_SHM_H_

#include "mccl.h"
#include <sys/types.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

typedef void* mcclShmHandle_t;
mcclResult_t mcclShmOpen(char* shmPath, size_t shmSize, void** shmPtr, void** devShmPtr, int refcount, mcclShmHandle_t* handle);
mcclResult_t mcclShmClose(mcclShmHandle_t handle);
mcclResult_t mcclShmUnlink(mcclShmHandle_t handle);

struct mcclShmemCollBuff {
  volatile size_t *cnt[2];
  volatile void *ptr[2];
  int round;
  size_t maxTypeSize;
};

mcclResult_t mcclShmemAllgather(struct mcclComm *comm, struct mcclShmemCollBuff *shmem, void *sendbuff, void *recvbuff, size_t typeSize);

#endif
