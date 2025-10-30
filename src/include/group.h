/*************************************************************************
 * Copyright (c) 2015-2017, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) Microsoft Corporation. Licensed under the MIT License.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef NCCL_GROUP_H_
#define NCCL_GROUP_H_

#include "mccl.h"
#include "comm.h"

mcclResult_t mcclGroupErrCheck(mcclResult_t ret);
void mcclGroupCommJoin(struct mcclComm* comm);
void mcclGroupCommPreconnect(struct mcclComm* comm);
mcclResult_t mcclGroupCommLeave(struct mcclComm* comm);
mcclResult_t mcclGroupJobAbort(struct mcclGroupJob* groupJob);
mcclResult_t mcclGroupJobComplete(struct mcclGroupJob *groupJob);

typedef mcclResult_t(*mcclInitFunc_t)(mcclComm_t* newcomm, int ndev, mcclUniqueId commId, int myrank, int cudaDev);

mcclResult_t mcclAsyncInit(mcclInitFunc_t func, mcclComm_t* newcomm, int ndev, mcclUniqueId commId, int myrank, int cudaDev);

typedef enum mcclGroupJobState {
  mcclGroupJobRunning = 0,
  mcclGroupJobDone    = 1,
  mcclGroupJobJoined  = 2,
} mcclGroupJobState_t;

struct mcclAsyncJob {
  struct mcclAsyncJob* next;
  pthread_t thread;
  mcclResult_t result;
  mcclResult_t(*func)(struct mcclAsyncJob*);
  void(*undo)(struct mcclAsyncJob*);
  void(*destructor)(void*);
  mcclGroupJobState_t state;
  volatile uint32_t *abortFlag; /* point to comm abortFlag */
  volatile uint32_t *childAbortFlag; /* point to child abortFlag */
  mcclComm_t comm;
};

mcclResult_t mcclAsyncLaunch(
  struct mcclAsyncJob* job,
  mcclResult_t(*func)(struct mcclAsyncJob*),
  void(*undo)(struct mcclAsyncJob*),
  void(*destructor)(void*), mcclComm_t comm
);

struct mcclGroupJob {
  struct mcclAsyncJob base;
  struct mcclComm **groupCommHeadPtr;
  struct mcclComm **groupCommPreconnectHeadPtr;
  mcclResult_t *groupErrorPtr;
  volatile bool *abortFlagPtr;
  int *groupBlockingPtr;
  struct mcclIntruQueue<struct mcclAsyncJob, &mcclAsyncJob::next> *asyncJobsPtr;
  bool initialized;
};

mcclResult_t mcclGroupStartInternal();
mcclResult_t mcclGroupEndInternal();
mcclResult_t mcclAsyncJobComplete(struct mcclAsyncJob* job);

////////////////////////////////////////////////////////////////////////////////

extern __thread int mcclGroupDepth; // depth of mcclGroupStart nesting
extern __thread mcclResult_t mcclGroupError;
extern __thread struct mcclComm* mcclGroupCommHead;
extern __thread struct mcclComm* mcclGroupCommPreconnectHead;
extern __thread int mcclGroupBlocking;
extern __thread struct mcclGroupJob *mcclGroupJobMainPtr;
extern __thread struct mcclGroupJob mcclGroupJobMain;

static inline void groupResetJobState() {
  mcclGroupBlocking = -1;
  mcclGroupJobMainPtr = NULL;
  memset(&mcclGroupJobMain, 0, sizeof(struct mcclGroupJob));
  return;
}

static inline mcclResult_t groupJobComplete(struct mcclGroupJob* job) {
  mcclResult_t ret = mcclSuccess;
  if (job) {
    ret = mcclAsyncJobComplete(&job->base);
    groupResetJobState();
  }
  return ret;
}

inline mcclResult_t mcclGroupErrCheck(mcclResult_t ret) {
  if (mcclGroupDepth > 0) {
    if (ret != mcclSuccess && ret != mcclInProgress) mcclGroupError = ret;
  }
  return ret;
}

// Add comm to this thread's group
inline void mcclGroupCommJoin(struct mcclComm* comm) {
  if (comm->groupNext == reinterpret_cast<struct mcclComm*>(0x1)) {
    // Insert comm into mcclGroupCommHead adjacent to sibling comms. This preserves
    // the users program order yet insures siblings occur consecutively. This
    // is required by doLaunches() in "group.cc".
    struct mcclComm** pp = &mcclGroupCommHead;
    while (*pp != nullptr && comm->intraComm0 != (*pp)->intraComm0)
      pp = &(*pp)->groupNext;
    comm->groupNext = *pp;
    *pp = comm;
    // Comms gets a new memory stack scope upon joining. Each task batched for
    // this comm is allocated there.
    mcclMemoryStackPush(&comm->memScoped);
  }

  mcclGroupBlocking = comm->config.blocking;
}

// Add comm to this thread's group needing preconnect
inline void mcclGroupCommPreconnect(struct mcclComm* comm) {
  if (comm->preconnectNext == reinterpret_cast<struct mcclComm*>(0x1)) {
    comm->preconnectNext = mcclGroupCommPreconnectHead;
    mcclGroupCommPreconnectHead = comm;
  }
}

// Comm has left group
inline mcclResult_t mcclGroupCommLeave(struct mcclComm* comm) {
  comm->groupNext = reinterpret_cast<struct mcclComm*>(0x1);
  mcclMemoryStackPop(&comm->memScoped);
  return mcclSuccess;
}

#endif
