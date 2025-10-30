/*************************************************************************
 * Copyright (c) 2015-2022, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) 2019-2022 Advanced Micro Devices, Inc. All rights reserved.
 * Modifications Copyright (c) Microsoft Corporation. Licensed under the MIT License.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "group.h"
#include "debug.h"
#include "enqueue.h"
#include "transport.h"
#include "channel.h"
#include <assert.h>

__thread int mcclGroupDepth = 0; // depth of mcclGroupStart nesting
__thread mcclResult_t mcclGroupError = mcclSuccess;
__thread struct mcclComm* mcclGroupCommHead = nullptr;
__thread struct mcclComm* mcclGroupCommPreconnectHead = nullptr;
__thread struct mcclIntruQueue<struct mcclAsyncJob, &mcclAsyncJob::next> mcclAsyncJobs;
__thread struct mcclGroupJob *mcclGroupJobMainPtr = NULL;
__thread struct mcclGroupJob mcclGroupJobMain;
__thread int mcclGroupBlocking = -1; /* default mode */
__thread bool mcclGroupJobAbortFlag = false;

void* mcclAsyncJobMain(void* arg);

mcclResult_t mcclAsyncLaunch(
    struct mcclAsyncJob* job,
    mcclResult_t(*func)(struct mcclAsyncJob*),
    void(*undo)(struct mcclAsyncJob*),
    void(*destructor)(void*), mcclComm_t comm
  ) {
  mcclResult_t ret = mcclSuccess;

  if (mcclGroupDepth == 0) {
    ret = func(job);
    if (ret != mcclSuccess && undo) undo(job);
    if (destructor) destructor(job);
  } else {
    job->func = func;
    job->undo = undo;
    job->destructor = destructor;
    job->abortFlag = comm->abortFlag;
    job->childAbortFlag = comm->childAbortFlag;
    job->state = mcclGroupJobRunning;
    job->comm = comm;
    /* check if there are blocking and nonblocking comms at the same time in group. */
    if (mcclGroupBlocking == -1) {
      /* first met communicator */
      mcclGroupBlocking = comm->config.blocking;
    } else if (mcclGroupBlocking != comm->config.blocking) {
      WARN("Blocking and nonblocking communicators are not allowed in the same group.");
      ret = mcclInvalidArgument;
    }
    mcclIntruQueueEnqueue(&mcclAsyncJobs, job);
  }

  return ret;
}

void* mcclAsyncJobMain(void* arg) {
  struct mcclAsyncJob* job = (struct mcclAsyncJob*)arg;
  job->result = job->func(job);
  if (job->result != mcclSuccess) {
    INFO(NCCL_INIT,"%s:%d -> %d [Async thread]", __FILE__, __LINE__, job->result);
  }
  __atomic_store_n(&job->state, mcclGroupJobDone, __ATOMIC_RELEASE);
  return arg;
}

mcclResult_t mcclAsyncJobComplete(struct mcclAsyncJob* job) {
  mcclResult_t ret;
  SYSCHECK(pthread_join(job->thread, NULL), "pthread_join");
  if (job->result != mcclSuccess) {
    WARN("mcclAsyncJobComplete: job %p failed, job error %d", job, job->result);
  }
  ret = job->result;
  if (job->destructor) job->destructor((void*)job);
  return ret;
}

NCCL_API(mcclResult_t, mcclGroupStart);
mcclResult_t mcclGroupStart() {
  mcclResult_t ret = mcclSuccess;
  NVTX3_FUNC_RANGE_IN(mccl_domain);

  NCCLCHECK(mcclGroupStartInternal());
  TRACE_CALL("mcclGroupStart()");
  return ret;
}

mcclResult_t mcclGroupStartInternal() {
  mcclGroupDepth++;
  return mcclSuccess;
}

NCCL_API(mcclResult_t, mcclGroupEnd);
mcclResult_t mcclGroupEnd() {
  mcclResult_t ret = mcclSuccess;
  NVTX3_FUNC_RANGE_IN(mccl_domain);
  NCCLCHECKGOTO(mcclGroupEndInternal(), ret, exit);
  TRACE_CALL("mcclGroupEnd()");
exit:
  return ret;
}

struct mcclPreconnectJob {
  struct mcclAsyncJob base;
  struct mcclComm* comm;
};
mcclResult_t mcclPreconnectFunc(struct mcclAsyncJob* job_) {
  struct mcclPreconnectJob* job = (struct mcclPreconnectJob*)job_;
  struct mcclComm* comm = job->comm;
  CUDACHECK(mcSetDevice(comm->cudaDev));
  if (CPU_COUNT(&comm->cpuAffinity)) sched_setaffinity(0, sizeof(cpu_set_t), &comm->cpuAffinity);
  NCCLCHECK(mcclTransportP2pSetup(comm, NULL, 1));
  if (comm->p2pNet) NCCLCHECK(mcclTransportP2pSetup(comm, NULL, NCCL_CONN_IDX_P2P_NET));
  return mcclSuccess;
}

static mcclResult_t doLaunches(struct mcclComm* head) {
  mcclResult_t result = mcclSuccess;
  struct mcclComm* cliqueComm0 = head->intraComm0;
  struct mcclComm* cliqueHead = head;
  struct mcclComm* cliqueNextHead;
  bool useBarrier = mcclParamLaunchMode == mcclLaunchModeGroup;
  // This outer loop iterates over cliques of comms which are siblings of the
  // same global entity. We calculate a clique as all comms which have the same
  // `intraComm0` value.
  do {
    struct mcclComm* comm = cliqueHead;
    bool capturingYes = false, capturingNo = false;
    do {
      (mcclCudaGraphValid(comm->tasks.capturingGraph) ? capturingYes : capturingNo) = true;
      CUDACHECKGOTO(mcSetDevice(comm->cudaDev), result, failure);
      NCCLCHECKGOTO(mcclLaunchPrepare(comm), result, failure);
      if (useBarrier) mcclCommIntraBarrierIn(comm, 1);
      comm = comm->groupNext;
    } while (comm != nullptr && comm->intraComm0 == cliqueComm0);
    cliqueNextHead = comm;

    if (capturingYes && capturingNo) {
      // We have entered barriers but are aborting without leaving them. Thus
      // these comms are permanently trashed. We need a good mechanism for
      // tracking and reporting that.
      WARN("Either none or all communicators in a mcclGroup() can be CUDA graph captured.");
      result = mcclInvalidUsage;
      goto failure;
    }

    while (true) { // Iterate rounds of launches for clique.
      bool moreRounds = false;
      comm = cliqueHead;
      do { // Iterate clique members.
        struct mcclComm* next = comm->groupNext;
        if (useBarrier) {
          // Barrier reduction result tells us if this was the final round.
          moreRounds = 0 != mcclCommIntraBarrierOut(comm);
        } else {
          moreRounds |= comm->unlaunchedPlansHead != nullptr;
        }
        if (moreRounds) {
          // Pop next unlaunched kernel
          struct mcclKernelPlan* plan = comm->unlaunchedPlansHead;
          if (plan != nullptr) {
            comm->unlaunchedPlansHead = plan->next;
            CUDACHECKGOTO(mcSetDevice(comm->cudaDev), result, failure);
            NCCLCHECKGOTO(mcclLaunchKernelBefore_NoUncapturedCuda(comm, plan), result, failure);
            NCCLCHECKGOTO(mcclLaunchKernel(comm, plan), result, failure);
          }
          // Barrier reduction input indicates if we require further rounds.
          if (useBarrier) mcclCommIntraBarrierIn(comm, comm->unlaunchedPlansHead != nullptr ? 1 : 0);
          if (plan != nullptr) {
            NCCLCHECKGOTO(mcclLaunchKernelAfter_NoCuda(comm, plan), result, failure);
          }
        } else { // Final round.
          CUDACHECKGOTO(mcSetDevice(comm->cudaDev), result, failure);
          NCCLCHECKGOTO(mcclLaunchFinish(comm), result, failure);
        }
        comm = next;
      } while (comm != cliqueNextHead);
      if (!moreRounds) break;
    }
    cliqueHead = cliqueNextHead;
  } while (cliqueHead != nullptr);
failure:
  return result;
}

static inline void groupResetJobState(struct mcclGroupJob* job) {
  if (job) {
    if (job->groupBlockingPtr) *job->groupBlockingPtr = -1;
    if (job->abortFlagPtr) *job->abortFlagPtr = false;
    if (job->groupErrorPtr) *job->groupErrorPtr = mcclSuccess;
    if (job->groupCommHeadPtr) *job->groupCommHeadPtr = NULL;
    if (job->groupCommPreconnectHeadPtr) *job->groupCommPreconnectHeadPtr = NULL;
    memset(job, 0, sizeof(struct mcclGroupJob));
  }
  return;
}

static void groupCleanup(struct mcclComm** groupCommHeadPtr, struct mcclComm** groupCommPreconnectHeadPtr, struct mcclIntruQueue<struct mcclAsyncJob, &mcclAsyncJob::next>* asyncJobsPtr, mcclResult_t* groupErrorPtr, int* groupBlockingPtr, volatile bool* groupJobAbortFlagPtr, mcclResult_t error) {
  struct mcclComm* comm = *groupCommHeadPtr;

  /* reset all thread local variables */
  *groupCommHeadPtr = NULL;
  *groupCommPreconnectHeadPtr = NULL;
  *groupErrorPtr = mcclSuccess;
  *groupBlockingPtr = -1;
  *groupJobAbortFlagPtr = false;

  while (comm != nullptr) {
    struct mcclComm* next = comm->groupNext;
    (void) mcclGroupCommLeave(comm); // overwrites comm->groupNext
    // We don't know if preconnect succeeded or happened at all, so clear
    // the flags that let `taskAppend()` skip over checking if preconnect
    // is needed.
    comm->preconnectNext = reinterpret_cast<struct mcclComm*>(0x1);
    for (int i = 0; i < comm->nRanks; i++) {
      comm->tasks.peers[i].sendSeen = false;
      comm->tasks.peers[i].recvSeen = false;
      comm->connectSend[i] = 0UL;
      comm->connectRecv[i] = 0UL;
      // for (int j = 0; j < MAXCHANNELS/64; j++) {
      //   comm->connectSend[i].masks[j] = 0UL;
      //   comm->connectRecv[i].masks[j] = 0UL;
      // }
    }
    comm->unlaunchedPlansHead = nullptr;
    // Reclaim abandoned kernel plan memory. Note mcclWork structs were already
    // reclaimed by a `mcclMemoryStackPop(&comm->memScoped)` during `mcclGroupCommLeave()`.
    while (!mcclIntruQueueEmpty(&comm->planQueue)) {
      struct mcclKernelPlan* plan = mcclIntruQueueDequeue(&comm->planQueue);
      // Persistent plans will be reclaimed via the callbackQueue when the
      // graph drops its UserObject reference.
      if (!plan->persistent) {
        for (int c = 0; c < MAXCHANNELS; c++) {
          while (!mcclIntruQueueEmpty(&plan->channels[c].proxyOpQueue)) {
            struct mcclProxyOp* pxop = mcclIntruQueueDequeue(&plan->channels[c].proxyOpQueue);
            mcclMemoryPoolFree(&comm->memPool_mcclProxyOp, pxop);
          }
        }
        mcclMemoryPoolFree(&comm->memPool_mcclKernelPlan, plan);
      }
    }
    // Reset comm->tasks to empty.
    comm->tasks.nTasksColl = 0;
    comm->tasks.nTasksP2p = 0;
    comm->tasks.workBytesTotal = 0;
    comm->tasks.streams = nullptr;
    mcclIntruQueueConstruct(&comm->tasks.collQueue);
    for (int i = 0; i < comm->nRanks; i++) {
      mcclIntruQueueConstruct(&comm->tasks.peers[i].sendQueue);
      mcclIntruQueueConstruct(&comm->tasks.peers[i].recvQueue);
    }

    if (!comm->config.blocking)
      (void) mcclCommSetAsyncError(comm, error);
    comm = next;
  }

  /* reset everything */
  while (!mcclIntruQueueEmpty(asyncJobsPtr)) {
    struct mcclAsyncJob* job = mcclIntruQueueDequeue(asyncJobsPtr);
    if (job->comm && !job->comm->config.blocking)
      (void) mcclCommSetAsyncError(job->comm, error);
    if (job->undo) job->undo(job);
    if (job->destructor) job->destructor((void*)job);
  }

  return;
}

static mcclResult_t groupLaunch(struct mcclAsyncJob *job_) {
  int savedDev;
  mcclResult_t ret = mcclSuccess;
  bool jobsDone = false;
  bool errorJobAbortFlag = false;
  struct mcclGroupJob *gjob = (struct mcclGroupJob*) job_;
  struct mcclComm *groupCommHeadMain = *gjob->groupCommHeadPtr;
  struct mcclComm *groupCommPreconnectHeadMain = *gjob->groupCommPreconnectHeadPtr;
  struct mcclIntruQueue<struct mcclAsyncJob, &mcclAsyncJob::next> *asyncJobsMain = gjob->asyncJobsPtr;
  volatile bool *groupAbortFlag = gjob->abortFlagPtr;

  CUDACHECKGOTO(mcGetDevice(&savedDev), ret, fail);

  if (groupCommPreconnectHeadMain != nullptr) {
    struct mcclComm* comm = groupCommPreconnectHeadMain;
    do {
      struct mcclPreconnectJob* job;
      NCCLCHECKGOTO(mcclCalloc(&job, 1), ret, fail);
      job->base.func = mcclPreconnectFunc;
      job->base.undo = nullptr;
      job->base.destructor = free;
      job->base.state = mcclGroupJobRunning;
      job->base.abortFlag = comm->abortFlag;
      job->comm = comm;
      mcclIntruQueueEnqueue(asyncJobsMain, &job->base);

      struct mcclComm* next = comm->preconnectNext;
      comm->preconnectNext = reinterpret_cast<struct mcclComm*>(0x1);
      comm = next;
    } while (comm != nullptr);
  }

  if (!mcclIntruQueueEmpty(asyncJobsMain)) {
    struct mcclAsyncJob* job = mcclIntruQueueHead(asyncJobsMain);
    do {
      SYSCHECKGOTO(pthread_create(&job->thread, nullptr, mcclAsyncJobMain, job), ret, fail);
      job = job->next;
    } while (job != nullptr);

    do {
      jobsDone = true;
      job = mcclIntruQueueHead(asyncJobsMain);
      do {
        mcclGroupJobState_t state = __atomic_load_n(&job->state, __ATOMIC_ACQUIRE);
        if (state == mcclGroupJobRunning) {
          jobsDone = false;
        } else if (state == mcclGroupJobDone) {
          if (pthread_join(job->thread, nullptr) != 0) {
            WARN("Error waiting for pthread_join : %s", strerror(errno));
            ret = mcclSystemError;
          }
          job->state = mcclGroupJobJoined;
          if (job->result != mcclSuccess && ret == mcclSuccess) {
            ret = job->result;
            errorJobAbortFlag = true;
          }
        } else {
          /* safety check */
          assert(state == mcclGroupJobJoined);
        }

        if (__atomic_load_n(groupAbortFlag, __ATOMIC_RELAXED) || errorJobAbortFlag == true) {
          __atomic_store_n(job->abortFlag, 1, __ATOMIC_RELAXED);
          if (job->childAbortFlag) __atomic_store_n(job->childAbortFlag, 1, __ATOMIC_RELAXED);
        }

        job = job->next;
      } while (job != nullptr);
      // Let preconnect threads progress.
      if (jobsDone == false) usleep(1);
    } while (jobsDone == false);

    if (ret != mcclSuccess) goto fail;
  }

  if (groupCommHeadMain != nullptr) {
    NCCLCHECKGOTO(doLaunches(groupCommHeadMain), ret, fail);
  }

  while (!mcclIntruQueueEmpty(asyncJobsMain)) {
    struct mcclAsyncJob* job = mcclIntruQueueDequeue(asyncJobsMain);
    if (job->comm && !job->comm->config.blocking)
      (void) mcclCommSetAsyncError(job->comm, ret);
    if (job->destructor) job->destructor((void*)job);
  }

  while (groupCommHeadMain != nullptr) {
    struct mcclComm* comm = groupCommHeadMain;
    struct mcclComm* next = comm->groupNext;
    (void) mcclGroupCommLeave(comm);
    if (!comm->config.blocking) {
      (void) mcclCommSetAsyncError(comm, ret);
    }
    groupCommHeadMain = next;
  }

  CUDACHECK(mcSetDevice(savedDev));

exit:
  return ret;
fail:
  groupCleanup(gjob->groupCommHeadPtr, gjob->groupCommPreconnectHeadPtr, gjob->asyncJobsPtr, gjob->groupErrorPtr, gjob->groupBlockingPtr, gjob->abortFlagPtr, ret);
  goto exit;
}

mcclResult_t mcclGroupEndInternal() {
  mcclResult_t ret = mcclSuccess;

  if (mcclGroupDepth == 0) {
    WARN("mcclGroupEnd: not in a group call.");
    ret = mcclInvalidUsage;
    goto exit;
  }

  if ((--mcclGroupDepth) > 0) goto exit;

  if ((ret = mcclGroupError) != mcclSuccess) goto fail;

  if (mcclGroupCommHead != nullptr || !mcclIntruQueueEmpty(&mcclAsyncJobs) || mcclGroupCommPreconnectHead != nullptr) {
    mcclGroupJobMain.groupCommHeadPtr = &mcclGroupCommHead;
    mcclGroupJobMain.groupCommPreconnectHeadPtr = &mcclGroupCommPreconnectHead;
    mcclGroupJobMain.groupErrorPtr = &mcclGroupError;
    mcclGroupJobMain.asyncJobsPtr = &mcclAsyncJobs;
    mcclGroupJobMain.abortFlagPtr = &mcclGroupJobAbortFlag;
    mcclGroupJobMain.groupBlockingPtr = &mcclGroupBlocking;
    mcclGroupJobMain.initialized = true;
    mcclGroupJobMainPtr = &mcclGroupJobMain;
    /* make sure mcclGroupBlocking has been set. */
    assert(mcclGroupBlocking == 0 || mcclGroupBlocking == 1);
    if (mcclGroupBlocking == 0 && (mcclGroupCommPreconnectHead != nullptr || !mcclIntruQueueEmpty(&mcclAsyncJobs))) {
      /* nonblocking group */
      if (!mcclIntruQueueEmpty(&mcclAsyncJobs)) {
        mcclAsyncJob* job = mcclIntruQueueHead(&mcclAsyncJobs);
        do {
          NCCLCHECKGOTO(mcclCommSetAsyncError(job->comm, mcclInProgress), ret, fail);
          job->comm->groupJob = mcclGroupJobMainPtr;
          job = job->next;
        } while (job);
      }

      if (mcclGroupCommHead) {
        mcclComm_t comm = mcclGroupCommHead;
        do {
          NCCLCHECKGOTO(mcclCommSetAsyncError(comm, mcclInProgress), ret, fail);
          /* link group job to communicators. */
          comm->groupJob = mcclGroupJobMainPtr;
          comm = comm->groupNext;
        } while (comm);
      }

      mcclGroupJobMainPtr->base.func = groupLaunch;
      SYSCHECKGOTO(pthread_create(&mcclGroupJobMainPtr->base.thread, NULL, mcclAsyncJobMain, (void*)&mcclGroupJobMainPtr->base), ret, fail);
      ret = mcclInProgress;
    } else {
      /* blocking group */
      NCCLCHECKGOTO(groupLaunch(&mcclGroupJobMainPtr->base), ret, fail);
      groupResetJobState(mcclGroupJobMainPtr);
    }
  }

exit:
  return ret;
fail:
  groupCleanup(&mcclGroupCommHead, &mcclGroupCommPreconnectHead, &mcclAsyncJobs, &mcclGroupError, &mcclGroupBlocking, &mcclGroupJobAbortFlag, ret);
  goto exit;
}

mcclResult_t mcclGroupJobComplete(struct mcclGroupJob* groupJob) {
  mcclResult_t ret = mcclSuccess;
  if (groupJob && groupJob->initialized) {
    ret = mcclAsyncJobComplete(&groupJob->base);
    groupResetJobState(groupJob);
  }
  return ret;
}

mcclResult_t mcclGroupJobAbort(struct mcclGroupJob* groupJob) {
  if (groupJob && groupJob->initialized) {
    __atomic_store_n(groupJob->abortFlagPtr, true, __ATOMIC_RELAXED);
    NCCLCHECK(mcclGroupJobComplete(groupJob));
  }
  return mcclSuccess;
}
