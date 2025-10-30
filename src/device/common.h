/*************************************************************************
 * Copyright (c) 2017-2022, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) 2019-2023 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef NCCL_DEVICE_COMMON_H_
#define NCCL_DEVICE_COMMON_H_

#include "collectives.h"
#include "device.h"
#include "op128.h"
#include "device_table.h"
#include "network/unpack/unpack_defs.h"
#include "comm.h"

#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__))
#define COLL_UNROLL 2
#else
#define COLL_UNROLL (mcclCollUnroll())
#endif

#define NCCL_MAX_DEV_ARITY (NCCL_MAX_TREE_ARITY-1)  // Using balanced tree instead of split tree

#define __syncwarp()

#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__))
#define __synclds() \
  asm volatile("arrive 0x3000 \n barrier");
#else
#define __synclds() \
  asm volatile("s_waitcnt lgkmcnt(0) \n s_barrier");
#endif

#ifdef __GFX9__
#define STORE(DST, SRC) \
  { __atomic_store_n((DST), (SRC), __ATOMIC_RELAXED); }
#else
#define STORE(DST, SRC) \
  { __atomic_store_n((DST), (SRC), __ATOMIC_SEQ_CST); }
#endif

#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__))
#define __trace_hwreg() \
  asm volatile ("get_hwreg %0, hwregid(hw_id)" : "=s" (collTrace->data_0));
#else
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__)
#define __trace_hwreg()
#else
#define __trace_hwreg() \
  asm volatile ("s_getreg_b32 %0, hwreg(HW_REG_HW_ID)" : "=s" (collTrace->data_0));
#endif
#endif

#ifdef ENABLE_COLLTRACE
  #define INC_COLL_TRACE \
    uint32_t pos = atomicAdd(&mcclShmem.collTraceTail->tail, 1)%COLLTRACE_NUM_ITEMS; \
    struct mcclCollTrace* collTrace = mcclShmem.collTrace+pos; \
    collTrace->timeStamp = __builtin_mxc_get_realtime(); \
    collTrace->bid = blockIdx.x;
    // TODO: switch to atomicInc after llvm crash is fixed
    // uint32_t pos = atomicInc(&mcclShmem.collTraceTail->tail, COLLTRACE_NUM_ITEMS)

  #define traceKernelLaunch(launch_type) { \
    INC_COLL_TRACE \
    collTrace->funcIndex = mcclShmem.work.header.funcIndex; \
    __trace_hwreg()\
    if (mcclShmem.work.header.type == mcclWorkTypeP2p) { \
      struct mcclWorkElemP2p *p2pElems = mcclShmem.work.p2pElems; \
      collTrace->p2p[0].connIndex = 0; \
      collTrace->p2pOpCount[0] = p2pElems[0].opCount; \
      collTrace->p2p[0].ngroups = p2pElems[0].ngroups; \
      collTrace->p2p[0].nWarps = p2pElems[0].nWarps; \
      collTrace->p2p[0].warpStart = p2pElems[0].warpStart; \
      collTrace->p2p[0].peer = p2pElems[0].p2pType == mcclWorkP2pTypeRecv ? (uint16_t)(p2pElems[0].peer) : -1; \
      collTrace->p2p[1].connIndex = 0; \
      collTrace->p2pOpCount[1] = p2pElems[1].opCount; \
      collTrace->p2p[1].ngroups = p2pElems[1].ngroups; \
      collTrace->p2p[1].nWarps = p2pElems[1].nWarps; \
      collTrace->p2p[1].warpStart = p2pElems[1].warpStart; \
      collTrace->p2p[1].peer = p2pElems[1].p2pType == mcclWorkP2pTypeSend ? (uint16_t)(p2pElems[1].peer) : -1; \
      collTrace->type = (launch_type) | mcclCollTraceP2pElemType; \
    } else if (mcclShmem.work.header.type == mcclWorkTypeColl) { \
      struct mcclWorkElem *elems = mcclShmem.work.elems; \
      collTrace->opCount = elems[0].opCount; \
      collTrace->coll.nWarps = elems[0].nWarps; \
      collTrace->coll.bid = elems[0].bid; \
      collTrace->coll.nChannels = elems[0].nChannels; \
      collTrace->type = (launch_type) | mcclCollTraceCollElemType; \
    } \
  }
  #define traceKernelEnd(end_type)  { \
    INC_COLL_TRACE \
    if (mcclShmem.work.header.type == mcclWorkTypeP2p) { \
      struct mcclWorkElemP2p *p2pElems = mcclShmem.work.p2pElems; \
      collTrace->p2pOpCount[0] = p2pElems[0].opCount; \
      collTrace->p2pOpCount[1] = p2pElems[1].opCount; \
    } else if (mcclShmem.work.header.type == mcclWorkTypeColl) { \
      struct mcclWorkElem *elems = mcclShmem.work.elems; \
      collTrace->opCount = elems[0].opCount; \
    } \
    collTrace->type = end_type; \
  }
  #define traceData(data2, data4, data8_0, data8_1) { \
    INC_COLL_TRACE \
    collTrace->funcIndex = data2; \
    collTrace->data_0 = data4; \
    collTrace->opCount = data8_0; \
    collTrace->data_1 = data8_1; \
    collTrace->type = mcclCollTraceDataType; \
  }
#else
#define traceKernelLaunch(launch_type)
#define traceKernelEnd(end_type)
#define traceData(data2, data4, data8_0, data8_1)
#endif

struct mcclShmemGroup {
  mcclConnInfo *recvConns[NCCL_MAX_NVLS_ARITY];
  mcclConnInfo *sendConns[NCCL_MAX_NVLS_ARITY];
  void* srcs[NCCL_MAX_NVLS_ARITY+1];
  void* dsts[NCCL_MAX_NVLS_ARITY+1];
  uint64_t barrier;
  uint64_t barrier_next[NCCL_MAX_GROUPS];
  union {
    unpackGroupShmem unpack;
  } devicePlugin;
  int32_t dstSizes[NCCL_MAX_NVLS_ARITY+1];
};

#define LDS_NUM_EVENTS 64

struct mcclShmemData {
  struct mcclShmemGroup groups[NCCL_MAX_GROUPS];
  uint64_t redOpArgs[NCCL_MAX_NVLS_ARITY+1];
  int channelId;
  int aborted;
#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__))
  union {
    uint64_t misc;
    struct workFlags{
      uint32_t useRwk : 1;
      uint32_t reserved_0 : 31;
      uint32_t reserved_1;
    } current_work_flags;
  } status;
#endif
  alignas(16) struct mcclDevComm comm;
  alignas(16) struct mcclDevChannel channel;
  alignas(16) struct mcclWork work;
  alignas(16) union {
    unpackShmem unpack;
  } devicePlugin;
#ifdef ENABLE_COLLTRACE
  struct mcclCollTrace* collTrace;
  union mcclCollTraceTail* collTraceTail;
#endif
#ifdef ENABLE_PROFILING
  struct mcclProf prof;
#endif
#if defined(ENABLE_NPKIT)
  NpKitEvent event_buffer[LDS_NUM_EVENTS];
  uint64_t event_buffer_head;
#endif
};
static_assert(offsetof(struct mcclShmemData, work)%16 == 0, "mcclShmem.work needs to be 16B aligned");

extern __shared__ mcclShmemData mcclShmem;
#if __CUDA_ARCH__ >= 700
  extern __shared__ ulong2 mcclShmemPerWarp[/*mcclShmemDynamicSize()/sizeof(ulong2)*/];
#else
  extern __shared__ ulong2 mcclShmemPerWarp[mcclShmemScratchWarpSize()*(NCCL_MAX_NTHREADS/WARP_SIZE)/sizeof(ulong2)];
#endif

__device__ inline void* mcclScratchForWarp(int warp) {
  return (char*)mcclShmemPerWarp + warp*mcclShmemScratchWarpSize();
}

#ifdef ENABLE_PROFILING
#define __insert_timestamp(line_num) do { \
      if (mcclShmem.prof.count < PROFILE_NUM_ITEMS) { \
        mcclShmem.prof.elem[mcclShmem.prof.count].line = line_num; \
        mcclShmem.prof.elem[mcclShmem.prof.count].timeStamp = wall_clock64(); \
        mcclShmem.prof.count++; \
      } \
    } while(0);
#else
#define __insert_timestamp(line_num)
#endif

// Copy 16-byte aligned data. You must call with at least `(bytes+15)/16` threads.
inline __device__ void copyToShmem16(int tid, void* dst, void const* src, int bytes) {
  int offset = 16*tid;
  if (offset < bytes) {
    ulong2 *src2, *dst2;
    src2 = (ulong2*)((char const*)src + offset);
    dst2 = (ulong2*)((char*)dst + offset);
    dst2->x = src2->x;
    dst2->y = src2->y;
  }
}

template<mcclFunc_t Fn, typename T, typename RedOp, int Algo, int Proto>
struct RunWorkElement {
  __device__ void run(mcclWorkElem*) {
    // Put NOT IMPLEMENTED behavior here.
  }
};

template<mcclFunc_t Fn, typename T, typename RedOp, int Algo, int Proto>
struct RunWork {
  // This __forceinline__ is necessary. The compiler was inserting a function call
  // here from the LL mcclKernel.
  __device__ __forceinline__ void run(mcclWork *w) {
    int wid = threadIdx.x / WARP_SIZE;
    mcclWorkElem* we = w->header.type == mcclWorkTypeRegColl ? &w->regElems[0].elem : &w->elems[0];
    int stride = w->header.type == mcclWorkTypeRegColl ? sizeof(mcclWorkElemReg) : sizeof(mcclWorkElem);
    #pragma unroll 1
    while ((char*)we + stride <= (char*)(w+1) && we->isUsed) {
      if (wid < we->nWarps) {
#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__))
        mcclShmem.status.current_work_flags.useRwk = we->useRwkSimpleBuffer;
#endif
        RunWorkElement<Fn, T, RedOp, Algo, Proto>().run(we);
      }
      we = (mcclWorkElem*)((char*)we + stride);
    }
  }
};

static __forceinline__ __device__ void mcclRedopPtrDeref(struct mcclWorkElem* we) {
  if (we->isUsed && we->redOpArgIsPtr) {
    /* redOpArg is a pointer to the scalar value, so we'll dereference it
     * here so that redOpArg holds the bits of the scalar going forward.
     * The tricky thing is we don't know its type T since that's encoded in
     * the funcIndex. Because it would be difficult to get sizeof(T) from
     * funcIndex, we'll cheat and just dereference the largest possible size
     * given the alignment of the pointer. We might be reading in more bytes
     * than we need but that's harmless.
     */
    if (we->redOpArg%2 != 0)
      we->redOpArg = *reinterpret_cast<uint8_t*>(we->redOpArg);
    else if (we->redOpArg%4 != 0)
      we->redOpArg = *reinterpret_cast<uint16_t*>(we->redOpArg);
    else if (we->redOpArg%8 != 0)
      we->redOpArg = *reinterpret_cast<uint32_t*>(we->redOpArg);
    else
      we->redOpArg = *reinterpret_cast<uint64_t*>(we->redOpArg);
  }
}

template<int SpecializedFnId, typename SpecializedRunWork, bool COLLTRACE>
__forceinline__ __device__ void mcclKernelMain(struct mcclDevComm* comm, uint64_t channelMask, struct mcclWork* workHead) {
  const int tid = threadIdx.x;

  // To map blockId to channelId, we need the n'th set bit of channelMask which
  // is the inverse of counting the number of set bits among the the first n.
  switch (tid/WARP_SIZE) {
  case 0:
    if (tid < WARP_SIZE) {
      int x = tid;
      if (channelMask & (1ull<<x)) {
        int y = __popcll(channelMask & ((1ull<<x)-1));
        if (blockIdx.x == y) mcclShmem.channelId = x;
      }
      if (32 < MAXCHANNELS) {
        x = 32 + tid;
        if (channelMask & (1ull<<x)) {
          int y = __popcll(channelMask & ((1ull<<x)-1));
          if (blockIdx.x == y) mcclShmem.channelId = x;
        }
      }
    }
    break;
  case 1:
    if (tid < WARP_SIZE + NCCL_MAX_GROUPS)
      mcclShmem.groups[tid-WARP_SIZE].barrier = 0;
    break;
  case 2:
    if (tid < 2*WARP_SIZE + NCCL_MAX_GROUPS*NCCL_MAX_GROUPS)
      mcclShmem.groups[(tid-2*WARP_SIZE)/NCCL_MAX_GROUPS].barrier_next[(tid-2*WARP_SIZE)%NCCL_MAX_GROUPS] = 0;
    break;
  case 3:
    /* set abort flag to 0 */
    if (tid == 3*WARP_SIZE) mcclShmem.aborted = 0;
    break;
  default:
    break;
  }
  __synclds(); // publish mcclShmem.channelId
  // To map blockId to channelId, we need the n'th set bit of channelMask which
  // is the inverse of counting the number of set bits among the the first n.
  int channelId = mcclShmem.channelId;

  if (true) {
    void *dst, *src;
    int bytes;
    // Use first 3 warps to load comm, channel, and work into shmem
    switch (tid/WARP_SIZE) {
    case 0:
      dst = &mcclShmem.comm;
      src = comm;
      bytes = sizeof(mcclDevComm);
      static_assert(sizeof(mcclDevComm) <= 16*WARP_SIZE, "mcclDevComm cannot be loaded by a single warp in one insn.");
      break;
    case 1:
      // Get address of channel without incurring indirect load from mcclDevComm::channels
      dst = &mcclShmem.channel;
      src = &((mcclDevCommAndChannels*)comm)->channels[channelId];
      bytes = sizeof(mcclDevChannel);
      static_assert(sizeof(mcclDevChannel) <= 16*WARP_SIZE, "mcclDevChannel cannot be loaded by a single warp in one insn.");
      break;
    case 2:
      dst = &mcclShmem.work;
      src = workHead + blockIdx.x;
      bytes = sizeof(mcclWork);
      static_assert(sizeof(mcclWork) <= 16*WARP_SIZE, "mcclWork cannot be loaded by a single warp in one insn.");
      break;
    default:
      bytes = 0;
      break;
    }
    if (bytes) copyToShmem16(tid%WARP_SIZE, dst, src, bytes);
  }
#ifdef ENABLE_COLLTRACE
  if (tid == 0) {
    mcclShmem.collTrace = comm->collTrace + COLLTRACE_NUM_ITEMS*mcclShmem.channelId;
    mcclShmem.collTraceTail = comm->collTraceTail + mcclShmem.channelId;
  }
#endif
  __synclds(); // publish shmem
#ifdef ENABLE_PROFILING
  if (tid == 0) {
    mcclShmem.prof.count = 0;
    mcclShmem.prof.seq = mcclShmem.comm.devProf[blockIdx.x].seq;
  }
#endif
  if (tid == 0) __insert_timestamp(__LINE__);
  if (COLLTRACE && tid == 0) traceKernelLaunch(mcclCollTraceKernelLaunchType);

  while (true) {
    // Notify host that all fifo reads are complete.
    if (tid == 0 && mcclShmem.work.header.isLast && mcclShmem.work.header.inFifo) {
      *mcclShmem.channel.workFifoDone = mcclShmem.work.header.doneAcks;
    }

    __syncwarp();
    if (mcclShmem.work.header.type == mcclWorkTypeColl) {
      if (tid < NCCL_MAX_WORK_ELEMENTS) mcclRedopPtrDeref(&mcclShmem.work.elems[tid]);
    } else if (mcclShmem.work.header.type == mcclWorkTypeRegColl) {
      if (tid < NCCL_MAX_WORK_ELEMENTS_REG) mcclRedopPtrDeref(&mcclShmem.work.regElems[tid].elem);
    }
    __synclds();

    if (tid == 0) __insert_timestamp(__LINE__);

    if (0 <= SpecializedFnId && mcclShmem.work.header.funcIndex == (unsigned)SpecializedFnId) {
      SpecializedRunWork().run(&mcclShmem.work);
    } else {
#ifdef USE_INDIRECT_FUNCTION_CALL
      mcclDevFuncTable[mcclShmem.work.header.funcIndex]();
#else
      NCCL_CALL_FUNCTIONS(mcclShmem.work.header.funcIndex);
#endif
    }

    int workIxNext = mcclShmem.work.header.workNext;
    __synclds();
    if (mcclShmem.work.header.isLast) break;

    copyToShmem16(tid, &mcclShmem.work, workHead + workIxNext, sizeof(mcclWork));

    { // Check whether the last operation was aborted and make sure all threads exit
      int aborted = tid == 0 ? *comm->abortFlag : 0;
      if (__any(aborted)) { // publish mcclShmem.work
        traceKernelEnd(mcclCollTraceAbortType);
        break;
      }
    }
    if (COLLTRACE && tid == 0) traceKernelLaunch(mcclCollTraceCollLaunchType);
  }
  if (COLLTRACE && tid == 0) traceKernelEnd(mcclCollTraceKernelEndType);

#ifdef ENABLE_PROFILING
  if (mcclShmem.comm.devProf->seq < PROFILE_NUM_LAUNCHES) {
    __synclds();
    copyToShmem16(tid, mcclShmem.comm.devProf+MAXCHANNELS*mcclShmem.prof.seq+blockIdx.x, &mcclShmem.prof, sizeof(struct mcclProf));
    if (tid == 0) mcclShmem.comm.devProf[blockIdx.x].seq++;
  }
#endif
}

__global__ void mcclDevKernel_Generic(struct mcclDevComm* comm, uint64_t channelMask, struct mcclWork* workHead);
#ifdef ENABLE_COLLTRACE
__global__ void mcclDevKernelDebug_Generic(struct mcclDevComm* comm, uint64_t channelMask, struct mcclWork* workHead);
#endif

#ifdef ENABLE_COLLTRACE
#define DEFINE_mcclDevKernel(suffix, coll, redop, ty, algo, proto, specializedFnId) \
  __global__ void mcclDevKernel_##suffix(struct mcclDevComm* comm, uint64_t channelMask, struct mcclWork* workHead) { \
    mcclKernelMain<specializedFnId, RunWork<coll, ty, redop<ty>, algo, proto>, false>(comm, channelMask, workHead); \
  } \
  \
  __global__ void mcclDevKernelDebug_##suffix(struct mcclDevComm* comm, uint64_t channelMask, struct mcclWork* workHead) { \
    mcclKernelMain<specializedFnId, RunWork<coll, ty, redop<ty>, algo, proto>, true>(comm, channelMask, workHead); \
  }
#else
#define DEFINE_mcclDevKernel(suffix, coll, redop, ty, algo, proto, specializedFnId) \
  __global__ void mcclDevKernel_##suffix(struct mcclDevComm* comm, uint64_t channelMask, struct mcclWork* workHead) { \
    mcclKernelMain<specializedFnId, RunWork<coll, ty, redop<ty>, algo, proto>, false>(comm, channelMask, workHead); \
  }
#endif

#ifdef USE_INDIRECT_FUNCTION_CALL
#define DEFINE_mcclDevFunc(suffix, coll, redop, ty, algo, proto) \
  __device__ void mcclDevFunc_##suffix() { \
    RunWork<coll, ty, redop<ty>, algo, proto>().run(&mcclShmem.work); \
  }
#else
#define DEFINE_mcclDevFunc(suffix, coll, redop, ty, algo, proto) \
  __device__ __attribute__((noinline)) void mcclDevFunc_##suffix() { \
    RunWork<coll, ty, redop<ty>, algo, proto>().run(&mcclShmem.work); \
  }
#endif

#endif
