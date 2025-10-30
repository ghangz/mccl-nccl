/*************************************************************************
 * Copyright (c) 2015-2022, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) 2019-2023 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef NCCL_COMM_H_
#define NCCL_COMM_H_

#include "transport.h"
#include "p2p.h"
#include "collectives.h"
#include "mccl_tuner.h"
#include "proxy.h"
#include "strongstream.h"
#include "mccl_net.h"
#include "register.h"

#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__))
#define HIPRT_CB
#else
#if CUDART_VERSION < 9000
struct cudaLaunchParams {
  void *func;
  dim3 gridDim;
  dim3 blockDim;
  void **args;
  size_t sharedMem;
  mcStream_t stream;
};
#endif
#endif

#define CACHE_LINE_SIZE 128
#define MEM_ALIGN 4096
#define CUDA_IPC_MIN 2097152UL

// Channels / LL tuning
#define NCCL_LL_THREAD_THRESHOLD 8
#define NCCL_LL128_THREAD_THRESHOLD 8
#define NCCL_SIMPLE_THREAD_THRESHOLD 64

struct mcclSendMem {
  union {
    struct {
      uint64_t head;
      char pad1[CACHE_LINE_SIZE-sizeof(uint64_t)];
      void* ptrExchange;
      uint64_t redOpArgExchange[2];
      char pad2[CACHE_LINE_SIZE-sizeof(void*)-2*sizeof(uint64_t)];
      int offsFifo[NCCL_STEPS];
    };
    char pad3[MEM_ALIGN];
  };
};

struct mcclRecvMem {
  union {
    struct {
      uint64_t tail;
      char pad1[CACHE_LINE_SIZE-sizeof(uint64_t)];
      struct mcclConnFifo connFifo[NCCL_STEPS];
      int sizesFifo[NCCL_STEPS];
      int offsFifo[NCCL_STEPS];
      int flush; // For GDRCopy-based flush
    };
    char pad4[MEM_ALIGN];
  };
};

enum helperThreadState {ThreadStart, ThreadStop};

#define NCCL_IPC_POOL_SIZE (2*NCCL_MAX_LOCAL_RANKS*NCCL_MAX_OPS)

struct mcclGraphHelperResources {
  mcclComm* comm;
  pthread_mutex_t threadLock;
  pthread_cond_t  threadCond;
  enum helperThreadState threadState;
  void* ipcBases[NCCL_IPC_POOL_SIZE];
  int ipcTail;
  int ipcHead;
};

struct mcclUserRedOp {
  int freeNext; // -1=allocated, otherwise index of next free entry in array
  mcclDataType_t datatype;
  mcclDevRedOpFull opFull;
};

struct mcclNodeRanks {
  int localRanks;
  int* localRankToRank;
};

struct mcclDestructor {
  struct mcclDestructor* next;
  void* obj;
  mcclResult_t(*fn)(struct mcclDestructor* me);
};

struct mcclCommCallback {
  struct mcclCommCallback* next;
  mcclResult_t(*fn)(struct mcclComm* comm, struct mcclCommCallback* cb);
};

struct mcclSharedResources {
  int refCount;
  struct mcclComm* owner; /* comm which creates this shared res. */
  struct mcclChannelPeer* peers[MAXCHANNELS];
  struct mcclDevChannelPeer* devPeers[MAXCHANNELS];
  /* P2P operation counter, one per channel */
  uint64_t p2pOpCount[MAXCHANNELS];
  /* Collective operation counter */
  uint64_t collOpCount;
  int tpNRanks;
  int tpNLocalRanks;
  int tpNChannels;
  int tpP2pNChannels;
  int tpP2pChunkSize;
  uint64_t magic;

  // top parent rank to localRank translation table
  int* tpRankToLocalRank;
  // Internal streams
  struct mcclStrongStream deviceStream, hostStream;

  /* proxy related shared res */
  struct mcclProxyState* proxyState;
};

struct mcclChannel {
  struct mcclChannelPeer** peers;
  struct mcclDevChannelPeer** devPeers;
  /* devPeer pointer array used for host side access */
  struct mcclDevChannelPeer** devPeersHostPtr;
  struct mcclRing ring;
  int* devRingUserRanks;
  struct mcclTree tree;

  struct mcclTree collnetChain;
  struct mcclDirect collnetDirect;
  struct mcclTree binTree;
  struct mcclNvls nvls;

  int id; // index of this channel
  uint32_t workFifoSent; // last used work index+1

  /* comm split sharable resources */
  struct mcclChannelPeer* collnetPeers;
  struct mcclDevChannelPeer* collnetDevPeers;
  struct mcclChannelPeer* nvlsPeers;
  struct mcclDevChannelPeer* nvlsDevPeers;
};

struct mcclWorkList {
  struct mcclWorkList* next;
  struct mcclWork work;
};

struct mcclPointerList {
  struct mcclPointerList* next;
  void *ptr;
};

struct mcclNvlsMcHandleList {
  struct mcclNvlsMcHandleList *next;
  mcMemGenericAllocationHandle mcHandle;
  MCdeviceptr ptr;
  int dev;
  size_t size;
};

struct channelMasks {
  uint64_t masks;
};

struct mcclKernelPlan {
  // A kernel plan is also a callback that reclaims itself. Hence this must
  // be the first member.
  struct mcclCommCallback reclaimer;

  struct mcclComm* comm;
  struct mcclKernelPlan* next;

  bool persistent; // aka captured in a graph
  bool kernelSpecialized;
  void *kernelFn;
  int channelUbound; // only channels c < channelUbound are present
  int channelCount; // number of channels present
  uint64_t channelMask;
  bool hasProxyOps; // does any channel have a non-empty proxyOpQueue
  int threadPerBlock;
  // workHeap fields are null until uploadWorkFifo() or preparePersistentKernel()
  struct mcclWork* workHead;

  int collOpCount; // zero based for this plan
#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__))
  int fcIndex;
  bool useRwkSimpleBuffer;
#endif

  struct mcclIntruQueue<struct mcclPointerList, &mcclPointerList::next> ipcMemQueue;
  struct mcclIntruQueue<struct mcclNvlsMcHandleList, &mcclNvlsMcHandleList::next> nvlsMcHandleQueue;

  struct Channel {
    int nWork;
    union {
      int nWorkElem; // used for coll and reg coll
      int p2pTailElem[2]; // used for p2p, indexed by mcclWorkElemP2pType-1
    };
    size_t collBytes;
    struct mcclIntruQueue<struct mcclWorkList, &mcclWorkList::next> workQueue;
    struct mcclIntruQueue<struct mcclProxyOp, &mcclProxyOp::enqNext> proxyOpQueue;
  } channels[MAXCHANNELS];
  size_t maxBytesPerChannel;
};

struct mcclComm {
  struct mcclMemoryStack memPermanent, memScoped;
  // List of destructors to run when comm is destructed
  struct mcclDestructor* destructorHead;

  struct mcclSharedResources* sharedRes;
  /* map to top parent ranks. */
  int* topParentRanks;
  int* topParentLocalRanks;
  struct mcclChannel channels[MAXCHANNELS];
  struct mcclPeerInfo* peerInfo;
  struct mcclTopoSystem* topo;

  mcclNet_t* mcclNet;
  mcclCollNet_t* mcclCollNet;
  void* bootstrap;
  // Bitmasks for mcclTransportP2pSetup
  uint64_t* connectSend;
  uint64_t* connectRecv;

  uint64_t magic; // Magic number for all network communication. Not a security key -- only goal is to detect mismatches.

  uint64_t commHash;
  int rank;    // my rank in the communicator
  int nRanks;  // number of GPUs in communicator
  int cudaDev; // my cuda device index
  //int nvmlDev; // my nvml device index
  int compCap; // compute capability of the GPU
  int minCompCap, maxCompCap; // min/max compute capability in the communicator
  int64_t busId;   // my PCI bus ID in int format
  cpu_set_t cpuAffinity; // CPU affinity of the GPU
  int WarpSize;
  int cudaArch; // matches __CUDA_ARCH__ of device

  int node;
  int nNodes;
  int localRank;
  int localRanks;
  int maxLocalRanks;
  int* rankToNode;
  int* rankToLocalRank;
  int* localRankToRank;
  // localRanks and localRanktoRank for all nodes
  struct mcclNodeRanks* nodeRanks;
  int MNNVL; // MNNVL: Multi-Node NVLink

  bool checkPointers;
  bool dmaBufSupport;

  // Counter for tracking CUDA launches (P2P and collectives included)
  uint64_t opCount;

  // Channels for collectives
  int nChannels; // connection nChannels
  int collChannels; // enqueue nChannels
  int nvlsChannels; // enqueue nChannels
  int collNetChannels;
  // Channels (per peer) for p2p
  int p2pnChannels;
  int p2pnChannelsPerPeer;
  int p2pChannels[MAXCHANNELS];

  // Should this comm allocate LL buffers for network P2P connections?
  bool allocP2pNetLLBuffers;

  // Buffer sizes
  int buffSizes[NCCL_NUM_PROTOCOLS];
  int p2pChunkSize;

#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__))
  int enableFastWriteBack;
  int writebackMargin;
  size_t thresholdToUseRWKSimpleBuffer;
  size_t thresholdToUseRWKSimpleBufferP2P;
  bool dragonFlyMatch;
  int transportSingleTransferSize; // KB
#if !defined(MN_MIXED)
  // [FOR FC]
  CliqueManager* cliqueManager;    // CliqueManager handles pointer collection / distribution for clique-based kernels
  int rootPid;
  // [FOR FC]
#endif
#endif

  // Algorithm/Protocols thresholds
  ssize_t threadThresholds[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS];
  float latencies[NCCL_NUM_FUNCTIONS][NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS];
  float bandwidths[NCCL_NUM_FUNCTIONS][NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS];
  float ringbdw[NCCL_NUM_FUNCTIONS][NCCL_NUM_PROTOCOLS];
  int maxThreads[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS];

  /* This attribute can indicate the states of communicators and return code of
   * asynchronous NCCL operations. */
  mcclResult_t asyncResult;

  // Flag to ask NCCL kernels to abort
  volatile uint32_t *abortFlag;
  volatile uint32_t *childAbortFlag;
  uint32_t *abortFlagRefCount;

  // Flags for enable P2P NET
  uint32_t p2pNet;
  uint32_t useIntraNet;
  bool hasFineGrain;

  // Device side of the communicator (for cudaFree's)
  struct mcclDevComm* devComm; // actually = &mcclDevCommAndChannels::comm

  // Operation pool.
  int workFifoDepth; // size of workFifoHeap[], power of 2
  struct mcclWork* workFifoHeap;
  struct mcclWork* devWorkFifoHeap;
  void* workFifoHeapGdrHandle;

  // Work completion notificaion
  uint32_t* workFifoDone/*[MAXCHANNELS]*/; // in cudaHost memory
  uint32_t workFifoSent; // Monotonic (mod 1<<32) index of next unused fifo slot.
  uint32_t workFifoAckdMin; // Monotonic index of least unprocessed fifo slot over all channels.

  // Intra-process sync
  struct mcclComm* intraComm0; // leader of intra-process comms (self possible)
  struct mcclComm* intraNext; // next of intra-process comms, intraComm0 is head
  int intraRank;
  int intraRanks;
  uint32_t intraBarrierPhase;
  char intraPad1[64 - sizeof(uint64_t)];
  uint64_t intraBarrierCounter; // only used if this is intraComm0
  char intraPad2[64 - sizeof(uint64_t)];
  uint64_t intraBarrierGate; // only used if this is intraComm0

  struct mcclProxyState* proxyState;
  int proxyRefCountOld; /* store proxy post-atomic-sub refcount */
  // Whether this communicator uses collNet
  int collNetSupport;
  uint8_t collNetSupportMatrix[4/*sum,prod,min,max*/][mcclNumTypes];
  int intraHighestTransportType;
  int* collNetHeads;
  int collNetHeadsNum;
  int collNetHeadsUniqueNum;
  int* collNetDenseToUserRank;
  int* collNetUserToDenseRank;
  /* sharable collNet proxy progress resource. */
  struct mcclCollNetSharedRes* collNetSharedRes;

  // NVLink SHARP (NVLS) support
  int nvlsSupport;
  int nvlsRegSupport;
  /* sharable NVLS resource. */
  struct mcclNvlsSharedRes* nvlsResources;

  // pools backed by comm->memPermanent
  struct mcclMemoryPool memPool_mcclProxyOp;
  struct mcclMemoryPool memPool_mcclKernelPlan;
  struct mcclMemoryPool memPool_mcclPointerList;
  struct mcclMemoryPool memPool_mcclNvlsHandleList;
  // Next comm in this thread's active mcclGroup[Start|End](). Holds "0x1" when
  // this comm is not yet in a group.
  struct mcclComm* groupNext;
  // Subset of those in groupNext list. Holds 0x1 if not needing preconnect.
  struct mcclComm* preconnectNext;
  int persistentRefs; // number of persistent plan-lists capturing this comm
  struct mcclTasks tasks;

  mcStream_t sideStream; // [MCCL] Cached non-captured stream

  // user-created reduction ops
  int userRedOpCapacity, userRedOpFreeHead;
  mcclUserRedOp *userRedOps;

  // Queue of things for the main thread to do
  struct mcclIntruQueueMpsc<struct mcclCommCallback, &mcclCommCallback::next> callbackQueue;

  // List of kernel plans built form tasks.
  struct mcclIntruQueue<struct mcclKernelPlan, &mcclKernelPlan::next> planQueue;
  // First of the unlaunched kernels in `planQueue`
  struct mcclKernelPlan* unlaunchedPlansHead;

  mcEvent_t doneEvent;
  mcStream_t lastStream;

#ifdef ENABLE_COLLTRACE
  struct mcclCollTrace* collTrace;
  union mcclCollTraceTail *collTraceTail;
  pthread_t collTraceThread;
  volatile bool collTraceExit;
#endif

  mcclConfig_t config;
  // initState is to more conveniently reclaim resources when errors happen.
  mcclResult_t initState;
  // flag to indicate if mcclCommFinalize() is called
  bool finalizeCalled;
  // shared structures for finalization
  int finalizeRankCnt;

  // Whether this comm is compatible with MSCCL
  bool mscclCompatible;
  // group job to support multi-thread FT
  struct mcclGroupJob *groupJob;

  // Tuning plugin
  mcclTuner_t* tuner;
  // buffer registration cache
  struct mcclRegCache regCache;
};

enum mcclLaunchMode {
  mcclLaunchModeInvalid=0,
  mcclLaunchModeParallel,
  mcclLaunchModeGroup
};
extern enum mcclLaunchMode mcclParamLaunchMode;

void mcclCommPushFree(struct mcclComm* comm, void* buf);
void mcclCommPushCudaFree(struct mcclComm* comm, void* buf);
void mcclCommPushCudaHostFree(struct mcclComm* comm, void* buf);
void mcclCommPushCudaGdrFree(struct mcclComm* comm, void* handle);

inline mcclResult_t mcclCommPollCallbacks(struct mcclComm* comm, bool waitSome) {
  mcclResult_t result = mcclSuccess;
  struct mcclCommCallback* cb = mcclIntruQueueMpscDequeueAll(&comm->callbackQueue, waitSome);
  while (cb != nullptr) {
    struct mcclCommCallback* next = cb->next;
    mcclResult_t res1 = cb->fn(comm, cb); // may reclaim memory of cb
    if (res1 != mcclSuccess) result = res1;
    cb = next;
  }
  NCCLCHECK(result);
  return mcclSuccess;
}

inline void mcclCommIntraBarrierIn(struct mcclComm* comm, uint32_t x) {
  int phase = comm->intraBarrierPhase;
  if (comm->intraRanks == 1) {
    // Release everyone (just me).
    comm->intraBarrierGate = (uint64_t(x)<<32) | (phase^1);
  } else {
    struct mcclComm* comm0 = comm->intraComm0;
    uint64_t count = __atomic_add_fetch(&comm0->intraBarrierCounter, (uint64_t(x)<<32) + 1, __ATOMIC_RELEASE);
    if (uint32_t(count) == uint32_t(comm->intraRanks)) {
      // Reset.
      __atomic_store_n(&comm0->intraBarrierCounter, 0, __ATOMIC_RELAXED);
      // Release everyone.
      __atomic_store_n(&comm0->intraBarrierGate, (count>>32<<32) | (phase^1), __ATOMIC_RELEASE);
    }
  }
}

// returns sum of x values contributed to mcclCommIntraBarrierIn(comm, x)
inline uint32_t mcclCommIntraBarrierOut(struct mcclComm* comm) {
  struct mcclComm* comm0 = comm->intraComm0;
  comm->intraBarrierPhase ^= 1;
  uint32_t phase = comm->intraBarrierPhase;
  uint64_t gate = __atomic_load_n(&comm0->intraBarrierGate, __ATOMIC_RELAXED);
  if ((gate & 1) != phase) {
    uint64_t t0 = clockNano();
    do {
      // Spin vigorously for first 5us.
      if (clockNano()-t0 >= 5*1000) sched_yield();
      gate = __atomic_load_n(&comm0->intraBarrierGate, __ATOMIC_RELAXED);
    } while ((gate & 1) != phase);
  }
  if (comm->intraRanks != 1) __atomic_thread_fence(__ATOMIC_ACQUIRE);
  return gate>>32;
}

// Scrambles the bits of non-builtin values of mcclRedOp_t according to the
// communicator memory address. Used to catch bugs so that integer handles
// associated with this communicator won't collide with handles of other
// communicatrs. This function is its own inverse.
static inline mcclRedOp_t mcclUserRedOpMangle(mcclComm *comm, mcclRedOp_t op) {
  // Preserve the built-in values.
  if(int(op) < int(mcclNumOps))
    return op;
  uint64_t h = reinterpret_cast<uint64_t>(comm);
  h ^= h >> 32;
  h *= 0x9e3779b97f4a7c13u; // Knuth's 64-bit magical hash constant
  h >>= 32; // h is now an excellent 32-bit hash of the comm pointer
  h &= int(mcclMaxRedOp); // mcclMaxRedOp is a power of 2 minus 1
  int op1 = int(h) ^ int(op);
  // Since builtin values are preserved, we also have to preserve their preimage.
  return op1 < int(mcclNumOps) ? op : mcclRedOp_t(op1);
}

mcclResult_t mcclCommEnsureReady(mcclComm_t comm);
mcclResult_t mcclCommSetAsyncError(mcclComm_t comm, mcclResult_t nextState);

#endif
