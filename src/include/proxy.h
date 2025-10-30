/*************************************************************************
 * Copyright (c) 2016-2022, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) 2019-2023 Advanced Micro Devices, Inc. All rights reserved.
 * Modifications Copyright (c) Microsoft Corporation. Licensed under the MIT License.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef NCCL_PROXY_H_
#define NCCL_PROXY_H_

#include "device.h"
#include "info.h"
#include "socket.h"
#include "ipcsocket.h"
#include "mccl_net.h"
#include <pthread.h>
#include "shm.h"
#include "p2p.h"

enum mcclProxyOpState { mcclProxyOpNone, mcclProxyOpReady, mcclProxyOpProgress };
enum { proxyRecv=0, proxySend=1 };

struct mcclProxyArgs;
typedef mcclResult_t (*proxyProgressFunc_t)(struct mcclProxyState*, struct mcclProxyArgs*);

#define NCCL_PROXY_MAX_SUBS MAXCHANNELS
static_assert(NCCL_MAX_WORK_ELEMENTS <= MAXCHANNELS, "Not enough sub space for max work elements");

union mcclProxyOpSpecifics {
  struct {
    size_t sizePerRank;
    int nNodes, node;
  } collnetDirect;
};

struct mcclProxyOp {
  struct mcclProxyConnection* connection;
  void* buffer;
  ssize_t nbytes;
  uint64_t opCount;
  int root:30;
  uint32_t connIndex:2;
  int next;
  int nsteps;
  int chunkSize;
  uint8_t sliceSteps;
  uint8_t chunkSteps;
  uint8_t channelId;
  uint8_t /*mcclDataType_t*/ dtype;
  uint8_t /*mcclDevRedOp_t*/ redOp;
  uint8_t /*mcclFunc_t*/ coll;
  uint8_t /*mcclPattern_t*/ pattern;
  uint8_t protocol;
  uint8_t reg;

  union mcclProxyOpSpecifics specifics;

  struct mcclProxyOp *enqNext;
};

struct mcclProxySubArgs {
  struct mcclProxyConnection* connection;
  int reg;
  void* buffer;
  void* mhandle;
  int channelId;
  int nsteps;
  ssize_t nbytes;
  int peer;

  int groupSize; // Number of consecutive sub operations sharing the same recvComm
  uint64_t base;
  uint64_t posted;
  uint64_t received;
  uint64_t flushed;
  uint64_t transmitted;
  uint64_t done;
  uint64_t end;
  void* requests[NCCL_STEPS];
  void* profilingEvents[NCCL_STEPS];
  void* recvRequestsCache[NCCL_STEPS];
  int recvRequestsSubCount;

#if defined(ENABLE_NPKIT) && defined(ENABLE_NPKIT_EVENT_NET_SEND_ENTRY) && defined(ENABLE_NPKIT_EVENT_NET_SEND_EXIT)
  int npKitSizesFifo[NCCL_STEPS];
  uint64_t timestamp[NCCL_STEPS];
#endif
};

struct mcclProxyArgs {
  struct mcclProxySubArgs subs[NCCL_PROXY_MAX_SUBS];
  proxyProgressFunc_t progress;
  int nsubs;
  int done;
  uint64_t opCount;
  int sliceSteps;
  int chunkSteps;
  int chunkSize;
  uint8_t /*mcclDataType_t*/ dtype;
  uint8_t /*mcclDevRedOp_t*/ redOp;
  uint8_t /*mcclPattern_t*/ pattern;
  uint8_t /*mcclFunc_t*/ coll;
  uint8_t protocol;
  int state;
  char* sharedBuff[NCCL_STEPS];
  int sharedSize[NCCL_STEPS];

  int idle;
  uint64_t hdp_flushed;

  // Element linking
  struct mcclProxyArgs* next;
  struct mcclProxyArgs* nextPeer;
  struct mcclProxyArgs** proxyAppendPtr;

  union mcclProxyOpSpecifics specifics;
};
#define NCCL_MAX_NETDEVS 128

// ProxyOps are used to communicate between main thread and service thread
// Make sure we have enough to store two full rounds of operations on all channels.
// Otherwise we'd be unable to post half of them to free new elements.
#define MAX_OPS_PER_PEER (2*MAXCHANNELS*NCCL_MAX_WORK_ELEMENTS_P2P)

struct mcclProxyOpsPool {
  struct mcclProxyOp ops[MAX_OPS_PER_PEER*NCCL_MAX_LOCAL_RANKS];
  volatile int nextOps;
  volatile int nextOpsEnd;
  volatile int freeOps[NCCL_MAX_LOCAL_RANKS];
  pthread_mutex_t mutex;
  pthread_cond_t cond;
};

struct mcclProxyOps {
  mcclProxyOpsPool* pool;
  mcclShmHandle_t handle;
  int count;
  int freeOp;
  int nextOps;
  int nextOpsEnd;
};

struct mcclProxySharedP2p {
  int refcount;
  int64_t size;
  char* cudaBuff;
  char* hostBuff;
  // CUDA IPC
  mcclIpcDesc ipcDesc;
  struct mcclProxyArgs* proxyAppend[MAXCHANNELS]; // Separate send and recv
};

struct mcclProxyPeer {
  struct mcclProxySharedP2p send;
  struct mcclProxySharedP2p recv;
};

struct mcclSharedNetComms {
  void* sendComm[MAXCHANNELS];
  void* recvComm[MAXCHANNELS];
  int sendRefCount[MAXCHANNELS];
  int recvRefCount[MAXCHANNELS];
};

struct mcclProxyPool;
struct mcclProxyProgressState {
  // Used by main threads to send work to progress thread
  struct mcclProxyOpsPool* opsPool;
  mcclShmHandle_t handle;
  char opsPoolShmSuffix[6];

  pthread_t thread;
  volatile int stop;
  struct mcclProxyPeer** localPeers;
  struct mcclSharedNetComms* netComms[NCCL_MAX_NETDEVS];
  struct mcclProxyArgs* active;
  struct mcclProxyArgs* pool;
  struct mcclProxyPool* pools;
  int nextOps;
};

// Expected proxy response fifo
struct mcclExpectedProxyResponse {
  void*                             opId;
  int                               respSize;
  bool                              done;
  void*                             respBuff;
  mcclResult_t                      res;
  struct mcclExpectedProxyResponse* next;
};

struct mcclProxyAsyncOp {
  int type;
  struct mcclProxyConnection* connection;
  int reqSize, respSize;
  char *reqBuff, *respBuff;
  void* opId;
  mcclProxyAsyncOp* next;
};

struct mcclProxyLocalPeer {
  struct mcclSocket sock;
  int tpRank;
  int tpLocalRank;
  mcclProxyAsyncOp* asyncOps;
  int asyncOpCounter;
};

// Common response header for all proxyOps
// We pack this into a struct to reduce the number of blocking send and recv calls
struct mcclProxyRpcResponseHeader {
  void* opId;
  mcclResult_t res;
  int respSize;
};

// UDS support
struct mcclIpcHdr {
  int type;
  int rank;
  int reqSize;
  int respSize;
  void *opId;
  uint64_t data[16]; // 128-bytes
};

struct mcclProxyState {
  int refCount;
  int tpRank;
  int tpnRanks;
  int tpLocalnRanks;
  int cudaDev;
  int p2pnChannels;
  int p2pChunkSize;
  int nChannels;
  int buffSizes[NCCL_NUM_PROTOCOLS];
  bool allocP2pNetLLBuffers;
  bool dmaBufSupport;
  mcclNet_t* mcclNet;
  mcclCollNet_t* mcclCollNet;
  volatile uint32_t* abortFlag;
  // Service threads
  pthread_t thread;
  pthread_t threadUDS;
  struct mcclSocket* listenSock;
  struct mcclIpcSocket ipcSock;
  int stop;
  MCcontext cudaCtx;
  mcclResult_t asyncResult;

  // Used by main thread
  union mcclSocketAddress* peerAddresses;
  struct mcclSocket* peerSocks;
  struct mcclProxyOps* proxyOps;
  void** sharedDevMems;
  struct mcclIpcSocket peerIpcSock; // cuMEM API support (UDS)
  uint64_t *peerAddressesUDS; // cuMem API support (UDS)

  // Progress thread
  struct mcclProxyProgressState progressState;

  // Queue of expected responses from the proxy
  struct mcclExpectedProxyResponse* expectedResponses;
};

enum proxyConnectState {
  connUninitialized     = 0,
  connInitialized       = 1,
  connSharedInitialized = 2,
  connSetupDone         = 3,
  connConnected         = 4,
  numConnStates         = 5
};

struct mcclProxyConnection {
  int send, transport, shared;
  int tpLocalRank, sameProcess;
  struct mcclSocket* sock;
  struct mcclTransportComm* tcomm;
  struct mcclProxyArgs *proxyAppend;
  struct mcclProxyArgs **proxyAppendPtr;
  void* transportResources;
#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__))
  void* transportResourcesSimple;
#endif
  mcclNetDeviceHandle_t* netDeviceHandle;
  void* mhandles[NCCL_NUM_PROTOCOLS];
  proxyConnectState state;
  struct mcclCollNetSharedRes* collNet;
  int needsProxyProgress;
};

typedef mcclResult_t (*threadFunc_t)(struct mcclProxyArgs*);

enum proxyMode {
  proxyRing = 0,
  proxyFrom = 1,
  proxyTo = 2
};

mcclResult_t mcclProxySaveOp(struct mcclComm* comm, struct mcclProxyOp* proxyOp, bool *justInquire);
mcclResult_t mcclProxyComputeP2p(struct mcclInfo* info, struct mcclProxyOp* proxyOp, int reg);
mcclResult_t mcclProxyStart(struct mcclComm* comm);
mcclResult_t mcclProxyInit(struct mcclComm* comm, struct mcclSocket* sock, union mcclSocketAddress* peerAddresses, uint64_t *peerAddressesUDS);
mcclResult_t mcclProxyCreate(struct mcclComm* comm);
mcclResult_t mcclProxyConnect(struct mcclComm* comm, int transport, int send, int proxyRank, struct mcclProxyConnector* proxyConn);
enum mcclProxyMsgType {
  mcclProxyMsgInit = 1,
  mcclProxyMsgSharedInit = 2,
  mcclProxyMsgSetup = 3,
  mcclProxyMsgConnect = 4,
  mcclProxyMsgStart = 5,
  mcclProxyMsgClose = 6,
  mcclProxyMsgAbort = 7,
  mcclProxyMsgStop = 8,
  mcclProxyMsgGetFd = 9, // cuMem API support (UDS)
};

// This function is called by a client of the proxy that needs to invoke any of the non-progress proxyOp types
// Call this function on the client, supplying a locally unique opId. Then, poll on the return value of
// mcclPollProxyResponse(), supplying the same opId to confirm the operation has completed
mcclResult_t mcclProxyCallAsync(struct mcclComm* comm, struct mcclProxyConnector* proxyConn, int type, void* reqBuff, int reqSize, int respSize, void* opId);

// This function will internally call mcclProxyCallAsync() and spin until mcclPollProxyResponse() confirms the result is received
mcclResult_t mcclProxyCallBlocking(struct mcclComm* comm, struct mcclProxyConnector* proxyConn, int type, void* reqBuff, int reqSize, void* respBuff, int respSize);
mcclResult_t mcclPollProxyResponse(struct mcclComm* comm, struct mcclProxyConnector* proxyConn, void* respBuff, void* opId);

// UDS support
mcclResult_t mcclProxyClientGetFdBlocking(struct mcclComm* comm, int rank, void *handle, int* convertedFd);

mcclResult_t mcclProxyStop(struct mcclComm* comm);
mcclResult_t mcclProxyShmUnlink(struct mcclComm* comm);
mcclResult_t mcclProxyDestroy(struct mcclComm* comm);

mcclResult_t mscclSaveProxy(struct mcclComm* comm, struct mcclChannel* channel, int type, int peer, struct mcclProxyOp* op, int connIndex);
#endif
