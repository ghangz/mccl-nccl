/*************************************************************************
 * Copyright (c) 2016-2022, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) 2019-2022 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef NCCL_TRANSPORT_H_
#define NCCL_TRANSPORT_H_

#include "device.h"
#include "graph.h"
#include "nvmlwrap.h"
#include "core.h"

#define NTRANSPORTS 4
#define TRANSPORT_P2P 0
#define TRANSPORT_SHM 1
#define TRANSPORT_NET 2
#define TRANSPORT_COLLNET 3

#include "proxy.h"

extern struct mcclTransport p2pTransport;
extern struct mcclTransport shmTransport;
extern struct mcclTransport netTransport;
extern struct mcclTransport collNetTransport;

extern struct mcclTransport* mcclTransports[];

// Forward declarations
struct mcclRing;
struct mcclConnector;
struct mcclComm;

#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__))
typedef enum {NCCL_FABRIC_CONNECTED=0, NCCL_FABRIC_NOT_READY=1, NCCL_FABRIC_ERR} mcclFabricState;
typedef enum {NCCL_DRAGONFLY_16P=0, NCCL_METAXSWITCH=1, NCCL_UNKNOWN} mcclClusterType;
struct mcclMultiNodeFabricInfo
{
  uint64_t layoutId : 8; // mcclClusterType
  uint64_t fabricId : 32; // cluster fabric uuid, shared by all dev connected by fabric
  uint64_t subId : 8; // current node's position in the cluster
  uint64_t status : 8; // mcclFabricState
  uint64_t socketId : 8; // my socket id
  uint64_t peerSocketId : 8; // peer socket connected by fabric
  uint64_t reserved : 56;
};

typedef union
{
  struct mcclMultiNodeFabricInfo info;
  uint64_t data[2];
} mcclFabricDesc;
#endif

struct mcclPeerInfo {
  int rank;
  int cudaDev;
#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__))
#if !defined(MN_MIXED)
  bool hasFineGrain;
  mcclFabricDesc fabricDesc;
#else
  int nvmlDev;
#endif
#else
  int nvmlDev;
#endif
  int gdrSupport;
  uint64_t hostHash;
  uint64_t pidHash;
  dev_t shmDev;
  int64_t busId;
  struct mcclComm* comm;
  int cudaCompCap;
  // MNNVL support
  nvmlGpuFabricInfoV_t fabricInfo;
};

#define CONNECT_SIZE 128
#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__)) && !defined(MN_MIXED)
#define CONNECT_SIZE 512
#endif

struct mcclConnect {
  char data[CONNECT_SIZE];
};

#if CUDART_VERSION >= 12010

#define NVLS_HANDLE_SIZE 64
struct mcclNvlsSharedRes {
  int refCount;
  CUmulticastObjectProp properties;
  CUmemAccessDesc accessDesc;
  int dev;
  size_t size;
  size_t granularity;
  CUmemGenericAllocationHandle mcHandle; // Multicast handle for NVLS buffer
  char* mcBuff; // Multicast NVLS buffer address
  CUmemGenericAllocationHandle ucHandle; // Unicast Handle for NVLS buffer
  char* ucBuff; // Unicast NVLS buffer address
  char shareableHandle[NVLS_HANDLE_SIZE];
  size_t ucGran;
  int nChannels;
  struct mcclShmemCollBuff nvlsShmem;
  void *nvlsShmemHandle;
};

#endif /* CUDART_VERSION >= 12010 */

struct mcclCollNetSharedRes {
  int refCount;
  int size;
  char* cudaBuff;
  char* hostBuff;
  struct mcclProxyArgs* proxyAppend[2*NCCL_MAX_NETDEVS];
  void* resources;
  int nChannels;
  size_t buffSize;
};

struct mcclTransportComm {
  mcclResult_t (*setup)(struct mcclComm* comm, struct mcclTopoGraph* graph, struct mcclPeerInfo*, struct mcclPeerInfo*, struct mcclConnect*, struct mcclConnector*, int channelId, int connIndex);
  mcclResult_t (*connect)(struct mcclComm* comm, struct mcclConnect*, int nranks, int rank, struct mcclConnector*);
  mcclResult_t (*free)(struct mcclConnector*);
  mcclResult_t (*proxySharedInit)(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState, int nChannels);
  mcclResult_t (*proxySetup)(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState, void* reqBuff, int reqSize, void* respBuff, int respSize, int* done);
  mcclResult_t (*proxyConnect)(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState, void* reqBuff, int reqSize, void* respBuff, int respSize, int* done);
  mcclResult_t (*proxyFree)(struct mcclProxyConnection* connection, struct mcclProxyState* proxyState);
  mcclResult_t (*proxyProgress)(struct mcclProxyState* proxyState, struct mcclProxyArgs*);
};

struct mcclTransport {
  const char name[8];
  mcclResult_t (*canConnect)(int*, struct mcclTopoSystem* topo, struct mcclTopoGraph* graph, struct mcclPeerInfo*, struct mcclPeerInfo*);
  struct mcclTransportComm send;
  struct mcclTransportComm recv;
};

mcclResult_t mcclTransportP2pConnect(struct mcclComm* comm, int channelId, int nrecv, int* peerRecv, int nsend, int* peerSend, int connIndex);
mcclResult_t mcclTransportP2pSetup(struct mcclComm* comm, struct mcclTopoGraph* graph, int connIndex, int* highestTransportType=NULL, bool* needsProxy=NULL);

// Currently we only support POSIX_FILE_DESCRIPTOR handle exchange
#define USE_POSIX_FD 1

#if USE_POSIX_FD
#define NVLS_CU_MEM_HANDLE_TYPE CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
#else
#define NVLS_CU_MEM_HANDLE_TYPE CU_MEM_HANDLE_TYPE_NONE
#endif

mcclResult_t mcclNvlsInit(struct mcclComm* comm);
mcclResult_t mcclNvlsSetup(struct mcclComm* comm, struct mcclComm* parent);
mcclResult_t mcclNvlsGraphRegisterBuffer(struct mcclComm *comm, struct mcclKernelPlan *plan, const void *sendbuff, void *recvbuff, size_t sendbuffSize, size_t recvbuffSize, bool *outRegBufUsed, void **outRegBufSend, void **outRegBufRecv);
mcclResult_t mcclNvlsLocalRegisterBuffer(struct mcclComm *comm, const void *sendbuff, void *recvbuff, size_t sendbuffSize, size_t recvbuffSize, bool *outRegBufUsed, void **outRegBufSend, void **outRegBufRecv);
mcclResult_t mcclNvlsDeregBuffer(mcMemGenericAllocationHandle *mcHandler, MCdeviceptr ptr, int dev, size_t size);
mcclResult_t mcclNvlsFree(struct mcclComm* comm);

enum { collNetRecv=0, collNetSend=1 };
int mcclTransportCollNetSetup(struct mcclComm* comm, struct mcclTopoGraph* collNetGraph, struct mcclChannel* channel, int masterRank, int masterPeer, int collNetGraphChannelId, int type);
mcclResult_t mcclTransportCollNetCheck(struct mcclComm* comm, int collNetSetupFail);
mcclResult_t mcclTransportCollNetFree(struct mcclComm* comm);
#endif
