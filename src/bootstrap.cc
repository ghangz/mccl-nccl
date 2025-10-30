/*************************************************************************
 * Copyright (c) 2016-2022, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "mccl.h"
#include "core.h"
#include "utils.h"
#include "bootstrap.h"
#include "net.h"
#include <unistd.h>
#include <sys/types.h>
#include "proxy.h"
#include "param.h"

#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__))
#include "signals.h" // [MCCL]
#endif

struct bootstrapRootArgs {
  struct mcclSocket* listenSock;
  uint64_t magic;
};

/* Init functions */
static char bootstrapNetIfName[MAX_IF_NAME_SIZE+1];
static union mcclSocketAddress bootstrapNetIfAddr;
static int bootstrapNetInitDone = 0;
pthread_mutex_t bootstrapNetLock = PTHREAD_MUTEX_INITIALIZER;

mcclResult_t bootstrapNetInit() {
  if (bootstrapNetInitDone == 0) {
    pthread_mutex_lock(&bootstrapNetLock);
    if (bootstrapNetInitDone == 0) {
      const char* env = mcclGetEnv("NCCL_COMM_ID");
      if (env) {
        union mcclSocketAddress remoteAddr;
        if (mcclSocketGetAddrFromString(&remoteAddr, env) != mcclSuccess) {
          WARN("Invalid NCCL_COMM_ID, please use format: <ipv4>:<port> or [<ipv6>]:<port> or <hostname>:<port>");
          pthread_mutex_unlock(&bootstrapNetLock);
          return mcclInvalidArgument;
        }
        if (mcclFindInterfaceMatchSubnet(bootstrapNetIfName, &bootstrapNetIfAddr, &remoteAddr, MAX_IF_NAME_SIZE, 1) <= 0) {
          WARN("NET/Socket : No usable listening interface found");
          pthread_mutex_unlock(&bootstrapNetLock);
          return mcclSystemError;
        }
      } else {
        int nIfs = mcclFindInterfaces(bootstrapNetIfName, &bootstrapNetIfAddr, MAX_IF_NAME_SIZE, 1);
        if (nIfs <= 0) {
          WARN("Bootstrap : no socket interface found");
          pthread_mutex_unlock(&bootstrapNetLock);
          return mcclInternalError;
        }
      }
      char line[SOCKET_NAME_MAXLEN+MAX_IF_NAME_SIZE+2];
      sprintf(line, " %s:", bootstrapNetIfName);
      mcclSocketToString(&bootstrapNetIfAddr, line+strlen(line));
      INFO(NCCL_INIT, "Bootstrap : Using%s", line);
      bootstrapNetInitDone = 1;
    }
    pthread_mutex_unlock(&bootstrapNetLock);
  }
  return mcclSuccess;
}

/* Socket Interface Selection type */
enum bootstrapInterface_t { findSubnetIf = -1, dontCareIf = -2 };

// Additional sync functions
static mcclResult_t bootstrapNetSend(struct mcclSocket* sock, void* data, int size) {
  NCCLCHECK(mcclSocketSend(sock, &size, sizeof(int)));
  NCCLCHECK(mcclSocketSend(sock, data, size));
  return mcclSuccess;
}
static mcclResult_t bootstrapNetRecv(struct mcclSocket* sock, void* data, int size) {
  int recvSize;
  NCCLCHECK(mcclSocketRecv(sock, &recvSize, sizeof(int)));
  if (recvSize > size) {
    WARN("Message truncated : received %d bytes instead of %d", recvSize, size);
    return mcclInternalError;
  }
  NCCLCHECK(mcclSocketRecv(sock, data, std::min(recvSize, size)));
  return mcclSuccess;
}

struct extInfo {
  int rank;
  int nranks;
  union mcclSocketAddress extAddressListenRoot;
  union mcclSocketAddress extAddressListen;
};

#include <sys/resource.h>

static mcclResult_t setFilesLimit() {
  struct rlimit filesLimit;
  SYSCHECK(getrlimit(RLIMIT_NOFILE, &filesLimit), "getrlimit");
  filesLimit.rlim_cur = filesLimit.rlim_max;
  SYSCHECK(setrlimit(RLIMIT_NOFILE, &filesLimit), "setrlimit");
  return mcclSuccess;
}

static void *bootstrapRoot(void* rargs) {
  struct bootstrapRootArgs* args = (struct bootstrapRootArgs*)rargs;
  struct mcclSocket* listenSock = args->listenSock;
  uint64_t magic = args->magic;

#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__)) && !defined(MN_MIXED)
  // [FOR FC] sharing PID to other ranks for creating shared memory files for CliqueManager
  int pid = getpid();
#endif

  mcclResult_t res = mcclSuccess;
  int nranks = 0, c = 0;
  struct extInfo info;
  union mcclSocketAddress *rankAddresses = NULL;
  union mcclSocketAddress *rankAddressesRoot = NULL; // for initial rank <-> root information exchange
  union mcclSocketAddress *zero = NULL;
  NCCLCHECKGOTO(mcclCalloc(&zero, 1), res, out);
  setFilesLimit();

  TRACE(NCCL_INIT, "BEGIN");
  /* Receive addresses from all ranks */
  do {
    struct mcclSocket sock;
    NCCLCHECKGOTO(mcclSocketInit(&sock), res, out);
    NCCLCHECKGOTO(mcclSocketAccept(&sock, listenSock), res, out);
    NCCLCHECKGOTO(bootstrapNetRecv(&sock, &info, sizeof(info)), res, out);
    NCCLCHECKGOTO(mcclSocketClose(&sock), res, out);

    if (c == 0) {
      nranks = info.nranks;
      NCCLCHECKGOTO(mcclCalloc(&rankAddresses, nranks), res, out);
      NCCLCHECKGOTO(mcclCalloc(&rankAddressesRoot, nranks), res, out);
    }

    if (nranks != info.nranks) {
      WARN("Bootstrap Root : mismatch in rank count from procs %d : %d", nranks, info.nranks);
      goto out;
    }

    if (memcmp(zero, &rankAddressesRoot[info.rank], sizeof(union mcclSocketAddress)) != 0) {
      WARN("Bootstrap Root : rank %d of %d ranks has already checked in", info.rank, nranks);
      goto out;
    }

    // Save the connection handle for that rank
    memcpy(rankAddressesRoot+info.rank, &info.extAddressListenRoot, sizeof(union mcclSocketAddress));
    memcpy(rankAddresses+info.rank, &info.extAddressListen, sizeof(union mcclSocketAddress));

    ++c;
    TRACE(NCCL_INIT, "Received connect from rank %d total %d/%d",  info.rank, c, nranks);
  } while (c < nranks);
  TRACE(NCCL_INIT, "COLLECTED ALL %d HANDLES", nranks);

#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__)) && !defined(MN_MIXED)
  { // [FOR FC] Initialize message queues / shared memory files
    NCCLCHECKGOTO(CliqueManager::BootstrapRootInit(pid, magic), res, out);
  }
#endif

  // Send the connect handle for the next rank in the AllGather ring
  for (int r=0; r<nranks; ++r) {
    int next = (r+1) % nranks;
    struct mcclSocket sock;
    NCCLCHECKGOTO(mcclSocketInit(&sock, rankAddressesRoot+r, magic, mcclSocketTypeBootstrap), res, out);
    NCCLCHECKGOTO(mcclSocketConnect(&sock), res, out);
    NCCLCHECKGOTO(bootstrapNetSend(&sock, rankAddresses+next, sizeof(union mcclSocketAddress)), res, out);

#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__)) && !defined(MN_MIXED)
    { // [FOR FC] Send the root pid for shared file naming
      NCCLCHECKGOTO(bootstrapNetSend(&sock, &pid, sizeof(int)), res, out);
    }
#endif

    NCCLCHECKGOTO(mcclSocketClose(&sock), res, out);
  }
  TRACE(NCCL_INIT, "SENT OUT ALL %d HANDLES", nranks);

out:
  if (listenSock != NULL) {
    mcclSocketClose(listenSock);
    free(listenSock);
  }
  if (rankAddresses) free(rankAddresses);
  if (rankAddressesRoot) free(rankAddressesRoot);
  if (zero) free(zero);
  free(rargs);

  TRACE(NCCL_INIT, "DONE");
  return NULL;
}

mcclResult_t bootstrapCreateRoot(struct mcclBootstrapHandle* handle, bool idFromEnv) {
  struct mcclSocket* listenSock;
  struct bootstrapRootArgs* args;
  pthread_t thread;

  NCCLCHECK(mcclCalloc(&listenSock, 1));
  NCCLCHECK(mcclSocketInit(listenSock, &handle->addr, handle->magic, mcclSocketTypeBootstrap, NULL, 0));
  NCCLCHECK(mcclSocketListen(listenSock));
  NCCLCHECK(mcclSocketGetAddr(listenSock, &handle->addr));

  NCCLCHECK(mcclCalloc(&args, 1));
  args->listenSock = listenSock;
  args->magic = handle->magic;
  NEQCHECK(pthread_create(&thread, NULL, bootstrapRoot, (void*)args), 0);
  mcclSetThreadName(thread, "NCCL BootstrapR");
  NEQCHECK(pthread_detach(thread), 0); // will not be pthread_join()'d
  return mcclSuccess;
}

mcclResult_t bootstrapGetUniqueId(struct mcclBootstrapHandle* handle) {
  memset(handle, 0, sizeof(mcclBootstrapHandle));
  NCCLCHECK(getRandomData(&handle->magic, sizeof(handle->magic)));

  const char* env = mcclGetEnv("NCCL_COMM_ID");
  if (env) {
    INFO(NCCL_ENV, "NCCL_COMM_ID set by environment to %s", env);
    if (mcclSocketGetAddrFromString(&handle->addr, env) != mcclSuccess) {
      WARN("Invalid NCCL_COMM_ID, please use format: <ipv4>:<port> or [<ipv6>]:<port> or <hostname>:<port>");
      return mcclInvalidArgument;
    }
  } else {
    memcpy(&handle->addr, &bootstrapNetIfAddr, sizeof(union mcclSocketAddress));
    NCCLCHECK(bootstrapCreateRoot(handle, false));
  }

  return mcclSuccess;
}

struct unexConn {
  int peer;
  int tag;
  struct mcclSocket sock;
  struct unexConn* next;
};

struct bootstrapState {
  struct mcclSocket listenSock;
  struct mcclSocket ringRecvSocket;
  struct mcclSocket ringSendSocket;
  union mcclSocketAddress* peerCommAddresses;
  union mcclSocketAddress* peerProxyAddresses;
  uint64_t* peerProxyAddressesUDS;
  struct unexConn* unexpectedConnections;
  int cudaDev;
  int rank;
  int nranks;
  uint64_t magic;
  volatile uint32_t *abortFlag;
};

#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__)) && !defined(MN_MIXED)
// [FOR FC] add rootPid
mcclResult_t bootstrapInit(struct mcclBootstrapHandle* handle, struct mcclComm* comm, int* rootPid) {
#else
mcclResult_t bootstrapInit(struct mcclBootstrapHandle* handle, struct mcclComm* comm) {
#endif
  int rank = comm->rank;
  int nranks = comm->nRanks;
  struct bootstrapState* state;
  struct mcclSocket* proxySocket;
  mcclSocketAddress nextAddr;
  struct mcclSocket sock, listenSockRoot;
  struct extInfo info = { 0 };

  NCCLCHECK(mcclCalloc(&state, 1));
  state->rank = rank;
  state->nranks = nranks;
  state->abortFlag = comm->abortFlag;
  comm->bootstrap = state;
  comm->magic = state->magic = handle->magic;

  TRACE(NCCL_INIT, "rank %d nranks %d", rank, nranks);

  // [MCCL] Register custom signal handlers if requested
  RegisterSignalHandlers();
  // [/MCCL]

  info.rank = rank;
  info.nranks = nranks;
  // Create socket for other ranks to contact me
  NCCLCHECK(mcclSocketInit(&state->listenSock, &bootstrapNetIfAddr, comm->magic, mcclSocketTypeBootstrap, comm->abortFlag));
  NCCLCHECK(mcclSocketListen(&state->listenSock));
  NCCLCHECK(mcclSocketGetAddr(&state->listenSock, &info.extAddressListen));

  // Create socket for root to contact me
  NCCLCHECK(mcclSocketInit(&listenSockRoot, &bootstrapNetIfAddr, comm->magic, mcclSocketTypeBootstrap, comm->abortFlag));
  NCCLCHECK(mcclSocketListen(&listenSockRoot));
  NCCLCHECK(mcclSocketGetAddr(&listenSockRoot, &info.extAddressListenRoot));

  // stagger connection times to avoid an overload of the root
  if (nranks > 128) {
    long msec = rank;
    struct timespec tv;
    tv.tv_sec = msec / 1000;
    tv.tv_nsec = 1000000 * (msec % 1000);
    TRACE(NCCL_INIT, "rank %d delaying connection to root by %ld msec", rank, msec);
    (void) nanosleep(&tv, NULL);
  }

  // send info on my listening socket to root
  NCCLCHECK(mcclSocketInit(&sock, &handle->addr, comm->magic, mcclSocketTypeBootstrap, comm->abortFlag));
  NCCLCHECK(mcclSocketConnect(&sock));
  NCCLCHECK(bootstrapNetSend(&sock, &info, sizeof(info)));
  NCCLCHECK(mcclSocketClose(&sock));

  // get info on my "next" rank in the bootstrap ring from root
  NCCLCHECK(mcclSocketInit(&sock));
  NCCLCHECK(mcclSocketAccept(&sock, &listenSockRoot));
  NCCLCHECK(bootstrapNetRecv(&sock, &nextAddr, sizeof(union mcclSocketAddress)));
  NCCLCHECK(mcclSocketClose(&sock));
  NCCLCHECK(mcclSocketClose(&listenSockRoot));

  NCCLCHECK(mcclSocketInit(&state->ringSendSocket, &nextAddr, comm->magic, mcclSocketTypeBootstrap, comm->abortFlag));
  NCCLCHECK(mcclSocketConnect(&state->ringSendSocket));
  // Accept the connect request from the previous rank in the AllGather ring
  NCCLCHECK(mcclSocketInit(&state->ringRecvSocket));
  NCCLCHECK(mcclSocketAccept(&state->ringRecvSocket, &state->listenSock));

  // AllGather all listen handlers
  NCCLCHECK(mcclCalloc(&state->peerCommAddresses, nranks));
  NCCLCHECK(mcclSocketGetAddr(&state->listenSock, state->peerCommAddresses+rank));
  NCCLCHECK(bootstrapAllGather(state, state->peerCommAddresses, sizeof(union mcclSocketAddress)));

  // Create the service proxy
  NCCLCHECK(mcclCalloc(&state->peerProxyAddresses, nranks));
  NCCLCHECK(mcclCalloc(&state->peerProxyAddressesUDS, nranks));

  // proxy is aborted through a message; don't set abortFlag
  NCCLCHECK(mcclCalloc(&proxySocket, 1));
  NCCLCHECK(mcclSocketInit(proxySocket, &bootstrapNetIfAddr, comm->magic, mcclSocketTypeProxy, comm->abortFlag));
  NCCLCHECK(mcclSocketListen(proxySocket));
  NCCLCHECK(mcclSocketGetAddr(proxySocket, state->peerProxyAddresses+rank));
  NCCLCHECK(bootstrapAllGather(state, state->peerProxyAddresses, sizeof(union mcclSocketAddress)));
  // cuMem UDS support
  // Make sure we create a unique UDS socket name
  uint64_t randId;
  NCCLCHECK(getRandomData(&randId, sizeof(randId)));
  state->peerProxyAddressesUDS[rank] = getPidHash()+randId;
  NCCLCHECK(bootstrapAllGather(state, state->peerProxyAddressesUDS, sizeof(*state->peerProxyAddressesUDS)));
  NCCLCHECK(mcclProxyInit(comm, proxySocket, state->peerProxyAddresses, state->peerProxyAddressesUDS));

  TRACE(NCCL_INIT, "rank %d nranks %d - DONE", rank, nranks);

  return mcclSuccess;
}

mcclResult_t bootstrapSplit(struct mcclBootstrapHandle* handle, struct mcclComm* comm, struct mcclComm* parent, int color, int key, int* parentRanks) {
  mcclResult_t ret = mcclSuccess;
  int rank = comm->rank;
  int nranks = comm->nRanks;
  int prev, next;
  mcclSocketAddress listenAddr, tmpAddr;
  struct mcclSocket* proxySocket;
  struct bootstrapState* state;

  NCCLCHECKGOTO(mcclCalloc(&state, 1), ret, fail);
  state->rank = rank;
  state->nranks = nranks;
  state->abortFlag = comm->abortFlag;
  comm->bootstrap = state;
  comm->magic = state->magic = handle->magic;

  prev = parentRanks[(rank-1+nranks)%nranks];
  next = parentRanks[(rank+1)%nranks];

  // Setup my sockets for the allgather ring and other p2p connections
  NCCLCHECKGOTO(mcclSocketInit(&state->listenSock, &bootstrapNetIfAddr, comm->magic, mcclSocketTypeBootstrap, comm->abortFlag, 0), ret, fail);
  NCCLCHECKGOTO(mcclSocketInit(&state->ringRecvSocket, NULL, comm->magic, mcclSocketTypeBootstrap, comm->abortFlag, 0), ret, fail);

  // Create socket for other ranks to contact me
  NCCLCHECKGOTO(mcclSocketListen(&state->listenSock), ret, fail);

  // Get addr from next rank
  NCCLCHECKGOTO(mcclSocketGetAddr(&state->listenSock, &listenAddr), ret, fail);
  NCCLCHECKGOTO(bootstrapSend(parent->bootstrap, prev, -2, &listenAddr, sizeof(union mcclSocketAddress)), ret, fail);
  NCCLCHECKGOTO(bootstrapRecv(parent->bootstrap, next, -2, &tmpAddr, sizeof(union mcclSocketAddress)), ret, fail);

  NCCLCHECKGOTO(mcclSocketInit(&state->ringSendSocket, &tmpAddr, comm->magic, mcclSocketTypeBootstrap, comm->abortFlag, 0), ret, fail);
  NCCLCHECKGOTO(mcclSocketConnect(&state->ringSendSocket), ret, fail);
  // Accept the connect request from the previous rank in the AllGather ring
  NCCLCHECKGOTO(mcclSocketAccept(&state->ringRecvSocket, &state->listenSock), ret, fail);

  // AllGather all listen handlers
  NCCLCHECKGOTO(mcclCalloc(&state->peerCommAddresses, nranks), ret, fail);
  memcpy(state->peerCommAddresses+rank, &listenAddr, sizeof(union mcclSocketAddress));
  NCCLCHECKGOTO(bootstrapAllGather(state, state->peerCommAddresses, sizeof(union mcclSocketAddress)), ret, fail);

  if (parent->config.splitShare) {
    /* map local rank to top parent local rank. */
    for (int i = 0; i < nranks; ++i) {
      comm->topParentRanks[i] = parent->topParentRanks[parentRanks[i]];
    }
  } else {
    // Create the service proxy
    NCCLCHECKGOTO(mcclCalloc(&state->peerProxyAddresses, nranks), ret, fail);
    NCCLCHECKGOTO(mcclCalloc(&proxySocket, 1), ret, fail);
    NCCLCHECKGOTO(mcclSocketInit(proxySocket, &bootstrapNetIfAddr, comm->magic, mcclSocketTypeProxy, comm->abortFlag, 0), ret, fail);
    NCCLCHECKGOTO(mcclSocketListen(proxySocket), ret, fail);
    NCCLCHECKGOTO(mcclSocketGetAddr(proxySocket, &tmpAddr), ret, fail);
    memcpy(state->peerProxyAddresses + rank, &tmpAddr, sizeof(union mcclSocketAddress));
    NCCLCHECKGOTO(bootstrapAllGather(state, state->peerProxyAddresses, sizeof(union mcclSocketAddress)), ret, fail);
    // cuMem UDS support
    NCCLCHECKGOTO(mcclCalloc(&state->peerProxyAddressesUDS, nranks), ret, fail);
    // Make sure we create a unique UDS socket name
    uint64_t randId;
    NCCLCHECKGOTO(getRandomData(&randId, sizeof(randId)), ret, fail);
    state->peerProxyAddressesUDS[rank] = getPidHash()+randId;
    NCCLCHECKGOTO(bootstrapAllGather(state, state->peerProxyAddressesUDS, sizeof(*state->peerProxyAddressesUDS)), ret, fail);
    NCCLCHECKGOTO(mcclProxyInit(comm, proxySocket, state->peerProxyAddresses, state->peerProxyAddressesUDS), ret, fail);
  }

  INFO(NCCL_INIT, "bootstrapSplit: comm %p parent %p rank %d nranks %d color %d key %d prev %d next %d - DONE", comm, parent, rank, nranks, color, key, prev, next);

exit:
  return ret;
fail:
  goto exit;
}

mcclResult_t bootstrapAllGather(void* commState, void* allData, int size) {
  struct bootstrapState* state = (struct bootstrapState*)commState;
  char* data = (char*)allData;
  int rank = state->rank;
  int nranks = state->nranks;

  TRACE(NCCL_INIT, "rank %d nranks %d size %d", rank, nranks, size);

  /* Simple ring based AllGather
   * At each step i receive data from (rank-i-1) from left
   * and send previous step's data from (rank-i) to right
   */
  for (int i=0; i<nranks-1; i++) {
    size_t rslice = (rank - i - 1 + nranks) % nranks;
    size_t sslice = (rank - i + nranks) % nranks;

    // Send slice to the right
    NCCLCHECK(bootstrapNetSend(&state->ringSendSocket, data+sslice*size, size));
    // Recv slice from the left
    NCCLCHECK(bootstrapNetRecv(&state->ringRecvSocket, data+rslice*size, size));
  }

  TRACE(NCCL_INIT, "rank %d nranks %d size %d - DONE", rank, nranks, size);
  return mcclSuccess;
}

mcclResult_t bootstrapSend(void* commState, int peer, int tag, void* data, int size) {
  mcclResult_t ret = mcclSuccess;
  struct bootstrapState* state = (struct bootstrapState*)commState;
  struct mcclSocket sock;

  NCCLCHECKGOTO(mcclSocketInit(&sock, state->peerCommAddresses+peer, state->magic, mcclSocketTypeBootstrap), ret, fail);
  NCCLCHECKGOTO(mcclSocketConnect(&sock), ret, fail);
  NCCLCHECKGOTO(bootstrapNetSend(&sock, &state->rank, sizeof(int)), ret, fail);
  NCCLCHECKGOTO(bootstrapNetSend(&sock, &tag, sizeof(int)), ret, fail);
  NCCLCHECKGOTO(bootstrapNetSend(&sock, data, size), ret, fail);

exit:
  NCCLCHECK(mcclSocketClose(&sock));
  return ret;
fail:
  goto exit;
}

mcclResult_t bootstrapBarrier(void* commState, int *ranks, int rank, int nranks, int tag) {
  if (nranks == 1) return mcclSuccess;
  TRACE(NCCL_INIT, "rank %d nranks %d tag %x - ENTER", rank, nranks, tag);

  /* Simple intra process barrier
   *
   * Based on the dissemination algorithm by Debra Hensgen, Raphael Finkel, and Udi Manbet,
   * "Two Algorithms for Barrier Synchronization," International Journal of Parallel Programming, 17(1):1-17, 1988"
   */
  int data[1];
  for (int mask=1; mask<nranks; mask<<=1) {
    int src = (rank - mask + nranks) % nranks;
    int dst = (rank + mask) % nranks;
    NCCLCHECK(bootstrapSend(commState, ranks[dst], tag, data, sizeof(data)));
    NCCLCHECK(bootstrapRecv(commState, ranks[src], tag, data, sizeof(data)));
  }

  TRACE(NCCL_INIT, "rank %d nranks %d tag %x - DONE", rank, nranks, tag);
  return mcclSuccess;
}

mcclResult_t bootstrapIntraNodeAllGather(void* commState, int *ranks, int rank, int nranks, void* allData, int size) {
  if (nranks == 1) return mcclSuccess;
  char* data = (char*)allData;
  TRACE(NCCL_INIT, "rank %d nranks %d size %d - ENTER", rank, nranks, size);

  for (int i=1; i<nranks; i++) {
    int src = (rank - i + nranks) % nranks;
    int dst = (rank + i) % nranks;
    NCCLCHECK(bootstrapSend(commState, ranks[dst], /*tag=*/i, data+rank*size, size));
    NCCLCHECK(bootstrapRecv(commState, ranks[src], /*tag=*/i, data+src*size, size));
  }

  TRACE(NCCL_INIT, "rank %d nranks %d size %d - DONE", rank, nranks, size);
  return mcclSuccess;
}

// IntraNode in-place Broadcast
mcclResult_t bootstrapIntraNodeBroadcast(void* commState, int *ranks, int rank, int nranks, int root, void* bcastData, int size) {
  if (nranks == 1) return mcclSuccess;
  TRACE(NCCL_INIT, "rank %d nranks %d root %d size %d - ENTER", rank, nranks, root, size);

  if (rank == root) {
    for (int i=0; i<nranks; i++) {
      if (i != root) NCCLCHECK(bootstrapSend(commState, ranks[i], /*tag=*/ranks[i], bcastData, size));
    }
  }
  else {
    NCCLCHECK(bootstrapRecv(commState, ranks[root], /*tag=*/ranks[rank], bcastData, size));
  }

  TRACE(NCCL_INIT, "rank %d nranks %d root %d size %d - DONE", rank, nranks, root, size);
  return mcclSuccess;
}

mcclResult_t unexpectedEnqueue(struct bootstrapState* state, int peer, int tag, struct mcclSocket* sock) {
  // New unex
  struct unexConn* unex;
  NCCLCHECK(mcclCalloc(&unex, 1));
  unex->peer = peer;
  unex->tag = tag;
  memcpy(&unex->sock, sock, sizeof(struct mcclSocket));

  // Enqueue
  struct unexConn* list = state->unexpectedConnections;
  if (list == NULL) {
    state->unexpectedConnections = unex;
    return mcclSuccess;
  }
  while (list->next) list = list->next;
  list->next = unex;
  return mcclSuccess;
}

mcclResult_t unexpectedDequeue(struct bootstrapState* state, int peer, int tag, struct mcclSocket* sock, int* found) {
  struct unexConn* elem = state->unexpectedConnections;
  struct unexConn* prev = NULL;
  *found = 0;
  while (elem) {
    if (elem->peer == peer && elem->tag == tag) {
      if (prev == NULL) {
        state->unexpectedConnections = elem->next;
      } else {
        prev->next = elem->next;
      }
      memcpy(sock, &elem->sock, sizeof(struct mcclSocket));
      free(elem);
      *found = 1;
      return mcclSuccess;
    }
    prev = elem;
    elem = elem->next;
  }
  return mcclSuccess;
}

static void unexpectedFree(struct bootstrapState* state) {
  struct unexConn* elem = state->unexpectedConnections;
  struct unexConn* prev = NULL;

  while (elem) {
    prev = elem;
    elem = elem->next;
    free(prev);
  }
  return;
}

// We can't know who we'll receive from, so we need to receive everything at once
mcclResult_t bootstrapRecv(void* commState, int peer, int tag, void* data, int size) {
  mcclResult_t ret = mcclSuccess;
  struct bootstrapState* state = (struct bootstrapState*)commState;
  struct mcclSocket sock;
  int newPeer, newTag;

  // Search unexpected connections first
  int found;
  NCCLCHECK(unexpectedDequeue(state, peer, tag, &sock, &found));
  if (found) {
    NCCLCHECKGOTO(bootstrapNetRecv(&sock, ((char*)data), size), ret, fail);
    goto exit;
  }

  // Then look for new connections
  while (1) {
    NCCLCHECKGOTO(mcclSocketInit(&sock), ret, fail);
    NCCLCHECKGOTO(mcclSocketAccept(&sock, &state->listenSock), ret, fail);
    NCCLCHECKGOTO(bootstrapNetRecv(&sock, &newPeer, sizeof(int)), ret, fail);
    NCCLCHECKGOTO(bootstrapNetRecv(&sock, &newTag, sizeof(int)), ret, fail);
    if (newPeer == peer && newTag == tag) {
      NCCLCHECKGOTO(bootstrapNetRecv(&sock, ((char*)data), size), ret, fail);
      goto exit;
    }
    // Unexpected connection. Save for later.
    NCCLCHECKGOTO(unexpectedEnqueue(state, newPeer, newTag, &sock), ret, fail);
  }
exit:
  NCCLCHECK(mcclSocketClose(&sock));
  return ret;
fail:
  goto exit;
}

mcclResult_t bootstrapClose(void* commState) {
  struct bootstrapState* state = (struct bootstrapState*)commState;
  if (state->unexpectedConnections != NULL) {
    unexpectedFree(state);
    if (__atomic_load_n(state->abortFlag, __ATOMIC_RELAXED) == 0) {
      WARN("Unexpected connections are not empty");
      return mcclInternalError;
    }
  }

  NCCLCHECK(mcclSocketClose(&state->listenSock));
  NCCLCHECK(mcclSocketClose(&state->ringSendSocket));
  NCCLCHECK(mcclSocketClose(&state->ringRecvSocket));

  free(state->peerCommAddresses);
  free(state);

  return mcclSuccess;
}

mcclResult_t bootstrapAbort(void* commState) {
  struct bootstrapState* state = (struct bootstrapState*)commState;
  if (commState == NULL) return mcclSuccess;
  NCCLCHECK(mcclSocketClose(&state->listenSock));
  NCCLCHECK(mcclSocketClose(&state->ringSendSocket));
  NCCLCHECK(mcclSocketClose(&state->ringRecvSocket));
  free(state->peerCommAddresses);
  free(state->peerProxyAddresses);
  free(state->peerProxyAddressesUDS);
  free(state);
  return mcclSuccess;
}
