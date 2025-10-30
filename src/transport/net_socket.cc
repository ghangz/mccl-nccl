/*************************************************************************
 * Copyright (c) 2016-2022, NVIDIA CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "comm.h"
#include "core.h"
#include "socket.h"
#include "net.h"
#include "param.h"

#include <pthread.h>
#include <stdlib.h>
#include <poll.h>
#include <limits.h>
#include <fcntl.h>

/* Init functions */
static int mcclNetIfs = -1;
struct mcclNetSocketDev {
  union mcclSocketAddress addr;
  char devName[MAX_IF_NAME_SIZE];
  char* pciPath;
};
static struct mcclNetSocketDev mcclNetSocketDevs[MAX_IFS];

pthread_mutex_t mcclNetSocketLock = PTHREAD_MUTEX_INITIALIZER;

static mcclResult_t mcclNetSocketGetPciPath(char* devName, char** pciPath) {
  char devicePath[PATH_MAX];
  snprintf(devicePath, PATH_MAX, "/sys/class/net/%s/device", devName);
  // May return NULL if the file doesn't exist.
  *pciPath = realpath(devicePath, NULL);
  return mcclSuccess;
}

mcclResult_t mcclNetSocketInit(mcclDebugLogger_t logFunction) {
  if (mcclNetIfs == -1) {
    pthread_mutex_lock(&mcclNetSocketLock);
    if (mcclNetIfs == -1) {
      char names[MAX_IF_NAME_SIZE*MAX_IFS];
      union mcclSocketAddress addrs[MAX_IFS];
      mcclNetIfs = mcclFindInterfaces(names, addrs, MAX_IF_NAME_SIZE, MAX_IFS);
      if (mcclNetIfs <= 0) {
        WARN("NET/Socket : no interface found");
        return mcclInternalError;
      } else {
        #define MAX_LINE_LEN (2047)
        char line[MAX_LINE_LEN+1];
        char addrline[SOCKET_NAME_MAXLEN+1];
        line[0] = '\0';
        addrline[SOCKET_NAME_MAXLEN] = '\0';
        for (int i=0; i<mcclNetIfs; i++) {
          strcpy(mcclNetSocketDevs[i].devName, names+i*MAX_IF_NAME_SIZE);
          memcpy(&mcclNetSocketDevs[i].addr, addrs+i, sizeof(union mcclSocketAddress));
          NCCLCHECK(mcclNetSocketGetPciPath(mcclNetSocketDevs[i].devName, &mcclNetSocketDevs[i].pciPath));
          snprintf(line+strlen(line), MAX_LINE_LEN-strlen(line), " [%d]%s:%s", i, names+i*MAX_IF_NAME_SIZE,
              mcclSocketToString(&addrs[i], addrline));
        }
        line[MAX_LINE_LEN] = '\0';
        INFO(NCCL_INIT|NCCL_NET,"NET/Socket : Using%s", line);
      }
    }
    pthread_mutex_unlock(&mcclNetSocketLock);
  }
  return mcclSuccess;
}

mcclResult_t mcclNetSocketDevices(int* ndev) {
  *ndev = mcclNetIfs;
  return mcclSuccess;
}

static mcclResult_t mcclNetSocketGetSpeed(char* devName, int* speed) {
  *speed = 0;
  char speedPath[PATH_MAX];
  sprintf(speedPath, "/sys/class/net/%s/speed", devName);
  int fd = open(speedPath, O_RDONLY);
  if (fd != -1) {
    char speedStr[] = "        ";
    if (read(fd, speedStr, sizeof(speedStr)-1) > 0) {
      *speed = strtol(speedStr, NULL, 0);
    }
    close(fd);
  }
  if (*speed <= 0) {
    INFO(NCCL_NET, "Could not get speed from %s. Defaulting to 10 Gbps.", speedPath);
    *speed = 10000;
  }
  return mcclSuccess;
}

mcclResult_t mcclNetSocketGetProperties(int dev, mcclNetProperties_t* props) {
  props->name = mcclNetSocketDevs[dev].devName;
  props->pciPath = mcclNetSocketDevs[dev].pciPath;
  props->guid = dev;
  props->ptrSupport = NCCL_PTR_HOST;
  props->regIsGlobal = 0;
  NCCLCHECK(mcclNetSocketGetSpeed(props->name, &props->speed));
  props->latency = 0; // Not set
  props->port = 0;
  props->maxComms = 65536;
  props->maxRecvs = 1;
  props->netDeviceType    = NCCL_NET_DEVICE_HOST;
  props->netDeviceVersion = NCCL_NET_DEVICE_INVALID_VERSION;
  return mcclSuccess;
}

/* Communication functions */

#define MAX_SOCKETS 64
#define MAX_THREADS 16
#define MAX_REQUESTS NCCL_NET_MAX_REQUESTS
#define MIN_CHUNKSIZE (64*1024)

NCCL_PARAM(SocketNsocksPerThread, "NSOCKS_PERTHREAD", -2);
NCCL_PARAM(SocketNthreads, "SOCKET_NTHREADS", -2);

enum mcclNetSocketCommState {
  mcclNetSocketCommStateStart = 0,
  mcclNetSocketCommStateConnect = 1,
  mcclNetSocketCommStateAccept = 3,
  mcclNetSocketCommStateSend = 4,
  mcclNetSocketCommStateRecv = 5,
};

struct mcclNetSocketCommStage {
  enum mcclNetSocketCommState state;
  uint8_t iteration;
  struct mcclSocket* sock;
  struct mcclNetSocketComm* comm;
};

struct mcclNetSocketHandle {
  union mcclSocketAddress connectAddr;
  uint64_t magic; // random number to help debugging
  int nSocks;
  int nThreads;
  struct mcclNetSocketCommStage stage;
};

struct mcclNetSocketTask {
  int op;
  void* data;
  int size;
  struct mcclSocket* sock;
  int offset;
  int used;
  mcclResult_t result;
};

struct mcclNetSocketRequest {
  int op;
  void* data;
  int size;
  struct mcclSocket* ctrlSock;
  int offset;
  int used;
  struct mcclNetSocketComm* comm;
  struct mcclNetSocketTask* tasks[MAX_SOCKETS];
  int nSubs;
};

struct mcclNetSocketTaskQueue {
  int next;
  int len;
  struct mcclNetSocketTask* tasks;
};

struct mcclNetSocketThreadResources {
  struct mcclNetSocketTaskQueue threadTaskQueue;
  int stop;
  struct mcclNetSocketComm* comm;
  pthread_mutex_t threadLock;
  pthread_cond_t  threadCond;
};

struct mcclNetSocketListenComm {
  struct mcclSocket sock;
  struct mcclNetSocketCommStage stage;
  int nSocks;
  int nThreads;
  int dev;
};

struct mcclNetSocketComm {
  struct mcclSocket ctrlSock;
  struct mcclSocket socks[MAX_SOCKETS];
  int dev;
  int cudaDev;
  int nSocks;
  int nThreads;
  int nextSock;
  struct mcclNetSocketRequest requests[MAX_REQUESTS];
  pthread_t helperThread[MAX_THREADS];
  struct mcclNetSocketThreadResources threadResources[MAX_THREADS];
};

void* persistentSocketThread(void *args_) {
  struct mcclNetSocketThreadResources* resource = (struct mcclNetSocketThreadResources*)args_;
  struct mcclNetSocketComm* comm = resource->comm;
  struct mcclNetSocketTaskQueue* myQueue = &resource->threadTaskQueue;
  int nSocksPerThread = comm->nSocks / comm->nThreads;
  while (1) {
    int idle = 1;
    int mark = myQueue->next; // mark newest task seen
    for (int i=0; i<myQueue->len; i+=nSocksPerThread) {
      int repeat;
      do {
        repeat = 0;
        for (int j=0; j<nSocksPerThread; j++) {
          struct mcclNetSocketTask* r = myQueue->tasks+i+j;
          if (r != NULL && r->used == 1 && r->offset < r->size) {
            r->result = mcclSocketProgress(r->op, r->sock, r->data, r->size, &r->offset);
            if (r->result != mcclSuccess) {
              WARN("NET/Socket : socket progress error");
              return NULL;
            }
            idle = 0;
            if (r->offset < r->size) repeat = 1;
          }
        }
      } while (repeat);
    }
    if (idle) {
      pthread_mutex_lock(&resource->threadLock);
      while (mark == myQueue->next && resource->stop == 0) { // no new tasks, wait
        pthread_cond_wait(&resource->threadCond, &resource->threadLock);
      }
      pthread_mutex_unlock(&resource->threadLock);
    }
    if (resource->stop) return NULL;
  }
}

mcclResult_t mcclNetSocketGetNsockNthread(int dev, int* ns, int* nt) {
  int nSocksPerThread = mcclParamSocketNsocksPerThread();
  int nThreads = mcclParamSocketNthreads();
  if (nThreads > MAX_THREADS) {
    WARN("NET/Socket : NCCL_SOCKET_NTHREADS is greater than the maximum allowed, setting to %d", MAX_THREADS);
    nThreads = MAX_THREADS;
  }
  if (nThreads == -2 || nSocksPerThread == -2) {
    // Auto-detection
    int autoNt=0, autoNs=1; // By default, we only use the main thread and do not spawn extra threads
    char vendorPath[PATH_MAX];
    snprintf(vendorPath, PATH_MAX, "/sys/class/net/%s/device/vendor", mcclNetSocketDevs[dev].devName);
    char* rPath = realpath(vendorPath, NULL);
    int fd = open(rPath, O_RDONLY);
    free(rPath);
    if (fd == -1) {
      // Could not find device vendor. This is handled silently so
      // we don't want to print an INFO error.
      TRACE(NCCL_NET, "Open of %s failed : %s", vendorPath, strerror(errno));
      goto end;
    }
    char vendor[7];
    strncpy(vendor, "0x0000", 7);
    int len;
    SYSCHECKVAL(read(fd, vendor, 6), "read", len);
    SYSCHECK(close(fd), "close");
    if (strcmp(vendor, "0x1d0f") == 0) { // AWS
      autoNt = 2;
      autoNs = 8;
    } else if (strcmp(vendor, "0x1ae0") == 0) { // GCP
      autoNt = 4;
      autoNs = 1;
    }
end:
    if (nThreads == -2) nThreads = autoNt;
    if (nSocksPerThread == -2) nSocksPerThread = autoNs;
  }
  int nSocks = nSocksPerThread * nThreads;
  if (nSocks > MAX_SOCKETS) {
    nSocksPerThread = MAX_SOCKETS/nThreads;
    WARN("NET/Socket : the total number of sockets is greater than the maximum allowed, setting NCCL_NSOCKS_PERTHREAD to %d", nSocksPerThread);
    nSocks = nSocksPerThread * nThreads;
  }
  *ns = nSocks;
  *nt = nThreads;
  if (nSocks > 0) INFO(NCCL_INIT, "NET/Socket: Using %d threads and %d sockets per thread", nThreads, nSocksPerThread);
  return mcclSuccess;
}

mcclResult_t mcclNetSocketListen(int dev, void* opaqueHandle, void** listenComm) {
  if (dev < 0 || dev >= mcclNetIfs) { // data transfer socket is based on specified dev
    return mcclInternalError;
  }
  struct mcclNetSocketHandle* handle = (struct mcclNetSocketHandle*) opaqueHandle;
  memset(handle, 0, sizeof(struct mcclNetSocketHandle));
  static_assert(sizeof(struct mcclNetSocketHandle) <= NCCL_NET_HANDLE_MAXSIZE, "mcclNetSocketHandle size too large");
  struct mcclNetSocketListenComm* comm;
  NCCLCHECK(mcclCalloc(&comm, 1));
  handle->magic = NCCL_SOCKET_MAGIC;
  NCCLCHECK(mcclSocketInit(&comm->sock, &mcclNetSocketDevs[dev].addr, handle->magic, mcclSocketTypeNetSocket, NULL, 1));
  NCCLCHECK(mcclSocketListen(&comm->sock));
  NCCLCHECK(mcclSocketGetAddr(&comm->sock, &handle->connectAddr));
  NCCLCHECK(mcclNetSocketGetNsockNthread(dev, &comm->nSocks, &comm->nThreads));
  handle->nSocks = comm->nSocks;
  handle->nThreads = comm->nThreads;
  comm->dev = dev;
  *listenComm = comm;
  return mcclSuccess;
}

mcclResult_t mcclNetSocketConnect(int dev, void* opaqueHandle, void** sendComm, mcclNetDeviceHandle_t** /*sendDevComm*/) {
  if (dev < 0 || dev >= mcclNetIfs) { // data transfer socket is based on specified dev
    return mcclInternalError;
  }

  int ready;
  struct mcclNetSocketHandle* handle = (struct mcclNetSocketHandle*) opaqueHandle;
  struct mcclNetSocketCommStage* stage = &handle->stage;
  struct mcclNetSocketComm* comm = stage->comm;
  uint8_t i = stage->iteration;
  struct mcclSocket* sock = stage->sock;
  *sendComm = NULL;

  if (stage->state == mcclNetSocketCommStateConnect) goto socket_connect_check;
  if (stage->state == mcclNetSocketCommStateSend) goto socket_send;

  NCCLCHECK(mcclCalloc(&comm, 1));
  stage->comm = comm;
  comm->nSocks = handle->nSocks;
  comm->nThreads = handle->nThreads;
  comm->dev = dev;
  CUDACHECK(mcGetDevice(&comm->cudaDev));
  for (; i<comm->nSocks+1; i++) {
    sock = (i == comm->nSocks) ? &comm->ctrlSock : comm->socks+i;
    NCCLCHECK(mcclSocketInit(sock, &handle->connectAddr, handle->magic, mcclSocketTypeNetSocket, NULL, 1));

    stage->sock = sock;
    stage->state = mcclNetSocketCommStateConnect;
    stage->iteration = i;
    NCCLCHECK(mcclSocketConnect(sock));

socket_connect_check:
    NCCLCHECK(mcclSocketReady(sock, &ready));
    if (! ready) return mcclSuccess;
    stage->state = mcclNetSocketCommStateSend;

socket_send:
    int done = 0;
    NCCLCHECK(mcclSocketProgress(NCCL_SOCKET_SEND, sock, &i, sizeof(uint8_t), &done));
    if (done == 0) return mcclSuccess;
  }
  *sendComm = comm;
  return mcclSuccess;
}

mcclResult_t mcclNetSocketAccept(void* listenComm, void** recvComm, mcclNetDeviceHandle_t** /*recvDevComm*/) {
  struct mcclNetSocketListenComm* lComm = (struct mcclNetSocketListenComm*)listenComm;
  struct mcclNetSocketCommStage* stage = &lComm->stage;
  struct mcclNetSocketComm* rComm = stage->comm;
  uint8_t i = stage->iteration;
  struct mcclSocket* sock = stage->sock;
  int ready;

  *recvComm = NULL;
  if (stage->state == mcclNetSocketCommStateAccept) goto socket_accept_check;
  if (stage->state == mcclNetSocketCommStateRecv) goto socket_recv;

  NCCLCHECK(mcclCalloc(&rComm, 1));
  stage->comm = rComm;
  rComm->nSocks = lComm->nSocks;
  rComm->nThreads = lComm->nThreads;
  rComm->dev = lComm->dev;
  CUDACHECK(mcGetDevice(&rComm->cudaDev));
  for (; i<rComm->nSocks+1; i++) {
    uint8_t sendSockIdx;

    NCCLCHECK(mcclCalloc(&sock, 1));
    NCCLCHECK(mcclSocketInit(sock));
    stage->sock = sock;
    stage->state = mcclNetSocketCommStateAccept;
    stage->iteration = i;
    NCCLCHECK(mcclSocketAccept(sock, &lComm->sock));

socket_accept_check:
    NCCLCHECK(mcclSocketReady(sock, &ready));
    if (!ready) return mcclSuccess;

    stage->state = mcclNetSocketCommStateRecv;
socket_recv:
    int done = 0;
    NCCLCHECK(mcclSocketProgress(NCCL_SOCKET_RECV, sock, &sendSockIdx, sizeof(uint8_t), &done));
    if (done == 0) return mcclSuccess;

    if (sendSockIdx == rComm->nSocks)
      memcpy(&rComm->ctrlSock, sock, sizeof(struct mcclSocket));
    else
      memcpy(rComm->socks+sendSockIdx, sock, sizeof(struct mcclSocket));
    free(sock);
  }
  *recvComm = rComm;

  /* reset lComm state */
  stage->state = mcclNetSocketCommStateStart;
  stage->iteration = 0;
  stage->sock = NULL;
  stage->comm = NULL;
  return mcclSuccess;
}

mcclResult_t mcclNetSocketGetRequest(struct mcclNetSocketComm* comm, int op, void* data, int size, struct mcclNetSocketRequest** req) {
  for (int i=0; i<MAX_REQUESTS; i++) {
    struct mcclNetSocketRequest* r = comm->requests+i;
    if (r->used == 0) {
      r->op = op;
      r->data = data;
      r->size = size;
      r->ctrlSock = &comm->ctrlSock;
      r->used = 1;
      r->comm = comm;
      r->nSubs = 0;
      *req = r;
      return mcclSuccess;
    }
  }
  WARN("NET/Socket : unable to allocate requests");
  return mcclInternalError;
}

mcclResult_t mcclNetSocketGetTask(struct mcclNetSocketComm* comm, int op, void* data, int size, struct mcclNetSocketTask** req) {
  int tid = comm->nextSock % comm->nThreads;
  struct mcclNetSocketThreadResources* res = comm->threadResources+tid;
  struct mcclNetSocketTaskQueue* queue = &res->threadTaskQueue;
  // create helper threads and prepare per-thread task queue
  if (queue->tasks == NULL) {
    // each request can be divided up to nSocks tasks, and
    // these tasks are distributed to nThreads threads,
    // we need to make sure each thread queue has enough slots for MAX_REQUESTS
    queue->len = MAX_REQUESTS * DIVUP(comm->nSocks, comm->nThreads);
    NCCLCHECK(mcclCalloc(&queue->tasks, queue->len));
    queue->next = 0;
    res->comm = comm;
    pthread_mutex_init(&res->threadLock, NULL);
    pthread_cond_init(&res->threadCond, NULL);
    pthread_create(comm->helperThread+tid, NULL, persistentSocketThread, res);
    mcclSetThreadName(comm->helperThread[tid], "NCCL Sock%c%1u%2u%2u", op == NCCL_SOCKET_SEND ? 'S' : 'R', comm->dev, tid, comm->cudaDev);
  }
  struct mcclNetSocketTask* r = queue->tasks+queue->next;
  if (r->used == 0) {
    r->op = op;
    r->data = data;
    r->size = size;
    r->sock = comm->socks + comm->nextSock;
    r->offset = 0;
    r->result = mcclSuccess;
    comm->nextSock = (comm->nextSock + 1) % comm->nSocks;
    r->used = 1;
    *req = r;
    pthread_mutex_lock(&res->threadLock);
    queue->next = (queue->next+1)%queue->len;
    pthread_cond_signal(&res->threadCond);
    pthread_mutex_unlock(&res->threadLock);
    return mcclSuccess;
  }
  WARN("NET/Socket : unable to allocate subtasks");
  return mcclInternalError;
}

mcclResult_t mcclNetSocketTest(void* request, int* done, int* size) {
  *done = 0;
  struct mcclNetSocketRequest *r = (struct mcclNetSocketRequest*)request;
  if (r == NULL) {
    WARN("NET/Socket : test called with NULL request");
    return mcclInternalError;
  }
  if (r->used == 1) { /* try to send/recv size */
    int data = r->size;
    int offset = 0;
    NCCLCHECK(mcclSocketProgress(r->op, r->ctrlSock, &data, sizeof(int), &offset));

    if (offset == 0) return mcclSuccess; /* Not ready -- retry later */

    // Not sure we could ever receive less than 4 bytes, but just in case ...
    if (offset < sizeof(int)) NCCLCHECK(mcclSocketWait(r->op, r->ctrlSock, &data, sizeof(int), &offset));

    // Check size is less or equal to the size provided by the user
    if (r->op == NCCL_SOCKET_RECV && data > r->size) {
      char line[SOCKET_NAME_MAXLEN+1];
      union mcclSocketAddress addr;
      mcclSocketGetAddr(r->ctrlSock, &addr);
      WARN("NET/Socket : peer %s message truncated : receiving %d bytes instead of %d. If you believe your socket network is in healthy state, \
          there may be a mismatch in collective sizes or environment settings (e.g. NCCL_PROTO, NCCL_ALGO) between ranks",
          mcclSocketToString(&addr, line), data, r->size);
      return mcclInvalidUsage;
    }
    r->size = data;
    r->offset = 0;
    r->used = 2; // done exchanging size
    // divide into subtasks
    int chunkOffset = 0, i = 0;
    if (r->comm->nSocks > 0) {
      // each request can be divided up to nSocks tasks
      int taskSize = std::max(MIN_CHUNKSIZE, DIVUP(r->size, r->comm->nSocks));
      while (chunkOffset < r->size) {
        int chunkSize = std::min(taskSize, r->size-chunkOffset);
        NCCLCHECK(mcclNetSocketGetTask(r->comm, r->op, (char*)(r->data)+chunkOffset, chunkSize, r->tasks+i++));
        chunkOffset += chunkSize;
      }
    }
    r->nSubs = i;
  }
  if (r->used == 2) { // already exchanged size
    if (r->nSubs > 0) {
      int nCompleted = 0;
      for (int i=0; i<r->nSubs; i++) {
        struct mcclNetSocketTask* sub = r->tasks[i];
        if (sub->result != mcclSuccess) return sub->result;
        if (sub->offset == sub->size) nCompleted++;
      }
      if (nCompleted == r->nSubs) {
        if (size) *size = r->size;
        *done = 1;
        r->used = 0;
        for (int i=0; i<r->nSubs; i++) {
          struct mcclNetSocketTask* sub = r->tasks[i];
          sub->used = 0;
        }
      }
    } else { // progress request using main thread
      if (r->offset < r->size) {
        NCCLCHECK(mcclSocketProgress(r->op, r->ctrlSock, r->data, r->size, &r->offset));
      }
      if (r->offset == r->size) {
        if (size) *size = r->size;
        *done = 1;
        r->used = 0;
      }
    }
  }
  return mcclSuccess;
}

mcclResult_t mcclNetSocketRegMr(void* comm, void* data, size_t size, int type, void** mhandle) {
  return (type != NCCL_PTR_HOST) ? mcclInternalError : mcclSuccess;
}
mcclResult_t mcclNetSocketDeregMr(void* comm, void* mhandle) { return mcclSuccess; }

mcclResult_t mcclNetSocketIsend(void* sendComm, void* data, int size, int tag, void* mhandle, void** request) {
  struct mcclNetSocketComm* comm = (struct mcclNetSocketComm*)sendComm;
  NCCLCHECK(mcclNetSocketGetRequest(comm, NCCL_SOCKET_SEND, data, size, (struct mcclNetSocketRequest**)request));
  return mcclSuccess;
}

mcclResult_t mcclNetSocketIrecv(void* recvComm, int n, void** data, int* sizes, int* tags, void** mhandles, void** request) {
  struct mcclNetSocketComm* comm = (struct mcclNetSocketComm*)recvComm;
  if (n != 1) return mcclInternalError;
  NCCLCHECK(mcclNetSocketGetRequest(comm, NCCL_SOCKET_RECV, data[0], sizes[0], (struct mcclNetSocketRequest**)request));
  return mcclSuccess;
}

mcclResult_t mcclNetSocketIflush(void* recvComm, int n, void** data, int* sizes, void** mhandles, void** request) {
  // We don't support CUDA pointers, so we don't need a flush operation
  return mcclInternalError;
}

mcclResult_t mcclNetSocketCloseListen(void* opaqueComm) {
  struct mcclNetSocketListenComm* comm = (struct mcclNetSocketListenComm*)opaqueComm;
  if (comm) {
    int ready;
    NCCLCHECK(mcclSocketReady(&comm->sock, &ready));
    if (ready) NCCLCHECK(mcclSocketClose(&comm->sock));
    free(comm);
  }
  return mcclSuccess;
}

mcclResult_t mcclNetSocketClose(void* opaqueComm) {
  struct mcclNetSocketComm* comm = (struct mcclNetSocketComm*)opaqueComm;
  if (comm) {
    for (int i=0; i<comm->nThreads; i++) {
      struct mcclNetSocketThreadResources* res = comm->threadResources+i;
      if (comm->helperThread[i]) {
        pthread_mutex_lock(&res->threadLock);
        res->stop = 1;
        pthread_cond_signal(&res->threadCond);
        pthread_mutex_unlock(&res->threadLock);
        pthread_join(comm->helperThread[i], NULL);
      }
      free(res->threadTaskQueue.tasks);
    }
    int ready;
    NCCLCHECK(mcclSocketReady(&comm->ctrlSock, &ready));
    if (ready) NCCLCHECK(mcclSocketClose(&comm->ctrlSock));
    for (int i=0; i<comm->nSocks; i++) {
      NCCLCHECK(mcclSocketReady(&comm->socks[i], &ready));
      if (ready) NCCLCHECK(mcclSocketClose(&comm->socks[i]));
    }
    free(comm);
  }
  return mcclSuccess;
}

mcclNet_t mcclNetSocket = {
  "Socket",
  mcclNetSocketInit,
  mcclNetSocketDevices,
  mcclNetSocketGetProperties,
  mcclNetSocketListen,
  mcclNetSocketConnect,
  mcclNetSocketAccept,
  mcclNetSocketRegMr,
  NULL, // No DMA-BUF support
  mcclNetSocketDeregMr,
  mcclNetSocketIsend,
  mcclNetSocketIrecv,
  mcclNetSocketIflush,
  mcclNetSocketTest,
  mcclNetSocketClose,
  mcclNetSocketClose,
  mcclNetSocketCloseListen,
  NULL /* getDeviceMr */,
  NULL /* irecvConsumed */
};
