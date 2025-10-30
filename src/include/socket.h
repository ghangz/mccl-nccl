/*************************************************************************
 * Copyright (c) 2016-2022, NVIDIA CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef NCCL_SOCKET_H_
#define NCCL_SOCKET_H_

#include "mccl.h"
#include <sys/socket.h>
#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <netdb.h>
#include <fcntl.h>
#include <poll.h>

#define MAX_IFS 16
#define MAX_IF_NAME_SIZE 16
#define SLEEP_INT            1000 // connection retry sleep interval in usec
#define RETRY_REFUSED_TIMES   2e4 // connection refused retry times before reporting a timeout (20 sec)
#define RETRY_TIMEDOUT_TIMES    3 // connection timed out retry times (each one can take 20s)
#define SOCKET_NAME_MAXLEN (NI_MAXHOST+NI_MAXSERV)
#define NCCL_SOCKET_MAGIC 0x564ab9f2fc4b9d6cULL

/* Common socket address storage structure for IPv4/IPv6 */
union mcclSocketAddress {
  struct sockaddr sa;
  struct sockaddr_in sin;
  struct sockaddr_in6 sin6;
};

enum mcclSocketState {
  mcclSocketStateNone = 0,
  mcclSocketStateInitialized = 1,
  mcclSocketStateAccepting = 2,
  mcclSocketStateAccepted = 3,
  mcclSocketStateConnecting = 4,
  mcclSocketStateConnectPolling = 5,
  mcclSocketStateConnected = 6,
  mcclSocketStateReady = 7,
  mcclSocketStateClosed = 8,
  mcclSocketStateError = 9,
  mcclSocketStateNum = 10
};

enum mcclSocketType {
  mcclSocketTypeUnknown = 0,
  mcclSocketTypeBootstrap = 1,
  mcclSocketTypeProxy = 2,
  mcclSocketTypeNetSocket = 3,
  mcclSocketTypeNetIb = 4
};

struct mcclSocket {
  int fd;
  int acceptFd;
  int timedOutRetries;
  int refusedRetries;
  union mcclSocketAddress addr;
  volatile uint32_t* abortFlag;
  int asyncFlag;
  enum mcclSocketState state;
  int salen;
  uint64_t magic;
  enum mcclSocketType type;
};

const char *mcclSocketToString(union mcclSocketAddress *addr, char *buf, const int numericHostForm = 1);
mcclResult_t mcclSocketGetAddrFromString(union mcclSocketAddress* ua, const char* ip_port_pair);
int mcclFindInterfaceMatchSubnet(char* ifNames, union mcclSocketAddress* localAddrs, union mcclSocketAddress* remoteAddr, int ifNameMaxSize, int maxIfs);
int mcclFindInterfaces(char* ifNames, union mcclSocketAddress *ifAddrs, int ifNameMaxSize, int maxIfs);

// Initialize a socket
mcclResult_t mcclSocketInit(struct mcclSocket* sock, union mcclSocketAddress* addr = NULL, uint64_t magic = NCCL_SOCKET_MAGIC, enum mcclSocketType type = mcclSocketTypeUnknown, volatile uint32_t* abortFlag = NULL, int asyncFlag = 0);
// Create a listening socket. sock->addr can be pre-filled with IP & port info. sock->fd is set after a successful call
mcclResult_t mcclSocketListen(struct mcclSocket* sock);
mcclResult_t mcclSocketGetAddr(struct mcclSocket* sock, union mcclSocketAddress* addr);
// Connect to sock->addr. sock->fd is set after a successful call.
mcclResult_t mcclSocketConnect(struct mcclSocket* sock);
// Return socket connection state.
mcclResult_t mcclSocketReady(struct mcclSocket* sock, int *running);
// Accept an incoming connection from listenSock->fd and keep the file descriptor in sock->fd, with the remote side IP/port in sock->addr.
mcclResult_t mcclSocketAccept(struct mcclSocket* sock, struct mcclSocket* ulistenSock);
mcclResult_t mcclSocketGetFd(struct mcclSocket* sock, int* fd);
mcclResult_t mcclSocketSetFd(int fd, struct mcclSocket* sock);

#define NCCL_SOCKET_SEND 0
#define NCCL_SOCKET_RECV 1

mcclResult_t mcclSocketProgress(int op, struct mcclSocket* sock, void* ptr, int size, int* offset);
mcclResult_t mcclSocketWait(int op, struct mcclSocket* sock, void* ptr, int size, int* offset);
mcclResult_t mcclSocketSend(struct mcclSocket* sock, void* ptr, int size);
mcclResult_t mcclSocketRecv(struct mcclSocket* sock, void* ptr, int size);
mcclResult_t mcclSocketTryRecv(struct mcclSocket* sock, void* ptr, int size, int* closed, bool blocking);
mcclResult_t mcclSocketClose(struct mcclSocket* sock);
#endif
