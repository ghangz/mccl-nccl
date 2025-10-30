/*************************************************************************
 * Copyright (c) 2015-2020, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) 2022 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "net.h"
#include "bootstrap.h"
#include "checks.h"

#include <string.h>
#include <errno.h>
#include <dlfcn.h>
//#include <sys/types.h>
//#include <sys/stat.h>
//#include <unistd.h>

static mcclNet_v8_t mcclNet_v5_as_v8;
static mcclNet_v8_t mcclNet_v6_as_v8;
static mcclNet_v8_t mcclNet_v7_as_v8;
static mcclNet_v5_t *mcclNet_v5;
static mcclNet_v6_t *mcclNet_v6;
static mcclNet_v7_t *mcclNet_v7;
static mcclCollNet_v8_t mcclCollNet_v5_as_v8;
static mcclCollNet_v8_t mcclCollNet_v6_as_v8;
static mcclCollNet_v8_t mcclCollNet_v7_as_v8;
static mcclCollNet_v5_t *mcclCollNet_v5;
static mcclCollNet_v6_t *mcclCollNet_v6;
static mcclCollNet_v7_t *mcclCollNet_v7;

static mcclResult_t mcclNet_v7_as_v8_getProperties(int dev, mcclNetProperties_v8_t* props) {
  mcclNetProperties_v7_t p7;
  mcclResult_t ans = mcclNet_v7->getProperties(dev, &p7);
  if (ans != mcclSuccess) return ans;
  props->name = p7.name;
  props->pciPath = p7.pciPath;
  props->guid = p7.guid;
  props->ptrSupport = p7.ptrSupport;
  props->regIsGlobal = 0;
  props->speed = p7.speed;
  props->port = p7.port;
  props->maxComms = p7.maxComms;
  props->maxRecvs = p7.maxRecvs;
  props->latency = p7.latency;
  props->netDeviceType = p7.netDeviceType;
  props->netDeviceVersion = p7.netDeviceVersion;
  return mcclSuccess;
}

static mcclResult_t mcclNet_v7_as_v8_regMr(void* comm, void* data, size_t size, int type, void** mhandle) {
  if (size >= 1<<31) return mcclInternalError;
  return mcclNet_v7->regMr(comm, data, (int) size, type, mhandle);
}

static mcclResult_t mcclNet_v7_as_v8_init(mcclDebugLogger_t logfn) {
  NCCLCHECK(mcclNet_v7->init(logfn));
  mcclNet_v7_as_v8.name = mcclNet_v7->name;
  mcclNet_v7_as_v8.devices = mcclNet_v7->devices;
  mcclNet_v7_as_v8.getProperties = mcclNet_v7_as_v8_getProperties; // mcclNet_v5->getProperties;
  mcclNet_v7_as_v8.listen = mcclNet_v7->listen;
  mcclNet_v7_as_v8.connect = mcclNet_v7->connect;
  mcclNet_v7_as_v8.accept =  mcclNet_v7->accept;
  mcclNet_v7_as_v8.regMr = mcclNet_v7_as_v8_regMr;
  mcclNet_v7_as_v8.regMrDmaBuf = mcclNet_v7->regMrDmaBuf;
  mcclNet_v7_as_v8.deregMr = mcclNet_v7->deregMr;
  mcclNet_v7_as_v8.isend = mcclNet_v7->isend;
  mcclNet_v7_as_v8.irecv = mcclNet_v7->irecv;
  mcclNet_v7_as_v8.iflush = mcclNet_v7->iflush;
  mcclNet_v7_as_v8.test = mcclNet_v7->test;
  mcclNet_v7_as_v8.closeSend = mcclNet_v7->closeSend;
  mcclNet_v7_as_v8.closeRecv = mcclNet_v7->closeRecv;
  mcclNet_v7_as_v8.closeListen = mcclNet_v7->closeListen;
  mcclNet_v7_as_v8.getDeviceMr = mcclNet_v7->getDeviceMr;
  mcclNet_v7_as_v8.irecvConsumed = mcclNet_v7->irecvConsumed;
  return mcclSuccess;
}

static mcclResult_t mcclNet_v6_as_v8_getProperties(int dev, mcclNetProperties_v8_t* props) {
  mcclNetProperties_v6_t p6;
  mcclResult_t ans = mcclNet_v6->getProperties(dev, &p6);
  if (ans != mcclSuccess) return ans;
  props->name = p6.name;
  props->pciPath = p6.pciPath;
  props->guid = p6.guid;
  props->ptrSupport = p6.ptrSupport;
  props->regIsGlobal = 0;
  props->speed = p6.speed;
  props->port = p6.port;
  props->maxComms = p6.maxComms;
  props->maxRecvs = p6.maxRecvs;
  props->latency = p6.latency;
  props->netDeviceType = NCCL_NET_DEVICE_HOST;
  props->netDeviceVersion = NCCL_NET_DEVICE_INVALID_VERSION;
  return mcclSuccess;
}

static mcclResult_t mcclNet_v6_as_v8_regMr(void* comm, void* data, size_t size, int type, void** mhandle) {
  if (size >= 1<<31) return mcclInternalError;
  return mcclNet_v6->regMr(comm, data, (int) size, type, mhandle);
}

static mcclResult_t mcclNet_v6_as_v8_connect(int dev, void* handle, void** sendComm, mcclNetDeviceHandle_t** /*sendDevComm*/) {
  return mcclNet_v6->connect(dev, handle, sendComm);
}

static mcclResult_t mcclNet_v6_as_v8_accept(void* listenComm, void** recvComm, mcclNetDeviceHandle_t** /*recvDevComm*/) {
  return mcclNet_v6->accept(listenComm, recvComm);
}

static mcclResult_t mcclNet_v6_as_v8_init(mcclDebugLogger_t logfn) {
  NCCLCHECK(mcclNet_v6->init(logfn));
  mcclNet_v6_as_v8.name = mcclNet_v6->name;
  mcclNet_v6_as_v8.devices = mcclNet_v6->devices;
  mcclNet_v6_as_v8.getProperties = mcclNet_v6_as_v8_getProperties; // mcclNet_v5->getProperties;
  mcclNet_v6_as_v8.listen = mcclNet_v6->listen;
  mcclNet_v6_as_v8.connect = mcclNet_v6_as_v8_connect;
  mcclNet_v6_as_v8.accept =  mcclNet_v6_as_v8_accept;
  mcclNet_v6_as_v8.regMr = mcclNet_v6_as_v8_regMr;
  mcclNet_v6_as_v8.regMrDmaBuf = mcclNet_v6->regMrDmaBuf;
  mcclNet_v6_as_v8.deregMr = mcclNet_v6->deregMr;
  mcclNet_v6_as_v8.isend = mcclNet_v6->isend;
  mcclNet_v6_as_v8.irecv = mcclNet_v6->irecv;
  mcclNet_v6_as_v8.iflush = mcclNet_v6->iflush;
  mcclNet_v6_as_v8.test = mcclNet_v6->test;
  mcclNet_v6_as_v8.closeSend = mcclNet_v6->closeSend;
  mcclNet_v6_as_v8.closeRecv = mcclNet_v6->closeRecv;
  mcclNet_v6_as_v8.closeListen = mcclNet_v6->closeListen;
  mcclNet_v6_as_v8.getDeviceMr = NULL;
  mcclNet_v6_as_v8.irecvConsumed = NULL;
  return mcclSuccess;
}

static mcclResult_t mcclNet_v5_as_v8_getProperties(int dev, mcclNetProperties_v8_t* props) {
  mcclNetProperties_v6_t p6;
  mcclResult_t ans = mcclNet_v5->getProperties(dev, &p6);
  if (ans != mcclSuccess) return ans;
  props->name = p6.name;
  props->pciPath = p6.pciPath;
  props->guid = p6.guid;
  props->ptrSupport = p6.ptrSupport;
  props->regIsGlobal = 0;
  props->speed = p6.speed;
  props->port = p6.port;
  props->maxComms = p6.maxComms;
  props->maxRecvs = p6.maxRecvs;
  props->latency = p6.latency;
  props->netDeviceType    = NCCL_NET_DEVICE_HOST;
  props->netDeviceVersion = NCCL_NET_DEVICE_INVALID_VERSION;
  return mcclSuccess;
}

static mcclResult_t mcclNet_v5_as_v8_regMr(void* comm, void* data, size_t size, int type, void** mhandle) {
  if (size >= 1<<31) return mcclInternalError;
  return mcclNet_v5->regMr(comm, data, (int) size, type, mhandle);
}

static mcclResult_t mcclNet_v5_as_v8_connect(int dev, void* handle, void** sendComm, mcclNetDeviceHandle_t** /*sendDevComm*/) {
  return mcclNet_v5->connect(dev, handle, sendComm);
}

static mcclResult_t mcclNet_v5_as_v8_accept(void* listenComm, void** recvComm, mcclNetDeviceHandle_t** /*recvDevComm*/) {
  return mcclNet_v5->accept(listenComm, recvComm);
}

// We use a wrapper around the v5 init to copy over the struct contents
// post-init since they may not be initialized before hand.
static mcclResult_t mcclNet_v5_as_v8_init(mcclDebugLogger_t logfn) {
  NCCLCHECK(mcclNet_v5->init(logfn));
  mcclNet_v5_as_v8.name = mcclNet_v5->name;
  mcclNet_v5_as_v8.devices = mcclNet_v5->devices;
  mcclNet_v5_as_v8.getProperties = mcclNet_v5_as_v8_getProperties;
  mcclNet_v5_as_v8.listen = mcclNet_v5->listen;
  mcclNet_v5_as_v8.connect = mcclNet_v5_as_v8_connect;
  mcclNet_v5_as_v8.accept =  mcclNet_v5_as_v8_accept;
  mcclNet_v5_as_v8.regMr = mcclNet_v5_as_v8_regMr;
  mcclNet_v5_as_v8.regMrDmaBuf = NULL;
  mcclNet_v5_as_v8.deregMr = mcclNet_v5->deregMr;
  mcclNet_v5_as_v8.isend = mcclNet_v5->isend;
  mcclNet_v5_as_v8.irecv = mcclNet_v5->irecv;
  mcclNet_v5_as_v8.iflush = mcclNet_v5->iflush;
  mcclNet_v5_as_v8.test = mcclNet_v5->test;
  mcclNet_v5_as_v8.closeSend = mcclNet_v5->closeSend;
  mcclNet_v5_as_v8.closeRecv = mcclNet_v5->closeRecv;
  mcclNet_v5_as_v8.closeListen = mcclNet_v5->closeListen;
  mcclNet_v5_as_v8.getDeviceMr = NULL;
  mcclNet_v5_as_v8.irecvConsumed = NULL;
  return mcclSuccess;
}

static mcclResult_t mcclCollNet_v5_as_v8_getProperties(int dev, mcclNetProperties_v8_t* props) {
  mcclNetProperties_v6_t p6;
  mcclResult_t ans = mcclCollNet_v5->getProperties(dev, &p6);
  if (ans != mcclSuccess) return ans;
  props->name = p6.name;
  props->pciPath = p6.pciPath;
  props->guid = p6.guid;
  props->ptrSupport = p6.ptrSupport;
  props->regIsGlobal = 0;
  props->speed = p6.speed;
  props->port = p6.port;
  props->maxComms = p6.maxComms;
  props->maxRecvs = p6.maxRecvs;
  props->latency = p6.latency;
  props->netDeviceType    = NCCL_NET_DEVICE_HOST;
  props->netDeviceVersion = NCCL_NET_DEVICE_INVALID_VERSION;
  return mcclSuccess;
}

static mcclResult_t mcclCollNet_v5_as_v8_regMr(void* comm, void* data, size_t size, int type, void** mhandle) {
  if (size >= 1<<31) return mcclInternalError;
  return mcclCollNet_v5->regMr(comm, data, (int) size, type, mhandle);
}

// We use a wrapper around the v5 init to copy over the struct contents
// post-init since they may not be initialized before hand.
static mcclResult_t mcclCollNet_v5_as_v8_init(mcclDebugLogger_t logfn) {
  NCCLCHECK(mcclCollNet_v5->init(logfn));
  mcclCollNet_v5_as_v8.name = mcclCollNet_v5->name;
  mcclCollNet_v5_as_v8.devices = mcclCollNet_v5->devices;
  mcclCollNet_v5_as_v8.getProperties = mcclCollNet_v5_as_v8_getProperties;
  mcclCollNet_v5_as_v8.listen = mcclCollNet_v5->listen;
  mcclCollNet_v5_as_v8.connect = mcclCollNet_v5->connect;
  mcclCollNet_v5_as_v8.reduceSupport = mcclCollNet_v5->reduceSupport;
  mcclCollNet_v5_as_v8.regMr = mcclCollNet_v5_as_v8_regMr;
  mcclCollNet_v5_as_v8.regMrDmaBuf = NULL;
  mcclCollNet_v5_as_v8.deregMr = mcclCollNet_v5->deregMr;
  mcclCollNet_v5_as_v8.iallreduce = mcclCollNet_v5->iallreduce;
  mcclCollNet_v5_as_v8.iallgather = nullptr;
  mcclCollNet_v5_as_v8.ireducescatter = nullptr;
  mcclCollNet_v5_as_v8.iflush = mcclCollNet_v5->iflush;
  mcclCollNet_v5_as_v8.test = mcclCollNet_v5->test;
  mcclCollNet_v5_as_v8.closeColl = mcclCollNet_v5->closeColl;
  mcclCollNet_v5_as_v8.closeListen = mcclCollNet_v5->closeListen;
  return mcclSuccess;
}

static mcclResult_t mcclCollNet_v6_as_v8_getProperties(int dev, mcclNetProperties_v8_t* props) {
  mcclNetProperties_v6_t p6;
  mcclResult_t ans = mcclCollNet_v6->getProperties(dev, &p6);
  if (ans != mcclSuccess) return ans;
  props->name = p6.name;
  props->pciPath = p6.pciPath;
  props->guid = p6.guid;
  props->ptrSupport = p6.ptrSupport;
  props->regIsGlobal = 0;
  props->speed = p6.speed;
  props->port = p6.port;
  props->maxComms = p6.maxComms;
  props->maxRecvs = p6.maxRecvs;
  props->latency = p6.latency;
  props->netDeviceType    = NCCL_NET_DEVICE_HOST;
  props->netDeviceVersion = NCCL_NET_DEVICE_INVALID_VERSION;
  return mcclSuccess;
}

static mcclResult_t mcclCollNet_v6_as_v8_regMr(void* comm, void* data, size_t size, int type, void** mhandle) {
  if (size >= 1<<31) return mcclInternalError;
  return mcclCollNet_v6->regMr(comm, data, (int) size, type, mhandle);
}

// We use a wrapper around the v6 init to copy over the struct contents
// post-init since they may not be initialized before hand.
static mcclResult_t mcclCollNet_v6_as_v8_init(mcclDebugLogger_t logfn) {
  NCCLCHECK(mcclCollNet_v6->init(logfn));
  mcclCollNet_v6_as_v8.name = mcclCollNet_v6->name;
  mcclCollNet_v6_as_v8.devices = mcclCollNet_v6->devices;
  mcclCollNet_v6_as_v8.getProperties = mcclCollNet_v6_as_v8_getProperties;
  mcclCollNet_v6_as_v8.listen = mcclCollNet_v6->listen;
  mcclCollNet_v6_as_v8.connect = mcclCollNet_v6->connect;
  mcclCollNet_v6_as_v8.reduceSupport = mcclCollNet_v6->reduceSupport;
  mcclCollNet_v6_as_v8.regMr = mcclCollNet_v6_as_v8_regMr;
  mcclCollNet_v6_as_v8.regMrDmaBuf = mcclCollNet_v6->regMrDmaBuf;
  mcclCollNet_v6_as_v8.deregMr = mcclCollNet_v6->deregMr;
  mcclCollNet_v6_as_v8.iallreduce = mcclCollNet_v6->iallreduce;
  mcclCollNet_v6_as_v8.iallgather = nullptr;
  mcclCollNet_v6_as_v8.ireducescatter = nullptr;
  mcclCollNet_v6_as_v8.iflush = mcclCollNet_v6->iflush;
  mcclCollNet_v6_as_v8.test = mcclCollNet_v6->test;
  mcclCollNet_v6_as_v8.closeColl = mcclCollNet_v6->closeColl;
  mcclCollNet_v6_as_v8.closeListen = mcclCollNet_v6->closeListen;
  return mcclSuccess;
}

static mcclResult_t mcclCollNet_v7_as_v8_getProperties(int dev, mcclNetProperties_v8_t* props) {
  mcclNetProperties_v7_t p7;
  mcclResult_t ans = mcclCollNet_v7->getProperties(dev, &p7);
  if (ans != mcclSuccess) return ans;
  props->name = p7.name;
  props->pciPath = p7.pciPath;
  props->guid = p7.guid;
  props->ptrSupport = p7.ptrSupport;
  props->regIsGlobal = 0;
  props->speed = p7.speed;
  props->port = p7.port;
  props->maxComms = p7.maxComms;
  props->maxRecvs = p7.maxRecvs;
  props->latency = p7.latency;
  props->netDeviceType    = NCCL_NET_DEVICE_HOST;
  props->netDeviceVersion = NCCL_NET_DEVICE_INVALID_VERSION;
  return mcclSuccess;
}

static mcclResult_t mcclCollNet_v7_as_v8_regMr(void* comm, void* data, size_t size, int type, void** mhandle) {
  if (size >= 1<<31) return mcclInternalError;
  return mcclCollNet_v7->regMr(comm, data, (int) size, type, mhandle);
}

// We use a wrapper around the v7 init to copy over the struct contents
// post-init since they may not be initialized before hand.
static mcclResult_t mcclCollNet_v7_as_v8_init(mcclDebugLogger_t logfn) {
  NCCLCHECK(mcclCollNet_v7->init(logfn));
  mcclCollNet_v7_as_v8.name = mcclCollNet_v7->name;
  mcclCollNet_v7_as_v8.devices = mcclCollNet_v7->devices;
  mcclCollNet_v7_as_v8.getProperties = mcclCollNet_v7_as_v8_getProperties;
  mcclCollNet_v7_as_v8.listen = mcclCollNet_v7->listen;
  mcclCollNet_v7_as_v8.connect = mcclCollNet_v7->connect;
  mcclCollNet_v7_as_v8.reduceSupport = mcclCollNet_v7->reduceSupport;
  mcclCollNet_v7_as_v8.regMr = mcclCollNet_v7_as_v8_regMr;
  mcclCollNet_v7_as_v8.regMrDmaBuf = mcclCollNet_v7->regMrDmaBuf;
  mcclCollNet_v7_as_v8.deregMr = mcclCollNet_v7->deregMr;
  mcclCollNet_v7_as_v8.iallreduce = mcclCollNet_v7->iallreduce;
  mcclCollNet_v7_as_v8.iallgather = nullptr;
  mcclCollNet_v7_as_v8.ireducescatter = nullptr;
  mcclCollNet_v7_as_v8.iflush = mcclCollNet_v7->iflush;
  mcclCollNet_v7_as_v8.test = mcclCollNet_v7->test;
  mcclCollNet_v7_as_v8.closeColl = mcclCollNet_v7->closeColl;
  mcclCollNet_v7_as_v8.closeListen = mcclCollNet_v7->closeListen;
  return mcclSuccess;
}

static pthread_mutex_t netLock = PTHREAD_MUTEX_INITIALIZER;
mcclNet_t* mcclNets[3] = { nullptr, &mcclNetIb, &mcclNetSocket };
mcclCollNet_t* mcclCollNets[3] = { nullptr, nullptr, nullptr };
enum mcclNetState {
  mcclNetStateInit = 0,
  mcclNetStateEnabled = 1,
  mcclNetStateDisabled = 2
};
enum mcclNetState mcclNetStates[3] = { mcclNetStateInit, mcclNetStateInit, mcclNetStateInit };
enum mcclNetState mcclCollNetStates[3] = { mcclNetStateInit, mcclNetStateInit, mcclNetStateInit };

mcclResult_t mcclNetPluginInit() {
  char mcclNetPluginName[128];
  const char* envPluginName = mcclGetEnv("NCCL_NET_PLUGIN");
  if (envPluginName && strlen(envPluginName)) {
    snprintf(mcclNetPluginName, 128, "libmccl-net-%s.so", envPluginName);
    INFO(NCCL_INIT, "Plugin name set by env to %s", mcclNetPluginName);
  } else {
    sprintf(mcclNetPluginName, "libmccl-net.so");
  }
  void* netPluginLib = dlopen(mcclNetPluginName, RTLD_NOW | RTLD_LOCAL);
  if (netPluginLib == nullptr) {
    // dlopen does not guarantee to set errno, but dlerror only gives us a
    // string, so checking errno doesn't hurt to try to provide a better
    // error message
    if (errno == ENOENT) {
      INFO(NCCL_INIT|NCCL_NET, "NET/Plugin : dlerror=%s No plugin found (%s), using internal implementation", dlerror(), mcclNetPluginName);
      // exit(-1);
    } else {
      INFO(NCCL_INIT|NCCL_NET, "NET/Plugin : Plugin load returned %d : %s.", errno, dlerror());
    }
    return mcclSuccess;
  }

  mcclNets[0] = (mcclNet_v8_t*)dlsym(netPluginLib, "mcclNetPlugin_v8");
  if (mcclNets[0] == nullptr) {
    INFO(NCCL_INIT|NCCL_NET, "NET/Plugin: Failed to find mcclNetPlugin_v8 symbol.");
    // Try v7 plugin
    mcclNet_v7 = (mcclNet_v7_t*)dlsym(netPluginLib, "mcclNetPlugin_v7");
    if (mcclNet_v7 == nullptr) {
      // Try v6 plugin
      mcclNet_v6 = (mcclNet_v6_t*)dlsym(netPluginLib, "mcclNetPlugin_v6");
      if (mcclNet_v6 == nullptr) {
        // Try v5 plugin
        mcclNet_v5 = (mcclNet_v5_t*)dlsym(netPluginLib, "mcclNetPlugin_v5");
        if (mcclNet_v5 == nullptr) {
          INFO(NCCL_INIT|NCCL_NET, "NET/Plugin: Failed to find mcclNetPlugin symbol (>= v5). mcclNetPlugin symbols v4 and lower are not supported.");
          if (netPluginLib != nullptr) dlclose(netPluginLib);
          return mcclSuccess;
        } else {
          mcclNets[0] = &mcclNet_v5_as_v8;
          mcclNet_v5_as_v8.init = mcclNet_v5_as_v8_init;
          // Set the name right away to allow for NCCL_NET=... to work
          mcclNet_v5_as_v8.name = mcclNet_v5->name;
          INFO(NCCL_INIT|NCCL_NET, "NET/Plugin: Loaded net plugin %s (v5)", mcclNets[0]->name);
        }
      } else {
        mcclNets[0] = &mcclNet_v6_as_v8;
        mcclNet_v6_as_v8.init = mcclNet_v6_as_v8_init;
        // Set the name right away to allow for NCCL_NET=... to work
        mcclNet_v6_as_v8.name = mcclNet_v6->name;
        INFO(NCCL_INIT|NCCL_NET, "NET/Plugin: Loaded net plugin %s (v6)", mcclNets[0]->name);
      }
    } else {
      mcclNets[0] = &mcclNet_v7_as_v8;
      mcclNet_v7_as_v8.init = mcclNet_v7_as_v8_init;
      // Set the name right away to allow for NCCL_NET=... to work
      mcclNet_v7_as_v8.name = mcclNet_v7->name;
      INFO(NCCL_INIT|NCCL_NET, "NET/Plugin: Loaded net plugin %s (v7)", mcclNets[0]->name);
    }
  }

  // Check for CollNet
  mcclCollNets[0] = (mcclCollNet_v8_t*)dlsym(netPluginLib, "mcclCollNetPlugin_v8");
  if (mcclCollNets[0] == nullptr) {
    INFO(NCCL_INIT|NCCL_NET, "NET/Plugin: Failed to find mcclCollNetPlugin_v8 symbol.");
    mcclCollNet_v7 = (mcclCollNet_v7_t*)dlsym(netPluginLib, "mcclCollNetPlugin_v7");
    if (mcclCollNet_v7 == nullptr) {
      mcclCollNet_v6 = (mcclCollNet_v6_t*)dlsym(netPluginLib, "mcclCollNetPlugin_v6");
      if (mcclCollNet_v6 == nullptr) {
        mcclCollNet_v5 = (mcclCollNet_v5_t*)dlsym(netPluginLib, "mcclCollNetPlugin_v5");
        if (mcclCollNet_v5 == nullptr) {
          INFO(NCCL_INIT|NCCL_NET, "NET/Plugin: Failed to find mcclCollNetPlugin symbol (>= v5). mcclCollNetPlugin symbols v4 and lower are not supported.");
        } else {
          mcclCollNets[0] = &mcclCollNet_v5_as_v8;
          mcclCollNet_v5_as_v8.init = mcclCollNet_v5_as_v8_init;
          mcclCollNet_v5_as_v8.name = mcclCollNet_v5->name;
          INFO(NCCL_INIT|NCCL_NET, "NET/Plugin: Loaded coll plugin %s (v5)", mcclCollNets[0]->name);
        }
      } else {
        mcclCollNets[0] = &mcclCollNet_v6_as_v8;
        mcclCollNet_v6_as_v8.init = mcclCollNet_v6_as_v8_init;
        mcclCollNet_v6_as_v8.name = mcclCollNet_v6->name;
        INFO(NCCL_INIT|NCCL_NET, "NET/Plugin: Loaded coll plugin %s (v6)", mcclCollNets[0]->name);
      }
    } else {
      mcclCollNets[0] = &mcclCollNet_v7_as_v8;
      mcclCollNet_v7_as_v8.init = mcclCollNet_v7_as_v8_init;
      mcclCollNet_v7_as_v8.name = mcclCollNet_v7->name;
      INFO(NCCL_INIT|NCCL_NET, "NET/Plugin: Loaded coll plugin %s (v7)", mcclCollNets[0]->name);
    }
  }
  return mcclSuccess;
}

mcclResult_t mcclNetCheckDeviceVersion(struct mcclComm* comm, mcclNet_t* net, int dev) {
  mcclNetProperties_t props;

  NCCLCHECK(net->getProperties(dev, &props));
  mcclNetDeviceType type = props.netDeviceType;
  if (type) switch (type) {
    case NCCL_NET_DEVICE_UNPACK:
      if (props.netDeviceVersion == NCCL_NET_DEVICE_UNPACK_VERSION) {
        INFO(NCCL_INIT, "Using NCCL_NET_DEVICE_UNPACK net plugin version %d",
          props.netDeviceVersion);
        return mcclSuccess;
      } else {
        WARN("NCCL_DEVICE_UNPACK plugin has incompatible version %d, this NCCL build is compatible with %d, not using it",
          props.netDeviceVersion, NCCL_NET_DEVICE_UNPACK_VERSION);
        return mcclInternalError;
      }
    default:
      WARN("Unknown device code index");
      return mcclInternalError;
  }

  INFO(NCCL_INIT, "Using non-device net plugin version %d",
    props.netDeviceVersion);
  return mcclSuccess;
}

static mcclResult_t netGetState(int i, enum mcclNetState* state) {
  pthread_mutex_lock(&netLock);
  if (mcclNetStates[i] == mcclNetStateInit) {
    int ndev;
    if (mcclNets[i]->init(mcclDebugLog) != mcclSuccess) mcclNetStates[i] = mcclNetStateDisabled;
    else if (mcclNets[i]->devices(&ndev) != mcclSuccess || ndev <= 0) mcclNetStates[i] = mcclNetStateDisabled;
    else mcclNetStates[i] = mcclNetStateEnabled;
  }
  *state = mcclNetStates[i];
  pthread_mutex_unlock(&netLock);
  return mcclSuccess;
}

static mcclResult_t collNetGetState(int i, enum mcclNetState* state) {
  pthread_mutex_lock(&netLock);
  if (mcclCollNetStates[i] == mcclNetStateInit) {
    int ndev;
    if (mcclCollNets[i]->init(mcclDebugLog) != mcclSuccess) mcclCollNetStates[i] = mcclNetStateDisabled;
    else if (mcclCollNets[i]->devices(&ndev) != mcclSuccess || ndev <= 0) mcclCollNetStates[i] = mcclNetStateDisabled;
    else mcclCollNetStates[i] = mcclNetStateEnabled;
  }
  *state = mcclCollNetStates[i];
  pthread_mutex_unlock(&netLock);
  return mcclSuccess;
}

mcclResult_t mcclNetInit(struct mcclComm* comm) {
  // Initialize main communication network
  const char* netName;
  bool ok = false;

  netName = comm->config.netName;
  for (int i=0; i<3; i++) {
    if (mcclNets[i] == nullptr) continue;
    enum mcclNetState state;
    NCCLCHECK(netGetState(i, &state));
    if (state != mcclNetStateEnabled) continue;
    if (netName && strcasecmp(netName, mcclNets[i]->name) != 0) continue;
    if (mcclSuccess != mcclNetCheckDeviceVersion(comm, mcclNets[i], 0)) {
      // Mismatched device plugin version
      continue;
    }

    comm->mcclNet = mcclNets[i];
    ok = true;

    if (mcclCollNets[i]) {
      NCCLCHECK(collNetGetState(i, &state));
      if (state == mcclNetStateEnabled) {
        comm->mcclCollNet = mcclCollNets[i];
      }
    }
    break;
  }

  if (!ok) {
    WARN("Error: network %s not found.", netName ? netName : "");
    return mcclInvalidUsage;
  }
  return mcclSuccess;
}

mcclResult_t mcclGpuGdrSupport(struct mcclComm* comm, int* gdrSupport) {
  constexpr int GPU_BUF_SIZE = 2*1024*1024;
#if CUDART_VERSION >= 11030
  // In CUDA 11.3 and later we can now query the cudaDevAttrGPUDirectRDMASupported attribute
  int driverVersion;
  CUDACHECK(cudaDriverGetVersion(&driverVersion));
  if (driverVersion >= 11030) {
    int cudaDev, attr = 0;
    CUDACHECK(cudaGetDevice(&cudaDev));
    CUDACHECK(cudaDeviceGetAttribute(&attr, cudaDevAttrGPUDirectRDMASupported, cudaDev));
    *gdrSupport = attr;
    return mcclSuccess;
  }
#endif
  static int gdrSupportMatrix[32] = {
	  -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
	  -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 };
  if (gdrSupportMatrix[comm->cudaDev] == -1) {
    int netDevs;
    NCCLCHECK(comm->mcclNet->devices(&netDevs));
    gdrSupportMatrix[comm->cudaDev] = 0;
    for (int dev=0; dev<netDevs; dev++) {
      // Find a net device which is GDR-capable
      mcclNetProperties_t props;
      NCCLCHECK(comm->mcclNet->getProperties(dev, &props));
      if ((props.ptrSupport & NCCL_PTR_CUDA) == 0) continue;
#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__))
      gdrSupportMatrix[comm->cudaDev] = 1;
      break;
#endif

    // Allocate memory on the GPU and try to register it on the NIC.
    void *lComm = NULL, *sComm = NULL, *rComm = NULL;
    mcclNetHandle_t handle;
    char* gpuPtr = NULL;
    void* mHandle = NULL;
    mcclResult_t ret;
    mcclDebugNoWarn = NCCL_NET;
    NCCLCHECKGOTO(comm->mcclNet->listen(dev, &handle, &lComm), ret, cleanup1);

    bool connected;
    connected = false;
    while (!connected) {

      // If we're aborting now, skip to cleanup
      if (__atomic_load_n(comm->abortFlag, __ATOMIC_RELAXED)) {
        goto cleanup2;
      }

      if (sComm == NULL)
        NCCLCHECKGOTO(comm->mcclNet->connect(dev, &handle, &sComm, NULL), ret, cleanup2);

      if (rComm == NULL)
        NCCLCHECKGOTO(comm->mcclNet->accept(lComm, &rComm, NULL), ret, cleanup2);

      connected = (rComm != NULL) && (sComm != NULL);
    }

    NCCLCHECKGOTO(mcclCudaMalloc(&gpuPtr, GPU_BUF_SIZE), ret, cleanup2);
    if (comm->mcclNet->regMr(sComm, gpuPtr, GPU_BUF_SIZE, NCCL_PTR_CUDA, &mHandle) == mcclSuccess) {
      NCCLCHECK(comm->mcclNet->deregMr(sComm, mHandle));
      NCCLCHECK(comm->mcclNet->regMr(rComm, gpuPtr, GPU_BUF_SIZE, NCCL_PTR_CUDA, &mHandle));
      NCCLCHECK(comm->mcclNet->deregMr(rComm, mHandle));
      gdrSupportMatrix[comm->cudaDev] = 1;
    }
    mcclDebugNoWarn = 0;
    NCCLCHECK(mcclCudaFree(gpuPtr));
cleanup2:
    if (rComm != NULL)
      NCCLCHECK(comm->mcclNet->closeRecv(rComm));
    if (sComm != NULL)
      NCCLCHECK(comm->mcclNet->closeSend(sComm));
    NCCLCHECK(comm->mcclNet->closeListen(lComm));
cleanup1:
      break;
    }
  }
  *gdrSupport = gdrSupportMatrix[comm->cudaDev];
  return mcclSuccess;
}

int mcclNetVersion(struct mcclComm* comm) {
  return
    (comm->mcclNet == &mcclNet_v5_as_v8) ? 5 :
    (comm->mcclNet == &mcclNet_v6_as_v8) ? 6 :
    (comm->mcclNet == &mcclNet_v7_as_v8) ? 7 :
    8;
}
