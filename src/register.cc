/*************************************************************************
 * Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "argcheck.h" // Need some checks here since we access comm
#include "mccl.h"
#include "comm.h"
#include "net.h"
#include "register.h"

mcclResult_t mcclNetDeregister(struct mcclComm* comm, struct mcclReg* reg) {
  struct mcclRegCache* cache = &comm->regCache;
  mcclDebugNoWarn = NCCL_NET;
  for (int d=0; d<reg->nDevs; d++) {
    if (reg->handles[d] != NULL) NCCLCHECK(comm->mcclNet->deregMr(cache->sComms[reg->devs[d]], reg->handles[d]));
  }
  reg->nDevs = 0;
  free(reg->handles);
  reg->handles = NULL;
  mcclDebugNoWarn = 0;
  return mcclSuccess;
}

mcclResult_t mcclNetRegister(struct mcclComm* comm, void* addr, size_t size, struct mcclReg* reg) {
  struct mcclRegCache* cache = &comm->regCache;
  int netCount;
  NCCLCHECK(mcclTopoGetNetCount(comm->topo, &netCount));
  if (netCount == 0) return mcclSuccess;

  mcclResult_t ret = mcclSuccess;

  // Find local devices for p2p operations
  for (int c=0; c<comm->p2pnChannels; c++) {
    int dev;
    if (mcclTopoGetLocalNet(comm->topo, comm->rank, c, &dev) != mcclSuccess) goto end; // No local net
    mcclNetProperties_t props;
    NCCLCHECKGOTO(comm->mcclNet->getProperties(dev, &props), ret, end);
    if (props.regIsGlobal == 0) { // We need to be sure all NICs support global registration.
      reg->nDevs = 0;
      break;
    }
    int found = 0;
    for (int d=0; d<reg->nDevs; d++) if (reg->devs[d] == dev) found = 1;
    if (!found) reg->devs[reg->nDevs++] = dev;
  }

  NCCLCHECKGOTO(mcclCalloc(&reg->handles, reg->nDevs), ret, end);

  mcclDebugNoWarn = NCCL_NET;
  for (int d=0; d<reg->nDevs; d++) {
    int dev = reg->devs[d];
    reg->handles[d] = NULL;

    if (cache->sComms[dev] == NULL) {
      // Create a loopback network comm object for that device to register the buffers.
      void *lComm = NULL;
      mcclNetHandle_t netHandle;
      bool connected = false;
      NCCLCHECKGOTO(comm->mcclNet->listen(dev, &netHandle, &lComm), ret, end);
      while (!connected) {
        if (*comm->abortFlag) {
          goto end;
        }
        if (cache->sComms[dev] == NULL)
          NCCLCHECKGOTO(comm->mcclNet->connect(dev, &netHandle, cache->sComms+dev, NULL), ret, end);
        if (cache->rComms[dev] == NULL)
          NCCLCHECKGOTO(comm->mcclNet->accept(lComm, cache->rComms+dev, NULL), ret, end);
        connected = (cache->rComms[dev] != NULL) && (cache->sComms[dev] != NULL);
      }
      NCCLCHECK(comm->mcclNet->closeListen(lComm));
    }
    if (comm->mcclNet->regMr(cache->sComms[dev], addr, size, NCCL_PTR_CUDA, reg->handles+d) != mcclSuccess) {
      reg->handles[d] = NULL;
      NCCLCHECK(mcclNetDeregister(comm, reg));
      reg->nDevs = 0;
      goto end;
    }
  }
end:
  mcclDebugNoWarn = 0;
  if (ret != mcclSuccess) NCCLCHECK(mcclNetDeregister(comm, reg));
  return ret;
}

mcclResult_t mcclRegFind(struct mcclComm* comm, const void* data, size_t size, struct mcclReg** reg) {
  struct mcclRegCache* cache = &comm->regCache;
  uintptr_t pageSize = cache->pageSize;
  uintptr_t addr = (uintptr_t)data & -pageSize;
  size_t pages = ((uintptr_t)data + size - addr + pageSize-1)/pageSize;

  *reg = NULL;
  for (int slot=0; /*true*/; slot++) {
    if (slot == cache->population || addr < cache->slots[slot]->addr) return mcclSuccess;
    if ((addr >= cache->slots[slot]->addr) &&
        ((addr-cache->slots[slot]->addr)/pageSize+pages) <= cache->slots[slot]->pages) {
      *reg = cache->slots[slot];
      return mcclSuccess;
    }
  }
}
NCCL_PARAM(LocalRegister, "LOCAL_REGISTER", 1);

mcclResult_t mcclRegister(struct mcclComm* comm, void* data, size_t size, void** handle) {
  if (!mcclParamLocalRegister()) return mcclSuccess;
  struct mcclRegCache* cache = &comm->regCache;
  uintptr_t pageSize = cache->pageSize;
  uintptr_t addr = (uintptr_t)data & -pageSize;
  size_t pages = ((uintptr_t)data + size - addr + pageSize-1)/pageSize;
  for (int slot=0; /*true*/; slot++) {
    if ((slot == cache->population) || (addr < cache->slots[slot]->addr)) {
      if (cache->population == cache->capacity) { // must grow cache
        cache->capacity = cache->capacity < 32 ? 32 : 2*cache->capacity;
        NCCLCHECK(mcclRealloc(&cache->slots, cache->population, cache->capacity));
      }
      memmove(cache->slots+slot+1, cache->slots+slot, (cache->population-slot)*sizeof(struct mcclReg*));
      NCCLCHECK(mcclCalloc(cache->slots+slot, 1));
      struct mcclReg* regSlot = cache->slots[slot];
      regSlot->addr = addr;
      regSlot->pages = pages;
      regSlot->refs = 1;
      NCCLCHECK(mcclNetRegister(comm, (void*)addr, pages*pageSize, regSlot));
      regSlot->state |= NET_REG_COMPLETE;
      cache->population += 1;
      *handle = regSlot;
      return mcclSuccess;
    } else if ((addr >= cache->slots[slot]->addr) &&
        ((addr-cache->slots[slot]->addr)/pageSize+pages) <= cache->slots[slot]->pages) {
      cache->slots[slot]->refs++;
      *handle = cache->slots[slot];
      return mcclSuccess;
    }
  }
}

mcclResult_t mcclRegCleanup(struct mcclComm* comm) {
  struct mcclRegCache* cache = &comm->regCache;
  for (int i=0; i<cache->population; i++) {
    INFO(NCCL_INIT, "Cleanup buffer %p pages %lx", (void*)cache->slots[i]->addr, cache->slots[i]->pages);
    NCCLCHECK(mcclNetDeregister(comm, cache->slots[i]));
    if (cache->slots[i]->state & NVLS_REG_COMPLETE) NCCLCHECK(mcclNvlsDeregBuffer(&cache->slots[i]->mcHandle, cache->slots[i]->regAddr, cache->slots[i]->dev, cache->slots[i]->regSize));
    free(cache->slots[i]);
  }
  free(cache->slots);
  for (int d=0; d<MAXCHANNELS; d++) {
    if (cache->sComms[d]) NCCLCHECK(comm->mcclNet->closeSend(cache->sComms[d]));
    if (cache->rComms[d]) NCCLCHECK(comm->mcclNet->closeRecv(cache->rComms[d]));
  }
  return mcclSuccess;
}

NCCL_API(mcclResult_t, mcclCommRegister, const mcclComm_t comm, void* buff, size_t size, void** handle);
mcclResult_t mcclCommRegister(const mcclComm_t comm, void* buff, size_t size, void** handle) {
  NCCLCHECK(PtrCheck(comm, "mcclCommRegister", "comm"));
  if (comm->checkPointers) NCCLCHECK(CudaPtrCheck(buff, comm, "buff", "mcclCommRegister"));
  NCCLCHECK(mcclRegister(comm, buff, size, handle));
  return mcclSuccess;
}

NCCL_API(mcclResult_t, mcclCommDeregister, const mcclComm_t comm, void* handle);
mcclResult_t mcclCommDeregister(const mcclComm_t comm, void* handle) {
  NCCLCHECK(PtrCheck(comm, "mcclCommRegister", "comm"));
  struct mcclReg* reg = (struct mcclReg*)handle;
  struct mcclRegCache* cache = &comm->regCache;
  int slot;
  for (slot=0; slot<cache->population && cache->slots[slot] != reg; slot++);
  if (slot == cache->population) {
    WARN("Deregister: Could not find handle");
    return mcclInvalidUsage;
  }
  if (--reg->refs) return mcclSuccess;
  NCCLCHECK(mcclNetDeregister(comm, reg));
  if (reg->state & NVLS_REG_COMPLETE) {
    NCCLCHECK(mcclNvlsDeregBuffer(&reg->mcHandle, reg->regAddr, reg->dev, reg->regSize));
    reg->regAddr = (MCdeviceptr)NULL;
  }
  free(reg);
  memmove(cache->slots+slot, cache->slots+slot+1, (cache->population-slot-1)*sizeof(struct mcclReg*));
  cache->population -= 1;
  return mcclSuccess;
}
