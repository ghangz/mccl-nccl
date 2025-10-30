/*************************************************************************
 * Copyright (c) 2019-2022, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) 2019-2022 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef NCCL_ALLOC_H_
#define NCCL_ALLOC_H_

#include "mccl.h"
#include "checks.h"
#include "align.h"
#include "utils.h"
#include "p2p.h"
#include <sys/mman.h>
#include <unistd.h>
#include <stdlib.h>
#include <string.h>
#include "mccl_vars.h"

uint64_t clockNano(); // from utils.h with which we have a circular dependency

template <typename T>
mcclResult_t mcclCudaHostCallocDebug(T** ptr, size_t nelem, const char *filefunc, int line) {
  mcclResult_t result = mcclSuccess;
  mcStreamCaptureMode mode = mcStreamCaptureModeRelaxed;
  *ptr = nullptr;
  CUDACHECK(mcThreadExchangeStreamCaptureMode(&mode));
#ifndef MN_MIXED
  int managed = 0;
  CUDACHECK(mcDeviceGetAttribute(&managed, mcDeviceAttributeDirectManagedMemAccessFromHost, 0));
  if (managed) {
#if defined(MC_UNCACHED_MEMORY)
    CUDACHECKGOTO(mcExtMallocWithFlags((void**)ptr, nelem*sizeof(T), mcDeviceMallocUncached), result, finish);
#else
    CUDACHECKGOTO(mcExtMallocWithFlags((void**)ptr, nelem*sizeof(T), mcDeviceMallocFinegrained), result, finish);
#endif
  } else
#endif
    CUDACHECKGOTO(mcMallocHost(ptr, nelem*sizeof(T), mcMallocHostMapped), result, finish);
  memset(*ptr, 0, nelem*sizeof(T));
finish:
  CUDACHECK(mcThreadExchangeStreamCaptureMode(&mode));
  if (*ptr == nullptr) WARN("Failed to CUDA host alloc %ld bytes", nelem*sizeof(T));
  INFO(NCCL_ALLOC, "%s:%d Cuda Host Alloc Size %ld pointer %p", filefunc, line, nelem*sizeof(T), *ptr);
  return result;
}
#define mcclCudaHostCalloc(...) mcclCudaHostCallocDebug(__VA_ARGS__, __FILE__, __LINE__)

inline mcclResult_t mcclCudaHostFree(void* ptr) {
  CUDACHECK(mcFreeHost(ptr));
  return mcclSuccess;
}

template <typename T>
mcclResult_t mcclCallocDebug(T** ptr, size_t nelem, const char *filefunc, int line) {
  void* p = malloc(nelem*sizeof(T));
  if (p == NULL) {
    WARN("Failed to malloc %ld bytes", nelem*sizeof(T));
    return mcclSystemError;
  }
  //INFO(NCCL_ALLOC, "%s:%d malloc Size %ld pointer %p", filefunc, line, nelem*sizeof(T), p);
  memset(p, 0, nelem*sizeof(T));
  *ptr = (T*)p;
  return mcclSuccess;
}
#define mcclCalloc(...) mcclCallocDebug(__VA_ARGS__, __FILE__, __LINE__)

template <typename T>
mcclResult_t mcclRealloc(T** ptr, size_t oldNelem, size_t nelem) {
  if (nelem < oldNelem) return mcclInternalError;
  if (nelem == oldNelem) return mcclSuccess;

  T* oldp = *ptr;
  T* p = (T*)malloc(nelem*sizeof(T));
  if (p == NULL) {
    WARN("Failed to malloc %ld bytes", nelem*sizeof(T));
    return mcclSystemError;
  }
  memcpy(p, oldp, oldNelem*sizeof(T));
  free(oldp);
  memset(p+oldNelem, 0, (nelem-oldNelem)*sizeof(T));
  *ptr = (T*)p;
  INFO(NCCL_ALLOC, "Mem Realloc old size %ld, new size %ld pointer %p", oldNelem*sizeof(T), nelem*sizeof(T), *ptr);
  return mcclSuccess;
}

struct __attribute__ ((aligned(64))) allocationTracker {
  union {
    struct {
      uint64_t totalAlloc;
      uint64_t totalAllocSize;
    };
    char align[64];
  };
};
static_assert(sizeof(struct allocationTracker) == 64, "allocationTracker must be size of 64 bytes");
#define MAX_ALLOC_TRACK_NGPU 32
extern struct allocationTracker allocTracker[];

#if CUDART_VERSION >= 11030

#include <cuda.h>
#include "cudawrap.h"

static inline mcclResult_t mcclCuMemAlloc(void **ptr, CUmemGenericAllocationHandle *handlep, size_t size) {
  mcclResult_t result = mcclSuccess;
  size_t granularity = 0;
  CUdevice currentDev;
  CUmemAllocationProp prop = {};
  CUmemAccessDesc accessDesc = {};
  CUmemGenericAllocationHandle handle;
  CUmemAllocationHandleType type = mcclCuMemHandleType;
  int cudaDev;
  int flag = 0;
  CUDACHECK(mcGetDevice(&cudaDev));
  CUCHECK(cuDeviceGet(&currentDev, cudaDev));
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.requestedHandleTypes = type;
  prop.location.id = currentDev;
  // Query device to see if RDMA support is available
  CUCHECK(cuDeviceGetAttribute(&flag, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_SUPPORTED, currentDev));
  if (flag) prop.allocFlags.gpuDirectRDMACapable = 1;
  CUCHECK(cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
  ALIGN_SIZE(size, granularity);
  /* Allocate the physical memory on the device */
  CUCHECK(cuMemCreate(&handle, size, &prop, 0));
  /* Reserve a virtual address range */
  CUCHECK(cuMemAddressReserve((CUdeviceptr *)ptr, size, granularity, 0, 0));
  /* Map the virtual address range to the physical allocation */
  CUCHECK(cuMemMap((CUdeviceptr)*ptr, size, 0, handle, 0));
  /* Now allow RW access to the newly mapped memory */
  accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  accessDesc.location.id = currentDev;
  accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  CUCHECK(cuMemSetAccess((CUdeviceptr)*ptr, size, &accessDesc, 1));
  if (handlep) *handlep = handle;
  TRACE(NCCL_ALLOC, "CuMem Alloc Size %zi pointer %p handle %llx", size, *ptr, handle);
  return result;
}

static inline mcclResult_t mcclCuMemFree(void *ptr) {
  if (ptr == NULL) return mcclSuccess;
  mcclResult_t result = mcclSuccess;
  CUmemGenericAllocationHandle handle;
  size_t size = 0;
  CUCHECK(cuMemRetainAllocationHandle(&handle, ptr));
  CUCHECK(cuMemRelease(handle));
  CUCHECK(cuMemGetAddressRange(NULL, &size, (CUdeviceptr)ptr));
  TRACE(NCCL_ALLOC, "CuMem Free Size %zi pointer %p handle 0x%llx", size, ptr, handle);
  CUCHECK(cuMemUnmap((CUdeviceptr)ptr, size));
  CUCHECK(cuMemRelease(handle));
  CUCHECK(cuMemAddressFree((CUdeviceptr)ptr, size));
  return result;
}

#else

extern int mcclCuMemEnable();

static inline mcclResult_t mcclCuMemAlloc(void **ptr, void *handlep, size_t size) {
  WARN("CUMEM not supported prior to CUDA 11.3");
  return mcclInternalError;
}
static inline mcclResult_t mcclCuMemFree(void *ptr) {
  WARN("CUMEM not supported prior to CUDA 11.3");
  return mcclInternalError;
}

#endif

template <typename T>
mcclResult_t mcclCudaMallocDebug(const char *filefunc, int line, T** ptr, size_t nelem, unsigned int flags = mcDeviceMallocDefault) {
  mcclResult_t result = mcclSuccess;
  mcStreamCaptureMode mode = mcStreamCaptureModeRelaxed;
  *ptr = nullptr;
  CUDACHECK(mcThreadExchangeStreamCaptureMode(&mode));
  CUDACHECKGOTO(mcExtMallocWithFlags((void**)ptr, nelem*sizeof(T), mcDeviceMallocFinegrained), result, finish);
finish:
  CUDACHECK(mcThreadExchangeStreamCaptureMode(&mode));
  if (*ptr == nullptr) WARN("Failed to CUDA malloc %ld bytes", nelem*sizeof(T));
  INFO(NCCL_ALLOC, "%s:%d Cuda malloc size %ld pointer %p flags %d", filefunc, line, nelem*sizeof(T), *ptr, flags);
  return result;
}
#define mcclCudaMalloc(...) mcclCudaMallocDebug( __FILE__, __LINE__, __VA_ARGS__)

template <typename T>
mcclResult_t mcclCudaCallocDebug(const char *filefunc, int line, T** ptr, size_t nelem, mcStream_t sideStream = nullptr, unsigned int flags = mcDeviceMallocDefault) {
  mcclResult_t result = mcclSuccess;
  mcStreamCaptureMode mode = mcStreamCaptureModeRelaxed;
  *ptr = nullptr;
  CUDACHECK(mcThreadExchangeStreamCaptureMode(&mode));
  // Need a side stream so as not to interfere with graph capture.
  mcStream_t stream = sideStream;
  if (stream == nullptr)
  CUDACHECK(mcStreamCreateWithFlags(&stream, mcStreamNonBlocking));
  CUDACHECKGOTO(mcExtMallocWithFlags((void**)ptr, nelem*sizeof(T), mcDeviceMallocFinegrained), result, finish);
  CUDACHECKGOTO(mcMemsetAsync(*ptr, 0, nelem*sizeof(T), stream), result, finish);
  CUDACHECKGOTO(mcStreamSynchronize(stream), result, finish);
  if (sideStream == nullptr)
    CUDACHECKGOTO(mcStreamDestroy(stream), result, finish);
  int dev;
  CUDACHECK(mcGetDevice(&dev));
  if (dev < MAX_ALLOC_TRACK_NGPU) {
    __atomic_fetch_add(&allocTracker[dev].totalAlloc, 1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&allocTracker[dev].totalAllocSize, nelem*sizeof(T), __ATOMIC_RELAXED);
  }
finish:
  CUDACHECK(mcThreadExchangeStreamCaptureMode(&mode));
  if (*ptr == nullptr) WARN("Failed to CUDA calloc %ld bytes", nelem*sizeof(T));
  INFO(NCCL_ALLOC, "%s:%d Cuda calloc size %ld pointer %p flags %d", filefunc, line, nelem*sizeof(T), *ptr, flags);
  return result;
}
#define mcclCudaCalloc(...) mcclCudaCallocDebug(__FILE__, __LINE__, __VA_ARGS__)

#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__))
template <typename T>
mcclResult_t mcclCudaCallocWriteCoherenceDebug(const char *filefunc, int line, T** ptr, size_t nelem, mcStream_t sideStream = nullptr) {
  mcclResult_t result = mcclSuccess;
  mcStreamCaptureMode mode = mcStreamCaptureModeRelaxed;
  *ptr = nullptr;
  CUDACHECK(mcThreadExchangeStreamCaptureMode(&mode));
  // Need a side stream so as not to interfere with graph capture.
  mcStream_t stream = sideStream;
  if (stream == nullptr)
    CUDACHECK(mcStreamCreateWithFlags(&stream, mcStreamNonBlocking));
  CUDACHECKGOTO(mcExtMallocWithFlags((void**)ptr, nelem*sizeof(T), mcDeviceMallocFinegrained), result, finish);
  CUDACHECKGOTO(mcMemsetAsync(*ptr, 0, nelem*sizeof(T), stream), result, finish);
  CUDACHECKGOTO(mcStreamSynchronize(stream), result, finish);
  if (sideStream == nullptr)
    CUDACHECKGOTO(mcStreamDestroy(stream), result, finish);
  int dev;
  CUDACHECK(mcGetDevice(&dev));
  if (dev < MAX_ALLOC_TRACK_NGPU) {
    __atomic_fetch_add(&allocTracker[dev].totalAlloc, 1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&allocTracker[dev].totalAllocSize, nelem*sizeof(T), __ATOMIC_RELAXED);
  }
finish:
  CUDACHECK(mcThreadExchangeStreamCaptureMode(&mode));
  if (*ptr == nullptr) WARN("Failed to CUDA calloc %ld bytes", nelem*sizeof(T));
  INFO(NCCL_ALLOC, "%s:%d NCCL Device Alloc Size %ld pointer %p", filefunc, line, nelem*sizeof(T), *ptr);
  return result;
}
#define mcclCudaCallocWriteCoherence(...) mcclCudaCallocWriteCoherenceDebug(__FILE__, __LINE__, __VA_ARGS__)
#endif

template <typename T>
mcclResult_t mcclCudaCallocAsyncDebug(const char *filefunc, int line, T** ptr, size_t nelem, mcStream_t stream, unsigned int flags = mcDeviceMallocDefault) {
  mcclResult_t result = mcclSuccess;
  mcStreamCaptureMode mode = mcStreamCaptureModeRelaxed;
  *ptr = nullptr;
  CUDACHECK(mcThreadExchangeStreamCaptureMode(&mode));
  if (mcDeviceMallocFinegrained == flags) {
    CUDACHECKGOTO(mcExtMallocWithFlags((void**)ptr, nelem*sizeof(T), mcDeviceMallocFinegrained), result, finish);
  } else {
    CUDACHECKGOTO(mcMalloc(ptr, nelem*sizeof(T)), result, finish);
    INFO(NCCL_INIT, "malloc %d bytes, address:%p, eleSize:%d", nelem * sizeof(T), *ptr, sizeof(T));
  }
  CUDACHECKGOTO(mcMemsetAsync(*ptr, 0, nelem*sizeof(T), stream), result, finish);
  int dev;
  CUDACHECK(mcGetDevice(&dev));
  if (dev < MAX_ALLOC_TRACK_NGPU) {
    __atomic_fetch_add(&allocTracker[dev].totalAlloc, 1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&allocTracker[dev].totalAllocSize, nelem*sizeof(T), __ATOMIC_RELAXED);
  }
finish:
  CUDACHECK(mcThreadExchangeStreamCaptureMode(&mode));
  if (*ptr == nullptr) WARN("Failed to CUDA calloc async %ld bytes", nelem*sizeof(T));
  INFO(NCCL_ALLOC, "%s:%d Cuda calloc async size %ld pointer %p flags %d", filefunc, line, nelem*sizeof(T), *ptr, flags);
  return result;
}
#define mcclCudaCallocAsync(...) mcclCudaCallocAsyncDebug(__FILE__, __LINE__, __VA_ARGS__)

template <typename T>
mcclResult_t mcclCudaMemcpy(T* dst, T* src, size_t nelem) {
  mcclResult_t result = mcclSuccess;
  mcStreamCaptureMode mode = mcStreamCaptureModeRelaxed;
  CUDACHECK(mcThreadExchangeStreamCaptureMode(&mode));
  // Need a side stream so as not to interfere with graph capture.
  mcStream_t stream;
  CUDACHECKGOTO(mcStreamCreateWithFlags(&stream, mcStreamNonBlocking), result, finish);
  NCCLCHECKGOTO(mcclCudaMemcpyAsync(dst, src, nelem, stream), result, finish);
  CUDACHECKGOTO(mcStreamSynchronize(stream), result, finish);
  CUDACHECKGOTO(mcStreamDestroy(stream), result, finish);
finish:
  CUDACHECK(mcThreadExchangeStreamCaptureMode(&mode));
  return result;
}

template <typename T>
mcclResult_t mcclCudaMemcpyAsync(T* dst, T* src, size_t nelem, mcStream_t stream) {
  mcclResult_t result = mcclSuccess;
  mcStreamCaptureMode mode = mcStreamCaptureModeRelaxed;
  CUDACHECK(mcThreadExchangeStreamCaptureMode(&mode));
  CUDACHECKGOTO(mcMemcpyAsync(dst, src, nelem*sizeof(T), mcMemcpyDefault, stream), result, finish);
finish:
  CUDACHECK(mcThreadExchangeStreamCaptureMode(&mode));
  return result;
}

template <typename T>
mcclResult_t mcclCudaFree(T* ptr) {
  mcclResult_t result = mcclSuccess;
  mcStreamCaptureMode mode = mcStreamCaptureModeRelaxed;
  TRACE(NCCL_ALLOC, "Cuda Free pointer %p", ptr);
  CUDACHECK(mcThreadExchangeStreamCaptureMode(&mode));
  if (mcclCuMemEnable()) {
    NCCLCHECKGOTO(mcclCuMemFree((void *)ptr), result, finish);
  } else {
    CUDACHECKGOTO(mcFree(ptr), result, finish);
  }
finish:
  CUDACHECK(mcThreadExchangeStreamCaptureMode(&mode));
  return result;
}

// Allocate memory to be potentially ibv_reg_mr'd. This needs to be
// allocated on separate pages as those pages will be marked DONTFORK
// and if they are shared, that could cause a crash in a child process
inline mcclResult_t mcclIbMallocDebug(void** ptr, size_t size, const char *filefunc, int line) {
  size_t page_size = sysconf(_SC_PAGESIZE);
  void* p;
  int size_aligned = ROUNDUP(size, page_size);
  int ret = posix_memalign(&p, page_size, size_aligned);
  if (ret != 0) return mcclSystemError;
  memset(p, 0, size);
  *ptr = p;
  INFO(NCCL_ALLOC, "%s:%d Ib Alloc Size %ld pointer %p", filefunc, line, size, *ptr);
  return mcclSuccess;
}
#define mcclIbMalloc(...) mcclIbMallocDebug(__VA_ARGS__, __FILE__, __LINE__)

#endif
