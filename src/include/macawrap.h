/*************************************************************************
 * Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) 2019-2022 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef MXCCL_MACAWRAP_H_
#define MXCCL_MACAWRAP_H_

// #define ENABLE_HIP_TO_MACA_ADAPTOR 1
#include <mxc/mxc.h>

typedef mxc_status_t (*PFN_mxc_init)();
typedef mxc_status_t (*PFN_mxc_system_get_info)(mxc_system_info_t attribute, void* value);
typedef mxc_status_t (*PFN_mxc_status_string)(mxc_status_t status, const char ** status_string);
typedef mxc_status_t (*PFN_mxc_vendor_portable_export_dmabuf)(const void* ptr, size_t size, int* dmabuf, uint64_t* offset);


#define CUPFN(symbol) pfn_##symbol

// Check CUDA PFN driver calls
#define CUCHECK(cmd)                       \
  do                                       \
  {                                        \
    mxc_status_t err = pfn_##cmd;          \
    if (err != MXC_STATUS_SUCCESS)         \
    {                                      \
      const char *errStr;                  \
      pfn_mxc_status_string(err, &errStr); \
      WARN("mxc failure '%s'", errStr);    \
      return mcclUnhandledCudaError;      \
    }                                      \
  } while (false)

#define CUCHECKGOTO(cmd, res, label)       \
  do                                       \
  {                                        \
    mxc_status_t err = pfn_##cmd;          \
    if (err != MXC_STATUS_SUCCESS)         \
    {                                      \
      const char *errStr;                  \
      pfn_mxc_status_string(err, &errStr); \
      WARN("ROCr failure '%s'", errStr);   \
      res = mcclUnhandledCudaError;        \
      goto label;                          \
    }                                      \
  } while (false)

// Report failure but clear error and continue
#define CUCHECKIGNORE(cmd)                                                    \
  do                                                                          \
  {                                                                           \
    mxc_status_t err = pfn_##cmd;                                             \
    if (err != MXC_STATUS_SUCCESS)                                            \
    {                                                                         \
      const char *errStr;                                                     \
      pfn_mxc_status_string(err, &errStr);                                    \
      INFO(MXCCL_ALL, "%s:%d ROCr failure '%s'", __FILE__, __LINE__, errStr); \
    }                                                                         \
  } while (false)

#define CUCHECKTHREAD(cmd, args)                                               \
  do                                                                           \
  {                                                                            \
    mxc_status_t err = pfn_##cmd;                                              \
    if (err != MXC_STATUS_SUCCESS)                                             \
    {                                                                          \
      INFO(MXCCL_INIT, "%s:%d -> %d [Async thread]", __FILE__, __LINE__, err); \
      args->ret = mcclUnhandledCudaError;                                      \
      return args;                                                             \
    }                                                                          \
  } while (0)

#define DECLARE_MACA_PFN_EXTERN(symbol) extern PFN_##symbol pfn_##symbol

DECLARE_MACA_PFN_EXTERN(mxc_vendor_portable_export_dmabuf); // DMA-BUF support

/* mxcompute Driver functions loaded with dlsym() */
DECLARE_MACA_PFN_EXTERN(mxc_init);
DECLARE_MACA_PFN_EXTERN(mxc_system_get_info);
DECLARE_MACA_PFN_EXTERN(mxc_status_string);

mcclResult_t mcclMacaLibraryInit(void);

extern bool mxcclMacaLaunchBlocking; // initialized by mcclMacaLibraryInit()

// Is cuMem API usage enabled
extern int mcclCuMemEnable();

#endif
