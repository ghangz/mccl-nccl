/*************************************************************************
 * Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) 2019-2022 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "mccl.h"
#include "debug.h"
#include "macawrap.h"
#include "param.h"

#include <dlfcn.h>

#define DECLARE_MACA_PFN(symbol) PFN_##symbol pfn_##symbol = nullptr

DECLARE_MACA_PFN(mxc_vendor_portable_export_dmabuf); // DMA-BUF support

/* mxcompute driver functions loaded with dlsym() */
DECLARE_MACA_PFN(mxc_init);
DECLARE_MACA_PFN(mxc_system_get_info);
DECLARE_MACA_PFN(mxc_status_string);

static enum { mxcUninitialized, mxcInitializing, mxcInitialized, mxcError } mxcState = mxcUninitialized;

static void *mxcLib;
static uint16_t version_major, version_minor;
bool mxcclMacaLaunchBlocking = false;

MCCL_PARAM(DmaBufEnable, "DMABUF_ENABLE", 0);

mcclResult_t mcclMacaLibraryInit(void) {
  mxc_status_t res;

  if (mxcState == mxcInitialized)
    return mcclSuccess;
  if (mxcState == mxcError)
    return mcclSystemError;

  if (__sync_bool_compare_and_swap(&mxcState, mxcUninitialized, mxcInitializing) == false) {
    // Another thread raced in front of us. Wait for it to be done.
    while (mxcState == mxcInitializing) sched_yield();
    return (mxcState == mxcInitialized) ? mcclSuccess : mcclSystemError;
  }

  do {
    const char* val = mcclGetEnv("MACA_LAUNCH_BLOCKING");
    mxcclMacaLaunchBlocking = val!=nullptr && val[0]!=0 && !(val[0]=='0' && val[1]==0);
  } while (0);

  /*
   * Load mxcompute driver library
   */
  if (mcclParamDmaBufEnable()) {
    char path[1024];
    char *mcclMacaMxcPath = getenv("MACA_MXC_PATH");
    if (mcclMacaMxcPath == NULL)
      snprintf(path, 1024, "%s", "libmxc-runtime64.so.1");
    else
      snprintf(path, 1024, "%s%s", mcclMacaMxcPath, "libmxc-runtime64.so.1");

    mxcLib = dlopen(path, RTLD_LAZY);
    if (mxcLib == NULL) {
      WARN("Failed to find MACA runtime library in %s (MACA_MXC_PATH=%s)", path, mcclMacaMxcPath);
      goto error;
    }

    /*
    * Load initial mxcomputefunctions
    */

    pfn_mxc_init = (PFN_mxc_init) dlsym(mxcLib, "mxc_init");
    if (pfn_mxc_init == NULL) {
      WARN("Failed to load mx compute missing symbol mxc_init");
      goto error;
    }

    pfn_mxc_system_get_info = (PFN_mxc_system_get_info) dlsym(mxcLib, "mxc_system_get_info");
    if (pfn_mxc_system_get_info == NULL) {
      WARN("Failed to load mxcomputemissing symbol mxc_system_get_info");
      goto error;
    }

    pfn_mxc_status_string = (PFN_mxc_status_string) dlsym(mxcLib, "mxc_status_string");
    if (pfn_mxc_status_string == NULL) {
      WARN("Failed to load mxcomputemissing symbol mxc_status_string");
      goto error;
    }

    bool supported;
    pfn_mxc_vendor_portable_export_dmabuf = (PFN_mxc_vendor_portable_export_dmabuf) dlsym(mxcLib, "mxc_vendor_portable_export_dmabuf");
    if (pfn_mxc_vendor_portable_export_dmabuf == NULL) {
      WARN("Failed to load mxcompute missing symbol mxc_vendor_portable_export_dmabuf");
      goto error;
    }

    /*
    * Required to initialize the mxcompute driver.
    * Multiple calls of mxc_init() will return immediately
    * without making any relevant change
    */
    pfn_mxc_init();
  }

  mxcState = mxcInitialized;
  return mcclSuccess;

error:
  mxcState = mxcError;
  return mcclSystemError;
}

int mcclCuMemEnable() {
  return  0;
}
