/*
Copyright (c) 2021-2024 MeatX CO., Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/
#include "maca_smi_wrap.h"
#include "alt_mxsmi.h"
#include "core.h"
#include "utils.h"
#include <mxc/mxc_ext.h>

static int is_wsl2 = -1;

#define MXSMICHECK(cmd)              \
  do                                 \
  {                                  \
    int ret = cmd;                   \
    if (ret != 0)                    \
    {                                \
      WARN("MXSMI failure %d", ret); \
      return mcclInternalError;      \
    }                                \
  } while (false)

MCCL_PARAM(UseMacaSmiLib, "USE_MACA_SMI_LIB", 0); // Opt-in environment variable for enabling using maca_smi_lib instead of internal code

mcclResult_t maca_smi_init() {
  if (__atomic_load_n(&is_wsl2, __ATOMIC_ACQUIRE) == -1)
    __atomic_store_n(&is_wsl2, (access("/dev/dxg", F_OK) == -1) ? 0 : 1, __ATOMIC_RELEASE);
  if (__atomic_load_n(&is_wsl2, __ATOMIC_ACQUIRE)) {
    INFO(NCCL_INIT, "Not using maca_smi_lib due to WSL2 environment detected.");
    return mcclSuccess;
  }

  MXSMICHECK(MXSMI_init());
  INFO(NCCL_INIT, "initialized internal alternative rsmi functionality");
  return mcclSuccess;
}

mcclResult_t maca_smi_getNumDevice(uint32_t* num_devs) {
  if (__atomic_load_n(&is_wsl2, __ATOMIC_ACQUIRE)) {
    CUDACHECK(mcGetDeviceCount((int *)num_devs));
  } else {
    MXSMICHECK(MXSMI_get_num_devices(num_devs));
  }

  return mcclSuccess;
}

mcclResult_t maca_smi_getDevicePciBusIdString(uint32_t deviceIndex, char* busId, size_t len) {
#if 1 // todo: should use else branch
  CUDACHECK(mcDeviceGetPCIBusId(busId, len, deviceIndex));
#else
  uint64_t id;
  if (__atomic_load_n(&is_wsl2, __ATOMIC_ACQUIRE)) {
    CUDACHECK(mcDeviceGetPCIBusId(busId, len, deviceIndex));
  } else {
    /** maca_smi's bus ID format
     *  | Name     | Field   |
     *  ---------- | ------- |
     *  | Domain   | [64:32] |
     *  | Reserved | [31:16] |
     *  | Bus      | [15: 8] |
     *  | Device   | [ 7: 3] |
     *  | Function | [ 2: 0] |
     **/
    {
      MXSMICHECK(MXSMI_dev_pci_id_get(deviceIndex, &id));
    }
    snprintf(busId, len, "%04lx:%02lx:%02lx.%01lx", (id) >> 32, (id & 0xff00) >> 8, (id & 0xf8) >> 3, (id & 0x7));
  }
#endif
  return mcclSuccess;
}


mcclResult_t maca_smi_getDeviceIndexByPciBusId(const char* pciBusId, uint32_t* deviceIndex) {
  if (__atomic_load_n(&is_wsl2, __ATOMIC_ACQUIRE)) {
    CUDACHECK(mcDeviceGetByPCIBusId((int *)deviceIndex, pciBusId));
    return mcclSuccess;
  } else {
    uint32_t i, num_devs = 0;
    int64_t busid;

    busIdToInt64(pciBusId, &busid);
    /** convert to maca_smi's bus ID format
     *  | Name     | Field   |
     *  ---------- | ------- |
     *  | Domain   | [64:32] |
     *  | Reserved | [31:16] |
     *  | Bus      | [15: 8] |
     *  | Device   | [ 7: 3] |
     *  | Function | [ 2: 0] |
     **/
    busid = ((busid&0xffff00000L)<<12)+((busid&0xff000L)>>4)+((busid&0xff0L)>>1)+(busid&0x7L);

    {
      MXSMICHECK(MXSMI_get_num_devices(&num_devs));
    }
    for (i = 0; i < num_devs; i++) {
      uint64_t bdfid;
      {
        MXSMICHECK(MXSMI_dev_pci_id_get(i, &bdfid));
      }

      if (bdfid == busid) break;
    }

    if (i < num_devs) {
      *deviceIndex = i;
      return mcclSuccess;
    }
    else {
      {
        WARN("MXSMI_lib: %s device index not found", pciBusId);
      }
      return mcclInternalError;
    }
  }
}

mcclResult_t maca_smi_getLinkInfo(int srcIndex, int dstIndex, MXSMI_IO_LINK_TYPE* mxsmi_type, int *hops, int *count) {
#if 1 // todo: should use else branch
  *count = 1;
  uint32_t _hops, _link_type;
  CUDACHECK(mcExtGetLinkTypeAndHopCount(srcIndex, dstIndex, &_link_type, &_hops));
  switch (_link_type)
  {
  case MXC_VENDOR_LINK_INFO_TYPE_PCIE:
    *mxsmi_type = MXSMI_IOLINK_TYPE_PCIEXPRESS;
    break;
  case MXC_VENDOR_LINK_INFO_TYPE_METALINK:
    *mxsmi_type = MXSMI_IOLINK_TYPE_METAXLINK;
    break;
  default:
    *mxsmi_type = MXSMI_IOLINK_TYPE_PCIEXPRESS;
    break;
  }

  *hops = (int)_hops;
#else
  if (__atomic_load_n(&is_wsl2, __ATOMIC_ACQUIRE)) {
    *mxsmi_type = MXSMI_IOLINK_TYPE_PCIEXPRESS;
    *hops = 1;
    *count = 1;
  } else {
    *hops = 2;
    *count = 1;
    {
      MXSMI_linkInfo tinfo;
      MXSMICHECK(MXSMI_topo_get_link_info(srcIndex, dstIndex, &tinfo));

      *mxsmi_type  = (MXSMI_IO_LINK_TYPE) tinfo.type;
      if (*mxsmi_type == MXSMI_IOLINK_TYPE_METAXLINK && tinfo.weight == 15) {
        *hops = 1;
        if (tinfo.max_bandwidth && tinfo.min_bandwidth) {
          *count = tinfo.max_bandwidth/tinfo.min_bandwidth;
        }
      }
    }
  }
#endif

  return mcclSuccess;
}
