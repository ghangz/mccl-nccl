/*************************************************************************
 * Copyright (c) 2015-2019, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) 2019-2021 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "nvmlwrap.h"

mcclResult_t mcclNvmlSymbols(void) {
  return mcclSuccess;
}

mcclResult_t mcclNvmlInit(void) {
  return mcclSuccess;
}

mcclResult_t mcclNvmlShutdown(void) {
  return mcclSuccess;
}

mcclResult_t mcclNvmlDeviceGetHandleByPciBusId(const char* pciBusId, nvmlDevice_t* device) {
  return mcclSystemError;
}

mcclResult_t mcclNvmlDeviceGetIndex(nvmlDevice_t device, unsigned* index) {
  *index  = 0;
  return mcclSuccess;
}

mcclResult_t mcclNvmlDeviceGetPciInfo(nvmlDevice_t device, nvmlPciInfo_t* pci) {
  return mcclSystemError;
}

mcclResult_t mcclNvmlDeviceGetMinorNumber(nvmlDevice_t device, unsigned int* minorNumber) {
  *minorNumber = 0;
  return mcclSuccess;
}

mcclResult_t mcclNvmlDeviceGetNvLinkState(nvmlDevice_t device, unsigned int link, nvmlEnableState_t *isActive) {
  return mcclSystemError;
}

mcclResult_t mcclNvmlDeviceGetNvLinkRemotePciInfo(nvmlDevice_t device, unsigned int link, nvmlPciInfo_t *pci) {
  return mcclSystemError;
}

mcclResult_t mcclNvmlDeviceGetNvLinkCapability(nvmlDevice_t device, unsigned int link,
    nvmlNvLinkCapability_t capability, unsigned int *capResult) {
  return mcclSystemError;
}

mcclResult_t mcclNvmlDeviceGetCudaComputeCapability(nvmlDevice_t device, int* major, int* minor) {
  *major = *minor = 1;
  return mcclSuccess;
}
