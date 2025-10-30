/*
Copyright (c) 2021-2022 MetaX CO., Inc. All rights reserved.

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

#ifndef MACA_SMI_WRAP_H_
#define MACA_SMI_WRAP_H_

// #include "maca_smi/maca_smi.h"
#include "mccl.h"
#include "alt_mxsmi.h"

mcclResult_t maca_smi_init();
mcclResult_t maca_smi_getNumDevice(uint32_t* num_devs);
mcclResult_t maca_smi_getDevicePciBusIdString(uint32_t deviceIndex, char* pciBusId, size_t len);
mcclResult_t maca_smi_getDeviceIndexByPciBusId(const char* pciBusId, uint32_t* deviceIndex);
mcclResult_t maca_smi_getLinkInfo(int srcDev, int dstDev, MXSMI_IO_LINK_TYPE* rsmi_type, int *hops, int *count);

#endif