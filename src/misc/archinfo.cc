/*
Copyright (c) 2023 Advanced Micro Devices, Inc. All rights reserved.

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

#include "archinfo.h"
#include "checks.h"
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api.h>

void MxArchNameFormat(char* mxArchName, char* out) {
  // this function parses the char array from the device properties into something easier to handle.
  // as the mxArchName attribute looks something like: "gfx900:xnack+:blah-:etc-"
  char *mxArchNameToken = strtok(mxArchName, ":");
  strcpy(out, mxArchNameToken);
}

void convertMxArchToMxArchName(const char* mxArch, const char** mxArchName) {
  // mxArch is deprecated and we should instead use mxArchName; however, some data files still have
  // the older mxArch value.  There's only a handful of architectures that were coded prior to deprecation,
  // so we handle those cases here.
  *mxArchName = "mxc500";
}

int GetMxArchName(int deviceId, char* out) {
  // this is a generic call in to get a consistent mxArchName
  mcDeviceProp_t devProp;
  CUDACHECK(mcGetDeviceProperties(&devProp, deviceId));
  MxArchNameFormat(devProp.mxArchName, out);
  return 0;
}

double GetDeviceWallClockRateInKhz(int deviceId) {
  char mxArch[256];
  GetMxArchName(deviceId, mxArch);
  if (strncmp("gfx94", mxArch, 5) == 0)
    return 1.0E5;
  else
    return 2.5E4;
}

bool IsArchMatch(char const* arch, char const* target) {
  // helper function to reduce clutter in code elsewhere.  Returns true on match.
  return (strncmp(arch, target, strlen(target)) == 0);
}
