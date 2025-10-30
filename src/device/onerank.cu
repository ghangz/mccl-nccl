/*************************************************************************
 * Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) Microsoft Corporation. Licensed under the MIT License.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "alloc.h"
#include "collectives.h"
#include "common_kernel.h"
#include "common.h"
#include <mc_runtime.h>

namespace {
  template<typename RedOp>
  __global__ __launch_bounds__(512, 1)
  void oneRankReduce(void* dst, void* src, size_t nElts, uint64_t redOpArg, bool redOpArgIsPtr) {
    using T = typename RedOp::EltType;
    int tid = threadIdx.x;
    int tn = blockDim.x;
    int bid = blockIdx.x;
    int bn = gridDim.x;

    // each block/channel gets a roughly equal segment of 16 byte packs
    constexpr int EltPerPack = 16/sizeof(T);
    intptr_t i0 = (bid+0)*alignUp(nElts/bn, EltPerPack);
    intptr_t i1 = (bid+1)*alignUp(nElts/bn, EltPerPack);
    i0 = min(i0, nElts);
    i1 = min(i1, nElts);
    src = (T*)src + i0;
    dst = (T*)dst + i0;

    if (redOpArgIsPtr) {
      if (redOpArg%2 != 0) {
        redOpArg = *reinterpret_cast<uint8_t*>(redOpArg);
      } else if (redOpArg%4 != 0) {
        redOpArg = *reinterpret_cast<uint16_t*>(redOpArg);
      } else if (redOpArg%8 != 0) {
        redOpArg = *reinterpret_cast<uint32_t*>(redOpArg);
      } else {
        redOpArg = *reinterpret_cast<uint64_t*>(redOpArg);
      }
    }
    reduceCopy<COLL_UNROLL, RedOp, T, 0,1,1, 0,1,1, /*PreOpSrcs=*/1>
      (tid, tn, redOpArg, &redOpArg, true, 1, &src, 1, &dst, i1-i0);
  }
}

mcclResult_t mcclLaunchOneRank(void* dst, void const* src, size_t nElts, struct mcclDevRedOpFull redOp, mcclDataType_t eltType, mcStream_t stream) {
  size_t eltSize = mcclTypeSize(eltType);
  if (redOp.op != mcclDevPreMulSum) {
    if (dst != src) {
      NCCLCHECK(mcclCudaMemcpyAsync((char*)dst, (char*)src, nElts*eltSize, stream));
    }
    return mcclSuccess;
  }

  void const* kernel;
  switch (eltType) {
  case mcclInt8:     kernel = (void const*)&oneRankReduce<FuncPreMulSum<int8_t>>; break;
  case mcclUint8:    kernel = (void const*)&oneRankReduce<FuncPreMulSum<uint8_t>>; break;
  case mcclInt32:    kernel = (void const*)&oneRankReduce<FuncPreMulSum<int32_t>>; break;
  case mcclUint32:   kernel = (void const*)&oneRankReduce<FuncPreMulSum<uint32_t>>; break;
  case mcclInt64:    kernel = (void const*)&oneRankReduce<FuncPreMulSum<int64_t>>; break;
  case mcclUint64:   kernel = (void const*)&oneRankReduce<FuncPreMulSum<uint64_t>>; break;
  case mcclFloat16:  kernel = (void const*)&oneRankReduce<FuncPreMulSum<half>>; break;
#if defined(MCCL_BFLOAT16)
  case mcclBfloat16: kernel = (void const*)&oneRankReduce<FuncPreMulSum<mxccl_bfloat16>>; break;
#endif
#if defined(MCCL_FLOAT8)
  case mcclFp8E4M3: kernel = (void const*)&oneRankReduce<FuncPreMulSum<mccl_float8>>; break;
  case mcclFp8E5M2: kernel = (void const*)&oneRankReduce<FuncPreMulSum<mccl_bfloat8>>; break;
#endif
  case mcclFloat32:  kernel = (void const*)&oneRankReduce<FuncPreMulSum<float>>; break;
  case mcclFloat64:  kernel = (void const*)&oneRankReduce<FuncPreMulSum<double>>; break;
  default: return mcclInvalidArgument;
  }
  dim3 grid = {0, 1, 1};
  grid.x = std::min(32, (int)divUp(nElts*eltSize, 16<<10));
  dim3 block = {512, 1, 1};
  void* args[5] = {&dst, &src, &nElts, &redOp.scalarArg, &redOp.scalarArgIsPtr};
  CUDACHECK(mcLaunchKernel(kernel, grid, block, args, 0, stream));
  return mcclSuccess;
}
