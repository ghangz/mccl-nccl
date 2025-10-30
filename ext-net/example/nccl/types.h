/*
 * Copyright (c) 2017-2022, NVIDIA CORPORATION. All rights reserved.
 */

#ifndef NCCL_ERR_H_
#define NCCL_ERR_H_

/* Data types */
typedef enum { mcclInt8       = 0, mcclChar       = 0,
               mcclUint8      = 1,
               mcclInt32      = 2, mcclInt        = 2,
               mcclUint32     = 3,
               mcclInt64      = 4,
               mcclUint64     = 5,
               mcclFloat16    = 6, mcclHalf       = 6,
               mcclFloat32    = 7, mcclFloat      = 7,
               mcclFloat64    = 8, mcclDouble     = 8,
               mcclBfloat16   = 9,
               mcclFp8E4M3    = 10,
               mcclFp8E5M2    = 11,
} mcclDataType_t;

#endif
