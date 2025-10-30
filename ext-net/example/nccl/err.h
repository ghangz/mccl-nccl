/*
 * Copyright (c) 2017-2022, NVIDIA CORPORATION. All rights reserved.
 */

#ifndef NCCL_ERR_H_
#define NCCL_ERR_H_

/* Error type for plugins */
typedef enum { mcclSuccess                 =  0,
               mcclUnhandledCudaError      =  1,
               mcclSystemError             =  2,
               mcclInternalError           =  3,
               mcclInvalidArgument         =  4,
               mcclRemoteError             =  6 } mcclResult_t;

#endif
