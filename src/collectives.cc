/*************************************************************************
 * Copyright (c) 2015-2023, NVIDIA CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "argcheck.h" // Need some checks here since we access comm
#include "collectives.h"
#include "enqueue.h"
#include "graph/topo.h"
#include "mccl.h"

NCCL_API(mcclResult_t, mcclAllGather, const void* sendbuff, void* recvbuff, size_t sendcount,
    mcclDataType_t datatype, mcclComm_t comm, mcStream_t stream);
mcclResult_t mcclAllGather(const void* sendbuff, void* recvbuff, size_t sendcount,
    mcclDataType_t datatype, mcclComm_t comm, mcStream_t stream) {
  // Just pass the size of one message and not the total bytes sent/received.
  constexpr nvtxPayloadSchemaEntry_t AllGatherSchema[] = {
    {0, NVTX_PAYLOAD_ENTRY_TYPE_SIZE, "Message size [bytes]"}
  };
  size_t msgsize = sendcount * mcclTypeSize(datatype);
  NVTX3_FUNC_WITH_PARAMS(AllGather, AllGatherSchema, msgsize)

  struct mcclInfo info = { mcclFuncAllGather, "AllGather",
    sendbuff, recvbuff, sendcount, datatype, mcclSum, 0, comm, stream, /* Args */
    ALLGATHER_CHUNKSTEPS, ALLGATHER_SLICESTEPS };
  return mcclEnqueueCheck(&info);
}

NCCL_API(mcclResult_t, mcclAllReduce, const void* sendbuff, void* recvbuff, size_t count,
    mcclDataType_t datatype, mcclRedOp_t op, mcclComm* comm, mcStream_t stream);
mcclResult_t mcclAllReduce(const void* sendbuff, void* recvbuff, size_t count,
    mcclDataType_t datatype, mcclRedOp_t op, mcclComm* comm, mcStream_t stream) {
  struct NvtxParamsAllReduce {
    size_t bytes;
    mcclRedOp_t op;
  };
  // Just pass the size of one message and not the total bytes sent/received.
  static constexpr nvtxPayloadSchemaEntry_t AllReduceSchema[] = {
    {0, NVTX_PAYLOAD_ENTRY_TYPE_SIZE, "Message size [bytes]"},
    {0, NVTX_PAYLOAD_ENTRY_NCCL_REDOP, "Reduction operation", nullptr, 0,
      offsetof(NvtxParamsAllReduce, op)}
  };
  NvtxParamsAllReduce payload{count * mcclTypeSize(datatype), op};
  NVTX3_FUNC_WITH_PARAMS(AllReduce, AllReduceSchema, payload)

  struct mcclInfo info = { mcclFuncAllReduce, "AllReduce",
    sendbuff, recvbuff, count, datatype, op, 0, comm, stream, /* Args */
    ALLREDUCE_CHUNKSTEPS, ALLREDUCE_SLICESTEPS };
  return mcclEnqueueCheck(&info);
}

NCCL_API(mcclResult_t, mcclAllToAll, const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype,
  mcclComm_t comm, mcStream_t stream);
mcclResult_t mcclAllToAll(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype,
  mcclComm_t comm, mcStream_t stream) {
  // Just pass the size of one message and not the total bytes sent/received.
  constexpr nvtxPayloadSchemaEntry_t AllToAllSchema[] = {
    {0, NVTX_PAYLOAD_ENTRY_TYPE_SIZE, "Message size [bytes]"}
  };
  size_t msgsize = count * mcclTypeSize(datatype);
  NVTX3_FUNC_WITH_PARAMS(AllToAll, AllToAllSchema, msgsize)

  size_t rankOffset = count * mcclTypeSize(datatype);
  size_t rankAlign = rankOffset & ((~rankOffset) + 1);
  // Determine Pivot A2A support now that we know number of channels
  if (comm->topo->pivotA2AEnabled && comm->nChannels >= comm->topo->pivotA2ANumBiRings * 2 &&
      rankOffset >= 744 * 1024 && rankAlign != 4) {
    struct mcclInfo info = { mcclFuncAllToAllPivot, "AllToAllPivot",
      sendbuff, recvbuff, count, datatype, mcclSum, 0, comm, stream, /* Args */
      ALLTOALL_PIVOT_CHUNKSTEPS, ALLTOALL_PIVOT_SLICESTEPS };
    return mcclEnqueueCheck(&info);
  } else {
    int nRanks;
    NCCLCHECK(mcclCommCount(comm, &nRanks));
    if (count == 0) return mcclSuccess;
    NCCLCHECK(mcclGroupStart());
    for (int r=0; r<nRanks; r++) {
      NCCLCHECK(mcclSend(((char*)sendbuff)+r*rankOffset, count, datatype, r, comm, stream));
      NCCLCHECK(mcclRecv(((char*)recvbuff)+r*rankOffset, count, datatype, r, comm, stream));
    }
    NCCLCHECK(mcclGroupEnd());
    return mcclSuccess;
  }
}

NCCL_API(mcclResult_t, mcclAllToAllv, const void *sendbuff, const size_t sendcounts[], const size_t sdispls[],
    void *recvbuff, const size_t recvcounts[], const size_t rdispls[],
    mcclDataType_t datatype, mcclComm_t comm, mcStream_t stream);
mcclResult_t mcclAllToAllv(const void *sendbuff, const size_t sendcounts[], const size_t sdispls[],
    void *recvbuff, const size_t recvcounts[], const size_t rdispls[],
    mcclDataType_t datatype, mcclComm_t comm, mcStream_t stream) {
  struct NvtxParamsAllToAllv {
    size_t sendbytes;
    size_t recvbytes;
  };
  // Just pass the size of one send/recv messages and not the total bytes sent/received.
  constexpr nvtxPayloadSchemaEntry_t AllToAllvSchema[] = {
    {0, NVTX_PAYLOAD_ENTRY_TYPE_SIZE, "Message size [bytes] (Send)"},
    {0, NVTX_PAYLOAD_ENTRY_TYPE_SIZE, "Message size [bytes] (Recv)"}
  };
  NvtxParamsAllToAllv payload{sendcounts[comm->rank] * mcclTypeSize(datatype), recvcounts[comm->rank] * mcclTypeSize(datatype)};
  NVTX3_FUNC_WITH_PARAMS(AllToAllv, AllToAllvSchema, payload)

  int nRanks;
  NCCLCHECK(mcclCommCount(comm, &nRanks));
  NCCLCHECK(mcclGroupStart());
  for (int r=0; r<nRanks; r++) {
    if (sendcounts[r]) NCCLCHECK(mcclSend(
        ((char*)sendbuff) + sdispls[r]*mcclTypeSize(datatype),
        sendcounts[r],
        datatype,
        r,
        comm,
        stream));
    if (recvcounts[r]) NCCLCHECK(mcclRecv(
        ((char*)recvbuff) + rdispls[r]*mcclTypeSize(datatype),
        recvcounts[r],
        datatype,
        r,
        comm,
        stream));
  }
  NCCLCHECK(mcclGroupEnd());
  return mcclSuccess;
}

NCCL_API(mcclResult_t, mcclBroadcast, const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype, int root,
    mcclComm_t comm, mcStream_t stream);
mcclResult_t mcclBroadcast(const void* sendbuff, void* recvbuff, size_t count, mcclDataType_t datatype, int root,
    mcclComm_t comm, mcStream_t stream) {
  struct NvtxParamsBroadcast {
    size_t bytes;
    int root;
  };
  constexpr nvtxPayloadSchemaEntry_t BroadcastSchema[] = {
    {0, NVTX_PAYLOAD_ENTRY_TYPE_SIZE, "Bytes"},
    {0, NVTX_PAYLOAD_ENTRY_TYPE_INT, "Root", nullptr, 0, offsetof(NvtxParamsBroadcast, root)}
  };
  NvtxParamsBroadcast payload{count * mcclTypeSize(datatype), root};
  NVTX3_FUNC_WITH_PARAMS(Broadcast, BroadcastSchema, payload)

  struct mcclInfo info = { mcclFuncBroadcast, "Broadcast",
    sendbuff, recvbuff, count, datatype, mcclSum, root, comm, stream, /* Args */
    BROADCAST_CHUNKSTEPS, BROADCAST_SLICESTEPS };
  return mcclEnqueueCheck(&info);
}
/* Deprecated original "in place" function, similar to MPI */
NCCL_API(mcclResult_t, mcclBcast, void* buff, size_t count, mcclDataType_t datatype, int root,
    mcclComm_t comm, mcStream_t stream);
mcclResult_t mcclBcast(void* buff, size_t count, mcclDataType_t datatype, int root,
    mcclComm_t comm, mcStream_t stream) {
  return mcclBroadcast(buff, buff, count, datatype, root, comm, stream);
}

NCCL_API(mcclResult_t, mcclGather, const void* sendbuff, void* recvbuff, size_t sendcount,
    mcclDataType_t datatype, int root, mcclComm_t comm, mcStream_t stream);
mcclResult_t mcclGather(const void* sendbuff, void* recvbuff, size_t sendcount,
    mcclDataType_t datatype, int root, mcclComm_t comm, mcStream_t stream) {
    struct NvtxParamsGather {
      size_t bytes;
      int root;
    };
    constexpr nvtxPayloadSchemaEntry_t GatherSchema[] = {
      {0, NVTX_PAYLOAD_ENTRY_TYPE_SIZE, "Bytes"},
      {0, NVTX_PAYLOAD_ENTRY_TYPE_INT, "Root", nullptr, 0, offsetof(NvtxParamsGather, root)}
    };
    NvtxParamsGather payload{sendcount * mcclTypeSize(datatype), root};
    NVTX3_FUNC_WITH_PARAMS(Gather, GatherSchema, payload)

    int nRanks;
    NCCLCHECK(mcclCommCount(comm, &nRanks));
    size_t rankOffset = sendcount * mcclTypeSize(datatype);
    if (sendcount == 0) return mcclSuccess;
    int rank;
    NCCLCHECK(mcclCommUserRank(comm, &rank));
    NCCLCHECK(mcclGroupStart());
    if (rank == root) {
      for (int r=0; r<nRanks; r++)
        NCCLCHECK(mcclRecv(((char*)recvbuff)+r*rankOffset, sendcount, datatype, r, comm, stream));
    }
    NCCLCHECK(mcclSend(sendbuff, sendcount, datatype, root, comm, stream));
    NCCLCHECK(mcclGroupEnd());
    return mcclSuccess;
}

NCCL_API(mcclResult_t, mcclReduce, const void* sendbuff, void* recvbuff, size_t count,
    mcclDataType_t datatype, mcclRedOp_t op, int root, mcclComm_t comm, mcStream_t stream);
mcclResult_t mcclReduce(const void* sendbuff, void* recvbuff, size_t count,
    mcclDataType_t datatype, mcclRedOp_t op, int root, mcclComm_t comm, mcStream_t stream) {
  struct NvtxParamsReduce {
    size_t bytes;
    int root;
    mcclRedOp_t op;
  };
  constexpr nvtxPayloadSchemaEntry_t ReduceSchema[] = {
    {0, NVTX_PAYLOAD_ENTRY_TYPE_SIZE, "Message size [bytes]"},
    {0, NVTX_PAYLOAD_ENTRY_TYPE_INT, "Root", nullptr, 0, offsetof(NvtxParamsReduce, root)},
    {0, NVTX_PAYLOAD_ENTRY_NCCL_REDOP, "Reduction operation", nullptr, 0,
      offsetof(NvtxParamsReduce, op)}
  };
  NvtxParamsReduce payload{count * mcclTypeSize(datatype), root, op};
  NVTX3_FUNC_WITH_PARAMS(Reduce, ReduceSchema, payload)

  struct mcclInfo info = { mcclFuncReduce, "Reduce",
    sendbuff, recvbuff, count, datatype, op, root, comm, stream, /* Args */
    REDUCE_CHUNKSTEPS, REDUCE_SLICESTEPS };
  return mcclEnqueueCheck(&info);
}

NCCL_API(mcclResult_t, mcclReduceScatter, const void* sendbuff, void* recvbuff, size_t recvcount,
    mcclDataType_t datatype, mcclRedOp_t op, mcclComm* comm, mcStream_t stream);
mcclResult_t mcclReduceScatter(const void* sendbuff, void* recvbuff, size_t recvcount,
    mcclDataType_t datatype, mcclRedOp_t op, mcclComm* comm, mcStream_t stream) {
  struct NvtxParamsReduceScatter {
    size_t bytes;
    mcclRedOp_t op;
  };
  constexpr nvtxPayloadSchemaEntry_t ReduceScatterSchema[] = {
    {0, NVTX_PAYLOAD_ENTRY_TYPE_SIZE, "Message size [bytes]"},
    {0, NVTX_PAYLOAD_ENTRY_NCCL_REDOP, "Reduction operation", nullptr, 0,
      offsetof(NvtxParamsReduceScatter, op)}
  };
  NvtxParamsReduceScatter payload{recvcount * mcclTypeSize(datatype), op};
  NVTX3_FUNC_WITH_PARAMS(ReduceScatter, ReduceScatterSchema, payload)

  struct mcclInfo info = { mcclFuncReduceScatter, "ReduceScatter",
    sendbuff, recvbuff, recvcount, datatype, op, 0, comm, stream, /* Args */
    REDUCESCATTER_CHUNKSTEPS, REDUCESCATTER_SLICESTEPS };
  return mcclEnqueueCheck(&info);
}

NCCL_API(mcclResult_t, mcclScatter, const void* sendbuff, void* recvbuff, size_t recvcount, mcclDataType_t datatype, int root,
    mcclComm_t comm, mcStream_t stream);
mcclResult_t mcclScatter(const void* sendbuff, void* recvbuff, size_t recvcount, mcclDataType_t datatype, int root,
    mcclComm_t comm, mcStream_t stream) {
    struct NvtxParamsScatter {
      size_t bytes;
      int root;
    };
    constexpr nvtxPayloadSchemaEntry_t ScatterSchema[] = {
      {0, NVTX_PAYLOAD_ENTRY_TYPE_SIZE, "Bytes"},
      {0, NVTX_PAYLOAD_ENTRY_TYPE_INT, "Root", nullptr, 0, offsetof(NvtxParamsScatter, root)}
    };
    NvtxParamsScatter payload{recvcount * mcclTypeSize(datatype), root};
    NVTX3_FUNC_WITH_PARAMS(Scatter, ScatterSchema, payload)

    int nRanks;
    NCCLCHECK(mcclCommCount(comm, &nRanks));
    size_t rankOffset = recvcount * mcclTypeSize(datatype);
    if (recvcount == 0) return mcclSuccess;
    int rank;
    NCCLCHECK(mcclCommUserRank(comm, &rank));
    NCCLCHECK(mcclGroupStart());
    if (rank == root) {
      for (int r=0; r<nRanks; r++)
        NCCLCHECK(mcclSend(((char*)sendbuff)+r*rankOffset, recvcount, datatype, r, comm, stream));
    }
    NCCLCHECK(mcclRecv(recvbuff, recvcount, datatype, root, comm, stream));
    NCCLCHECK(mcclGroupEnd());
    return mcclSuccess;
}

struct NvtxParamsSendRecv {
    size_t bytes;
    int peer;
};
constexpr const nvtxPayloadSchemaEntry_t SendRecvSchema[] = {
    {0, NVTX_PAYLOAD_ENTRY_TYPE_SIZE, "Bytes"},
    {0, NVTX_PAYLOAD_ENTRY_TYPE_INT, "Peer rank", nullptr, 0, offsetof(NvtxParamsSendRecv, peer)}
};

NCCL_API(mcclResult_t, mcclSend, const void* sendbuff, size_t count, mcclDataType_t datatype, int peer,
    mcclComm_t comm, mcStream_t stream);
mcclResult_t mcclSend(const void* sendbuff, size_t count, mcclDataType_t datatype, int peer,
    mcclComm_t comm, mcStream_t stream) {
  NvtxParamsSendRecv payload{count * mcclTypeSize(datatype), peer};
  NVTX3_FUNC_WITH_PARAMS(Send, SendRecvSchema, payload)

  struct mcclInfo info = { mcclFuncSend, "Send",
    NULL, (void*)sendbuff, count, datatype, mcclSum, peer, comm, stream, /* Args */
    1, 1 };
  mcclResult_t ret;
  NCCLCHECK(mcclGroupStart());
  ret = mcclEnqueueCheck(&info);
  NCCLCHECK(mcclGroupEnd());
  return ret;
}

NCCL_API(mcclResult_t, mcclRecv, void* recvbuff, size_t count, mcclDataType_t datatype, int peer,
    mcclComm_t comm, mcStream_t stream);
mcclResult_t mcclRecv(void* recvbuff, size_t count, mcclDataType_t datatype, int peer,
    mcclComm_t comm, mcStream_t stream) {
  NvtxParamsSendRecv payload{count * mcclTypeSize(datatype), peer};
  NVTX3_FUNC_WITH_PARAMS(Recv, SendRecvSchema, payload)

  struct mcclInfo info = { mcclFuncRecv, "Recv",
    NULL, recvbuff, count, datatype, mcclSum, peer, comm, stream, /* Args */
    1, 1 };
  mcclResult_t ret;
  NCCLCHECK(mcclGroupStart());
  ret = mcclEnqueueCheck(&info);
  NCCLCHECK(mcclGroupEnd());
  return ret;
}
