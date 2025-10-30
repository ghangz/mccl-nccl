#include "mcr/mc_runtime.h"
#include "mccl.h"
#include "checks.h"
#include "cstring"
extern "C" {

#define __hidden __attribute__((visibility("hidden")))

#define __public __attribute__((visibility("public")))

#define CONTEXT_TO_COMM(context) (reinterpret_cast<mcclComm_t>(context))

#define PLUGIN_NAME "NCCL2051"

typedef struct
{
    // Name of the ccl
    char *name;

    int (*get_plugin_name)(char*);
    int (*get_plugin_version)(void);
    mcclResult_t (*get_unique_id)(mcclUniqueId *id);
    mcclResult_t (*group_start)();
    mcclResult_t (*group_end)();
    mcclResult_t (*init_rank)(void* *newcomm, int nranks, mcclUniqueId commId, int myrank);
    mcclResult_t (*init_rank_config)(void **newcomm, int nranks, mcclUniqueId commId, int myrank, mcclConfig_t *config);
    mcclResult_t (*init_rank_multi)(void **newcomm, int nranks, mcclUniqueId commId, int myrank, int virtualId);
    mcclResult_t (*init_all)(void **comms, int ndev, const int* devlist);
    mcclResult_t (*all_reduce)(const void *sendbuff, void *recvbuff, size_t count,
                                       mcclDataType_t datatype, mcclRedOp_t op, void* comm, mcStream_t stream);
    mcclResult_t (*all_gather)(const void *sendbuff, void *recvbuff, size_t count,
                                       mcclDataType_t datatype, void* comm, mcStream_t stream);
    mcclResult_t (*reduce_scatter)(const void *sendbuff, void *recvbuff, size_t recvcount,
                                   mcclDataType_t datatype, mcclRedOp_t op, void *comm, mcStream_t stream);
    mcclResult_t (*broadcast)(const void *sendbuff, void *recvbuff, size_t count,
                              mcclDataType_t datatype, int root, void *comm, mcStream_t stream);
    mcclResult_t (*reduce)(const void* sendbuff, void* recvbuff, size_t count,
                                mcclDataType_t datatype, mcclRedOp_t op, int root, void* comm, mcStream_t stream);
    mcclResult_t (*send)(const void *sendbuff, size_t count, mcclDataType_t datatype, int peer,
                                 void* comm, mcStream_t stream);
    mcclResult_t (*recv)(void *recvbuff, size_t count, mcclDataType_t datatype, int peer,
                                 void* comm, mcStream_t stream);
    mcclResult_t (*comm_count)(void* context, int* val);
    mcclResult_t (*get_device)(void* context, int* val);
    mcclResult_t (*user_rank)(void* context, int* val);

    mcclResult_t (*abort)(void* context);
    mcclResult_t (*destroy)(void* context);
    mcclResult_t (*finish)(void* context);
    bool (*is_all_metax)(void* context);

} mcclHeterogeneousCommunication_v1_t;

typedef mcclHeterogeneousCommunication_v1_t mcclHC_t;

__hidden int mccl_get_plugin_version(void);
__hidden mcclResult_t mccl_get_unique_id(mcclUniqueId *id);
__hidden mcclResult_t mccl_group_start();
__hidden mcclResult_t mccl_group_end();
__hidden mcclResult_t mccl_init_rank(void **newcomm, int nranks, mcclUniqueId commId, int myrank);
__hidden mcclResult_t mccl_init_rank_config(void **newcomm, int nranks, mcclUniqueId commId, int myrank, mcclConfig_t *config);
__hidden mcclResult_t mccl_init_rank_multi(void **newcomm, int nranks, mcclUniqueId commId, int myrank, int virtualId);
__hidden mcclResult_t mccl_commInitAll(void **comms, int ndev, const int* devlist);
__hidden mcclResult_t mccl_all_reduce(const void *sendbuff, void *recvbuff, size_t count,
                              mcclDataType_t datatype, mcclRedOp_t op, void* comm, mcStream_t stream);
__hidden mcclResult_t mccl_all_gather(const void *sendbuff, void *recvbuff, size_t count,
                              mcclDataType_t datatype, void* comm, mcStream_t stream);
__hidden mcclResult_t mccl_reduce_scatter(const void *sendbuff, void *recvbuff, size_t count,
                                       mcclDataType_t datatype, mcclRedOp_t op, void* comm, mcStream_t stream);
__hidden mcclResult_t mccl_broadcast(const void *sendbuff, void *recvbuff, size_t count,
                                       mcclDataType_t datatype, int root, void* comm, mcStream_t stream);
__hidden mcclResult_t mccl_reduce(const void* sendbuff, void* recvbuff, size_t count,
                                mcclDataType_t datatype, mcclRedOp_t op, int root, void* comm, mcStream_t stream);
__hidden mcclResult_t mccl_send(const void *sendbuff, size_t count, mcclDataType_t datatype, int peer,
                        void *comm, mcStream_t stream);
__hidden mcclResult_t mccl_recv(void *recvbuff, size_t count, mcclDataType_t datatype, int peer,
                        void *comm, mcStream_t stream);
__hidden mcclResult_t mccl_comm_count(void* context, int* val);
__hidden mcclResult_t mccl_get_device(void* context, int* val);
__hidden mcclResult_t mccl_user_rank(void* context, int* val);
__hidden mcclResult_t mccl_abort(void* context);
__hidden mcclResult_t mccl_destroy(void* context);
__hidden mcclResult_t mccl_finish(void* context);
__hidden bool mccl_is_all_metax(void* context);

extern __public mcclHeterogeneousCommunication_v1_t mccl_HC_NVIDIA_V1 = {
    .name = PLUGIN_NAME,
    .get_plugin_version = mccl_get_plugin_version,
    .get_unique_id = mccl_get_unique_id,
    .group_start = mccl_group_start,
    .group_end = mccl_group_end,
    .init_rank = mccl_init_rank,
    .init_rank_config = mccl_init_rank_config,
    .init_rank_multi = mccl_init_rank_multi,
    .init_all = mccl_commInitAll,
    .all_reduce = mccl_all_reduce,
    .all_gather = mccl_all_gather,
    .reduce_scatter = mccl_reduce_scatter,
    .broadcast = mccl_broadcast,
    .reduce = mccl_reduce,
    .send = mccl_send,
    .recv = mccl_recv,
    .abort = mccl_abort,
    .destroy = mccl_destroy,
    .comm_count = mccl_comm_count,
    .get_device = mccl_get_device,
    .user_rank = mccl_user_rank,
    .finish = mccl_finish,
    .is_all_metax = mccl_is_all_metax};

int mccl_get_plugin_version(void)
{
    return 0;
}
mcclResult_t mccl_get_unique_id(mcclUniqueId *id)
{
    mcclGetUniqueId(reinterpret_cast<mcclUniqueId*>(id));
    return mcclSuccess;
}
__hidden mcclResult_t mccl_group_start() {
    mcclGroupStart();
    return mcclSuccess;
}
__hidden mcclResult_t mccl_group_end() {
    mcclGroupEnd();
    return mcclSuccess;
}

mcclResult_t mccl_init_rank(void **newcomm, int nranks, mcclUniqueId commId, int myrank)
{
    mcclUniqueId id;
    memcpy(&id, &commId, sizeof(mcclUniqueId));
    mcclCommInitRank(reinterpret_cast<mcclComm_t*>(newcomm), nranks, id, myrank);
    return mcclSuccess;
}
mcclResult_t mccl_init_rank_config(void **newcomm, int nranks, mcclUniqueId commId, int myrank, mcclConfig_t *config)
{
    mcclUniqueId id;
    memcpy(&id, &commId, sizeof(mcclUniqueId));
    mcclCommInitRankConfig(reinterpret_cast<mcclComm_t*>(newcomm), nranks, id, myrank, reinterpret_cast<mcclConfig_t*>(config));
    return mcclSuccess;
}

mcclResult_t mccl_init_rank_multi(void **newcomm, int nranks, mcclUniqueId commId, int myrank, int virtualId)
{
    return mcclSuccess;
}

mcclResult_t mccl_commInitAll(void **comms, int ndev, const int* devlist)
{
    mcclCommInitAll(reinterpret_cast<mcclComm_t*>(comms), ndev, devlist);
    return mcclSuccess;
}
mcclResult_t mccl_all_reduce(const void *sendbuff, void *recvbuff, size_t count,
                              mcclDataType_t datatype, mcclRedOp_t op, void* context, mcStream_t stream)
{
    mcclRedOp_t real_op;
    mcclDataType_t real_type;
    real_op = static_cast<mcclRedOp_t>(static_cast<int>(op));
    real_type = static_cast<mcclDataType_t>(static_cast<int>(datatype));

    mcclAllReduce(sendbuff, recvbuff, count, real_type, real_op, CONTEXT_TO_COMM(context), stream);
    return mcclSuccess;
}
mcclResult_t mccl_all_gather(const void *sendbuff, void *recvbuff, size_t count,
                              mcclDataType_t datatype, void* context, mcStream_t stream)
{
    mcclDataType_t real_type;
    real_type = static_cast<mcclDataType_t>(static_cast<int>(datatype));

    mcclAllGather(sendbuff, recvbuff, count, real_type, CONTEXT_TO_COMM(context), stream);
    return mcclSuccess;
}

__hidden mcclResult_t mccl_reduce_scatter(const void *sendbuff, void *recvbuff, size_t count,
                                       mcclDataType_t datatype, mcclRedOp_t op, void* context, mcStream_t stream)
{
    mcclRedOp_t real_op;
    mcclDataType_t real_type;
    real_op = static_cast<mcclRedOp_t>(static_cast<int>(op));
    real_type = static_cast<mcclDataType_t>(static_cast<int>(datatype));

    mcclReduceScatter(sendbuff, recvbuff, count, real_type, real_op, CONTEXT_TO_COMM(context), stream);
    return mcclSuccess;
}

mcclResult_t mccl_broadcast(const void *sendbuff, void *recvbuff, size_t count,
                             mcclDataType_t datatype, int root, void *context, mcStream_t stream)
{
    mcclDataType_t real_type;
    real_type = static_cast<mcclDataType_t>(static_cast<int>(datatype));

    mcclBroadcast(sendbuff, recvbuff, count, real_type, root, CONTEXT_TO_COMM(context), stream);
    return mcclSuccess;
}
mcclResult_t mccl_reduce(const void* sendbuff, void* recvbuff, size_t count,
                        mcclDataType_t datatype, mcclRedOp_t op, int root, void* context, mcStream_t stream)
{
    mcclRedOp_t real_op;
    mcclDataType_t real_type;
    real_op = static_cast<mcclRedOp_t>(static_cast<int>(op));
    real_type = static_cast<mcclDataType_t>(static_cast<int>(datatype));

    mcclReduce(sendbuff, recvbuff, count, real_type, real_op, root, CONTEXT_TO_COMM(context), stream);
    return mcclSuccess;
}

mcclResult_t mccl_send(const void *sendbuff, size_t count, mcclDataType_t datatype, int peer,
                        void *context, mcStream_t stream)
{
    mcclDataType_t real_type;
    real_type = static_cast<mcclDataType_t>(static_cast<int>(datatype));
    mcclSend(sendbuff, count ,real_type, peer, CONTEXT_TO_COMM(context), stream);
    return mcclSuccess;
}
mcclResult_t mccl_recv(void *recvbuff, size_t count, mcclDataType_t datatype, int peer,
                        void *context, mcStream_t stream)
{
    mcclDataType_t real_type;
    real_type = static_cast<mcclDataType_t>(static_cast<int>(datatype));
    mcclRecv(recvbuff, count ,real_type, peer, CONTEXT_TO_COMM(context), stream);
    return mcclSuccess;
}
mcclResult_t mccl_comm_count(void* context, int* val) {
    mcclCommCount(CONTEXT_TO_COMM(context), val);
    return mcclSuccess;
}

mcclResult_t mccl_get_device(void* context, int* val) {
    mcclCommMcDevice(CONTEXT_TO_COMM(context), val);
    return mcclSuccess;
}

mcclResult_t mccl_user_rank(void* context, int* val) {
    mcclCommUserRank(CONTEXT_TO_COMM(context), val);
    return mcclSuccess;
}
mcclResult_t mccl_abort(void* context)
{
    mcclCommAbort(CONTEXT_TO_COMM(context));
    return mcclSuccess;
}

mcclResult_t mccl_destroy(void* context)
{
    mcclCommDestroy(CONTEXT_TO_COMM(context));
    return mcclSuccess;
}

mcclResult_t mccl_finish(void* context)
{
    mcclFinish(CONTEXT_TO_COMM(context));
    return mcclSuccess;
}

bool mccl_is_all_metax(void* context)
{
    return mcclAllRankMetax(CONTEXT_TO_COMM(context));
}
}
