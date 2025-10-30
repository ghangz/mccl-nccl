/*************************************************************************
 * Copyright (c) 2015-2022, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) 2019-2023 Advanced Micro Devices, Inc. All rights reserved.
 * Modifications Copyright (c) Microsoft Corporation. Licensed under the MIT License.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "mccl.h"
#include "channel.h"
#include "nvmlwrap.h"
#include "gdrwrap.h"
#include "bootstrap.h"
#include "transport.h"
#include "group.h"
#include "net.h"
#include "coll_net.h"
#include "enqueue.h"
#include "graph.h"
#include "argcheck.h"
#include "device.h"
#include "collectives.h"
#if defined(ENABLE_NPKIT)
#include "npkit/npkit.h"
#endif
#include "tuner.h"
#include <fcntl.h>
#include <unistd.h>
#include <mcr/mc_runtime.h>
#include <string.h>
#include <errno.h>
#include <assert.h>
#include <dlfcn.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <unistd.h>
#include "graph/topo.h"
#include "graph/xml.h"
#include "archinfo.h"
#include "param.h"

// [MCCL]
#include <map>
#include "git_version.h"
#include "mccl_vars.h"
//#include "clique/CliqueManager.h"
//#include <mxc/mxc_ext.h>
// [/MCCL]

#define STR2(v) #v
#define STR(v) STR2(v)

#if CUDART_VERSION >= 9020 || (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__))
#define NCCL_GROUP_CUDA_STREAM 0 // CGMD: CUDA 9.2,10.X Don't need to use an internal CUDA stream
#else
#define NCCL_GROUP_CUDA_STREAM 1 // CGMD: CUDA 9.0,9.1 Need to use an internal CUDA stream
#endif

const char* mcclFuncStr[NCCL_NUM_FUNCTIONS+2] = { "AllGather", "AllReduce", "AllToAllPivot", "Broadcast", "Reduce", "ReduceScatter", "SendRecv"};
const char* mcclAlgoStr[NCCL_NUM_ALGORITHMS] = { "Tree", "Ring", "CollNetDirect", "CollNetChain", "NVLS", "NVLSTree" };
const char* mcclProtoStr[NCCL_NUM_PROTOCOLS] = { "LL", "LL128", "Simple" };
const char* mcclDevRedOpStr[mcclNumDevRedOps] = { "Sum", "Prod", "MinMax", "PreMulSum", "SumPostDiv" };
const char *mcclTypeStr[mcclNumTypes] = {"_i8", "_u8", "_i32", "_u32", "_i64", "_u64", "_f16", "_f32", "_f64", "_b16"};

NCCL_PARAM(GroupCudaStream, "GROUP_CUDA_STREAM", NCCL_GROUP_CUDA_STREAM);

NCCL_PARAM(CheckPointers, "CHECK_POINTERS", 0);
NCCL_PARAM(CommBlocking, "COMM_BLOCKING", NCCL_CONFIG_UNDEF_INT);

#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__))
NCCL_PARAM(FastWriteBack, "FAST_WRITE_BACK", -2);
NCCL_PARAM(EarlyWriteBack, "EARLY_WRITE_BACK", -2);
NCCL_PARAM(DragonFlyMatch, "DRAGONFLY_MATCH", 0);
NCCL_PARAM(TransportSingleTransferSize, "TRANSPORT_SINGLE_TRANSFER_SIZE", 64);
#endif

struct allocationTracker allocTracker[MAX_ALLOC_TRACK_NGPU] = {};
static mcclResult_t commReclaim(mcclComm_t comm);

static uint64_t hashUniqueId(mcclUniqueId const &id) {
  char const *bytes = (char const*)&id;
  uint64_t h = 0xdeadbeef;
  for(int i=0; i < (int)sizeof(mcclUniqueId); i++) {
    h ^= h >> 32;
    h *= 0x8db3db47fa2994ad;
    h += bytes[i];
  }
  return h;
}

// GDRCOPY support: Off by default
NCCL_PARAM(GdrCopyEnable, "GDRCOPY_ENABLE", 0);

// GDRCOPY support
gdr_t mcclGdrCopy = NULL;

mcclResult_t initGdrCopy() {
  if (mcclParamGdrCopyEnable() == 1) {
    mcclGdrCopy = mcclGdrInit();
  }
  return mcclSuccess;
}

#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__))
#include <map>
#include <vector>
std::map<uint64_t, std::vector<struct tuningNode>> tuningConfigs[mcclNumFuncs+1]; // common config: mcclNumFuncs == index

static uint16_t str2Algo(char *str) {
  for (int i = 0; i < NCCL_NUM_ALGORITHMS; i++) {
    if (0 == strcmp(str, mcclAlgoStr[i])) {
      return i;
    }
  }
}

static uint16_t str2Proto(char *str) {
  for (int i = 0; i < NCCL_NUM_PROTOCOLS; i++) {
    if (0 == strcmp(str, mcclProtoStr[i])) {
      return i;
    }
  }
}

NCCL_PARAM(UseFileTuning, "USE_FILE_TUNING", 1);

static void initTuning() {
  memset(tuningConfigs, 0, (mcclNumFuncs+1)*sizeof(struct tuningNode**));
  const char *tuningFile = getenv("NCCL_TUNING_FILE");
  if ((mcclParamUseFileTuning() == 1) && (tuningFile != NULL)) {
    FILE* file;
    char tuningStr[1024]; // Hopefully the tuning config won't be too long
    char opStr[20];
    uint32_t nNodes, nRanks;
    if ((file = fopen(tuningFile, "r")) != NULL) {
      fscanf(file, "%s", tuningStr); // Ignore first line
      while (feof(file) == 0 && ferror(file) == 0) {
        int i = fscanf(file, "%u %u %s %s", &nNodes, &nRanks, opStr, tuningStr);
        if (i != 4) {
          break;
        }
        int op = -1;
        if (0 == strcmp("Common", opStr)) {
          op = mcclNumFuncs;
        } else if (0 == strcmp("Broadcast", opStr)) {
          op = mcclFuncBroadcast;
        } else if (0 == strcmp("Reduce", opStr)) {
          op = mcclFuncReduce;
        } else if (0 == strcmp("AllGather", opStr)) {
          op = mcclFuncAllGather;
        } else if (0 == strcmp("ReduceScatter", opStr)) {
          op = mcclFuncReduceScatter;
        } else if (0 == strcmp("AllReduce", opStr)) {
          op = mcclFuncAllReduce;
        } else if (0 == strcmp("SendRecv", opStr)) {
          op = mcclFuncSendRecv;
        } else if (0 == strcmp("Send", opStr)) {
          op = mcclFuncSend;
        } else if (0 == strcmp("Recv", opStr)) {
          op = mcclFuncRecv;
        } else if (0 == strcmp("AllToAll", opStr)) {
          op = mcclFuncAllToAllPivot;
        }
        if (op != -1) {
          std::vector<struct tuningNode> config;
          int16_t algo = -1;
          int16_t proto = -1;
          uint64_t bytes = 0;
          char *p = strtok(tuningStr, "-");
          while (p != NULL) {
            bytes = atol(p);
            config.push_back({bytes, algo, proto});
            p = strtok(NULL, ":");
            if (p == NULL) {
              bytes = -1;
              break;
            }
            algo = str2Algo(p);
            proto = str2Proto(strtok(NULL, "-"));
            p = strtok(NULL, "-");
          }
          if (bytes != -1) {
            config.push_back({std::numeric_limits<uint64_t>::max(), algo, proto});
          }
          tuningConfigs[op][(((uint64_t)nNodes) << 32) + nRanks] = config;
        }
      }
      fclose(file);
    }
  }
}
#endif

pthread_mutex_t initLock = PTHREAD_MUTEX_INITIALIZER;
static bool initialized = false;

static mcclResult_t mcclInit() {
  if (__atomic_load_n(&initialized, __ATOMIC_ACQUIRE)) return mcclSuccess;
  pthread_mutex_lock(&initLock);
  if (!initialized) {
#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__))
    initTuning();
#endif
    initEnv();
    initGdrCopy();
    // Always initialize bootstrap network
    NCCLCHECK(bootstrapNetInit());
    NCCLCHECK(mcclNetPluginInit());

    char strValue[2048];
    NCCLCHECK(mcclTopoGetStrFromSys("/proc/sys/kernel", "numa_balancing", strValue));
    if (strcmp(strValue, "1") == 0)
      WARN("NUMA auto balancing enabled which can lead to variability in the MCCL performance! Disable by \"sudo sysctl kernel.numa_balancing=0\"");
    NCCLCHECK(mcclTopoGetStrFromSys("/proc", "version", strValue));
    char *verStr, *state;
    verStr = strtok_r(strValue, " ", &state);
    for (int i = 0; i < 2; i ++) {
      verStr = strtok_r(NULL, " ", &state);
      if (verStr == NULL) break;
    }
    INFO(NCCL_INIT, "Kernel version: %s", verStr);
    if (strstr(verStr, "cray") == NULL) {
      NCCLCHECK(mcclTopoGetStrFromSys("/sys/devices/virtual/dmi/id", "bios_version", strValue));
      if (strncmp("Hyper-V UEFI Release", strValue, 20) != 0) {
        FILE* file;
        if ((file = fopen("/proc/cmdline", "r")) != NULL) {
          if (feof(file) == 0 && ferror(file) == 0) {
            int len = fread(strValue, 1, 2047, file);
            strValue[len] = '\0';
          }
          fclose(file);
        }
        if (strstr(strValue, "iommu=pt") == NULL)
          WARN("Missing \"iommu=pt\" from kernel command line which can lead to system instablity or hang!");
      }
#ifndef MC_UNCACHED_MEMORY
      // char *env = getenv("HSA_FORCE_FINE_GRAIN_PCIE");
      // if (env == NULL || strcmp(env, "1") != 0)
      //   WARN("Missing \"HSA_FORCE_FINE_GRAIN_PCIE=1\" from environment which can lead to low MCCL performance, system instablity or hang!");
#endif
    }
#ifndef NVTX_NO_IMPL
    initNvtxRegisteredEnums();
#endif
    __atomic_store_n(&initialized, true, __ATOMIC_RELEASE);
  }
  pthread_mutex_unlock(&initLock);
  return mcclSuccess;
}

NCCL_API(mcclResult_t, mcclGetVersion, int* version);
mcclResult_t mcclGetVersion(int* version) {
  if (version == NULL) return mcclInvalidArgument;
  *version = NCCL_VERSION_CODE;
  return mcclSuccess;
}

NCCL_API(mcclResult_t, mcclGetUniqueId, mcclUniqueId* out);
mcclResult_t mcclGetUniqueId(mcclUniqueId* out) {
  NCCLCHECK(mcclInit());
  NCCLCHECK(PtrCheck(out, "GetUniqueId", "out"));
  mcclResult_t res = bootstrapGetUniqueId((struct mcclBootstrapHandle*)out);
  TRACE_CALL("mcclGetUniqueId(0x%llx)", (unsigned long long)hashUniqueId(*out));
  return res;
}

// Prevent compiler from optimizing out these operations
#ifdef __clang__
#define NCCL_NO_OPTIMIZE __attribute__((optnone))
#else
#define NCCL_NO_OPTIMIZE __attribute__((optimize("O0")))
#endif

void NCCL_NO_OPTIMIZE commPoison(mcclComm_t comm) {
  // Important that this does not trash intraComm0.
  comm->rank = comm->cudaDev = comm->busId = comm->nRanks = -1;
}

MCCL_PARAM(KernelCollTraceEnable, "KERNEL_COLL_TRACE_ENABLE", 0);

#ifdef ENABLE_COLLTRACE
// Should be in sync with 'ALL_COLLS' in Generator.cmake
void *mcclCommThreadMain(void *arg) {
  mcclComm_t comm = (mcclComm_t)arg;
  int head[MAXCHANNELS];
  double vega_gpu_rtc_freq;

  memset(head, 0, sizeof(int)*MAXCHANNELS);
  vega_gpu_rtc_freq = GetDeviceWallClockRateInKhz(comm->cudaDev) * 1.0E3;
  do {
    int numActiveChans = MAXCHANNELS;
    for (int channel = 0; channel < MAXCHANNELS; channel++) {
      int tail = comm->collTraceTail[channel].tail%COLLTRACE_NUM_ITEMS;
      int count;
      if (head[channel] <= tail)
        count = tail - head[channel];
      else
        count = COLLTRACE_NUM_ITEMS + head[channel] - tail;
      if (count == 0) {
        numActiveChans--;
        continue;
      }
      for (int i = 0; i < count; i++) {
        volatile struct mcclCollTrace *td = comm->collTrace+COLLTRACE_NUM_ITEMS*channel+head[channel];
        uint8_t type = td->type;
        if (type == mcclCollTraceNotReady)
          break;
        char line[1024];
        int offset = 0;
        uint16_t fIdx = td->funcIndex;
        if (type == mcclCollTraceDataType) {
          sprintf(line, "## [%012.6f] [%02d:%02d] L:%04d DT %08x %016lx %016lx",
            (double)(td->timeStamp)/vega_gpu_rtc_freq, comm->rank, td->bid,
            fIdx, td->data_0, td->opCount, td->data_1);
        } else {
          if (fIdx == mcclDevFuncId_P2p() || type == mcclCollTraceP2pElemType)
            sprintf(line, "## [%012.6f] [%02d:%02d] %06x-%06x", (double)(td->timeStamp)/vega_gpu_rtc_freq, comm->rank, td->bid, td->p2pOpCount[0], td->p2pOpCount[1]);
          else
            sprintf(line, "## [%012.6f] [%02d:%02d] %06lx", (double)(td->timeStamp)/vega_gpu_rtc_freq, comm->rank, td->bid, td->opCount);
          offset = strlen(line);
          if (type == mcclCollTraceCollElemType) {
            sprintf(line+offset, " CE %s nw %d bi %d nc %d busId %lx nRanks %d", funcNames[fIdx], td->coll.nWarps, td->coll.bid, td->coll.nChannels, comm->busId, comm->nRanks);
          } else if (type == mcclCollTraceP2pElemType) {
            sprintf(line+offset, " PE %s %d -> %d/%d/%d/%d conn/nw/ws/ng %d/%d/%d/%d -> %d busId %lx nRanks %d", funcNames[fIdx],
              td->p2p[0].peer, td->p2p[0].connIndex, td->p2p[0].nWarps, td->p2p[0].warpStart, td->p2p[0].ngroups,
              td->p2p[1].connIndex, td->p2p[1].nWarps, td->p2p[1].warpStart, td->p2p[1].ngroups, td->p2p[1].peer, comm->busId, comm->nRanks);
          } else {
            switch (type&0xf) {
              case mcclCollTraceKernelLaunchType:
              case mcclCollTraceCollLaunchType:
                if ((type&0xf) == mcclCollTraceKernelLaunchType)
                  sprintf(line+offset, " KL HWID %8x %s", td->data_0, funcNames[fIdx]);
                else if ((type&0xf) == mcclCollTraceCollLaunchType)
                  sprintf(line+offset, " CL %s", funcNames[fIdx]);
                offset = strlen(line);
                if ((type&0xf0) == mcclCollTraceCollElemType)
                  sprintf(line+offset, " nw %d bi %d nc %d busId %lx nRanks %d", td->coll.nWarps, td->coll.bid, td->coll.nChannels, comm->busId, comm->nRanks);
                else if ((type&0xf0) == mcclCollTraceP2pElemType)
                  sprintf(line+offset, " %d -> %d/%d/%d/%d conn/nw/ws/ng %d/%d/%d/%d -> %d busId %lx nRanks %d",
                    td->p2p[0].peer, td->p2p[0].connIndex, td->p2p[0].nWarps, td->p2p[0].warpStart, td->p2p[0].ngroups,
                    td->p2p[1].connIndex, td->p2p[1].nWarps, td->p2p[1].warpStart, td->p2p[1].ngroups, td->p2p[1].peer, comm->busId, comm->nRanks);
                break;
              case mcclCollTraceKernelEndType:
                sprintf(line+offset, " KE busId %lx nRanks %d", comm->busId, comm->nRanks);
                break;
              case mcclCollTraceAbortType:
                sprintf(line+offset, " Abort");
                break;
              default:
                sprintf(line+offset, " unknown collective trace data type");
                break;
            }
          }
        }
        INFO(NCCL_COLL, "%s", line);
        td->type = mcclCollTraceNotReady;
        head[channel] ++;
        head[channel] %= COLLTRACE_NUM_ITEMS;
      }
    }
    if (comm->collTraceExit && numActiveChans == 0)
      break;
    usleep(1000); //sleep 1ms
  } while(true);
  pthread_exit(NULL);
}
#endif

#undef NCCL_NO_OPTIMIZE


static mcclResult_t mcclDestructorFnFree(struct mcclDestructor* dtor) {
  free(dtor->obj);
  return mcclSuccess;
}
void mcclCommPushFree(struct mcclComm* comm, void* obj) {
  struct mcclDestructor* dtor = mcclMemoryStackAlloc<struct mcclDestructor>(&comm->memPermanent);
  dtor->fn = mcclDestructorFnFree;
  dtor->obj = obj;
  dtor->next = comm->destructorHead;
  comm->destructorHead = dtor;
}

static mcclResult_t mcclDestructorFnCudaFree(struct mcclDestructor* dtor) {
  NCCLCHECK(mcclCudaFree(dtor->obj));
  return mcclSuccess;
}
void mcclCommPushCudaFree(struct mcclComm* comm, void* obj) {
  struct mcclDestructor* dtor = mcclMemoryStackAlloc<struct mcclDestructor>(&comm->memPermanent);
  dtor->fn = mcclDestructorFnCudaFree;
  dtor->obj = obj;
  dtor->next = comm->destructorHead;
  comm->destructorHead = dtor;
}

static mcclResult_t mcclDestructorFnCudaHostFree(struct mcclDestructor* dtor) {
  CUDACHECK(mcFreeHost(dtor->obj));
  return mcclSuccess;
}
void mcclCommPushCudaHostFree(struct mcclComm* comm, void* obj) {
  struct mcclDestructor* dtor = mcclMemoryStackAlloc<struct mcclDestructor>(&comm->memPermanent);
  dtor->fn = mcclDestructorFnCudaHostFree;
  dtor->obj = obj;
  dtor->next = comm->destructorHead;
  comm->destructorHead = dtor;
}

static mcclResult_t mcclDestructorFnCudaGdrFree(struct mcclDestructor* dtor) {
  NCCLCHECK(mcclGdrCudaFree(dtor->obj));
  return mcclSuccess;
}
void mcclCommPushCudaGdrFree(struct mcclComm* comm, void* handle) {
  struct mcclDestructor* dtor = mcclMemoryStackAlloc<struct mcclDestructor>(&comm->memPermanent);
  dtor->fn = mcclDestructorFnCudaGdrFree;
  dtor->obj = handle;
  dtor->next = comm->destructorHead;
  comm->destructorHead = dtor;
}

static mcclResult_t commFree(mcclComm_t comm) {
  /* commFree() should not involve any sync among ranks. */
  if (comm == NULL)
    return mcclSuccess;

  /* in commReclaim, we have guaranteed only last rank which calls mcclCommDestroy() will
   * free all intra-process communicators; therefore, we only need to focus on local
   * resource cleanup in commFree(). */
  if (comm->proxyState && comm->proxyRefCountOld == 0 && comm->proxyState->thread) {
    pthread_join(comm->proxyState->thread, nullptr);
    if (comm->proxyState->threadUDS) {
      // UDS support
      pthread_join(comm->proxyState->threadUDS, nullptr);;
    }
  }

  delete[] comm->userRedOps;

  free(comm->connectSend);
  free(comm->connectRecv);

#ifdef ENABLE_PROFILING
  struct mcclProf *prof, *prof_seq;
  prof = (struct mcclProf*)malloc(sizeof(struct mcclProf)*MAXCHANNELS*PROFILE_NUM_LAUNCHES);
  CUDACHECK(hipMemcpy(prof, comm->devComm->devProf, sizeof(struct mcclProf)*MAXCHANNELS*PROFILE_NUM_LAUNCHES, hipMemcpyDeviceToHost));
  #define VEGA_GPU_RTC_FREQUENCY 2.5E7
  for (int i=0; i<comm->nChannels; i++) {
    for (int s=0; s<prof[MAXCHANNELS*i].seq; s++) {
      if (prof[MAXCHANNELS*s+i].count == 0) continue;
      for (int j=0; j<prof[MAXCHANNELS*s+i].count; j++) {
        INFO(NCCL_INIT, "# [%02d:%02d] %02d-%02d L:%04u %6.2fus", comm->rank, i, s, j, prof[MAXCHANNELS*s+i].elem[j].line, (prof[MAXCHANNELS*s+i].elem[j].timeStamp-prof[MAXCHANNELS*s+i].elem[0].timeStamp)/VEGA_GPU_RTC_FREQUENCY*1.0E6);
      }
    }
  }
  free(prof);
  CUDACHECK(mcFree(comm->devComm->devProf));
#endif

#ifdef ENABLE_COLLTRACE
  comm->collTraceExit = 1;
  if (comm->collTraceThread) pthread_join(comm->collTraceThread, NULL);
  NCCLCHECK(mcclCudaHostFree((void *)comm->collTrace));
  NCCLCHECK(mcclCudaHostFree((void *)comm->collTraceTail));
#endif

  free(comm->peerInfo);
  if (comm->topo)
    mcclTopoFree(comm->topo);
  if (comm->nodeRanks) {
    for (int n=0; n<comm->nNodes; n++) free(comm->nodeRanks[n].localRankToRank);
    free(comm->nodeRanks);
  }
  free(comm->rankToNode);
  free(comm->rankToLocalRank);
  free(comm->collNetHeads);

  if (comm->bootstrap)
    NCCLCHECK(bootstrapClose(comm->bootstrap));

  for (int channel=0; channel<MAXCHANNELS; channel++)
    NCCLCHECK(freeChannel(comm->channels+channel, comm->nRanks, 1, comm->localRanks));

  if (comm->doneEvent != NULL)
    CUDACHECK(mcEventDestroy(comm->doneEvent));

  if (comm->sharedRes) {
    if (mcclAtomicRefCountDecrement(&comm->sharedRes->refCount) == 0) {
      for (int c=0; c<MAXCHANNELS; c++) {
        if (comm->sharedRes->peers[c]) free(comm->sharedRes->peers[c]);
        if (comm->sharedRes->devPeers[c]) mcclCudaFree(comm->sharedRes->devPeers[c]);
      }
      free(comm->sharedRes->tpRankToLocalRank);
      NCCLCHECK(mcclStrongStreamDestruct(&comm->sharedRes->hostStream));
      NCCLCHECK(mcclStrongStreamDestruct(&comm->sharedRes->deviceStream));
      NCCLCHECK(mcclProxyDestroy(comm));
      free(comm->sharedRes);
    }
  }

#if CUDART_VERSION >= 12010
  if (comm->nvlsSupport) NCCLCHECK(mcclNvlsFree(comm));
#endif

  struct mcclDestructor* dtor = comm->destructorHead;
  while (dtor != nullptr) {
    NCCLCHECK(dtor->fn(dtor));
    dtor = dtor->next;
  }

#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__))
  {
    if (comm->enableFastWriteBack != -2)
    {
      int value = 0;
      CUDACHECK(mcDeviceConfigAsync(mcDeviceCacheFastWriteBack, &value, comm->sideStream));
      CUDACHECK(mcStreamSynchronize(comm->sideStream));
    }
  }
  CUDACHECK(mcStreamDestroy(comm->sideStream));
#endif

  mcclMemoryStackDestruct(&comm->memScoped);
  mcclMemoryStackDestruct(&comm->memPermanent);

  if (mcclAtomicRefCountDecrement(comm->abortFlagRefCount) == 0) {
    NCCLCHECK(mcclCudaHostFree((void *)comm->abortFlag));
    free(comm->abortFlagRefCount);
  }
  free((void*)comm->config.netName);

  free(comm->topParentRanks);
  free(comm->topParentLocalRanks);

  NCCLCHECK(mcclRegCleanup(comm));

  commPoison(comm); // poison comm before free to avoid comm reuse.
  free(comm);

  return mcclSuccess;
}

MCCL_PARAM(CliqueIgnoreTopo, "CLIQUE_IGNORE_TOPO", 0);
#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__)) && defined(MN_MIXED)
MCCL_PARAM(P2pNetDisable, "P2P_NET_DISABLE", 1);
#else
MCCL_PARAM(P2pNetDisable, "P2P_NET_DISABLE", 0);
#endif
MCCL_PARAM(PivotAlltoallEnable, "PIVOT_ALLTOALL_ENABLE", 1);
MCCL_PARAM(LL128ForceEnable, "LL128_FORCE_ENABLE", 0);
NCCL_PARAM(AggChannelSize, "AGG_CHANNEL_SIZE", -2);
NCCL_PARAM(DisableGraphHelper, "GRAPH_HELPER_DISABLE", 0);
// GDRCOPY support: FIFO_ENABLE when enabled locates a workFifo in CUDA memory
NCCL_PARAM(GdrCopyFifoEnable, "GDRCOPY_FIFO_ENABLE", 1);
NCCL_PARAM(WorkFifoDepth, "WORK_FIFO_DEPTH", 256<<10);
enum mcclLaunchMode mcclParamLaunchMode;


// Detect DMA-BUF support
static mcclResult_t dmaBufSupported(struct mcclComm* comm) {
  if (comm->mcclNet->regMrDmaBuf == NULL || mcclMacaLibraryInit() != mcclSuccess) return mcclInternalError;
#if CUDA_VERSION >= 11070
  int flag = 0;
  CUdevice dev;
  int cudaDriverVersion;
  CUDACHECK(cudaDriverGetVersion(&cudaDriverVersion));
  if (CUPFN(cuDeviceGet) == NULL || cudaDriverVersion < 11070) return mcclInternalError;
  CUCHECK(cuDeviceGet(&dev, comm->cudaDev));
  // Query device to see if DMA-BUF support is available
  (void) CUPFN(cuDeviceGetAttribute(&flag, CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED, dev));
  if (flag == 0) return mcclInternalError;
  INFO(NCCL_INIT, "DMA-BUF is available on GPU device %d", comm->cudaDev);
  return mcclSuccess;
#else
  return pfn_mxc_vendor_portable_export_dmabuf != NULL ? mcclSuccess : mcclInternalError;
#endif
  return mcclInternalError;
}

mcclResult_t mcclCommEnsureReady(mcclComm_t comm) {
  /* comm must be ready, or error will be reported */
  mcclResult_t ret = mcclSuccess;

  if (__atomic_load_n(comm->abortFlag, __ATOMIC_RELAXED)) {
    mcclGroupJobAbort(comm->groupJob);
  } else {
    NCCLCHECK(mcclCommGetAsyncError(comm, &ret));
    if (ret != mcclSuccess) {
      /* if ret is not mcclInProgress, we just keep it. */
      WARN("Attempt to use communicator before the previous operation returned mcclSuccess");
      if (ret == mcclInProgress) ret = mcclInvalidArgument;
      goto exit;
    }
    /* if there is linked group job, we should complete it. */
    if (comm->groupJob) {
      NCCLCHECK(mcclGroupJobComplete(comm->groupJob));
      comm->groupJob = NULL;
    }
  }

exit:
  return ret;
}

static mcclResult_t commAlloc(struct mcclComm* comm, struct mcclComm* parent, int ndev, int rank) {
  if (ndev < 1) {
    WARN("invalid device count (%d) requested", ndev);
    return mcclInvalidArgument;
  }
  if (rank >= ndev || rank < 0) {
    WARN("rank %d exceeds ndev=%d", rank, ndev);
    return mcclInvalidArgument;
  }

  mcclMemoryStackConstruct(&comm->memPermanent);
  mcclMemoryStackConstruct(&comm->memScoped);
  comm->destructorHead = nullptr;
  comm->rank = rank;
  comm->nRanks = ndev;

  NCCLCHECK(mcclNetInit(comm));
  INFO(NCCL_INIT, "Using network %s", comm->mcclNet->name);

  if (parent && parent->config.splitShare) {
    if (parent->mcclNet != comm->mcclNet) {
      WARN("Split shares resources, but parent comm netName %s is different from child comm netName %s", parent->mcclNet->name, comm->mcclNet->name);
      return mcclInvalidUsage;
    }
  }
  // Try to create a CUDA object right away. If there is something wrong with
  // the device we're on (failure cause #1) , better know it early.
  mcEvent_t doneEvent;
  CUDACHECK(mcEventCreateWithFlags(&doneEvent, mcEventDisableTiming));

  comm->doneEvent = doneEvent;
  comm->lastStream = nullptr;
  CUDACHECK(mcGetDevice(&comm->cudaDev));

  NCCLCHECK(getBusId(comm->cudaDev, &comm->busId));
  comm->compCap = mcclCudaCompCap();
  TRACE(NCCL_INIT,"comm %p rank %d nranks %d cudaDev %d busId %lx compCap %d", comm, rank, ndev, comm->cudaDev, comm->busId, comm->compCap);

  // MXCCL: create persistent stream for calloc
  CUDACHECK(mcStreamCreateWithFlags(&comm->sideStream, mcStreamNonBlocking));
  comm->checkPointers = mcclParamCheckPointers() == 1 ? true : false;
  comm->dmaBufSupport = (dmaBufSupported(comm) == mcclSuccess) ? true : false;

#ifdef ENABLE_COLLTRACE
  NCCLCHECK(mcclCudaHostCalloc(&comm->collTraceTail, MAXCHANNELS));
  NCCLCHECK(mcclCudaHostCalloc(&comm->collTrace, COLLTRACE_NUM_ITEMS*MAXCHANNELS));
  comm->collTraceExit = 0;
  if ((mcclDebugLevel >= NCCL_LOG_INFO) && mcclParamKernelCollTraceEnable())
    pthread_create(&comm->collTraceThread, NULL, mcclCommThreadMain, (void *)comm);
  else
    comm->collTraceThread = 0;
#endif
  comm->collNetSupport = 0;
  memset(comm->collNetSupportMatrix, 0, sizeof(comm->collNetSupportMatrix));

  mcclMemoryPoolConstruct(&comm->memPool_mcclKernelPlan);
  mcclMemoryPoolConstruct(&comm->memPool_mcclProxyOp);
  mcclMemoryPoolConstruct(&comm->memPool_mcclPointerList);
  mcclMemoryPoolConstruct(&comm->memPool_mcclNvlsHandleList);

  comm->groupNext = reinterpret_cast<struct mcclComm*>(0x1);
  comm->preconnectNext = reinterpret_cast<struct mcclComm*>(0x1);

  static_assert(MAXCHANNELS <= sizeof(*comm->connectSend)*8, "comm->connectSend must have enough bits for all channels");
  static_assert(MAXCHANNELS <= sizeof(*comm->connectRecv)*8, "comm->connectRecv must have enough bits for all channels");
  NCCLCHECK(mcclCalloc(&comm->connectSend, comm->nRanks*NCCL_MAX_CONNS));
  NCCLCHECK(mcclCalloc(&comm->connectRecv, comm->nRanks*NCCL_MAX_CONNS));

#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__))
  {
    comm->enableFastWriteBack = mcclParamFastWriteBack();
    if (comm->enableFastWriteBack != -2)
    {
      CUDACHECK(mcDeviceConfigAsync(mcDeviceCacheFastWriteBack, &(comm->enableFastWriteBack), comm->sideStream));
      CUDACHECK(mcStreamSynchronize(comm->sideStream));
    }
  }
  comm->writebackMargin = mcclParamEarlyWriteBack();
  comm->dragonFlyMatch = mcclParamDragonFlyMatch();
  comm->transportSingleTransferSize = mcclParamTransportSingleTransferSize();
#endif

  // Mark channels as non initialized.
  for (int c=0; c < MAXCHANNELS; c++) comm->channels[c].id = -1;

  if (parent == NULL || !parent->config.splitShare) {
    struct mcclSharedResources* sharedRes = NULL;
    NCCLCHECK(mcclCalloc(&sharedRes, 1));
    /* most of attributes are assigned later in initTransportsRank(). */
    sharedRes->owner = comm;
    sharedRes->tpNRanks = comm->nRanks;
    NCCLCHECK(mcclCalloc(&sharedRes->tpRankToLocalRank, comm->nRanks));
    NCCLCHECK(mcclStrongStreamConstruct(&sharedRes->deviceStream));
    NCCLCHECK(mcclStrongStreamConstruct(&sharedRes->hostStream));
    comm->sharedRes = sharedRes;
    sharedRes->refCount = 1;
  } else {
    comm->sharedRes = parent->sharedRes;
    mcclAtomicRefCountIncrement(&parent->sharedRes->refCount);
  }

  CUDACHECK(mcDeviceGetAttribute(&comm->WarpSize, mcDeviceAttributeWarpSize, comm->cudaDev));
  if (comm->topParentRanks == NULL) {
    NCCLCHECK(mcclCalloc(&comm->topParentRanks, comm->nRanks));
    for (int i = 0; i < comm->nRanks; ++i)
      comm->topParentRanks[i] = i;
  }

  mcclIntruQueueMpscConstruct(&comm->callbackQueue);

  comm->regCache.pageSize = sysconf(_SC_PAGESIZE);
  return mcclSuccess;
}

static mcclResult_t devCommSetup(mcclComm_t comm) {
  mcclResult_t ret = mcclSuccess;
  int nRanks = comm->nRanks;
  struct mcclDevCommAndChannels tmpCommAndChans;
  struct mcclDevCommAndChannels *devCommAndChans = NULL;

  NCCLCHECKGOTO(mcclStrongStreamAcquireUncaptured(&comm->sharedRes->deviceStream), ret, fail);
  NCCLCHECKGOTO(mcclCudaCallocAsync(&devCommAndChans, 1, comm->sharedRes->deviceStream.cudaStream), ret, fail);
  mcclCommPushCudaFree(comm, devCommAndChans);
  comm->devComm = &devCommAndChans->comm;
  tmpCommAndChans.comm.rank = comm->rank;
  tmpCommAndChans.comm.nRanks = nRanks;
  tmpCommAndChans.comm.node = comm->node;
  tmpCommAndChans.comm.nNodes = comm->nNodes;
  tmpCommAndChans.comm.abortFlag = comm->abortFlag;
  for (int p=0; p < NCCL_NUM_PROTOCOLS; p++) {
    tmpCommAndChans.comm.buffSizes[p] = comm->buffSizes[p];
  }
  tmpCommAndChans.comm.p2pChunkSize = comm->p2pChunkSize;
  tmpCommAndChans.comm.channels = &devCommAndChans->channels[0];
#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__))
  tmpCommAndChans.comm.thresholdToUseRWKSimpleBuffer = comm->thresholdToUseRWKSimpleBuffer;
  tmpCommAndChans.comm.thresholdToUseRWKSimpleBufferP2P = comm->thresholdToUseRWKSimpleBufferP2P;
#endif

  comm->workFifoDepth = mcclParamWorkFifoDepth();
  if (0 != (comm->workFifoDepth & (comm->workFifoDepth-1))) {
    WARN("NCCL_WORK_FIFO_DEPTH=%d is being ignored because it is not a power of 2.", comm->workFifoDepth);
    comm->workFifoDepth = 64<<10;
  }
  tmpCommAndChans.comm.workFifoDepth = comm->workFifoDepth;

  if (mcclGdrCopy != NULL && mcclParamGdrCopyFifoEnable() == 1) {
    // The workFifoHeap lives in GDR mapped CUDA memory.
    NCCLCHECKGOTO(mcclGdrCudaCalloc(&comm->workFifoHeap, &comm->devWorkFifoHeap, comm->workFifoDepth, &comm->workFifoHeapGdrHandle, comm->sideStream), ret, fail);
    mcclCommPushCudaGdrFree(comm, comm->workFifoHeapGdrHandle);
  } else {
    // The workFifoHeap lives in cudaHost memory.
    comm->workFifoHeapGdrHandle = nullptr;
    NCCLCHECKGOTO(mcclCudaHostCalloc(&comm->workFifoHeap, comm->workFifoDepth), ret, fail);
    mcclCommPushCudaHostFree(comm, comm->workFifoHeap);
    comm->devWorkFifoHeap = comm->workFifoHeap;
  }
  tmpCommAndChans.comm.workFifoHeap = comm->devWorkFifoHeap;

  NCCLCHECKGOTO(mcclCudaHostCalloc(&comm->workFifoDone, MAXCHANNELS), ret, fail);
  mcclCommPushCudaHostFree(comm, comm->workFifoDone);
  comm->workFifoSent = 0;
  comm->workFifoAckdMin = 0;

  if (comm->collNetDenseToUserRank != nullptr) {
    NCCLCHECKGOTO(mcclCudaCallocAsync(&tmpCommAndChans.comm.collNetDenseToUserRank, nRanks, comm->sharedRes->deviceStream.cudaStream), ret, fail);
    mcclCommPushCudaFree(comm, tmpCommAndChans.comm.collNetDenseToUserRank);
    NCCLCHECKGOTO(mcclCudaMemcpyAsync(tmpCommAndChans.comm.collNetDenseToUserRank, comm->collNetDenseToUserRank, nRanks, comm->sharedRes->deviceStream.cudaStream), ret, fail);
  }

  for (int c=0; c < MAXCHANNELS; c++) {
    tmpCommAndChans.channels[c].peers = comm->channels[c].devPeers;
    tmpCommAndChans.channels[c].ring = comm->channels[c].ring;
    tmpCommAndChans.channels[c].ring.userRanks = comm->channels[c].devRingUserRanks;
    tmpCommAndChans.channels[c].tree = comm->channels[c].tree;
    tmpCommAndChans.channels[c].collnetChain = comm->channels[c].collnetChain;
    tmpCommAndChans.channels[c].collnetDirect = comm->channels[c].collnetDirect;
    tmpCommAndChans.channels[c].binTree = comm->channels[c].binTree;
    tmpCommAndChans.channels[c].nvls = comm->channels[c].nvls;
    tmpCommAndChans.channels[c].workFifoDone = &comm->workFifoDone[c];

    if (comm->channels[c].ring.userRanks != nullptr) {
      NCCLCHECKGOTO(mcclCudaMemcpyAsync(tmpCommAndChans.channels[c].ring.userRanks, comm->channels[c].ring.userRanks, nRanks, comm->sharedRes->deviceStream.cudaStream), ret, fail);
    }
  }

#ifdef ENABLE_COLLTRACE
  tmpCommAndChans.comm.collTrace = comm->collTrace;
  tmpCommAndChans.comm.collTraceTail = comm->collTraceTail;
  tmpCommAndChans.comm.collTraceThread = comm->collTraceThread;
#endif

#if defined(ENABLE_NPKIT)
  // Init NPKit
  NCCLCHECK(NpKit::Init(comm->rank));
  tmpCommAndChans.comm.npKitEventCollectContexts = NpKit::GetGpuEventCollectContexts();
  tmpCommAndChans.comm.cpuTimestamp = NpKit::GetCpuTimestamp();
#endif

#ifdef ENABLE_PROFILING
  NCCLCHECK(mcclCudaCalloc(&tmpCommAndChans.comm.devProf, MAXCHANNELS*PROFILE_NUM_LAUNCHES, comm->sideStream));
#endif

  NCCLCHECKGOTO(mcclCudaMemcpyAsync(devCommAndChans, &tmpCommAndChans, 1, comm->sharedRes->deviceStream.cudaStream), ret, fail);
exit:
  NCCLCHECK(mcclStrongStreamSynchronize(&comm->sharedRes->deviceStream));
  NCCLCHECK(mcclStrongStreamRelease(mcclCudaGraphNone(), &comm->sharedRes->deviceStream));
  return ret;
fail:
  goto exit;
}

// Pre-process the string so that running "strings" on the lib can quickly reveal the version.
#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__))
#define VERSION_STRING "MCCL version " STR(NCCL_MAJOR) "." STR(NCCL_MINOR) "." STR(NCCL_PATCH) NCCL_SUFFIX "+MACA" STR(MACA_VERSION_MAJOR) "." STR(MACA_VERSION_MINOR)
#else
#define VERSION_STRING "NCCL version " STR(NCCL_MAJOR) "." STR(NCCL_MINOR) "." STR(NCCL_PATCH) NCCL_SUFFIX "+cuda" STR(CUDA_MAJOR) "." STR(CUDA_MINOR)
#endif
static void showVersion() {
  static int shown = 0;
  // if (shown == 0 && mcclDebugLevel >= NCCL_LOG_VERSION) {
  //   printf("%s %s\n", VERSION_STRING, mcclGitHash);
  //   fflush(stdout);
  //   if (mcclDebugFile != stdout)
  //     INFO(NCCL_ALL,"%s %s", VERSION_STRING, mcclGitHash); // Also log NCCL version in one of the files
  //   shown = 1;
  // }
}

#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__))
#include <dirent.h>
static int dragonflySocketConnection[8] = {2,3,0,1,6,7,4,5};

static mcclResult_t getBoardSocketInfo(int dev, uint32_t* myBoardSocketId, uint32_t* peerBoardSocketId) {
  FILE *file;
  struct dirent *entry;
  char line[100];
  char filepath[100];
  const char nodepath[] = "/sys/class/mxcd/mxcd/layout/nodes";
  int device_id = 0;
  std::vector<std::string> node_list{};
  std::map<int, int> device_map_;

  DIR *dir = opendir(nodepath);
  if (dir == NULL)
  {
    printf("Error opening directory:%s\n", nodepath);
    return mcclInternalError;
  }

  while ((entry = readdir(dir)) != NULL)
  {
    if (entry->d_type != DT_DIR)
    {
      continue;
    }

    if (strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0)
    {
      continue;
    }

    node_list.push_back(entry->d_name);
  }
  closedir(dir);

  std::sort(node_list.begin(), node_list.end());
  for (auto it : node_list)
  {
    snprintf(filepath, sizeof(filepath), "%s/%s/properties", nodepath, it.c_str());
    file = fopen(filepath, "r");
    if (file == NULL)
    {
      printf("Error opening file:%s\n", filepath);
      return mcclInternalError;
    }

    while (fgets(line, sizeof(line), file))
    {
      char *token = strtok(line, " ");
      while (token != NULL)
      {
        if (strcmp(token, "mgpu_id") == 0)
        {
          token = strtok(NULL, " ");
          if (token != NULL)
          {
              int socket_id = atoi(token);
              device_map_.insert({device_id, socket_id});
              device_id++;
          }
          break;
        }
        token = strtok(NULL, " ");
      }
    }

    fclose(file);
  }
  *myBoardSocketId = device_map_[dev];
  *peerBoardSocketId = dragonflySocketConnection[*myBoardSocketId];
  return mcclSuccess;
}

#endif
NCCL_PARAM(FakeHcclCap, "FAKE_HCCL_CAP", 119);
NCCL_PARAM(ForceExtCcl, "FORCE_EXT_CCL", 0);

static mcclResult_t fillInfo(struct mcclComm* comm, struct mcclPeerInfo* info, uint64_t commHash) {
  info->rank = comm->rank;
  CUDACHECK(mcGetDevice(&info->cudaDev));
  info->hostHash=getHostHash()+commHash;
  info->pidHash=getPidHash()+commHash;

  // Get the device MAJOR:MINOR of /dev/shm so we can use that
  // information to decide whether we can use SHM for inter-process
  // communication in a container environment
  struct stat statbuf;
  SYSCHECK(stat("/dev/shm", &statbuf), "stat");
  info->shmDev = statbuf.st_dev;

  info->busId = comm->busId;

  // detect if fine grained memory is available on this GPU
  int *ptr;
#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__))
#ifndef MN_MIXED
#if defined(MC_UNCACHED_MEMORY)
  if (mcExtMallocWithFlags((void**)&ptr, sizeof(int), mcDeviceMallocUncached) == mcSuccess) {
#else
  if (mcExtMallocWithFlags((void**)&ptr, sizeof(int), mcDeviceMallocFinegrained) == mcSuccess) {
#endif
    CUDACHECK(mcFree(ptr));
    info->hasFineGrain = true;
    // GPU supports GDR if DMABUF is supported
    if (dmaBufSupported(comm) == mcclSuccess)
      info->gdrSupport = 1;
    else
      NCCLCHECK(mcclGpuGdrSupport(comm, &info->gdrSupport));
  }
  else {
    info->hasFineGrain = false;
    info->gdrSupport = 0;
  }
  comm->hasFineGrain = info->hasFineGrain;
#else // #ifdef MN_MIXED
#if defined(MC_UNCACHED_MEMORY)
  if (mcExtMallocWithFlags((void**)&ptr, sizeof(int), mcDeviceMallocUncached) == mcSuccess) {
#else
  if (mcExtMallocWithFlags((void**)&ptr, sizeof(int), mcDeviceMallocFinegrained) == mcSuccess) {
#endif
    CUDACHECK(mcFree(ptr));
    comm->hasFineGrain = true;
    // GPU supports GDR if DMABUF is supported
    if (dmaBufSupported(comm) == mcclSuccess)
      info->gdrSupport = 1;
    else
      NCCLCHECK(mcclGpuGdrSupport(comm, &info->gdrSupport));
  }
  else {
    return mcclInvalidUsage;
    comm->hasFineGrain = false;
    info->gdrSupport = 0;
  }
#endif
#else // #if !(defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__))
  NCCLCHECK(mcclGpuGdrSupport(comm, &info->gdrSupport));
#endif

  info->comm = comm;
#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__))
  info->cudaCompCap = mcclParamFakeHcclCap();
#else
  info->cudaCompCap = comm->minCompCap = comm->maxCompCap = comm->compCap;
#endif

#if !(defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__))
  // MNNVL support
  {
    // MNNVL: Request the fabric UUID and partition info
    char busId[NVML_DEVICE_PCI_BUS_ID_BUFFER_SIZE];
    nvmlDevice_t nvmlDev;
    NCCLCHECK(int64ToBusId(info->busId, busId));
    NCCLCHECK(mcclNvmlDeviceGetHandleByPciBusId(busId, &nvmlDev));
    info->fabricInfo.state = NVML_GPU_FABRIC_STATE_NOT_SUPPORTED;
    (void) mcclNvmlDeviceGetGpuFabricInfoV(nvmlDev, &info->fabricInfo);
    if (info->fabricInfo.state != NVML_GPU_FABRIC_STATE_NOT_SUPPORTED) {
      INFO(NCCL_INIT, "MNNVL busId 0x%lx fabric UUID %lx.%lx cliqueId 0x%x state %d healthMask 0x%x",
           info->busId,
           ((long *)&info->fabricInfo.clusterUuid)[0], ((long *)&info->fabricInfo.clusterUuid)[1],
           info->fabricInfo.cliqueId, info->fabricInfo.state, info->fabricInfo.healthMask);
    }
  }
#elif !defined(MN_MIXED)
  if (comm->dragonFlyMatch) {
    info->fabricDesc.info.fabricId = comm->rank / 16 + 1;
    info->fabricDesc.info.subId = comm->rank / 8;
    info->fabricDesc.info.layoutId = NCCL_DRAGONFLY_16P;
    info->fabricDesc.info.status = NCCL_FABRIC_CONNECTED;
    uint32_t myBoardSocketId, peerBoardSocketId;
    getBoardSocketInfo(info->cudaDev, &myBoardSocketId, &peerBoardSocketId);
    info->fabricDesc.info.socketId = myBoardSocketId;
    info->fabricDesc.info.peerSocketId = peerBoardSocketId;
  } else {
    info->fabricDesc.info.fabricId = 0;
    info->fabricDesc.info.subId = 0;
    info->fabricDesc.info.layoutId = NCCL_UNKNOWN;
    info->fabricDesc.info.status = NCCL_FABRIC_NOT_READY;
    info->fabricDesc.info.socketId = 0;
    info->fabricDesc.info.peerSocketId = 0;
  }
#endif

  return mcclSuccess;
}

static mcclResult_t setupChannel(struct mcclComm* comm, int channelId, int rank, int nranks, int* ringRanks) {
  TRACE(NCCL_INIT, "rank %d nranks %d", rank, nranks);
  NCCLCHECK(initChannel(comm, channelId));

  struct mcclRing* ring = &comm->channels[channelId].ring;
  // Find our ring-distance from rank zero and reorganize ranks to start with rank.
  int ixZero=0, ixRank=0;
  for (int i=0; i < nranks; i++) {
    if (ringRanks[i] == 0) ixZero = i;
    if (ringRanks[i] == rank) ixRank = i;
  }
  ring->index = (ixRank-ixZero + nranks)%nranks;
  for (int i=0; i<nranks; i++) {
    ring->userRanks[i] = ringRanks[(i+ixRank)%nranks];
  }
  return mcclSuccess;
}

#define DEFAULT_LL_BUFFSIZE (NCCL_LL_LINES_PER_THREAD*NCCL_LL_MAX_NTHREADS*NCCL_STEPS*sizeof(union mcclLLFifoLine))
#define DEFAULT_LL128_BUFFSIZE (NCCL_LL128_ELEMS_PER_THREAD*NCCL_LL128_MAX_NTHREADS*NCCL_STEPS*sizeof(uint64_t))
#define DEFAULT_BUFFSIZE (1 << 22) /* 4MiB */
NCCL_PARAM(BuffSize, "BUFFSIZE", -2);
NCCL_PARAM(LlBuffSize, "LL_BUFFSIZE", -2);
NCCL_PARAM(Ll128BuffSize, "LL128_BUFFSIZE", -2);

NCCL_PARAM(P2pNetChunkSize, "P2P_NET_CHUNKSIZE", (1 << 17)); /* 128 kB */
NCCL_PARAM(P2pPciChunkSize, "P2P_PCI_CHUNKSIZE", (1 << 17)); /* 128 kB */
NCCL_PARAM(P2pNvlChunkSize, "P2P_NVL_CHUNKSIZE", (1 << 19)); /* 512 kB */

static mcclResult_t computeBuffSizes(struct mcclComm* comm) {
  int cpuArch, cpuVendor, cpuModel;
  NCCLCHECK(mcclTopoCpuType(comm->topo, &cpuArch, &cpuVendor, &cpuModel));

  int64_t envs[NCCL_NUM_PROTOCOLS] = { mcclParamLlBuffSize(), mcclParamLl128BuffSize(), mcclParamBuffSize() };
  int defaults[NCCL_NUM_PROTOCOLS] = { DEFAULT_LL_BUFFSIZE, DEFAULT_LL128_BUFFSIZE, DEFAULT_BUFFSIZE };

  for (int p=0; p<NCCL_NUM_PROTOCOLS; p++) {
    comm->buffSizes[p] = envs[p] != -2 ? envs[p] : defaults[p];
  }

  // MNNVL support
  if (!comm->MNNVL && comm->nNodes > 1) comm->p2pChunkSize = mcclParamP2pNetChunkSize();
  else if (comm->MNNVL || mcclTopoPathAllNVLink(comm->topo)) comm->p2pChunkSize = mcclParamP2pNvlChunkSize();
  else comm->p2pChunkSize = mcclParamP2pPciChunkSize();

  // Make sure P2P chunksize is not larger than coll chunksize.
  if (comm->p2pChunkSize * NCCL_STEPS > comm->buffSizes[NCCL_PROTO_SIMPLE]) comm->p2pChunkSize = comm->buffSizes[NCCL_PROTO_SIMPLE]/NCCL_STEPS;

  if (comm->sharedRes->owner != comm) {
    /* make sure split comm p2pChunkSize won't exceed shared p2pChunkSize. */
    comm->p2pChunkSize = std::min(comm->p2pChunkSize, comm->sharedRes->tpP2pChunkSize);
  } else {
    comm->sharedRes->tpP2pChunkSize = comm->p2pChunkSize;
  }

  INFO(NCCL_INIT, "P2P Chunksize set to %d", comm->p2pChunkSize);
  return mcclSuccess;
}

NCCL_PARAM(GraphDumpFileRank, "GRAPH_DUMP_FILE_RANK", 0);
NCCL_PARAM(CollNetNodeThreshold, "COLLNET_NODE_THRESHOLD", 2);
NCCL_PARAM(NvbPreconnect, "NVB_PRECONNECT", 0);
NCCL_PARAM(AllocP2pNetLLBuffers, "ALLOC_P2P_NET_LL_BUFFERS", 0);

static mcclResult_t collNetTrySetup(mcclComm_t comm, mcclComm_t parent, struct mcclTopoGraph* collNetGraph) {
  mcclResult_t ret = mcclSuccess;
  int* heads = NULL;
  int rank = comm->rank;
  int collNetSetupFail = 0;
  int highestTypes[NCCL_MAX_LOCAL_RANKS] = { TRANSPORT_P2P };
  // Find all head ranks
  int nHeads = collNetGraph->nChannels;
  int nHeadsUnique = 0;
  int headsUnique[NCCL_MAX_LOCAL_RANKS];
  int highestTransportType0, highestTransportType1;
  char line[1024];
  bool share;

  struct collnetShareInfo {
    int headPosition;
    int isMaster;
  };
  struct collnetShareInfo* infos = NULL;

  NCCLCHECKGOTO(mcclCalloc(&heads, nHeads), ret, fail);
  { uint64_t mask = 0;
    // Head GPU index is always 0
    for (int c = 0; c < nHeads; c++) {
      heads[c] = collNetGraph->intra[c * comm->localRanks + 0];
      assert(comm->rankToNode[heads[c]] == comm->node);
      uint64_t mask0 = mask;
      mask |= 1ull<<comm->rankToLocalRank[heads[c]];
      if (mask != mask0) headsUnique[nHeadsUnique++] = heads[c];
    }
  }

  comm->collNetHeads = heads;
  comm->collNetHeadsNum = nHeads;
  comm->collNetHeadsUniqueNum = nHeadsUnique;
  if (parent && parent->collNetSupport && parent->config.splitShare && parent->nNodes == comm->nNodes) {
    NCCLCHECKGOTO(mcclCalloc(&infos, comm->nRanks), ret, fail);
    /* check whether child can share collnet resources of parent. Since parent builds each collnet communicator
     * based on heads with the same head position in each node, as long as the collnet heads of child comm
     * can match parent's heads, we can let child communicator share parent's collnet resources. */
    for (int h = 0; h < nHeads; ++h) {
      int prev = INT_MIN;
      struct collnetShareInfo* myinfo;

      share = true;
      myinfo = infos + comm->rank;
      memset(myinfo, 0, sizeof(struct collnetShareInfo));
      /* find the child head position in parent collnet heads. */
      if (heads[h] == comm->rank) {
        myinfo->headPosition = -1;
        myinfo->isMaster = 1;
        for (int th = 0; th < parent->collNetHeadsNum; ++th)
          if (parent->topParentRanks[parent->collNetHeads[th]] == comm->topParentRanks[comm->rank]) {
            myinfo->headPosition = th;
            break;
          }
      }

      NCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, infos, sizeof(struct collnetShareInfo)), ret, fail);
      for (int i = 0; i < comm->nRanks; ++i) {
        if (infos[i].isMaster) {
          if (prev == INT_MIN)
            prev = infos[i].headPosition;

          if (infos[i].headPosition == -1 || prev != infos[i].headPosition) {
            share = false;
            break;
          }
        }
      }

      if (share) {
        if (myinfo->isMaster) {
          comm->collNetSharedRes = parent->collNetSharedRes;
          comm->collNetChannels = std::min(comm->nChannels, parent->collNetSharedRes->nChannels);
          for (int c = 0; c < comm->collNetChannels; ++c)
            NCCLCHECKGOTO(initCollnetChannel(comm, c, parent, true), ret, fail);
        }
      } else {
        /* TODO: CX-6 and CX-7 both do not support multiple sharp resources per process, if child comm cannot
         * share the sharp resource from parent, we cannot use sharp in this case. This restriction might be
         * lifted by sharp plugin/IB hardware in the future. */
        collNetSetupFail = 1;
        if (comm->rank == 0) {
          WARN("Child comms (nRanks %d) fails to share parent comms (nRanks %d) sharp resources", comm->nRanks, parent->nRanks);
        }
        goto fail;
      }
    }
    share = true;
  } else {
    /* this allocated buffer will be freed on proxy side */
    NCCLCHECK(mcclCalloc(&comm->collNetSharedRes, 1));
    comm->collNetChannels = comm->collNetSharedRes->nChannels = comm->nChannels;
    comm->collNetSharedRes->buffSize = comm->buffSizes[NCCL_PROTO_SIMPLE];

    comm->collNetDenseToUserRank = mcclMemoryStackAlloc<int>(&comm->memPermanent, comm->nRanks);
    comm->collNetUserToDenseRank = mcclMemoryStackAlloc<int>(&comm->memPermanent, comm->nRanks);
    { // initialize collNetUserToDenseRank[rank]
      uint64_t nonHeadMask = (1ull<<comm->localRanks)-1;
      comm->collNetUserToDenseRank[rank] = -1;
      for (int h=0; h < nHeadsUnique; h++) {
        nonHeadMask ^= 1ull<<comm->rankToLocalRank[headsUnique[h]];
        if (headsUnique[h] == rank) { comm->collNetUserToDenseRank[rank] = h; break; }
      }
      if (comm->collNetUserToDenseRank[rank] == -1) {
        comm->collNetUserToDenseRank[rank] = __builtin_popcountll(nonHeadMask & ((1ull<<comm->localRank)-1));
      }
      comm->collNetUserToDenseRank[rank] += comm->node*comm->localRanks;
    }
    NCCLCHECK(bootstrapAllGather(comm->bootstrap, comm->collNetUserToDenseRank, sizeof(int)));
    for (int r=0; r < comm->nRanks; r++) {
      comm->collNetDenseToUserRank[comm->collNetUserToDenseRank[r]] = r;
    }

    for (int c = 0; c < comm->collNetChannels; c++) {
      struct mcclChannel* channel = comm->channels + c;
      NCCLCHECKGOTO(initCollnetChannel(comm, c, parent, false), ret, fail);
      for (int h = 0; h < nHeads; h++) {
        const int head = heads[h];
        collNetSetupFail |= mcclTransportCollNetSetup(comm, collNetGraph, channel, head, head, h, collNetRecv);
        if (!collNetSetupFail) collNetSetupFail |= mcclTransportCollNetSetup(comm, collNetGraph, channel, head, head, h, collNetSend);
      }
      // Verify CollNet setup across ranks after trying the first channel
      if (c == 0) {
        NCCLCHECKGOTO(mcclTransportCollNetCheck(comm, collNetSetupFail), ret, fail);
      }
    }
    share = false;
  }

  if (share) {
    memcpy(comm->collNetSupportMatrix, parent->collNetSupportMatrix, sizeof(comm->collNetSupportMatrix));
  } else {
    do {
      /* Initialize all entries in collNetSupportMatrix[redop][type]. Since some
      ranks don't connect to sharp we enable a (redop,type) if any rank claims
      support. */
      const mcclRedOp_t redops[] = {mcclSum, mcclProd, mcclMin, mcclMax};
      uint8_t(*matrix)[4][mcclNumTypes];
      bool isHead = false;
      matrix = nullptr;
      NCCLCHECKGOTO(mcclCalloc(&matrix, comm->nRanks), ret, matrix_end);
      for (int h = 0; h < nHeads; h++) isHead |= (heads[h] == comm->rank);
      if (isHead) {
        for (int ty=0; ty < mcclNumTypes; ty++) {
          for (int i=0; i < 4; i++) {
            int support = 0;
            NCCLCHECKGOTO(collNetReduceSupport(comm, (mcclDataType_t)ty, redops[i], &support), ret, matrix_end);
            // bit 0 = not supported, bit 1 = supported
            matrix[rank][redops[i]][ty] = 1<<(support ? 1 : 0);
          }
        }
      }
      NCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, matrix, sizeof(*matrix)), ret, matrix_end);
      for (int ty=0; ty < mcclNumTypes; ty++) {
        for (int i=0; i < 4; i++) {
          int op = redops[i];
          uint8_t accum = 0;
          for (int r=0; r < comm->nRanks; r++) accum |= matrix[r][op][ty];
          // We support (redop, type) if some rank supports it and no rank doesn't support it
          comm->collNetSupportMatrix[op][ty] = (accum == (1<<1));
        }
      }
    matrix_end:
      free(matrix);
      if (ret != mcclSuccess) goto fail;
    } while (0);
  }

  // Verify CollNet setup across ranks after trying all channels
  NCCLCHECKGOTO(mcclTransportCollNetCheck(comm, collNetSetupFail), ret, fail);
  TRACE(NCCL_INIT, "rank %d Connected inter-node CollNet", rank);

  line[0] = '\0';
  for (int c = 0; c < comm->nChannels; c++) {
    struct mcclTree* chain = &comm->channels[c].collnetChain;
    snprintf(line + strlen(line), 1023 - strlen(line), " [%d] %d->%d->%d",
      c, chain->down[0], rank, chain->up);
  }
  line[1023] = '\0';

  INFO(NCCL_INIT, "Collnet Chains %s", line);
  // Connect Collnet + chain
  for (int c = 0; c < comm->nChannels; c++) {
    struct mcclChannel* channel = comm->channels + c;
    NCCLCHECKGOTO(mcclTransportP2pConnect(comm, c, 1, &channel->collnetChain.up, 1, channel->collnetChain.down, 0), ret, fail);
  }
  NCCLCHECKGOTO(mcclTransportP2pSetup(comm, collNetGraph, 0), ret, fail);
  for (int c = 0; c < comm->nChannels; c++) {
    struct mcclChannel* channel = comm->channels + c;
    NCCLCHECKGOTO(mcclTransportP2pConnect(comm, c, 1, channel->collnetChain.down, 1, &channel->collnetChain.up, 1), ret, fail);
  }
  NCCLCHECKGOTO(mcclTransportP2pSetup(comm, collNetGraph, 1), ret, fail);
  INFO(NCCL_INIT, "Connected collnet + chain");

  // Connect intra-node CollNet + Direct
  for (int c = 0; c < comm->nChannels; c++) {
    struct mcclChannel* channelRecv = comm->channels + c;
    NCCLCHECKGOTO(mcclTransportP2pConnect(comm, c, NCCL_MAX_DIRECT_ARITY, channelRecv->collnetDirect.up, NCCL_MAX_DIRECT_ARITY, channelRecv->collnetDirect.down, 0), ret, fail);
  }
  NCCLCHECKGOTO(mcclTransportP2pSetup(comm, collNetGraph, 0, &highestTransportType0), ret, fail);

  for (int c = 0; c < comm->nChannels; c++) {
    struct mcclChannel* channelSend = comm->channels + c;
    NCCLCHECKGOTO(mcclTransportP2pConnect(comm, c, NCCL_MAX_DIRECT_ARITY, channelSend->collnetDirect.down, NCCL_MAX_DIRECT_ARITY, channelSend->collnetDirect.up, 1), ret, fail);
  }
  NCCLCHECKGOTO(mcclTransportP2pSetup(comm, collNetGraph, 1, &highestTransportType1), ret, fail);

  // Exchange highest intra-node transport type among ranks
  // because we need to know whether all ranks can p2p each other to determine whether we can directly read/write registered user buffer
  comm->intraHighestTransportType = highestTypes[comm->localRank] = highestTransportType0 > highestTransportType1 ? highestTransportType0 : highestTransportType1;
  if (share) {
    comm->intraHighestTransportType = std::max(comm->intraHighestTransportType, parent->intraHighestTransportType);
  }
  NCCLCHECKGOTO(bootstrapIntraNodeAllGather(comm->bootstrap, comm->localRankToRank, comm->localRank, comm->localRanks, highestTypes, sizeof(int)), ret, fail);
  for (int i = 0; i < comm->localRanks; i++) {
    if (highestTypes[i] > comm->intraHighestTransportType)
      comm->intraHighestTransportType = highestTypes[i];
  }

  INFO(NCCL_INIT, "rank %d Connected CollNet", rank);

exit:
  free(infos);
  return ret;
fail:
  mcclTransportCollNetFree(comm);
  comm->collNetSupport = 0;
  goto exit;
}

// MNNVL: Flag to indicate whether to enable Multi-Node NVLink
NCCL_PARAM(MNNVL, "MNNVL", -2);

#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__)) && !defined(MN_MIXED)
static mcclResult_t initCliqueManager(struct mcclComm* comm, mcclUniqueId* commId, bool hasPeerAccess, bool allMetaxLink, int rootPid) {
  mcclResult_t ret = mcclSuccess;
  int rank = comm->rank;
  int nranks = comm->nRanks;
  // [FOR FC] Check if clique-based kernels can be enabled and initialize CliqueManager
  CliqueManager::cliqueMode_t cliqueMode = CliqueManager::CLIQUE_DISABLED;
  if (hasPeerAccess)
  {
    if (comm->intraRanks == nranks)
      cliqueMode = CliqueManager::CLIQUE_SINGLE_PROCESS;
    else
      cliqueMode = CliqueManager::CLIQUE_SINGLE_NODE;
  }
  /* // For now, only enable clique-based kernels on nodes where all GPUs are MetaxLink connected
   * if (!allMetaxLink && !mcclParamCliqueIgnoreTopo())
   * {
   *   INFO(NCCL_INIT, "Disabling clique-based kernels due to topology (ignore with NCCL_ENABLE_FC)");
   *   cliqueMode = CliqueManager::CLIQUE_DISABLED;
   * }
   */

  if (comm->localRanks != comm->nRanks) {
    cliqueMode = CliqueManager::CLIQUE_DISABLED;
  }

  comm->cliqueManager = new CliqueManager(rank, nranks, cliqueMode);
  NCCLCHECK(comm->cliqueManager->Init(commId, rootPid));
  return ret;
}
#endif

static mcclResult_t initTransportsRank(struct mcclComm* comm, struct mcclComm* parent = NULL) {
  // We use 2 AllGathers
  // 1. { peerInfo, comm, compCap}
  // 2. { nChannels, graphInfo, topoRanks }
  mcclResult_t ret = mcclSuccess;
  int rank = comm->rank;
  int nranks = comm->nRanks;
  int nNodes = 1;
  cpu_set_t affinitySave;
  struct mcclTopoGraph ringGraph;
  struct mcclTopoGraph treeGraph;
  struct mcclTopoGraph collNetGraph;
  struct mcclTopoGraph nvlsGraph;
  struct mcclTopoGraph* graphs[] = { &treeGraph, &ringGraph, &collNetGraph, &collNetGraph, &nvlsGraph, &nvlsGraph };

  struct graphInfo {
    int pattern;
    int nChannels;
    int sameChannels;
    float bwIntra;
    float bwInter;
    int typeIntra;
    int typeInter;
  };

  struct allGatherInfo {
    struct graphInfo graphInfo[NCCL_NUM_ALGORITHMS];
    struct mcclTopoRanks topoRanks;
#ifndef MN_MIXED
    int nc;
    bool pivotA2AEnabled;
    bool ll128Enabled;
#endif
  };

  int nChannelsOrig;
  struct allGatherInfo *allGather3Data = NULL;
  struct mcclTopoRanks** allTopoRanks = NULL;
  int *nodesFirstRank = NULL, *nodesTreePatterns = NULL;
  int *rings = NULL;
  int* nvbPeers = NULL;
  struct mcclProxyConnector proxyConn;
  int* pxnPeers = NULL;
  int *topParentLocalRanks = NULL;
  int tpProxyRank;

  int highestTransportType = TRANSPORT_P2P;
  bool needsProxy = false;

#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__)) && defined(MN_MIXED)
  if (mcclParamP2pNetDisable() == 0) {
    WARN("p2pNet must be disabled!!!");
    goto fail;
  }
#endif

  // AllGather1 - begin
  NCCLCHECKGOTO(mcclCalloc(&comm->peerInfo, nranks+1), ret, fail); // Extra rank to represent CollNet root
  NCCLCHECKGOTO(fillInfo(comm, comm->peerInfo+rank, comm->commHash), ret, fail);
  NCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, comm->peerInfo, sizeof(struct mcclPeerInfo)), ret, fail);

  for (int i = 0; i < nranks; i++) {
    if (comm->peerInfo[i].hostHash != comm->peerInfo[rank].hostHash) nNodes++;
    if ((i != rank) &&
        (comm->peerInfo[i].hostHash == comm->peerInfo[rank].hostHash) &&
        (comm->peerInfo[i].busId == comm->peerInfo[rank].busId)) {
      WARN("Duplicate GPU detected : rank %d and rank %d both on CUDA device %lx", rank, i, comm->peerInfo[rank].busId);
      ret = mcclInvalidUsage;
      goto fail;
    }
  }

  // AllGather1 - end

#if CUDART_VERSION >= 11030

// #include <cuda.h>
#include <mcr/mc_runtime.h>
#include "cudawrap.h"

  // MNNVL support
  if (nNodes > 1) {
    int cliqueSize = 0;
    comm->MNNVL = 0;
    // Determine the size of the MNNVL domain/clique
    for (int i = 0; i < nranks; i++) {
      nvmlGpuFabricInfoV_t *fabricInfo1 = &comm->peerInfo[rank].fabricInfo;
      nvmlGpuFabricInfoV_t *fabricInfo2 = &comm->peerInfo[i].fabricInfo;
      // Check that the Fabric state is fully initialized
      if (fabricInfo2->state != NVML_GPU_FABRIC_STATE_COMPLETED) continue;
      // Check that the cluster UUID and cliqueId match in each rank
      // A zero UUID means we don't have MNNVL fabric info - disable MNNVL
      if ((((long *)&fabricInfo2->clusterUuid)[0]|((long *)fabricInfo2->clusterUuid)[1]) == 0) continue;
      if ((memcmp(fabricInfo1->clusterUuid, fabricInfo2->clusterUuid, NVML_GPU_FABRIC_UUID_LEN) == 0) &&
          (fabricInfo1->cliqueId == fabricInfo2->cliqueId)) {
        cliqueSize++;
      }
    }
    // Determine whether this is a MNNVL system
    comm->MNNVL = mcclParamMNNVL() < 0 ? cliqueSize == comm->nRanks : mcclParamMNNVL();
    // MNNVL requires cuMem to be enabled
    if (!mcclCuMemEnable()) comm->MNNVL = 0;
    if (comm->MNNVL) {
      // MNNVL also requires FABRIC handle support
      int cudaDev;
      int flag = 0;
      CUdevice currentDev;
      CUDACHECK(mcGetDevice(&cudaDev));
      CUCHECK(cuDeviceGet(&currentDev, cudaDev));
      // Ignore error if CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED is not supported
      (void) CUPFN(cuDeviceGetAttribute(&flag, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, currentDev));;
      if (!flag)
        comm->MNNVL = 0;
      else
        // Force the handle type to be FABRIC for MNNVL
        mcclCuMemHandleType = CU_MEM_HANDLE_TYPE_FABRIC;
    }
    if (mcclParamMNNVL() == 1 && !comm->MNNVL) {
      WARN("MNNVL is not supported on this system");
      ret = mcclSystemError;
      goto fail;
    }
  }
#endif

  do {
    // Compute intra-process ranks
    int intraProcRank0 = -1, intraProcRank = -1, intraProcRanks = 0;
    for (int i = 0; i < nranks; i++) comm->minCompCap = std::min(comm->minCompCap, comm->peerInfo[rank].cudaCompCap);
    for (int i = 0; i < nranks; i++) comm->maxCompCap = std::max(comm->maxCompCap, comm->peerInfo[rank].cudaCompCap);

    comm->nvlsRegSupport = 1;
    for (int i = 0; i < nranks; i++) {
      if ((comm->peerInfo[i].hostHash == comm->peerInfo[rank].hostHash)
          && (comm->peerInfo[i].pidHash == comm->peerInfo[rank].pidHash)) {
        // Rank is in same process
        if (intraProcRanks == 0) intraProcRank0 = i;
        if (i == rank) intraProcRank = intraProcRanks;
        intraProcRanks++;
        if (intraProcRank0 == rank && rank != i) {
          comm->peerInfo[i].comm->intraNext = comm->intraNext;
          comm->intraNext = comm->peerInfo[i].comm;
        }
      }

      if (comm->nvlsRegSupport) {
        for (int j = i + 1; j < nranks; j++) {
          if (comm->peerInfo[i].hostHash == comm->peerInfo[j].hostHash &&
            comm->peerInfo[i].pidHash == comm->peerInfo[j].pidHash) {
            comm->nvlsRegSupport = 0;
            break;
          }
        }
      }
    }
    TRACE(NCCL_INIT,"pidHash[%d] %lx intraProcRank %d intraProcRanks %d intraProcRank0 %d",
        rank, comm->peerInfo[rank].pidHash, intraProcRank, intraProcRanks, intraProcRank0);
    if (intraProcRank == -1 || intraProcRank0 == -1 || comm->peerInfo[intraProcRank0].comm == NULL) {
      WARN("Failed to determine intra proc ranks rank %d hostHash %lx pidHash %lx intraProcRank %d intraProcRanks %d intraProcRank0 %d",
          rank, comm->peerInfo[rank].hostHash, comm->peerInfo[rank].pidHash,
          intraProcRank, intraProcRanks, intraProcRank0);
      ret = mcclInternalError;
      goto fail;
    }
    #if defined(ENABLE_NPKIT)
    if (intraProcRanks != 1) {
      WARN("NPKit currently does not support more than 1 device per process");
      ret = mcclInternalError;
      goto fail;
    }
    #endif
    struct mcclComm* comm0 = comm->peerInfo[intraProcRank0].comm;
    assert(intraProcRank==0 ? comm==comm0 : true);
    comm->intraComm0 = comm0;
    comm->intraRank = intraProcRank;
    comm->intraRanks = intraProcRanks;
    comm->intraBarrierPhase = 0;
    comm->intraBarrierCounter = 0;
    comm->intraBarrierGate = 0;
  } while(0);

  // Topo detection / System graph creation
  NCCLCHECKGOTO(mcclTopoGetSystem(comm, &comm->topo), ret, fail);
  // save nRanks to mcclTopoSystem as indicator of multi-node
  comm->topo->nRanks = comm->nRanks;
  // init netGdrLevel
  comm->topo->netGdrLevel = -2;
  // init Pivot A2A related fields
  comm->topo->pivotA2AEnabled = false;
  comm->topo->pivotA2ANumBiRings = 0;
  // LL128
  comm->topo->ll128Enabled = false;
  // Topology hint if tree has been defined by model or User
  comm->topo->treeDefined = false;
  // Compute paths between GPUs and NICs
  NCCLCHECKGOTO(mcclTopoComputePaths(comm->topo, comm), ret, fail);
  // Remove inaccessible GPUs and unused NICs
  NCCLCHECKGOTO(mcclTopoTrimSystem(comm->topo, comm), ret, fail);
  // Recompute paths after trimming
  NCCLCHECKGOTO(mcclTopoComputePaths(comm->topo, comm), ret, fail);
  // Init search
  NCCLCHECKGOTO(mcclTopoSearchInit(comm->topo), ret, fail);
  // Print final topology
  NCCLCHECKGOTO(mcclTopoPrint(comm->topo), ret, fail);

  // Set Affinity to a CPU local the our GPU, so that all memory we allocate
  // on the host is local.
  NCCLCHECKGOTO(mcclTopoGetCpuAffinity(comm->topo, comm->rank, &comm->cpuAffinity), ret, fail);
  if (CPU_COUNT(&comm->cpuAffinity)) {
    sched_getaffinity(0, sizeof(cpu_set_t), &affinitySave);
    sched_setaffinity(0, sizeof(cpu_set_t), &comm->cpuAffinity);
  }

  // Determine local CollNet support
  if (collNetSupport(comm)) {
    const char *collNetEnable = mcclGetEnv("NCCL_COLLNET_ENABLE");
    if (collNetEnable != NULL) {
      INFO(NCCL_ALL, "NCCL_COLLNET_ENABLE set by environment to %s.", collNetEnable);
      if (strcmp(collNetEnable, "1") == 0) {
        comm->collNetSupport = 1;
      }
    }
  }

  // Determine local Nvls support
  NCCLCHECK(mcclNvlsInit(comm));

  // [MCCL] Compute hostIdx (based on hostHash)
  {
    comm->topo->nHosts = 0;
    for (int r = 0; r < nranks; r++) {
      int isNewHost = 1;
      // Check if this is the first time this hostname has been used
      for (int i = 0; i < r && isNewHost; i++) {
        if (comm->peerInfo[i].hostHash == comm->peerInfo[r].hostHash) {
          isNewHost = 0;
        }
      }
      if (isNewHost)
      {
        // Check if this is the same hostname associated with this rank
        if (comm->peerInfo[r].hostHash == comm->peerInfo[rank].hostHash)
          comm->topo->hostIdx = comm->topo->nHosts;
        comm->topo->nHosts++;
      }
    }
  }

  // Get rings and trees
  memset(&ringGraph, 0, sizeof(struct mcclTopoGraph));
  ringGraph.id = 0;
  ringGraph.pattern = NCCL_TOPO_PATTERN_RING;
  ringGraph.minChannels = 1;
  ringGraph.maxChannels = MAXCHANNELS/2;
  NCCLCHECKGOTO(mcclTopoCompute(comm->topo, &ringGraph), ret, fail);
  NCCLCHECKGOTO(mcclTopoPrintGraph(comm->topo, &ringGraph), ret, fail);

  memset(&treeGraph, 0, sizeof(struct mcclTopoGraph));
  treeGraph.id = 1;
  treeGraph.pattern = NCCL_TOPO_PATTERN_BALANCED_TREE;
  treeGraph.collNet = 0;
  treeGraph.minChannels = comm->topo->nodes[NET].count != 0 ? 1 : ringGraph.nChannels;
  treeGraph.maxChannels = ringGraph.nChannels;
  NCCLCHECKGOTO(mcclTopoCompute(comm->topo, &treeGraph), ret, fail);
  NCCLCHECKGOTO(mcclTopoPrintGraph(comm->topo, &treeGraph), ret, fail);

  memset(&collNetGraph, 0, sizeof(struct mcclTopoGraph));
  collNetGraph.id = 2;
  collNetGraph.pattern = NCCL_TOPO_PATTERN_TREE;
  collNetGraph.collNet = 1;
  collNetGraph.minChannels = collNetGraph.maxChannels = ringGraph.nChannels;
  if (comm->collNetSupport) {
    NCCLCHECKGOTO(mcclTopoCompute(comm->topo, &collNetGraph), ret, fail);
    NCCLCHECKGOTO(mcclTopoPrintGraph(comm->topo, &collNetGraph), ret, fail);
  }

  memset(&nvlsGraph, 0, sizeof(struct mcclTopoGraph));
  nvlsGraph.id = 3;
  nvlsGraph.pattern = NCCL_TOPO_PATTERN_NVLS;
  nvlsGraph.minChannels = 1;
  nvlsGraph.maxChannels = MAXCHANNELS;
  if (comm->nvlsSupport) {
    NCCLCHECKGOTO(mcclTopoCompute(comm->topo, &nvlsGraph), ret, fail);
    NCCLCHECKGOTO(mcclTopoPrintGraph(comm->topo, &nvlsGraph), ret, fail);
  }

  // Initialize num P2P LL buffers for this communicator
  comm->allocP2pNetLLBuffers = mcclParamAllocP2pNetLLBuffers() == 1;

  if (comm->rank == mcclParamGraphDumpFileRank()) {
    struct mcclTopoGraph* dumpGraphs[4] = { &ringGraph, &treeGraph, &collNetGraph, &nvlsGraph };
    NCCLCHECKGOTO(mcclTopoDumpGraphs(comm->topo, 4, dumpGraphs), ret, fail);
  }

  if ((comm->topo->type & MCCL_TOPO_4P2H_ROME) && (comm->topo->type & MCCL_TOPO_GDR_ALL)) {
    if (mcclParamP2pNetDisable() == 0) {
      if (!(comm->topo->type & MCCL_TOPO_FORCE_INTRA)) comm->p2pNet = 1;
      INFO(NCCL_INIT, "MCCL enabled same node P2P over network");
    }
    else
      INFO(NCCL_INIT, "MCCL force disabled same node P2P over network");
  }

  // AllGather3 - begin
  NCCLCHECKGOTO(mcclCalloc(&allGather3Data, nranks), ret, fail);

  for (int a=0; a<NCCL_NUM_ALGORITHMS; a++) {
    allGather3Data[rank].graphInfo[a].pattern = graphs[a]->pattern;
    allGather3Data[rank].graphInfo[a].nChannels = graphs[a]->nChannels;
    allGather3Data[rank].graphInfo[a].sameChannels = graphs[a]->sameChannels;
    allGather3Data[rank].graphInfo[a].bwIntra = graphs[a]->bwIntra;
    allGather3Data[rank].graphInfo[a].bwInter = graphs[a]->bwInter;
    allGather3Data[rank].graphInfo[a].typeIntra = graphs[a]->typeIntra;
    allGather3Data[rank].graphInfo[a].typeInter = graphs[a]->typeInter;
  }

  comm->nChannels = std::min(treeGraph.nChannels, ringGraph.nChannels);
  NCCLCHECKGOTO(mcclTopoPreset(comm, graphs, &allGather3Data[rank].topoRanks), ret, fail);

  NCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, allGather3Data, sizeof(*allGather3Data)), ret, fail);

  // Determine nNodes, firstRanks, ...
  NCCLCHECKGOTO(mcclCalloc(&nodesFirstRank, nranks), ret, fail);
  NCCLCHECKGOTO(mcclCalloc(&nodesTreePatterns, nranks), ret, fail);
  NCCLCHECKGOTO(mcclCalloc(&comm->rankToNode, comm->nRanks), ret, fail);
  for (int r=0; r<nranks; r++) {
    int node;
    int firstRank = allGather3Data[r].topoRanks.ringRecv[0];
    for (node=0; node<comm->nNodes && nodesFirstRank[node] != firstRank; node++);
    if (node == comm->nNodes) {
      comm->nNodes++;
      nodesFirstRank[node] = firstRank;
      // Record tree pattern of each node as they can be different depending on sm arch
      nodesTreePatterns[node] = allGather3Data[r].graphInfo[NCCL_ALGO_TREE].pattern;
    }
    comm->rankToNode[r] = node;
  }
  // Now that we know nNodes, alloc nodeRanks and compute localRanks for each node
  NCCLCHECKGOTO(mcclCalloc(&comm->nodeRanks, comm->nNodes), ret, fail);
  NCCLCHECKGOTO(mcclCalloc(&comm->rankToLocalRank, comm->nRanks), ret, fail);
  for (int r=0; r<comm->nRanks; r++) {
    int node = comm->rankToNode[r];
    comm->rankToLocalRank[r] = comm->nodeRanks[node].localRanks;
    comm->nodeRanks[node].localRanks++;
  }
  // Allocate ranks arrays for each node
  for (int n=0; n<comm->nNodes; n++) {
    NCCLCHECKGOTO(mcclCalloc(&comm->nodeRanks[n].localRankToRank, comm->nodeRanks[n].localRanks), ret, fail);
    comm->maxLocalRanks = std::max(comm->maxLocalRanks, comm->nodeRanks[n].localRanks);
    comm->nodeRanks[n].localRanks = 0;
  }
  // And fill the ranks arrays
  for (int r=0; r<comm->nRanks; r++) {
    int node = comm->rankToNode[r];
    comm->nodeRanks[node].localRankToRank[comm->nodeRanks[node].localRanks++] = r;
  }
  comm->node = comm->rankToNode[rank];
  comm->localRankToRank = comm->nodeRanks[comm->node].localRankToRank;
  comm->localRank = comm->rankToLocalRank[rank];
  comm->localRanks = comm->nodeRanks[comm->node].localRanks;

  TRACE(NCCL_INIT,"hostHash[%d] %lx localRank %d localRanks %d localRank0 %d",
        rank, comm->peerInfo[rank].hostHash, comm->localRank, comm->localRanks, comm->localRankToRank[0]);
  if (comm->localRank == -1 || comm->localRankToRank[0] == -1 || comm->localRanks == 0) {
    WARN("Failed to determine local ranks rank %d hostHash %lx pidHash %lx localRank %d localRanks %d localRank0 %d",
         rank, comm->peerInfo[rank].hostHash, comm->peerInfo[rank].pidHash,
         comm->localRank, comm->localRanks, comm->localRankToRank[0]);
    ret = mcclInternalError;
    goto fail;
  }

  INFO(NCCL_INIT, "comm %p rank %d nRanks %d nNodes %d localRanks %d localRank %d MNNVL %d",
       comm, rank, comm->nRanks, comm->nNodes, comm->localRanks, comm->localRank, comm->MNNVL);

  nChannelsOrig = comm->nChannels;
  NCCLCHECKGOTO(mcclCalloc(&allTopoRanks, comm->nRanks), ret, fail);
  for (int i=0; i<nranks; i++) {
    allTopoRanks[i] = &allGather3Data[i].topoRanks;
    // Make sure we align all ranks so that the tuning is consistent across ranks
    for (int a=0; a<NCCL_NUM_ALGORITHMS; a++) {
      graphs[a]->nChannels = std::min(allGather3Data[i].graphInfo[a].nChannels, graphs[a]->nChannels);
      graphs[a]->sameChannels = std::min(allGather3Data[i].graphInfo[a].sameChannels, graphs[a]->sameChannels);
      graphs[a]->bwIntra = std::min(allGather3Data[i].graphInfo[a].bwIntra, graphs[a]->bwIntra);
      graphs[a]->bwInter = std::min(allGather3Data[i].graphInfo[a].bwInter, graphs[a]->bwInter);
      graphs[a]->typeIntra = std::max(allGather3Data[i].graphInfo[a].typeIntra, graphs[a]->typeIntra);
      graphs[a]->typeInter = std::max(allGather3Data[i].graphInfo[a].typeInter, graphs[a]->typeInter);
    }
    if (graphs[NCCL_ALGO_COLLNET_CHAIN]->nChannels == 0) comm->collNetSupport = 0;
    if (graphs[NCCL_ALGO_NVLS]->nChannels == 0) comm->nvlsSupport = 0;
  }

  comm->nChannels = treeGraph.nChannels = ringGraph.nChannels =
    (comm->topo->nodes[GPU].count != comm->topo->nRanks && comm->topo->nodes[NET].count)
    ? std::min(treeGraph.nChannels, ringGraph.nChannels) : ringGraph.nChannels;
  if (comm->nChannels < nChannelsOrig) {
    // We started duplicating channels during Preset(), so we need to move the
    // duplicated channels since we have removed some.
    for (int i=0; i<comm->nChannels; i++) memcpy(comm->channels+comm->nChannels+i, comm->channels+nChannelsOrig+i, sizeof(struct mcclChannel));
  }

  // Determine CollNet support after all-gather now that we know nNodes and each node localRanks
  if (comm->collNetSupport == 1) {
    int collNetNodeThreshold = mcclParamCollNetNodeThreshold();
    if (comm->nNodes < collNetNodeThreshold) {
      INFO(NCCL_INIT, "Communicator has %d nodes which is less than CollNet node threshold %d, disabling CollNet", comm->nNodes, collNetNodeThreshold);
      comm->collNetSupport = 0;
    }
    for (int n=0; n<comm->nNodes; n++) {
      if (comm->nodeRanks[n].localRanks > NCCL_MAX_DIRECT_ARITY+1) {
        WARN("CollNet currently only supports up to %d GPUs per node, disabling CollNet", NCCL_MAX_DIRECT_ARITY+1);
        comm->collNetSupport = 0;
        break;
      }
    }
  }

  NCCLCHECKGOTO(mcclCalloc(&rings, nranks*MAXCHANNELS), ret, fail);

  NCCLCHECKGOTO(mcclTopoPostset(comm, nodesFirstRank, nodesTreePatterns, allTopoRanks, rings, graphs), ret, fail);
  if (comm->topo->treeDefined) NCCLCHECK(mcclTreeBasePostset(comm, &treeGraph));

  // AllGather3 - end

  TRACE(NCCL_INIT, "rank %d nranks %d - BUILT %d TREES/RINGS", rank, nranks, comm->nChannels);

  char line[4096];
  line[0]='\0';
  for (int c=0; c<comm->nChannels; c++) {
    struct mcclTree* tree = &comm->channels[c].tree;
    snprintf(line+strlen(line), 2047-strlen(line), " [%d] %d/%d/%d->%d->%d",
        c, tree->down[0], tree->down[1], tree->down[2], rank, tree->up);
    INFO(NCCL_GRAPH, "Ring %d : %d -> %d -> %d comm %p nRanks %02d busId %lx", c, comm->channels[c].ring.prev,
         comm->rank, comm->channels[c].ring.next, comm, comm->nRanks, comm->busId);
  }
  line[4095] = '\0';
  INFO(NCCL_INIT, "Trees%s comm %p nRanks %02d busId %lx", line, comm, comm->nRanks, comm->busId);

  NCCLCHECKGOTO(computeBuffSizes(comm), ret, fail);

  // Compute nChannels per peer for p2p
  NCCLCHECKGOTO(mcclTopoComputeP2pChannels(comm), ret, fail);

  /* until now, all info of comm should be known. We can initialize shared resources and
   * map localRanks to top parent local ranks. NOTE: this shareRes init must be put before
   * all proxy operations. */
  if (comm->sharedRes->owner == comm) {
    comm->sharedRes->tpNLocalRanks = comm->localRanks;
    comm->sharedRes->magic = comm->magic;
    comm->sharedRes->tpNChannels = comm->nChannels;
    comm->sharedRes->tpP2pNChannels = comm->p2pnChannels;
    memcpy(comm->sharedRes->tpRankToLocalRank, comm->rankToLocalRank, sizeof(int) * comm->nRanks);
  }
  NCCLCHECKGOTO(mcclCalloc(&topParentLocalRanks, comm->localRanks), ret, fail);
  for (int i = 0; i < comm->localRanks; ++i) {
    int tpRank = comm->topParentRanks[comm->localRankToRank[i]];
    topParentLocalRanks[i] = comm->sharedRes->tpRankToLocalRank[tpRank];
  }
  comm->topParentLocalRanks = topParentLocalRanks;

  // Launch proxy service thread, after this, the proxy calls can be used.
  if (parent && parent->config.splitShare) {
    comm->proxyState = parent->sharedRes->proxyState;
    mcclAtomicRefCountIncrement(&parent->sharedRes->proxyState->refCount);
  } else {
    NCCLCHECKGOTO(mcclProxyCreate(comm), ret, fail);
  }

  // Connect with prev/next for each ring
  for (int c=0; c<comm->nChannels; c++) {
    struct mcclChannel* channel = comm->channels+c;
    NCCLCHECKGOTO(setupChannel(comm, c, rank, nranks, rings+c*nranks), ret, fail);
    if (comm->nRanks == 1) continue;
    NCCLCHECKGOTO(mcclTransportP2pConnect(comm, c, 1, &channel->ring.prev, 1, &channel->ring.next, 0), ret, fail);
  }
  NCCLCHECKGOTO(mcclTransportP2pSetup(comm, &ringGraph, 0, &highestTransportType, &needsProxy), ret, fail);
  if (ringGraph.nIntraChannels && mcclParamP2pNetDisable() == 0) {
    comm->useIntraNet = 1;
    // Connect NET for intranode use
    for (int c=0; c<comm->nChannels; c++) {
      struct mcclChannel* channel = comm->channels+c;
      if (comm->nRanks == 1) continue;
      NCCLCHECKGOTO(mcclTransportP2pConnect(comm, c, 1, &channel->ring.prev, 1, &channel->ring.next, NCCL_CONN_IDX_P2P_NET), ret, fail);
    }
    NCCLCHECKGOTO(mcclTransportP2pSetup(comm, &ringGraph, NCCL_CONN_IDX_P2P_NET), ret, fail);
  }
  INFO(NCCL_INIT, "Connected all rings comm %p nRanks %02d busId %lx", comm, comm->nRanks, comm->busId);

  // Connect Trees
  for (int c=0; c<comm->nChannels; c++) {
    struct mcclChannel* channel = comm->channels+c;
    if (comm->nRanks == 1) continue;
    NCCLCHECKGOTO(mcclTransportP2pConnect(comm, c, NCCL_MAX_TREE_ARITY, channel->tree.down, 1, &channel->tree.up, 0), ret, fail);
    NCCLCHECKGOTO(mcclTransportP2pConnect(comm, c, 1, &channel->tree.up, NCCL_MAX_TREE_ARITY, channel->tree.down, 0), ret, fail);
  }
  NCCLCHECKGOTO(mcclTransportP2pSetup(comm, &treeGraph, 0, &highestTransportType, &needsProxy), ret, fail);
  INFO(NCCL_INIT, "Connected all trees");

  // Setup NVLS
  NCCLCHECKGOTO(mcclNvlsSetup(comm, parent), ret, fail);
  // And NVLS trees if needed
  if (comm->nvlsSupport && comm->nNodes > 1) {
    for (int c=0; c<comm->nChannels; c++) {
      struct mcclChannel* channel = comm->channels+c;
      NCCLCHECKGOTO(mcclTransportP2pConnect(comm, c, NCCL_MAX_NVLS_TREE_ARITY, channel->nvls.treeDown, 1, &channel->nvls.treeUp, 0), ret, fail);
      NCCLCHECKGOTO(mcclTransportP2pConnect(comm, c, 1, &channel->nvls.treeUp, NCCL_MAX_NVLS_TREE_ARITY, channel->nvls.treeDown, 0), ret, fail);
    }
    NCCLCHECKGOTO(mcclTransportP2pSetup(comm, &nvlsGraph, 0), ret, fail);
    INFO(NCCL_INIT, "Connected NVLS tree");
  }

  // Check if we can setup CollNet
  if (comm->collNetSupport > 0) collNetTrySetup(comm, parent, &collNetGraph);

  TRACE(NCCL_INIT, "rank %d nranks %d - CONNECTED %d RINGS AND TREES", rank, nranks, comm->nChannels);

  // Compute time models for algorithm and protocol combinations
  NCCLCHECKGOTO(mcclTopoTuneModel(comm, comm->minCompCap, comm->maxCompCap, graphs), ret, fail);

  INFO(NCCL_INIT, "%d coll channels, %d collnet channels, %d nvls channels, %d p2p channels, %d p2p channels per peer", comm->nChannels, comm->collNetChannels, comm->nvlsChannels, comm->p2pnChannels, comm->p2pnChannelsPerPeer);

  do { // Setup p2p structures in comm->tasks
    struct mcclTasks* tasks = &comm->tasks;
    int node = comm->node;
    int nNodes = comm->nNodes;
    struct mcclNodeRanks *nodeRanks = comm->nodeRanks;
    int localRank = comm->localRank;
    // We want to fuse along node boundaries. Make sure nsteps is a multiple or divides 8.
    int steps = ALIGN_POWER(comm->maxLocalRanks, NCCL_MAX_WORK_ELEMENTS_P2P/2);
    tasks->p2pOrderSteps = comm->nNodes * steps;
    tasks->peers = mcclMemoryStackAlloc<mcclTasks::Peer>(&comm->memPermanent, tasks->p2pOrderSteps);
    tasks->p2pSendOrder = mcclMemoryStackAlloc<int>(&comm->memPermanent, tasks->p2pOrderSteps);
    tasks->p2pRecvOrder = mcclMemoryStackAlloc<int>(&comm->memPermanent, tasks->p2pOrderSteps);
    int i=0;
    // schedule delta 0, +1, -1, +2, -2, ...
    // also make sure we don't do 0 twice, nor +n/2 and -n/2 if n is even.
    for (int d=0; d <= nNodes/4; d++) {
      int deltas[4] = { d, (nNodes-d)%nNodes, nNodes/2-d, (nNodes-(nNodes/2-d))%nNodes };
      int index = 0;
      int delta = deltas[index];
    sched_delta:
      int recvNode = (node+nNodes-delta)%nNodes;
      int sendNode = (node+delta)%nNodes;
      for (int step=0; step < steps; step++) {
        int recvIndex = (localRank-step+steps)%steps;
        int recvRank = recvIndex < nodeRanks[recvNode].localRanks ? nodeRanks[recvNode].localRankToRank[recvIndex] : -1;
        tasks->p2pRecvOrder[i] = recvRank;
        int sendIndex = (localRank+step)%steps;
        int sendRank = sendIndex < nodeRanks[sendNode].localRanks ? nodeRanks[sendNode].localRankToRank[sendIndex] : -1;
        tasks->p2pSendOrder[i] = sendRank;
        i++;
      }
      index++;
      if (index == 1 && deltas[1] == deltas[0]) index++;
      if (index == 2 && deltas[2] == deltas[0]) index++;
      if (index == 3 && deltas[3] == deltas[2]) index++;
      if (index == 3 && deltas[3] == deltas[1]) index++;
      if (index < 4) {
        delta = deltas[index];
        goto sched_delta;
      }
    }
    assert(i == tasks->p2pOrderSteps);
  } while (0);

  if (mcclParamNvbPreconnect()) {
    // Connect p2p when using NVB path
    int nvbNpeers;
    NCCLCHECKGOTO(mcclTopoGetNvbGpus(comm->topo, comm->rank, &nvbNpeers, &nvbPeers), ret, fail);
    for (int r=0; r<nvbNpeers; r++) {
      int peer = nvbPeers[r];
      int channelId;
      for (int c=0; c<comm->p2pnChannelsPerPeer; c++) {
        NCCLCHECKGOTO(mcclChannelCompute(comm, peer, c, mcclFuncSend, &channelId), ret, fail);
        if (comm->channels[channelId].peers[peer]->send[1].connected == 0) {
          comm->connectSend[peer] |= (1UL<<channelId);
        }
      }
      for (int c=0; c<comm->p2pnChannelsPerPeer; c++) {
        NCCLCHECKGOTO(mcclChannelCompute(comm, peer, c, mcclFuncRecv, &channelId), ret, fail);
        if (comm->channels[channelId].peers[peer]->recv[1].connected == 0) {
          comm->connectRecv[peer] |= (1UL<<channelId);
        }
      }
    }

    NCCLCHECKGOTO(mcclTransportP2pSetup(comm, NULL, 1), ret, fail);
  }

  // Connect to local net proxy
  tpProxyRank = comm->topParentRanks[comm->rank];
  NCCLCHECKGOTO(mcclProxyConnect(comm, TRANSPORT_NET, 1, tpProxyRank, &proxyConn), ret, fail);
  NCCLCHECKGOTO(mcclProxyCallBlocking(comm, &proxyConn, mcclProxyMsgSharedInit, &comm->p2pnChannels, sizeof(int), NULL, 0), ret, fail);

  // Then to remote ones when using PXN
  if (mcclPxnDisable(comm) == 0) {
    int nranks;
    NCCLCHECKGOTO(mcclTopoGetPxnRanks(comm, &pxnPeers, &nranks), ret, fail);
    for (int r=0; r<nranks; r++) {
      tpProxyRank = comm->topParentRanks[pxnPeers[r]];
      NCCLCHECKGOTO(mcclProxyConnect(comm, TRANSPORT_NET, 1, tpProxyRank, &proxyConn), ret, fail);
      NCCLCHECKGOTO(mcclProxyCallBlocking(comm, &proxyConn, mcclProxyMsgSharedInit, &comm->p2pnChannels, sizeof(int), NULL, 0), ret, fail);
    }
  }

  if (comm->intraRank == 0) { // Load mcclParamLaunchMode
    const char* str = mcclGetEnv("NCCL_LAUNCH_MODE");
    enum mcclLaunchMode mode, modeOld;
    if (str && strcasecmp(str, "GROUP") == 0) {
      mode = mcclLaunchModeGroup;
    } else {
      mode = mcclLaunchModeParallel;
    }
    // In theory we could be racing with other communicators not associated with
    // this one if the user is connecting to multiple mcclUniqueId's concurrently.
    modeOld = __atomic_exchange_n(&mcclParamLaunchMode, mode, __ATOMIC_RELAXED);
    if (modeOld == mcclLaunchModeInvalid && str && str[0]!='\0') {
      INFO(NCCL_ENV, "NCCL_LAUNCH_MODE set by environment to %s", mode == mcclLaunchModeParallel ? "PARALLEL" : "GROUP");
    }
  }

  // Call devCommSetup before the last barrier, making sure we don't have a thread running in front and starting to
  // launch NCCL kernels before all cuda mem allocation is complete. That could cause a deadlock.
  NCCLCHECKGOTO(devCommSetup(comm), ret, fail);

  /* Local intra-node barrier */
  NCCLCHECKGOTO(bootstrapBarrier(comm->bootstrap, comm->localRankToRank, comm->localRank, comm->localRanks, comm->localRankToRank[0]), ret, fail);

  // We should have allocated all buffers, collective fifos, ... we can
  // restore the affinity.
  TRACE(NCCL_INIT, "rank %d nranks %d - DONE", rank, nranks);

exit:
  if (CPU_COUNT(&comm->cpuAffinity)) sched_setaffinity(0, sizeof(cpu_set_t), &affinitySave);
  /* If split resource is shared, we are not able to unlink the proxy ops pool here since the child comm can
   * attach the proxy ops pool of parent at any time; otherwise, unlink it here to make sure the pool will be
   * properly cleaned up. */
  if (comm->sharedRes->owner == comm && !comm->config.splitShare && ret == mcclSuccess) mcclProxyShmUnlink(comm);
  free(allTopoRanks);
  free(nodesTreePatterns);
  free(nodesFirstRank);
  free(allGather3Data);
  free(rings);
  free(nvbPeers);
  free(pxnPeers);
  return ret;
fail:
  goto exit;
}

#ifdef USE_INDIRECT_FUNCTION_CALL
NCCL_PARAM(SetStackSize, "SET_STACK_SIZE", 1);
#else
NCCL_PARAM(SetStackSize, "SET_STACK_SIZE", 0);
#endif
MCCL_PARAM(StackSizeOverride, "STACK_SIZE_OVERRIDE", 0);

NCCL_PARAM(CGAClusterSize, "CGA_CLUSTER_SIZE", NCCL_CONFIG_UNDEF_INT);
// Match config max/minCTAs
NCCL_PARAM(MaxCTAs, "MAX_CTAS", NCCL_CONFIG_UNDEF_INT);
NCCL_PARAM(MinCTAs, "MIN_CTAS", NCCL_CONFIG_UNDEF_INT);
#define NCCL_MAX_CGA_CLUSTER_SIZE 8

struct mcclCommInitRankAsyncJob {
  struct mcclAsyncJob base;
  struct mcclComm* comm;
  struct mcclComm** newcomm;
  int cudaDev;
  // For mcclCommInitRank
  int nranks, myrank;
  mcclUniqueId commId;
  // for mcclCommSplit
  struct mcclComm* parent;
  int color, key;
};

struct mcclCommFinalizeAsyncJob {
  struct mcclAsyncJob base;
  mcclComm_t comm;
};

NCCL_PARAM(CommSplitShareResources, "COMM_SPLIT_SHARE_RESOURCES", NCCL_CONFIG_UNDEF_INT);

static mcclResult_t commGetSplitInfo(struct mcclComm* comm, struct mcclComm* parent, int color, int key, int* nRanksRet, int* myRankRet, int* parentRanksRet) {
  int* colors = NULL;
  int* keys = NULL;
  int nRanks = 0, myRank = 0;
  mcclResult_t ret = mcclSuccess;

  NCCLCHECKGOTO(mcclCalloc(&colors, parent->nRanks), ret, fail);
  NCCLCHECKGOTO(mcclCalloc(&keys, parent->nRanks), ret, fail);

  // Compute nRanks, my rank and the ranks (of the original comm) before and after me
  colors[parent->rank] = color;
  keys[parent->rank] = key;
  NCCLCHECKGOTO(bootstrapAllGather(parent->bootstrap, colors, sizeof(int)), ret, fail);
  NCCLCHECKGOTO(bootstrapAllGather(parent->bootstrap, keys, sizeof(int)), ret, fail);

  // Negative color does not create a new comm. Return now.
  if (color == NCCL_SPLIT_NOCOLOR) goto exit;

  memset(parentRanksRet, 0xff, sizeof(int) * parent->nRanks);
  for (int i = 0; i < parent->nRanks; i++) {
    if (colors[i] != color) continue;
    // Find where to insert this rank
    int insert = 0;
    while (insert < nRanks && keys[parentRanksRet[insert]] <= keys[i]) insert++;
    // Shift ranks by one after insert
    for (int r = nRanks; r > insert; r--) parentRanksRet[r] = parentRanksRet[r - 1];
    // Insert our rank
    parentRanksRet[insert] = i;
    nRanks++;
  }

  for (int i = 0; i < nRanks; i++) {
    if (parentRanksRet[i] == parent->rank) myRank = i;
  }

  *nRanksRet = nRanks;
  *myRankRet = myRank;

exit:
  free(colors);
  free(keys);
  return ret;
fail:
  goto exit;
}

static mcclResult_t mcclCommInitRankFunc(struct mcclAsyncJob* job_) {
  struct mcclCommInitRankAsyncJob* job = (struct mcclCommInitRankAsyncJob*)job_;
  mcclComm_t comm = job->comm;
  mcclResult_t res = mcclSuccess;
  int archMajor, archMinor;
  size_t maxLocalSizeBytes = 0;
  int cudaDev = job->cudaDev;
  int* parentRanks = NULL;
  int cudaArch;
  int64_t stackSize;
  mcDeviceProp_t devProp;

  CUDACHECKGOTO(mcSetDevice(cudaDev), res, fail);

  CUDACHECKGOTO(mcDeviceGetAttribute(&archMajor, mcDeviceAttributeComputeCapabilityMajor, cudaDev), res, fail);
  CUDACHECKGOTO(mcDeviceGetAttribute(&archMinor, mcDeviceAttributeComputeCapabilityMinor, cudaDev), res, fail);
  cudaArch = 100*archMajor + 10*archMinor;

  NCCLCHECK(mcclInitKernelsForDevice(cudaArch, &maxLocalSizeBytes));
  // Set the maximum kernel stack size of all kernels to avoid
  // a CUDA memory reconfig on load (c.f. NVSHMEM issue)
#ifdef USE_INDIRECT_FUNCTION_CALL
  CUDACHECK(mcGetDeviceProperties(&devProp, 0));
  if (mcclParamSetStackSize() == 1) {
    stackSize = mcclParamStackSizeOverride() ? mcclParamStackSizeOverride() : maxLocalSizeBytes;
    stackSize = 1024;
    if (stackSize == 0) {
      // if (IsArchMatch(devProp.mxArchName,"gfx906"))
        stackSize = 1024;
      // else
      //   stackSize = 512;
    }
    INFO(NCCL_INIT, "Setting cudaLimitStackSize to %zi maxLocalSizeBytes %zi", stackSize, maxLocalSizeBytes);
    CUDACHECKIGNORE(mcDeviceSetLimit(mcLimitStackSize, stackSize));
  }
#endif

  if (job->parent) {
    NCCLCHECKGOTO(mcclCalloc(&parentRanks, job->parent->nRanks), res, fail);
    NCCLCHECKGOTO(commGetSplitInfo(comm, job->parent, job->color, job->key, &job->nranks, &job->myrank, parentRanks), res, fail);
    // Negative color does not create a new comm object. We needed to take part in the allgather, but we're done now.
    if (job->color == NCCL_SPLIT_NOCOLOR) goto exit;
    snprintf((char*)&job->commId, sizeof(job->commId), "%016lx-%d", job->parent->commHash, job->color);
    NCCLCHECKGOTO(commAlloc(comm, job->parent, job->nranks, job->myrank), res, fail);
    NCCLCHECKGOTO(bootstrapSplit((struct mcclBootstrapHandle*)&job->commId, comm, job->parent, job->color, job->key, parentRanks), res, fail);
  } else {
    NCCLCHECKGOTO(commAlloc(comm, NULL, job->nranks, job->myrank), res, fail);
#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__)) && !defined(MN_MIXED)
    // [FOR FC]
    int rootPid;
    NCCLCHECKGOTO(bootstrapInit((struct mcclBootstrapHandle*)&job->commId, comm, &rootPid), res, fail);
#else
    NCCLCHECKGOTO(bootstrapInit((struct mcclBootstrapHandle*)&job->commId, comm), res, fail);
#endif
  }

  comm->cudaArch = cudaArch;
  comm->commHash = getHash(job->commId.internal, NCCL_UNIQUE_ID_BYTES);

  INFO(NCCL_INIT,"comm %p rank %d nranks %d cudaDev %d busId %lx commId 0x%llx - Init START", comm, comm->rank, comm->nRanks, comm->cudaDev, comm->busId, (unsigned long long)hashUniqueId(job->commId));

  NCCLCHECKGOTO(initTransportsRank(comm, job->parent), res, fail);

  NCCLCHECKGOTO(mcclLoadTunerPlugin(&comm->tuner), res, fail);
  if (comm->tuner) {
    NCCLCHECK(comm->tuner->init(comm->nRanks, comm->nNodes, mcclDebugLog));
  }

  // update communicator state
  comm->initState = mcclSuccess;

  // Trace this call for replay tool
  if (job->parent) {
    /* unlink child abort flag. */
    __atomic_store_n(&job->parent->childAbortFlag, NULL, __ATOMIC_RELEASE);
    TRACE_CALL("mcclCommSplit(%p, %d, %d, %p, %d, %d)",
                job->parent, job->color, job->key, comm, comm->rank, comm->nRanks);
  } else {
    TRACE_CALL("mcclCommInitRank(%p, %d, 0x%llx, %d, %d)",
                comm, comm->nRanks, (unsigned long long)hashUniqueId(job->commId), comm->rank, comm->cudaDev);
  }


  INFO(NCCL_INIT,"comm %p rank %d nranks %d cudaDev %d busId %lx commId 0x%llx localSize %zi used %ld bytes - Init COMPLETE", comm, comm->rank, comm->nRanks, comm->cudaDev, comm->busId, (unsigned long long)hashUniqueId(job->commId), maxLocalSizeBytes, allocTracker[comm->cudaDev].totalAllocSize);
exit:
  if (job->newcomm) {
    /* assign it to user pointer. */
    __atomic_store_n(job->newcomm, comm, __ATOMIC_RELEASE);
  }
  free(parentRanks);
  return res;
fail:
  comm->initState = res;
  goto exit;
}

#define NCCL_CONFIG_DEFAULT(config, field, undef, defvalue, fieldStr, format) \
  if (config->field == undef) { \
    config->field = defvalue; \
  } else { \
    INFO(NCCL_ENV, "Comm config " fieldStr " set to " format, config->field); \
  }

static mcclResult_t envConfigOverride(mcclComm_t comm) {
  mcclResult_t ret = mcclSuccess;
  const char* tmpNetName = comm->config.netName;
  const char* envNetName;
  int blockingEnv;
  int cgaClusterSizeEnv;
  int minCTAsEnv;
  int maxCTAsEnv;
  int splitShareEnv;

  /* override configuration from env variable. */
  blockingEnv = mcclParamCommBlocking();
  if (blockingEnv == 0 || blockingEnv == 1)
    comm->config.blocking = blockingEnv;

  cgaClusterSizeEnv = mcclParamCGAClusterSize();
  if (0 <= cgaClusterSizeEnv && cgaClusterSizeEnv <= NCCL_MAX_CGA_CLUSTER_SIZE) {
    comm->config.cgaClusterSize = cgaClusterSizeEnv;
  } else if (cgaClusterSizeEnv > NCCL_MAX_CGA_CLUSTER_SIZE) {
    WARN("NCCL_CGA_CLUSTER_SIZE value %d is too big. Limiting value to %d.", cgaClusterSizeEnv, NCCL_MAX_CGA_CLUSTER_SIZE);
    comm->config.cgaClusterSize = NCCL_MAX_CGA_CLUSTER_SIZE;
  }

  minCTAsEnv = mcclParamMinCTAs();
  if (minCTAsEnv != NCCL_CONFIG_UNDEF_INT) {
    comm->config.minCTAs = minCTAsEnv;
  }

  maxCTAsEnv = mcclParamMaxCTAs();
  if (maxCTAsEnv != NCCL_CONFIG_UNDEF_INT) {
    comm->config.maxCTAs = maxCTAsEnv;
  }

  envNetName = mcclGetEnv("NCCL_NET");
  if (envNetName)
    tmpNetName = envNetName;
  if (tmpNetName != NULL) {
    int netNameLen = strlen(tmpNetName) + 1;
    comm->config.netName = (char*)malloc(netNameLen);
    memcpy((void*)comm->config.netName, tmpNetName, netNameLen);
  } else {
    comm->config.netName = NULL;
  }

  splitShareEnv = mcclParamCommSplitShareResources();
  if (splitShareEnv != NCCL_CONFIG_UNDEF_INT) {
    comm->config.splitShare = splitShareEnv;
  }

  /* cap channels if needed */
  if (comm->config.minCTAs > MAXCHANNELS) {
    WARN("minCTAs %d is larger than #channels upper limit %d, cap it to %d", comm->config.minCTAs, MAXCHANNELS, MAXCHANNELS);
    comm->config.minCTAs = MAXCHANNELS;
  }

  if (comm->config.maxCTAs > MAXCHANNELS) {
    WARN("maxCTAs %d is larger than #channels upper limit %d, cap it to %d", comm->config.maxCTAs, MAXCHANNELS, MAXCHANNELS);
    comm->config.maxCTAs = MAXCHANNELS;
  }

  if (comm->config.minCTAs > comm->config.maxCTAs) {
    WARN("minCTAs %d is larger than maxCTAs %d, set both to %d", comm->config.minCTAs, comm->config.maxCTAs, comm->config.maxCTAs);
    comm->config.minCTAs = comm->config.maxCTAs;
  }

  if (comm->config.splitShare != 1 && comm->config.splitShare != 0) {
    WARN("splitShare %d is not a valid value 0/1, set it to 0\n", comm->config.splitShare);
    comm->config.splitShare = 0;
  }

  return ret;
}

static mcclResult_t copyCommConfig(mcclComm_t childComm, mcclComm_t parnet) {
  memcpy(&childComm->config, &parnet->config, sizeof(mcclConfig_t));
  NCCLCHECK(envConfigOverride(childComm));
  return mcclSuccess;
}

static mcclResult_t parseCommConfig(mcclComm_t comm, mcclConfig_t *config) {
  mcclResult_t ret = mcclSuccess;
  /* config must not be NULL in this function */
  mcclConfig_t defaultConfig = NCCL_CONFIG_INITIALIZER;
  mcclConfig_t internalConfig = NCCL_CONFIG_INITIALIZER;
  mcclConfig_t *internalConfigPtr;
  size_t realSize;

  internalConfigPtr = &internalConfig;
  if (config) {
    memcpy((void*)&realSize, (void*)config, sizeof(size_t));
    realSize = realSize > sizeof(mcclConfig_t) ? sizeof(mcclConfig_t) : realSize;
    memcpy((void*)internalConfigPtr, (void*)config, realSize);
    if (internalConfigPtr->magic != 0xcafebeef) {
      WARN("mcclConfig_t argument not initialized via NCCL_CONFIG_INITIALIZER");
      ret = mcclInvalidArgument;
      goto fail;
    }

    /* check version. */
    if (internalConfigPtr->version < NCCL_VERSION(2, 14, 0)) {
      internalConfigPtr->blocking = defaultConfig.blocking;
    }

    if (internalConfigPtr->version < NCCL_VERSION(2, 17, 0)) {
      internalConfigPtr->cgaClusterSize = defaultConfig.cgaClusterSize;
      internalConfigPtr->minCTAs = defaultConfig.minCTAs;
      internalConfigPtr->maxCTAs = defaultConfig.maxCTAs;
      internalConfigPtr->netName = defaultConfig.netName;
    }
  }

  /* check input config attributes, -1 means user-undefined and we should use default value from NCCL. */
  if (internalConfigPtr->blocking != NCCL_CONFIG_UNDEF_INT && internalConfigPtr->blocking != 0 && internalConfigPtr->blocking != 1) {
    WARN("Invalid config blocking attribute value %d", internalConfigPtr->blocking);
    ret = mcclInvalidArgument;
    goto fail;
  }

  if (internalConfigPtr->cgaClusterSize != NCCL_CONFIG_UNDEF_INT && internalConfigPtr->cgaClusterSize < 0) {
    WARN("Invalid config cgaClusterSize attribute value %d", internalConfigPtr->cgaClusterSize);
    ret = mcclInvalidArgument;
    goto fail;
  }

  if ((internalConfigPtr->minCTAs != NCCL_CONFIG_UNDEF_INT &&
    internalConfigPtr->minCTAs <= 0) ||
    (internalConfigPtr->maxCTAs != NCCL_CONFIG_UNDEF_INT &&
      internalConfigPtr->maxCTAs <= 0) ||
    (internalConfigPtr->minCTAs > internalConfigPtr->maxCTAs)) {
    WARN("Invalid config min/max channels attribute value %d/%d", internalConfigPtr->minCTAs, internalConfigPtr->maxCTAs);
    ret = mcclInvalidArgument;
    goto fail;
  }

  if (internalConfigPtr->splitShare != NCCL_CONFIG_UNDEF_INT && internalConfigPtr->splitShare != 0 && internalConfigPtr->splitShare != 1) {
    WARN("Invalid config splitShare attribute value %d", internalConfigPtr->splitShare);
    ret = mcclInvalidArgument;
    goto fail;
  }

  /* default config value can be tuned on different platform. */
  NCCL_CONFIG_DEFAULT(internalConfigPtr, blocking, NCCL_CONFIG_UNDEF_INT, 1, "Blocking", "%d");
  NCCL_CONFIG_DEFAULT(internalConfigPtr, cgaClusterSize, NCCL_CONFIG_UNDEF_INT, 4, "CGA cluster size", "%d");
  NCCL_CONFIG_DEFAULT(internalConfigPtr, minCTAs, NCCL_CONFIG_UNDEF_INT, 1, "Min CTAs", "%d");
  NCCL_CONFIG_DEFAULT(internalConfigPtr, maxCTAs, NCCL_CONFIG_UNDEF_INT, MAXCHANNELS, "Max CTAs", "%d");
  NCCL_CONFIG_DEFAULT(internalConfigPtr, netName, NCCL_CONFIG_UNDEF_PTR, NULL, "Net name", "%s");
  NCCL_CONFIG_DEFAULT(internalConfigPtr, splitShare, NCCL_CONFIG_UNDEF_INT, 0, "Split share", "%d");

  /* assign config to communicator */
  comm->config.blocking = internalConfigPtr->blocking;
  comm->config.cgaClusterSize = internalConfigPtr->cgaClusterSize;
  comm->config.minCTAs = internalConfigPtr->minCTAs;
  comm->config.maxCTAs = internalConfigPtr->maxCTAs;
  comm->config.netName = internalConfigPtr->netName;
  comm->config.splitShare = internalConfigPtr->splitShare;

  NCCLCHECKGOTO(envConfigOverride(comm), ret, fail);

exit:
  return ret;
fail:
  goto exit;
}

static mcclResult_t mcclCommInitRankDev(mcclComm_t* newcomm, int nranks, mcclUniqueId commId, int myrank, int cudaDev, mcclConfig_t *config) {
  mcclResult_t res = mcclSuccess;
  mcclComm_t comm = NULL;
  struct mcclCommInitRankAsyncJob *job = NULL;
  const char* env = mcclGetEnv("NCCL_COMM_ID");
  if (env && myrank == 0) {
    INFO(NCCL_ENV, "NCCL_COMM_ID set by environment to %s", env);
    NCCLCHECKGOTO(bootstrapCreateRoot((struct mcclBootstrapHandle*)&commId, true), res, fail);
  }

  NCCLCHECKGOTO(mcclInit(), res, fail);
  if (myrank == 0) showVersion();

  memset(allocTracker+cudaDev, 0, sizeof(struct allocationTracker));
  // Make sure the CUDA runtime is initialized.
  CUDACHECKGOTO(mcFree(NULL), res, fail);

  NCCLCHECKGOTO(PtrCheck(newcomm, "CommInitRank", "newcomm"), res, fail);
  NCCLCHECKGOTO(PtrCheck(config, "CommInitRank", "config"), res, fail);
  if (nranks < 1 || myrank < 0 || myrank >= nranks) {
    WARN("Invalid rank requested : %d/%d", myrank, nranks);
    res = mcclInvalidArgument;
    goto fail;
  }

  NCCLCHECKGOTO(mcclCalloc(&comm, 1), res, fail);
  NCCLCHECKGOTO(mcclCudaHostCalloc((uint32_t**)&comm->abortFlag, 1), res, fail);
  NCCLCHECKGOTO(mcclCalloc((uint32_t**)&comm->abortFlagRefCount, 1), res, fail);
  *comm->abortFlagRefCount = 1;
  NCCLCHECKGOTO(parseCommConfig(comm, config), res, fail);
  /* start with mcclInternalError and will be changed to mcclSuccess if init succeeds. */
  comm->initState = mcclInternalError;
  *newcomm = comm;

  NCCLCHECKGOTO(mcclCalloc(&job, 1), res, fail);
  job->comm = comm;
  job->nranks = nranks;
  job->commId = commId; // C++ struct assignment
  job->myrank = myrank;
  job->cudaDev = cudaDev;
  NCCLCHECKGOTO(mcclAsyncLaunch(&job->base, mcclCommInitRankFunc, NULL, free, comm), res, fail);

exit:
  return mcclGroupErrCheck(res);
fail:
  if (comm) {
    if (comm->abortFlag) mcclCudaHostFree((void *)comm->abortFlag);
    if (comm->abortFlagRefCount) free(comm->abortFlagRefCount);
    free(comm);
  }
  if (newcomm) *newcomm = NULL;
  goto exit;
}

struct NvtxParamsCommInitRank
{
  int rank;
  int nranks;
  int cudaDev;
};
constexpr nvtxPayloadSchemaEntry_t CommInitRankSchema[] = {
  {0, NVTX_PAYLOAD_ENTRY_TYPE_INT, "Rank"},
  {0, NVTX_PAYLOAD_ENTRY_TYPE_INT, "No. of ranks", nullptr, 0, offsetof(NvtxParamsCommInitRank, nranks)},
  {0, NVTX_PAYLOAD_ENTRY_TYPE_INT, "CUDA device", nullptr, 0, offsetof(NvtxParamsCommInitRank, cudaDev)},
};

NCCL_API(mcclResult_t, mcclCommInitRank, mcclComm_t* newcomm, int nranks, mcclUniqueId commId, int myrank);
mcclResult_t mcclCommInitRank(mcclComm_t* newcomm, int nranks, mcclUniqueId commId, int myrank) {
  // Load the CUDA driver and dlsym hooks (can fail on old drivers)
  mcclMacaLibraryInit();

  int cudaDev;
  mcclConfig_t config = NCCL_CONFIG_INITIALIZER;
  CUDACHECK(mcGetDevice(&cudaDev));

  NvtxParamsCommInitRank payload{myrank, nranks, cudaDev};
  NVTX3_FUNC_WITH_PARAMS(CommInitRank, CommInitRankSchema, payload)

  NCCLCHECK(mcclCommInitRankDev(newcomm, nranks, commId, myrank, cudaDev, &config));
  return mcclSuccess;
}

NCCL_API(mcclResult_t, mcclCommInitAll, mcclComm_t* comms, int ndev, const int* devlist);
mcclResult_t mcclCommInitAll(mcclComm_t* comms, int ndev, const int* devlist) {
  mcclResult_t ret = mcclSuccess;
  int totalnDev;
  int *gpuFlags = NULL;
  mcclConfig_t config = NCCL_CONFIG_INITIALIZER;

  constexpr nvtxPayloadSchemaEntry_t CommInitAllSchema[] = {
    {0, NVTX_PAYLOAD_ENTRY_TYPE_INT, "No. of devices"}
  };
  NVTX3_FUNC_WITH_PARAMS(CommInitAll, CommInitAllSchema, ndev)

  // Load the CUDA driver and dlsym hooks (can fail on old drivers)
  mcclMacaLibraryInit();

  NCCLCHECKGOTO(PtrCheck(comms, "CommInitAll", "comms"), ret, fail);
  if (ndev < 0) {
    WARN("Invalid device count requested : %d", ndev);
    ret = mcclInvalidArgument;
    goto fail;
  }

  CUDACHECKGOTO(mcGetDeviceCount(&totalnDev), ret, fail);
  if (devlist) {
    NCCLCHECKGOTO(mcclCalloc(&gpuFlags, totalnDev), ret, fail);
    for (int i = 0; i < ndev; ++i) {
      /* invalid device check. */
      if (devlist[i] < 0 || devlist[i] >= totalnDev) {
        ret = mcclUnhandledCudaError;
        goto fail;
      }

      /* duplicate device check. */
      if (gpuFlags[devlist[i]] != 0) {
        ret = mcclInvalidUsage;
        goto fail;
      }

      gpuFlags[devlist[i]] = 1;
    }
    free(gpuFlags);
    gpuFlags = nullptr;
  }

  mcclUniqueId uniqueId;
  NCCLCHECKGOTO(mcclGetUniqueId(&uniqueId), ret, fail);
  NCCLCHECKGOTO(mcclGroupStart(), ret, fail);
  for (int i=0; i<ndev; i++) {
    // Ignore return codes .. we need to call mcclGroupEnd to clean up anyway
    mcclCommInitRankDev(comms+i, ndev, uniqueId, i, devlist ? devlist[i] : i, &config);
  }
  NCCLCHECKGOTO(mcclGroupEnd(), ret, fail);

fail:
  free(gpuFlags);
  return ret;
}

mcclResult_t mcclCommSetAsyncError(mcclComm_t comm, mcclResult_t nextState) {
  if (nextState < 0 || nextState >= mcclNumResults || comm == NULL) {
    WARN("mcclCommSetAsyncError: error comm %p sets state %d", comm, nextState);
    return mcclInvalidArgument;
  }

  __atomic_store_n(&comm->asyncResult, nextState, __ATOMIC_RELEASE);
  return mcclSuccess;
}

NCCL_API(mcclResult_t, mcclCommInitRankConfig, mcclComm_t* comm, int nranks, mcclUniqueId commId, int myrank, mcclConfig_t *config);
mcclResult_t mcclCommInitRankConfig(mcclComm_t *newcomm, int nranks, mcclUniqueId commId, int myrank, mcclConfig_t *config) {
  NVTX3_FUNC_RANGE_IN(mccl_domain);
  
  int cudaDev;
  mcclResult_t ret = mcclSuccess;
  mcclConfig_t internalConfig = NCCL_CONFIG_INITIALIZER;
  mcclConfig_t *internalConfigPtr = NULL;
  NCCLCHECK(mcclGroupStartInternal());

  mcclMacaLibraryInit();
  CUDACHECKGOTO(mcGetDevice(&cudaDev), ret, fail);

  if (config == NULL)
    internalConfigPtr = &internalConfig;
  else
    internalConfigPtr = config;
  NCCLCHECKGOTO(mcclCommInitRankDev(newcomm, nranks, commId, myrank, cudaDev, internalConfigPtr), ret, fail);

exit:
  mcclGroupErrCheck(ret);
  NCCLCHECK(mcclGroupEndInternal());
  if (newcomm && *newcomm && !(*newcomm)->config.blocking) (void) mcclCommGetAsyncError(*newcomm, &ret);
  return ret;
fail:
  if (newcomm && *newcomm && !(*newcomm)->config.blocking) (void) mcclCommSetAsyncError(*newcomm, ret);
  goto exit;
}

static mcclResult_t commDestroySync(struct mcclAsyncJob* job_) {
  struct mcclCommFinalizeAsyncJob* job = (struct mcclCommFinalizeAsyncJob*) job_;
  mcclComm_t comm = job->comm;
  int savedDevice;
  int commDevice = comm->cudaDev;
  mcclResult_t ret = mcclSuccess;

  CUDACHECKGOTO(mcGetDevice(&savedDevice), ret, fail);
  if (savedDevice != commDevice) {
    CUDACHECKGOTO(mcSetDevice(commDevice), ret, fail);
  }

  TRACE(NCCL_INIT, "Destroying comm %p rank %d abortFlag %d asyncResult %d", comm, comm->rank, *comm->abortFlag, comm->asyncResult);

  if (comm->initState == mcclSuccess) {
    NCCLCHECKGOTO(mcclStrongStreamSynchronize(&comm->sharedRes->hostStream), ret, fail);
    NCCLCHECKGOTO(mcclStrongStreamSynchronize(&comm->sharedRes->deviceStream), ret, fail);
  }
  NCCLCHECKGOTO(mcclCommPollCallbacks(comm, false), ret, fail);
  // And keep polling until all graphs referencing us die.
  while (comm->persistentRefs != 0) {
    NCCLCHECKGOTO(mcclCommPollCallbacks(comm, /*waitSome=*/true), ret, fail);
  }

  if (savedDevice != commDevice) {
    CUDACHECKGOTO(mcSetDevice(savedDevice), ret, fail);
  }

  comm->finalizeCalled = true;
exit:
  return ret;
fail:
  goto exit;
}

static mcclResult_t commCleanup(mcclComm_t comm) {
  int savedDevice;
  int commDevice = comm->cudaDev;

  CUDACHECK(mcGetDevice(&savedDevice));
  if (savedDevice != commDevice) {
    CUDACHECK(mcSetDevice(commDevice));
  }

  if (comm->tuner != NULL) {
    NCCLCHECK(comm->tuner->destroy());
    NCCLCHECK(mcclCloseTunerPlugin(&comm->tuner));
  }

  NCCLCHECK(commFree(comm));

  if (savedDevice != commDevice) {
    CUDACHECK(mcSetDevice(savedDevice));
  }

#if defined(ENABLE_NPKIT)
  // Dump NPKit events and shutdown
  const char* npkitDumpDir = getenv("NPKIT_DUMP_DIR");
  if (npkitDumpDir == nullptr) {
    WARN("NPKIT_DUMP_DIR is empty");
  } else {
    NCCLCHECK(NpKit::Dump(npkitDumpDir));
  }
  NCCLCHECK(NpKit::Shutdown());
#endif

  return mcclSuccess;
}

static mcclResult_t commFinalize(mcclComm_t comm, bool userCalled) {
  mcclResult_t ret = mcclSuccess;
  struct mcclCommFinalizeAsyncJob *job = NULL;

  /* launch async thread to finalize comm. */
  NCCLCHECKGOTO(mcclCalloc(&job, 1), ret, fail);
  job->comm = comm;

  if (userCalled) {
    NCCLCHECKGOTO(mcclAsyncLaunch(&job->base, commDestroySync, NULL, free, comm), ret, fail);
  } else {
    NCCLCHECKGOTO(commDestroySync(&job->base), ret, fail);
    free(job);
  }

exit:
  return mcclGroupErrCheck(ret);
fail:
  goto exit;
}

NCCL_API(mcclResult_t, mcclCommFinalize, mcclComm_t comm);
mcclResult_t mcclCommFinalize(mcclComm_t comm) {
  NVTX3_FUNC_RANGE_IN(mccl_domain);
  mcclResult_t ret = mcclSuccess;

  NCCLCHECK(mcclGroupStartInternal());
  if (comm == NULL) goto exit;

  /* wait comm ready before finalize. */
  NCCLCHECKGOTO(mcclCommEnsureReady(comm), ret, fail);

  /* prevent double finalize. */
  if (comm->finalizeCalled) {
    ret = mcclInvalidArgument;
    goto fail;
  }

  /* finalize comm. */
  ret = commFinalize(comm, true);

exit:
  mcclGroupErrCheck(ret);
  NCCLCHECK(mcclGroupEndInternal());
  if (comm && !comm->config.blocking) { NCCLCHECK(mcclCommGetAsyncError(comm, &ret)) };
  return ret;
fail:
  if (comm && !comm->config.blocking) (void) mcclCommSetAsyncError(comm, ret);
  goto exit;
}

static mcclResult_t commReclaim(mcclComm_t comm) {
  mcclResult_t ret = mcclSuccess;
  mcclResult_t state;
  int curRank; /* Debug info */

  NCCLCHECKGOTO(mcclCommGetAsyncError(comm, &state), ret, fail);
  TRACE(NCCL_INIT, "commReclaim: reclaim comm %p rank %d state %d", comm, comm->rank, state);
  if (state == mcclSuccess && __atomic_load_n(comm->abortFlag, __ATOMIC_RELAXED) == 0 && comm->finalizeCalled == false) {
    /* user does not call mcclCommFinalize and this is a normal comm destroy. mcclCommDestroy
     * should be nonblocking until last call of mcclCommDestroy. */
    NCCLCHECKGOTO(commFinalize(comm, false), ret, fail);
  }

  if (comm->intraComm0 != NULL) {
    int curRankCnt;
    int intraRanks = comm->intraRanks;
    mcclComm_t intracomm0 = comm->intraComm0;
    int *finalizeRankCnt = &intracomm0->finalizeRankCnt;

    assert(intracomm0 != NULL && finalizeRankCnt != NULL);
    curRankCnt = __atomic_add_fetch(finalizeRankCnt, 1, __ATOMIC_ACQ_REL);
    if (curRankCnt == intraRanks) {
      mcclComm_t curIntraComm;
      mcclComm_t nextIntraComm = intracomm0;

      /* this is  the last call to mcclCommDestroy/Abort, we need to make sure all comms
       * in the process have been finalized before we free local resources. */
      while (nextIntraComm) {
        curIntraComm = nextIntraComm;
        curRank = curIntraComm->rank;
        nextIntraComm = nextIntraComm->intraNext;

        if (curIntraComm->finalizeCalled == false) {
          struct mcclCommFinalizeAsyncJob job;
          job.comm = curIntraComm;
          /* every comm aborts, commDestroySync should not be blocked. */
          if ((ret = commDestroySync((struct mcclAsyncJob*) &job)) != mcclSuccess)
            WARN("commReclaim: comm %p (rank = %d) in abort, error %d", curIntraComm, curRank, ret);
        }
      }

      /* mcclProxyStop() loop must be put after commDestroySync() loop. Namely, you cannot do:
       *  while(...) {
       *     commDestroySync(...);
       *     mcclProxyStop(...);
       *  }
       * Considering one process multi-gpu case, we must guarantee all kernels are complete before
       * we free proxy resources; otherwise, we will face invalid memory issues where proxy connection
       * and related intermediate memory from one rank are freed but other ranks are still using it.
       * This is not a problem for multi-process case, since intermediate memory is opened by CUDA IPC
       * or mmap where memory free is guarded by CUDA driver and operating system, so we will not have
       * invalid memory access issue. */
      nextIntraComm = intracomm0;
      while (nextIntraComm) {
        curIntraComm = nextIntraComm;
        curRank = curIntraComm->rank;
        nextIntraComm = nextIntraComm->intraNext;

        /* free intraprocess proxy resources. */
        if ((ret = mcclProxyStop(curIntraComm)) != mcclSuccess) {
          WARN("commReclaim: comm %p (rank = %d) destroys proxy resource error %d", curIntraComm, curRank, ret);
        }
      }

      /* free local resources. */
      nextIntraComm = intracomm0;
      while (nextIntraComm) {
        curIntraComm = nextIntraComm;
        curRank = curIntraComm->rank;
        nextIntraComm = nextIntraComm->intraNext;

        if ((ret = commCleanup(curIntraComm)) != mcclSuccess) {
          WARN("commReclaim: cleanup comm %p rank %d failed in destroy/abort, error %d", curIntraComm, curRank, ret);
        }
      }
    }
  }

exit:
  return ret;
fail:
  goto exit;
}

NCCL_API(mcclResult_t, mcclCommDestroy, mcclComm_t comm);
mcclResult_t mcclCommDestroy(mcclComm_t comm) {
  if (comm == NULL) {
    NVTX3_FUNC_RANGE_IN(mccl_domain);
    return mcclSuccess;
  }

  int rank = comm->rank, nranks = comm->nRanks, cudaDev = comm->cudaDev;

  NvtxParamsCommInitRank payload{rank, nranks, cudaDev};
  NVTX3_FUNC_WITH_PARAMS(CommDestroy, CommInitRankSchema, payload)

  int64_t busId = comm->busId;
  TRACE(NCCL_INIT, "comm %p rank %d nRanks %d cudaDev %d busId %lx", comm, rank, nranks, cudaDev, busId);
  // Try and prevent a double free of the comm struct (user error)
  if (comm->rank == -1 || comm->nRanks == -1 || comm->cudaDev == -1 || comm->busId == -1) {
    WARN("comm %p has already been destroyed", comm);
    return mcclInvalidArgument;
  }

  /* init thread must be joined before we destroy the comm. */
  NCCLCHECK(mcclCommEnsureReady(comm));

  NCCLCHECK(commReclaim(comm));
  INFO(NCCL_INIT,"comm %p rank %d nranks %d cudaDev %d busId %lx - Destroy COMPLETE", comm, rank, nranks, cudaDev, busId);

  return mcclSuccess;
}

NCCL_API(mcclResult_t, mcclCommAbort, mcclComm_t comm);
mcclResult_t mcclCommAbort(mcclComm_t comm) {
  if (comm == NULL) {
    NVTX3_FUNC_RANGE_IN(mccl_domain);
    return mcclSuccess;
  }

  volatile uint32_t* childAbortFlag;
  int rank = comm->rank, nranks = comm->nRanks, cudaDev = comm->cudaDev;

  NvtxParamsCommInitRank payload{rank, nranks, cudaDev};
  NVTX3_FUNC_WITH_PARAMS(CommAbort, CommInitRankSchema, payload)

  int64_t busId = comm->busId;
  TRACE(NCCL_INIT, "comm %p rank %d nRanks %d cudaDev %d busId %lx", comm, rank, nranks, cudaDev, busId);

  // Ask anything that might still be running on the device to quit
  childAbortFlag = __atomic_load_n(&comm->childAbortFlag, __ATOMIC_ACQUIRE);
  if (childAbortFlag != NULL) {
    __atomic_store_n(childAbortFlag, 1, __ATOMIC_RELAXED);
  }
  __atomic_store_n(comm->abortFlag, 1, __ATOMIC_RELAXED);
  /* init thread must be joined before we destroy the comm,
   * and we should ignore the init error here. */
  mcclCommEnsureReady(comm);

  (void) commReclaim(comm);
  INFO(NCCL_INIT,"comm %p rank %d nranks %d cudaDev %d busId %lx - Abort COMPLETE", comm, rank, nranks, cudaDev, busId);

  return mcclSuccess;
}

NCCL_API(mcclResult_t, mcclCommSplit, mcclComm_t comm, int color, int key, mcclComm_t *newcomm, mcclConfig_t *config);
mcclResult_t mcclCommSplit(mcclComm_t comm, int color, int key, mcclComm_t *newcomm, mcclConfig_t *config) {
  struct mcclCommInitRankAsyncJob *job = NULL;
  struct mcclComm* childComm = NCCL_COMM_NULL;
  mcclResult_t res = mcclSuccess;

  NCCLCHECK(mcclGroupStartInternal());
  NCCLCHECKGOTO(PtrCheck(comm, "CommSplit", "comm"), res, fail);
  NCCLCHECKGOTO(PtrCheck(newcomm, "CommSplit", "newcomm"), res, fail);
  NCCLCHECKGOTO(mcclCommEnsureReady(comm), res, fail);

  /* *newcomm should be NCCL_COMM_NULL until comm split fully complete. */
  *newcomm = NCCL_COMM_NULL;
  if (color == NCCL_SPLIT_NOCOLOR) {
    INFO(NCCL_INIT, "Rank %d has color with NCCL_SPLIT_NOCOLOR, not creating a new communicator", comm->rank);
  } else {
    NCCLCHECKGOTO(mcclCalloc(&childComm, 1), res, fail);
    if (comm->config.splitShare) {
      childComm->abortFlag = comm->abortFlag;
      childComm->abortFlagRefCount = comm->abortFlagRefCount;
      comm->childAbortFlag = NULL;
      mcclAtomicRefCountIncrement(comm->abortFlagRefCount);
    } else {
      NCCLCHECKGOTO(mcclCudaHostCalloc((uint32_t**)&childComm->abortFlag, 1), res, fail);
      NCCLCHECKGOTO(mcclCalloc((uint32_t**)&childComm->abortFlagRefCount, 1), res, fail);
      /* temporarily used to abort everything during child comm init. */
      comm->childAbortFlag = childComm->abortFlag;
      *childComm->abortFlagRefCount = 1;
    }
    if (config == NULL) {
      NCCLCHECKGOTO(copyCommConfig(childComm, comm), res, fail);
    } else {
      NCCLCHECKGOTO(parseCommConfig(childComm, config), res, fail);
    }

    /* start with mcclInternalError and will be changed to mcclSuccess if init succeeds. */
    childComm->initState = mcclInternalError;
  }

  NCCLCHECKGOTO(mcclCalloc(&job, 1), res, fail);
  job->comm = childComm;
  job->newcomm = newcomm;
  job->parent = comm;
  job->color = color;
  job->key = key;
  job->cudaDev = comm->cudaDev;
  NCCLCHECKGOTO(mcclAsyncLaunch(&job->base, mcclCommInitRankFunc, NULL, free, comm), res, fail);

exit:
  mcclGroupErrCheck(res);
  NCCLCHECK(mcclGroupEndInternal());
  return res;
fail:
  if (childComm) {
    if (comm && !comm->config.splitShare) {
      if (childComm->abortFlag) mcclCudaHostFree((void*)childComm->abortFlag);
      if (childComm->abortFlagRefCount) free(childComm->abortFlagRefCount);
    }
    free(childComm);
  }
  if (newcomm) *newcomm = NULL;
  goto exit;
}

NCCL_API(const char*, mcclGetErrorString, mcclResult_t code);
const char* mcclGetErrorString(mcclResult_t code) {
  switch (code) {
    case mcclSuccess                : return "no error";
    case mcclUnhandledCudaError     : return "unhandled cuda error (run with NCCL_DEBUG=INFO for details)";
    case mcclSystemError            : return "unhandled system error (run with NCCL_DEBUG=INFO for details)";
    case mcclInternalError          : return "internal error - please report this issue to the NCCL developers";
    case mcclInvalidArgument        : return "invalid argument (run with NCCL_DEBUG=WARN for details)";
    case mcclInvalidUsage           : return "invalid usage (run with NCCL_DEBUG=WARN for details)";
    case mcclRemoteError            : return "remote process exited or there was a network error";
    case mcclInProgress             : return "NCCL operation in progress";
    default                         : return "unknown result code";
  }
}

/* Returns a human-readable message of the last error that occurred.
 * comm is currently unused and can be set to NULL
 */
NCCL_API(const char*, mcclGetLastError, const mcclComm_t comm);
const char* mcclGetLastError(mcclComm_t comm) {
  return mcclLastError;
}

NCCL_API(mcclResult_t, mcclCommGetAsyncError, mcclComm_t comm, mcclResult_t *asyncError);
mcclResult_t mcclCommGetAsyncError(mcclComm_t comm, mcclResult_t *asyncError) {
  NCCLCHECK(PtrCheck(comm, "mcclGetAsyncError", "comm"));
  NCCLCHECK(PtrCheck(asyncError, "mcclGetAsyncError", "asyncError"));

  *asyncError = __atomic_load_n(&comm->asyncResult, __ATOMIC_ACQUIRE);
  if (*asyncError == mcclSuccess && comm->proxyState) *asyncError = __atomic_load_n(&comm->proxyState->asyncResult, __ATOMIC_ACQUIRE);
  return mcclSuccess;
}

NCCL_API(mcclResult_t, mcclCommCount, const mcclComm_t comm, int* count);
mcclResult_t mcclCommCount(const mcclComm_t comm, int* count) {
  NVTX3_FUNC_RANGE_IN(mccl_domain);

  NCCLCHECK(PtrCheck(comm, "CommCount", "comm"));
  NCCLCHECK(PtrCheck(count, "CommCount", "count"));

  /* init thread must be joined before we access the attributes of comm. */
  NCCLCHECK(mcclCommEnsureReady(comm));

  *count = comm->nRanks;
  return mcclSuccess;
}

NCCL_API(mcclResult_t, mcclCommMcDevice, const mcclComm_t comm, int* devid);
mcclResult_t mcclCommMcDevice(const mcclComm_t comm, int* devid) {
  NVTX3_FUNC_RANGE_IN(mccl_domain);

  NCCLCHECK(PtrCheck(comm, "CommCuDevice", "comm"));
  NCCLCHECK(PtrCheck(devid, "CommCuDevice", "devid"));

  NCCLCHECK(mcclCommEnsureReady(comm));

  *devid = comm->cudaDev;
  return mcclSuccess;
}

NCCL_API(mcclResult_t, mcclCommUserRank, const mcclComm_t comm, int* rank);
mcclResult_t mcclCommUserRank(const mcclComm_t comm, int* rank) {
  NVTX3_FUNC_RANGE_IN(mccl_domain);

  NCCLCHECK(PtrCheck(comm, "CommUserRank", "comm"));
  NCCLCHECK(PtrCheck(rank, "CommUserRank", "rank"));

  NCCLCHECK(mcclCommEnsureReady(comm));

  *rank = comm->rank;
  return mcclSuccess;
}

NCCL_API(mcclResult_t, mcclMemAlloc, void **ptr, size_t size);
mcclResult_t  mcclMemAlloc(void **ptr, size_t size) {
  NVTX3_FUNC_RANGE_IN(mccl_domain);
  mcclResult_t ret = mcclSuccess;

#if CUDART_VERSION >= 12010
  size_t memGran = 0;
  size_t mcGran = 0;
  CUdevice currentDev;
  CUmemAllocationProp memprop = {};
  CUmulticastObjectProp mcprop = {};
  CUmemAccessDesc accessDesc = {};
  CUmemGenericAllocationHandle handle;
  int cudaDev;
  int flag = 0;
  int dcnt;
  int mcSupport = 0;

  if (ptr == NULL || size == 0) goto fallback;

  if (mcclCudaLibraryInit() != mcclSuccess) goto fallback;

  CUDACHECK(mcGetDevice(&cudaDev));
  CUCHECK(cuDeviceGet(&currentDev, cudaDev));
  if (CUPFN(cuMulticastCreate) != NULL)
    CUCHECK(cuDeviceGetAttribute(&mcSupport, CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, currentDev));

  if (mcSupport) {
    memprop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    memprop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    memprop.requestedHandleTypes = NVLS_CU_MEM_HANDLE_TYPE;
    memprop.location.id = currentDev;
    // Query device to see if RDMA support is available
    CUCHECK(cuDeviceGetAttribute(&flag, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_SUPPORTED, currentDev));
    if (flag) memprop.allocFlags.gpuDirectRDMACapable = 1;
    CUCHECK(cuMemGetAllocationGranularity(&memGran, &memprop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));

    /* mc property */
    CUDACHECK(mcGetDeviceCount(&dcnt));
    mcprop.size = size;
    /* device cnt is a dummy value right now, it might affect mc granularity in the future. */
    mcprop.numDevices = dcnt;
    mcprop.handleTypes = NVLS_CU_MEM_HANDLE_TYPE;
    mcprop.flags = 0;
    CUCHECK(cuMulticastGetGranularity(&mcGran, &mcprop, CU_MULTICAST_GRANULARITY_RECOMMENDED));

    /* only size needs to be aligned to mcGran */
    ALIGN_SIZE(size, mcGran);
    /* Allocate the physical memory on the device */
    CUCHECK(cuMemCreate(&handle, size, &memprop, 0));
    /* Reserve a virtual address range */
    CUCHECK(cuMemAddressReserve((CUdeviceptr*)ptr, size, memGran, 0, 0));
    /* Map the virtual address range to the physical allocation */
    CUCHECK(cuMemMap((CUdeviceptr)*ptr, size, 0, handle, 0));
    /* Now allow RW access to the newly mapped memory */
    for (int i = 0; i < dcnt; ++i) {
      int p2p = 0;
      if (i == cudaDev || ((mcDeviceCanAccessPeer(&p2p, cudaDev, i) == mcSuccess) && p2p)) {
        accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        accessDesc.location.id = i;
        accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        CUCHECK(cuMemSetAccess((CUdeviceptr)*ptr, size, &accessDesc, 1));
      }
    }
    goto exit;
  }

fallback:
#endif
  CUDACHECKGOTO(mcMalloc(ptr, size), ret, fail);

exit:
  return ret;
fail:
  goto exit;
}

NCCL_API(mcclResult_t, mcclMemFree, void *ptr);
mcclResult_t  mcclMemFree(void *ptr) {
  NVTX3_FUNC_RANGE_IN(mccl_domain);
  mcclResult_t ret = mcclSuccess;
  int saveDevice;

  CUDACHECK(mcGetDevice(&saveDevice));
#if CUDART_VERSION >= 12010
  CUdevice ptrDev = 0;
  int mcSupport = 0;

  if (ptr == NULL) goto fallback;

  if (mcclCudaLibraryInit() != mcclSuccess) goto fallback;

  CUCHECKGOTO(cuPointerGetAttribute((void*)&ptrDev, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, (CUdeviceptr)ptr), ret, fail);
  if (CUPFN(cuMulticastCreate) != NULL)
    CUCHECKGOTO(cuDeviceGetAttribute(&mcSupport, CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, ptrDev), ret, fail);

  CUDACHECKGOTO(mcSetDevice((int)ptrDev), ret, fail);
  if (mcSupport) {
    NCCLCHECKGOTO(mcclCuMemFree(ptr), ret, fail);
    goto exit;
  }

fallback:
#endif
  CUDACHECKGOTO(mcFree(ptr), ret, fail);

exit:
  mcSetDevice(saveDevice);
  return ret;
fail:
  goto exit;
}

NCCL_API(mcclResult_t, mcclFinish, mcclComm_t comm);
mcclResult_t mcclFinish(mcclComm_t comm) {
  NVTX3_FUNC_RANGE_IN(mccl_domain);

  NCCLCHECK(PtrCheck(comm, "mcclFinish", "comm"));

  int temp = mcclGroupDepth;
  mcclGroupDepth = 1;
  mcclGroupEndInternal();
  mcclGroupDepth = temp;

  return mcclSuccess;
}

NCCL_API(bool, mcclAllRankMetax, mcclComm_t comm);
bool mcclAllRankMetax(mcclComm_t comm) {
  NVTX3_FUNC_RANGE_IN(mccl_domain);

  NCCLCHECK(PtrCheck(comm, "AllRankMetax", "comm"));

  if (mcclParamForceExtCcl()) {
    return false;
  }

  for(int i = 0; i < comm->nRanks; i++) {
    if (comm->peerInfo[i].cudaCompCap != mcclParamFakeHcclCap()) {
      return false;
    }
  }
  return true;
}
