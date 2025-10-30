/*************************************************************************
 * Copyright (c) 2016-2022, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) 2019-2023 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef NCCL_GRAPH_H_
#define NCCL_GRAPH_H_

#include "mccl.h"
#include "device.h"
#include <limits.h>
#include <stdlib.h>
#include <ctype.h>
#include <stdio.h>
#include <sched.h>

mcclResult_t mcclTopoCudaPath(int cudaDev, char** path);

struct mcclTopoSystem;
// Build the topology
mcclResult_t mcclTopoGetSystem(struct mcclComm* comm, struct mcclTopoSystem** system);
mcclResult_t mcclTopoSortSystem(struct mcclTopoSystem* system);
mcclResult_t mcclTopoPrint(struct mcclTopoSystem* system);

mcclResult_t mcclTopoComputePaths(struct mcclTopoSystem* system, struct mcclComm* comm);
void mcclTopoFree(struct mcclTopoSystem* system);
mcclResult_t mcclTopoTrimSystem(struct mcclTopoSystem* system, struct mcclComm* comm);
mcclResult_t mcclTopoComputeP2pChannels(struct mcclComm* comm);
mcclResult_t mcclTopoGetNvbGpus(struct mcclTopoSystem* system, int rank, int* nranks, int** ranks);
int mcclTopoPathAllNVLink(struct mcclTopoSystem* system);

// Query topology
mcclResult_t mcclTopoGetNetDev(struct mcclComm* comm, int rank, struct mcclTopoGraph* graph, int channelId, int peerRank, int* net, int* proxyRank);
mcclResult_t mcclTopoCheckP2p(struct mcclTopoSystem* system, int64_t id1, int64_t id2, int* p2p, int *read, int* intermediateRank);
mcclResult_t mcclTopoCheckMNNVL(struct mcclTopoSystem* system, struct mcclPeerInfo* info1, struct mcclPeerInfo* info2, int* ret);
mcclResult_t mcclTopoCheckGdr(struct mcclTopoSystem* topo, int64_t busId, int netDev, int read, int* useGdr);
#define MAX_METAXLINK_INTER_GPUS 4
mcclResult_t mcclTopoGetIntraNetDev(struct mcclTopoSystem* system, int rank, struct mcclTopoGraph* graph, int channelId, int type, int* dev);
mcclResult_t mcclTopoGetLinkType(struct mcclTopoSystem* system, int cudaDev1, int cudaDev2, bool* isXGMI, int maxInter=MAX_METAXLINK_INTER_GPUS, int nInter=0, int *inter=nullptr);
mcclResult_t mcclTopoNeedFlush(struct mcclTopoSystem* system, int64_t busId, int* flush);
mcclResult_t mcclTopoCheckNet(struct mcclTopoSystem* system, int64_t id1, int64_t id2, int* net);
int mcclPxnDisable(struct mcclComm* comm);
mcclResult_t mcclTopoGetPxnRanks(struct mcclComm* comm, int** intermediateRanks, int* nranks);

// Find CPU affinity
mcclResult_t mcclTopoGetCpuAffinity(struct mcclTopoSystem* system, int rank, cpu_set_t* affinity);

#define NCCL_TOPO_CPU_ARCH_X86 1
#define NCCL_TOPO_CPU_ARCH_POWER 2
#define NCCL_TOPO_CPU_ARCH_ARM 3
#define NCCL_TOPO_CPU_VENDOR_INTEL 1
#define NCCL_TOPO_CPU_VENDOR_AMD 2
#define NCCL_TOPO_CPU_VENDOR_ZHAOXIN 3
#define NCCL_TOPO_CPU_TYPE_BDW 1
#define NCCL_TOPO_CPU_TYPE_SKL 2
#define NCCL_TOPO_CPU_TYPE_ZEN 3
#define NCCL_TOPO_CPU_TYPE_ROME 4
#define NCCL_TOPO_CPU_TYPE_YONGFENG 1
mcclResult_t mcclTopoCpuType(struct mcclTopoSystem* system, int* arch, int* vendor, int* model);
mcclResult_t mcclTopoGetGpuCount(struct mcclTopoSystem* system, int* count);
mcclResult_t mcclTopoGetNetCount(struct mcclTopoSystem* system, int* count);
mcclResult_t mcclTopoGetNvsCount(struct mcclTopoSystem* system, int* count);
mcclResult_t mcclTopoGetLocalNet(struct mcclTopoSystem* system, int rank, int channelId, int* id);
mcclResult_t mcclTopoGetLocalGpu(struct mcclTopoSystem* system, int net, int* gpuIndex);
mcclResult_t getLocalNetCountByBw(struct mcclTopoSystem* system, int gpu, int *count);

#define NCCL_TOPO_MAX_NODES 64

// Init search. Needs to be done before calling mcclTopoCompute
mcclResult_t mcclTopoSearchInit(struct mcclTopoSystem* system);

#define NCCL_TOPO_PATTERN_BALANCED_TREE 1   // Spread NIC traffic between two GPUs (Tree parent + one child on first GPU, second child on second GPU)
#define NCCL_TOPO_PATTERN_SPLIT_TREE 2      // Spread NIC traffic between two GPUs (Tree parent on first GPU, tree children on the second GPU)
#define NCCL_TOPO_PATTERN_TREE 3            // All NIC traffic going to/from the same GPU
#define NCCL_TOPO_PATTERN_RING 4            // Ring
#define NCCL_TOPO_PATTERN_NVLS 5            // NVLS+SHARP and NVLS+Tree
struct mcclTopoGraph {
  // Input / output
  int id; // ring : 0, tree : 1, collnet : 2
  int pattern;
  int crossNic;
  int collNet;
  int minChannels;
  int maxChannels;
  // Output
  int nChannels;
  float bwIntra;
  float bwInter;
  float latencyInter;
  int typeIntra;
  int typeInter;
  int sameChannels;
  int nHops;
  int intra[MAXCHANNELS*NCCL_TOPO_MAX_NODES];
  int inter[MAXCHANNELS*2];
  int nIntraChannels;
  int intraNets[MAXCHANNELS*NCCL_TOPO_MAX_NODES*2];
  char treeBase[NCCL_TOPO_MAX_NODES][NCCL_TOPO_MAX_NODES*4];
};
mcclResult_t mcclTopoCompute(struct mcclTopoSystem* system, struct mcclTopoGraph* graph);

mcclResult_t mcclTopoPrintGraph(struct mcclTopoSystem* system, struct mcclTopoGraph* graph);
mcclResult_t mcclTopoDumpGraphs(struct mcclTopoSystem* system, int ngraphs, struct mcclTopoGraph** graphs);

struct mcclTopoRanks {
  int ringRecv[MAXCHANNELS];
  int ringSend[MAXCHANNELS];
  int ringPrev[MAXCHANNELS];
  int ringNext[MAXCHANNELS];
  int treeToParent[MAXCHANNELS];
  int treeToChild0[MAXCHANNELS];
  int treeToChild1[MAXCHANNELS];
  int nvlsHeads[MAXCHANNELS];
  int nvlsHeadNum;
};

mcclResult_t mcclTopoPreset(struct mcclComm* comm, struct mcclTopoGraph** graphs, struct mcclTopoRanks* topoRanks);

mcclResult_t mcclTopoPostset(struct mcclComm* comm, int* firstRanks, int* treePatterns,
    struct mcclTopoRanks** allTopoRanks, int* rings, struct mcclTopoGraph** graphs);
mcclResult_t mcclTreeBasePostset(struct mcclComm* comm, struct mcclTopoGraph* treeGraph);

mcclResult_t mcclTopoTuneModel(struct mcclComm* comm, int minCompCap, int maxCompCap, struct mcclTopoGraph** graphs);
#include "info.h"
mcclResult_t mcclTopoGetAlgoTime(struct mcclInfo* info, int algorithm, int protocol, int numPipeOps, float* time, bool* backup = NULL);

#endif
