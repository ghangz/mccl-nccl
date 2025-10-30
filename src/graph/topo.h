/*************************************************************************
 * Copyright (c) 2016-2022, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) 2019-2023 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef NCCL_TOPO_H_
#define NCCL_TOPO_H_

#include "graph.h"
#include "core.h"
#include "archinfo.h"
#include <string.h>

#define LOC_BW 5000.0
#define SM60_NVLINK_BW 18.0
#define SM70_NVLINK_BW 20.0
#define SM80_NVLINK_BW 20.0
#define SM90_NVLINK_BW 20.6
#define SM86_NVLINK_BW 12.0
#define PCI_BW 12.0           // PCI Gen3 x16
#define QPI_BW 6.0
#define AMD_BW 16.0
#define SKL_QPI_BW 10.0
#define ZPI_BW 6.0
#define YONGFENG_ZPI_BW 9.0
#define P9_BW 32.0
#define ARM_BW 6.0
#define NET_BW 12.0           // 100Gbit
#define C500_METAXLINK_WIDTH 46.0

// Intel CPU convert GPU P2P traffic into 64B PCI TLPs, so GPU
// to GPU traffic consumes more PCI bandwidth.
#define INTEL_P2P_OVERHEAD(bw) (bw*6/5)

#define NCCL_TOPO_NODE_TYPES 7
#define GPU 0
#define PCI 1
#define NVS 2
#define CPU 3 // Actually NUMA domains
#define NIC 4
#define NET 5
extern const char* topoNodeTypeStr[];

// We want link types and path types to match as much as possible
#define LINK_LOC 0
#define LINK_NVL 1
// Skipping 2 for PATH_NVB
#define LINK_PCI 3
// Skipping 4 for PATH_PXB
// Skipping 5 for PATH_PXN
// Skipping 6 for PATH_PHB
#define LINK_SYS 7
#define LINK_NET 8
extern const char* topoLinkTypeStr[];

// Local (myself)
#define PATH_LOC 0

// Connection traversing NVLink
#define PATH_NVL 1

// Connection through NVLink using an intermediate GPU
#define PATH_NVB 2

// Connection traversing at most a single PCIe bridge
#define PATH_PIX 3

// Connection traversing multiple PCIe bridges (without traversing the PCIe Host Bridge)
#define PATH_PXB 4

// Connection between a GPU and a NIC using an intermediate GPU. Used to enable rail-local, aggregated network send/recv operations.
#define PATH_PXN 5

// Connection traversing PCIe as well as a PCIe Host Bridge (typically the CPU)
#define PATH_PHB 6

// Connection traversing PCIe as well as the SMP interconnect between NUMA nodes (e.g., QPI/UPI)
#define PATH_SYS 7

// Connection through the network
#define PATH_NET 8

// Disconnected
#define PATH_DIS 9
extern const char* topoPathTypeStr[];

struct mcclTopoNode;
struct mcclTopoLink {
  int type;
  float bw;
  struct mcclTopoNode* remNode;
};
#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__))
#define NCCL_TOPO_MAX_LINKS 36 // modify it from 32 to 36 for vf scenario.
#else
#define NCCL_TOPO_MAX_LINKS 32
#endif
#define NCCL_TOPO_MAX_HOPS (NCCL_TOPO_MAX_NODES*NCCL_TOPO_NODE_TYPES)

struct mcclTopoLinkList {
  struct mcclTopoLink* list[NCCL_TOPO_MAX_HOPS];
  int count;
  float bw;
  int type;
};

#define NCCL_TOPO_CPU_INTEL_BDW 1
#define NCCL_TOPO_CPU_INTEL_SKL 2

#define NCCL_TOPO_UNDEF (-1)

#define MCCL_TOPO_CR8G      1
#define MCCL_TOPO_4P2H_ROME 2
#define MCCL_TOPO_GDR_ALL   4
#define MCCL_TOPO_16P1H     8
#define MCCL_TOPO_FORCE_INTRA 16
#define MCCL_TOPO_METAXLINK_ALL  32

struct mcclTopoNode {
  int type;
  int64_t id;
  // Type specific data
  union {
    struct {
      int dev; // NVML dev number
      int rank;
      int cudaCompCap;
      int gdrSupport;
#if (defined(__MC_PLATFORM_MXCC__) || defined(__MCC__) || defined(__MXCC__))
      int socket; // MMNML socket number
      const char* mxArch;
      mcDeviceArch_t arch;
#endif
    }gpu;
    struct {
      uint64_t asic;
      int port;
      float bw;
      float latency;
      int gdrSupport;
      int collSupport;
      int maxChannels;
      int64_t busId;
    }net;
    struct {
      int arch;
      int vendor;
      int model;
      cpu_set_t affinity;
    }cpu;
    struct {
      uint64_t device;
    }pci;
  };
  int nlinks;
  struct mcclTopoLink links[NCCL_TOPO_MAX_LINKS];
  // Pre-computed paths to GPUs and NICs
  struct mcclTopoLinkList* paths[NCCL_TOPO_NODE_TYPES];
  // Used during search
  uint64_t used;
};

struct mcclTopoNodeSet {
  int count;
  struct mcclTopoNode nodes[NCCL_TOPO_MAX_NODES];
};

struct mcclTopoSystem {
  struct mcclTopoNodeSet nodes[NCCL_TOPO_NODE_TYPES];
  float maxBw;
  float totalBw;
  int type;
  int nRanks;
  int netGdrLevel;
  int tuning;

  bool pivotA2AEnabled;
  int pivotA2ANumBiRings;
  bool treeDefined;
  bool ll128Enabled;
  float baseBw;
  bool mscclEnabled;

  // [MCCL] Track hostIdx and number of hosts to support rail-optimized rings/trees
  int nHosts;
  int hostIdx;
};

mcclResult_t mcclTopoGetNode(struct mcclTopoSystem* system, struct mcclTopoNode** node, int type, uint64_t id);
mcclResult_t mcclTopoCreateNode(struct mcclTopoSystem* system, struct mcclTopoNode** node, int type, uint64_t id);
mcclResult_t mcclTopoRemoveNode(struct mcclTopoSystem* system, int type, int id);
mcclResult_t mcclTopoConnectNodes(struct mcclTopoNode* node, struct mcclTopoNode* remNode, int type, float bw);
mcclResult_t mcclTopoPrintPaths(struct mcclTopoSystem* system);
mcclResult_t mcclTopoLoadSystem(const char* xmlTopoFile, struct mcclTopoSystem* system);
mcclResult_t mcclTopoGetIntermediateRank(struct mcclTopoSystem* system, int rank, int netDev, int* intermediateRank);

mcclResult_t mcclTopoGetSystemFromXml(struct mcclXml* xml, struct mcclTopoSystem** topoSystem);
mcclResult_t mcclTopoGetGraphFromXml(struct mcclXmlNode *xmlGraphs, struct mcclTopoSystem* system, struct mcclTopoGraph* graph, int* nChannels);
mcclResult_t mcclTopoGetXmlFromGraphs(int ngraphs, struct mcclTopoGraph** graphs, struct mcclTopoSystem* system, struct mcclXml *xml);

mcclResult_t mcclTopoGetCompCap(struct mcclTopoSystem* system, int* ccMin, int* ccMax);

static mcclResult_t mcclTopoIdToIndex(struct mcclTopoSystem* system, int type, int64_t id, int* index) {
  *index = -1;
  for (int i=0; i<system->nodes[type].count; i++) {
    if (system->nodes[type].nodes[i].id == id) {
      *index = i;
      return mcclSuccess;
    }
  }
  return mcclInternalError;
}

static mcclResult_t mcclTopoRankToIndex(struct mcclTopoSystem* system, int rank, int* index) {
  *index = -1;
  for (int i=0; i<system->nodes[GPU].count; i++) {
    if (system->nodes[GPU].nodes[i].gpu.rank == rank) {
      *index = i;
      return mcclSuccess;
    }
  }
  return mcclInternalError;
}

static mcclResult_t mcclTopoDevToRank(struct mcclTopoSystem* system, int dev, int* rank) {
  *rank = -1;
  for (int i=0; i<system->nodes[GPU].count; i++) {
    if (system->nodes[GPU].nodes[i].gpu.dev == dev) {
      *rank = system->nodes[GPU].nodes[i].gpu.rank;
      return mcclSuccess;
    }
  }
  return mcclInternalError;
}

// Returns METAXLINK speed in GB/s
static float mcclTopoMetaxLinkSpeed(const char* mxArch) {
    return C500_METAXLINK_WIDTH;
}

#if ENABLE_COLLTRACE
  #define mcclGetKernelIndex(p_comm) ((p_comm)->collTraceThread ? 1 : 0)
#else
  #define mcclGetKernelIndex(p_comm) (0)
#endif

// Returns NVLink bw in GB/s
static float mcclTopoNVLinkBw(int cudaCompCap) {
  return
    cudaCompCap >= 90 ? SM90_NVLINK_BW :
    cudaCompCap == 86 ? SM86_NVLINK_BW :
    cudaCompCap >= 80 ? SM80_NVLINK_BW :
    cudaCompCap >= 70 ? SM70_NVLINK_BW :
    cudaCompCap >= 60 ? SM60_NVLINK_BW :
    SM80_NVLINK_BW;
}

// Mirror bits
static bool isPow2(int val) {
  return (val & (val-1)) == 0;
}
static int mirrorBits(int val, int pow2) {
  int mirror = 0;
  for (int b=1, mb=(pow2>>1); b<pow2; b<<=1, mb>>=1) if (val & b) mirror |= mb;
  return mirror;
}
#endif
