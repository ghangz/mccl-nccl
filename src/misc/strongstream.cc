/*************************************************************************
 * Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "strongstream.h"
#include "macawrap.h"
#include "checks.h"
#include "param.h"

// Tracks the chain of graph nodes for a given graph captured identified by
// its graph id. This state has to live for as long as captured work is being
// submitted. CUDA doesn't have mechanism to inform us when the user ends capture
// so the best we can do is get notified when the graph is destroyed.
struct mcclStrongStreamGraph {
  struct mcclStrongStreamGraph* next;
  // Atomically exchanged to false by both the main thread or the graph destructor
  // callback. The last to arrive deletes the node.
  bool alive;
  unsigned long long graphId;
  // For each graph we track the "tip" of the chain of graph nodes. A linear
  // chain would always have just one node at its tip, but since we have to merge
  // in chains from other streams (via mcclStrongStreamWaitStream) some spots
  // in the chain can be wider than a single node and thus need a list, so we
  // maintain a dynamically sized array of tip nodes.
  int tipCount, tipCapacity;
  mcGraphNode_t* tipNodes;
};

static void mcclStrongStreamGraphDelete(struct mcclStrongStreamGraph* g) {
  free(g->tipNodes);
  free(g);
}

////////////////////////////////////////////////////////////////////////////////

mcclResult_t mcclCudaGetCapturingGraph(
    struct mcclCudaGraph* graph, mcStream_t stream
  ) {
#if ROCM_VERSION >= 60100
  hipStreamCaptureStatus status;
  unsigned long long gid;
  CUDACHECK(hipStreamGetCaptureInfo_v2(stream, &status, &gid, &graph->graph, nullptr, nullptr));
  if (status != hipStreamCaptureStatusActive) {
    graph->graph = nullptr;
    gid = ULLONG_MAX;
  }
  graph->graphId = gid;
#endif
  return mcclSuccess;
}

mcclResult_t mcclCudaGraphAddDestructor(struct mcclCudaGraph graph, mcHostFn_t fn, void* arg) {
  #if ROCM_VERSION >= 60100
    cudaUserObject_t object;
    CUDACHECK(cudaUserObjectCreate(
      &object, arg, fn, /*initialRefcount=*/1, cudaUserObjectNoDestructorSync
    ));
    // Hand over ownership to CUDA Graph
    CUDACHECK(cudaGraphRetainUserObject(graph.graph, object, 1, cudaGraphUserObjectMove));
    return mcclSuccess;
  #else
    return mcclInvalidUsage;
  #endif
}

////////////////////////////////////////////////////////////////////////////////

mcclResult_t mcclStrongStreamConstruct(struct mcclStrongStream* ss) {
  CUDACHECK(mcStreamCreateWithFlags(&ss->cudaStream, mcStreamNonBlocking));
  #if ROCM_VERSION >= 60100
    CUDACHECK(cudaEventCreateWithFlags(&ss->serialEvent, mcEventDisableTiming));
    ss->everCaptured = false;
    ss->serialEventNeedsRecord = false;
    ss->graphHead = nullptr;
  #else
    CUDACHECK(mcEventCreateWithFlags(&ss->scratchEvent, mcEventDisableTiming));
  #endif
  return mcclSuccess;
}

static void graphDestructor(void* arg) {
  struct mcclStrongStreamGraph* g = (struct mcclStrongStreamGraph*)arg;
  if (false == __atomic_exchange_n(&g->alive, false, __ATOMIC_ACQ_REL)) {
    // Last to arrive deletes list node.
    mcclStrongStreamGraphDelete(g);
  }
}

mcclResult_t mcclStrongStreamDestruct(struct mcclStrongStream* ss) {
  CUDACHECK(mcStreamDestroy(ss->cudaStream));
  #if ROCM_VERSION >= 60100
    CUDACHECK(mcEventDestroy(ss->serialEvent));
    // Delete list of per-graph chains.
    struct mcclStrongStreamGraph* g = ss->graphHead;
    while (g != nullptr) {
      struct mcclStrongStreamGraph* next = g->next;
      if (false == __atomic_exchange_n(&g->alive, false, __ATOMIC_ACQ_REL)) {
        // Last to arrive deletes list node.
        mcclStrongStreamGraphDelete(g);
      }
      g = next;
    }
  #else
    CUDACHECK(mcEventDestroy(ss->scratchEvent));
  #endif
  return mcclSuccess;
}

NCCL_PARAM(GraphMixingSupport, "GRAPH_MIXING_SUPPORT", 0)

static void ensureTips(struct mcclStrongStreamGraph* g, int n) {
  if (g->tipCapacity < n) {
    g->tipNodes = (mcGraphNode_t*)realloc(g->tipNodes, n*sizeof(mcGraphNode_t));
    g->tipCapacity = n;
  }
}

mcclResult_t mcclStrongStreamAcquire(
    struct mcclCudaGraph graph, struct mcclStrongStream* ss
  ) {
  #if ROCM_VERSION >= 60100
    bool mixing = mcclParamGraphMixingSupport();
    if (graph.graph == nullptr) {
      if (mixing && ss->everCaptured) {
        CUDACHECK(mcStreamWaitEvent(ss->cudaStream, ss->serialEvent, 0));
        ss->serialEventNeedsRecord = false;
      }
    } else {
      ss->everCaptured = true;
      // Find the current graph in our list of graphs if it exists.
      struct mcclStrongStreamGraph** pg = &ss->graphHead;
      struct mcclStrongStreamGraph* g;
      while (*pg != nullptr) {
        g = *pg;
        if (g->graphId == graph.graphId) {
          // Move to front of list so that operations after acquire don't have to search the list.
          *pg = g->next;
          g->next = ss->graphHead;
          ss->graphHead = g;
          return mcclSuccess;
        } else if (false == __atomic_load_n(&g->alive, __ATOMIC_ACQUIRE)) {
          // Unrelated graph that has been destroyed. Remove and delete.
          *pg = g->next;
          mcclStrongStreamGraphDelete(g);
        } else {
          pg = &g->next;
        }
      }

      // This is a new graph so add to the list.
      g = (struct mcclStrongStreamGraph*)malloc(sizeof(struct mcclStrongStreamGraph));
      g->graphId = graph.graphId;
      g->tipNodes = nullptr;
      g->tipCapacity = 0;
      g->tipCount = 0;
      g->next = ss->graphHead;
      ss->graphHead = g;
      g->alive = true;
      NCCLCHECK(mcclCudaGraphAddDestructor(graph, graphDestructor, (void*)g));

      if (mixing && ss->serialEventNeedsRecord) {
        // Can only be here if previous release was for uncaptured work that
        // elided updating the event because no capture had yet occurred.
        CUDACHECK(mcStreamWaitEvent(ss->cudaStream, ss->serialEvent, 0));
        CUDACHECK(mcEventRecord(ss->serialEvent, ss->cudaStream));
      }
      ss->serialEventNeedsRecord = false;

      // First node in the chain must be a wait on the serialEvent.
      if (mixing) {
        ensureTips(g, 1);
        CUDACHECK(cudaGraphAddEventWaitNode(&g->tipNodes[0], graph.graph, nullptr, 0, ss->serialEvent));
        g->tipCount = 1;
      } else {
        g->tipCount = 0;
      }
    }
  #endif
  return mcclSuccess;
}

mcclResult_t mcclStrongStreamAcquireUncaptured(struct mcclStrongStream* ss) {
  #if ROCM_VERSION >= 60100
    bool mixing = mcclParamGraphMixingSupport();
    if (mixing && ss->everCaptured) {
      CUDACHECK(mcStreamWaitEvent(ss->cudaStream, ss->serialEvent, 0));
    }
    ss->serialEventNeedsRecord = true; // Assume the caller is going to add work to stream.
  #endif
  return mcclSuccess;
}

static mcclResult_t checkGraphId(struct mcclStrongStreamGraph* g, unsigned long long id) {
  if (g == nullptr || g->graphId != id) {
    WARN("Expected graph id=%llu was not at head of strong stream's internal list.", id);
    return mcclInternalError;
  }
  return mcclSuccess;
}

mcclResult_t mcclStrongStreamRelease(struct mcclCudaGraph graph, struct mcclStrongStream* ss) {
  #if ROCM_VERSION >= 60100
    bool mixing = mcclParamGraphMixingSupport();
    if (mixing && ss->serialEventNeedsRecord) {
      if (graph.graph == nullptr) {
        if (ss->everCaptured) {
          CUDACHECK(mcEventRecord(ss->serialEvent, ss->cudaStream));
          ss->serialEventNeedsRecord = false;
        }
      } else {
        struct mcclStrongStreamGraph* g = ss->graphHead;
        NCCLCHECK(checkGraphId(g, graph.graphId));
        ensureTips(g, 1);
        CUDACHECK(cudaGraphAddEventRecordNode(&g->tipNodes[0], graph.graph, g->tipNodes, g->tipCount, ss->serialEvent));
        g->tipCount = 1;
        ss->serialEventNeedsRecord = false;
      }
    }
  #endif
  return mcclSuccess;
}

mcclResult_t mcclStrongStreamLaunchHost(
    struct mcclCudaGraph graph, struct mcclStrongStream* ss, mcHostFn_t fn, void* arg
  ) {
  #if ROCM_VERSION >= 60100
    if (graph.graph == nullptr) {
      CUDACHECK(cudaLaunchHostFunc(ss->cudaStream, fn, arg));
    } else {
      cudaHostNodeParams p;
      p.fn = fn;
      p.userData = arg;
      struct mcclStrongStreamGraph* g = ss->graphHead;
      NCCLCHECK(checkGraphId(g, graph.graphId));
      ensureTips(g, 1);
      CUDACHECK(cudaGraphAddHostNode(&g->tipNodes[0], graph.graph, g->tipNodes, g->tipCount, &p));
      g->tipCount = 1;
    }
    ss->serialEventNeedsRecord = true;
  #else
    CUDACHECK(mcLaunchHostFunc(ss->cudaStream, fn, arg));
  #endif
  return mcclSuccess;
}

mcclResult_t mcclStrongStreamLaunchKernel(
    struct mcclCudaGraph graph, struct mcclStrongStream* ss,
    void* fn, dim3 grid, dim3 block, void* args[], size_t sharedMemBytes
  ) {
  #if ROCM_VERSION >= 60100
    if (graph.graph == nullptr) {
      CUDACHECK(mcLaunchKernel(fn, grid, block, args, sharedMemBytes, ss->cudaStream));
    } else {
      cudaKernelNodeParams p;
      p.func = fn;
      p.gridDim = grid;
      p.blockDim = block;
      p.kernelParams = args;
      p.sharedMemBytes = sharedMemBytes;
      p.extra = nullptr;
      struct mcclStrongStreamGraph* g = ss->graphHead;
      NCCLCHECK(checkGraphId(g, graph.graphId));
      ensureTips(g, 1);
      CUDACHECK(cudaGraphAddKernelNode(&g->tipNodes[0], graph.graph, g->tipNodes, g->tipCount, &p));
      g->tipCount = 1;
    }
    ss->serialEventNeedsRecord = true;
  #else
    CUDACHECK(mcLaunchKernel(fn, grid, block, args, sharedMemBytes, ss->cudaStream));
  #endif
  return mcclSuccess;
}

// Merge node list `b` into list `a` but don't add duplicates.
static void mergeTips(struct mcclStrongStreamGraph* a, mcGraphNode_t const* bNodes, int bn) {
  int an = a->tipCount;
  ensureTips(a, an + bn);
  for (int bi=0; bi < bn; bi++) {
    for (int ai=0; ai < an; ai++) {
      if (a->tipNodes[ai] == bNodes[bi]) goto next_b;
    }
    a->tipNodes[a->tipCount++] = bNodes[bi];
  next_b:;
  }
}

mcclResult_t mcclStrongStreamWaitStream(
    struct mcclCudaGraph graph, struct mcclStrongStream* a, struct mcclStrongStream* b,
    bool b_subsumes_a
  ) {
  #if ROCM_VERSION >= 60100
    if (graph.graph == nullptr) {
      if (b->serialEventNeedsRecord) {
        b->serialEventNeedsRecord = false;
        CUDACHECK(mcEventRecord(b->serialEvent, b->cudaStream));
      }
      CUDACHECK(mcStreamWaitEvent(a->cudaStream, b->serialEvent, 0));
    } else {
      struct mcclStrongStreamGraph* ag = a->graphHead;
      NCCLCHECK(checkGraphId(ag, graph.graphId));
      struct mcclStrongStreamGraph* bg = b->graphHead;
      NCCLCHECK(checkGraphId(bg, graph.graphId));
      if (b_subsumes_a) ag->tipCount = 0;
      mergeTips(ag, bg->tipNodes, bg->tipCount);
    }
    a->serialEventNeedsRecord = true;
  #else
    CUDACHECK(mcEventRecord(b->scratchEvent, b->cudaStream));
    CUDACHECK(mcStreamWaitEvent(a->cudaStream, b->scratchEvent, 0));
  #endif
  return mcclSuccess;
}

mcclResult_t mcclStrongStreamWaitStream(
    struct mcclCudaGraph graph, struct mcclStrongStream* a, mcStream_t b,
    bool b_subsumes_a
  ) {
  #if ROCM_VERSION >= 60100
    if (graph.graph == nullptr) {
      // It is ok to use a->serialEvent to record b since we'll be setting
      // a->serialEventNeedsRecord so the event won't be considered accurate
      // until re-recorded.
      CUDACHECK(mcEventRecord(a->serialEvent, b));
      CUDACHECK(mcStreamWaitEvent(a->cudaStream, a->serialEvent, 0));
    } else {
      cudaStreamCaptureStatus status;
      unsigned long long bGraphId;
      mcGraphNode_t const* bNodes;
      size_t bCount = 0;
      CUDACHECK(hipStreamGetCaptureInfo_v2(b, &status, &bGraphId, nullptr, &bNodes, &bCount));
      if (status != cudaStreamCaptureStatusActive || graph.graphId != bGraphId) {
        WARN("Stream is not being captured by the expected graph.");
        return mcclInvalidUsage;
      }
      struct mcclStrongStreamGraph* ag = a->graphHead;
      NCCLCHECK(checkGraphId(ag, graph.graphId));
      if (b_subsumes_a) ag->tipCount = 0;
      mergeTips(ag, bNodes, bCount);
    }
    a->serialEventNeedsRecord = true;
  #else
    CUDACHECK(mcEventRecord(a->scratchEvent, b));
    CUDACHECK(mcStreamWaitEvent(a->cudaStream, a->scratchEvent, 0));
  #endif
  return mcclSuccess;
}

mcclResult_t mcclStrongStreamWaitStream(
    struct mcclCudaGraph graph, mcStream_t a, struct mcclStrongStream* b,
    bool b_subsumes_a
  ) {
  #if ROCM_VERSION >= 60100
    if (graph.graph == nullptr) {
      if (b->serialEventNeedsRecord) {
        b->serialEventNeedsRecord = false;
        CUDACHECK(mcEventRecord(b->serialEvent, b->cudaStream));
      }
      CUDACHECK(mcStreamWaitEvent(a, b->serialEvent, 0));
    } else {
      struct mcclStrongStreamGraph* bg = b->graphHead;
      NCCLCHECK(checkGraphId(bg, graph.graphId));
      CUDACHECK(hipStreamUpdateCaptureDependencies(a, bg->tipNodes, bg->tipCount,
        b_subsumes_a ? cudaStreamSetCaptureDependencies : cudaStreamAddCaptureDependencies
      ));
    }
  #else
    CUDACHECK(mcEventRecord(b->scratchEvent, b->cudaStream));
    CUDACHECK(mcStreamWaitEvent(a, b->scratchEvent, 0));
  #endif
  return mcclSuccess;
}

mcclResult_t mcclStrongStreamSynchronize(struct mcclStrongStream* ss) {
  #if ROCM_VERSION >= 60100
    CUDACHECK(mcStreamWaitEvent(ss->cudaStream, ss->serialEvent, 0));
    ss->serialEventNeedsRecord = false;
  #endif
  CUDACHECK(mcStreamSynchronize(ss->cudaStream));
  return mcclSuccess;
}
