/*************************************************************************
 * Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef NCCL_STRONGSTREAM_H_
#define NCCL_STRONGSTREAM_H_

#include "mccl.h"
#include "checks.h"

#include <stdint.h>

/* mcclCudaGraph: Wraps a cudaGraph_t so that we can support pre-graph CUDA runtimes
 * easily.
 */
struct mcclCudaGraph {
#if ROCM_VERSION >= 60100
  cudaGraph_t graph;
  unsigned long long graphId;
#endif
};

inline struct mcclCudaGraph mcclCudaGraphNone() {
  struct mcclCudaGraph tmp;
  #if ROCM_VERSION >= 60100
    tmp.graph = nullptr;
    tmp.graphId = ULLONG_MAX;
  #endif
  return tmp;
}

inline bool mcclCudaGraphValid(struct mcclCudaGraph graph) {
  #if ROCM_VERSION >= 60100
    return graph.graph != nullptr;
  #else
    return false;
  #endif
}

inline bool mcclCudaGraphSame(struct mcclCudaGraph a, struct mcclCudaGraph b) {
  #if ROCM_VERSION >= 60100
    return a.graphId == b.graphId;
  #else
    return true;
  #endif
}

mcclResult_t mcclCudaGetCapturingGraph(struct mcclCudaGraph* graph, mcStream_t stream);
mcclResult_t mcclCudaGraphAddDestructor(struct mcclCudaGraph graph, mcHostFn_t fn, void* arg);

/* mcclStrongStream: An abstraction over CUDA streams that do not lose their
 * identity while being captured. Regular streams have the deficiency that the
 * captured form of a stream in one graph launch has no relation to the
 * uncaptured stream or to the captured form in other graph launches. This makes
 * streams unfit for the use of serializing access to a persistent resource.
 * Strong streams have been introduced to address this need.
 *
 * - All updates to a strong stream must be enclosed by a Acquire/Release pair.
 *
 * - The Acquire, Release, and all updates take a mcclCudaGraph parameter
 *   indicating the currently capturing graph (or none). This parameter must be
 *   the same for the entire sequence of {Acquire; ...; Release}.
 *
 * - An {Acquire; ...; Release} sequence must not be concurrent with any
 *   other operations against the strong stream including graph launches which
 *   reference this stream.
 */
struct mcclStrongStream;

mcclResult_t mcclStrongStreamConstruct(struct mcclStrongStream* ss);
mcclResult_t mcclStrongStreamDestruct(struct mcclStrongStream* ss);

// Acquire-fence the strong stream.
mcclResult_t mcclStrongStreamAcquire(
  struct mcclCudaGraph graph, struct mcclStrongStream* ss
);

// Acquire-fence the strong stream assuming no graph is capturing. This permits
// the caller to enqueue directly to the `ss->cudaStream` member using native CUDA
// calls. Strong stream still must be released via:
//   mcclStrongStreamRelease(mcclCudaGraphNone(), ss);
mcclResult_t mcclStrongStreamAcquireUncaptured(struct mcclStrongStream* ss);

// Release-fence of the strong stream.
mcclResult_t mcclStrongStreamRelease(struct mcclCudaGraph graph, struct mcclStrongStream* ss);

// Add a host launch to the stream.
mcclResult_t mcclStrongStreamLaunchHost(
  struct mcclCudaGraph graph, struct mcclStrongStream* ss,
  mcHostFn_t fn, void* arg
);
// Add a kernel launch to the stream.
mcclResult_t mcclStrongStreamLaunchKernel(
  struct mcclCudaGraph graph, struct mcclStrongStream* ss,
  void* fn, dim3 grid, dim3 block, void** args, size_t sharedMemBytes
);

// Cause `a` to wait for the current state `b`. Both `a` and `b` must be acquired.
// `b_subsumes_a` indicates that all work in `a` is already present in `b`, thus
// we want to fast-forward `a` to be a clone of `b`. Knowing this permits the
// implementation to induce few graph dependencies.
mcclResult_t mcclStrongStreamWaitStream(
  struct mcclCudaGraph graph, struct mcclStrongStream* a, struct mcclStrongStream* b, bool b_subsumes_a=false
);
// `b` must be capturing within `graph`.
mcclResult_t mcclStrongStreamWaitStream(
  struct mcclCudaGraph graph, struct mcclStrongStream* a, mcStream_t b, bool b_subsumes_a=false
);
// `a` must be capturing within `graph`.
mcclResult_t mcclStrongStreamWaitStream(
  struct mcclCudaGraph graph, mcStream_t a, struct mcclStrongStream* b, bool b_subsumes_a=false
);

// Synchrnoization does not need the strong stream to be acquired.
mcclResult_t mcclStrongStreamSynchronize(struct mcclStrongStream* ss);

////////////////////////////////////////////////////////////////////////////////

struct mcclStrongStreamGraph; // internal to mcclStrongStream

struct mcclStrongStream {
  // Used when not graph capturing.
  mcStream_t cudaStream;
#if ROCM_VERSION >= 60100
  // The event used to establish order between graphs and streams. During acquire
  // this event is waited on, during release it is recorded to.
  cudaEvent_t serialEvent;
  // This stream ever appeared in a graph capture.
  bool everCaptured;
  // Tracks whether serialEvent needs to be recorded to upon Release().
  bool serialEventNeedsRecord;
  struct mcclStrongStreamGraph* graphHead;
#else
  mcEvent_t scratchEvent;
#endif
};

#endif
