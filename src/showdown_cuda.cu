#include "solver_engine/showdown.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <stdexcept>
#include <string>

namespace solver {
namespace {

inline void cuda_check(cudaError_t err, const char* msg) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
  }
}

__device__ __forceinline__ int d_colex2(int c0, int c1) {
  return c0 + ((c1 * (c1 - 1)) >> 1);
}

__device__ __forceinline__ int d_colex3(int c0, int c1, int c2) {
  return c0 + ((c1 * (c1 - 1)) >> 1) + ((c2 * (c2 - 1) * (c2 - 2)) / 6);
}

// Batched NLHE (k=2) river showdown: 1 threadblock per board in batch.
// Shared memory footprint: 48 floats (192 bytes).
__global__ void showdown_nlhe_kernel(const uint32_t* __restrict__ packed,
                                     const int32_t* __restrict__ rank_offsets,
                                     int num_ranks,
                                     int num_combos,
                                     const float* __restrict__ opp_batch,
                                     float* __restrict__ ev_batch,
                                     float* __restrict__ disjoint_batch) {
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;

  const float* __restrict__ opp = opp_batch + static_cast<size_t>(b) * num_combos;
  float* __restrict__ ev = ev_batch + static_cast<size_t>(b) * num_combos;
  float* __restrict__ disj =
      disjoint_batch ? (disjoint_batch + static_cast<size_t>(b) * num_combos) : nullptr;

  __shared__ float r0;
  __shared__ float r1[47];

  if (tid == 0) r0 = 0.0f;
  if (tid < 47) r1[tid] = 0.0f;
  __syncthreads();

  for (int g = 0; g < num_ranks; ++g) {
    const int beg = rank_offsets[g];
    const int end = rank_offsets[g + 1];

    // Query W(s) before group g.
    for (int s = beg + tid; s < end; s += bdim) {
      const uint32_t p = packed[s];
      const int c0 = p & 0xFF;
      const int c1 = (p >> 8) & 0xFF;
      ev[s] = r0 - r1[c0] - r1[c1];
    }
    __syncthreads();

    // Accumulate group g into R0, R1.
    for (int s = beg + tid; s < end; s += bdim) {
      const float w = opp[s];
      if (w != 0.0f) {
        const uint32_t p = packed[s];
        const int c0 = p & 0xFF;
        const int c1 = (p >> 8) & 0xFF;
        atomicAdd(&r0, w);
        atomicAdd(&r1[c0], w);
        atomicAdd(&r1[c1], w);
      }
    }
    __syncthreads();

    // Add W(s) + T(s) after group g.
    for (int s = beg + tid; s < end; s += bdim) {
      const uint32_t p = packed[s];
      const int c0 = p & 0xFF;
      const int c1 = (p >> 8) & 0xFF;
      ev[s] += (r0 - r1[c0] - r1[c1] + opp[s]);
    }
    __syncthreads();
  }

  // Final pass: subtract D_all(s).
  for (int s = tid; s < num_combos; s += bdim) {
    const uint32_t p = packed[s];
    const int c0 = p & 0xFF;
    const int c1 = (p >> 8) & 0xFF;
    const float d_all = r0 - r1[c0] - r1[c1] + opp[s];
    ev[s] -= d_all;
    if (disj) disj[s] = d_all;
  }
}

// Batched PLO4 (k=4) river showdown: 1 threadblock per board in batch.
// Dynamic shared memory holds R0 (1) + R1 (47) + R2 (1081) + R3 (16215) = 17,344 floats (69,376 B).
constexpr int kPlo4SmemFloats = 1 + 47 + 1081 + 16215;

__global__ void showdown_plo4_kernel(const uint32_t* __restrict__ packed,
                                     const int32_t* __restrict__ rank_offsets,
                                     int num_ranks,
                                     int num_combos,
                                     const float* __restrict__ opp_batch,
                                     float* __restrict__ ev_batch,
                                     float* __restrict__ disjoint_batch) {
  extern __shared__ float smem[];
  float* r0 = smem;
  float* r1 = smem + 1;
  float* r2 = smem + 48;
  float* r3 = smem + 48 + 1081;

  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;

  const float* __restrict__ opp = opp_batch + static_cast<size_t>(b) * num_combos;
  float* __restrict__ ev = ev_batch + static_cast<size_t>(b) * num_combos;
  float* __restrict__ disj =
      disjoint_batch ? (disjoint_batch + static_cast<size_t>(b) * num_combos) : nullptr;

  for (int i = tid; i < kPlo4SmemFloats; i += bdim) {
    smem[i] = 0.0f;
  }
  __syncthreads();

  auto query = [&](uint32_t p) -> float {
    const int c0 = p & 0xFF;
    const int c1 = (p >> 8) & 0xFF;
    const int c2 = (p >> 16) & 0xFF;
    const int c3 = (p >> 24) & 0xFF;

    const float s1 = r1[c0] + r1[c1] + r1[c2] + r1[c3];
    const float s2 = r2[d_colex2(c0, c1)] + r2[d_colex2(c0, c2)] +
                     r2[d_colex2(c0, c3)] + r2[d_colex2(c1, c2)] +
                     r2[d_colex2(c1, c3)] + r2[d_colex2(c2, c3)];
    const float s3 = r3[d_colex3(c0, c1, c2)] + r3[d_colex3(c0, c1, c3)] +
                     r3[d_colex3(c0, c2, c3)] + r3[d_colex3(c1, c2, c3)];
    return (*r0) - s1 + s2 - s3;
  };

  for (int g = 0; g < num_ranks; ++g) {
    const int beg = rank_offsets[g];
    const int end = rank_offsets[g + 1];

    // Query W(s) before group g.
    for (int s = beg + tid; s < end; s += bdim) {
      ev[s] = query(packed[s]);
    }
    __syncthreads();

    // Accumulate group g into R0..R3 in shared memory.
    for (int s = beg + tid; s < end; s += bdim) {
      const float w = opp[s];
      if (w != 0.0f) {
        const uint32_t p = packed[s];
        const int c0 = p & 0xFF;
        const int c1 = (p >> 8) & 0xFF;
        const int c2 = (p >> 16) & 0xFF;
        const int c3 = (p >> 24) & 0xFF;

        atomicAdd(r0, w);
        atomicAdd(&r1[c0], w);
        atomicAdd(&r1[c1], w);
        atomicAdd(&r1[c2], w);
        atomicAdd(&r1[c3], w);

        atomicAdd(&r2[d_colex2(c0, c1)], w);
        atomicAdd(&r2[d_colex2(c0, c2)], w);
        atomicAdd(&r2[d_colex2(c0, c3)], w);
        atomicAdd(&r2[d_colex2(c1, c2)], w);
        atomicAdd(&r2[d_colex2(c1, c3)], w);
        atomicAdd(&r2[d_colex2(c2, c3)], w);

        atomicAdd(&r3[d_colex3(c0, c1, c2)], w);
        atomicAdd(&r3[d_colex3(c0, c1, c3)], w);
        atomicAdd(&r3[d_colex3(c0, c2, c3)], w);
        atomicAdd(&r3[d_colex3(c1, c2, c3)], w);
      }
    }
    __syncthreads();

    // Add W(s) + T(s) after group g.
    for (int s = beg + tid; s < end; s += bdim) {
      ev[s] += query(packed[s]) + opp[s];
    }
    __syncthreads();
  }

  // Final pass: subtract D_all(s).
  for (int s = tid; s < num_combos; s += bdim) {
    const float d_all = query(packed[s]) + opp[s];
    ev[s] -= d_all;
    if (disj) disj[s] = d_all;
  }
}

}  // namespace

struct CudaShowdownRunner::Impl {
  int k = 0;
  int num_combos = 0;
  int num_ranks = 0;
  int batch_size = 0;

  uint32_t* d_packed = nullptr;
  int32_t* d_rank_offsets = nullptr;
  float* d_opp = nullptr;
  float* d_ev = nullptr;
  float* d_disjoint = nullptr;

  ~Impl() {
    if (d_packed) cudaFree(d_packed);
    if (d_rank_offsets) cudaFree(d_rank_offsets);
    if (d_opp) cudaFree(d_opp);
    if (d_ev) cudaFree(d_ev);
    if (d_disjoint) cudaFree(d_disjoint);
  }
};

CudaShowdownRunner::CudaShowdownRunner(const SortedRiverHands& hands, int batch_size)
    : impl_(std::make_unique<Impl>()) {
  impl_->k = hands.k;
  impl_->num_combos = hands.num_combos;
  impl_->num_ranks = hands.num_ranks;
  impl_->batch_size = batch_size;

  const size_t total = static_cast<size_t>(batch_size) * hands.num_combos;
  cuda_check(cudaMalloc(&impl_->d_packed, hands.num_combos * sizeof(uint32_t)), "cudaMalloc packed");
  cuda_check(cudaMalloc(&impl_->d_rank_offsets, (hands.num_ranks + 1) * sizeof(int32_t)),
             "cudaMalloc rank_offsets");
  cuda_check(cudaMalloc(&impl_->d_opp, total * sizeof(float)), "cudaMalloc opp");
  cuda_check(cudaMalloc(&impl_->d_ev, total * sizeof(float)), "cudaMalloc ev");
  cuda_check(cudaMalloc(&impl_->d_disjoint, total * sizeof(float)), "cudaMalloc disjoint");

  cuda_check(cudaMemcpy(impl_->d_packed, hands.sorted_packed.data(),
                        hands.num_combos * sizeof(uint32_t), cudaMemcpyHostToDevice),
             "cudaMemcpy packed");
  cuda_check(cudaMemcpy(impl_->d_rank_offsets, hands.rank_offsets.data(),
                        (hands.num_ranks + 1) * sizeof(int32_t), cudaMemcpyHostToDevice),
             "cudaMemcpy rank_offsets");

  if (impl_->k == 4) {
    constexpr size_t smem_bytes = kPlo4SmemFloats * sizeof(float);
    cuda_check(cudaFuncSetAttribute(showdown_plo4_kernel,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(smem_bytes)),
               "cudaFuncSetAttribute smem");
  }
}

CudaShowdownRunner::~CudaShowdownRunner() = default;

void CudaShowdownRunner::upload_opp_reach(std::span<const float> host_opp_batch) {
  const size_t bytes = host_opp_batch.size() * sizeof(float);
  cuda_check(cudaMemcpy(impl_->d_opp, host_opp_batch.data(), bytes, cudaMemcpyHostToDevice),
             "upload opp_reach");
}

void CudaShowdownRunner::run_kernel() {
  if (impl_->k == 2) {
    showdown_nlhe_kernel<<<impl_->batch_size, 256>>>(
        impl_->d_packed, impl_->d_rank_offsets, impl_->num_ranks, impl_->num_combos,
        impl_->d_opp, impl_->d_ev, impl_->d_disjoint);
  } else {
    constexpr size_t smem_bytes = kPlo4SmemFloats * sizeof(float);
    showdown_plo4_kernel<<<impl_->batch_size, 256, smem_bytes>>>(
        impl_->d_packed, impl_->d_rank_offsets, impl_->num_ranks, impl_->num_combos,
        impl_->d_opp, impl_->d_ev, impl_->d_disjoint);
  }
  cuda_check(cudaGetLastError(), "kernel launch");
}

void CudaShowdownRunner::download_results(std::span<float> host_ev_batch,
                                          std::span<float> host_disjoint_batch) {
  cuda_check(cudaMemcpy(host_ev_batch.data(), impl_->d_ev,
                        host_ev_batch.size() * sizeof(float), cudaMemcpyDeviceToHost),
             "download ev");
  if (!host_disjoint_batch.empty()) {
    cuda_check(cudaMemcpy(host_disjoint_batch.data(), impl_->d_disjoint,
                          host_disjoint_batch.size() * sizeof(float), cudaMemcpyDeviceToHost),
               "download disjoint");
  }
}

void CudaShowdownRunner::sync() {
  cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
}

}  // namespace solver
