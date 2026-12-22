#include "solver_engine/river_solver.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cassert>
#include <stdexcept>
#include <string>
#include <vector>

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

__device__ __forceinline__ float warp_reduce_sum(float val) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
  }
  return val;
}

struct RivDcfrParams {
  float pos_disc;
  float neg_disc;
  float strat_w;
};

// 1-thread device kernel to advance DCFR iteration counter inside a CUDA Graph.
__global__ void inc_iter_kernel(int* d_iter, RivDcfrParams* d_p) {
  int it = (*d_iter) + 1;
  *d_iter = it;
  float t = static_cast<float>(it);
  float t15 = t * sqrtf(t);
  d_p->pos_disc = t15 / (t15 + 1.0f);
  d_p->neg_disc = 0.5f;
  float r = t / (t + 1.0f);
  d_p->strat_w = r * r;
}

// Forward pass at an Action node using DCFR (BF16 regrets/cur_strat + FP32 cum_strat).
__global__ void forward_action_bf16_kernel(
    int n, int num_actions, int acting_is_traverser, const RivDcfrParams* __restrict__ d_dcfr,
    const __nv_bfloat16* __restrict__ reg,
    float* __restrict__ cum_strat,
    __nv_bfloat16* __restrict__ cur_strat,
    const uint8_t* __restrict__ is_locked,
    const float* __restrict__ fixed_strat,
    const float* __restrict__ parent_p_reach,
    const float* __restrict__ parent_opp_reach,
    const int32_t* __restrict__ child_ids,
    float* __restrict__ all_node_reach_opp,
    float* __restrict__ all_node_reach_hero) {
  const int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= n) return;

  float s[8];
  const bool locked = (is_locked != nullptr) && (is_locked[h] != 0);
  if (locked) {
    for (int a = 0; a < num_actions; ++a) {
      s[a] = fixed_strat[static_cast<size_t>(a) * n + h];
    }
  } else {
    float sum = 0.0f;
    for (int a = 0; a < num_actions; ++a) {
      const size_t idx = static_cast<size_t>(a) * n + h;
      float pr = __bfloat162float(reg[idx]);
      pr = (pr > 0.0f) ? pr : 0.0f;
      s[a] = pr;
      sum += pr;
    }
    const float inv_a = 1.0f / static_cast<float>(num_actions);
    if (sum > 1e-20f) {
      const float inv_s = 1.0f / sum;
      for (int a = 0; a < num_actions; ++a) s[a] *= inv_s;
    } else {
      for (int a = 0; a < num_actions; ++a) s[a] = inv_a;
    }
  }

  const float p_r = parent_p_reach[h];
  const float opp_r = parent_opp_reach[h];
  const float sw = d_dcfr->strat_w;

  for (int a = 0; a < num_actions; ++a) {
    const float sa = s[a];
    cur_strat[static_cast<size_t>(a) * n + h] = __float2bfloat16(sa);
    const int32_t cid = child_ids[a];
    if (acting_is_traverser) {
      all_node_reach_hero[static_cast<size_t>(cid) * n + h] = p_r * sa;
      all_node_reach_opp[static_cast<size_t>(cid) * n + h] = opp_r;
    } else {
      cum_strat[static_cast<size_t>(a) * n + h] =
          cum_strat[static_cast<size_t>(a) * n + h] * sw + opp_r * sa;
      all_node_reach_hero[static_cast<size_t>(cid) * n + h] = p_r;
      all_node_reach_opp[static_cast<size_t>(cid) * n + h] = opp_r * sa;
    }
  }
}

__global__ void backward_action_bf16_kernel(
    int n, int num_actions, int acting_is_traverser,
    const RivDcfrParams* __restrict__ d_dcfr,
    const __nv_bfloat16* __restrict__ cur_strat,
    __nv_bfloat16* __restrict__ reg,
    const uint8_t* __restrict__ is_locked,
    const int32_t* __restrict__ child_ids,
    const float* __restrict__ all_node_cfv,
    float* __restrict__ out_cfv) {
  const int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= n) return;

  if (acting_is_traverser) {
    float node_val = 0.0f;
    float child_v[8];
    for (int a = 0; a < num_actions; ++a) {
      const float cv = all_node_cfv[static_cast<size_t>(child_ids[a]) * n + h];
      child_v[a] = cv;
      node_val += __bfloat162float(cur_strat[static_cast<size_t>(a) * n + h]) * cv;
    }
    out_cfv[h] = node_val;

    if (is_locked != nullptr && is_locked[h] != 0) return;

    const float pd = d_dcfr->pos_disc;
    const float nd = d_dcfr->neg_disc;
    for (int a = 0; a < num_actions; ++a) {
      const float ir = child_v[a] - node_val;
      const size_t idx = static_cast<size_t>(a) * n + h;
      float cur_r = __bfloat162float(reg[idx]);
      cur_r = (cur_r > 0.0f) ? (cur_r * pd) : (cur_r * nd);
      reg[idx] = __float2bfloat16(cur_r + ir);
    }
  } else {
    float sum = 0.0f;
    for (int a = 0; a < num_actions; ++a) {
      sum += all_node_cfv[static_cast<size_t>(child_ids[a]) * n + h];
    }
    out_cfv[h] = sum;
  }
}

__global__ void batched_showdown_nlhe_kernel(const uint32_t* __restrict__ packed,
                                             const int32_t* __restrict__ rank_offsets,
                                             int num_ranks, int n,
                                             const int32_t* __restrict__ sd_node_ids,
                                             const float* __restrict__ sd_half_net_pot,
                                             const float* __restrict__ sd_half_total_net,
                                             const float* __restrict__ all_opp_reach,
                                             float* __restrict__ all_cfv) {
  const int b = blockIdx.x;
  const int32_t nid = sd_node_ids[b];
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int lane = tid & 31;

  const float* __restrict__ opp = all_opp_reach + static_cast<size_t>(nid) * n;
  float* __restrict__ cfv = all_cfv + static_cast<size_t>(nid) * n;

  __shared__ float r0;
  __shared__ float r1[47];
  if (tid == 0) r0 = 0.0f;
  if (tid < 47) r1[tid] = 0.0f;
  __syncthreads();

  for (int g = 0; g < num_ranks; ++g) {
    const int beg = rank_offsets[g];
    const int end = rank_offsets[g + 1];

    for (int s = beg + tid; s < end; s += bdim) {
      const uint32_t p = packed[s];
      cfv[s] = r0 - r1[p & 0xFF] - r1[(p >> 8) & 0xFF];
    }
    __syncthreads();

    float local_r0 = 0.0f;
    for (int s = beg + tid; s < end; s += bdim) {
      const float w = opp[s];
      if (w != 0.0f) {
        const uint32_t p = packed[s];
        local_r0 += w;
        atomicAdd(&r1[p & 0xFF], w);
        atomicAdd(&r1[(p >> 8) & 0xFF], w);
      }
    }
    local_r0 = warp_reduce_sum(local_r0);
    if (lane == 0 && local_r0 != 0.0f) atomicAdd(&r0, local_r0);
    __syncthreads();

    for (int s = beg + tid; s < end; s += bdim) {
      const uint32_t p = packed[s];
      cfv[s] += (r0 - r1[p & 0xFF] - r1[(p >> 8) & 0xFF] + opp[s]);
    }
    __syncthreads();
  }

  const float c_disj = sd_half_net_pot[b];
  const float c_ev = sd_half_total_net[b];
  for (int s = tid; s < n; s += bdim) {
    const uint32_t p = packed[s];
    const float d_all = r0 - r1[p & 0xFF] - r1[(p >> 8) & 0xFF] + opp[s];
    const float wl = cfv[s] - d_all;
    cfv[s] = c_disj * d_all + c_ev * wl;
  }
}

__global__ void batched_fold_nlhe_kernel(const uint32_t* __restrict__ packed, int n,
                                         const int32_t* __restrict__ fold_node_ids,
                                         const float* __restrict__ fold_payoffs,
                                         const float* __restrict__ all_opp_reach,
                                         float* __restrict__ all_cfv) {
  const int b = blockIdx.x;
  const int32_t nid = fold_node_ids[b];
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int lane = tid & 31;

  const float* __restrict__ opp = all_opp_reach + static_cast<size_t>(nid) * n;
  float* __restrict__ cfv = all_cfv + static_cast<size_t>(nid) * n;

  __shared__ float r0;
  __shared__ float r1[47];
  if (tid == 0) r0 = 0.0f;
  if (tid < 47) r1[tid] = 0.0f;
  __syncthreads();

  float local_r0 = 0.0f;
  for (int s = tid; s < n; s += bdim) {
    const float w = opp[s];
    if (w != 0.0f) {
      const uint32_t p = packed[s];
      local_r0 += w;
      atomicAdd(&r1[p & 0xFF], w);
      atomicAdd(&r1[(p >> 8) & 0xFF], w);
    }
  }
  local_r0 = warp_reduce_sum(local_r0);
  if (lane == 0 && local_r0 != 0.0f) atomicAdd(&r0, local_r0);
  __syncthreads();

  const float pay = fold_payoffs[b];
  for (int s = tid; s < n; s += bdim) {
    const uint32_t p = packed[s];
    const float d_all = r0 - r1[p & 0xFF] - r1[(p >> 8) & 0xFF] + opp[s];
    cfv[s] = pay * d_all;
  }
}

// 8-way privatized r1_sub[8][47] reduces r1 shared-memory atomic contention by 8x!
constexpr int kR1Groups = 8;
constexpr int kPlo4SmemFloats = 1 + 47 + (kR1Groups * 47) + 1081 + 16215;

__global__ void batched_showdown_plo4_kernel(const uint32_t* __restrict__ packed,
                                             const int32_t* __restrict__ rank_offsets,
                                             int num_ranks, int n,
                                             const int32_t* __restrict__ sd_node_ids,
                                             const float* __restrict__ sd_half_net_pot,
                                             const float* __restrict__ sd_half_total_net,
                                             const float* __restrict__ all_opp_reach,
                                             float* __restrict__ all_cfv) {
  extern __shared__ float smem[];
  float* r0 = smem;
  float* r1 = smem + 1;
  float* r1_sub = smem + 48;
  float* r2 = r1_sub + (kR1Groups * 47);
  float* r3 = r2 + 1081;

  const int b = blockIdx.x;
  const int32_t nid = sd_node_ids[b];
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int lane = tid & 31;
  const int r1_grp = (tid >> 7) & (kR1Groups - 1);  // 8 groups across 1024 threads
  float* my_r1 = r1_sub + r1_grp * 47;

  const float* __restrict__ opp = all_opp_reach + static_cast<size_t>(nid) * n;
  float* __restrict__ cfv = all_cfv + static_cast<size_t>(nid) * n;

  for (int i = tid; i < kPlo4SmemFloats; i += bdim) smem[i] = 0.0f;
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

    for (int s = beg + tid; s < end; s += bdim) cfv[s] = query(packed[s]);
    __syncthreads();

    float local_r0 = 0.0f;
    for (int s = beg + tid; s < end; s += bdim) {
      const float w = opp[s];
      if (w != 0.0f) {
        const uint32_t p = packed[s];
        const int c0 = p & 0xFF;
        const int c1 = (p >> 8) & 0xFF;
        const int c2 = (p >> 16) & 0xFF;
        const int c3 = (p >> 24) & 0xFF;

        local_r0 += w;
        atomicAdd(&my_r1[c0], w);
        atomicAdd(&my_r1[c1], w);
        atomicAdd(&my_r1[c2], w);
        atomicAdd(&my_r1[c3], w);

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
    local_r0 = warp_reduce_sum(local_r0);
    if (lane == 0 && local_r0 != 0.0f) atomicAdd(r0, local_r0);
    __syncthreads();

    // Merge 8 privatized r1 banks into r1[0..46] (1 cycle!).
    if (tid < 47) {
      float sum = 0.0f;
      for (int k = 0; k < kR1Groups; ++k) sum += r1_sub[k * 47 + tid];
      r1[tid] = sum;
    }
    __syncthreads();

    for (int s = beg + tid; s < end; s += bdim) cfv[s] += query(packed[s]) + opp[s];
    __syncthreads();
  }

  const float c_disj = sd_half_net_pot[b];
  const float c_ev = sd_half_total_net[b];
  for (int s = tid; s < n; s += bdim) {
    const float d_all = query(packed[s]) + opp[s];
    const float wl = cfv[s] - d_all;
    cfv[s] = c_disj * d_all + c_ev * wl;
  }
}

__global__ void batched_fold_plo4_kernel(const uint32_t* __restrict__ packed, int n,
                                         const int32_t* __restrict__ fold_node_ids,
                                         const float* __restrict__ fold_payoffs,
                                         const float* __restrict__ all_opp_reach,
                                         float* __restrict__ all_cfv) {
  extern __shared__ float smem[];
  float* r0 = smem;
  float* r1 = smem + 1;
  float* r1_sub = smem + 48;
  float* r2 = r1_sub + (kR1Groups * 47);
  float* r3 = r2 + 1081;

  const int b = blockIdx.x;
  const int32_t nid = fold_node_ids[b];
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int lane = tid & 31;
  const int r1_grp = (tid >> 7) & (kR1Groups - 1);
  float* my_r1 = r1_sub + r1_grp * 47;

  const float* __restrict__ opp = all_opp_reach + static_cast<size_t>(nid) * n;
  float* __restrict__ cfv = all_cfv + static_cast<size_t>(nid) * n;

  for (int i = tid; i < kPlo4SmemFloats; i += bdim) smem[i] = 0.0f;
  __syncthreads();

  float local_r0 = 0.0f;
  for (int s = tid; s < n; s += bdim) {
    const float w = opp[s];
    if (w != 0.0f) {
      const uint32_t p = packed[s];
      const int c0 = p & 0xFF;
      const int c1 = (p >> 8) & 0xFF;
      const int c2 = (p >> 16) & 0xFF;
      const int c3 = (p >> 24) & 0xFF;

      local_r0 += w;
      atomicAdd(&my_r1[c0], w);
      atomicAdd(&my_r1[c1], w);
      atomicAdd(&my_r1[c2], w);
      atomicAdd(&my_r1[c3], w);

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
  local_r0 = warp_reduce_sum(local_r0);
  if (lane == 0 && local_r0 != 0.0f) atomicAdd(r0, local_r0);
  __syncthreads();

  if (tid < 47) {
    float sum = 0.0f;
    for (int k = 0; k < kR1Groups; ++k) sum += r1_sub[k * 47 + tid];
    r1[tid] = sum;
  }
  __syncthreads();

  const float pay = fold_payoffs[b];
  for (int s = tid; s < n; s += bdim) {
    const uint32_t p = packed[s];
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
    const float d_all = (*r0) - s1 + s2 - s3 + opp[s];
    cfv[s] = pay * d_all;
  }
}

struct GpuNodeLock {
  uint8_t* d_is_locked = nullptr;
  float* d_fixed_strat = nullptr;
  NodeLock host_copy;

  void free_gpu() {
    if (d_is_locked) { cudaFree(d_is_locked); d_is_locked = nullptr; }
    if (d_fixed_strat) { cudaFree(d_fixed_strat); d_fixed_strat = nullptr; }
  }
};

}  // namespace

struct CudaRiverSolver::Impl {
  const GameTree& tree;
  const SortedRiverHands& hands;
  int n = 0;
  int iter = 0;
  size_t total_vram = 0;

  std::vector<float> host_init[2];
  std::vector<GpuNodeLock> locks;

  cudaStream_t stream = nullptr;
  cudaGraph_t step_graph = nullptr;
  cudaGraphExec_t step_graph_exec = nullptr;
  bool graph_dirty = true;

  int* d_iter = nullptr;
  RivDcfrParams* d_dcfr = nullptr;

  uint32_t* d_packed = nullptr;
  int32_t* d_rank_offsets = nullptr;
  float* d_init_reach[2] = {nullptr, nullptr};

  __nv_bfloat16* d_regrets = nullptr;
  __nv_bfloat16* d_cur_strat = nullptr;
  float* d_cum_strat = nullptr;

  float* d_node_reach_hero = nullptr;
  float* d_node_reach_opp = nullptr;
  float* d_node_cfv = nullptr;

  int32_t* d_action_children = nullptr;
  int32_t* d_sd_node_ids = nullptr;
  float* d_sd_half_net_pot = nullptr;
  float* d_sd_half_total_net = nullptr;

  int32_t* d_fold_node_ids = nullptr;
  float* d_fold_payoffs[2] = {nullptr, nullptr};

  Impl(const GameTree& t, const SortedRiverHands& h)
      : tree(t), hands(h), n(h.num_combos), locks(t.action_nodes.size()) {}

  void destroy_graph() {
    if (step_graph_exec) { cudaGraphExecDestroy(step_graph_exec); step_graph_exec = nullptr; }
    if (step_graph) { cudaGraphDestroy(step_graph); step_graph = nullptr; }
    graph_dirty = true;
  }

  ~Impl() {
    destroy_graph();
    if (stream) cudaStreamDestroy(stream);
    for (auto& l : locks) l.free_gpu();
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(d_iter);
    freep(d_dcfr);
    freep(d_packed);
    freep(d_rank_offsets);
    freep(d_init_reach[0]);
    freep(d_init_reach[1]);
    freep(d_regrets);
    freep(d_cur_strat);
    freep(d_cum_strat);
    freep(d_node_reach_hero);
    freep(d_node_reach_opp);
    freep(d_node_cfv);
    freep(d_action_children);
    freep(d_sd_node_ids);
    freep(d_sd_half_net_pot);
    freep(d_sd_half_total_net);
    freep(d_fold_node_ids);
    freep(d_fold_payoffs[0]);
    freep(d_fold_payoffs[1]);
  }

  template <typename T>
  void alloc(T*& ptr, size_t count, const char* name) {
    size_t bytes = count * sizeof(T);
    cuda_check(cudaMalloc(&ptr, bytes), name);
    total_vram += bytes;
  }
};

CudaRiverSolver::CudaRiverSolver(const GameTree& tree,
                                 const SortedRiverHands& hands,
                                 std::span<const float> oop_init_sorted,
                                 std::span<const float> ip_init_sorted)
    : impl_(std::make_unique<Impl>(tree, hands)) {
  auto& im = *impl_;
  cuda_check(cudaStreamCreate(&im.stream), "stream create");

  const int n = im.n;
  const int num_nodes = static_cast<int>(tree.nodes.size());
  const size_t edge_elems = static_cast<size_t>(tree.total_action_edges) * n;
  const size_t node_floats = static_cast<size_t>(num_nodes) * n;

  im.host_init[0].assign(oop_init_sorted.begin(), oop_init_sorted.end());
  im.host_init[1].assign(ip_init_sorted.begin(), ip_init_sorted.end());

  im.alloc(im.d_iter, 1, "d_iter");
  im.alloc(im.d_dcfr, 1, "d_dcfr");
  cuda_check(cudaMemset(im.d_iter, 0, sizeof(int)), "zero iter");

  im.alloc(im.d_packed, n, "packed");
  im.alloc(im.d_rank_offsets, hands.num_ranks + 1, "ro");
  cuda_check(cudaMemcpy(im.d_packed, hands.sorted_packed.data(), n * sizeof(uint32_t),
                        cudaMemcpyHostToDevice), "cpy packed");
  cuda_check(cudaMemcpy(im.d_rank_offsets, hands.rank_offsets.data(),
                        (hands.num_ranks + 1) * sizeof(int32_t), cudaMemcpyHostToDevice), "cpy ro");

  for (int p = 0; p < 2; ++p) {
    im.alloc(im.d_init_reach[p], n, "init");
    cuda_check(cudaMemcpy(im.d_init_reach[p], im.host_init[p].data(), n * sizeof(float),
                          cudaMemcpyHostToDevice), "cpy init");
  }

  im.alloc(im.d_regrets, edge_elems, "reg_bf16");
  im.alloc(im.d_cur_strat, edge_elems, "cur_bf16");
  im.alloc(im.d_cum_strat, edge_elems, "cum_fp32");
  cuda_check(cudaMemset(im.d_regrets, 0, edge_elems * sizeof(__nv_bfloat16)), "zero reg");
  cuda_check(cudaMemset(im.d_cum_strat, 0, edge_elems * sizeof(float)), "zero cum");

  im.alloc(im.d_node_reach_hero, node_floats, "rh");
  im.alloc(im.d_node_reach_opp, node_floats, "ropp");
  im.alloc(im.d_node_cfv, node_floats, "cfv");

  std::vector<int32_t> h_children(tree.total_action_edges);
  for (size_t aid = 0; aid < tree.action_nodes.size(); ++aid) {
    const TreeNode& node = tree.nodes[tree.action_nodes[aid]];
    const int32_t edge_off = tree.node_edge_offset[aid];
    for (int a = 0; a < node.num_actions; ++a) {
      h_children[edge_off + a] = tree.actions[node.action_offset + a].child;
    }
  }
  im.alloc(im.d_action_children, h_children.size(), "ac");
  cuda_check(cudaMemcpy(im.d_action_children, h_children.data(),
                        h_children.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "cpy ac");

  const int num_sd = static_cast<int>(tree.showdown_nodes.size());
  if (num_sd > 0) {
    std::vector<float> h_half_net(num_sd), h_half_tot(num_sd);
    for (int i = 0; i < num_sd; ++i) {
      const TreeNode& node = tree.nodes[tree.showdown_nodes[i]];
      h_half_net[i] = 0.5f * (tree.config.initial_pot - node.rake);
      h_half_tot[i] = h_half_net[i] + node.invested[0];
    }
    im.alloc(im.d_sd_node_ids, num_sd, "sd_ids");
    im.alloc(im.d_sd_half_net_pot, num_sd, "sd_hn");
    im.alloc(im.d_sd_half_total_net, num_sd, "sd_ht");
    cuda_check(cudaMemcpy(im.d_sd_node_ids, tree.showdown_nodes.data(),
                          num_sd * sizeof(int32_t), cudaMemcpyHostToDevice), "cpy sd ids");
    cuda_check(cudaMemcpy(im.d_sd_half_net_pot, h_half_net.data(),
                          num_sd * sizeof(float), cudaMemcpyHostToDevice), "cpy sd hn");
    cuda_check(cudaMemcpy(im.d_sd_half_total_net, h_half_tot.data(),
                          num_sd * sizeof(float), cudaMemcpyHostToDevice), "cpy sd ht");
  }

  const int num_fold = static_cast<int>(tree.fold_nodes.size());
  if (num_fold > 0) {
    std::vector<float> h_pay[2];
    h_pay[0].resize(num_fold);
    h_pay[1].resize(num_fold);
    for (int i = 0; i < num_fold; ++i) {
      const TreeNode& node = tree.nodes[tree.fold_nodes[i]];
      for (int tr = 0; tr < 2; ++tr) {
        h_pay[tr][i] = (node.player == tr)
                           ? (tree.config.initial_pot + node.invested[1 - tr])
                           : (-node.invested[tr]);
      }
    }
    im.alloc(im.d_fold_node_ids, num_fold, "f_ids");
    cuda_check(cudaMemcpy(im.d_fold_node_ids, tree.fold_nodes.data(),
                          num_fold * sizeof(int32_t), cudaMemcpyHostToDevice), "cpy f ids");
    for (int tr = 0; tr < 2; ++tr) {
      im.alloc(im.d_fold_payoffs[tr], num_fold, "fp");
      cuda_check(cudaMemcpy(im.d_fold_payoffs[tr], h_pay[tr].data(),
                            num_fold * sizeof(float), cudaMemcpyHostToDevice), "cpy fp");
    }
  }

  if (hands.k == 4) {
    constexpr int smem_bytes = kPlo4SmemFloats * sizeof(float);
    cuda_check(cudaFuncSetAttribute(batched_showdown_plo4_kernel,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes),
               "smem sd plo4");
    cuda_check(cudaFuncSetAttribute(batched_fold_plo4_kernel,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes),
               "smem fold plo4");
  }
}

CudaRiverSolver::~CudaRiverSolver() = default;

void CudaRiverSolver::set_node_lock(const NodeLock& lock) {
  auto& im = *impl_;
  assert(lock.action_node_id >= 0 &&
         lock.action_node_id < static_cast<int32_t>(im.locks.size()));
  im.destroy_graph();
  auto& gl = im.locks[lock.action_node_id];
  gl.free_gpu();
  gl.host_copy = lock;
  if (!lock.is_locked.empty()) {
    cuda_check(cudaMalloc(&gl.d_is_locked, lock.is_locked.size()), "malloc lock mask");
    cuda_check(cudaMalloc(&gl.d_fixed_strat, lock.fixed_strat.size() * sizeof(float)),
               "malloc lock strat");
    cuda_check(cudaMemcpy(gl.d_is_locked, lock.is_locked.data(), lock.is_locked.size(),
                          cudaMemcpyHostToDevice), "cpy lock mask");
    cuda_check(cudaMemcpy(gl.d_fixed_strat, lock.fixed_strat.data(),
                          lock.fixed_strat.size() * sizeof(float), cudaMemcpyHostToDevice),
               "cpy lock strat");
  }
}

void CudaRiverSolver::step(int num_iterations) {
  auto& im = *impl_;
  const GameTree& tree = im.tree;
  const int n = im.n;
  const int grid_n = (n + 255) / 256;
  const int num_sd = static_cast<int>(tree.showdown_nodes.size());
  const int num_fold = static_cast<int>(tree.fold_nodes.size());
  constexpr size_t kPlo4SmemBytes = kPlo4SmemFloats * sizeof(float);

  // Capture a single reusable CUDA Graph for 1 full PCFR+ iteration (OOP + IP).
  if (im.graph_dirty) {
    cuda_check(cudaStreamBeginCapture(im.stream, cudaStreamCaptureModeGlobal), "graph begin");

    inc_iter_kernel<<<1, 1, 0, im.stream>>>(im.d_iter, im.d_dcfr);

    for (int tr = 0; tr < 2; ++tr) {
      cudaMemcpyAsync(im.d_node_reach_hero, im.d_init_reach[tr], n * sizeof(float),
                      cudaMemcpyDeviceToDevice, im.stream);
      cudaMemcpyAsync(im.d_node_reach_opp, im.d_init_reach[1 - tr], n * sizeof(float),
                      cudaMemcpyDeviceToDevice, im.stream);

      for (size_t aid = 0; aid < tree.action_nodes.size(); ++aid) {
        const int32_t nid = tree.action_nodes[aid];
        const TreeNode& node = tree.nodes[nid];
        const int32_t edge_off = tree.node_edge_offset[aid];
        const size_t e_base = static_cast<size_t>(edge_off) * n;
        const size_t n_base = static_cast<size_t>(nid) * n;
        const auto& gl = im.locks[aid];

        forward_action_bf16_kernel<<<grid_n, 256, 0, im.stream>>>(
            n, node.num_actions, (node.player == tr) ? 1 : 0, im.d_dcfr,
            im.d_regrets + e_base,
            im.d_cum_strat + e_base, im.d_cur_strat + e_base,
            gl.d_is_locked, gl.d_fixed_strat,
            im.d_node_reach_hero + n_base, im.d_node_reach_opp + n_base,
            im.d_action_children + edge_off,
            im.d_node_reach_opp, im.d_node_reach_hero);
      }

      if (im.hands.k == 2) {
        if (num_sd > 0) {
          batched_showdown_nlhe_kernel<<<num_sd, 256, 0, im.stream>>>(
              im.d_packed, im.d_rank_offsets, im.hands.num_ranks, n,
              im.d_sd_node_ids, im.d_sd_half_net_pot, im.d_sd_half_total_net,
              im.d_node_reach_opp, im.d_node_cfv);
        }
        if (num_fold > 0) {
          batched_fold_nlhe_kernel<<<num_fold, 256, 0, im.stream>>>(
              im.d_packed, n, im.d_fold_node_ids, im.d_fold_payoffs[tr],
              im.d_node_reach_opp, im.d_node_cfv);
        }
      } else {
        if (num_sd > 0) {
          batched_showdown_plo4_kernel<<<num_sd, 1024, kPlo4SmemBytes, im.stream>>>(
              im.d_packed, im.d_rank_offsets, im.hands.num_ranks, n,
              im.d_sd_node_ids, im.d_sd_half_net_pot, im.d_sd_half_total_net,
              im.d_node_reach_opp, im.d_node_cfv);
        }
        if (num_fold > 0) {
          batched_fold_plo4_kernel<<<num_fold, 1024, kPlo4SmemBytes, im.stream>>>(
              im.d_packed, n, im.d_fold_node_ids, im.d_fold_payoffs[tr],
              im.d_node_reach_opp, im.d_node_cfv);
        }
      }

      for (int aid = static_cast<int>(tree.action_nodes.size()) - 1; aid >= 0; --aid) {
        const int32_t nid = tree.action_nodes[aid];
        const TreeNode& node = tree.nodes[nid];
        const int32_t edge_off = tree.node_edge_offset[aid];
        const size_t e_base = static_cast<size_t>(edge_off) * n;
        const size_t n_base = static_cast<size_t>(nid) * n;
        const auto& gl = im.locks[aid];

        backward_action_bf16_kernel<<<grid_n, 256, 0, im.stream>>>(
            n, node.num_actions, (node.player == tr) ? 1 : 0, im.d_dcfr,
            im.d_cur_strat + e_base, im.d_regrets + e_base,
            gl.d_is_locked, im.d_action_children + edge_off,
            im.d_node_cfv, im.d_node_cfv + n_base);
      }
    }

    cuda_check(cudaStreamEndCapture(im.stream, &im.step_graph), "graph end");
    cuda_check(cudaGraphInstantiate(&im.step_graph_exec, im.step_graph, nullptr, nullptr, 0),
               "graph instantiate");
    im.graph_dirty = false;
  }

  for (int it = 0; it < num_iterations; ++it) {
    ++im.iter;
    cuda_check(cudaGraphLaunch(im.step_graph_exec, im.stream), "graph launch");
  }
}

void CudaRiverSolver::sync() {
  cuda_check(cudaStreamSynchronize(impl_->stream), "CudaRiverSolver sync");
}

std::vector<float> CudaRiverSolver::get_average_strategy() const {
  const auto& im = *impl_;
  cuda_check(cudaStreamSynchronize(im.stream), "sync before avg");
  const GameTree& tree = im.tree;
  const int n = im.n;
  const size_t total = static_cast<size_t>(tree.total_action_edges) * n;
  std::vector<float> cum(total);
  cuda_check(cudaMemcpy(cum.data(), im.d_cum_strat, total * sizeof(float),
                        cudaMemcpyDeviceToHost), "download cum_strat");

  std::vector<float> avg(total, 0.0f);
  for (size_t aid = 0; aid < tree.action_nodes.size(); ++aid) {
    const TreeNode& node = tree.nodes[tree.action_nodes[aid]];
    const int num_a = node.num_actions;
    const size_t base = static_cast<size_t>(tree.node_edge_offset[aid]) * n;
    const float inv_a = 1.0f / static_cast<float>(num_a);
    const auto& lock = im.locks[aid].host_copy;
    const bool has_lock = !lock.is_locked.empty();

    for (int h = 0; h < n; ++h) {
      if (has_lock && lock.is_locked[h]) {
        for (int a = 0; a < num_a; ++a) {
          avg[base + static_cast<size_t>(a) * n + h] = lock.fixed_strat[a * n + h];
        }
        continue;
      }
      float sum = 0.0f;
      for (int a = 0; a < num_a; ++a) sum += cum[base + static_cast<size_t>(a) * n + h];
      if (sum > 1e-20f) {
        const float inv_s = 1.0f / sum;
        for (int a = 0; a < num_a; ++a) {
          avg[base + static_cast<size_t>(a) * n + h] =
              cum[base + static_cast<size_t>(a) * n + h] * inv_s;
        }
      } else {
        for (int a = 0; a < num_a; ++a) avg[base + static_cast<size_t>(a) * n + h] = inv_a;
      }
    }
  }
  return avg;
}

ExploitabilityResult CudaRiverSolver::compute_exploitability() const {
  auto avg = get_average_strategy();
  return compute_river_exploitability(impl_->tree, impl_->hands,
                                      impl_->host_init[0], impl_->host_init[1], avg);
}

int CudaRiverSolver::iteration() const noexcept { return impl_->iter; }
size_t CudaRiverSolver::vram_bytes() const noexcept { return impl_->total_vram; }

}  // namespace solver
