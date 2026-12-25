#include "solver_engine/flop_solver.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "solver_engine/hand_eval.hpp"
#include "solver_engine/isomorphism.hpp"
#include "solver_engine/showdown.hpp"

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

struct FlopDcfrParams {
  float pos_disc;
  float neg_disc;
  float strat_w;
};

__global__ void flop_inc_dcfr_kernel(int* d_iter, FlopDcfrParams* d_p) {
  int it = (*d_iter) + 1;
  *d_iter = it;
  float t = static_cast<float>(it);
  float t15 = t * sqrtf(t);
  d_p->pos_disc = t15 / (t15 + 1.0f);
  d_p->neg_disc = 0.5f;
  float r = t / (t + 1.0f);
  d_p->strat_w = r * r;
}

__global__ void zero_node_batch_kernel(int n, int num_nodes, int target_nid,
                                       float* __restrict__ cfv_all) {
  const int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= n) return;
  const int b = blockIdx.y;
  cfv_all[(static_cast<size_t>(b) * num_nodes + target_nid) * n + h] = 0.0f;
}

// Generic batched BF16 DCFR forward kernel across `B` parallel subgames (blockIdx.y = subgame).
__global__ void flop_forward_dcfr_bf16_kernel(
    int n, int num_actions, int num_nodes, int total_edges,
    int node_id, int edge_off, int acting_is_traverser,
    const FlopDcfrParams* __restrict__ d_dcfr,
    const __nv_bfloat16* __restrict__ reg_all,
    float* __restrict__ cum_all,
    __nv_bfloat16* __restrict__ cur_all,
    const int32_t* __restrict__ child_ids,
    float* __restrict__ reach_hero_all,
    float* __restrict__ reach_opp_all,
    const uint8_t* __restrict__ d_is_locked = nullptr,
    const float* __restrict__ d_fixed_strat = nullptr) {
  const int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= n) return;
  const int b = blockIdx.y;

  const size_t e_base = (static_cast<size_t>(b) * total_edges + edge_off) * n;
  const size_t n_base = static_cast<size_t>(b) * num_nodes;
  const size_t parent_off = (n_base + node_id) * n + h;

  float s[8];
  if (d_is_locked && d_fixed_strat && d_is_locked[h]) {
    for (int a = 0; a < num_actions; ++a) {
      s[a] = d_fixed_strat[static_cast<size_t>(a) * n + h];
    }
  } else {
    float sum = 0.0f;
    for (int a = 0; a < num_actions; ++a) {
      const size_t idx = e_base + static_cast<size_t>(a) * n + h;
      float pr = __bfloat162float(reg_all[idx]);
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

  const float p_r = reach_hero_all[parent_off];
  const float opp_r = reach_opp_all[parent_off];
  const float sw = d_dcfr->strat_w;

  for (int a = 0; a < num_actions; ++a) {
    const float sa = s[a];
    const size_t e_idx = e_base + static_cast<size_t>(a) * n + h;
    cur_all[e_idx] = __float2bfloat16(sa);
    const size_t child_off = (n_base + child_ids[a]) * n + h;
    if (acting_is_traverser) {
      reach_hero_all[child_off] = p_r * sa;
      reach_opp_all[child_off] = opp_r;
    } else {
      if (cum_all) cum_all[e_idx] = cum_all[e_idx] * sw + opp_r * sa;
      reach_hero_all[child_off] = p_r;
      reach_opp_all[child_off] = opp_r * sa;
    }
  }
}

__global__ void accum_root_cfv_kernel(int n, const FlopDcfrParams* __restrict__ d_dcfr,
                                      const float* __restrict__ src,
                                      float* __restrict__ dst) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  dst[i] = dst[i] * d_dcfr->strat_w + src[i];
}

__global__ void flop_backward_dcfr_bf16_kernel(
    int n, int num_actions, int num_nodes, int total_edges,
    int node_id, int edge_off, int acting_is_traverser,
    const FlopDcfrParams* __restrict__ d_dcfr,
    const __nv_bfloat16* __restrict__ cur_all,
    __nv_bfloat16* __restrict__ reg_all,
    const int32_t* __restrict__ child_ids,
    float* __restrict__ cfv_all) {
  const int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= n) return;
  const int b = blockIdx.y;

  const size_t e_base = (static_cast<size_t>(b) * total_edges + edge_off) * n;
  const size_t n_base = static_cast<size_t>(b) * num_nodes;
  const size_t parent_off = (n_base + node_id) * n + h;

  if (acting_is_traverser) {
    float node_val = 0.0f;
    float child_v[8];
    for (int a = 0; a < num_actions; ++a) {
      const float cv = cfv_all[(n_base + child_ids[a]) * n + h];
      child_v[a] = cv;
      node_val += __bfloat162float(cur_all[e_base + static_cast<size_t>(a) * n + h]) * cv;
    }
    cfv_all[parent_off] = node_val;

    if (reg_all) {
      const float pd = d_dcfr->pos_disc;
      const float nd = d_dcfr->neg_disc;
      for (int a = 0; a < num_actions; ++a) {
        const float ir = child_v[a] - node_val;
        const size_t idx = e_base + static_cast<size_t>(a) * n + h;
        float cur_r = __bfloat162float(reg_all[idx]);
        cur_r = (cur_r > 0.0f) ? (cur_r * pd) : (cur_r * nd);
        reg_all[idx] = __float2bfloat16(cur_r + ir);
      }
    }
  } else {
    float sum = 0.0f;
    for (int a = 0; a < num_actions; ++a) {
      sum += cfv_all[(n_base + child_ids[a]) * n + h];
    }
    cfv_all[parent_off] = sum;
  }
}

// Generic batched BF16 PCFR+ forward kernel across `B` parallel subgames (blockIdx.y = subgame).
__global__ void flop_forward_bf16_kernel(
    int n, int num_actions, int num_nodes, int total_edges,
    int node_id, int edge_off, int acting_is_traverser, float w_t,
    const __nv_bfloat16* __restrict__ reg_all,
    const __nv_bfloat16* __restrict__ lir_all,
    float* __restrict__ cum_all,
    __nv_bfloat16* __restrict__ cur_all,
    const int32_t* __restrict__ child_ids,
    float* __restrict__ reach_hero_all,
    float* __restrict__ reach_opp_all) {
  const int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= n) return;
  const int b = blockIdx.y;

  const size_t e_base = (static_cast<size_t>(b) * total_edges + edge_off) * n;
  const size_t n_base = static_cast<size_t>(b) * num_nodes;
  const size_t parent_off = (n_base + node_id) * n + h;

  float s[8];
  float sum = 0.0f;
  for (int a = 0; a < num_actions; ++a) {
    const size_t idx = e_base + static_cast<size_t>(a) * n + h;
    float pr = __bfloat162float(reg_all[idx]) + __bfloat162float(lir_all[idx]);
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

  const float p_r = reach_hero_all[parent_off];
  const float opp_r = reach_opp_all[parent_off];

  for (int a = 0; a < num_actions; ++a) {
    const float sa = s[a];
    const size_t e_idx = e_base + static_cast<size_t>(a) * n + h;
    cur_all[e_idx] = __float2bfloat16(sa);
    const size_t child_off = (n_base + child_ids[a]) * n + h;
    if (acting_is_traverser) {
      reach_hero_all[child_off] = p_r * sa;
      reach_opp_all[child_off] = opp_r;
    } else {
      cum_all[e_idx] += w_t * opp_r * sa;
      reach_hero_all[child_off] = p_r;
      reach_opp_all[child_off] = opp_r * sa;
    }
  }
}

__global__ void flop_backward_bf16_kernel(
    int n, int num_actions, int num_nodes, int total_edges,
    int node_id, int edge_off, int acting_is_traverser,
    const __nv_bfloat16* __restrict__ cur_all,
    __nv_bfloat16* __restrict__ reg_all,
    __nv_bfloat16* __restrict__ lir_all,
    const int32_t* __restrict__ child_ids,
    float* __restrict__ cfv_all) {
  const int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= n) return;
  const int b = blockIdx.y;

  const size_t e_base = (static_cast<size_t>(b) * total_edges + edge_off) * n;
  const size_t n_base = static_cast<size_t>(b) * num_nodes;
  const size_t parent_off = (n_base + node_id) * n + h;

  if (acting_is_traverser) {
    float node_val = 0.0f;
    float child_v[8];
    for (int a = 0; a < num_actions; ++a) {
      const float cv = cfv_all[(n_base + child_ids[a]) * n + h];
      child_v[a] = cv;
      node_val += __bfloat162float(cur_all[e_base + static_cast<size_t>(a) * n + h]) * cv;
    }
    cfv_all[parent_off] = node_val;

    for (int a = 0; a < num_actions; ++a) {
      const float ir = child_v[a] - node_val;
      const size_t idx = e_base + static_cast<size_t>(a) * n + h;
      float nr = __bfloat162float(reg_all[idx]) + ir;
      reg_all[idx] = __float2bfloat16((nr > 0.0f) ? nr : 0.0f);
      lir_all[idx] = __float2bfloat16(ir);
    }
  } else {
    float sum = 0.0f;
    for (int a = 0; a < num_actions; ++a) {
      sum += cfv_all[(n_base + child_ids[a]) * n + h];
    }
    cfv_all[parent_off] = sum;
  }
}

// Generic NLHE fold kernel supporting any remaining deck size D (47 river, 48 turn, 49 flop)
// and per-board active_n (<= n_stride) across B parallel boards * num_fold fold nodes!
__global__ void generic_nlhe_fold_kernel(int D, int n_stride, int num_fold, int num_nodes,
                                         const uint32_t* __restrict__ packed_all,
                                         int packed_stride,  // 0 if shared across B, else n_stride
                                         const int32_t* __restrict__ active_n_per_board,  // nullptr -> n_stride
                                         const int32_t* __restrict__ fold_ids,
                                         const float* __restrict__ fold_payoffs,
                                         const float* __restrict__ opp_all,
                                         float* __restrict__ cfv_all) {
  const int b = blockIdx.x / num_fold;
  const int f = blockIdx.x % num_fold;
  const int32_t nid = fold_ids[f];
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int lane = tid & 31;
  const int active_n = active_n_per_board ? active_n_per_board[b] : n_stride;

  const uint32_t* __restrict__ packed = packed_all + static_cast<size_t>(b) * packed_stride;
  const size_t node_off = (static_cast<size_t>(b) * num_nodes + nid) * n_stride;
  const float* __restrict__ opp = opp_all + node_off;
  float* __restrict__ cfv = cfv_all + node_off;

  __shared__ float r0;
  __shared__ float r1[49];
  if (tid == 0) r0 = 0.0f;
  if (tid < D) r1[tid] = 0.0f;
  __syncthreads();

  float local_r0 = 0.0f;
  for (int s = tid; s < active_n; s += bdim) {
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

  const float pay = fold_payoffs[f];
  for (int s = tid; s < active_n; s += bdim) {
    const uint32_t p = packed[s];
    const float d_all = r0 - r1[p & 0xFF] - r1[(p >> 8) & 0xFF] + opp[s];
    cfv[s] = pay * d_all;
  }
}

// Batched NLHE showdown across T_canon * 48 river runouts * num_sd showdowns!
__global__ void flop_nlhe_showdown_kernel(int num_sd, int num_nodes, int n_riv_stride,
                                          const uint32_t* __restrict__ packed_all,
                                          const int32_t* __restrict__ rank_offsets_all,
                                          const int32_t* __restrict__ rank_starts,
                                          const int32_t* __restrict__ num_ranks_all,
                                          const int32_t* __restrict__ sd_node_ids,
                                          const float* __restrict__ sd_hn,
                                          const float* __restrict__ sd_ht,
                                          const float* __restrict__ opp_all,
                                          float* __restrict__ cfv_all) {
  const int r = blockIdx.x / num_sd;
  const int sd = blockIdx.x % num_sd;
  const int32_t nid = sd_node_ids[sd];
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int lane = tid & 31;

  const uint32_t* __restrict__ packed = packed_all + static_cast<size_t>(r) * n_riv_stride;
  const int32_t* __restrict__ rank_offsets = rank_offsets_all + rank_starts[r];
  const int num_ranks = num_ranks_all[r];
  const int active_n = rank_offsets[num_ranks];

  const size_t node_off = (static_cast<size_t>(r) * num_nodes + nid) * n_riv_stride;
  const float* __restrict__ opp = opp_all + node_off;
  float* __restrict__ cfv = cfv_all + node_off;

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

  const float c_disj = sd_hn[sd];
  const float c_ev = sd_ht[sd];
  for (int s = tid; s < active_n; s += bdim) {
    const uint32_t p = packed[s];
    const float d_all = r0 - r1[p & 0xFF] - r1[(p >> 8) & 0xFF] + opp[s];
    cfv[s] = c_disj * d_all + c_ev * (cfv[s] - d_all);
  }
}

// Gather parent-street reaches into child-street roots (handles padded tail p_idx == -1).
__global__ void gather_street_kernel(int n_child, int child_num_nodes,
                                     int parent_num_nodes, int parent_node_id, int n_parent,
                                     int child_per_parent,
                                     const int32_t* __restrict__ child_to_parent,
                                     const float* __restrict__ parent_hero_all,
                                     const float* __restrict__ parent_opp_all,
                                     float* __restrict__ child_hero_all,
                                     float* __restrict__ child_opp_all) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= n_child) return;
  const int c = blockIdx.y;
  const int p_board = c / child_per_parent;
  const int32_t p_idx = child_to_parent[static_cast<size_t>(c) * n_child + s];
  const size_t dst = static_cast<size_t>(c) * child_num_nodes * n_child + s;
  if (p_idx >= 0) {
    const size_t src = (static_cast<size_t>(p_board) * parent_num_nodes + parent_node_id) * n_parent + p_idx;
    child_hero_all[dst] = parent_hero_all[src];
    child_opp_all[dst] = parent_opp_all[src];
  } else {
    child_hero_all[dst] = 0.0f;
    child_opp_all[dst] = 0.0f;
  }
}

__global__ void scatter_street_kernel(int n_child, int child_num_nodes,
                                      int parent_num_nodes, int parent_node_id, int n_parent,
                                      int child_per_parent, float scale,
                                      const float* __restrict__ child_weights,
                                      const int32_t* __restrict__ child_to_parent,
                                      const float* __restrict__ child_cfv_all,
                                      float* __restrict__ parent_cfv_all) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= n_child) return;
  const int c = blockIdx.y;
  const int p_board = c / child_per_parent;
  const int32_t p_idx = child_to_parent[static_cast<size_t>(c) * n_child + s];
  if (p_idx < 0) return;
  const float w = child_weights ? child_weights[c] : 1.0f;
  const size_t src = static_cast<size_t>(c) * child_num_nodes * n_child + s;
  const size_t dst = (static_cast<size_t>(p_board) * parent_num_nodes + parent_node_id) * n_parent + p_idx;
  atomicAdd(&parent_cfv_all[dst], (scale * w) * child_cfv_all[src]);
}

// Orbit scatter for canonical turns -> flop (blockIdx.y = t_full in [0..48]).
__global__ void scatter_full49_turns_to_flop_kernel(
    int n_turn_stride, int t_num_nodes, int flop_chance_nid, int n_flop, float scale,
    const float* __restrict__ turn_weights,
    const int32_t* __restrict__ full_to_canon,
    const int32_t* __restrict__ full_scatter_f_idx,
    const float* __restrict__ turn_cfv_all,
    float* __restrict__ flop_cfv_all) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= n_turn_stride) return;
  const int t_full = blockIdx.y;
  const int ct = full_to_canon[t_full];
  const int32_t f_idx = full_scatter_f_idx[static_cast<size_t>(t_full) * n_turn_stride + s];
  if (f_idx < 0) return;
  const float w = turn_weights ? turn_weights[t_full] : 1.0f;
  const float val = turn_cfv_all[static_cast<size_t>(ct) * t_num_nodes * n_turn_stride + s];
  atomicAdd(&flop_cfv_all[static_cast<size_t>(flop_chance_nid) * n_flop + f_idx], (scale * w) * val);
}

// ============================================================================
// PLO4 49-card Flop Fold & Depth-Limited Hybrid CFV-Net Leaf Kernels
// ============================================================================
constexpr int kPlo4FlopSmemFloats = 1 + 49 + 1176 + 18424;  // 19,650 floats = 78,600 bytes

__global__ void flop_fold_plo4_kernel(int n_flop, const uint32_t* __restrict__ packed,
                                      const int32_t* __restrict__ fold_node_ids,
                                      const float* __restrict__ fold_payoffs,
                                      const float* __restrict__ opp_all,
                                      float* __restrict__ cfv_all) {
  extern __shared__ float smem[];
  float* r0 = smem;
  float* r1 = smem + 1;
  float* r2 = smem + 50;
  float* r3 = smem + 50 + 1176;

  const int f = blockIdx.x;
  const int32_t nid = fold_node_ids[f];
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int lane = tid & 31;

  const float* __restrict__ opp = opp_all + static_cast<size_t>(nid) * n_flop;
  float* __restrict__ cfv = cfv_all + static_cast<size_t>(nid) * n_flop;

  for (int i = tid; i < kPlo4FlopSmemFloats; i += bdim) smem[i] = 0.0f;
  __syncthreads();

  float local_r0 = 0.0f;
  for (int s = tid; s < n_flop; s += bdim) {
    const float w = opp[s];
    if (w != 0.0f) {
      const uint32_t p = packed[s];
      const int c0 = p & 0xFF;
      const int c1 = (p >> 8) & 0xFF;
      const int c2 = (p >> 16) & 0xFF;
      const int c3 = (p >> 24) & 0xFF;

      local_r0 += w;
      atomicAdd(&r1[c0], w); atomicAdd(&r1[c1], w);
      atomicAdd(&r1[c2], w); atomicAdd(&r1[c3], w);

      atomicAdd(&r2[d_colex2(c0, c1)], w); atomicAdd(&r2[d_colex2(c0, c2)], w);
      atomicAdd(&r2[d_colex2(c0, c3)], w); atomicAdd(&r2[d_colex2(c1, c2)], w);
      atomicAdd(&r2[d_colex2(c1, c3)], w); atomicAdd(&r2[d_colex2(c2, c3)], w);

      atomicAdd(&r3[d_colex3(c0, c1, c2)], w); atomicAdd(&r3[d_colex3(c0, c1, c3)], w);
      atomicAdd(&r3[d_colex3(c0, c2, c3)], w); atomicAdd(&r3[d_colex3(c1, c2, c3)], w);
    }
  }
  local_r0 = warp_reduce_sum(local_r0);
  if (lane == 0 && local_r0 != 0.0f) atomicAdd(r0, local_r0);
  __syncthreads();

  const float pay = fold_payoffs[f];
  for (int s = tid; s < n_flop; s += bdim) {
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

// Depth-limited PLO4 flop leaf evaluator: exact 49-card inclusion-exclusion equity sweep
// (ranked by exact Monte-Carlo-free flop hand-strength + draw equity score) PLUS an in-VRAM
// 2-layer SiLU neural residual (CFV-Net) conditioned on (hand_strength, equity, spr, position).
__global__ void flop_leaf_cfvnet_plo4_kernel(
    int n_flop, int num_ranks, int traverser,
    const uint32_t* __restrict__ packed,
    const int32_t* __restrict__ rank_offsets,
    const float* __restrict__ combo_strength,   // Normalized [0, 1] flop strength + draw equity
    const int32_t* __restrict__ leaf_node_ids,
    const float* __restrict__ leaf_half_net,
    const float* __restrict__ leaf_half_tot,
    const float* __restrict__ leaf_spr,
    const float* __restrict__ w1,               // [H * 4]
    const float* __restrict__ b1,               // [H]
    const float* __restrict__ w2,               // [H]
    float b2, int hidden_dim,
    const float* __restrict__ opp_all,
    float* __restrict__ cfv_all) {
  extern __shared__ float smem[];
  float* r0 = smem;
  float* r1 = smem + 1;
  float* r2 = smem + 50;
  float* r3 = smem + 50 + 1176;

  const int b = blockIdx.x;
  const int32_t nid = leaf_node_ids[b];
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int lane = tid & 31;

  const float* __restrict__ opp = opp_all + static_cast<size_t>(nid) * n_flop;
  float* __restrict__ cfv = cfv_all + static_cast<size_t>(nid) * n_flop;

  for (int i = tid; i < kPlo4FlopSmemFloats; i += bdim) smem[i] = 0.0f;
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
        atomicAdd(&r1[c0], w); atomicAdd(&r1[c1], w);
        atomicAdd(&r1[c2], w); atomicAdd(&r1[c3], w);

        atomicAdd(&r2[d_colex2(c0, c1)], w); atomicAdd(&r2[d_colex2(c0, c2)], w);
        atomicAdd(&r2[d_colex2(c0, c3)], w); atomicAdd(&r2[d_colex2(c1, c2)], w);
        atomicAdd(&r2[d_colex2(c1, c3)], w); atomicAdd(&r2[d_colex2(c2, c3)], w);

        atomicAdd(&r3[d_colex3(c0, c1, c2)], w); atomicAdd(&r3[d_colex3(c0, c1, c3)], w);
        atomicAdd(&r3[d_colex3(c0, c2, c3)], w); atomicAdd(&r3[d_colex3(c1, c2, c3)], w);
      }
    }
    local_r0 = warp_reduce_sum(local_r0);
    if (lane == 0 && local_r0 != 0.0f) atomicAdd(r0, local_r0);
    __syncthreads();

    for (int s = beg + tid; s < end; s += bdim) cfv[s] += query(packed[s]) + opp[s];
    __syncthreads();
  }

  const float c_disj = leaf_half_net[b];
  const float c_ev = leaf_half_tot[b];
  const float spr = leaf_spr[b];
  const float pos_f = (traverser == 1) ? 1.0f : -1.0f;

  for (int s = tid; s < n_flop; s += bdim) {
    const float d_all = query(packed[s]) + opp[s];
    const float wl = cfv[s] - d_all;
    float base_cfv = c_disj * d_all + c_ev * wl;

    // In-VRAM CFV-Net residual adjustment (zero-sum anti-symmetric in position).
    if (d_all > 1e-20f && hidden_dim > 0) {
      const float eq = 0.5f * (1.0f + wl / d_all);
      const float feat[4] = {combo_strength[s], eq, spr, pos_f};
      float out = b2;
      for (int h = 0; h < hidden_dim; ++h) {
        float acc = b1[h] + w1[h * 4 + 0] * feat[0] + w1[h * 4 + 1] * feat[1] +
                    w1[h * 4 + 2] * feat[2] + w1[h * 4 + 3] * feat[3];
        float silu = acc / (1.0f + __expf(-acc));
        out += w2[h] * silu;
      }
      base_cfv += out * c_ev * d_all;
    }
    cfv[s] = base_cfv;
  }
}

}  // namespace

// ============================================================================
// CudaNlheFlopSolver (100% Exact 3-Street Flop + 49 Turns + 48 Rivers)
// ============================================================================

namespace {

SuitPerm invert_suit_perm(const SuitPerm& p) noexcept {
  SuitPerm inv{};
  for (int i = 0; i < 4; ++i) inv[p[i]] = static_cast<uint8_t>(i);
  return inv;
}

int32_t permute_nlhe_flop_combo(uint32_t packed_flop,
                                const std::array<int8_t, kFlopRemaining>& lp) noexcept {
  int a = lp[packed_flop & 0xFF];
  int b = lp[(packed_flop >> 8) & 0xFF];
  if (a > b) std::swap(a, b);
  return colex2(a, b);
}

bool nlhe_flop_ranges_symmetric(const std::array<Card, kFlopRemaining>& floc_to_card,
                                const std::array<int8_t, kDeckSize>& card_to_floc,
                                const std::vector<uint32_t>& act_flop_packed,
                                const std::vector<int32_t>& full_to_act,
                                const BoardSymmetry& sym,
                                std::span<const float> oop, std::span<const float> ip) {
  if (sym.order() <= 1) return false;
  for (int pi = 1; pi < sym.order(); ++pi) {
    std::array<int8_t, kFlopRemaining> lp{};
    for (int lc = 0; lc < kFlopRemaining; ++lc) {
      lp[lc] = card_to_floc[permute_card(floc_to_card[lc], sym.perms[pi])];
    }
    for (size_t i = 0; i < act_flop_packed.size(); ++i) {
      int32_t j = full_to_act[permute_nlhe_flop_combo(act_flop_packed[i], lp)];
      if (j < 0) return false;
      if (std::abs(oop[i] - oop[j]) > 1e-6f || std::abs(ip[i] - ip[j]) > 1e-6f) return false;
    }
  }
  return true;
}

}  // namespace

struct NlheFlopLayoutCache {
  int num_canon_turns = 0;
  int n_turn_stride = 0;
  int n_riv_stride = 0;
  std::array<int32_t, kFlopRemaining> h_full_to_canon{};
  std::vector<uint32_t> h_turn_packed;
  std::vector<int32_t> h_turn_active_n;
  std::vector<int32_t> h_canon_t2f;
  std::vector<uint32_t> h_riv_packed;
  std::vector<int32_t> h_riv_active_n;
  std::vector<int32_t> h_riv_to_turn;
  std::vector<int32_t> h_rank_offsets;
  std::vector<int32_t> h_rank_starts;
  std::vector<int32_t> h_num_ranks;
  std::vector<int32_t> h_full_scatter_f_idx;
  std::vector<SortedRiverHands> h_riv_hands;
};

static std::mutex g_nlhe_flop_cache_mu;
static std::unordered_map<uint32_t, std::shared_ptr<const NlheFlopLayoutCache>> g_nlhe_flop_cache;

struct CudaNlheFlopSolver::Impl {
  std::shared_ptr<const NlheFlopLayoutCache> layout_cache;
  FlopTreeConfig cfg;
  std::array<Card, 3> board{};
  std::array<int8_t, kDeckSize> card_to_floc{};
  std::array<Card, kFlopRemaining> floc_to_card{};

  GameTree flop_tree;
  std::vector<float> host_init[2];  // Compacted active flop reaches [n_flop]
  int n_flop = 0;
  int n_turn_stride = 0;
  int n_riv_stride = 0;
  int num_canon_turns = kFlopRemaining;
  int iter = 0;
  size_t total_vram = 0;
  size_t total_ram = 0;
  std::unordered_set<void*> host_allocs;

  cudaStream_t stream = nullptr;
  cudaGraph_t step_graph[2] = {nullptr, nullptr};
  cudaGraphExec_t step_graph_exec[2] = {nullptr, nullptr};
  int* d_iter = nullptr;
  FlopDcfrParams* d_dcfr = nullptr;

  struct TurnRiverGroup {
    int32_t flop_chance_nid = -1;
    float flop_invested = 0.0f;
    GameTree turn_tree;

    __nv_bfloat16* d_t_reg = nullptr;
    float* d_t_cum = nullptr;
    int32_t* d_t_children = nullptr;
    int32_t* d_t_fold_ids = nullptr;
    float* d_t_fold_pay[2] = {nullptr, nullptr};

    struct RivLeaf {
      int32_t turn_chance_nid = -1;
      float cum_invested = 0.0f;
      GameTree river_tree;
      __nv_bfloat16* d_r_reg = nullptr;
      float* d_r_cum = nullptr;
      int32_t* d_r_children = nullptr;
      int32_t* d_r_sd_ids = nullptr;
      float* d_r_sd_hn = nullptr;
      float* d_r_sd_ht = nullptr;
      int32_t* d_r_fold_ids = nullptr;
      float* d_r_fold_pay[2] = {nullptr, nullptr};
    };
    std::vector<RivLeaf> rivers;
  };
  std::vector<TurnRiverGroup> groups;

  // Compacted board geometry on host & GPU (only num_canon_turns turns, num_canon_turns*48 rivers!).
  std::vector<uint32_t> h_flop_packed;
  std::vector<int32_t> active_to_full;
  std::vector<uint32_t> h_turn_packed;       // [T_canon * n_turn_stride]
  std::vector<int32_t> h_turn_active_n;      // [T_canon]
  std::vector<int32_t> h_riv_active_n;       // [T_canon * 48]
  std::array<int32_t, kFlopRemaining> h_full_to_canon{};
  std::vector<int32_t> h_full_scatter_f_idx; // [49 * n_turn_stride]
  std::vector<int32_t> h_riv_to_turn;        // [T_canon * 48 * n_riv_stride]
  std::vector<SortedRiverHands> h_riv_hands; // [T_canon * 48]

  uint32_t* d_flop_packed = nullptr;
  uint32_t* d_turn_packed_all = nullptr;
  uint32_t* d_riv_packed_all = nullptr;
  int32_t* d_turn_active_n = nullptr;
  int32_t* d_riv_active_n = nullptr;
  int32_t* d_canon_t2f = nullptr;
  int32_t* d_full_to_canon = nullptr;
  int32_t* d_full_scatter_f_idx = nullptr;
  int32_t* d_riv_to_turn = nullptr;
  int32_t* d_riv_rank_offsets = nullptr;
  int32_t* d_riv_rank_starts = nullptr;
  int32_t* d_riv_num_ranks = nullptr;
  float* d_turn_weights = nullptr;  // [49] runout bunching weights (default 1.0f)
  float* d_riv_weights = nullptr;   // [kNT * 48] runout bunching weights (default 1.0f)

  float* d_f_init[2] = {nullptr, nullptr};
  float* d_root_cfv[2] = {nullptr, nullptr};
  double root_cfv_wsum = 0.0;
  __nv_bfloat16* d_f_reg = nullptr;
  __nv_bfloat16* d_f_cur = nullptr;
  float* d_f_cum = nullptr;
  float* d_f_rh = nullptr;
  float* d_f_ro = nullptr;
  float* d_f_cfv = nullptr;
  int32_t* d_f_children = nullptr;
  int32_t* d_f_fold_ids = nullptr;
  float* d_f_fold_pay[2] = {nullptr, nullptr};

  int max_t_nodes = 0, max_t_edges = 0;
  int max_r_nodes = 0, max_r_edges = 0;
  __nv_bfloat16* d_t_cur = nullptr;
  float* d_t_rh = nullptr;
  float* d_t_ro = nullptr;
  float* d_t_cfv = nullptr;

  __nv_bfloat16* d_r_cur = nullptr;
  float* d_r_rh = nullptr;
  float* d_r_ro = nullptr;
  float* d_r_cfv = nullptr;

  struct FlopGpuLock {
    uint8_t* d_is_locked = nullptr;
    float* d_fixed_strat = nullptr;
    void free_gpu() {
      if (d_is_locked) { cudaFree(d_is_locked); d_is_locked = nullptr; }
      if (d_fixed_strat) { cudaFree(d_fixed_strat); d_fixed_strat = nullptr; }
    }
  };
  std::vector<FlopGpuLock> flop_locks;

  template <typename T>
  void alloc(T*& p, size_t cnt, const char* name) {
    size_t bytes = cnt * sizeof(T);
    cuda_check(cudaMallocAsync(&p, bytes, stream), name);
    total_vram += bytes;
  }

  template <typename T>
  void alloc_zeroed_spillable(T*& p, size_t cnt, const char* name, size_t& vram_budget) {
    size_t bytes = cnt * sizeof(T);
    if (vram_budget >= bytes) {
      cuda_check(cudaMallocAsync(&p, bytes, stream), name);
      cuda_check(cudaMemsetAsync(p, 0, bytes, stream), name);
      total_vram += bytes;
      vram_budget -= bytes;
    } else {
      cuda_check(cudaHostAlloc(&p, bytes, cudaHostAllocMapped), name);
      std::memset(p, 0, bytes);
      host_allocs.insert(static_cast<void*>(p));
      total_ram += bytes;
    }
  }

  ~Impl() {
    if (stream) cudaStreamSynchronize(stream);
    for (auto& gl : flop_locks) gl.free_gpu();
    for (int g = 0; g < 2; ++g) {
      if (step_graph_exec[g]) cudaGraphExecDestroy(step_graph_exec[g]);
      if (step_graph[g]) cudaGraphDestroy(step_graph[g]);
    }
    auto f = [&](auto*& p) {
      if (p) {
        if (host_allocs.erase(static_cast<void*>(p)) > 0) {
          cudaFreeHost(p);
        } else if (stream) {
          cudaFreeAsync(p, stream);
        } else {
          cudaFree(p);
        }
        p = nullptr;
      }
    };
    f(d_iter); f(d_dcfr);
    for (auto& g : groups) {
      f(g.d_t_reg); f(g.d_t_cum); f(g.d_t_children);
      f(g.d_t_fold_ids); f(g.d_t_fold_pay[0]); f(g.d_t_fold_pay[1]);
      for (auto& r : g.rivers) {
        f(r.d_r_reg); f(r.d_r_cum); f(r.d_r_children);
        f(r.d_r_sd_ids); f(r.d_r_sd_hn); f(r.d_r_sd_ht);
        f(r.d_r_fold_ids); f(r.d_r_fold_pay[0]); f(r.d_r_fold_pay[1]);
      }
    }
    f(d_flop_packed); f(d_turn_packed_all); f(d_riv_packed_all);
    f(d_turn_active_n); f(d_riv_active_n);
    f(d_canon_t2f); f(d_full_to_canon); f(d_full_scatter_f_idx);
    f(d_riv_to_turn); f(d_riv_rank_offsets); f(d_riv_rank_starts); f(d_riv_num_ranks);
    f(d_turn_weights); f(d_riv_weights);
    f(d_f_init[0]); f(d_f_init[1]); f(d_root_cfv[0]); f(d_root_cfv[1]);
    f(d_f_reg); f(d_f_cur); f(d_f_cum);
    f(d_f_rh); f(d_f_ro); f(d_f_cfv);
    f(d_f_children); f(d_f_fold_ids); f(d_f_fold_pay[0]); f(d_f_fold_pay[1]);
    f(d_t_cur); f(d_t_rh); f(d_t_ro); f(d_t_cfv);
    f(d_r_cur); f(d_r_rh); f(d_r_ro); f(d_r_cfv);
    if (stream) {
      cudaStreamSynchronize(stream);
      cudaStreamDestroy(stream);
      stream = nullptr;
    }
  }
};

CudaNlheFlopSolver::CudaNlheFlopSolver(const FlopTreeConfig& cfg,
                                       const std::array<Card, 3>& flop_board,
                                       std::span<const float> oop_flop_init,
                                       std::span<const float> ip_flop_init)
    : impl_(std::make_unique<Impl>()) {
  static std::once_flag pool_once;
  std::call_once(pool_once, []() {
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
      cudaMemPool_t pool = nullptr;
      if (cudaDeviceGetDefaultMemPool(&pool, dev) == cudaSuccess && pool) {
        uint64_t threshold = UINT64_MAX;
        cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold);
      }
    }
  });
  auto& im = *impl_;
  cuda_check(cudaStreamCreateWithFlags(&im.stream, cudaStreamNonBlocking), "flop stream create");
  im.alloc(im.d_iter, 1, "f_d_iter");
  im.alloc(im.d_dcfr, 1, "f_d_dcfr");
  cuda_check(cudaMemset(im.d_iter, 0, sizeof(int)), "zero f_d_iter");
  im.cfg = cfg;
  im.board = flop_board;
  im.card_to_floc.fill(-1);

  CardMask fmask = 0;
  for (Card c : flop_board) fmask |= card_bit(c);
  int loc = 0;
  for (Card c = 0; c < kDeckSize; ++c) {
    if (!(fmask & card_bit(c))) {
      im.card_to_floc[c] = static_cast<int8_t>(loc);
      im.floc_to_card[loc] = c;
      ++loc;
    }
  }

  // 1. Compact active flop combos.
  std::vector<int32_t> full_to_act_flop(kNumNlheFlopCombos, -1);
  int idx = 0;
  for (int c1 = 1; c1 < kFlopRemaining; ++c1) {
    for (int c0 = 0; c0 < c1; ++c0) {
      if (oop_flop_init[idx] > 0.0f || ip_flop_init[idx] > 0.0f) {
        full_to_act_flop[idx] = static_cast<int32_t>(im.h_flop_packed.size());
        im.active_to_full.push_back(idx);
        im.h_flop_packed.push_back(static_cast<uint32_t>(c0) | (static_cast<uint32_t>(c1) << 8));
        im.host_init[0].push_back(oop_flop_init[idx]);
        im.host_init[1].push_back(ip_flop_init[idx]);
      }
      ++idx;
    }
  }
  im.n_flop = static_cast<int>(im.h_flop_packed.size());

  // 2-3. Lossless flop suit isomorphism + compacted Turn & River layouts (cached for full-range flops).
  const BoardSymmetry sym = BoardSymmetry::from_board(flop_board);
  const bool use_iso = nlhe_flop_ranges_symmetric(
      im.floc_to_card, im.card_to_floc, im.h_flop_packed, full_to_act_flop,
      sym, im.host_init[0], im.host_init[1]);
  const bool can_cache = (im.n_flop == kNumNlheFlopCombos && use_iso);
  const uint32_t cache_key = static_cast<uint32_t>(flop_board[0]) |
                             (static_cast<uint32_t>(flop_board[1]) << 8) |
                             (static_cast<uint32_t>(flop_board[2]) << 16);

  std::shared_ptr<const NlheFlopLayoutCache> cached;
  if (can_cache) {
    std::lock_guard<std::mutex> lk(g_nlhe_flop_cache_mu);
    auto it = g_nlhe_flop_cache.find(cache_key);
    if (it != g_nlhe_flop_cache.end()) cached = it->second;
  }

  std::vector<int32_t> h_canon_t2f;
  std::vector<uint32_t> h_riv_packed;
  std::vector<int32_t> h_rank_offsets, h_rank_starts, h_num_ranks;

  if (cached) {
    im.layout_cache = cached;
    im.num_canon_turns = cached->num_canon_turns;
    im.n_turn_stride = cached->n_turn_stride;
    im.n_riv_stride = cached->n_riv_stride;
    im.h_full_to_canon = cached->h_full_to_canon;
    im.h_turn_packed = cached->h_turn_packed;
    im.h_turn_active_n = cached->h_turn_active_n;
    im.h_riv_active_n = cached->h_riv_active_n;
    im.h_riv_to_turn = cached->h_riv_to_turn;
    im.h_full_scatter_f_idx = cached->h_full_scatter_f_idx;
  } else {
    std::vector<int32_t> canon_floc_turn;
    std::array<SuitPerm, kFlopRemaining> full_to_inv_perm{};
    if (use_iso) {
      auto crun = build_canonical_runouts(flop_board);
      im.num_canon_turns = static_cast<int>(crun.canonical_cards.size());
      canon_floc_turn.resize(im.num_canon_turns);
      for (int ct = 0; ct < im.num_canon_turns; ++ct) {
        canon_floc_turn[ct] = im.card_to_floc[crun.canonical_cards[ct]];
      }
      for (int t = 0; t < kFlopRemaining; ++t) {
        Card tc = im.floc_to_card[t];
        im.h_full_to_canon[t] = crun.card_to_canon[tc];
        full_to_inv_perm[t] = invert_suit_perm(crun.card_to_perm[tc]);
      }
    } else {
      im.num_canon_turns = kFlopRemaining;
      canon_floc_turn.resize(kFlopRemaining);
      for (int t = 0; t < kFlopRemaining; ++t) {
        canon_floc_turn[t] = t;
        im.h_full_to_canon[t] = t;
        full_to_inv_perm[t] = {0, 1, 2, 3};
      }
    }

    const int kNT_b = im.num_canon_turns;
    const int kNR_b = kNT_b * kTurnRemaining;

    struct TempTurn {
      std::vector<uint32_t> turn_packed;
      std::vector<int32_t> t2f;
      std::vector<SortedRiverHands> rivers;
      std::vector<std::vector<int32_t>> r2t;
      int max_rn = 0;
    };
    std::vector<TempTurn> tmp_turns(kNT_b);

    const int nthreads = std::max(1, std::min<int>(kNT_b, static_cast<int>(std::thread::hardware_concurrency())));
    std::vector<std::thread> workers;
    workers.reserve(nthreads);
    for (int tid = 0; tid < nthreads; ++tid) {
      workers.emplace_back([&, tid]() {
        for (int ct = tid; ct < kNT_b; ct += nthreads) {
          const int t_floc = canon_floc_turn[ct];
          std::array<Card, 4> tboard = {flop_board[0], flop_board[1], flop_board[2], im.floc_to_card[t_floc]};
          auto tbd = TurnBoardData::build(tboard, 2);

          std::vector<int32_t> full_t_to_act(kNumNlheTurnCombos, -1);
          auto& TT = tmp_turns[ct];
          for (int s = 0; s < kNumNlheTurnCombos; ++s) {
            uint32_t p = tbd.turn_packed[s];
            int f0 = im.card_to_floc[tbd.local_to_card[p & 0xFF]];
            int f1 = im.card_to_floc[tbd.local_to_card[(p >> 8) & 0xFF]];
            int32_t act_f = full_to_act_flop[colex2(f0, f1)];
            if (act_f < 0) continue;
            full_t_to_act[s] = static_cast<int32_t>(TT.turn_packed.size());
            TT.turn_packed.push_back(p);
            TT.t2f.push_back(act_f);
          }

          TT.rivers.resize(kTurnRemaining);
          TT.r2t.resize(kTurnRemaining);
          for (int r = 0; r < kTurnRemaining; ++r) {
            const auto& rh = tbd.river_hands[r];
            const auto& base_r2t = tbd.river_to_turn[r];
            SortedRiverHands crh;
            crh.k = 2;
            crh.rank_offsets.push_back(0);
            auto& cr2t = TT.r2t[r];
            for (int g = 0; g < rh.num_ranks; ++g) {
              int added = 0;
              for (int s = rh.rank_offsets[g]; s < rh.rank_offsets[g + 1]; ++s) {
                int32_t act_t = full_t_to_act[base_r2t[s]];
                if (act_t < 0) continue;
                crh.sorted_packed.push_back(rh.sorted_packed[s]);
                cr2t.push_back(act_t);
                ++added;
              }
              if (added > 0) crh.rank_offsets.push_back(static_cast<int32_t>(crh.sorted_packed.size()));
            }
            crh.num_combos = static_cast<int>(crh.sorted_packed.size());
            crh.num_ranks = static_cast<int>(crh.rank_offsets.size()) - 1;
            TT.max_rn = std::max(TT.max_rn, crh.num_combos);
            TT.rivers[r] = std::move(crh);
          }
        }
      });
    }
    for (auto& w : workers) w.join();

    int max_tn_b = 0, max_rn_b = 0;
    for (int ct = 0; ct < kNT_b; ++ct) {
      max_tn_b = std::max<int>(max_tn_b, static_cast<int>(tmp_turns[ct].turn_packed.size()));
      max_rn_b = std::max(max_rn_b, tmp_turns[ct].max_rn);
    }

    im.n_turn_stride = max_tn_b;
    im.n_riv_stride = max_rn_b;

    im.h_turn_packed.assign(static_cast<size_t>(kNT_b) * max_tn_b, 0);
    im.h_turn_active_n.resize(kNT_b);
    h_canon_t2f.assign(static_cast<size_t>(kNT_b) * max_tn_b, -1);

    h_riv_packed.assign(static_cast<size_t>(kNR_b) * max_rn_b, 0);
    im.h_riv_active_n.resize(kNR_b);
    im.h_riv_to_turn.assign(static_cast<size_t>(kNR_b) * max_rn_b, -1);
    im.h_riv_hands.resize(kNR_b);
    h_rank_starts.resize(kNR_b);
    h_num_ranks.resize(kNR_b);

    for (int ct = 0; ct < kNT_b; ++ct) {
      auto& TT = tmp_turns[ct];
      im.h_turn_active_n[ct] = static_cast<int32_t>(TT.turn_packed.size());
      std::copy(TT.turn_packed.begin(), TT.turn_packed.end(),
                im.h_turn_packed.begin() + static_cast<size_t>(ct) * max_tn_b);
      std::copy(TT.t2f.begin(), TT.t2f.end(),
                h_canon_t2f.begin() + static_cast<size_t>(ct) * max_tn_b);
      for (int r = 0; r < kTurnRemaining; ++r) {
        int gid = ct * kTurnRemaining + r;
        im.h_riv_hands[gid] = std::move(TT.rivers[r]);
        const auto& rh = im.layout_cache ? im.layout_cache->h_riv_hands[gid] : im.h_riv_hands[gid];
        im.h_riv_active_n[gid] = rh.num_combos;
        std::copy(rh.sorted_packed.begin(), rh.sorted_packed.end(),
                  h_riv_packed.begin() + static_cast<size_t>(gid) * max_rn_b);
        std::copy(TT.r2t[r].begin(), TT.r2t[r].end(),
                  im.h_riv_to_turn.begin() + static_cast<size_t>(gid) * max_rn_b);
        h_rank_starts[gid] = static_cast<int32_t>(h_rank_offsets.size());
        h_num_ranks[gid] = rh.num_ranks;
        h_rank_offsets.insert(h_rank_offsets.end(), rh.rank_offsets.begin(), rh.rank_offsets.end());
      }
    }

    im.h_full_scatter_f_idx.assign(static_cast<size_t>(kFlopRemaining) * max_tn_b, -1);
    for (int t_full = 0; t_full < kFlopRemaining; ++t_full) {
      int ct = im.h_full_to_canon[t_full];
      const auto& inv_p = full_to_inv_perm[t_full];
      std::array<int8_t, kFlopRemaining> lp{};
      for (int lc = 0; lc < kFlopRemaining; ++lc) {
        lp[lc] = im.card_to_floc[permute_card(im.floc_to_card[lc], inv_p)];
      }
      const int act_tn = im.h_turn_active_n[ct];
      const int32_t* base_t2f = h_canon_t2f.data() + static_cast<size_t>(ct) * max_tn_b;
      int32_t* dst = im.h_full_scatter_f_idx.data() + static_cast<size_t>(t_full) * max_tn_b;
      if (inv_p == SuitPerm{0, 1, 2, 3}) {
        std::copy(base_t2f, base_t2f + act_tn, dst);
      } else {
        for (int s = 0; s < act_tn; ++s) {
          dst[s] = full_to_act_flop[permute_nlhe_flop_combo(im.h_flop_packed[base_t2f[s]], lp)];
        }
      }
    }

    if (can_cache) {
      auto entry = std::make_shared<NlheFlopLayoutCache>();
      entry->num_canon_turns = im.num_canon_turns;
      entry->n_turn_stride = im.n_turn_stride;
      entry->n_riv_stride = im.n_riv_stride;
      entry->h_full_to_canon = im.h_full_to_canon;
      entry->h_turn_packed = im.h_turn_packed;
      entry->h_turn_active_n = im.h_turn_active_n;
      entry->h_canon_t2f = std::move(h_canon_t2f);
      entry->h_riv_packed = std::move(h_riv_packed);
      entry->h_riv_active_n = im.h_riv_active_n;
      entry->h_riv_to_turn = im.h_riv_to_turn;
      entry->h_rank_offsets = std::move(h_rank_offsets);
      entry->h_rank_starts = std::move(h_rank_starts);
      entry->h_num_ranks = std::move(h_num_ranks);
      entry->h_full_scatter_f_idx = im.h_full_scatter_f_idx;
      entry->h_riv_hands = std::move(im.h_riv_hands);
      cached = entry;
      im.layout_cache = cached;
      std::lock_guard<std::mutex> lk(g_nlhe_flop_cache_mu);
      g_nlhe_flop_cache[cache_key] = entry;
    }
  }

  const int kNT = im.num_canon_turns;
  const int kNR = kNT * kTurnRemaining;
  const int max_tn = im.n_turn_stride;
  const int max_rn = im.n_riv_stride;
  const auto& ref_canon_t2f = cached ? cached->h_canon_t2f : h_canon_t2f;
  const auto& ref_riv_packed = cached ? cached->h_riv_packed : h_riv_packed;
  const auto& ref_rank_offsets = cached ? cached->h_rank_offsets : h_rank_offsets;
  const auto& ref_rank_starts = cached ? cached->h_rank_starts : h_rank_starts;
  const auto& ref_num_ranks = cached ? cached->h_num_ranks : h_num_ranks;

  im.alloc(im.d_flop_packed, im.n_flop, "f_packed");
  im.alloc(im.d_turn_packed_all, im.h_turn_packed.size(), "t_packed");
  im.alloc(im.d_riv_packed_all, ref_riv_packed.size(), "r_packed");
  im.alloc(im.d_turn_active_n, kNT, "t_actn");
  im.alloc(im.d_riv_active_n, kNR, "r_actn");
  im.alloc(im.d_canon_t2f, ref_canon_t2f.size(), "ct2f");
  im.alloc(im.d_full_to_canon, kFlopRemaining, "f2c");
  im.alloc(im.d_full_scatter_f_idx, im.h_full_scatter_f_idx.size(), "fscat");
  im.alloc(im.d_riv_to_turn, im.h_riv_to_turn.size(), "r2t");
  im.alloc(im.d_riv_rank_offsets, ref_rank_offsets.size(), "r_ro");
  im.alloc(im.d_riv_rank_starts, ref_rank_starts.size(), "r_rs");
  im.alloc(im.d_riv_num_ranks, ref_num_ranks.size(), "r_nr");
  im.alloc(im.d_turn_weights, kFlopRemaining, "t_w");
  im.alloc(im.d_riv_weights, kNR, "r_w");
  {
    std::vector<float> ones_t(kFlopRemaining, 1.0f);
    std::vector<float> ones_r(kNR, 1.0f);
    cuda_check(cudaMemcpy(im.d_turn_weights, ones_t.data(), ones_t.size() * 4, cudaMemcpyHostToDevice), "init tw");
    cuda_check(cudaMemcpy(im.d_riv_weights, ones_r.data(), ones_r.size() * 4, cudaMemcpyHostToDevice), "init rw");
  }

  cuda_check(cudaMemcpy(im.d_flop_packed, im.h_flop_packed.data(), im.n_flop * 4, cudaMemcpyHostToDevice), "cpy fp");
  cuda_check(cudaMemcpy(im.d_turn_packed_all, im.h_turn_packed.data(), im.h_turn_packed.size() * 4, cudaMemcpyHostToDevice), "cpy tp");
  cuda_check(cudaMemcpy(im.d_riv_packed_all, ref_riv_packed.data(), ref_riv_packed.size() * 4, cudaMemcpyHostToDevice), "cpy rp");
  cuda_check(cudaMemcpy(im.d_turn_active_n, im.h_turn_active_n.data(), kNT * 4, cudaMemcpyHostToDevice), "cpy tan");
  cuda_check(cudaMemcpy(im.d_riv_active_n, im.h_riv_active_n.data(), kNR * 4, cudaMemcpyHostToDevice), "cpy ran");
  cuda_check(cudaMemcpy(im.d_canon_t2f, ref_canon_t2f.data(), ref_canon_t2f.size() * 4, cudaMemcpyHostToDevice), "cpy ct2f");
  cuda_check(cudaMemcpy(im.d_full_to_canon, im.h_full_to_canon.data(), kFlopRemaining * 4, cudaMemcpyHostToDevice), "cpy f2c");
  cuda_check(cudaMemcpy(im.d_full_scatter_f_idx, im.h_full_scatter_f_idx.data(), im.h_full_scatter_f_idx.size() * 4, cudaMemcpyHostToDevice), "cpy fscat");
  cuda_check(cudaMemcpy(im.d_riv_to_turn, im.h_riv_to_turn.data(), im.h_riv_to_turn.size() * 4, cudaMemcpyHostToDevice), "cpy r2t");
  cuda_check(cudaMemcpy(im.d_riv_rank_offsets, ref_rank_offsets.data(), ref_rank_offsets.size() * 4, cudaMemcpyHostToDevice), "cpy ro");
  cuda_check(cudaMemcpy(im.d_riv_rank_starts, ref_rank_starts.data(), ref_rank_starts.size() * 4, cudaMemcpyHostToDevice), "cpy rs");
  cuda_check(cudaMemcpy(im.d_riv_num_ranks, ref_num_ranks.data(), ref_num_ranks.size() * 4, cudaMemcpyHostToDevice), "cpy nr");

  // Build Flop tree & allocate compact flop buffers.
  const float P0 = cfg.flop_cfg.initial_pot;
  im.flop_tree = GameTree::build_river(cfg.flop_cfg);
  const int f_nodes = static_cast<int>(im.flop_tree.nodes.size());
  const size_t f_edge_e = static_cast<size_t>(im.flop_tree.total_action_edges) * im.n_flop;

  for (int p = 0; p < 2; ++p) {
    im.alloc(im.d_f_init[p], im.n_flop, "f_init");
    cuda_check(cudaMemcpy(im.d_f_init[p], im.host_init[p].data(), im.n_flop * 4, cudaMemcpyHostToDevice), "cpy f_init");
  }
  im.alloc(im.d_f_reg, f_edge_e, "f_reg");
  im.alloc(im.d_f_cur, f_edge_e, "f_cur");
  im.alloc(im.d_f_cum, f_edge_e, "f_cum");
  cuda_check(cudaMemset(im.d_f_reg, 0, f_edge_e * 2), "zf_reg");
  cuda_check(cudaMemset(im.d_f_cum, 0, f_edge_e * 4), "zf_cum");

  im.alloc(im.d_f_rh, static_cast<size_t>(f_nodes) * im.n_flop, "f_rh");
  im.alloc(im.d_f_ro, static_cast<size_t>(f_nodes) * im.n_flop, "f_ro");
  im.alloc(im.d_f_cfv, static_cast<size_t>(f_nodes) * im.n_flop, "f_cfv");
  im.alloc(im.d_root_cfv[0], im.n_flop, "f_rcfv0");
  im.alloc(im.d_root_cfv[1], im.n_flop, "f_rcfv1");
  cuda_check(cudaMemset(im.d_root_cfv[0], 0, im.n_flop * 4), "zrcfv0");
  cuda_check(cudaMemset(im.d_root_cfv[1], 0, im.n_flop * 4), "zrcfv1");

  auto upload_children = [&](const GameTree& tr, int32_t*& d_ch) {
    if (tr.total_action_edges == 0) return;
    std::vector<int32_t> ch(tr.total_action_edges);
    for (size_t aid = 0; aid < tr.action_nodes.size(); ++aid) {
      const TreeNode& node = tr.nodes[tr.action_nodes[aid]];
      for (int a = 0; a < node.num_actions; ++a)
        ch[tr.node_edge_offset[aid] + a] = tr.actions[node.action_offset + a].child;
    }
    im.alloc(d_ch, ch.size(), "ch");
    cuda_check(cudaMemcpy(d_ch, ch.data(), ch.size() * 4, cudaMemcpyHostToDevice), "cpy ch");
  };
  upload_children(im.flop_tree, im.d_f_children);

  if (!im.flop_tree.fold_nodes.empty()) {
    int nf = static_cast<int>(im.flop_tree.fold_nodes.size());
    im.alloc(im.d_f_fold_ids, nf, "f_fids");
    cuda_check(cudaMemcpy(im.d_f_fold_ids, im.flop_tree.fold_nodes.data(), nf * 4, cudaMemcpyHostToDevice), "cpy ff");
    for (int tr = 0; tr < 2; ++tr) {
      std::vector<float> pay(nf);
      for (int i = 0; i < nf; ++i) {
        const TreeNode& fn = im.flop_tree.nodes[im.flop_tree.fold_nodes[i]];
        pay[i] = (fn.player == tr) ? (P0 + fn.invested[1 - tr]) : (-fn.invested[tr]);
      }
      im.alloc(im.d_f_fold_pay[tr], nf, "f_fpay");
      cuda_check(cudaMemcpy(im.d_f_fold_pay[tr], pay.data(), nf * 4, cudaMemcpyHostToDevice), "cpy ffp");
    }
  }

  // Build compacted Turn & River subgames for each Flop chance node.
  im.groups.resize(im.flop_tree.showdown_nodes.size());
  for (size_t fi = 0; fi < im.flop_tree.showdown_nodes.size(); ++fi) {
    auto& g = im.groups[fi];
    g.flop_chance_nid = im.flop_tree.showdown_nodes[fi];
    const TreeNode& fcn = im.flop_tree.nodes[g.flop_chance_nid];
    g.flop_invested = fcn.invested[0];

    BetTreeConfig tcfg = cfg.turn_cfg;
    tcfg.initial_pot = fcn.pot;
    tcfg.effective_stack = std::max(0.0f, cfg.flop_cfg.effective_stack - g.flop_invested);

    if (tcfg.effective_stack < 1e-3f) {
      g.turn_tree.config = tcfg;
      TreeNode cn{};
      cn.type = NodeType::Showdown;
      cn.pot = fcn.pot;
      cn.rake = fcn.rake;
      cn.showdown_id = 0;
      g.turn_tree.nodes.push_back(cn);
      g.turn_tree.showdown_nodes.push_back(0);
    } else {
      g.turn_tree = GameTree::build_river(tcfg);
    }

    im.max_t_nodes = std::max<int>(im.max_t_nodes, static_cast<int>(g.turn_tree.nodes.size()));
    im.max_t_edges = std::max<int>(im.max_t_edges, g.turn_tree.total_action_edges);

    if (g.turn_tree.total_action_edges > 0) {
      upload_children(g.turn_tree, g.d_t_children);
    }

    if (!g.turn_tree.fold_nodes.empty()) {
      int nf = static_cast<int>(g.turn_tree.fold_nodes.size());
      im.alloc(g.d_t_fold_ids, nf, "t_fids");
      cuda_check(cudaMemcpy(g.d_t_fold_ids, g.turn_tree.fold_nodes.data(), nf * 4, cudaMemcpyHostToDevice), "cpy tf");
      for (int tr = 0; tr < 2; ++tr) {
        std::vector<float> pay(nf);
        for (int i = 0; i < nf; ++i) {
          const TreeNode& fn = g.turn_tree.nodes[g.turn_tree.fold_nodes[i]];
          pay[i] = (fn.player == tr) ? (P0 + g.flop_invested + fn.invested[1 - tr])
                                     : (-(g.flop_invested + fn.invested[tr]));
        }
        im.alloc(g.d_t_fold_pay[tr], nf, "t_fpay");
        cuda_check(cudaMemcpy(g.d_t_fold_pay[tr], pay.data(), nf * 4, cudaMemcpyHostToDevice), "cpy tfp");
      }
    }

    g.rivers.resize(g.turn_tree.showdown_nodes.size());
    for (size_t ti = 0; ti < g.turn_tree.showdown_nodes.size(); ++ti) {
      auto& rl = g.rivers[ti];
      rl.turn_chance_nid = g.turn_tree.showdown_nodes[ti];
      const TreeNode& tcn = g.turn_tree.nodes[rl.turn_chance_nid];
      rl.cum_invested = g.flop_invested + tcn.invested[0];

      BetTreeConfig rcfg = cfg.river_cfg;
      rcfg.initial_pot = tcn.pot;
      rcfg.effective_stack = std::max(0.0f, cfg.flop_cfg.effective_stack - rl.cum_invested);

      if (rcfg.effective_stack < 1e-3f) {
        rl.river_tree.config = rcfg;
        TreeNode sd{};
        sd.type = NodeType::Showdown;
        sd.pot = tcn.pot;
        sd.rake = tcn.rake;
        sd.showdown_id = 0;
        rl.river_tree.nodes.push_back(sd);
        rl.river_tree.showdown_nodes.push_back(0);
      } else {
        rl.river_tree = GameTree::build_river(rcfg);
      }

      im.max_r_nodes = std::max<int>(im.max_r_nodes, static_cast<int>(rl.river_tree.nodes.size()));
      im.max_r_edges = std::max<int>(im.max_r_edges, rl.river_tree.total_action_edges);

      if (rl.river_tree.total_action_edges > 0) {
        upload_children(rl.river_tree, rl.d_r_children);
      }

      int nsd = static_cast<int>(rl.river_tree.showdown_nodes.size());
      if (nsd > 0) {
        std::vector<float> hn(nsd), ht(nsd);
        for (int i = 0; i < nsd; ++i) {
          const TreeNode& sn = rl.river_tree.nodes[rl.river_tree.showdown_nodes[i]];
          hn[i] = 0.5f * (P0 - sn.rake);
          ht[i] = hn[i] + rl.cum_invested + sn.invested[0];
        }
        im.alloc(rl.d_r_sd_ids, nsd, "r_sd");
        im.alloc(rl.d_r_sd_hn, nsd, "r_hn");
        im.alloc(rl.d_r_sd_ht, nsd, "r_ht");
        cuda_check(cudaMemcpy(rl.d_r_sd_ids, rl.river_tree.showdown_nodes.data(), nsd * 4, cudaMemcpyHostToDevice), "cpy rsd");
        cuda_check(cudaMemcpy(rl.d_r_sd_hn, hn.data(), nsd * 4, cudaMemcpyHostToDevice), "cpy rhn");
        cuda_check(cudaMemcpy(rl.d_r_sd_ht, ht.data(), nsd * 4, cudaMemcpyHostToDevice), "cpy rht");
      }

      int nf = static_cast<int>(rl.river_tree.fold_nodes.size());
      if (nf > 0) {
        im.alloc(rl.d_r_fold_ids, nf, "r_fids");
        cuda_check(cudaMemcpy(rl.d_r_fold_ids, rl.river_tree.fold_nodes.data(), nf * 4, cudaMemcpyHostToDevice), "cpy rf");
        for (int tr = 0; tr < 2; ++tr) {
          std::vector<float> pay(nf);
          for (int i = 0; i < nf; ++i) {
            const TreeNode& fn = rl.river_tree.nodes[rl.river_tree.fold_nodes[i]];
            pay[i] = (fn.player == tr) ? (P0 + rl.cum_invested + fn.invested[1 - tr])
                                       : (-(rl.cum_invested + fn.invested[tr]));
          }
          im.alloc(rl.d_r_fold_pay[tr], nf, "r_fpay");
          cuda_check(cudaMemcpy(rl.d_r_fold_pay[tr], pay.data(), nf * 4, cudaMemcpyHostToDevice), "cpy rfp");
        }
      }
    }
  }

  if (im.max_t_edges > 0) im.alloc(im.d_t_cur, static_cast<size_t>(kNT) * im.max_t_edges * max_tn, "t_cur");
  im.alloc(im.d_t_rh, static_cast<size_t>(kNT) * im.max_t_nodes * max_tn, "t_rh");
  im.alloc(im.d_t_ro, static_cast<size_t>(kNT) * im.max_t_nodes * max_tn, "t_ro");
  im.alloc(im.d_t_cfv, static_cast<size_t>(kNT) * im.max_t_nodes * max_tn, "t_cfv");

  if (im.max_r_edges > 0) im.alloc(im.d_r_cur, static_cast<size_t>(kNR) * im.max_r_edges * max_rn, "r_cur");
  im.alloc(im.d_r_rh, static_cast<size_t>(kNR) * im.max_r_nodes * max_rn, "r_rh");
  im.alloc(im.d_r_ro, static_cast<size_t>(kNR) * im.max_r_nodes * max_rn, "r_ro");
  im.alloc(im.d_r_cfv, static_cast<size_t>(kNR) * im.max_r_nodes * max_rn, "r_cfv");

  // Trim default CUDA async memory pool so prior flops' cudaFreeAsync blocks return to cudaMemGetInfo.
  cuda_check(cudaStreamSynchronize(im.stream), "pre-spill sync");
  cudaMemPool_t mem_pool = nullptr;
  if (cudaDeviceGetDefaultMemPool(&mem_pool, 0) == cudaSuccess && mem_pool != nullptr) {
    cudaMemPoolTrimTo(mem_pool, 0);
  }
  size_t free_vram = 0, tot_vram = 0;
  cuda_check(cudaMemGetInfo(&free_vram, &tot_vram), "cudaMemGetInfo");
  constexpr size_t kVramHeadroom = 1536ULL << 20;  // Reserve 1.5 GB for CUDA Graph & runtime
  size_t vram_budget = (free_vram > kVramHeadroom) ? (free_vram - kVramHeadroom) : 0;

  for (auto& g : im.groups) {
    if (g.turn_tree.total_action_edges > 0) {
      size_t te = static_cast<size_t>(kNT) * g.turn_tree.total_action_edges * max_tn;
      im.alloc_zeroed_spillable(g.d_t_reg, te, "t_reg", vram_budget);
    }
    for (auto& rl : g.rivers) {
      if (rl.river_tree.total_action_edges > 0) {
        size_t re = static_cast<size_t>(kNR) * rl.river_tree.total_action_edges * max_rn;
        im.alloc_zeroed_spillable(rl.d_r_reg, re, "r_reg", vram_budget);
      }
    }
  }
  if (cfg.store_cum) {
    for (auto& g : im.groups) {
      if (g.turn_tree.total_action_edges > 0) {
        size_t te = static_cast<size_t>(kNT) * g.turn_tree.total_action_edges * max_tn;
        im.alloc_zeroed_spillable(g.d_t_cum, te, "t_cum", vram_budget);
      }
      for (auto& rl : g.rivers) {
        if (rl.river_tree.total_action_edges > 0) {
          size_t re = static_cast<size_t>(kNR) * rl.river_tree.total_action_edges * max_rn;
          im.alloc_zeroed_spillable(rl.d_r_cum, re, "r_cum", vram_budget);
        }
      }
    }
  }
  cuda_check(cudaStreamSynchronize(im.stream), "post-spill sync");
  if (im.total_ram > 0) {
    std::printf("  [CudaNlheFlopSolver] Memory: %zu MB VRAM + %zu MB pinned RAM\n",
                im.total_vram / (1024 * 1024), im.total_ram / (1024 * 1024));
    std::fflush(stdout);
  }
}

CudaNlheFlopSolver::~CudaNlheFlopSolver() = default;

void CudaNlheFlopSolver::step(int num_iterations) {
  auto& im = *impl_;
  const int kNT = im.num_canon_turns;
  const int kNR = kNT * kTurnRemaining;
  const int nf_c = im.n_flop;
  const int nt_s = im.n_turn_stride;
  const int nr_s = im.n_riv_stride;
  const int kGridF = (nf_c + 255) / 256;
  const int kGridT = (nt_s + 255) / 256;
  const int kGridR = (nr_s + 255) / 256;
  const int sd_blk = (nr_s <= 256) ? 64 : 128;
  const float turn_scale = 1.0f / 45.0f;
  const float riv_scale = 1.0f / 44.0f;

  if (!im.step_graph_exec[0]) {
    auto capture_pass = [&](bool update_regrets, int slot) {
      cuda_check(cudaStreamBeginCapture(im.stream, cudaStreamCaptureModeThreadLocal), "flop graph begin");

      if (update_regrets) {
        flop_inc_dcfr_kernel<<<1, 1, 0, im.stream>>>(im.d_iter, im.d_dcfr);
      }

      for (int tr = 0; tr < 2; ++tr) {
        cudaMemcpyAsync(im.d_f_rh, im.d_f_init[tr], nf_c * 4, cudaMemcpyDeviceToDevice, im.stream);
        cudaMemcpyAsync(im.d_f_ro, im.d_f_init[1 - tr], nf_c * 4, cudaMemcpyDeviceToDevice, im.stream);

        for (size_t aid = 0; aid < im.flop_tree.action_nodes.size(); ++aid) {
          int32_t nid = im.flop_tree.action_nodes[aid];
          const TreeNode& node = im.flop_tree.nodes[nid];
          int32_t off = im.flop_tree.node_edge_offset[aid];
          const uint8_t* d_lk = (aid < im.flop_locks.size()) ? im.flop_locks[aid].d_is_locked : nullptr;
          const float* d_fs = (aid < im.flop_locks.size()) ? im.flop_locks[aid].d_fixed_strat : nullptr;
          flop_forward_dcfr_bf16_kernel<<<dim3(kGridF, 1), 256, 0, im.stream>>>(
              nf_c, node.num_actions, static_cast<int>(im.flop_tree.nodes.size()),
              im.flop_tree.total_action_edges, nid, off, (node.player == tr) ? 1 : 0, im.d_dcfr,
              im.d_f_reg, update_regrets ? im.d_f_cum : nullptr, im.d_f_cur, im.d_f_children + off,
              im.d_f_rh, im.d_f_ro, d_lk, d_fs);
        }

        if (!im.flop_tree.fold_nodes.empty()) {
          int nf = static_cast<int>(im.flop_tree.fold_nodes.size());
          generic_nlhe_fold_kernel<<<nf, sd_blk, 0, im.stream>>>(
              49, nf_c, nf, static_cast<int>(im.flop_tree.nodes.size()),
              im.d_flop_packed, 0, nullptr, im.d_f_fold_ids, im.d_f_fold_pay[tr], im.d_f_ro, im.d_f_cfv);
        }

        for (const auto& g : im.groups) {
          const int t_nodes = static_cast<int>(g.turn_tree.nodes.size());
          const int t_edges = g.turn_tree.total_action_edges;

          gather_street_kernel<<<dim3(kGridT, kNT), 256, 0, im.stream>>>(
              nt_s, t_nodes, static_cast<int>(im.flop_tree.nodes.size()),
              g.flop_chance_nid, nf_c, kNT, im.d_canon_t2f,
              im.d_f_rh, im.d_f_ro, im.d_t_rh, im.d_t_ro);

          for (size_t aid = 0; aid < g.turn_tree.action_nodes.size(); ++aid) {
            int32_t nid = g.turn_tree.action_nodes[aid];
            const TreeNode& node = g.turn_tree.nodes[nid];
            int32_t off = g.turn_tree.node_edge_offset[aid];
            flop_forward_dcfr_bf16_kernel<<<dim3(kGridT, kNT), 256, 0, im.stream>>>(
                nt_s, node.num_actions, t_nodes, t_edges, nid, off,
                (node.player == tr) ? 1 : 0, im.d_dcfr,
                g.d_t_reg, update_regrets ? g.d_t_cum : nullptr, im.d_t_cur, g.d_t_children + off, im.d_t_rh, im.d_t_ro);
          }

          if (!g.turn_tree.fold_nodes.empty()) {
            int nf = static_cast<int>(g.turn_tree.fold_nodes.size());
            generic_nlhe_fold_kernel<<<kNT * nf, sd_blk, 0, im.stream>>>(
                48, nt_s, nf, t_nodes, im.d_turn_packed_all, nt_s, im.d_turn_active_n,
                g.d_t_fold_ids, g.d_t_fold_pay[tr], im.d_t_ro, im.d_t_cfv);
          }

          for (const auto& rl : g.rivers) {
            const int r_nodes = static_cast<int>(rl.river_tree.nodes.size());
            const int r_edges = rl.river_tree.total_action_edges;

            gather_street_kernel<<<dim3(kGridR, kNR), 256, 0, im.stream>>>(
                nr_s, r_nodes, t_nodes, rl.turn_chance_nid, nt_s,
                kTurnRemaining, im.d_riv_to_turn, im.d_t_rh, im.d_t_ro, im.d_r_rh, im.d_r_ro);

            for (size_t aid = 0; aid < rl.river_tree.action_nodes.size(); ++aid) {
              int32_t nid = rl.river_tree.action_nodes[aid];
              const TreeNode& node = rl.river_tree.nodes[nid];
              int32_t off = rl.river_tree.node_edge_offset[aid];
              flop_forward_dcfr_bf16_kernel<<<dim3(kGridR, kNR), 256, 0, im.stream>>>(
                  nr_s, node.num_actions, r_nodes, r_edges, nid, off,
                  (node.player == tr) ? 1 : 0, im.d_dcfr,
                  rl.d_r_reg, update_regrets ? rl.d_r_cum : nullptr, im.d_r_cur, rl.d_r_children + off, im.d_r_rh, im.d_r_ro);
            }

            int nsd = static_cast<int>(rl.river_tree.showdown_nodes.size());
            if (nsd > 0) {
              flop_nlhe_showdown_kernel<<<kNR * nsd, sd_blk, 0, im.stream>>>(
                  nsd, r_nodes, nr_s, im.d_riv_packed_all, im.d_riv_rank_offsets,
                  im.d_riv_rank_starts, im.d_riv_num_ranks, rl.d_r_sd_ids, rl.d_r_sd_hn,
                  rl.d_r_sd_ht, im.d_r_ro, im.d_r_cfv);
            }
            int nf = static_cast<int>(rl.river_tree.fold_nodes.size());
            if (nf > 0) {
              generic_nlhe_fold_kernel<<<kNR * nf, sd_blk, 0, im.stream>>>(
                  47, nr_s, nf, r_nodes, im.d_riv_packed_all, nr_s, im.d_riv_active_n,
                  rl.d_r_fold_ids, rl.d_r_fold_pay[tr], im.d_r_ro, im.d_r_cfv);
            }

            for (int aid = static_cast<int>(rl.river_tree.action_nodes.size()) - 1; aid >= 0; --aid) {
              int32_t nid = rl.river_tree.action_nodes[aid];
              const TreeNode& node = rl.river_tree.nodes[nid];
              int32_t off = rl.river_tree.node_edge_offset[aid];
              flop_backward_dcfr_bf16_kernel<<<dim3(kGridR, kNR), 256, 0, im.stream>>>(
                  nr_s, node.num_actions, r_nodes, r_edges, nid, off,
                  (node.player == tr) ? 1 : 0, im.d_dcfr, im.d_r_cur,
                  update_regrets ? rl.d_r_reg : nullptr, rl.d_r_children + off, im.d_r_cfv);
            }

            zero_node_batch_kernel<<<dim3(kGridT, kNT), 256, 0, im.stream>>>(
                nt_s, t_nodes, rl.turn_chance_nid, im.d_t_cfv);
            scatter_street_kernel<<<dim3(kGridR, kNR), 256, 0, im.stream>>>(
                nr_s, r_nodes, t_nodes, rl.turn_chance_nid, nt_s,
                kTurnRemaining, riv_scale, im.d_riv_weights, im.d_riv_to_turn, im.d_r_cfv, im.d_t_cfv);
          }

          for (int aid = static_cast<int>(g.turn_tree.action_nodes.size()) - 1; aid >= 0; --aid) {
            int32_t nid = g.turn_tree.action_nodes[aid];
            const TreeNode& node = g.turn_tree.nodes[nid];
            int32_t off = g.turn_tree.node_edge_offset[aid];
            flop_backward_dcfr_bf16_kernel<<<dim3(kGridT, kNT), 256, 0, im.stream>>>(
                nt_s, node.num_actions, t_nodes, t_edges, nid, off,
                (node.player == tr) ? 1 : 0, im.d_dcfr, im.d_t_cur,
                update_regrets ? g.d_t_reg : nullptr, g.d_t_children + off, im.d_t_cfv);
          }

          cudaMemsetAsync(im.d_f_cfv + static_cast<size_t>(g.flop_chance_nid) * nf_c, 0,
                          nf_c * 4, im.stream);
          scatter_full49_turns_to_flop_kernel<<<dim3(kGridT, kFlopRemaining), 256, 0, im.stream>>>(
              nt_s, t_nodes, g.flop_chance_nid, nf_c, turn_scale,
              im.d_turn_weights, im.d_full_to_canon, im.d_full_scatter_f_idx, im.d_t_cfv, im.d_f_cfv);
        }

        for (int aid = static_cast<int>(im.flop_tree.action_nodes.size()) - 1; aid >= 0; --aid) {
          int32_t nid = im.flop_tree.action_nodes[aid];
          const TreeNode& node = im.flop_tree.nodes[nid];
          int32_t off = im.flop_tree.node_edge_offset[aid];
          flop_backward_dcfr_bf16_kernel<<<dim3(kGridF, 1), 256, 0, im.stream>>>(
              nf_c, node.num_actions, static_cast<int>(im.flop_tree.nodes.size()),
              im.flop_tree.total_action_edges, nid, off, (node.player == tr) ? 1 : 0, im.d_dcfr,
              im.d_f_cur, update_regrets ? im.d_f_reg : nullptr, im.d_f_children + off, im.d_f_cfv);
        }
        if (!update_regrets) {
          accum_root_cfv_kernel<<<kGridF, 256, 0, im.stream>>>(nf_c, im.d_dcfr, im.d_f_cfv, im.d_root_cfv[tr]);
        }
      }

      cuda_check(cudaStreamEndCapture(im.stream, &im.step_graph[slot]), "flop graph end");
      cuda_check(cudaGraphInstantiate(&im.step_graph_exec[slot], im.step_graph[slot], nullptr, nullptr, 0),
                 "flop graph instantiate");
    };
    capture_pass(true, 0);
    capture_pass(false, 1);
  }

  for (int it = 0; it < num_iterations; ++it) {
    ++im.iter;
    cuda_check(cudaGraphLaunch(im.step_graph_exec[0], im.stream), "flop graph launch");
  }
}

void CudaNlheFlopSolver::eval_frozen_root_cfvs() {
  auto& im = *impl_;
  if (!im.step_graph_exec[1]) step(0);
  double t = static_cast<double>(std::max(1, im.iter));
  double r = t / (t + 1.0);
  im.root_cfv_wsum = im.root_cfv_wsum * (r * r) + 1.0;
  cuda_check(cudaGraphLaunch(im.step_graph_exec[1], im.stream), "flop eval graph launch");
}

void CudaNlheFlopSolver::sync() { cuda_check(cudaStreamSynchronize(impl_->stream), "CudaNlheFlopSolver sync"); }

void CudaNlheFlopSolver::set_root_ranges(std::span<const float> oop_flop_full,
                                         std::span<const float> ip_flop_full) {
  auto& im = *impl_;
  cuda_check(cudaStreamSynchronize(im.stream), "sync before set_root_ranges");
  for (int i = 0; i < im.n_flop; ++i) {
    int32_t fi = im.active_to_full[static_cast<size_t>(i)];
    im.host_init[0][static_cast<size_t>(i)] = oop_flop_full[static_cast<size_t>(fi)];
    im.host_init[1][static_cast<size_t>(i)] = ip_flop_full[static_cast<size_t>(fi)];
  }
  cuda_check(cudaMemcpy(im.d_f_init[0], im.host_init[0].data(), im.n_flop * 4, cudaMemcpyHostToDevice), "nlhe set oop");
  cuda_check(cudaMemcpy(im.d_f_init[1], im.host_init[1].data(), im.n_flop * 4, cudaMemcpyHostToDevice), "nlhe set ip");
  reset_root_cfv_avg();
}

void CudaNlheFlopSolver::set_runout_rank_weights(const std::array<float, 13>& w_rank) {
  auto& im = *impl_;
  cuda_check(cudaStreamSynchronize(im.stream), "sync before set_runout_rank_weights");
  std::array<float, kFlopRemaining> tw{};
  double tsum = 0.0;
  for (int t = 0; t < kFlopRemaining; ++t) {
    tw[t] = std::max(0.05f, w_rank[card_rank(im.floc_to_card[t])]);
    tsum += tw[t];
  }
  const float t_inv = (tsum > 1e-9) ? static_cast<float>(kFlopRemaining / tsum) : 1.0f;
  for (int t = 0; t < kFlopRemaining; ++t) tw[t] *= t_inv;

  const int kNT = im.num_canon_turns;
  std::vector<int> canon_rep(kNT, -1);
  for (int t = 0; t < kFlopRemaining; ++t) {
    int ct = im.h_full_to_canon[t];
    if (ct >= 0 && ct < kNT && canon_rep[ct] < 0) canon_rep[ct] = t;
  }
  std::vector<float> rw(static_cast<size_t>(kNT) * kTurnRemaining, 1.0f);
  for (int ct = 0; ct < kNT; ++ct) {
    const int rep_t = canon_rep[ct];
    int ri = 0;
    double rsum = 0.0;
    for (int t = 0; t < kFlopRemaining; ++t) {
      if (t == rep_t) continue;
      float w = std::max(0.05f, w_rank[card_rank(im.floc_to_card[t])]);
      rw[static_cast<size_t>(ct) * kTurnRemaining + ri] = w;
      rsum += w;
      ++ri;
    }
    const float r_inv = (rsum > 1e-9) ? static_cast<float>(kTurnRemaining / rsum) : 1.0f;
    for (int r = 0; r < kTurnRemaining; ++r) rw[static_cast<size_t>(ct) * kTurnRemaining + r] *= r_inv;
  }
  cuda_check(cudaMemcpy(im.d_turn_weights, tw.data(), tw.size() * 4, cudaMemcpyHostToDevice), "nlhe set tw");
  cuda_check(cudaMemcpy(im.d_riv_weights, rw.data(), rw.size() * 4, cudaMemcpyHostToDevice), "nlhe set rw");
}

void CudaNlheFlopSolver::reset_root_cfv_avg() {
  auto& im = *impl_;
  cuda_check(cudaMemsetAsync(im.d_root_cfv[0], 0, im.n_flop * 4, im.stream), "nlhe zero rcfv0");
  cuda_check(cudaMemsetAsync(im.d_root_cfv[1], 0, im.n_flop * 4, im.stream), "nlhe zero rcfv1");
  im.root_cfv_wsum = 0.0;
}

void CudaNlheFlopSolver::get_last_root_cfvs(std::vector<float>& out_oop_full,
                                            std::vector<float>& out_ip_full) const {
  const auto& im = *impl_;
  cuda_check(cudaStreamSynchronize(im.stream), "sync before nlhe get_last_root_cfvs");
  std::vector<float> r0(im.n_flop), r1(im.n_flop);
  cuda_check(cudaMemcpy(r0.data(), im.d_root_cfv[0], im.n_flop * 4, cudaMemcpyDeviceToHost), "nlhe dl rcfv0");
  cuda_check(cudaMemcpy(r1.data(), im.d_root_cfv[1], im.n_flop * 4, cudaMemcpyDeviceToHost), "nlhe dl rcfv1");
  const float inv_w = (im.root_cfv_wsum > 1e-12) ? static_cast<float>(1.0 / im.root_cfv_wsum) : 1.0f;
  out_oop_full.assign(kNumNlheFlopCombos, 0.0f);
  out_ip_full.assign(kNumNlheFlopCombos, 0.0f);
  for (int i = 0; i < im.n_flop; ++i) {
    int32_t fi = im.active_to_full[static_cast<size_t>(i)];
    out_oop_full[static_cast<size_t>(fi)] = r0[static_cast<size_t>(i)] * inv_w;
    out_ip_full[static_cast<size_t>(fi)] = r1[static_cast<size_t>(i)] * inv_w;
  }
}

void CudaNlheFlopSolver::save_regrets_to_host(std::vector<uint16_t>& out_buf) const {
  const auto& im = *impl_;
  cuda_check(cudaStreamSynchronize(im.stream), "sync before save_regrets");
  const size_t kNT = static_cast<size_t>(im.num_canon_turns);
  const size_t kNR = kNT * kTurnRemaining;
  const size_t f_cnt = static_cast<size_t>(im.flop_tree.total_action_edges) * im.n_flop;
  size_t total = f_cnt;
  for (const auto& g : im.groups) {
    if (g.d_t_reg) total += kNT * g.turn_tree.total_action_edges * im.n_turn_stride;
    for (const auto& rl : g.rivers) {
      if (rl.d_r_reg) total += kNR * rl.river_tree.total_action_edges * im.n_riv_stride;
    }
  }
  out_buf.resize(total);
  size_t off = 0;
  if (f_cnt > 0) {
    cuda_check(cudaMemcpy(out_buf.data() + off, im.d_f_reg, f_cnt * 2, cudaMemcpyDeviceToHost), "save f_reg");
    off += f_cnt;
  }
  for (const auto& g : im.groups) {
    if (g.d_t_reg) {
      size_t cnt = kNT * g.turn_tree.total_action_edges * im.n_turn_stride;
      cuda_check(cudaMemcpy(out_buf.data() + off, g.d_t_reg, cnt * 2, cudaMemcpyDefault), "save t_reg");
      off += cnt;
    }
    for (const auto& rl : g.rivers) {
      if (rl.d_r_reg) {
        size_t cnt = kNR * rl.river_tree.total_action_edges * im.n_riv_stride;
        cuda_check(cudaMemcpy(out_buf.data() + off, rl.d_r_reg, cnt * 2, cudaMemcpyDefault), "save r_reg");
        off += cnt;
      }
    }
  }
}

void CudaNlheFlopSolver::load_regrets_from_host(std::span<const uint16_t> buf, int restored_iter) {
  auto& im = *impl_;
  cuda_check(cudaStreamSynchronize(im.stream), "sync before load_regrets");
  const size_t kNT = static_cast<size_t>(im.num_canon_turns);
  const size_t kNR = kNT * kTurnRemaining;
  const size_t f_cnt = static_cast<size_t>(im.flop_tree.total_action_edges) * im.n_flop;
  size_t off = 0;
  if (f_cnt > 0) {
    cuda_check(cudaMemcpy(im.d_f_reg, buf.data() + off, f_cnt * 2, cudaMemcpyHostToDevice), "load f_reg");
    off += f_cnt;
  }
  for (const auto& g : im.groups) {
    if (g.d_t_reg) {
      size_t cnt = kNT * g.turn_tree.total_action_edges * im.n_turn_stride;
      cuda_check(cudaMemcpy(g.d_t_reg, buf.data() + off, cnt * 2, cudaMemcpyDefault), "load t_reg");
      off += cnt;
    }
    for (const auto& rl : g.rivers) {
      if (rl.d_r_reg) {
        size_t cnt = kNR * rl.river_tree.total_action_edges * im.n_riv_stride;
        cuda_check(cudaMemcpy(rl.d_r_reg, buf.data() + off, cnt * 2, cudaMemcpyDefault), "load r_reg");
        off += cnt;
      }
    }
  }
  im.iter = restored_iter;
  cuda_check(cudaMemcpy(im.d_iter, &im.iter, sizeof(int), cudaMemcpyHostToDevice), "load d_iter");
}

void CudaNlheFlopSolver::set_node_lock(const NodeLock& lock) {
  auto& im = *impl_;
  const size_t na_nodes = im.flop_tree.action_nodes.size();
  if (lock.action_node_id < 0 || static_cast<size_t>(lock.action_node_id) >= na_nodes) return;
  cuda_check(cudaStreamSynchronize(im.stream), "sync before flop node_lock");
  if (im.flop_locks.size() < na_nodes) im.flop_locks.resize(na_nodes);
  auto& gl = im.flop_locks[static_cast<size_t>(lock.action_node_id)];
  gl.free_gpu();
  if (!lock.is_locked.empty() && !lock.fixed_strat.empty()) {
    cuda_check(cudaMalloc(&gl.d_is_locked, lock.is_locked.size()), "flop lock mask");
    cuda_check(cudaMemcpy(gl.d_is_locked, lock.is_locked.data(), lock.is_locked.size(),
                          cudaMemcpyHostToDevice), "cpy flop lock mask");
    cuda_check(cudaMalloc(&gl.d_fixed_strat, lock.fixed_strat.size() * sizeof(float)), "flop lock strat");
    cuda_check(cudaMemcpy(gl.d_fixed_strat, lock.fixed_strat.data(),
                          lock.fixed_strat.size() * sizeof(float), cudaMemcpyHostToDevice),
               "cpy flop lock strat");
  }
  for (int g = 0; g < 2; ++g) {
    if (im.step_graph_exec[g]) { cudaGraphExecDestroy(im.step_graph_exec[g]); im.step_graph_exec[g] = nullptr; }
    if (im.step_graph[g]) { cudaGraphDestroy(im.step_graph[g]); im.step_graph[g] = nullptr; }
  }
}

std::vector<int32_t> CudaNlheFlopSolver::active_flop_to_full() const {
  return impl_->active_to_full;
}

std::vector<float> CudaNlheFlopSolver::get_flop_average_strategy() const {
  const auto& im = *impl_;
  cuda_check(cudaStreamSynchronize(im.stream), "sync before flop avg");
  const int nf_c = im.n_flop;
  size_t total = static_cast<size_t>(im.flop_tree.total_action_edges) * nf_c;
  std::vector<float> cum(total);
  cuda_check(cudaMemcpy(cum.data(), im.d_f_cum, total * 4, cudaMemcpyDeviceToHost), "dl f_cum");
  std::vector<float> avg(total, 0.0f);
  for (size_t aid = 0; aid < im.flop_tree.action_nodes.size(); ++aid) {
    const TreeNode& node = im.flop_tree.nodes[im.flop_tree.action_nodes[aid]];
    const int num_a = node.num_actions;
    const size_t base = static_cast<size_t>(im.flop_tree.node_edge_offset[aid]) * nf_c;
    const float inv_a = 1.0f / static_cast<float>(num_a);
    for (int h = 0; h < nf_c; ++h) {
      float sum = 0.0f;
      for (int a = 0; a < num_a; ++a) sum += cum[base + static_cast<size_t>(a) * nf_c + h];
      if (sum > 1e-20f) {
        for (int a = 0; a < num_a; ++a)
          avg[base + static_cast<size_t>(a) * nf_c + h] =
              cum[base + static_cast<size_t>(a) * nf_c + h] / sum;
      } else {
        for (int a = 0; a < num_a; ++a)
          avg[base + static_cast<size_t>(a) * nf_c + h] = inv_a;
      }
    }
  }
  return avg;
}

ExploitabilityResult CudaNlheFlopSolver::compute_exploitability() const {
  const auto& im = *impl_;
  const int kNT = im.num_canon_turns;
  const int kNR = kNT * kTurnRemaining;
  const int nf_c = im.n_flop;
  const int nt_s = im.n_turn_stride;
  const int nr_s = im.n_riv_stride;
  const float P0 = im.cfg.flop_cfg.initial_pot;
  auto flop_avg = get_flop_average_strategy();

  auto normalize_cum = [](const GameTree& tr, int B, int n, const float* d_cum) {
    if (tr.total_action_edges == 0) return std::vector<float>{};
    size_t tot = static_cast<size_t>(B) * tr.total_action_edges * n;
    std::vector<float> cum(tot), avg(tot, 0.0f);
    cuda_check(cudaMemcpy(cum.data(), d_cum, tot * 4, cudaMemcpyDefault), "dl br cum");
    for (int b = 0; b < B; ++b) {
      size_t boff = static_cast<size_t>(b) * tr.total_action_edges * n;
      for (size_t aid = 0; aid < tr.action_nodes.size(); ++aid) {
        int na = tr.nodes[tr.action_nodes[aid]].num_actions;
        size_t base = boff + static_cast<size_t>(tr.node_edge_offset[aid]) * n;
        float inv_a = 1.0f / static_cast<float>(na);
        for (int h = 0; h < n; ++h) {
          float s = 0.0f;
          for (int a = 0; a < na; ++a) s += cum[base + static_cast<size_t>(a) * n + h];
          if (s > 1e-20f) {
            for (int a = 0; a < na; ++a) avg[base + static_cast<size_t>(a) * n + h] = cum[base + static_cast<size_t>(a) * n + h] / s;
          } else {
            for (int a = 0; a < na; ++a) avg[base + static_cast<size_t>(a) * n + h] = inv_a;
          }
        }
      }
    }
    return avg;
  };

  auto nlhe_disj = [](const uint32_t* packed, int n, const float* opp, float* out) {
    double r0 = 0.0;
    double r1[49]{};
    for (int s = 0; s < n; ++s) {
      double w = opp[s];
      if (w == 0.0) continue;
      uint32_t p = packed[s];
      r0 += w; r1[p & 0xFF] += w; r1[(p >> 8) & 0xFF] += w;
    }
    for (int s = 0; s < n; ++s) {
      uint32_t p = packed[s];
      out[s] = static_cast<float>(r0 - r1[p & 0xFF] - r1[(p >> 8) & 0xFF] + opp[s]);
    }
  };

  std::vector<std::vector<float>> t_avgs(im.groups.size());
  std::vector<std::vector<std::vector<float>>> r_avgs(im.groups.size());
  for (size_t fi = 0; fi < im.groups.size(); ++fi) {
    t_avgs[fi] = normalize_cum(im.groups[fi].turn_tree, kNT, nt_s, im.groups[fi].d_t_cum);
    r_avgs[fi].resize(im.groups[fi].rivers.size());
    for (size_t ti = 0; ti < im.groups[fi].rivers.size(); ++ti) {
      r_avgs[fi][ti] = normalize_cum(im.groups[fi].rivers[ti].river_tree, kNR,
                                     nr_s, im.groups[fi].rivers[ti].d_r_cum);
    }
  }

  std::vector<float> tmp_r_disj(nr_s);
  std::function<void(const Impl::TurnRiverGroup::RivLeaf&, int, int32_t, int, const float*, const float*, float*)>
      br_riv = [&](const Impl::TurnRiverGroup::RivLeaf& rl, int gid, int32_t nid, int br_p,
                   const float* r_avg, const float* opp, float* out_ev) {
        const TreeNode& node = rl.river_tree.nodes[nid];
        const auto& rh = im.layout_cache ? im.layout_cache->h_riv_hands[gid] : im.h_riv_hands[gid];
        const int rn = rh.num_combos;
        if (node.type == NodeType::Fold) {
          disjoint_reach_cpu(rh, {opp, static_cast<size_t>(rn)}, {tmp_r_disj.data(), static_cast<size_t>(rn)});
          float pay = (node.player == br_p) ? (P0 + rl.cum_invested + node.invested[1 - br_p])
                                            : (-(rl.cum_invested + node.invested[br_p]));
          for (int h = 0; h < rn; ++h) out_ev[h] = pay * tmp_r_disj[h];
          return;
        }
        if (node.type == NodeType::Showdown) {
          showdown_cpu(rh, {opp, static_cast<size_t>(rn)}, {out_ev, static_cast<size_t>(rn)},
                       {tmp_r_disj.data(), static_cast<size_t>(rn)});
          float hn = 0.5f * (P0 - node.rake);
          float ht = hn + rl.cum_invested + node.invested[0];
          for (int h = 0; h < rn; ++h) out_ev[h] = hn * tmp_r_disj[h] + ht * out_ev[h];
          return;
        }
        int na = node.num_actions;
        std::vector<float> cev(rn);
        if (node.player == br_p) {
          for (int a = 0; a < na; ++a) {
            br_riv(rl, gid, rl.river_tree.actions[node.action_offset + a].child, br_p, r_avg, opp, cev.data());
            if (a == 0) std::memcpy(out_ev, cev.data(), rn * 4);
            else for (int h = 0; h < rn; ++h) if (cev[h] > out_ev[h]) out_ev[h] = cev[h];
          }
        } else {
          std::memset(out_ev, 0, rn * 4);
          std::vector<float> copp(rn);
          size_t base = static_cast<size_t>(rl.river_tree.node_edge_offset[node.action_node_id]) * nr_s;
          for (int a = 0; a < na; ++a) {
            const float* sa = r_avg + base + static_cast<size_t>(a) * nr_s;
            for (int h = 0; h < rn; ++h) copp[h] = opp[h] * sa[h];
            br_riv(rl, gid, rl.river_tree.actions[node.action_offset + a].child, br_p, r_avg, copp.data(), cev.data());
            for (int h = 0; h < rn; ++h) out_ev[h] += cev[h];
          }
        }
      };

  std::vector<float> tmp_t_disj(nt_s);
  std::function<void(size_t, int, int32_t, int, const float*, float*)> br_turn =
      [&](size_t fi, int ct, int32_t nid, int br_p, const float* opp, float* out_ev) {
        const auto& g = im.groups[fi];
        const TreeNode& node = g.turn_tree.nodes[nid];
        const int tn = im.h_turn_active_n[ct];
        if (node.type == NodeType::Fold) {
          nlhe_disj(im.h_turn_packed.data() + static_cast<size_t>(ct) * nt_s, tn, opp, tmp_t_disj.data());
          float pay = (node.player == br_p) ? (P0 + g.flop_invested + node.invested[1 - br_p])
                                            : (-(g.flop_invested + node.invested[br_p]));
          for (int h = 0; h < tn; ++h) out_ev[h] = pay * tmp_t_disj[h];
          return;
        }
        if (node.type == NodeType::Showdown) {
          int ti = node.showdown_id;
          const auto& rl = g.rivers[ti];
          std::memset(out_ev, 0, tn * 4);
          std::vector<float> ropp(nr_s, 0.0f), rev(nr_s, 0.0f);
          for (int r = 0; r < kTurnRemaining; ++r) {
            int gid = ct * kTurnRemaining + r;
            int rn = im.h_riv_active_n[gid];
            const int32_t* r2t = im.h_riv_to_turn.data() + static_cast<size_t>(gid) * nr_s;
            for (int s = 0; s < rn; ++s) ropp[s] = opp[r2t[s]];
            const float* r_avg = r_avgs[fi][ti].empty()
                                     ? nullptr
                                     : (r_avgs[fi][ti].data() +
                                        static_cast<size_t>(gid) * rl.river_tree.total_action_edges * nr_s);
            br_riv(rl, gid, 0, br_p, r_avg, ropp.data(), rev.data());
            for (int s = 0; s < rn; ++s) out_ev[r2t[s]] += (1.0f / 44.0f) * rev[s];
          }
          return;
        }
        int na = node.num_actions;
        std::vector<float> cev(tn);
        if (node.player == br_p) {
          for (int a = 0; a < na; ++a) {
            br_turn(fi, ct, g.turn_tree.actions[node.action_offset + a].child, br_p, opp, cev.data());
            if (a == 0) std::memcpy(out_ev, cev.data(), tn * 4);
            else for (int h = 0; h < tn; ++h) if (cev[h] > out_ev[h]) out_ev[h] = cev[h];
          }
        } else {
          std::memset(out_ev, 0, tn * 4);
          std::vector<float> copp(tn);
          size_t base = (static_cast<size_t>(ct) * g.turn_tree.total_action_edges +
                         g.turn_tree.node_edge_offset[node.action_node_id]) * nt_s;
          for (int a = 0; a < na; ++a) {
            const float* sa = t_avgs[fi].data() + base + static_cast<size_t>(a) * nt_s;
            for (int h = 0; h < tn; ++h) copp[h] = opp[h] * sa[h];
            br_turn(fi, ct, g.turn_tree.actions[node.action_offset + a].child, br_p, copp.data(), cev.data());
            for (int h = 0; h < tn; ++h) out_ev[h] += cev[h];
          }
        }
      };

  std::vector<float> tmp_f_disj(nf_c);
  std::function<void(int32_t, int, const float*, float*)> br_flop =
      [&](int32_t nid, int br_p, const float* opp, float* out_ev) {
        const TreeNode& node = im.flop_tree.nodes[nid];
        if (node.type == NodeType::Fold) {
          nlhe_disj(im.h_flop_packed.data(), nf_c, opp, tmp_f_disj.data());
          float pay = (node.player == br_p) ? (P0 + node.invested[1 - br_p]) : (-node.invested[br_p]);
          for (int h = 0; h < nf_c; ++h) out_ev[h] = pay * tmp_f_disj[h];
          return;
        }
        if (node.type == NodeType::Showdown) {
          size_t fi = node.showdown_id;
          std::memset(out_ev, 0, nf_c * 4);
          std::vector<float> topp(nt_s, 0.0f), tev(nt_s, 0.0f);
          for (int t_full = 0; t_full < kFlopRemaining; ++t_full) {
            int ct = im.h_full_to_canon[t_full];
            int tn = im.h_turn_active_n[ct];
            const int32_t* scat = im.h_full_scatter_f_idx.data() + static_cast<size_t>(t_full) * nt_s;
            for (int s = 0; s < tn; ++s) topp[s] = opp[scat[s]];
            br_turn(fi, ct, 0, br_p, topp.data(), tev.data());
            for (int s = 0; s < tn; ++s) out_ev[scat[s]] += (1.0f / 45.0f) * tev[s];
          }
          return;
        }
        int na = node.num_actions;
        std::vector<float> cev(nf_c);
        if (node.player == br_p) {
          for (int a = 0; a < na; ++a) {
            br_flop(im.flop_tree.actions[node.action_offset + a].child, br_p, opp, cev.data());
            if (a == 0) std::memcpy(out_ev, cev.data(), nf_c * 4);
            else for (int h = 0; h < nf_c; ++h) if (cev[h] > out_ev[h]) out_ev[h] = cev[h];
          }
        } else {
          std::memset(out_ev, 0, nf_c * 4);
          std::vector<float> copp(nf_c);
          size_t base = static_cast<size_t>(im.flop_tree.node_edge_offset[node.action_node_id]) * nf_c;
          for (int a = 0; a < na; ++a) {
            const float* sa = flop_avg.data() + base + static_cast<size_t>(a) * nf_c;
            for (int h = 0; h < nf_c; ++h) copp[h] = opp[h] * sa[h];
            br_flop(im.flop_tree.actions[node.action_offset + a].child, br_p, copp.data(), cev.data());
            for (int h = 0; h < nf_c; ++h) out_ev[h] += cev[h];
          }
        }
      };

  nlhe_disj(im.h_flop_packed.data(), nf_c, im.host_init[1].data(), tmp_f_disj.data());
  double z = 0.0;
  for (int h = 0; h < nf_c; ++h) z += double(im.host_init[0][h]) * double(tmp_f_disj[h]);

  std::vector<float> oop_ev(nf_c), ip_ev(nf_c);
  br_flop(0, 0, im.host_init[1].data(), oop_ev.data());
  br_flop(0, 1, im.host_init[0].data(), ip_ev.data());

  double ot = 0.0, it = 0.0;
  for (int h = 0; h < nf_c; ++h) {
    ot += double(im.host_init[0][h]) * double(oop_ev[h]);
    it += double(im.host_init[1][h]) * double(ip_ev[h]);
  }
  ExploitabilityResult res{};
  res.oop_br_ev = ot / z;
  res.ip_br_ev = it / z;
  res.exploitability = 0.5 * (res.oop_br_ev + res.ip_br_ev - double(P0));
  res.exploitability_pct = 100.0 * res.exploitability / double(P0);
  return res;
}

std::vector<float> CudaNlheFlopSolver::compute_flop_action_evs() const {
  const auto& im = *impl_;
  const int kNT = im.num_canon_turns;
  const int kNR = kNT * kTurnRemaining;
  const int nf_c = im.n_flop;
  const int nt_s = im.n_turn_stride;
  const int nr_s = im.n_riv_stride;
  const float P0 = im.cfg.flop_cfg.initial_pot;
  auto flop_avg = get_flop_average_strategy();
  std::vector<float> action_evs(static_cast<size_t>(im.flop_tree.total_action_edges) * nf_c, 0.0f);

  auto normalize_cum = [](const GameTree& tr, int B, int n, const float* d_cum) {
    if (tr.total_action_edges == 0) return std::vector<float>{};
    size_t tot = static_cast<size_t>(B) * tr.total_action_edges * n;
    std::vector<float> cum(tot), avg(tot, 0.0f);
    cuda_check(cudaMemcpy(cum.data(), d_cum, tot * 4, cudaMemcpyDefault), "dl ev cum");
    for (int b = 0; b < B; ++b) {
      size_t boff = static_cast<size_t>(b) * tr.total_action_edges * n;
      for (size_t aid = 0; aid < tr.action_nodes.size(); ++aid) {
        int na = tr.nodes[tr.action_nodes[aid]].num_actions;
        size_t base = boff + static_cast<size_t>(tr.node_edge_offset[aid]) * n;
        float inv_a = 1.0f / static_cast<float>(na);
        for (int h = 0; h < n; ++h) {
          float s = 0.0f;
          for (int a = 0; a < na; ++a) s += cum[base + static_cast<size_t>(a) * n + h];
          if (s > 1e-20f) {
            for (int a = 0; a < na; ++a) avg[base + static_cast<size_t>(a) * n + h] = cum[base + static_cast<size_t>(a) * n + h] / s;
          } else {
            for (int a = 0; a < na; ++a) avg[base + static_cast<size_t>(a) * n + h] = inv_a;
          }
        }
      }
    }
    return avg;
  };

  auto nlhe_disj = [](const uint32_t* packed, int n, const float* opp, float* out) {
    double r0 = 0.0;
    double r1[49]{};
    for (int s = 0; s < n; ++s) {
      double w = opp[s];
      if (w == 0.0) continue;
      uint32_t p = packed[s];
      r0 += w; r1[p & 0xFF] += w; r1[(p >> 8) & 0xFF] += w;
    }
    for (int s = 0; s < n; ++s) {
      uint32_t p = packed[s];
      out[s] = static_cast<float>(r0 - r1[p & 0xFF] - r1[(p >> 8) & 0xFF] + opp[s]);
    }
  };

  std::vector<std::vector<float>> t_avgs(im.groups.size());
  std::vector<std::vector<std::vector<float>>> r_avgs(im.groups.size());
  for (size_t fi = 0; fi < im.groups.size(); ++fi) {
    t_avgs[fi] = normalize_cum(im.groups[fi].turn_tree, kNT, nt_s, im.groups[fi].d_t_cum);
    r_avgs[fi].resize(im.groups[fi].rivers.size());
    for (size_t ti = 0; ti < im.groups[fi].rivers.size(); ++ti) {
      r_avgs[fi][ti] = normalize_cum(im.groups[fi].rivers[ti].river_tree, kNR,
                                     nr_s, im.groups[fi].rivers[ti].d_r_cum);
    }
  }

  std::vector<float> tmp_r_disj(nr_s);
  std::function<void(const Impl::TurnRiverGroup::RivLeaf&, int, int32_t, int, const float*, const float*, float*)>
      ev_riv = [&](const Impl::TurnRiverGroup::RivLeaf& rl, int gid, int32_t nid, int hero_p,
                   const float* r_avg, const float* opp, float* out_ev) {
        const TreeNode& node = rl.river_tree.nodes[nid];
        const auto& rh = im.layout_cache ? im.layout_cache->h_riv_hands[gid] : im.h_riv_hands[gid];
        const int rn = rh.num_combos;
        if (node.type == NodeType::Fold) {
          disjoint_reach_cpu(rh, {opp, static_cast<size_t>(rn)}, {tmp_r_disj.data(), static_cast<size_t>(rn)});
          float pay = (node.player == hero_p) ? (P0 + rl.cum_invested + node.invested[1 - hero_p])
                                              : (-(rl.cum_invested + node.invested[hero_p]));
          for (int h = 0; h < rn; ++h) out_ev[h] = pay * tmp_r_disj[h];
          return;
        }
        if (node.type == NodeType::Showdown) {
          showdown_cpu(rh, {opp, static_cast<size_t>(rn)}, {out_ev, static_cast<size_t>(rn)},
                       {tmp_r_disj.data(), static_cast<size_t>(rn)});
          float hn = 0.5f * (P0 - node.rake);
          float ht = hn + rl.cum_invested + node.invested[0];
          for (int h = 0; h < rn; ++h) out_ev[h] = hn * tmp_r_disj[h] + ht * out_ev[h];
          return;
        }
        int na = node.num_actions;
        std::vector<float> cev(rn);
        std::memset(out_ev, 0, rn * 4);
        size_t base = static_cast<size_t>(rl.river_tree.node_edge_offset[node.action_node_id]) * nr_s;
        if (node.player == hero_p) {
          for (int a = 0; a < na; ++a) {
            const float* sa = r_avg + base + static_cast<size_t>(a) * nr_s;
            ev_riv(rl, gid, rl.river_tree.actions[node.action_offset + a].child, hero_p, r_avg, opp, cev.data());
            for (int h = 0; h < rn; ++h) out_ev[h] += sa[h] * cev[h];
          }
        } else {
          std::vector<float> copp(rn);
          for (int a = 0; a < na; ++a) {
            const float* sa = r_avg + base + static_cast<size_t>(a) * nr_s;
            for (int h = 0; h < rn; ++h) copp[h] = opp[h] * sa[h];
            ev_riv(rl, gid, rl.river_tree.actions[node.action_offset + a].child, hero_p, r_avg, copp.data(), cev.data());
            for (int h = 0; h < rn; ++h) out_ev[h] += cev[h];
          }
        }
      };

  std::vector<float> tmp_t_disj(nt_s);
  std::function<void(size_t, int, int32_t, int, const float*, float*)> ev_turn =
      [&](size_t fi, int ct, int32_t nid, int hero_p, const float* opp, float* out_ev) {
        const auto& g = im.groups[fi];
        const TreeNode& node = g.turn_tree.nodes[nid];
        const int tn = im.h_turn_active_n[ct];
        if (node.type == NodeType::Fold) {
          nlhe_disj(im.h_turn_packed.data() + static_cast<size_t>(ct) * nt_s, tn, opp, tmp_t_disj.data());
          float pay = (node.player == hero_p) ? (P0 + g.flop_invested + node.invested[1 - hero_p])
                                              : (-(g.flop_invested + node.invested[hero_p]));
          for (int h = 0; h < tn; ++h) out_ev[h] = pay * tmp_t_disj[h];
          return;
        }
        if (node.type == NodeType::Showdown) {
          int ti = node.showdown_id;
          const auto& rl = g.rivers[ti];
          std::memset(out_ev, 0, tn * 4);
          std::vector<float> ropp(nr_s, 0.0f), rev(nr_s, 0.0f);
          for (int r = 0; r < kTurnRemaining; ++r) {
            int gid = ct * kTurnRemaining + r;
            int rn = im.h_riv_active_n[gid];
            const int32_t* r2t = im.h_riv_to_turn.data() + static_cast<size_t>(gid) * nr_s;
            for (int s = 0; s < rn; ++s) ropp[s] = opp[r2t[s]];
            const float* r_avg = r_avgs[fi][ti].empty()
                                     ? nullptr
                                     : (r_avgs[fi][ti].data() +
                                        static_cast<size_t>(gid) * rl.river_tree.total_action_edges * nr_s);
            ev_riv(rl, gid, 0, hero_p, r_avg, ropp.data(), rev.data());
            for (int s = 0; s < rn; ++s) out_ev[r2t[s]] += (1.0f / 44.0f) * rev[s];
          }
          return;
        }
        int na = node.num_actions;
        std::vector<float> cev(tn);
        std::memset(out_ev, 0, tn * 4);
        size_t base = (static_cast<size_t>(ct) * g.turn_tree.total_action_edges +
                       g.turn_tree.node_edge_offset[node.action_node_id]) * nt_s;
        if (node.player == hero_p) {
          for (int a = 0; a < na; ++a) {
            const float* sa = t_avgs[fi].data() + base + static_cast<size_t>(a) * nt_s;
            ev_turn(fi, ct, g.turn_tree.actions[node.action_offset + a].child, hero_p, opp, cev.data());
            for (int h = 0; h < tn; ++h) out_ev[h] += sa[h] * cev[h];
          }
        } else {
          std::vector<float> copp(tn);
          for (int a = 0; a < na; ++a) {
            const float* sa = t_avgs[fi].data() + base + static_cast<size_t>(a) * nt_s;
            for (int h = 0; h < tn; ++h) copp[h] = opp[h] * sa[h];
            ev_turn(fi, ct, g.turn_tree.actions[node.action_offset + a].child, hero_p, copp.data(), cev.data());
            for (int h = 0; h < tn; ++h) out_ev[h] += cev[h];
          }
        }
      };

  std::vector<float> tmp_f_disj(nf_c);
  std::function<void(int32_t, int, const float*, float*)> ev_flop =
      [&](int32_t nid, int hero_p, const float* opp, float* out_ev) {
        const TreeNode& node = im.flop_tree.nodes[nid];
        if (node.type == NodeType::Fold) {
          nlhe_disj(im.h_flop_packed.data(), nf_c, opp, tmp_f_disj.data());
          float pay = (node.player == hero_p) ? (P0 + node.invested[1 - hero_p]) : (-node.invested[hero_p]);
          for (int h = 0; h < nf_c; ++h) out_ev[h] = pay * tmp_f_disj[h];
          return;
        }
        if (node.type == NodeType::Showdown) {
          size_t fi = node.showdown_id;
          std::memset(out_ev, 0, nf_c * 4);
          std::vector<float> topp(nt_s, 0.0f), tev(nt_s, 0.0f);
          for (int t_full = 0; t_full < kFlopRemaining; ++t_full) {
            int ct = im.h_full_to_canon[t_full];
            int tn = im.h_turn_active_n[ct];
            const int32_t* scat = im.h_full_scatter_f_idx.data() + static_cast<size_t>(t_full) * nt_s;
            for (int s = 0; s < tn; ++s) topp[s] = opp[scat[s]];
            ev_turn(fi, ct, 0, hero_p, topp.data(), tev.data());
            for (int s = 0; s < tn; ++s) out_ev[scat[s]] += (1.0f / 45.0f) * tev[s];
          }
          return;
        }
        int na = node.num_actions;
        std::vector<float> cev(nf_c);
        std::memset(out_ev, 0, nf_c * 4);
        size_t base = static_cast<size_t>(im.flop_tree.node_edge_offset[node.action_node_id]) * nf_c;
        if (node.player == hero_p) {
          std::vector<float> node_disj(nf_c);
          nlhe_disj(im.h_flop_packed.data(), nf_c, opp, node_disj.data());
          const float inv_p = node.invested[hero_p];
          for (int a = 0; a < na; ++a) {
            const float* sa = flop_avg.data() + base + static_cast<size_t>(a) * nf_c;
            ev_flop(im.flop_tree.actions[node.action_offset + a].child, hero_p, opp, cev.data());
            float* dst = action_evs.data() + base + static_cast<size_t>(a) * nf_c;
            for (int h = 0; h < nf_c; ++h) {
              out_ev[h] += sa[h] * cev[h];
              dst[h] = (node_disj[h] > 1e-12f) ? (cev[h] / node_disj[h] + inv_p) : 0.0f;
            }
          }
        } else {
          std::vector<float> copp(nf_c);
          for (int a = 0; a < na; ++a) {
            const float* sa = flop_avg.data() + base + static_cast<size_t>(a) * nf_c;
            for (int h = 0; h < nf_c; ++h) copp[h] = opp[h] * sa[h];
            ev_flop(im.flop_tree.actions[node.action_offset + a].child, hero_p, copp.data(), cev.data());
            for (int h = 0; h < nf_c; ++h) out_ev[h] += cev[h];
          }
        }
      };

  std::vector<float> oop_ev(nf_c), ip_ev(nf_c);
  ev_flop(0, 0, im.host_init[1].data(), oop_ev.data());
  ev_flop(0, 1, im.host_init[0].data(), ip_ev.data());
  return action_evs;
}

int CudaNlheFlopSolver::num_active_flop_combos() const noexcept { return impl_->n_flop; }
int CudaNlheFlopSolver::num_canonical_turns() const noexcept { return impl_->num_canon_turns; }
int CudaNlheFlopSolver::iteration() const noexcept { return impl_->iter; }
size_t CudaNlheFlopSolver::vram_bytes() const noexcept { return impl_->total_vram; }

// ============================================================================
// CudaPlo4FlopSolver (Depth-Limited 211,876-combo PLO4 Flop + CFV-Net + Exact Turn Drill-Down)
// ============================================================================

CfvNetWeights CfvNetWeights::create_calibrated_default() {
  CfvNetWeights w;
  w.in_dim = 4;
  w.hidden_dim = 16;
  w.w1.assign(w.hidden_dim * w.in_dim, 0.0f);
  w.b1.assign(w.hidden_dim, 0.0f);
  w.w2.assign(w.hidden_dim, 0.0f);
  w.b2 = 0.0f;
  return w;
}

struct CudaPlo4FlopSolver::Impl {
  BetTreeConfig cfg;
  std::array<Card, 3> board{};
  std::array<int8_t, kDeckSize> card_to_floc{};
  std::array<Card, kFlopRemaining> floc_to_card{};

  GameTree flop_tree;
  int num_ranks = 0;
  int iter = 0;
  size_t total_vram = 0;
  size_t total_ram = 0;
  std::unordered_set<void*> host_allocs;

  std::vector<float> host_init[2];
  std::vector<int32_t> sorted_to_colex;  // Maps sorted flop idx -> colex4 flop idx
  std::vector<uint32_t> sorted_packed;

  uint32_t* d_packed = nullptr;
  int32_t* d_rank_offsets = nullptr;
  float* d_strength = nullptr;
  float* d_init[2] = {nullptr, nullptr};

  __nv_bfloat16* d_reg = nullptr;
  __nv_bfloat16* d_lir = nullptr;
  __nv_bfloat16* d_cur = nullptr;
  float* d_cum = nullptr;
  float* d_rh = nullptr;
  float* d_ro = nullptr;
  float* d_cfv = nullptr;

  int32_t* d_children = nullptr;
  int32_t* d_leaf_ids = nullptr;
  float* d_leaf_hn = nullptr;
  float* d_leaf_ht = nullptr;
  float* d_leaf_spr = nullptr;
  int32_t* d_fold_ids = nullptr;
  float* d_fold_pay[2] = {nullptr, nullptr};

  // CFV-Net weights in VRAM.
  int hidden_dim = 0;
  float b2 = 0.0f;
  float* d_w1 = nullptr;
  float* d_b1 = nullptr;
  float* d_w2 = nullptr;

  template <typename T>
  void alloc(T*& p, size_t cnt, const char* name) {
    size_t bytes = cnt * sizeof(T);
    cuda_check(cudaMalloc(&p, bytes), name);
    total_vram += bytes;
  }

  ~Impl() {
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(d_packed); f(d_rank_offsets); f(d_strength);
    f(d_init[0]); f(d_init[1]);
    f(d_reg); f(d_lir); f(d_cur); f(d_cum);
    f(d_rh); f(d_ro); f(d_cfv);
    f(d_children); f(d_leaf_ids); f(d_leaf_hn); f(d_leaf_ht); f(d_leaf_spr);
    f(d_fold_ids); f(d_fold_pay[0]); f(d_fold_pay[1]);
    f(d_w1); f(d_b1); f(d_w2);
  }
};

CudaPlo4FlopSolver::CudaPlo4FlopSolver(const BetTreeConfig& flop_cfg,
                                       const std::array<Card, 3>& flop_board,
                                       std::span<const float> oop_flop_init,
                                       std::span<const float> ip_flop_init,
                                       const CfvNetWeights& cfv_weights)
    : impl_(std::make_unique<Impl>()) {
  auto& im = *impl_;
  im.cfg = flop_cfg;
  im.board = flop_board;
  im.card_to_floc.fill(-1);
  im.flop_tree = GameTree::build_river(flop_cfg);

  CardMask fmask = 0;
  for (Card c : flop_board) fmask |= card_bit(c);
  int loc = 0;
  for (Card c = 0; c < kDeckSize; ++c) {
    if (!(fmask & card_bit(c))) {
      im.card_to_floc[c] = static_cast<int8_t>(loc);
      im.floc_to_card[loc] = c;
      ++loc;
    }
  }

  // Evaluate exact 5-card made strength on the 3-card flop for all 1,176 hole pairs in microseconds!
  std::array<uint32_t, kNumNlheFlopCombos> pair_score{};
  int pidx = 0;
  for (int c1 = 1; c1 < kFlopRemaining; ++c1) {
    for (int c0 = 0; c0 < c1; ++c0) {
      pair_score[pidx++] = eval_5cards(im.floc_to_card[c0], im.floc_to_card[c1],
                                       flop_board[0], flop_board[1], flop_board[2]);
    }
  }

  std::vector<uint32_t> raw_scores(kNumPlo4FlopCombos);
  std::vector<uint32_t> raw_packed(kNumPlo4FlopCombos);
  int32_t idx = 0;
  for (int c3 = 3; c3 < kFlopRemaining; ++c3) {
    int b3 = kComb.ncr[c3][2];
    uint32_t p3 = static_cast<uint32_t>(c3) << 24;
    for (int c2 = 2; c2 < c3; ++c2) {
      int b2 = kComb.ncr[c2][2];
      uint32_t s23 = pair_score[c2 + b3];
      uint32_t p23 = p3 | (static_cast<uint32_t>(c2) << 16);
      for (int c1 = 1; c1 < c2; ++c1) {
        int b1 = kComb.ncr[c1][2];
        uint32_t s123 = std::max({s23, pair_score[c1 + b2], pair_score[c1 + b3]});
        uint32_t p123 = p23 | (static_cast<uint32_t>(c1) << 8);
        for (int c0 = 0; c0 < c1; ++c0) {
          raw_scores[idx] = std::max({s123, pair_score[c0 + b1], pair_score[c0 + b2], pair_score[c0 + b3]});
          raw_packed[idx] = p123 | static_cast<uint32_t>(c0);
          ++idx;
        }
      }
    }
  }

  // Compress into dense flop strength ranks for O(N) inclusion-exclusion leaf evaluation.
  std::vector<uint32_t> uniq = raw_scores;
  std::sort(uniq.begin(), uniq.end());
  uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
  im.num_ranks = static_cast<int>(uniq.size());

  std::vector<uint16_t> dr(kNumPlo4FlopCombos);
  std::vector<int32_t> ro(im.num_ranks + 1, 0);
  for (int i = 0; i < kNumPlo4FlopCombos; ++i) {
    uint16_t r = static_cast<uint16_t>(std::lower_bound(uniq.begin(), uniq.end(), raw_scores[i]) - uniq.begin());
    dr[i] = r;
    ++ro[r + 1];
  }
  for (int r = 0; r < im.num_ranks; ++r) ro[r + 1] += ro[r];

  std::vector<int32_t> wp = ro;
  im.sorted_packed.resize(kNumPlo4FlopCombos);
  im.sorted_to_colex.resize(kNumPlo4FlopCombos);
  std::vector<float> h_strength(kNumPlo4FlopCombos);
  im.host_init[0].resize(kNumPlo4FlopCombos);
  im.host_init[1].resize(kNumPlo4FlopCombos);

  const float inv_r = 1.0f / std::max(1, im.num_ranks - 1);
  for (int i = 0; i < kNumPlo4FlopCombos; ++i) {
    int32_t dst = wp[dr[i]]++;
    im.sorted_packed[dst] = raw_packed[i];
    im.sorted_to_colex[dst] = i;
    h_strength[dst] = static_cast<float>(dr[i]) * inv_r;
    im.host_init[0][dst] = oop_flop_init[i];
    im.host_init[1][dst] = ip_flop_init[i];
  }

  // Upload to GPU.
  im.alloc(im.d_packed, kNumPlo4FlopCombos, "pf_packed");
  im.alloc(im.d_rank_offsets, ro.size(), "pf_ro");
  im.alloc(im.d_strength, kNumPlo4FlopCombos, "pf_str");
  cuda_check(cudaMemcpy(im.d_packed, im.sorted_packed.data(), kNumPlo4FlopCombos * 4, cudaMemcpyHostToDevice), "cpy pfp");
  cuda_check(cudaMemcpy(im.d_rank_offsets, ro.data(), ro.size() * 4, cudaMemcpyHostToDevice), "cpy pfro");
  cuda_check(cudaMemcpy(im.d_strength, h_strength.data(), kNumPlo4FlopCombos * 4, cudaMemcpyHostToDevice), "cpy pfstr");

  for (int p = 0; p < 2; ++p) {
    im.alloc(im.d_init[p], kNumPlo4FlopCombos, "pf_init");
    cuda_check(cudaMemcpy(im.d_init[p], im.host_init[p].data(), kNumPlo4FlopCombos * 4, cudaMemcpyHostToDevice), "cpy pfi");
  }

  size_t e_elems = static_cast<size_t>(im.flop_tree.total_action_edges) * kNumPlo4FlopCombos;
  size_t n_elems = static_cast<size_t>(im.flop_tree.nodes.size()) * kNumPlo4FlopCombos;
  im.alloc(im.d_reg, e_elems, "pf_reg");
  im.alloc(im.d_lir, e_elems, "pf_lir");
  im.alloc(im.d_cur, e_elems, "pf_cur");
  im.alloc(im.d_cum, e_elems, "pf_cum");
  cuda_check(cudaMemset(im.d_reg, 0, e_elems * 2), "zpf_reg");
  cuda_check(cudaMemset(im.d_lir, 0, e_elems * 2), "zpf_lir");
  cuda_check(cudaMemset(im.d_cum, 0, e_elems * 4), "zpf_cum");
  im.alloc(im.d_rh, n_elems, "pf_rh");
  im.alloc(im.d_ro, n_elems, "pf_ro");
  im.alloc(im.d_cfv, n_elems, "pf_cfv");

  std::vector<int32_t> ch(im.flop_tree.total_action_edges);
  for (size_t aid = 0; aid < im.flop_tree.action_nodes.size(); ++aid) {
    const TreeNode& node = im.flop_tree.nodes[im.flop_tree.action_nodes[aid]];
    for (int a = 0; a < node.num_actions; ++a)
      ch[im.flop_tree.node_edge_offset[aid] + a] = im.flop_tree.actions[node.action_offset + a].child;
  }
  im.alloc(im.d_children, ch.size(), "pf_ch");
  cuda_check(cudaMemcpy(im.d_children, ch.data(), ch.size() * 4, cudaMemcpyHostToDevice), "cpy pfch");

  int nleaf = static_cast<int>(im.flop_tree.showdown_nodes.size());
  if (nleaf > 0) {
    std::vector<float> hn(nleaf), ht(nleaf), spr(nleaf);
    for (int i = 0; i < nleaf; ++i) {
      const TreeNode& sn = im.flop_tree.nodes[im.flop_tree.showdown_nodes[i]];
      hn[i] = 0.5f * (flop_cfg.initial_pot - sn.rake);
      ht[i] = hn[i] + sn.invested[0];
      spr[i] = std::max(0.0f, flop_cfg.effective_stack - sn.invested[0]) / std::max(1.0f, sn.pot);
    }
    im.alloc(im.d_leaf_ids, nleaf, "pf_lids");
    im.alloc(im.d_leaf_hn, nleaf, "pf_lhn");
    im.alloc(im.d_leaf_ht, nleaf, "pf_lht");
    im.alloc(im.d_leaf_spr, nleaf, "pf_lspr");
    cuda_check(cudaMemcpy(im.d_leaf_ids, im.flop_tree.showdown_nodes.data(), nleaf * 4, cudaMemcpyHostToDevice), "cpy l");
    cuda_check(cudaMemcpy(im.d_leaf_hn, hn.data(), nleaf * 4, cudaMemcpyHostToDevice), "cpy lhn");
    cuda_check(cudaMemcpy(im.d_leaf_ht, ht.data(), nleaf * 4, cudaMemcpyHostToDevice), "cpy lht");
    cuda_check(cudaMemcpy(im.d_leaf_spr, spr.data(), nleaf * 4, cudaMemcpyHostToDevice), "cpy lspr");
  }

  int nf = static_cast<int>(im.flop_tree.fold_nodes.size());
  if (nf > 0) {
    im.alloc(im.d_fold_ids, nf, "pf_fids");
    cuda_check(cudaMemcpy(im.d_fold_ids, im.flop_tree.fold_nodes.data(), nf * 4, cudaMemcpyHostToDevice), "cpy pff");
    for (int tr = 0; tr < 2; ++tr) {
      std::vector<float> pay(nf);
      for (int i = 0; i < nf; ++i) {
        const TreeNode& fn = im.flop_tree.nodes[im.flop_tree.fold_nodes[i]];
        pay[i] = (fn.player == tr) ? (flop_cfg.initial_pot + fn.invested[1 - tr]) : (-fn.invested[tr]);
      }
      im.alloc(im.d_fold_pay[tr], nf, "pf_fpay");
      cuda_check(cudaMemcpy(im.d_fold_pay[tr], pay.data(), nf * 4, cudaMemcpyHostToDevice), "cpy pffp");
    }
  }

  // Upload CFV-Net weights.
  im.hidden_dim = cfv_weights.hidden_dim;
  im.b2 = cfv_weights.b2;
  if (im.hidden_dim > 0) {
    im.alloc(im.d_w1, cfv_weights.w1.size(), "cfv_w1");
    im.alloc(im.d_b1, cfv_weights.b1.size(), "cfv_b1");
    im.alloc(im.d_w2, cfv_weights.w2.size(), "cfv_w2");
    cuda_check(cudaMemcpy(im.d_w1, cfv_weights.w1.data(), cfv_weights.w1.size() * 4, cudaMemcpyHostToDevice), "cpy w1");
    cuda_check(cudaMemcpy(im.d_b1, cfv_weights.b1.data(), cfv_weights.b1.size() * 4, cudaMemcpyHostToDevice), "cpy b1");
    cuda_check(cudaMemcpy(im.d_w2, cfv_weights.w2.data(), cfv_weights.w2.size() * 4, cudaMemcpyHostToDevice), "cpy w2");
  }

  constexpr int smem_bytes = kPlo4FlopSmemFloats * sizeof(float);
  cuda_check(cudaFuncSetAttribute(flop_fold_plo4_kernel,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes), "smem pff");
  cuda_check(cudaFuncSetAttribute(flop_leaf_cfvnet_plo4_kernel,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes), "smem pfl");
}

CudaPlo4FlopSolver::~CudaPlo4FlopSolver() = default;

void CudaPlo4FlopSolver::step(int num_iterations) {
  auto& im = *impl_;
  constexpr int kN = kNumPlo4FlopCombos;
  constexpr int kGrid = (kN + 255) / 256;
  constexpr size_t kSmem = kPlo4FlopSmemFloats * sizeof(float);
  const int nleaf = static_cast<int>(im.flop_tree.showdown_nodes.size());
  const int nf = static_cast<int>(im.flop_tree.fold_nodes.size());

  for (int it = 0; it < num_iterations; ++it) {
    ++im.iter;
    const float w_t = static_cast<float>(im.iter) * static_cast<float>(im.iter);

    for (int tr = 0; tr < 2; ++tr) {
      cudaMemcpy(im.d_rh, im.d_init[tr], kN * 4, cudaMemcpyDeviceToDevice);
      cudaMemcpy(im.d_ro, im.d_init[1 - tr], kN * 4, cudaMemcpyDeviceToDevice);

      for (size_t aid = 0; aid < im.flop_tree.action_nodes.size(); ++aid) {
        int32_t nid = im.flop_tree.action_nodes[aid];
        const TreeNode& node = im.flop_tree.nodes[nid];
        int32_t off = im.flop_tree.node_edge_offset[aid];
        flop_forward_bf16_kernel<<<dim3(kGrid, 1), 256>>>(
            kN, node.num_actions, static_cast<int>(im.flop_tree.nodes.size()),
            im.flop_tree.total_action_edges, nid, off, (node.player == tr) ? 1 : 0, w_t,
            im.d_reg, im.d_lir, im.d_cum, im.d_cur, im.d_children + off, im.d_rh, im.d_ro);
      }

      if (nleaf > 0) {
        flop_leaf_cfvnet_plo4_kernel<<<nleaf, 1024, kSmem>>>(
            kN, im.num_ranks, tr, im.d_packed, im.d_rank_offsets, im.d_strength,
            im.d_leaf_ids, im.d_leaf_hn, im.d_leaf_ht, im.d_leaf_spr,
            im.d_w1, im.d_b1, im.d_w2, im.b2, im.hidden_dim, im.d_ro, im.d_cfv);
      }
      if (nf > 0) {
        flop_fold_plo4_kernel<<<nf, 1024, kSmem>>>(
            kN, im.d_packed, im.d_fold_ids, im.d_fold_pay[tr], im.d_ro, im.d_cfv);
      }

      for (int aid = static_cast<int>(im.flop_tree.action_nodes.size()) - 1; aid >= 0; --aid) {
        int32_t nid = im.flop_tree.action_nodes[aid];
        const TreeNode& node = im.flop_tree.nodes[nid];
        int32_t off = im.flop_tree.node_edge_offset[aid];
        flop_backward_bf16_kernel<<<dim3(kGrid, 1), 256>>>(
            kN, node.num_actions, static_cast<int>(im.flop_tree.nodes.size()),
            im.flop_tree.total_action_edges, nid, off, (node.player == tr) ? 1 : 0,
            im.d_cur, im.d_reg, im.d_lir, im.d_children + off, im.d_cfv);
      }
    }
  }
}

void CudaPlo4FlopSolver::sync() { cuda_check(cudaDeviceSynchronize(), "CudaPlo4FlopSolver sync"); }

std::vector<float> CudaPlo4FlopSolver::get_flop_average_strategy() const {
  const auto& im = *impl_;
  size_t total = static_cast<size_t>(im.flop_tree.total_action_edges) * kNumPlo4FlopCombos;
  std::vector<float> cum(total);
  cuda_check(cudaMemcpy(cum.data(), im.d_cum, total * 4, cudaMemcpyDeviceToHost), "dl pf_cum");
  std::vector<float> avg(total, 0.0f);
  for (size_t aid = 0; aid < im.flop_tree.action_nodes.size(); ++aid) {
    const TreeNode& node = im.flop_tree.nodes[im.flop_tree.action_nodes[aid]];
    int na = node.num_actions;
    size_t base = static_cast<size_t>(im.flop_tree.node_edge_offset[aid]) * kNumPlo4FlopCombos;
    float inv_a = 1.0f / static_cast<float>(na);
    for (int h = 0; h < kNumPlo4FlopCombos; ++h) {
      float sum = 0.0f;
      for (int a = 0; a < na; ++a) sum += cum[base + static_cast<size_t>(a) * kNumPlo4FlopCombos + h];
      if (sum > 1e-20f) {
        for (int a = 0; a < na; ++a)
          avg[base + static_cast<size_t>(a) * kNumPlo4FlopCombos + h] =
              cum[base + static_cast<size_t>(a) * kNumPlo4FlopCombos + h] / sum;
      } else {
        for (int a = 0; a < na; ++a)
          avg[base + static_cast<size_t>(a) * kNumPlo4FlopCombos + h] = inv_a;
      }
    }
  }
  return avg;
}

CudaPlo4FlopSolver::TurnDrillDown CudaPlo4FlopSolver::drill_down_to_turn(
    int32_t flop_chance_idx, Card turn_card) const {
  const auto& im = *impl_;
  int32_t target_nid = im.flop_tree.showdown_nodes[flop_chance_idx];
  const TreeNode& target_node = im.flop_tree.nodes[target_nid];

  // Reconstruct exact equilibrium reaches arriving at target_nid along its unique path from root.
  auto avg = get_flop_average_strategy();
  std::vector<float> reach[2] = {im.host_init[0], im.host_init[1]};
  std::vector<int32_t> path;
  for (int32_t cur = target_nid; cur != 0; cur = im.flop_tree.nodes[cur].parent) path.push_back(cur);
  std::reverse(path.begin(), path.end());

  int32_t cur = 0;
  for (int32_t nxt : path) {
    const TreeNode& node = im.flop_tree.nodes[cur];
    int chosen_a = -1;
    for (int a = 0; a < node.num_actions; ++a) {
      if (im.flop_tree.actions[node.action_offset + a].child == nxt) { chosen_a = a; break; }
    }
    size_t base = static_cast<size_t>(im.flop_tree.node_edge_offset[node.action_node_id] + chosen_a) *
                  kNumPlo4FlopCombos;
    for (int h = 0; h < kNumPlo4FlopCombos; ++h) reach[node.player][h] *= avg[base + h];
    cur = nxt;
  }

  // Project surviving combos (disjoint from turn_card) into Turn colex order [0..194,579].
  TurnDrillDown dd;
  dd.turn_board = {im.board[0], im.board[1], im.board[2], turn_card};
  dd.pot = target_node.pot;
  dd.effective_stack = std::max(0.0f, im.cfg.effective_stack - target_node.invested[0]);
  dd.oop_turn_reach.assign(kNumPlo4TurnCombos, 0.0f);
  dd.ip_turn_reach.assign(kNumPlo4TurnCombos, 0.0f);

  int turn_floc = im.card_to_floc[turn_card];
  auto map_floc_to_tloc = [&](int fl) { return (fl < turn_floc) ? fl : (fl - 1); };
  for (int s = 0; s < kNumPlo4FlopCombos; ++s) {
    uint32_t p = im.sorted_packed[s];
    int c0 = p & 0xFF, c1 = (p >> 8) & 0xFF, c2 = (p >> 16) & 0xFF, c3 = (p >> 24) & 0xFF;
    if (c0 == turn_floc || c1 == turn_floc || c2 == turn_floc || c3 == turn_floc) continue;
    int32_t t_idx = colex4(map_floc_to_tloc(c0), map_floc_to_tloc(c1),
                           map_floc_to_tloc(c2), map_floc_to_tloc(c3));
    dd.oop_turn_reach[t_idx] = reach[0][s];
    dd.ip_turn_reach[t_idx] = reach[1][s];
  }
  return dd;
}

int CudaPlo4FlopSolver::iteration() const noexcept { return impl_->iter; }
size_t CudaPlo4FlopSolver::vram_bytes() const noexcept { return impl_->total_vram; }

}  // namespace solver
