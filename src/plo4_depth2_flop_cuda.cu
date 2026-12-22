#include "solver_engine/flop_solver.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "solver_engine/hand_eval.hpp"
#include "solver_engine/isomorphism.hpp"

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

SuitPerm invert_perm(const SuitPerm& p) noexcept {
  SuitPerm inv{};
  for (int i = 0; i < 4; ++i) inv[p[i]] = static_cast<uint8_t>(i);
  return inv;
}

int32_t permute_flop_combo(uint32_t packed_flop,
                           const std::array<int8_t, kFlopRemaining>& lp) noexcept {
  int a[4] = {lp[packed_flop & 0xFF], lp[(packed_flop >> 8) & 0xFF],
              lp[(packed_flop >> 16) & 0xFF], lp[(packed_flop >> 24) & 0xFF]};
  if (a[0] > a[1]) std::swap(a[0], a[1]);
  if (a[2] > a[3]) std::swap(a[2], a[3]);
  if (a[0] > a[2]) std::swap(a[0], a[2]);
  if (a[1] > a[3]) std::swap(a[1], a[3]);
  if (a[1] > a[2]) std::swap(a[1], a[2]);
  return colex4(a[0], a[1], a[2], a[3]);
}

bool flop_ranges_symmetric(const std::array<Card, kFlopRemaining>& floc_to_card,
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
      int32_t full_j = permute_flop_combo(act_flop_packed[i], lp);
      int32_t j = full_to_act[full_j];
      if (j < 0) return false;
      if (std::abs(oop[i] - oop[j]) > 1e-6f || std::abs(ip[i] - ip[j]) > 1e-6f) return false;
    }
  }
  return true;
}

__global__ void d2_forward_bf16_kernel(
    int n, int num_actions, int num_nodes, int total_edges,
    int node_id, int edge_off, int acting_is_traverser, float w_t,
    const __nv_bfloat16* __restrict__ reg_all,
    const __nv_bfloat16* __restrict__ lir_all,
    float* __restrict__ cum_all,
    __nv_bfloat16* __restrict__ cur_all,
    const int32_t* __restrict__ child_ids,
    float* __restrict__ rh_all,
    float* __restrict__ ro_all) {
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

  const float p_r = rh_all[parent_off];
  const float opp_r = ro_all[parent_off];
  for (int a = 0; a < num_actions; ++a) {
    const float sa = s[a];
    const size_t e_idx = e_base + static_cast<size_t>(a) * n + h;
    cur_all[e_idx] = __float2bfloat16(sa);
    const size_t child_off = (n_base + child_ids[a]) * n + h;
    if (acting_is_traverser) {
      rh_all[child_off] = p_r * sa;
      ro_all[child_off] = opp_r;
    } else {
      cum_all[e_idx] += w_t * opp_r * sa;
      rh_all[child_off] = p_r;
      ro_all[child_off] = opp_r * sa;
    }
  }
}

__global__ void d2_backward_bf16_kernel(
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
    for (int a = 0; a < num_actions; ++a) sum += cfv_all[(n_base + child_ids[a]) * n + h];
    cfv_all[parent_off] = sum;
  }
}

__global__ void d2_gather_flop_to_turns_kernel(
    int n_turn_stride, int t_num_nodes,
    const int32_t* __restrict__ canon_t2f,
    const float* __restrict__ flop_hero,
    const float* __restrict__ flop_opp,
    float* __restrict__ turn_hero_all,
    float* __restrict__ turn_opp_all) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= n_turn_stride) return;
  const int ct = blockIdx.y;
  const int32_t f_idx = canon_t2f[static_cast<size_t>(ct) * n_turn_stride + s];
  const size_t dst = static_cast<size_t>(ct) * t_num_nodes * n_turn_stride + s;
  if (f_idx >= 0) {
    turn_hero_all[dst] = flop_hero[f_idx];
    turn_opp_all[dst] = flop_opp[f_idx];
  } else {
    turn_hero_all[dst] = 0.0f;
    turn_opp_all[dst] = 0.0f;
  }
}

__global__ void d2_scatter_turns_to_flop_kernel(
    int n_turn_stride, int t_num_nodes, float scale,
    const int32_t* __restrict__ full_to_canon,
    const int32_t* __restrict__ full_scatter_f_idx,
    const float* __restrict__ turn_cfv_all,
    float* __restrict__ flop_cfv) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= n_turn_stride) return;
  const int t_full = blockIdx.y;
  const int ct = full_to_canon[t_full];
  const int32_t f_idx = full_scatter_f_idx[static_cast<size_t>(t_full) * n_turn_stride + s];
  if (f_idx < 0) return;
  const float val = turn_cfv_all[static_cast<size_t>(ct) * t_num_nodes * n_turn_stride + s];
  atomicAdd(&flop_cfv[f_idx], scale * val);
}

constexpr int kD2R1Groups = 8;
constexpr int kD2FlopSmemFloats = 1 + 49 + (kD2R1Groups * 49) + 1176 + 18424;
constexpr int kD2TurnSmemFloats = 1 + 48 + (kD2R1Groups * 48) + 1128 + 17296;

__global__ void d2_flop_fold_plo4_kernel(int n_flop, const uint32_t* __restrict__ packed,
                                         const int32_t* __restrict__ fold_ids,
                                         const float* __restrict__ fold_payoffs,
                                         const float* __restrict__ opp_all,
                                         float* __restrict__ cfv_all) {
  extern __shared__ float smem[];
  float* r0 = smem;
  float* r1 = smem + 1;
  float* r1_sub = smem + 50;
  float* r2 = r1_sub + (kD2R1Groups * 49);
  float* r3 = r2 + 1176;

  const int f = blockIdx.x;
  const int32_t nid = fold_ids[f];
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int lane = tid & 31;
  const int r1_grp = (tid >> 7) & (kD2R1Groups - 1);
  float* my_r1 = r1_sub + r1_grp * 49;

  const float* __restrict__ opp = opp_all + static_cast<size_t>(nid) * n_flop;
  float* __restrict__ cfv = cfv_all + static_cast<size_t>(nid) * n_flop;

  for (int i = tid; i < kD2FlopSmemFloats; i += bdim) smem[i] = 0.0f;
  __syncthreads();

  float local_r0 = 0.0f;
  for (int s = tid; s < n_flop; s += bdim) {
    const float w = opp[s];
    if (w != 0.0f) {
      const uint32_t p = packed[s];
      const int c0 = p & 0xFF, c1 = (p >> 8) & 0xFF, c2 = (p >> 16) & 0xFF, c3 = (p >> 24) & 0xFF;
      local_r0 += w;
      atomicAdd(&my_r1[c0], w); atomicAdd(&my_r1[c1], w);
      atomicAdd(&my_r1[c2], w); atomicAdd(&my_r1[c3], w);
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

  if (tid < 49) {
    float sum = 0.0f;
    for (int k = 0; k < kD2R1Groups; ++k) sum += r1_sub[k * 49 + tid];
    r1[tid] = sum;
  }
  __syncthreads();

  const float pay = fold_payoffs[f];
  for (int s = tid; s < n_flop; s += bdim) {
    const uint32_t p = packed[s];
    const int c0 = p & 0xFF, c1 = (p >> 8) & 0xFF, c2 = (p >> 16) & 0xFF, c3 = (p >> 24) & 0xFF;
    const float s1 = r1[c0] + r1[c1] + r1[c2] + r1[c3];
    const float s2 = r2[d_colex2(c0, c1)] + r2[d_colex2(c0, c2)] + r2[d_colex2(c0, c3)] +
                     r2[d_colex2(c1, c2)] + r2[d_colex2(c1, c3)] + r2[d_colex2(c2, c3)];
    const float s3 = r3[d_colex3(c0, c1, c2)] + r3[d_colex3(c0, c1, c3)] +
                     r3[d_colex3(c0, c2, c3)] + r3[d_colex3(c1, c2, c3)];
    cfv[s] = pay * ((*r0) - s1 + s2 - s3 + opp[s]);
  }
}

__global__ void d2_turn_fold_plo4_kernel(int num_fold, int t_num_nodes, int n_turn_stride,
                                         const uint32_t* __restrict__ packed_all,
                                         const int32_t* __restrict__ active_n_per_turn,
                                         const int32_t* __restrict__ fold_ids,
                                         const float* __restrict__ fold_payoffs,
                                         const float* __restrict__ opp_all,
                                         float* __restrict__ cfv_all) {
  extern __shared__ float smem[];
  float* r0 = smem;
  float* r1 = smem + 1;
  float* r1_sub = smem + 49;
  float* r2 = r1_sub + (kD2R1Groups * 48);
  float* r3 = r2 + 1128;

  const int ct = blockIdx.x / num_fold;
  const int f = blockIdx.x % num_fold;
  const int32_t nid = fold_ids[f];
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int lane = tid & 31;
  const int r1_grp = (tid >> 7) & (kD2R1Groups - 1);
  float* my_r1 = r1_sub + r1_grp * 48;

  const int active_n = active_n_per_turn[ct];
  const uint32_t* __restrict__ packed = packed_all + static_cast<size_t>(ct) * n_turn_stride;
  const size_t node_off = (static_cast<size_t>(ct) * t_num_nodes + nid) * n_turn_stride;
  const float* __restrict__ opp = opp_all + node_off;
  float* __restrict__ cfv = cfv_all + node_off;

  for (int i = tid; i < kD2TurnSmemFloats; i += bdim) smem[i] = 0.0f;
  __syncthreads();

  float local_r0 = 0.0f;
  for (int s = tid; s < active_n; s += bdim) {
    const float w = opp[s];
    if (w != 0.0f) {
      const uint32_t p = packed[s];
      const int c0 = p & 0xFF, c1 = (p >> 8) & 0xFF, c2 = (p >> 16) & 0xFF, c3 = (p >> 24) & 0xFF;
      local_r0 += w;
      atomicAdd(&my_r1[c0], w); atomicAdd(&my_r1[c1], w);
      atomicAdd(&my_r1[c2], w); atomicAdd(&my_r1[c3], w);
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

  if (tid < 48) {
    float sum = 0.0f;
    for (int k = 0; k < kD2R1Groups; ++k) sum += r1_sub[k * 48 + tid];
    r1[tid] = sum;
  }
  __syncthreads();

  const float pay = fold_payoffs[f];
  for (int s = tid; s < active_n; s += bdim) {
    const uint32_t p = packed[s];
    const int c0 = p & 0xFF, c1 = (p >> 8) & 0xFF, c2 = (p >> 16) & 0xFF, c3 = (p >> 24) & 0xFF;
    const float s1 = r1[c0] + r1[c1] + r1[c2] + r1[c3];
    const float s2 = r2[d_colex2(c0, c1)] + r2[d_colex2(c0, c2)] + r2[d_colex2(c0, c3)] +
                     r2[d_colex2(c1, c2)] + r2[d_colex2(c1, c3)] + r2[d_colex2(c2, c3)];
    const float s3 = r3[d_colex3(c0, c1, c2)] + r3[d_colex3(c0, c1, c3)] +
                     r3[d_colex3(c0, c2, c3)] + r3[d_colex3(c1, c2, c3)];
    cfv[s] = pay * ((*r0) - s1 + s2 - s3 + opp[s]);
  }
}

// Batched Turn-Leaf River CFV-Net kernel across all canonical turns * turn_chance_nodes!
// Uses exact 48-card inclusion-exclusion over turn hand strength + draw equity + trained
// River CFV-Net residual in VRAM!
__global__ void d2_turn_leaf_cfvnet_plo4_kernel(
    int num_leaves, int t_num_nodes, int n_turn_stride, int traverser,
    const uint32_t* __restrict__ packed_all,
    const int32_t* __restrict__ rank_offsets_all,
    const int32_t* __restrict__ rank_starts,
    const int32_t* __restrict__ num_ranks_all,
    const float* __restrict__ strength_all,
    const int32_t* __restrict__ leaf_ids,
    const float* __restrict__ leaf_hn,
    const float* __restrict__ leaf_ht,
    const float* __restrict__ leaf_spr,
    const float* __restrict__ w1,
    const float* __restrict__ b1,
    const float* __restrict__ w2,
    float b2, int hidden_dim,
    const float* __restrict__ opp_all,
    float* __restrict__ cfv_all) {
  extern __shared__ float smem[];
  float* r0 = smem;
  float* r1 = smem + 1;
  float* r1_sub = smem + 49;
  float* r2 = r1_sub + (kD2R1Groups * 48);
  float* r3 = r2 + 1128;

  const int ct = blockIdx.x / num_leaves;
  const int lf = blockIdx.x % num_leaves;
  const int32_t nid = leaf_ids[lf];
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int lane = tid & 31;
  const int r1_grp = (tid >> 7) & (kD2R1Groups - 1);
  float* my_r1 = r1_sub + r1_grp * 48;

  const uint32_t* __restrict__ packed = packed_all + static_cast<size_t>(ct) * n_turn_stride;
  const float* __restrict__ strength = strength_all + static_cast<size_t>(ct) * n_turn_stride;
  const int32_t* __restrict__ ro = rank_offsets_all + rank_starts[ct];
  const int num_ranks = num_ranks_all[ct];
  const int active_n = ro[num_ranks];

  const size_t node_off = (static_cast<size_t>(ct) * t_num_nodes + nid) * n_turn_stride;
  const float* __restrict__ opp = opp_all + node_off;
  float* __restrict__ cfv = cfv_all + node_off;

  for (int i = tid; i < kD2TurnSmemFloats; i += bdim) smem[i] = 0.0f;
  __syncthreads();

  auto query = [&](uint32_t p) -> float {
    const int c0 = p & 0xFF, c1 = (p >> 8) & 0xFF, c2 = (p >> 16) & 0xFF, c3 = (p >> 24) & 0xFF;
    const float s1 = r1[c0] + r1[c1] + r1[c2] + r1[c3];
    const float s2 = r2[d_colex2(c0, c1)] + r2[d_colex2(c0, c2)] + r2[d_colex2(c0, c3)] +
                     r2[d_colex2(c1, c2)] + r2[d_colex2(c1, c3)] + r2[d_colex2(c2, c3)];
    const float s3 = r3[d_colex3(c0, c1, c2)] + r3[d_colex3(c0, c1, c3)] +
                     r3[d_colex3(c0, c2, c3)] + r3[d_colex3(c1, c2, c3)];
    return (*r0) - s1 + s2 - s3;
  };

  for (int g = 0; g < num_ranks; ++g) {
    const int beg = ro[g];
    const int end = ro[g + 1];
    for (int s = beg + tid; s < end; s += bdim) cfv[s] = query(packed[s]);
    __syncthreads();

    float local_r0 = 0.0f;
    for (int s = beg + tid; s < end; s += bdim) {
      const float w = opp[s];
      if (w != 0.0f) {
        const uint32_t p = packed[s];
        const int c0 = p & 0xFF, c1 = (p >> 8) & 0xFF, c2 = (p >> 16) & 0xFF, c3 = (p >> 24) & 0xFF;
        local_r0 += w;
        atomicAdd(&my_r1[c0], w); atomicAdd(&my_r1[c1], w);
        atomicAdd(&my_r1[c2], w); atomicAdd(&my_r1[c3], w);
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

    if (tid < 48) {
      float sum = 0.0f;
      for (int k = 0; k < kD2R1Groups; ++k) sum += r1_sub[k * 48 + tid];
      r1[tid] = sum;
    }
    __syncthreads();

    for (int s = beg + tid; s < end; s += bdim) cfv[s] += query(packed[s]) + opp[s];
    __syncthreads();
  }

  const float c_disj = leaf_hn[lf];
  const float c_ev = leaf_ht[lf];
  const float spr = leaf_spr[lf];
  const float pos_f = (traverser == 1) ? 1.0f : -1.0f;

  for (int s = tid; s < active_n; s += bdim) {
    const float d_all = query(packed[s]) + opp[s];
    const float wl = cfv[s] - d_all;
    float base_cfv = c_disj * d_all + c_ev * wl;

    if (d_all > 1e-20f && hidden_dim > 0) {
      const float eq = 0.5f * (1.0f + wl / d_all);
      const float spr_clamped = fminf(fmaxf(spr, 0.0f), 3.0f);
      const float feat[4] = {strength[s], eq, spr_clamped, pos_f};
      float out = b2;
      for (int h = 0; h < hidden_dim; ++h) {
        float acc = b1[h] + w1[h * 4 + 0] * feat[0] + w1[h * 4 + 1] * feat[1] +
                    w1[h * 4 + 2] * feat[2] + w1[h * 4 + 3] * feat[3];
        float silu = acc / (1.0f + __expf(-acc));
        out += w2[h] * silu;
      }
      out = fminf(fmaxf(out, -0.25f), 0.25f);
      base_cfv += out * c_ev * d_all;
    }
    cfv[s] = base_cfv;
  }
}

struct TurnSubgameD2 {
  int32_t flop_chance_nid = -1;
  float flop_invested = 0.0f;
  GameTree turn_tree;

  __nv_bfloat16* d_t_reg = nullptr;
  __nv_bfloat16* d_t_lir = nullptr;
  float* d_t_cum = nullptr;
  int32_t* d_t_children = nullptr;

  int32_t* d_t_leaf_ids = nullptr;
  float* d_t_leaf_hn = nullptr;
  float* d_t_leaf_ht = nullptr;
  float* d_t_leaf_spr = nullptr;

  int32_t* d_t_fold_ids = nullptr;
  float* d_t_fold_pay[2] = {nullptr, nullptr};

  void free_gpu() {
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(d_t_reg); f(d_t_lir); f(d_t_cum); f(d_t_children);
    f(d_t_leaf_ids); f(d_t_leaf_hn); f(d_t_leaf_ht); f(d_t_leaf_spr);
    f(d_t_fold_ids); f(d_t_fold_pay[0]); f(d_t_fold_pay[1]);
  }
};

}  // namespace

struct CudaPlo4Depth2FlopSolver::Impl {
  BetTreeConfig flop_cfg;
  BetTreeConfig turn_cfg;
  std::array<Card, 3> board{};
  GameTree flop_tree;
  std::vector<TurnSubgameD2> turn_groups;

  int n_flop = 0;
  int n_turn_stride = 0;
  int num_canon_turns = kFlopRemaining;
  int iter = 0;
  size_t total_vram = 0;
  std::vector<int32_t> active_to_full;

  uint32_t* d_flop_packed = nullptr;
  float* d_f_init[2] = {nullptr, nullptr};
  float* d_root_cfv[2] = {nullptr, nullptr};
  __nv_bfloat16* d_f_reg = nullptr;
  __nv_bfloat16* d_f_lir = nullptr;
  __nv_bfloat16* d_f_cur = nullptr;
  float* d_f_cum = nullptr;
  float* d_f_rh = nullptr;
  float* d_f_ro = nullptr;
  float* d_f_cfv = nullptr;
  int32_t* d_f_children = nullptr;
  int32_t* d_f_fold_ids = nullptr;
  float* d_f_fold_pay[2] = {nullptr, nullptr};

  uint32_t* d_t_packed_all = nullptr;
  int32_t* d_canon_t2f = nullptr;
  int32_t* d_full_to_canon = nullptr;
  int32_t* d_full_scatter_f_idx = nullptr;
  int32_t* d_t_rank_offsets = nullptr;
  int32_t* d_t_rank_starts = nullptr;
  int32_t* d_t_num_ranks = nullptr;
  int32_t* d_t_active_n = nullptr;
  float* d_t_strength_all = nullptr;

  int max_t_nodes = 0, max_t_edges = 0;
  __nv_bfloat16* d_t_cur = nullptr;
  float* d_t_rh = nullptr;
  float* d_t_ro = nullptr;
  float* d_t_cfv = nullptr;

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
    for (auto& tg : turn_groups) tg.free_gpu();
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(d_flop_packed); f(d_f_init[0]); f(d_f_init[1]); f(d_root_cfv[0]); f(d_root_cfv[1]);
    f(d_f_reg); f(d_f_lir); f(d_f_cur); f(d_f_cum);
    f(d_f_rh); f(d_f_ro); f(d_f_cfv);
    f(d_f_children); f(d_f_fold_ids); f(d_f_fold_pay[0]); f(d_f_fold_pay[1]);
    f(d_t_packed_all); f(d_canon_t2f); f(d_full_to_canon); f(d_full_scatter_f_idx);
    f(d_t_rank_offsets); f(d_t_rank_starts); f(d_t_num_ranks); f(d_t_active_n);
    f(d_t_strength_all);
    f(d_t_cur); f(d_t_rh); f(d_t_ro); f(d_t_cfv);
    f(d_w1); f(d_b1); f(d_w2);
  }
};

CudaPlo4Depth2FlopSolver::CudaPlo4Depth2FlopSolver(
    const BetTreeConfig& flop_cfg,
    const BetTreeConfig& turn_cfg,
    const std::array<Card, 3>& flop_board,
    std::span<const float> oop_flop_full,
    std::span<const float> ip_flop_full,
    const CfvNetWeights& river_cfv_weights)
    : impl_(std::make_unique<Impl>()) {
  auto& im = *impl_;
  im.flop_cfg = flop_cfg;
  im.turn_cfg = turn_cfg;
  im.board = flop_board;
  im.flop_tree = GameTree::build_river(flop_cfg);

  // 1. Compact active flop combos from 211,876.
  std::array<int8_t, kDeckSize> card_to_floc{};
  card_to_floc.fill(-1);
  std::array<Card, kFlopRemaining> floc_to_card{};
  CardMask fmask = 0;
  for (Card c : flop_board) fmask |= card_bit(c);
  int loc = 0;
  for (Card c = 0; c < kDeckSize; ++c) {
    if (!(fmask & card_bit(c))) {
      card_to_floc[c] = static_cast<int8_t>(loc);
      floc_to_card[loc] = c;
      ++loc;
    }
  }

  std::vector<int32_t> full_to_act(kNumPlo4FlopCombos, -1);
  std::vector<uint32_t> act_flop_packed;
  std::vector<float> act_oop, act_ip;
  int32_t fidx = 0;
  for (int c3 = 3; c3 < kFlopRemaining; ++c3) {
    uint32_t p3 = static_cast<uint32_t>(c3) << 24;
    for (int c2 = 2; c2 < c3; ++c2) {
      uint32_t p23 = p3 | (static_cast<uint32_t>(c2) << 16);
      for (int c1 = 1; c1 < c2; ++c1) {
        uint32_t p123 = p23 | (static_cast<uint32_t>(c1) << 8);
        for (int c0 = 0; c0 < c1; ++c0) {
          if (oop_flop_full[fidx] > 0.0f || ip_flop_full[fidx] > 0.0f) {
            full_to_act[fidx] = static_cast<int32_t>(act_flop_packed.size());
            im.active_to_full.push_back(fidx);
            act_flop_packed.push_back(p123 | static_cast<uint32_t>(c0));
            act_oop.push_back(oop_flop_full[fidx]);
            act_ip.push_back(ip_flop_full[fidx]);
          }
          ++fidx;
        }
      }
    }
  }
  im.n_flop = static_cast<int>(act_flop_packed.size());

  // 2. Lossless canonical turn runout isomorphism.
  const BoardSymmetry sym = BoardSymmetry::from_board(flop_board);
  const bool use_iso = flop_ranges_symmetric(floc_to_card, card_to_floc, act_flop_packed,
                                             full_to_act, sym, act_oop, act_ip);
  std::vector<int32_t> canon_floc_turn;
  std::array<int32_t, kFlopRemaining> full_to_canon{};
  std::array<SuitPerm, kFlopRemaining> full_to_inv_perm{};

  if (use_iso) {
    auto crun = build_canonical_runouts(flop_board);
    im.num_canon_turns = static_cast<int>(crun.canonical_cards.size());
    canon_floc_turn.resize(im.num_canon_turns);
    for (int ct = 0; ct < im.num_canon_turns; ++ct) {
      canon_floc_turn[ct] = card_to_floc[crun.canonical_cards[ct]];
    }
    for (int t = 0; t < kFlopRemaining; ++t) {
      Card tc = floc_to_card[t];
      full_to_canon[t] = crun.card_to_canon[tc];
      full_to_inv_perm[t] = invert_perm(crun.card_to_perm[tc]);
    }
  } else {
    im.num_canon_turns = kFlopRemaining;
    canon_floc_turn.resize(kFlopRemaining);
    for (int t = 0; t < kFlopRemaining; ++t) {
      canon_floc_turn[t] = t;
      full_to_canon[t] = t;
      full_to_inv_perm[t] = {0, 1, 2, 3};
    }
  }

  // 3. Build rank-sorted turn layouts for each canonical turn ct (using exact 4-card board eval!).
  // On a 4-card turn board, there are C(4,3) = 4 board triples; each hole pair evaluates its best
  // 5-card made hand across those 4 triples in microseconds!
  constexpr int kTurnTriples[4][3] = {{0, 1, 2}, {0, 1, 3}, {0, 2, 3}, {1, 2, 3}};

  struct CanonTurnLayout {
    std::vector<uint32_t> sorted_packed;
    std::vector<int32_t> sorted_to_act_flop;
    std::vector<int32_t> rank_offsets;
    std::vector<float> strength;
    int num_ranks = 0;
  };
  std::vector<CanonTurnLayout> layouts(im.num_canon_turns);
  int max_turn_n = 0;

  for (int ct = 0; ct < im.num_canon_turns; ++ct) {
    const int t_floc = canon_floc_turn[ct];
    const Card t_card = floc_to_card[t_floc];
    std::array<Card, 4> tboard = {flop_board[0], flop_board[1], flop_board[2], t_card};

    std::array<Card, kTurnRemaining> tloc_to_card{};
    int tl = 0;
    for (int fl = 0; fl < kFlopRemaining; ++fl) {
      if (fl != t_floc) tloc_to_card[tl++] = floc_to_card[fl];
    }

    // Precompute pair scores on this 4-card turn board (1,128 pairs).
    std::array<uint32_t, kNumNlheTurnCombos> pair_sc{};
    int pidx = 0;
    for (int c1 = 1; c1 < kTurnRemaining; ++c1) {
      for (int c0 = 0; c0 < c1; ++c0) {
        uint32_t best = 0;
        for (const auto& tr : kTurnTriples) {
          best = std::max(best, eval_5cards(tloc_to_card[c0], tloc_to_card[c1],
                                            tboard[tr[0]], tboard[tr[1]], tboard[tr[2]]));
        }
        pair_sc[pidx++] = best;
      }
    }

    auto map_fl = [&](int fl) { return (fl < t_floc) ? fl : (fl - 1); };
    std::vector<uint32_t> raw_sc, raw_pk;
    std::vector<int32_t> raw_fidx;
    raw_sc.reserve(im.n_flop);
    raw_pk.reserve(im.n_flop);
    raw_fidx.reserve(im.n_flop);

    for (int i = 0; i < im.n_flop; ++i) {
      uint32_t p = act_flop_packed[i];
      int f0 = p & 0xFF, f1 = (p >> 8) & 0xFF, f2 = (p >> 16) & 0xFF, f3 = (p >> 24) & 0xFF;
      if (f0 == t_floc || f1 == t_floc || f2 == t_floc || f3 == t_floc) continue;
      int t0 = map_fl(f0), t1 = map_fl(f1), t2 = map_fl(f2), t3 = map_fl(f3);
      uint32_t sc = std::max({pair_sc[colex2(t0, t1)], pair_sc[colex2(t0, t2)],
                              pair_sc[colex2(t0, t3)], pair_sc[colex2(t1, t2)],
                              pair_sc[colex2(t1, t3)], pair_sc[colex2(t2, t3)]});
      raw_sc.push_back(sc);
      raw_pk.push_back(static_cast<uint32_t>(t0) | (static_cast<uint32_t>(t1) << 8) |
                       (static_cast<uint32_t>(t2) << 16) | (static_cast<uint32_t>(t3) << 24));
      raw_fidx.push_back(i);
    }

    std::vector<uint32_t> uniq = raw_sc;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());

    auto& L = layouts[ct];
    L.num_ranks = static_cast<int>(uniq.size());
    const int tn = static_cast<int>(raw_sc.size());
    max_turn_n = std::max(max_turn_n, tn);

    std::vector<uint16_t> dr(tn);
    L.rank_offsets.assign(L.num_ranks + 1, 0);
    for (int i = 0; i < tn; ++i) {
      uint16_t r = static_cast<uint16_t>(std::lower_bound(uniq.begin(), uniq.end(), raw_sc[i]) - uniq.begin());
      dr[i] = r;
      ++L.rank_offsets[r + 1];
    }
    for (int r = 0; r < L.num_ranks; ++r) L.rank_offsets[r + 1] += L.rank_offsets[r];

    std::vector<int32_t> wp = L.rank_offsets;
    L.sorted_packed.resize(tn);
    L.sorted_to_act_flop.resize(tn);
    L.strength.resize(tn);
    const float inv_r = 1.0f / std::max(1, L.num_ranks - 1);
    for (int i = 0; i < tn; ++i) {
      int32_t dst = wp[dr[i]]++;
      L.sorted_packed[dst] = raw_pk[i];
      L.sorted_to_act_flop[dst] = raw_fidx[i];
      L.strength[dst] = static_cast<float>(dr[i]) * inv_r;
    }
  }

  im.n_turn_stride = max_turn_n;

  // Build exact 49-turn orbit scatter map -> active flop indices.
  std::vector<int32_t> h_full_scatter(static_cast<size_t>(kFlopRemaining) * im.n_turn_stride, -1);
  for (int t_full = 0; t_full < kFlopRemaining; ++t_full) {
    int ct = full_to_canon[t_full];
    const auto& inv_p = full_to_inv_perm[t_full];
    std::array<int8_t, kFlopRemaining> lp{};
    for (int lc = 0; lc < kFlopRemaining; ++lc) {
      lp[lc] = card_to_floc[permute_card(floc_to_card[lc], inv_p)];
    }
    const auto& base_t2f = layouts[ct].sorted_to_act_flop;
    int32_t* dst = h_full_scatter.data() + static_cast<size_t>(t_full) * im.n_turn_stride;
    if (inv_p == SuitPerm{0, 1, 2, 3}) {
      std::copy(base_t2f.begin(), base_t2f.end(), dst);
    } else {
      for (size_t s = 0; s < base_t2f.size(); ++s) {
        int32_t full_j = permute_flop_combo(act_flop_packed[base_t2f[s]], lp);
        dst[s] = full_to_act[full_j];
      }
    }
  }

  // Upload geometry to GPU.
  std::vector<uint32_t> h_t_packed(static_cast<size_t>(im.num_canon_turns) * im.n_turn_stride, 0);
  std::vector<int32_t> h_canon_t2f(static_cast<size_t>(im.num_canon_turns) * im.n_turn_stride, -1);
  std::vector<float> h_t_str(static_cast<size_t>(im.num_canon_turns) * im.n_turn_stride, 0.0f);
  std::vector<int32_t> h_ro_all, h_starts(im.num_canon_turns), h_nr(im.num_canon_turns),
      h_act_n(im.num_canon_turns);

  for (int ct = 0; ct < im.num_canon_turns; ++ct) {
    const auto& L = layouts[ct];
    std::copy(L.sorted_packed.begin(), L.sorted_packed.end(),
              h_t_packed.begin() + static_cast<size_t>(ct) * im.n_turn_stride);
    std::copy(L.sorted_to_act_flop.begin(), L.sorted_to_act_flop.end(),
              h_canon_t2f.begin() + static_cast<size_t>(ct) * im.n_turn_stride);
    std::copy(L.strength.begin(), L.strength.end(),
              h_t_str.begin() + static_cast<size_t>(ct) * im.n_turn_stride);
    h_starts[ct] = static_cast<int32_t>(h_ro_all.size());
    h_nr[ct] = L.num_ranks;
    h_act_n[ct] = static_cast<int32_t>(L.sorted_packed.size());
    h_ro_all.insert(h_ro_all.end(), L.rank_offsets.begin(), L.rank_offsets.end());
  }

  im.alloc(im.d_flop_packed, im.n_flop, "d2_fp");
  cuda_check(cudaMemcpy(im.d_flop_packed, act_flop_packed.data(), im.n_flop * 4, cudaMemcpyHostToDevice), "cpy fp");
  im.alloc(im.d_f_init[0], im.n_flop, "d2_fi0");
  im.alloc(im.d_f_init[1], im.n_flop, "d2_fi1");
  im.alloc(im.d_root_cfv[0], im.n_flop, "d2_rcfv0");
  im.alloc(im.d_root_cfv[1], im.n_flop, "d2_rcfv1");
  cuda_check(cudaMemset(im.d_root_cfv[0], 0, static_cast<size_t>(im.n_flop) * sizeof(float)), "zrcfv0");
  cuda_check(cudaMemset(im.d_root_cfv[1], 0, static_cast<size_t>(im.n_flop) * sizeof(float)), "zrcfv1");
  cuda_check(cudaMemcpy(im.d_f_init[0], act_oop.data(), im.n_flop * 4, cudaMemcpyHostToDevice), "cpy fi0");
  cuda_check(cudaMemcpy(im.d_f_init[1], act_ip.data(), im.n_flop * 4, cudaMemcpyHostToDevice), "cpy fi1");

  im.alloc(im.d_t_packed_all, h_t_packed.size(), "d2_tp");
  im.alloc(im.d_canon_t2f, h_canon_t2f.size(), "d2_ct2f");
  im.alloc(im.d_full_to_canon, kFlopRemaining, "d2_f2c");
  im.alloc(im.d_full_scatter_f_idx, h_full_scatter.size(), "d2_fscat");
  im.alloc(im.d_t_rank_offsets, h_ro_all.size(), "d2_ro");
  im.alloc(im.d_t_rank_starts, im.num_canon_turns, "d2_rs");
  im.alloc(im.d_t_num_ranks, im.num_canon_turns, "d2_nr");
  im.alloc(im.d_t_active_n, im.num_canon_turns, "d2_an");
  im.alloc(im.d_t_strength_all, h_t_str.size(), "d2_str");

  cuda_check(cudaMemcpy(im.d_t_packed_all, h_t_packed.data(), h_t_packed.size() * 4, cudaMemcpyHostToDevice), "cpy tp");
  cuda_check(cudaMemcpy(im.d_canon_t2f, h_canon_t2f.data(), h_canon_t2f.size() * 4, cudaMemcpyHostToDevice), "cpy ct2f");
  cuda_check(cudaMemcpy(im.d_full_to_canon, full_to_canon.data(), kFlopRemaining * 4, cudaMemcpyHostToDevice), "cpy f2c");
  cuda_check(cudaMemcpy(im.d_full_scatter_f_idx, h_full_scatter.data(), h_full_scatter.size() * 4, cudaMemcpyHostToDevice), "cpy fscat");
  cuda_check(cudaMemcpy(im.d_t_rank_offsets, h_ro_all.data(), h_ro_all.size() * 4, cudaMemcpyHostToDevice), "cpy ro");
  cuda_check(cudaMemcpy(im.d_t_rank_starts, h_starts.data(), im.num_canon_turns * 4, cudaMemcpyHostToDevice), "cpy rs");
  cuda_check(cudaMemcpy(im.d_t_num_ranks, h_nr.data(), im.num_canon_turns * 4, cudaMemcpyHostToDevice), "cpy nr");
  cuda_check(cudaMemcpy(im.d_t_active_n, h_act_n.data(), im.num_canon_turns * 4, cudaMemcpyHostToDevice), "cpy an");
  cuda_check(cudaMemcpy(im.d_t_strength_all, h_t_str.data(), h_t_str.size() * 4, cudaMemcpyHostToDevice), "cpy str");

  // Allocate Flop street buffers.
  const float P0 = flop_cfg.initial_pot;
  size_t fe = static_cast<size_t>(im.flop_tree.total_action_edges) * im.n_flop;
  size_t fn = static_cast<size_t>(im.flop_tree.nodes.size()) * im.n_flop;
  im.alloc(im.d_f_reg, fe, "d2_freg");
  im.alloc(im.d_f_lir, fe, "d2_flir");
  im.alloc(im.d_f_cur, fe, "d2_fcur");
  im.alloc(im.d_f_cum, fe, "d2_fcum");
  cuda_check(cudaMemset(im.d_f_reg, 0, fe * 2), "zfreg");
  cuda_check(cudaMemset(im.d_f_lir, 0, fe * 2), "zflir");
  cuda_check(cudaMemset(im.d_f_cum, 0, fe * 4), "zfcum");
  im.alloc(im.d_f_rh, fn, "d2_frh");
  im.alloc(im.d_f_ro, fn, "d2_fro");
  im.alloc(im.d_f_cfv, fn, "d2_fcfv");

  auto upload_ch = [&](const GameTree& tr, int32_t*& d_ch) {
    if (tr.total_action_edges == 0) return;
    std::vector<int32_t> ch(tr.total_action_edges);
    for (size_t aid = 0; aid < tr.action_nodes.size(); ++aid) {
      const TreeNode& node = tr.nodes[tr.action_nodes[aid]];
      for (int a = 0; a < node.num_actions; ++a)
        ch[tr.node_edge_offset[aid] + a] = tr.actions[node.action_offset + a].child;
    }
    im.alloc(d_ch, ch.size(), "d2_ch");
    cuda_check(cudaMemcpy(d_ch, ch.data(), ch.size() * 4, cudaMemcpyHostToDevice), "cpy d2ch");
  };
  upload_ch(im.flop_tree, im.d_f_children);

  if (!im.flop_tree.fold_nodes.empty()) {
    int nf = static_cast<int>(im.flop_tree.fold_nodes.size());
    im.alloc(im.d_f_fold_ids, nf, "d2_ff");
    cuda_check(cudaMemcpy(im.d_f_fold_ids, im.flop_tree.fold_nodes.data(), nf * 4, cudaMemcpyHostToDevice), "cpy ff");
    for (int tr = 0; tr < 2; ++tr) {
      std::vector<float> pay(nf);
      for (int i = 0; i < nf; ++i) {
        const TreeNode& fnode = im.flop_tree.nodes[im.flop_tree.fold_nodes[i]];
        pay[i] = (fnode.player == tr) ? (P0 + fnode.invested[1 - tr]) : (-fnode.invested[tr]);
      }
      im.alloc(im.d_f_fold_pay[tr], nf, "d2_ffp");
      cuda_check(cudaMemcpy(im.d_f_fold_pay[tr], pay.data(), nf * 4, cudaMemcpyHostToDevice), "cpy ffp");
    }
  }

  // Build Turn subgame for each Flop chance node!
  im.turn_groups.resize(im.flop_tree.showdown_nodes.size());
  for (size_t fi = 0; fi < im.flop_tree.showdown_nodes.size(); ++fi) {
    auto& tg = im.turn_groups[fi];
    tg.flop_chance_nid = im.flop_tree.showdown_nodes[fi];
    const TreeNode& fcn = im.flop_tree.nodes[tg.flop_chance_nid];
    tg.flop_invested = fcn.invested[0];

    BetTreeConfig tcfg = turn_cfg;
    tcfg.initial_pot = fcn.pot;
    tcfg.effective_stack = std::max(0.0f, flop_cfg.effective_stack - tg.flop_invested);

    if (tcfg.effective_stack < 1e-3f) {
      tg.turn_tree.config = tcfg;
      TreeNode sd{};
      sd.type = NodeType::Showdown;
      sd.pot = fcn.pot;
      sd.rake = fcn.rake;
      sd.showdown_id = 0;
      tg.turn_tree.nodes.push_back(sd);
      tg.turn_tree.showdown_nodes.push_back(0);
    } else {
      tg.turn_tree = GameTree::build_river(tcfg);
    }

    im.max_t_nodes = std::max<int>(im.max_t_nodes, static_cast<int>(tg.turn_tree.nodes.size()));
    im.max_t_edges = std::max<int>(im.max_t_edges, tg.turn_tree.total_action_edges);

    if (tg.turn_tree.total_action_edges > 0) {
      size_t te = static_cast<size_t>(im.num_canon_turns) * tg.turn_tree.total_action_edges * im.n_turn_stride;
      im.alloc(tg.d_t_reg, te, "d2_treg");
      im.alloc(tg.d_t_lir, te, "d2_tlir");
      im.alloc(tg.d_t_cum, te, "d2_tcum");
      cuda_check(cudaMemset(tg.d_t_reg, 0, te * 2), "ztreg");
      cuda_check(cudaMemset(tg.d_t_lir, 0, te * 2), "ztlir");
      cuda_check(cudaMemset(tg.d_t_cum, 0, te * 4), "ztcum");
      upload_ch(tg.turn_tree, tg.d_t_children);
    }

    int nlf = static_cast<int>(tg.turn_tree.showdown_nodes.size());
    if (nlf > 0) {
      std::vector<float> hn(nlf), ht(nlf), spr(nlf);
      for (int i = 0; i < nlf; ++i) {
        const TreeNode& sn = tg.turn_tree.nodes[tg.turn_tree.showdown_nodes[i]];
        hn[i] = 0.5f * (P0 - sn.rake);
        ht[i] = hn[i] + tg.flop_invested + sn.invested[0];
        spr[i] = std::max(0.0f, flop_cfg.effective_stack - tg.flop_invested - sn.invested[0]) /
                 std::max(1.0f, sn.pot);
      }
      im.alloc(tg.d_t_leaf_ids, nlf, "d2_tlids");
      im.alloc(tg.d_t_leaf_hn, nlf, "d2_tlhn");
      im.alloc(tg.d_t_leaf_ht, nlf, "d2_tlht");
      im.alloc(tg.d_t_leaf_spr, nlf, "d2_tlspr");
      cuda_check(cudaMemcpy(tg.d_t_leaf_ids, tg.turn_tree.showdown_nodes.data(), nlf * 4, cudaMemcpyHostToDevice), "cpy tl");
      cuda_check(cudaMemcpy(tg.d_t_leaf_hn, hn.data(), nlf * 4, cudaMemcpyHostToDevice), "cpy tlhn");
      cuda_check(cudaMemcpy(tg.d_t_leaf_ht, ht.data(), nlf * 4, cudaMemcpyHostToDevice), "cpy tlht");
      cuda_check(cudaMemcpy(tg.d_t_leaf_spr, spr.data(), nlf * 4, cudaMemcpyHostToDevice), "cpy tlspr");
    }

    int nf = static_cast<int>(tg.turn_tree.fold_nodes.size());
    if (nf > 0) {
      im.alloc(tg.d_t_fold_ids, nf, "d2_tf");
      cuda_check(cudaMemcpy(tg.d_t_fold_ids, tg.turn_tree.fold_nodes.data(), nf * 4, cudaMemcpyHostToDevice), "cpy tf");
      for (int tr = 0; tr < 2; ++tr) {
        std::vector<float> pay(nf);
        for (int i = 0; i < nf; ++i) {
          const TreeNode& fnode = tg.turn_tree.nodes[tg.turn_tree.fold_nodes[i]];
          pay[i] = (fnode.player == tr) ? (P0 + tg.flop_invested + fnode.invested[1 - tr])
                                        : (-(tg.flop_invested + fnode.invested[tr]));
        }
        im.alloc(tg.d_t_fold_pay[tr], nf, "d2_tfp");
        cuda_check(cudaMemcpy(tg.d_t_fold_pay[tr], pay.data(), nf * 4, cudaMemcpyHostToDevice), "cpy tfp");
      }
    }
  }

  // Shared Turn scratch buffers across all flop chance nodes.
  if (im.max_t_edges > 0) {
    im.alloc(im.d_t_cur, static_cast<size_t>(im.num_canon_turns) * im.max_t_edges * im.n_turn_stride, "d2_tcur");
  }
  size_t tn_f = static_cast<size_t>(im.num_canon_turns) * im.max_t_nodes * im.n_turn_stride;
  im.alloc(im.d_t_rh, tn_f, "d2_trh");
  im.alloc(im.d_t_ro, tn_f, "d2_tro");
  im.alloc(im.d_t_cfv, tn_f, "d2_tcfv");

  // Upload River CFV-Net weights.
  im.hidden_dim = river_cfv_weights.hidden_dim;
  im.b2 = river_cfv_weights.b2;
  if (im.hidden_dim > 0) {
    im.alloc(im.d_w1, river_cfv_weights.w1.size(), "d2_w1");
    im.alloc(im.d_b1, river_cfv_weights.b1.size(), "d2_b1");
    im.alloc(im.d_w2, river_cfv_weights.w2.size(), "d2_w2");
    cuda_check(cudaMemcpy(im.d_w1, river_cfv_weights.w1.data(), river_cfv_weights.w1.size() * 4, cudaMemcpyHostToDevice), "cpy w1");
    cuda_check(cudaMemcpy(im.d_b1, river_cfv_weights.b1.data(), river_cfv_weights.b1.size() * 4, cudaMemcpyHostToDevice), "cpy b1");
    cuda_check(cudaMemcpy(im.d_w2, river_cfv_weights.w2.data(), river_cfv_weights.w2.size() * 4, cudaMemcpyHostToDevice), "cpy w2");
  }

  cuda_check(cudaFuncSetAttribute(d2_flop_fold_plo4_kernel,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  kD2FlopSmemFloats * sizeof(float)), "smem d2_ff");
  cuda_check(cudaFuncSetAttribute(d2_turn_fold_plo4_kernel,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  kD2TurnSmemFloats * sizeof(float)), "smem d2_tf");
  cuda_check(cudaFuncSetAttribute(d2_turn_leaf_cfvnet_plo4_kernel,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  kD2TurnSmemFloats * sizeof(float)), "smem d2_tl");
}

CudaPlo4Depth2FlopSolver::~CudaPlo4Depth2FlopSolver() = default;

void CudaPlo4Depth2FlopSolver::step(int num_iterations) {
  auto& im = *impl_;
  const int nf_c = im.n_flop;
  const int nt_s = im.n_turn_stride;
  const int T = im.num_canon_turns;
  const int grid_f = (nf_c + 255) / 256;
  const int grid_t = (nt_s + 255) / 256;
  const float turn_chance_scale = 1.0f / 41.0f;  // 49 - 2*4 = 41 valid turn cards per (h, o)
  constexpr size_t kFlopSmem = kD2FlopSmemFloats * sizeof(float);
  constexpr size_t kTurnSmem = kD2TurnSmemFloats * sizeof(float);

  for (int it = 0; it < num_iterations; ++it) {
    ++im.iter;
    const float w_t = static_cast<float>(im.iter) * static_cast<float>(im.iter);

    for (int tr = 0; tr < 2; ++tr) {
      cudaMemcpy(im.d_f_rh, im.d_f_init[tr], nf_c * 4, cudaMemcpyDeviceToDevice);
      cudaMemcpy(im.d_f_ro, im.d_f_init[1 - tr], nf_c * 4, cudaMemcpyDeviceToDevice);

      for (size_t aid = 0; aid < im.flop_tree.action_nodes.size(); ++aid) {
        int32_t nid = im.flop_tree.action_nodes[aid];
        const TreeNode& node = im.flop_tree.nodes[nid];
        int32_t off = im.flop_tree.node_edge_offset[aid];
        d2_forward_bf16_kernel<<<dim3(grid_f, 1), 256>>>(
            nf_c, node.num_actions, static_cast<int>(im.flop_tree.nodes.size()),
            im.flop_tree.total_action_edges, nid, off, (node.player == tr) ? 1 : 0, w_t,
            im.d_f_reg, im.d_f_lir, im.d_f_cum, im.d_f_cur, im.d_f_children + off,
            im.d_f_rh, im.d_f_ro);
      }

      if (!im.flop_tree.fold_nodes.empty()) {
        int nf = static_cast<int>(im.flop_tree.fold_nodes.size());
        d2_flop_fold_plo4_kernel<<<nf, 1024, kFlopSmem>>>(
            nf_c, im.d_flop_packed, im.d_f_fold_ids, im.d_f_fold_pay[tr], im.d_f_ro, im.d_f_cfv);
      }

      for (const auto& tg : im.turn_groups) {
        const int t_nodes = static_cast<int>(tg.turn_tree.nodes.size());
        const int t_edges = tg.turn_tree.total_action_edges;
        const size_t c_off = static_cast<size_t>(tg.flop_chance_nid) * nf_c;

        d2_gather_flop_to_turns_kernel<<<dim3(grid_t, T), 256>>>(
            nt_s, t_nodes, im.d_canon_t2f, im.d_f_rh + c_off, im.d_f_ro + c_off,
            im.d_t_rh, im.d_t_ro);

        for (size_t aid = 0; aid < tg.turn_tree.action_nodes.size(); ++aid) {
          int32_t nid = tg.turn_tree.action_nodes[aid];
          const TreeNode& node = tg.turn_tree.nodes[nid];
          int32_t off = tg.turn_tree.node_edge_offset[aid];
          d2_forward_bf16_kernel<<<dim3(grid_t, T), 256>>>(
              nt_s, node.num_actions, t_nodes, t_edges, nid, off, (node.player == tr) ? 1 : 0, w_t,
              tg.d_t_reg, tg.d_t_lir, tg.d_t_cum, im.d_t_cur, tg.d_t_children + off,
              im.d_t_rh, im.d_t_ro);
        }

        int nlf = static_cast<int>(tg.turn_tree.showdown_nodes.size());
        if (nlf > 0) {
          d2_turn_leaf_cfvnet_plo4_kernel<<<T * nlf, 1024, kTurnSmem>>>(
              nlf, t_nodes, nt_s, tr, im.d_t_packed_all, im.d_t_rank_offsets, im.d_t_rank_starts,
              im.d_t_num_ranks, im.d_t_strength_all, tg.d_t_leaf_ids, tg.d_t_leaf_hn,
              tg.d_t_leaf_ht, tg.d_t_leaf_spr, im.d_w1, im.d_b1, im.d_w2, im.b2, im.hidden_dim,
              im.d_t_ro, im.d_t_cfv);
        }

        int ntf = static_cast<int>(tg.turn_tree.fold_nodes.size());
        if (ntf > 0) {
          d2_turn_fold_plo4_kernel<<<T * ntf, 1024, kTurnSmem>>>(
              ntf, t_nodes, nt_s, im.d_t_packed_all, im.d_t_active_n,
              tg.d_t_fold_ids, tg.d_t_fold_pay[tr], im.d_t_ro, im.d_t_cfv);
        }

        for (int aid = static_cast<int>(tg.turn_tree.action_nodes.size()) - 1; aid >= 0; --aid) {
          int32_t nid = tg.turn_tree.action_nodes[aid];
          const TreeNode& node = tg.turn_tree.nodes[nid];
          int32_t off = tg.turn_tree.node_edge_offset[aid];
          d2_backward_bf16_kernel<<<dim3(grid_t, T), 256>>>(
              nt_s, node.num_actions, t_nodes, t_edges, nid, off, (node.player == tr) ? 1 : 0,
              im.d_t_cur, tg.d_t_reg, tg.d_t_lir, tg.d_t_children + off, im.d_t_cfv);
        }

        cudaMemset(im.d_f_cfv + c_off, 0, nf_c * 4);
        d2_scatter_turns_to_flop_kernel<<<dim3(grid_t, kFlopRemaining), 256>>>(
            nt_s, t_nodes, turn_chance_scale, im.d_full_to_canon, im.d_full_scatter_f_idx,
            im.d_t_cfv, im.d_f_cfv + c_off);
      }

      for (int aid = static_cast<int>(im.flop_tree.action_nodes.size()) - 1; aid >= 0; --aid) {
        int32_t nid = im.flop_tree.action_nodes[aid];
        const TreeNode& node = im.flop_tree.nodes[nid];
        int32_t off = im.flop_tree.node_edge_offset[aid];
        d2_backward_bf16_kernel<<<dim3(grid_f, 1), 256>>>(
            nf_c, node.num_actions, static_cast<int>(im.flop_tree.nodes.size()),
            im.flop_tree.total_action_edges, nid, off, (node.player == tr) ? 1 : 0,
            im.d_f_cur, im.d_f_reg, im.d_f_lir, im.d_f_children + off, im.d_f_cfv);
      }
      cudaMemcpy(im.d_root_cfv[tr], im.d_f_cfv, static_cast<size_t>(nf_c) * sizeof(float),
                 cudaMemcpyDeviceToDevice);
    }
  }
}

void CudaPlo4Depth2FlopSolver::sync() {
  cuda_check(cudaDeviceSynchronize(), "CudaPlo4Depth2FlopSolver sync");
}

void CudaPlo4Depth2FlopSolver::set_root_ranges(std::span<const float> oop_flop_full,
                                               std::span<const float> ip_flop_full) {
  auto& im = *impl_;
  std::vector<float> act_oop(static_cast<size_t>(im.n_flop));
  std::vector<float> act_ip(static_cast<size_t>(im.n_flop));
  for (int i = 0; i < im.n_flop; ++i) {
    int32_t full_idx = im.active_to_full[static_cast<size_t>(i)];
    act_oop[static_cast<size_t>(i)] = oop_flop_full[static_cast<size_t>(full_idx)];
    act_ip[static_cast<size_t>(i)] = ip_flop_full[static_cast<size_t>(full_idx)];
  }
  cuda_check(cudaMemcpy(im.d_f_init[0], act_oop.data(),
                        static_cast<size_t>(im.n_flop) * sizeof(float), cudaMemcpyHostToDevice),
             "set_root_ranges oop");
  cuda_check(cudaMemcpy(im.d_f_init[1], act_ip.data(),
                        static_cast<size_t>(im.n_flop) * sizeof(float), cudaMemcpyHostToDevice),
             "set_root_ranges ip");
}

void CudaPlo4Depth2FlopSolver::get_last_root_cfvs(std::vector<float>& out_oop_full,
                                                  std::vector<float>& out_ip_full) const {
  const auto& im = *impl_;
  cuda_check(cudaDeviceSynchronize(), "sync before get_last_root_cfvs");
  std::vector<float> r0(static_cast<size_t>(im.n_flop));
  std::vector<float> r1(static_cast<size_t>(im.n_flop));
  cuda_check(cudaMemcpy(r0.data(), im.d_root_cfv[0],
                        static_cast<size_t>(im.n_flop) * sizeof(float), cudaMemcpyDeviceToHost),
             "dl rcfv0");
  cuda_check(cudaMemcpy(r1.data(), im.d_root_cfv[1],
                        static_cast<size_t>(im.n_flop) * sizeof(float), cudaMemcpyDeviceToHost),
             "dl rcfv1");
  out_oop_full.assign(kNumPlo4FlopCombos, 0.0f);
  out_ip_full.assign(kNumPlo4FlopCombos, 0.0f);
  for (int i = 0; i < im.n_flop; ++i) {
    int32_t full_idx = im.active_to_full[static_cast<size_t>(i)];
    out_oop_full[static_cast<size_t>(full_idx)] = r0[static_cast<size_t>(i)];
    out_ip_full[static_cast<size_t>(full_idx)] = r1[static_cast<size_t>(i)];
  }
}

bool CudaPlo4Depth2FlopSolver::save_checkpoint(const std::string& path, bool include_cum) const {
  const auto& im = *impl_;
  cuda_check(cudaDeviceSynchronize(), "sync before save_checkpoint");
  std::ofstream ofs(path, std::ios::binary);
  if (!ofs) return false;

  uint32_t magic = 0x4432434B;  // "D2CK"
  int32_t iter = im.iter;
  int32_t nf = im.n_flop;
  int32_t nt = im.n_turn_stride;
  int32_t t_cnt = im.num_canon_turns;
  int32_t ng = static_cast<int32_t>(im.turn_groups.size());
  int32_t flags = include_cum ? 1 : 0;
  ofs.write(reinterpret_cast<const char*>(&magic), 4);
  ofs.write(reinterpret_cast<const char*>(&iter), 4);
  ofs.write(reinterpret_cast<const char*>(&nf), 4);
  ofs.write(reinterpret_cast<const char*>(&nt), 4);
  ofs.write(reinterpret_cast<const char*>(&t_cnt), 4);
  ofs.write(reinterpret_cast<const char*>(&ng), 4);
  ofs.write(reinterpret_cast<const char*>(&flags), 4);

  auto write_gpu = [&](const void* d_ptr, size_t bytes) {
    std::vector<char> buf(bytes);
    cuda_check(cudaMemcpy(buf.data(), d_ptr, bytes, cudaMemcpyDeviceToHost), "ckpt dl");
    ofs.write(buf.data(), static_cast<std::streamsize>(bytes));
  };

  size_t f_elems = static_cast<size_t>(im.flop_tree.total_action_edges) * im.n_flop;
  if (f_elems > 0) {
    write_gpu(im.d_f_reg, f_elems * sizeof(__nv_bfloat16));
    write_gpu(im.d_f_lir, f_elems * sizeof(__nv_bfloat16));
    if (include_cum) write_gpu(im.d_f_cum, f_elems * sizeof(float));
  }

  for (const auto& tg : im.turn_groups) {
    size_t t_elems = static_cast<size_t>(im.num_canon_turns) * tg.turn_tree.total_action_edges *
                     im.n_turn_stride;
    if (t_elems == 0) continue;
    write_gpu(tg.d_t_reg, t_elems * sizeof(__nv_bfloat16));
    write_gpu(tg.d_t_lir, t_elems * sizeof(__nv_bfloat16));
    if (include_cum) write_gpu(tg.d_t_cum, t_elems * sizeof(float));
  }
  return ofs.good();
}

bool CudaPlo4Depth2FlopSolver::load_checkpoint(const std::string& path) {
  auto& im = *impl_;
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) return false;

  uint32_t magic = 0;
  int32_t iter = 0, nf = 0, nt = 0, t_cnt = 0, ng = 0, flags = 0;
  ifs.read(reinterpret_cast<char*>(&magic), 4);
  ifs.read(reinterpret_cast<char*>(&iter), 4);
  ifs.read(reinterpret_cast<char*>(&nf), 4);
  ifs.read(reinterpret_cast<char*>(&nt), 4);
  ifs.read(reinterpret_cast<char*>(&t_cnt), 4);
  ifs.read(reinterpret_cast<char*>(&ng), 4);
  ifs.read(reinterpret_cast<char*>(&flags), 4);
  if (!ifs || magic != 0x4432434B || nf != im.n_flop || nt != im.n_turn_stride ||
      t_cnt != im.num_canon_turns || ng != static_cast<int32_t>(im.turn_groups.size())) {
    return false;
  }
  const bool has_cum = (flags & 1) != 0;

  auto read_gpu = [&](void* d_ptr, size_t bytes) -> bool {
    std::vector<char> buf(bytes);
    ifs.read(buf.data(), static_cast<std::streamsize>(bytes));
    if (!ifs) return false;
    cuda_check(cudaMemcpy(d_ptr, buf.data(), bytes, cudaMemcpyHostToDevice), "ckpt ul");
    return true;
  };

  size_t f_elems = static_cast<size_t>(im.flop_tree.total_action_edges) * im.n_flop;
  if (f_elems > 0) {
    if (!read_gpu(im.d_f_reg, f_elems * sizeof(__nv_bfloat16))) return false;
    if (!read_gpu(im.d_f_lir, f_elems * sizeof(__nv_bfloat16))) return false;
    if (has_cum) {
      if (!read_gpu(im.d_f_cum, f_elems * sizeof(float))) return false;
    }
  }

  for (auto& tg : im.turn_groups) {
    size_t t_elems = static_cast<size_t>(im.num_canon_turns) * tg.turn_tree.total_action_edges *
                     im.n_turn_stride;
    if (t_elems == 0) continue;
    if (!read_gpu(tg.d_t_reg, t_elems * sizeof(__nv_bfloat16))) return false;
    if (!read_gpu(tg.d_t_lir, t_elems * sizeof(__nv_bfloat16))) return false;
    if (has_cum) {
      if (!read_gpu(tg.d_t_cum, t_elems * sizeof(float))) return false;
    }
  }
  im.iter = iter;
  return true;
}

std::vector<float> CudaPlo4Depth2FlopSolver::get_flop_average_strategy() const {
  const auto& im = *impl_;
  size_t total = static_cast<size_t>(im.flop_tree.total_action_edges) * im.n_flop;
  std::vector<float> cum(total);
  cuda_check(cudaMemcpy(cum.data(), im.d_f_cum, total * 4, cudaMemcpyDeviceToHost), "dl d2_fcum");
  std::vector<float> avg(total, 0.0f);
  for (size_t aid = 0; aid < im.flop_tree.action_nodes.size(); ++aid) {
    const TreeNode& node = im.flop_tree.nodes[im.flop_tree.action_nodes[aid]];
    int na = node.num_actions;
    size_t base = static_cast<size_t>(im.flop_tree.node_edge_offset[aid]) * im.n_flop;
    float inv_a = 1.0f / static_cast<float>(na);
    for (int h = 0; h < im.n_flop; ++h) {
      float sum = 0.0f;
      for (int a = 0; a < na; ++a) sum += cum[base + static_cast<size_t>(a) * im.n_flop + h];
      if (sum > 1e-20f) {
        for (int a = 0; a < na; ++a)
          avg[base + static_cast<size_t>(a) * im.n_flop + h] =
              cum[base + static_cast<size_t>(a) * im.n_flop + h] / sum;
      } else {
        for (int a = 0; a < na; ++a) avg[base + static_cast<size_t>(a) * im.n_flop + h] = inv_a;
      }
    }
  }
  return avg;
}

int CudaPlo4Depth2FlopSolver::num_active_flop_combos() const noexcept { return impl_->n_flop; }
int CudaPlo4Depth2FlopSolver::num_canonical_turns() const noexcept { return impl_->num_canon_turns; }
int CudaPlo4Depth2FlopSolver::iteration() const noexcept { return impl_->iter; }
size_t CudaPlo4Depth2FlopSolver::vram_bytes() const noexcept { return impl_->total_vram; }

}  // namespace solver
