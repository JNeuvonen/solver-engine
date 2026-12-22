#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "solver_engine/cards.hpp"
#include "solver_engine/game_tree.hpp"
#include "solver_engine/hand_eval.hpp"
#include "solver_engine/isomorphism.hpp"

namespace {

using namespace solver;

constexpr int kFlopRem = 49;
constexpr int kTurnRem = 48;
constexpr int kNumPlo5FlopCombos = 1906884;  // C(49, 5)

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
__device__ __forceinline__ int d_colex4(int c0, int c1, int c2, int c3) {
  return c0 + ((c1 * (c1 - 1)) >> 1) + ((c2 * (c2 - 1) * (c2 - 2)) / 6) +
         static_cast<int>((static_cast<int64_t>(c3) * (c3 - 1) * (c3 - 2) * (c3 - 3)) / 24);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
  }
  return val;
}

// 5 cards packed into 30 bits (6 bits per card, sorted c0 < c1 < c2 < c3 < c4).
__host__ __device__ __forceinline__ uint32_t pack5(int c0, int c1, int c2, int c3, int c4) {
  return static_cast<uint32_t>(c0) | (static_cast<uint32_t>(c1) << 6) |
         (static_cast<uint32_t>(c2) << 12) | (static_cast<uint32_t>(c3) << 18) |
         (static_cast<uint32_t>(c4) << 24);
}

inline int32_t colex5(int c0, int c1, int c2, int c3, int c4) noexcept {
  return c0 + choose(c1, 2) + choose(c2, 3) + choose(c3, 4) + choose(c4, 5);
}

SuitPerm invert_perm(const SuitPerm& p) noexcept {
  SuitPerm inv{};
  for (int i = 0; i < 4; ++i) inv[p[i]] = static_cast<uint8_t>(i);
  return inv;
}

int32_t permute_plo5_flop_combo(uint32_t pk, const std::array<int8_t, kFlopRem>& lp) noexcept {
  int a[5] = {lp[pk & 63], lp[(pk >> 6) & 63], lp[(pk >> 12) & 63], lp[(pk >> 18) & 63],
              lp[(pk >> 24) & 63]};
  std::sort(a, a + 5);
  return colex5(a[0], a[1], a[2], a[3], a[4]);
}

__global__ void p5_forward_bf16_kernel(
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

__global__ void p5_backward_bf16_kernel(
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

__global__ void p5_gather_flop_to_turns_kernel(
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

__global__ void p5_scatter_turns_to_flop_kernel(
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

constexpr int kR1Groups = 8;
constexpr int kFlopSmemFloats = 1 + 49 + (kR1Groups * 49) + 1176 + 18424;   // 80.1 KB
constexpr int kTurnSmemFloats = 1 + 48 + (kR1Groups * 48) + 1128 + 17296;   // 75.4 KB
constexpr int kFlopR4Size = 211876;  // C(49, 4) = 847 KB (L2-resident!)
constexpr int kTurnR4Size = 194580;  // C(48, 4) = 778 KB (L2-resident!)

__device__ __forceinline__ void p5_accum_hand(
    uint32_t p, float w, float* my_r1, float* r2, float* r3, float* r4) {
  const int c0 = p & 63, c1 = (p >> 6) & 63, c2 = (p >> 12) & 63, c3 = (p >> 18) & 63,
            c4 = (p >> 24) & 63;
  atomicAdd(&my_r1[c0], w); atomicAdd(&my_r1[c1], w); atomicAdd(&my_r1[c2], w);
  atomicAdd(&my_r1[c3], w); atomicAdd(&my_r1[c4], w);

  atomicAdd(&r2[d_colex2(c0, c1)], w); atomicAdd(&r2[d_colex2(c0, c2)], w);
  atomicAdd(&r2[d_colex2(c0, c3)], w); atomicAdd(&r2[d_colex2(c0, c4)], w);
  atomicAdd(&r2[d_colex2(c1, c2)], w); atomicAdd(&r2[d_colex2(c1, c3)], w);
  atomicAdd(&r2[d_colex2(c1, c4)], w); atomicAdd(&r2[d_colex2(c2, c3)], w);
  atomicAdd(&r2[d_colex2(c2, c4)], w); atomicAdd(&r2[d_colex2(c3, c4)], w);

  atomicAdd(&r3[d_colex3(c0, c1, c2)], w); atomicAdd(&r3[d_colex3(c0, c1, c3)], w);
  atomicAdd(&r3[d_colex3(c0, c1, c4)], w); atomicAdd(&r3[d_colex3(c0, c2, c3)], w);
  atomicAdd(&r3[d_colex3(c0, c2, c4)], w); atomicAdd(&r3[d_colex3(c0, c3, c4)], w);
  atomicAdd(&r3[d_colex3(c1, c2, c3)], w); atomicAdd(&r3[d_colex3(c1, c2, c4)], w);
  atomicAdd(&r3[d_colex3(c1, c3, c4)], w); atomicAdd(&r3[d_colex3(c2, c3, c4)], w);

  atomicAdd(&r4[d_colex4(c0, c1, c2, c3)], w);
  atomicAdd(&r4[d_colex4(c0, c1, c2, c4)], w);
  atomicAdd(&r4[d_colex4(c0, c1, c3, c4)], w);
  atomicAdd(&r4[d_colex4(c0, c2, c3, c4)], w);
  atomicAdd(&r4[d_colex4(c1, c2, c3, c4)], w);
}

__device__ __forceinline__ float p5_query_hand(
    uint32_t p, float r0, const float* r1, const float* r2, const float* r3, const float* r4) {
  const int c0 = p & 63, c1 = (p >> 6) & 63, c2 = (p >> 12) & 63, c3 = (p >> 18) & 63,
            c4 = (p >> 24) & 63;
  const float s1 = r1[c0] + r1[c1] + r1[c2] + r1[c3] + r1[c4];
  const float s2 = r2[d_colex2(c0, c1)] + r2[d_colex2(c0, c2)] + r2[d_colex2(c0, c3)] +
                   r2[d_colex2(c0, c4)] + r2[d_colex2(c1, c2)] + r2[d_colex2(c1, c3)] +
                   r2[d_colex2(c1, c4)] + r2[d_colex2(c2, c3)] + r2[d_colex2(c2, c4)] +
                   r2[d_colex2(c3, c4)];
  const float s3 = r3[d_colex3(c0, c1, c2)] + r3[d_colex3(c0, c1, c3)] + r3[d_colex3(c0, c1, c4)] +
                   r3[d_colex3(c0, c2, c3)] + r3[d_colex3(c0, c2, c4)] + r3[d_colex3(c0, c3, c4)] +
                   r3[d_colex3(c1, c2, c3)] + r3[d_colex3(c1, c2, c4)] + r3[d_colex3(c1, c3, c4)] +
                   r3[d_colex3(c2, c3, c4)];
  const float s4 = r4[d_colex4(c0, c1, c2, c3)] + r4[d_colex4(c0, c1, c2, c4)] +
                   r4[d_colex4(c0, c1, c3, c4)] + r4[d_colex4(c0, c2, c3, c4)] +
                   r4[d_colex4(c1, c2, c3, c4)];
  return r0 - s1 + s2 - s3 + s4;
}

__global__ void p5_flop_fold_kernel(int n_flop, const uint32_t* __restrict__ packed,
                                    const int32_t* __restrict__ fold_ids,
                                    const float* __restrict__ fold_payoffs,
                                    const float* __restrict__ opp_all,
                                    float* __restrict__ r4_scratch_all,
                                    float* __restrict__ cfv_all) {
  extern __shared__ float smem[];
  float* r0 = smem;
  float* r1 = smem + 1;
  float* r1_sub = smem + 50;
  float* r2 = r1_sub + (kR1Groups * 49);
  float* r3 = r2 + 1176;

  const int f = blockIdx.x;
  const int32_t nid = fold_ids[f];
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int lane = tid & 31;
  const int r1_grp = (tid >> 7) & (kR1Groups - 1);
  float* my_r1 = r1_sub + r1_grp * 49;
  float* r4 = r4_scratch_all + static_cast<size_t>(f) * kFlopR4Size;

  const float* __restrict__ opp = opp_all + static_cast<size_t>(nid) * n_flop;
  float* __restrict__ cfv = cfv_all + static_cast<size_t>(nid) * n_flop;

  for (int i = tid; i < kFlopSmemFloats; i += bdim) smem[i] = 0.0f;
  for (int i = tid; i < kFlopR4Size; i += bdim) r4[i] = 0.0f;
  __syncthreads();

  float local_r0 = 0.0f;
  for (int s = tid; s < n_flop; s += bdim) {
    const float w = opp[s];
    if (w != 0.0f) {
      local_r0 += w;
      p5_accum_hand(packed[s], w, my_r1, r2, r3, r4);
    }
  }
  local_r0 = warp_reduce_sum(local_r0);
  if (lane == 0 && local_r0 != 0.0f) atomicAdd(r0, local_r0);
  __syncthreads();

  if (tid < 49) {
    float sum = 0.0f;
    for (int k = 0; k < kR1Groups; ++k) sum += r1_sub[k * 49 + tid];
    r1[tid] = sum;
  }
  __syncthreads();

  const float pay = fold_payoffs[f];
  const float r0v = *r0;
  for (int s = tid; s < n_flop; s += bdim) {
    cfv[s] = pay * (p5_query_hand(packed[s], r0v, r1, r2, r3, r4) - opp[s]);
  }
}

__global__ void p5_turn_fold_kernel(int num_fold, int t_num_nodes, int n_turn_stride,
                                    const uint32_t* __restrict__ packed_all,
                                    const int32_t* __restrict__ active_n_per_turn,
                                    const int32_t* __restrict__ fold_ids,
                                    const float* __restrict__ fold_payoffs,
                                    const float* __restrict__ opp_all,
                                    float* __restrict__ r4_scratch_all,
                                    float* __restrict__ cfv_all) {
  extern __shared__ float smem[];
  float* r0 = smem;
  float* r1 = smem + 1;
  float* r1_sub = smem + 49;
  float* r2 = r1_sub + (kR1Groups * 48);
  float* r3 = r2 + 1128;

  const int ct = blockIdx.x / num_fold;
  const int f = blockIdx.x % num_fold;
  const int32_t nid = fold_ids[f];
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int lane = tid & 31;
  const int r1_grp = (tid >> 7) & (kR1Groups - 1);
  float* my_r1 = r1_sub + r1_grp * 48;
  float* r4 = r4_scratch_all + static_cast<size_t>(blockIdx.x) * kTurnR4Size;

  const int active_n = active_n_per_turn[ct];
  const uint32_t* __restrict__ packed = packed_all + static_cast<size_t>(ct) * n_turn_stride;
  const size_t node_off = (static_cast<size_t>(ct) * t_num_nodes + nid) * n_turn_stride;
  const float* __restrict__ opp = opp_all + node_off;
  float* __restrict__ cfv = cfv_all + node_off;

  for (int i = tid; i < kTurnSmemFloats; i += bdim) smem[i] = 0.0f;
  for (int i = tid; i < kTurnR4Size; i += bdim) r4[i] = 0.0f;
  __syncthreads();

  float local_r0 = 0.0f;
  for (int s = tid; s < active_n; s += bdim) {
    const float w = opp[s];
    if (w != 0.0f) {
      local_r0 += w;
      p5_accum_hand(packed[s], w, my_r1, r2, r3, r4);
    }
  }
  local_r0 = warp_reduce_sum(local_r0);
  if (lane == 0 && local_r0 != 0.0f) atomicAdd(r0, local_r0);
  __syncthreads();

  if (tid < 48) {
    float sum = 0.0f;
    for (int k = 0; k < kR1Groups; ++k) sum += r1_sub[k * 48 + tid];
    r1[tid] = sum;
  }
  __syncthreads();

  const float pay = fold_payoffs[f];
  const float r0v = *r0;
  for (int s = tid; s < active_n; s += bdim) {
    cfv[s] = pay * (p5_query_hand(packed[s], r0v, r1, r2, r3, r4) - opp[s]);
  }
}

__global__ void p5_turn_leaf_kernel(
    int num_leaves, int t_num_nodes, int n_turn_stride,
    const uint32_t* __restrict__ packed_all,
    const int32_t* __restrict__ rank_offsets_all,
    const int32_t* __restrict__ rank_starts,
    const int32_t* __restrict__ num_ranks_all,
    const int32_t* __restrict__ leaf_ids,
    const float* __restrict__ leaf_hn,
    const float* __restrict__ leaf_ht,
    const float* __restrict__ opp_all,
    float* __restrict__ r4_scratch_all,
    float* __restrict__ cfv_all) {
  extern __shared__ float smem[];
  float* r0 = smem;
  float* r1 = smem + 1;
  float* r1_sub = smem + 49;
  float* r2 = r1_sub + (kR1Groups * 48);
  float* r3 = r2 + 1128;

  const int ct = blockIdx.x / num_leaves;
  const int lf = blockIdx.x % num_leaves;
  const int32_t nid = leaf_ids[lf];
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int lane = tid & 31;
  const int r1_grp = (tid >> 7) & (kR1Groups - 1);
  float* my_r1 = r1_sub + r1_grp * 48;
  float* r4 = r4_scratch_all + static_cast<size_t>(blockIdx.x) * kTurnR4Size;

  const uint32_t* __restrict__ packed = packed_all + static_cast<size_t>(ct) * n_turn_stride;
  const int32_t* __restrict__ ro = rank_offsets_all + rank_starts[ct];
  const int num_ranks = num_ranks_all[ct];
  const int active_n = ro[num_ranks];

  const size_t node_off = (static_cast<size_t>(ct) * t_num_nodes + nid) * n_turn_stride;
  const float* __restrict__ opp = opp_all + node_off;
  float* __restrict__ cfv = cfv_all + node_off;

  for (int i = tid; i < kTurnSmemFloats; i += bdim) smem[i] = 0.0f;
  for (int i = tid; i < kTurnR4Size; i += bdim) r4[i] = 0.0f;
  __syncthreads();

  for (int g = 0; g < num_ranks; ++g) {
    const int beg = ro[g];
    const int end = ro[g + 1];
    const float r0_pre = *r0;
    for (int s = beg + tid; s < end; s += bdim) {
      cfv[s] = p5_query_hand(packed[s], r0_pre, r1, r2, r3, r4);
    }
    __syncthreads();

    float local_r0 = 0.0f;
    for (int s = beg + tid; s < end; s += bdim) {
      const float w = opp[s];
      if (w != 0.0f) {
        local_r0 += w;
        p5_accum_hand(packed[s], w, my_r1, r2, r3, r4);
      }
    }
    local_r0 = warp_reduce_sum(local_r0);
    if (lane == 0 && local_r0 != 0.0f) atomicAdd(r0, local_r0);
    __syncthreads();

    if (tid < 48) {
      float sum = 0.0f;
      for (int k = 0; k < kR1Groups; ++k) sum += r1_sub[k * 48 + tid];
      r1[tid] = sum;
    }
    __syncthreads();

    const float r0_post = *r0;
    for (int s = beg + tid; s < end; s += bdim) {
      cfv[s] += p5_query_hand(packed[s], r0_post, r1, r2, r3, r4) - opp[s];
    }
    __syncthreads();
  }

  const float c_disj = leaf_hn[lf];
  const float c_ev = leaf_ht[lf];
  const float r0_all = *r0;
  for (int s = tid; s < active_n; s += bdim) {
    const float d_all = p5_query_hand(packed[s], r0_all, r1, r2, r3, r4) - opp[s];
    const float wl = cfv[s] - d_all;
    cfv[s] = c_disj * d_all + c_ev * wl;
  }
}

// Heuristic PLO5 preflop hand strength score (suit-symmetric!) for building realistic
// 6-max / HU BTN (~40%) and BB (~30%) SRP preflop ranges.
int plo5_hand_score(const std::array<Card, 5>& h) {
  int r[5], s[5];
  int suit_cnt[4] = {0, 0, 0, 0};
  int rank_cnt[13] = {0};
  for (int i = 0; i < 5; ++i) {
    r[i] = card_rank(h[i]);
    s[i] = card_suit(h[i]);
    suit_cnt[s[i]]++;
    rank_cnt[r[i]]++;
  }
  int sc = 0;
  // Suitedness (double-suited & nut-suited huge in PLO5)
  int pairs_of_suits = 0;
  for (int su = 0; su < 4; ++su) {
    if (suit_cnt[su] == 2) {
      pairs_of_suits++;
      int hi = -1;
      for (int i = 0; i < 5; ++i) if (s[i] == su) hi = std::max(hi, r[i]);
      sc += 18 + hi * 2;
    } else if (suit_cnt[su] == 3) {
      sc += 6;
    }
  }
  if (pairs_of_suits == 2) sc += 25;
  // Pairs (AA/KK/QQ huge; trips/quads penalized)
  for (int rk = 0; rk < 13; ++rk) {
    if (rank_cnt[rk] == 2) sc += 15 + rk * 4;
    else if (rank_cnt[rk] == 3) sc -= 25;
    else if (rank_cnt[rk] >= 4) sc -= 60;
  }
  // Connectivity (count adjacent / 1-gap distinct ranks)
  int uniq[5], nu = 0;
  for (int rk = 0; rk < 13; ++rk) if (rank_cnt[rk] > 0) uniq[nu++] = rk;
  for (int i = 0; i + 1 < nu; ++i) {
    int gap = uniq[i + 1] - uniq[i];
    if (gap == 1) sc += 14;
    else if (gap == 2) sc += 7;
  }
  // High-card value
  sc += r[4] * 2 + r[3];
  return sc;
}

}  // namespace

int main(int argc, char** argv) {
  int iters = 30;
  int flop_raises = 0;
  double btn_pct = 0.40;
  double bb_pct = 0.30;
  std::string board_str = "KsJd7s";

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--iters" && i + 1 < argc) iters = std::stoi(argv[++i]);
    else if (a == "--flop-raises" && i + 1 < argc) flop_raises = std::stoi(argv[++i]);
    else if (a == "--btn-pct" && i + 1 < argc) btn_pct = std::stod(argv[++i]);
    else if (a == "--bb-pct" && i + 1 < argc) bb_pct = std::stod(argv[++i]);
    else if (a == "--board" && i + 1 < argc) board_str = argv[++i];
  }

  auto t0 = std::chrono::steady_clock::now();
  std::array<Card, 3> flop_board = {parse_card(board_str.substr(0, 2)),
                                    parse_card(board_str.substr(2, 2)),
                                    parse_card(board_str.substr(4, 2))};

  std::array<int8_t, kDeckSize> card_to_floc{};
  card_to_floc.fill(-1);
  std::array<Card, kFlopRem> floc_to_card{};
  CardMask fmask = card_bit(flop_board[0]) | card_bit(flop_board[1]) | card_bit(flop_board[2]);
  int loc = 0;
  for (Card c = 0; c < kDeckSize; ++c) {
    if (!(fmask & card_bit(c))) {
      card_to_floc[c] = static_cast<int8_t>(loc);
      floc_to_card[loc++] = c;
    }
  }

  // 1. Score all 1,906,884 PLO5 flop combos and build realistic suit-symmetric BTN/BB SRP ranges.
  std::vector<int> scores(kNumPlo5FlopCombos);
  int32_t fidx = 0;
  for (int c4 = 4; c4 < kFlopRem; ++c4)
    for (int c3 = 3; c3 < c4; ++c3)
      for (int c2 = 2; c2 < c3; ++c2)
        for (int c1 = 1; c1 < c2; ++c1)
          for (int c0 = 0; c0 < c1; ++c0) {
            scores[fidx++] = plo5_hand_score(
                {floc_to_card[c0], floc_to_card[c1], floc_to_card[c2], floc_to_card[c3],
                 floc_to_card[c4]});
          }

  std::vector<int> sorted_sc = scores;
  std::sort(sorted_sc.begin(), sorted_sc.end());
  int btn_thresh = sorted_sc[static_cast<size_t>((1.0 - btn_pct) * kNumPlo5FlopCombos)];
  int bb_lo = sorted_sc[static_cast<size_t>((1.0 - bb_pct - 0.08) * kNumPlo5FlopCombos)];
  int bb_hi = sorted_sc[static_cast<size_t>((1.0 - 0.08) * kNumPlo5FlopCombos)];  // top 8% 3-bet

  std::vector<int32_t> full_to_act(kNumPlo5FlopCombos, -1);
  std::vector<uint32_t> act_flop_packed;
  std::vector<float> act_oop, act_ip;
  act_flop_packed.reserve(1000000);
  fidx = 0;
  int oop_cnt = 0, ip_cnt = 0;
  for (int c4 = 4; c4 < kFlopRem; ++c4)
    for (int c3 = 3; c3 < c4; ++c3)
      for (int c2 = 2; c2 < c3; ++c2)
        for (int c1 = 1; c1 < c2; ++c1)
          for (int c0 = 0; c0 < c1; ++c0) {
            int sc = scores[fidx];
            float w_ip = (sc >= btn_thresh) ? 1.0f : 0.0f;
            float w_oop = (sc >= bb_lo && sc < bb_hi) ? 1.0f : 0.0f;
            if (w_ip > 0.0f || w_oop > 0.0f) {
              full_to_act[fidx] = static_cast<int32_t>(act_flop_packed.size());
              act_flop_packed.push_back(pack5(c0, c1, c2, c3, c4));
              act_oop.push_back(w_oop);
              act_ip.push_back(w_ip);
              if (w_oop > 0.0f) ++oop_cnt;
              if (w_ip > 0.0f) ++ip_cnt;
            }
            ++fidx;
          }
  const int n_flop = static_cast<int>(act_flop_packed.size());

  // 2. Lossless canonical turn isomorphism (our heuristic range is 100% S_4 suit-symmetric!).
  auto crun = build_canonical_runouts(flop_board);
  const int num_canon_turns = static_cast<int>(crun.canonical_cards.size());
  std::vector<int32_t> canon_floc_turn(num_canon_turns);
  for (int ct = 0; ct < num_canon_turns; ++ct)
    canon_floc_turn[ct] = card_to_floc[crun.canonical_cards[ct]];
  std::array<int32_t, kFlopRem> full_to_canon{};
  std::array<SuitPerm, kFlopRem> full_to_inv_perm{};
  for (int t = 0; t < kFlopRem; ++t) {
    Card tc = floc_to_card[t];
    full_to_canon[t] = crun.card_to_canon[tc];
    full_to_inv_perm[t] = invert_perm(crun.card_to_perm[tc]);
  }

  // 3. Build rank-sorted turn layouts for each canonical turn (exact 4-card board eval over all 10 hole pairs!).
  constexpr int kTurnTriples[4][3] = {{0, 1, 2}, {0, 1, 3}, {0, 2, 3}, {1, 2, 3}};
  struct CanonTurnLayout {
    std::vector<uint32_t> sorted_packed;
    std::vector<int32_t> sorted_to_act_flop;
    std::vector<int32_t> rank_offsets;
    int num_ranks = 0;
  };
  std::vector<CanonTurnLayout> layouts(num_canon_turns);
  int max_turn_n = 0;

  for (int ct = 0; ct < num_canon_turns; ++ct) {
    const int t_floc = canon_floc_turn[ct];
    const Card t_card = floc_to_card[t_floc];
    std::array<Card, 4> tboard = {flop_board[0], flop_board[1], flop_board[2], t_card};

    std::array<Card, kTurnRem> tloc_to_card{};
    int tl = 0;
    for (int fl = 0; fl < kFlopRem; ++fl)
      if (fl != t_floc) tloc_to_card[tl++] = floc_to_card[fl];

    std::array<uint32_t, 1128> pair_sc{};
    int pidx = 0;
    for (int c1 = 1; c1 < kTurnRem; ++c1) {
      for (int c0 = 0; c0 < c1; ++c0) {
        uint32_t best = 0;
        for (const auto& tr : kTurnTriples)
          best = std::max(best, eval_5cards(tloc_to_card[c0], tloc_to_card[c1],
                                            tboard[tr[0]], tboard[tr[1]], tboard[tr[2]]));
        pair_sc[pidx++] = best;
      }
    }

    auto map_fl = [&](int fl) { return (fl < t_floc) ? fl : (fl - 1); };
    std::vector<uint32_t> raw_sc, raw_pk;
    std::vector<int32_t> raw_fidx;
    raw_sc.reserve(n_flop); raw_pk.reserve(n_flop); raw_fidx.reserve(n_flop);

    for (int i = 0; i < n_flop; ++i) {
      uint32_t p = act_flop_packed[i];
      int f0 = p & 63, f1 = (p >> 6) & 63, f2 = (p >> 12) & 63, f3 = (p >> 18) & 63,
          f4 = (p >> 24) & 63;
      if (f0 == t_floc || f1 == t_floc || f2 == t_floc || f3 == t_floc || f4 == t_floc) continue;
      int t0 = map_fl(f0), t1 = map_fl(f1), t2 = map_fl(f2), t3 = map_fl(f3), t4 = map_fl(f4);
      uint32_t sc = std::max({pair_sc[colex2(t0, t1)], pair_sc[colex2(t0, t2)],
                              pair_sc[colex2(t0, t3)], pair_sc[colex2(t0, t4)],
                              pair_sc[colex2(t1, t2)], pair_sc[colex2(t1, t3)],
                              pair_sc[colex2(t1, t4)], pair_sc[colex2(t2, t3)],
                              pair_sc[colex2(t2, t4)], pair_sc[colex2(t3, t4)]});
      raw_sc.push_back(sc);
      raw_pk.push_back(pack5(t0, t1, t2, t3, t4));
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
      uint16_t r = static_cast<uint16_t>(
          std::lower_bound(uniq.begin(), uniq.end(), raw_sc[i]) - uniq.begin());
      dr[i] = r;
      ++L.rank_offsets[r + 1];
    }
    for (int r = 0; r < L.num_ranks; ++r) L.rank_offsets[r + 1] += L.rank_offsets[r];
    std::vector<int32_t> wp = L.rank_offsets;
    L.sorted_packed.resize(tn);
    L.sorted_to_act_flop.resize(tn);
    for (int i = 0; i < tn; ++i) {
      int32_t dst = wp[dr[i]]++;
      L.sorted_packed[dst] = raw_pk[i];
      L.sorted_to_act_flop[dst] = raw_fidx[i];
    }
  }
  const int n_turn_stride = max_turn_n;

  std::vector<int32_t> h_full_scatter(static_cast<size_t>(kFlopRem) * n_turn_stride, -1);
  for (int t_full = 0; t_full < kFlopRem; ++t_full) {
    int ct = full_to_canon[t_full];
    const auto& inv_p = full_to_inv_perm[t_full];
    std::array<int8_t, kFlopRem> lp{};
    for (int lc = 0; lc < kFlopRem; ++lc)
      lp[lc] = card_to_floc[permute_card(floc_to_card[lc], inv_p)];
    const auto& base_t2f = layouts[ct].sorted_to_act_flop;
    int32_t* dst = h_full_scatter.data() + static_cast<size_t>(t_full) * n_turn_stride;
    if (inv_p == SuitPerm{0, 1, 2, 3}) {
      std::copy(base_t2f.begin(), base_t2f.end(), dst);
    } else {
      for (size_t s = 0; s < base_t2f.size(); ++s) {
        int32_t full_j = permute_plo5_flop_combo(act_flop_packed[base_t2f[s]], lp);
        dst[s] = full_to_act[full_j];
      }
    }
  }

  // Build Flop + Turn SRP game tree (Pot 6.5bb, Eff Stack 96.5bb).
  BetTreeConfig flop_cfg;
  flop_cfg.initial_pot = 6.5f;
  flop_cfg.effective_stack = 96.5f;
  flop_cfg.oop_bet_sizes = {0.50f};
  flop_cfg.ip_bet_sizes = {0.50f};
  flop_cfg.oop_raise_sizes = (flop_raises > 0) ? std::vector<float>{0.75f} : std::vector<float>{};
  flop_cfg.ip_raise_sizes = (flop_raises > 0) ? std::vector<float>{0.75f} : std::vector<float>{};
  flop_cfg.max_raises = flop_raises;
  flop_cfg.add_allin = false;

  BetTreeConfig turn_cfg = flop_cfg;
  turn_cfg.oop_bet_sizes = {0.75f};
  turn_cfg.ip_bet_sizes = {0.75f};
  turn_cfg.oop_raise_sizes = {};
  turn_cfg.ip_raise_sizes = {};
  turn_cfg.max_raises = 0;

  GameTree flop_tree = GameTree::build_river(flop_cfg);

  size_t total_vram = 0;
  auto gpu_alloc = [&](auto*& p, size_t cnt, const char* name) {
    size_t bytes = cnt * sizeof(*p);
    cuda_check(cudaMalloc(&p, bytes), name);
    total_vram += bytes;
  };

  uint32_t *d_fp = nullptr, *d_tp = nullptr;
  float *d_fi0 = nullptr, *d_fi1 = nullptr;
  int32_t *d_ct2f = nullptr, *d_f2c = nullptr, *d_fscat = nullptr;
  int32_t *d_ro = nullptr, *d_rs = nullptr, *d_nr = nullptr, *d_an = nullptr;

  std::vector<uint32_t> h_tp(static_cast<size_t>(num_canon_turns) * n_turn_stride, 0);
  std::vector<int32_t> h_ct2f(static_cast<size_t>(num_canon_turns) * n_turn_stride, -1);
  std::vector<int32_t> h_ro, h_rs(num_canon_turns), h_nr(num_canon_turns), h_an(num_canon_turns);
  for (int ct = 0; ct < num_canon_turns; ++ct) {
    const auto& L = layouts[ct];
    std::copy(L.sorted_packed.begin(), L.sorted_packed.end(), h_tp.begin() + static_cast<size_t>(ct) * n_turn_stride);
    std::copy(L.sorted_to_act_flop.begin(), L.sorted_to_act_flop.end(), h_ct2f.begin() + static_cast<size_t>(ct) * n_turn_stride);
    h_rs[ct] = static_cast<int32_t>(h_ro.size());
    h_nr[ct] = L.num_ranks;
    h_an[ct] = static_cast<int32_t>(L.sorted_packed.size());
    h_ro.insert(h_ro.end(), L.rank_offsets.begin(), L.rank_offsets.end());
  }

  gpu_alloc(d_fp, n_flop, "fp"); cudaMemcpy(d_fp, act_flop_packed.data(), n_flop * 4, cudaMemcpyHostToDevice);
  gpu_alloc(d_fi0, n_flop, "fi0"); cudaMemcpy(d_fi0, act_oop.data(), n_flop * 4, cudaMemcpyHostToDevice);
  gpu_alloc(d_fi1, n_flop, "fi1"); cudaMemcpy(d_fi1, act_ip.data(), n_flop * 4, cudaMemcpyHostToDevice);
  gpu_alloc(d_tp, h_tp.size(), "tp"); cudaMemcpy(d_tp, h_tp.data(), h_tp.size() * 4, cudaMemcpyHostToDevice);
  gpu_alloc(d_ct2f, h_ct2f.size(), "ct2f"); cudaMemcpy(d_ct2f, h_ct2f.data(), h_ct2f.size() * 4, cudaMemcpyHostToDevice);
  gpu_alloc(d_f2c, kFlopRem, "f2c"); cudaMemcpy(d_f2c, full_to_canon.data(), kFlopRem * 4, cudaMemcpyHostToDevice);
  gpu_alloc(d_fscat, h_full_scatter.size(), "fscat"); cudaMemcpy(d_fscat, h_full_scatter.data(), h_full_scatter.size() * 4, cudaMemcpyHostToDevice);
  gpu_alloc(d_ro, h_ro.size(), "ro"); cudaMemcpy(d_ro, h_ro.data(), h_ro.size() * 4, cudaMemcpyHostToDevice);
  gpu_alloc(d_rs, num_canon_turns, "rs"); cudaMemcpy(d_rs, h_rs.data(), num_canon_turns * 4, cudaMemcpyHostToDevice);
  gpu_alloc(d_nr, num_canon_turns, "nr"); cudaMemcpy(d_nr, h_nr.data(), num_canon_turns * 4, cudaMemcpyHostToDevice);
  gpu_alloc(d_an, num_canon_turns, "an"); cudaMemcpy(d_an, h_an.data(), num_canon_turns * 4, cudaMemcpyHostToDevice);

  size_t fe = static_cast<size_t>(flop_tree.total_action_edges) * n_flop;
  size_t fn = static_cast<size_t>(flop_tree.nodes.size()) * n_flop;
  __nv_bfloat16 *d_freg = nullptr, *d_flir = nullptr, *d_fcur = nullptr;
  float *d_fcum = nullptr, *d_frh = nullptr, *d_fro = nullptr, *d_fcfv = nullptr;
  int32_t *d_fch = nullptr, *d_ffids = nullptr;
  float *d_ffpay[2] = {nullptr, nullptr};

  gpu_alloc(d_freg, fe, "freg"); cudaMemset(d_freg, 0, fe * 2);
  gpu_alloc(d_flir, fe, "flir"); cudaMemset(d_flir, 0, fe * 2);
  gpu_alloc(d_fcur, fe, "fcur");
  gpu_alloc(d_fcum, fe, "fcum"); cudaMemset(d_fcum, 0, fe * 4);
  gpu_alloc(d_frh, fn, "frh"); gpu_alloc(d_fro, fn, "fro"); gpu_alloc(d_fcfv, fn, "fcfv");

  auto upload_ch = [&](const GameTree& tr, int32_t*& d_ch) {
    std::vector<int32_t> ch(tr.total_action_edges);
    for (size_t aid = 0; aid < tr.action_nodes.size(); ++aid) {
      const TreeNode& node = tr.nodes[tr.action_nodes[aid]];
      for (int a = 0; a < node.num_actions; ++a)
        ch[tr.node_edge_offset[aid] + a] = tr.actions[node.action_offset + a].child;
    }
    gpu_alloc(d_ch, ch.size(), "ch");
    cudaMemcpy(d_ch, ch.data(), ch.size() * 4, cudaMemcpyHostToDevice);
  };
  upload_ch(flop_tree, d_fch);

  const float P0 = flop_cfg.initial_pot;
  int nf_folds = static_cast<int>(flop_tree.fold_nodes.size());
  gpu_alloc(d_ffids, nf_folds, "ffids");
  cudaMemcpy(d_ffids, flop_tree.fold_nodes.data(), nf_folds * 4, cudaMemcpyHostToDevice);
  for (int tr = 0; tr < 2; ++tr) {
    std::vector<float> pay(nf_folds);
    for (int i = 0; i < nf_folds; ++i) {
      const TreeNode& fn_n = flop_tree.nodes[flop_tree.fold_nodes[i]];
      pay[i] = (fn_n.player == tr) ? (P0 + fn_n.invested[1 - tr]) : (-fn_n.invested[tr]);
    }
    gpu_alloc(d_ffpay[tr], nf_folds, "ffpay");
    cudaMemcpy(d_ffpay[tr], pay.data(), nf_folds * 4, cudaMemcpyHostToDevice);
  }

  struct TurnGrp {
    int32_t flop_nid;
    float flop_inv;
    GameTree tree;
    __nv_bfloat16 *d_reg = nullptr, *d_lir = nullptr;
    float* d_cum = nullptr;
    int32_t *d_ch = nullptr, *d_lids = nullptr, *d_fids = nullptr;
    float *d_lhn = nullptr, *d_lht = nullptr, *d_fpay[2] = {nullptr, nullptr};
  };
  std::vector<TurnGrp> tgs(flop_tree.showdown_nodes.size());
  int max_t_nodes = 0, max_t_edges = 0, max_t_blocks = 1;
  for (size_t fi = 0; fi < flop_tree.showdown_nodes.size(); ++fi) {
    auto& tg = tgs[fi];
    tg.flop_nid = flop_tree.showdown_nodes[fi];
    const TreeNode& fcn = flop_tree.nodes[tg.flop_nid];
    tg.flop_inv = fcn.invested[0];
    BetTreeConfig tc = turn_cfg;
    tc.initial_pot = fcn.pot;
    tc.effective_stack = std::max(0.0f, flop_cfg.effective_stack - tg.flop_inv);
    tg.tree = GameTree::build_river(tc);
    max_t_nodes = std::max<int>(max_t_nodes, static_cast<int>(tg.tree.nodes.size()));
    max_t_edges = std::max<int>(max_t_edges, tg.tree.total_action_edges);
    max_t_blocks = std::max<int>(max_t_blocks,
        num_canon_turns * std::max<int>(static_cast<int>(tg.tree.showdown_nodes.size()),
                                        static_cast<int>(tg.tree.fold_nodes.size())));

    size_t te = static_cast<size_t>(num_canon_turns) * tg.tree.total_action_edges * n_turn_stride;
    gpu_alloc(tg.d_reg, te, "treg"); cudaMemset(tg.d_reg, 0, te * 2);
    gpu_alloc(tg.d_lir, te, "tlir"); cudaMemset(tg.d_lir, 0, te * 2);
    gpu_alloc(tg.d_cum, te, "tcum"); cudaMemset(tg.d_cum, 0, te * 4);
    upload_ch(tg.tree, tg.d_ch);

    int nlf = static_cast<int>(tg.tree.showdown_nodes.size());
    std::vector<float> hn(nlf), ht(nlf);
    for (int i = 0; i < nlf; ++i) {
      const TreeNode& sn = tg.tree.nodes[tg.tree.showdown_nodes[i]];
      hn[i] = 0.5f * P0;
      ht[i] = hn[i] + tg.flop_inv + sn.invested[0];
    }
    gpu_alloc(tg.d_lids, nlf, "tlids"); cudaMemcpy(tg.d_lids, tg.tree.showdown_nodes.data(), nlf * 4, cudaMemcpyHostToDevice);
    gpu_alloc(tg.d_lhn, nlf, "tlhn"); cudaMemcpy(tg.d_lhn, hn.data(), nlf * 4, cudaMemcpyHostToDevice);
    gpu_alloc(tg.d_lht, nlf, "tlht"); cudaMemcpy(tg.d_lht, ht.data(), nlf * 4, cudaMemcpyHostToDevice);

    int ntf = static_cast<int>(tg.tree.fold_nodes.size());
    gpu_alloc(tg.d_fids, ntf, "tfids"); cudaMemcpy(tg.d_fids, tg.tree.fold_nodes.data(), ntf * 4, cudaMemcpyHostToDevice);
    for (int tr = 0; tr < 2; ++tr) {
      std::vector<float> pay(ntf);
      for (int i = 0; i < ntf; ++i) {
        const TreeNode& fnode = tg.tree.nodes[tg.tree.fold_nodes[i]];
        pay[i] = (fnode.player == tr) ? (P0 + tg.flop_inv + fnode.invested[1 - tr])
                                      : (-(tg.flop_inv + fnode.invested[tr]));
      }
      gpu_alloc(tg.d_fpay[tr], ntf, "tfpay"); cudaMemcpy(tg.d_fpay[tr], pay.data(), ntf * 4, cudaMemcpyHostToDevice);
    }
  }

  __nv_bfloat16* d_tcur = nullptr;
  float *d_trh = nullptr, *d_tro = nullptr, *d_tcfv = nullptr;
  float *d_r4_flop = nullptr, *d_r4_turn = nullptr;
  gpu_alloc(d_tcur, static_cast<size_t>(num_canon_turns) * max_t_edges * n_turn_stride, "tcur");
  size_t tn_f = static_cast<size_t>(num_canon_turns) * max_t_nodes * n_turn_stride;
  gpu_alloc(d_trh, tn_f, "trh"); gpu_alloc(d_tro, tn_f, "tro"); gpu_alloc(d_tcfv, tn_f, "tcfv");
  gpu_alloc(d_r4_flop, static_cast<size_t>(nf_folds) * kFlopR4Size, "r4_flop");
  gpu_alloc(d_r4_turn, static_cast<size_t>(max_t_blocks) * kTurnR4Size, "r4_turn");

  cuda_check(cudaFuncSetAttribute(p5_flop_fold_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  kFlopSmemFloats * sizeof(float)), "smem ff");
  cuda_check(cudaFuncSetAttribute(p5_turn_fold_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  kTurnSmemFloats * sizeof(float)), "smem tf");
  cuda_check(cudaFuncSetAttribute(p5_turn_leaf_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  kTurnSmemFloats * sizeof(float)), "smem tl");

  double setup_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("=== GPU PLO5 Depth-2 Flop+Turn SRP Benchmark (RTX 5070 Ti) ===\n");
  std::printf("Board: %s | Pot: 6.5bb | Eff. Stack: 96.5bb | Canonical turns: %d / 49\n",
              board_str.c_str(), num_canon_turns);
  std::printf("Ranges: OOP(BB)=%d (%.1f%%) | IP(BTN)=%d (%.1f%%) | Active union=%d / %d combos (%.1f%%)\n",
              oop_cnt, 100.0 * oop_cnt / kNumPlo5FlopCombos,
              ip_cnt, 100.0 * ip_cnt / kNumPlo5FlopCombos,
              n_flop, kNumPlo5FlopCombos, 100.0 * n_flop / kNumPlo5FlopCombos);
  std::printf("Tree: flop_raises=%d (%zu turn subgames) | VRAM: %.2f GB | Setup: %.2f s\n\n",
              flop_raises, tgs.size(), static_cast<double>(total_vram) / (1024.0 * 1024.0 * 1024.0), setup_s);

  const int grid_f = (n_flop + 255) / 256;
  const int grid_t = (n_turn_stride + 255) / 256;
  const float turn_chance_scale = 1.0f / 39.0f;  // 49 - 2*5 = 39 valid turn cards per (h, o)!

  auto ts = std::chrono::steady_clock::now();
  for (int it = 1; it <= iters; ++it) {
    const float w_t = static_cast<float>(it) * static_cast<float>(it);
    for (int tr = 0; tr < 2; ++tr) {
      cudaMemcpy(d_frh, (tr == 0) ? d_fi0 : d_fi1, static_cast<size_t>(n_flop) * 4, cudaMemcpyDeviceToDevice);
      cudaMemcpy(d_fro, (tr == 0) ? d_fi1 : d_fi0, static_cast<size_t>(n_flop) * 4, cudaMemcpyDeviceToDevice);

      for (size_t aid = 0; aid < flop_tree.action_nodes.size(); ++aid) {
        int32_t nid = flop_tree.action_nodes[aid];
        const TreeNode& node = flop_tree.nodes[nid];
        int32_t off = flop_tree.node_edge_offset[aid];
        p5_forward_bf16_kernel<<<dim3(grid_f, 1), 256>>>(
            n_flop, node.num_actions, static_cast<int>(flop_tree.nodes.size()),
            flop_tree.total_action_edges, nid, off, (node.player == tr) ? 1 : 0, w_t,
            d_freg, d_flir, d_fcum, d_fcur, d_fch + off, d_frh, d_fro);
      }

      p5_flop_fold_kernel<<<nf_folds, 1024, kFlopSmemFloats * sizeof(float)>>>(
          n_flop, d_fp, d_ffids, d_ffpay[tr], d_fro, d_r4_flop, d_fcfv);

      for (const auto& tg : tgs) {
        const int t_nodes = static_cast<int>(tg.tree.nodes.size());
        const int t_edges = tg.tree.total_action_edges;
        const size_t c_off = static_cast<size_t>(tg.flop_nid) * n_flop;

        p5_gather_flop_to_turns_kernel<<<dim3(grid_t, num_canon_turns), 256>>>(
            n_turn_stride, t_nodes, d_ct2f, d_frh + c_off, d_fro + c_off, d_trh, d_tro);

        for (size_t aid = 0; aid < tg.tree.action_nodes.size(); ++aid) {
          int32_t nid = tg.tree.action_nodes[aid];
          const TreeNode& node = tg.tree.nodes[nid];
          int32_t off = tg.tree.node_edge_offset[aid];
          p5_forward_bf16_kernel<<<dim3(grid_t, num_canon_turns), 256>>>(
              n_turn_stride, node.num_actions, t_nodes, t_edges, nid, off,
              (node.player == tr) ? 1 : 0, w_t, tg.d_reg, tg.d_lir, tg.d_cum, d_tcur,
              tg.d_ch + off, d_trh, d_tro);
        }

        int nlf = static_cast<int>(tg.tree.showdown_nodes.size());
        p5_turn_leaf_kernel<<<num_canon_turns * nlf, 1024, kTurnSmemFloats * sizeof(float)>>>(
            nlf, t_nodes, n_turn_stride, d_tp, d_ro, d_rs, d_nr, tg.d_lids, tg.d_lhn, tg.d_lht,
            d_tro, d_r4_turn, d_tcfv);

        int ntf = static_cast<int>(tg.tree.fold_nodes.size());
        p5_turn_fold_kernel<<<num_canon_turns * ntf, 1024, kTurnSmemFloats * sizeof(float)>>>(
            ntf, t_nodes, n_turn_stride, d_tp, d_an, tg.d_fids, tg.d_fpay[tr], d_tro, d_r4_turn,
            d_tcfv);

        for (int aid = static_cast<int>(tg.tree.action_nodes.size()) - 1; aid >= 0; --aid) {
          int32_t nid = tg.tree.action_nodes[aid];
          const TreeNode& node = tg.tree.nodes[nid];
          int32_t off = tg.tree.node_edge_offset[aid];
          p5_backward_bf16_kernel<<<dim3(grid_t, num_canon_turns), 256>>>(
              n_turn_stride, node.num_actions, t_nodes, t_edges, nid, off,
              (node.player == tr) ? 1 : 0, d_tcur, tg.d_reg, tg.d_lir, tg.d_ch + off, d_tcfv);
        }

        cudaMemset(d_fcfv + c_off, 0, static_cast<size_t>(n_flop) * 4);
        p5_scatter_turns_to_flop_kernel<<<dim3(grid_t, kFlopRem), 256>>>(
            n_turn_stride, t_nodes, turn_chance_scale, d_f2c, d_fscat, d_tcfv, d_fcfv + c_off);
      }

      for (int aid = static_cast<int>(flop_tree.action_nodes.size()) - 1; aid >= 0; --aid) {
        int32_t nid = flop_tree.action_nodes[aid];
        const TreeNode& node = flop_tree.nodes[nid];
        int32_t off = flop_tree.node_edge_offset[aid];
        p5_backward_bf16_kernel<<<dim3(grid_f, 1), 256>>>(
            n_flop, node.num_actions, static_cast<int>(flop_tree.nodes.size()),
            flop_tree.total_action_edges, nid, off, (node.player == tr) ? 1 : 0,
            d_fcur, d_freg, d_flir, d_fch + off, d_fcfv);
      }
    }
    if (it == 10 || it == 20 || it == iters) {
      cuda_check(cudaDeviceSynchronize(), "sync");
      double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
      // Print OOP root strategy (Check vs Bet 50%).
      std::vector<float> cum0(n_flop), cum1(n_flop);
      cudaMemcpy(cum0.data(), d_fcum, static_cast<size_t>(n_flop) * 4, cudaMemcpyDeviceToHost);
      cudaMemcpy(cum1.data(), d_fcum + n_flop, static_cast<size_t>(n_flop) * 4, cudaMemcpyDeviceToHost);
      double w0 = 0.0, w1 = 0.0;
      for (int i = 0; i < n_flop; ++i) {
        if (act_oop[i] <= 0.0f) continue;
        float s = cum0[i] + cum1[i];
        if (s > 1e-20f) { w0 += cum0[i] / s; w1 += cum1[i] / s; }
      }
      double tot = w0 + w1;
      std::printf("[Iter %3d/%d | %6.2f s | %.3f s/iter] OOP Root (BB): Check %5.1f%% | Bet 50%% %5.1f%%\n",
                  it, iters, dt, dt / it, 100.0 * w0 / tot, 100.0 * w1 / tot);
    }
  }
  return 0;
}
