#include "solver_engine/plo5_solver.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "solver_engine/isomorphism.hpp"
#include "solver_engine/turn_solver.hpp"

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

__host__ __device__ __forceinline__ uint32_t pack5(int c0, int c1, int c2, int c3, int c4) {
  return static_cast<uint32_t>(c0) | (static_cast<uint32_t>(c1) << 6) |
         (static_cast<uint32_t>(c2) << 12) | (static_cast<uint32_t>(c3) << 18) |
         (static_cast<uint32_t>(c4) << 24);
}

SuitPerm invert_perm(const SuitPerm& p) noexcept {
  SuitPerm inv{};
  for (int i = 0; i < 4; ++i) inv[p[i]] = static_cast<uint8_t>(i);
  return inv;
}

template <int N>
int32_t permute_plo5_combo(uint32_t pk, const std::array<int8_t, N>& lp) noexcept {
  int a[5] = {lp[pk & 63], lp[(pk >> 6) & 63], lp[(pk >> 12) & 63], lp[(pk >> 18) & 63],
              lp[(pk >> 24) & 63]};
  std::sort(a, a + 5);
  return colex5(a[0], a[1], a[2], a[3], a[4]);
}

template <int N>
bool plo5_ranges_symmetric(const std::array<Card, N>& loc_to_card,
                           const std::array<int8_t, kDeckSize>& card_to_loc,
                           const std::vector<uint32_t>& act_packed,
                           const std::vector<int32_t>& full_to_act,
                           const BoardSymmetry& sym,
                           std::span<const float> oop, std::span<const float> ip) {
  if (sym.order() <= 1) return false;
  for (int pi = 1; pi < sym.order(); ++pi) {
    std::array<int8_t, N> lp{};
    for (int lc = 0; lc < N; ++lc) {
      lp[lc] = card_to_loc[permute_card(loc_to_card[lc], sym.perms[pi])];
    }
    for (size_t i = 0; i < act_packed.size(); ++i) {
      int32_t full_j = permute_plo5_combo<N>(act_packed[i], lp);
      int32_t j = full_to_act[static_cast<size_t>(full_j)];
      if (j < 0) return false;
      if (std::abs(oop[i] - oop[static_cast<size_t>(j)]) > 1e-6f ||
          std::abs(ip[i] - ip[static_cast<size_t>(j)]) > 1e-6f) {
        return false;
      }
    }
  }
  return true;
}

constexpr int kR1Groups = 8;
constexpr int kRivSmemFloats = 1 + 47 + (kR1Groups * 47) + 1081 + 16215;   // 70.9 KB
constexpr int kTurnSmemFloats = 1 + 48 + (kR1Groups * 48) + 1128 + 17296;  // 75.4 KB
constexpr int kFlopSmemFloats = 1 + 49 + (kR1Groups * 49) + 1176 + 18424;  // 80.1 KB

constexpr int kRivR4Size = 178365;   // C(47, 4) = 713 KB (L2-resident)
constexpr int kTurnR4Size = 194580;  // C(48, 4) = 778 KB (L2-resident)
constexpr int kFlopR4Size = 211876;  // C(49, 4) = 847 KB (L2-resident)

__device__ __forceinline__ void p5_accum(uint32_t p, float w, float* my_r1, float* r2, float* r3,
                                         float* r4) {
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

__device__ __forceinline__ float p5_query(uint32_t p, float r0, const float* r1, const float* r2,
                                          const float* r3, const float* r4) {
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

// ============================================================================
// FP32 PCFR+ Kernels (used by CudaPlo5RiverSolver with Node-Locking)
// ============================================================================

__global__ void p5_riv_forward_fp32_kernel(
    int n, int num_actions, int node_id, int edge_off, int acting_is_traverser, float w_t,
    const float* __restrict__ reg_all, const float* __restrict__ lir_all,
    float* __restrict__ cum_all, float* __restrict__ cur_all,
    const uint8_t* __restrict__ lock_mask, const float* __restrict__ lock_strat,
    const int32_t* __restrict__ child_ids,
    float* __restrict__ rh_all, float* __restrict__ ro_all) {
  const int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= n) return;
  const size_t e_base = static_cast<size_t>(edge_off) * n;

  float s[8];
  if (lock_mask && lock_mask[h]) {
    for (int a = 0; a < num_actions; ++a) s[a] = lock_strat[static_cast<size_t>(a) * n + h];
  } else {
    float sum = 0.0f;
    for (int a = 0; a < num_actions; ++a) {
      const size_t idx = e_base + static_cast<size_t>(a) * n + h;
      float pr = reg_all[idx] + lir_all[idx];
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

  const float p_r = rh_all[static_cast<size_t>(node_id) * n + h];
  const float opp_r = ro_all[static_cast<size_t>(node_id) * n + h];
  for (int a = 0; a < num_actions; ++a) {
    const float sa = s[a];
    const size_t e_idx = e_base + static_cast<size_t>(a) * n + h;
    cur_all[e_idx] = sa;
    const size_t ch_off = static_cast<size_t>(child_ids[a]) * n + h;
    if (acting_is_traverser) {
      rh_all[ch_off] = p_r * sa;
      ro_all[ch_off] = opp_r;
    } else {
      cum_all[e_idx] += w_t * opp_r * sa;
      rh_all[ch_off] = p_r;
      ro_all[ch_off] = opp_r * sa;
    }
  }
}

__global__ void p5_riv_backward_fp32_kernel(
    int n, int num_actions, int node_id, int edge_off, int acting_is_traverser,
    const float* __restrict__ cur_all, float* __restrict__ reg_all, float* __restrict__ lir_all,
    const uint8_t* __restrict__ lock_mask,
    const int32_t* __restrict__ child_ids, float* __restrict__ cfv_all) {
  const int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= n) return;
  const size_t e_base = static_cast<size_t>(edge_off) * n;

  if (acting_is_traverser) {
    float node_val = 0.0f;
    float cv[8];
    for (int a = 0; a < num_actions; ++a) {
      cv[a] = cfv_all[static_cast<size_t>(child_ids[a]) * n + h];
      node_val += cur_all[e_base + static_cast<size_t>(a) * n + h] * cv[a];
    }
    cfv_all[static_cast<size_t>(node_id) * n + h] = node_val;
    if (!(lock_mask && lock_mask[h])) {
      for (int a = 0; a < num_actions; ++a) {
        const float ir = cv[a] - node_val;
        const size_t idx = e_base + static_cast<size_t>(a) * n + h;
        float nr = reg_all[idx] + ir;
        reg_all[idx] = (nr > 0.0f) ? nr : 0.0f;
        lir_all[idx] = ir;
      }
    }
  } else {
    float sum = 0.0f;
    for (int a = 0; a < num_actions; ++a) sum += cfv_all[static_cast<size_t>(child_ids[a]) * n + h];
    cfv_all[static_cast<size_t>(node_id) * n + h] = sum;
  }
}

__global__ void p5_riv_fold_kernel(int n, const uint32_t* __restrict__ packed,
                                   const int32_t* __restrict__ fold_ids,
                                   const float* __restrict__ fold_payoffs,
                                   const float* __restrict__ opp_all,
                                   float* __restrict__ r4_all,
                                   float* __restrict__ cfv_all) {
  extern __shared__ float smem[];
  float* r0 = smem;
  float* r1 = smem + 1;
  float* r1_sub = smem + 48;
  float* r2 = r1_sub + (kR1Groups * 47);
  float* r3 = r2 + 1081;

  const int f = blockIdx.x;
  const int32_t nid = fold_ids[f];
  const int tid = threadIdx.x, bdim = blockDim.x, lane = tid & 31;
  float* my_r1 = r1_sub + ((tid >> 7) & (kR1Groups - 1)) * 47;
  float* r4 = r4_all + static_cast<size_t>(f) * kRivR4Size;

  const float* __restrict__ opp = opp_all + static_cast<size_t>(nid) * n;
  float* __restrict__ cfv = cfv_all + static_cast<size_t>(nid) * n;

  for (int i = tid; i < kRivSmemFloats; i += bdim) smem[i] = 0.0f;
  for (int i = tid; i < kRivR4Size; i += bdim) r4[i] = 0.0f;
  __syncthreads();

  float local_r0 = 0.0f;
  for (int s = tid; s < n; s += bdim) {
    const float w = opp[s];
    if (w != 0.0f) {
      local_r0 += w;
      p5_accum(packed[s], w, my_r1, r2, r3, r4);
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

  const float pay = fold_payoffs[f];
  const float r0v = *r0;
  for (int s = tid; s < n; s += bdim) {
    cfv[s] = pay * (p5_query(packed[s], r0v, r1, r2, r3, r4) - opp[s]);
  }
}

__global__ void p5_riv_showdown_kernel(int n, int num_ranks,
                                       const uint32_t* __restrict__ packed,
                                       const int32_t* __restrict__ rank_offsets,
                                       const int32_t* __restrict__ sd_ids,
                                       const float* __restrict__ sd_hn,
                                       const float* __restrict__ sd_ht,
                                       const float* __restrict__ opp_all,
                                       float* __restrict__ r4_all,
                                       float* __restrict__ cfv_all) {
  extern __shared__ float smem[];
  float* r0 = smem;
  float* r1 = smem + 1;
  float* r1_sub = smem + 48;
  float* r2 = r1_sub + (kR1Groups * 47);
  float* r3 = r2 + 1081;

  const int sd = blockIdx.x;
  const int32_t nid = sd_ids[sd];
  const int tid = threadIdx.x, bdim = blockDim.x, lane = tid & 31;
  float* my_r1 = r1_sub + ((tid >> 7) & (kR1Groups - 1)) * 47;
  float* r4 = r4_all + static_cast<size_t>(sd) * kRivR4Size;

  const float* __restrict__ opp = opp_all + static_cast<size_t>(nid) * n;
  float* __restrict__ cfv = cfv_all + static_cast<size_t>(nid) * n;

  for (int i = tid; i < kRivSmemFloats; i += bdim) smem[i] = 0.0f;
  for (int i = tid; i < kRivR4Size; i += bdim) r4[i] = 0.0f;
  __syncthreads();

  for (int g = 0; g < num_ranks; ++g) {
    const int beg = rank_offsets[g];
    const int end = rank_offsets[g + 1];
    const float r0_pre = *r0;
    for (int s = beg + tid; s < end; s += bdim) cfv[s] = p5_query(packed[s], r0_pre, r1, r2, r3, r4);
    __syncthreads();

    float local_r0 = 0.0f;
    for (int s = beg + tid; s < end; s += bdim) {
      const float w = opp[s];
      if (w != 0.0f) {
        local_r0 += w;
        p5_accum(packed[s], w, my_r1, r2, r3, r4);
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

    const float r0_post = *r0;
    for (int s = beg + tid; s < end; s += bdim) {
      cfv[s] += p5_query(packed[s], r0_post, r1, r2, r3, r4) - opp[s];
    }
    __syncthreads();
  }

  const float c_disj = sd_hn[sd];
  const float c_ev = sd_ht[sd];
  const float r0_all = *r0;
  for (int s = tid; s < n; s += bdim) {
    const float d_all = p5_query(packed[s], r0_all, r1, r2, r3, r4) - opp[s];
    const float wl = cfv[s] - d_all;
    cfv[s] = c_disj * d_all + c_ev * wl;
  }
}

// ============================================================================
// Batched BF16 PCFR+ & Multi-Street Kernels (used by Turn & Depth-2 Flop)
// ============================================================================

__global__ void p5_batch_forward_bf16_kernel(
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
    const size_t ch_off = (n_base + child_ids[a]) * n + h;
    if (acting_is_traverser) {
      rh_all[ch_off] = p_r * sa;
      ro_all[ch_off] = opp_r;
    } else {
      cum_all[e_idx] += w_t * opp_r * sa;
      rh_all[ch_off] = p_r;
      ro_all[ch_off] = opp_r * sa;
    }
  }
}

__global__ void p5_batch_backward_bf16_kernel(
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
    float cv[8];
    for (int a = 0; a < num_actions; ++a) {
      cv[a] = cfv_all[(n_base + child_ids[a]) * n + h];
      node_val += __bfloat162float(cur_all[e_base + static_cast<size_t>(a) * n + h]) * cv[a];
    }
    cfv_all[parent_off] = node_val;
    for (int a = 0; a < num_actions; ++a) {
      const float ir = cv[a] - node_val;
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

__global__ void p5_gather_parent_to_child_kernel(
    int child_stride, int child_num_nodes,
    const int32_t* __restrict__ canon_c2p,
    const float* __restrict__ parent_hero,
    const float* __restrict__ parent_opp,
    float* __restrict__ child_hero_all,
    float* __restrict__ child_opp_all) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= child_stride) return;
  const int c = blockIdx.y;
  const int32_t p_idx = canon_c2p[static_cast<size_t>(c) * child_stride + s];
  const size_t dst = static_cast<size_t>(c) * child_num_nodes * child_stride + s;
  if (p_idx >= 0) {
    child_hero_all[dst] = parent_hero[p_idx];
    child_opp_all[dst] = parent_opp[p_idx];
  } else {
    child_hero_all[dst] = 0.0f;
    child_opp_all[dst] = 0.0f;
  }
}

__global__ void p5_scatter_child_to_parent_kernel(
    int child_stride, int child_num_nodes, float scale,
    const int32_t* __restrict__ full_to_canon,
    const int32_t* __restrict__ full_scatter_p_idx,
    const float* __restrict__ child_cfv_all,
    float* __restrict__ parent_cfv) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= child_stride) return;
  const int full_i = blockIdx.y;
  const int c = full_to_canon[full_i];
  const int32_t p_idx = full_scatter_p_idx[static_cast<size_t>(full_i) * child_stride + s];
  if (p_idx < 0) return;
  const float val = child_cfv_all[static_cast<size_t>(c) * child_num_nodes * child_stride + s];
  atomicAdd(&parent_cfv[p_idx], scale * val);
}

// Generic batched fold kernel for N=47 (River), N=48 (Turn), or N=49 (Flop).
template <int N, int kSmemFloats, int kR4Size>
__global__ void p5_batch_fold_kernel(int num_fold, int num_nodes, int stride,
                                     const uint32_t* __restrict__ packed_all,
                                     const int32_t* __restrict__ active_n_per_batch,
                                     const int32_t* __restrict__ fold_ids,
                                     const float* __restrict__ fold_payoffs,
                                     const float* __restrict__ opp_all,
                                     float* __restrict__ r4_all,
                                     float* __restrict__ cfv_all) {
  extern __shared__ float smem[];
  float* r0 = smem;
  float* r1 = smem + 1;
  float* r1_sub = smem + 1 + N;
  float* r2 = r1_sub + (kR1Groups * N);
  float* r3 = r2 + (N * (N - 1) / 2);

  const int b = blockIdx.x / num_fold;
  const int f = blockIdx.x % num_fold;
  const int32_t nid = fold_ids[f];
  const int tid = threadIdx.x, bdim = blockDim.x, lane = tid & 31;
  float* my_r1 = r1_sub + ((tid >> 7) & (kR1Groups - 1)) * N;
  float* r4 = r4_all + static_cast<size_t>(blockIdx.x) * kR4Size;

  const int active_n = active_n_per_batch ? active_n_per_batch[b] : stride;
  const uint32_t* __restrict__ packed = packed_all + static_cast<size_t>(b) * stride;
  const size_t node_off = (static_cast<size_t>(b) * num_nodes + nid) * stride;
  const float* __restrict__ opp = opp_all + node_off;
  float* __restrict__ cfv = cfv_all + node_off;

  for (int i = tid; i < kSmemFloats; i += bdim) smem[i] = 0.0f;
  for (int i = tid; i < kR4Size; i += bdim) r4[i] = 0.0f;
  __syncthreads();

  float local_r0 = 0.0f;
  for (int s = tid; s < active_n; s += bdim) {
    const float w = opp[s];
    if (w != 0.0f) {
      local_r0 += w;
      p5_accum(packed[s], w, my_r1, r2, r3, r4);
    }
  }
  local_r0 = warp_reduce_sum(local_r0);
  if (lane == 0 && local_r0 != 0.0f) atomicAdd(r0, local_r0);
  __syncthreads();

  if (tid < N) {
    float sum = 0.0f;
    for (int k = 0; k < kR1Groups; ++k) sum += r1_sub[k * N + tid];
    r1[tid] = sum;
  }
  __syncthreads();

  const float pay = fold_payoffs[f];
  const float r0v = *r0;
  for (int s = tid; s < active_n; s += bdim) {
    cfv[s] = pay * (p5_query(packed[s], r0v, r1, r2, r3, r4) - opp[s]);
  }
}

// Batched 47-card River showdown across all canonical rivers * river_showdown_nodes (Turn solver).
__global__ void p5_batch_riv_showdown_kernel(
    int num_sd, int r_num_nodes, int r_stride,
    const uint32_t* __restrict__ packed_all,
    const int32_t* __restrict__ rank_offsets_all,
    const int32_t* __restrict__ rank_starts,
    const int32_t* __restrict__ num_ranks_all,
    const int32_t* __restrict__ sd_ids,
    const float* __restrict__ sd_hn,
    const float* __restrict__ sd_ht,
    const float* __restrict__ opp_all,
    float* __restrict__ r4_all,
    float* __restrict__ cfv_all) {
  extern __shared__ float smem[];
  float* r0 = smem;
  float* r1 = smem + 1;
  float* r1_sub = smem + 48;
  float* r2 = r1_sub + (kR1Groups * 47);
  float* r3 = r2 + 1081;

  const int cr = blockIdx.x / num_sd;
  const int sd = blockIdx.x % num_sd;
  const int32_t nid = sd_ids[sd];
  const int tid = threadIdx.x, bdim = blockDim.x, lane = tid & 31;
  float* my_r1 = r1_sub + ((tid >> 7) & (kR1Groups - 1)) * 47;
  float* r4 = r4_all + static_cast<size_t>(blockIdx.x) * kRivR4Size;

  const uint32_t* __restrict__ packed = packed_all + static_cast<size_t>(cr) * r_stride;
  const int32_t* __restrict__ ro = rank_offsets_all + rank_starts[cr];
  const int num_ranks = num_ranks_all[cr];
  const int active_n = ro[num_ranks];

  const size_t node_off = (static_cast<size_t>(cr) * r_num_nodes + nid) * r_stride;
  const float* __restrict__ opp = opp_all + node_off;
  float* __restrict__ cfv = cfv_all + node_off;

  for (int i = tid; i < kRivSmemFloats; i += bdim) smem[i] = 0.0f;
  for (int i = tid; i < kRivR4Size; i += bdim) r4[i] = 0.0f;
  __syncthreads();

  for (int g = 0; g < num_ranks; ++g) {
    const int beg = ro[g];
    const int end = ro[g + 1];
    const float r0_pre = *r0;
    for (int s = beg + tid; s < end; s += bdim) cfv[s] = p5_query(packed[s], r0_pre, r1, r2, r3, r4);
    __syncthreads();

    float local_r0 = 0.0f;
    for (int s = beg + tid; s < end; s += bdim) {
      const float w = opp[s];
      if (w != 0.0f) {
        local_r0 += w;
        p5_accum(packed[s], w, my_r1, r2, r3, r4);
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

    const float r0_post = *r0;
    for (int s = beg + tid; s < end; s += bdim) {
      cfv[s] += p5_query(packed[s], r0_post, r1, r2, r3, r4) - opp[s];
    }
    __syncthreads();
  }

  const float c_disj = sd_hn[sd];
  const float c_ev = sd_ht[sd];
  const float r0_all = *r0;
  for (int s = tid; s < active_n; s += bdim) {
    const float d_all = p5_query(packed[s], r0_all, r1, r2, r3, r4) - opp[s];
    const float wl = cfv[s] - d_all;
    cfv[s] = c_disj * d_all + c_ev * wl;
  }
}

// River-Draw-Aware Turn Leaf Kernel for CudaPlo5Depth2FlopSolver!
// Evaluates exact 5-card river showdown on stratified river card sr (0..num_strat_riv-1) for
// canonical turn ct and turn leaf lf, and atomically accumulates weighted river CFVs back into
// turn_cfv[ct, leaf_nid, turn_combo] using per-combo unbiased normalization!
__global__ void p5_strat_river_leaf_kernel(
    int num_leaves, int num_strat_riv, int t_num_nodes, int n_turn_stride,
    const uint32_t* __restrict__ sr_packed_all,
    const int32_t* __restrict__ sr_s2t_all,
    const int32_t* __restrict__ sr_ro_all,
    const int32_t* __restrict__ sr_ro_starts,
    const int32_t* __restrict__ sr_num_ranks,
    const int32_t* __restrict__ sr_combo_starts,
    const float* __restrict__ sr_weights,
    const float* __restrict__ turn_unb_scale,  // [T * n_turn_stride]: (43/38) / unb_w
    const int32_t* __restrict__ leaf_ids,
    const float* __restrict__ leaf_hn,
    const float* __restrict__ leaf_ht,
    const float* __restrict__ turn_opp_all,
    float* __restrict__ r4_all,
    float* __restrict__ tmp_cfv_all,  // [num_blocks * max_sr_combos]
    int max_sr_combos,
    float* __restrict__ turn_cfv_all) {
  extern __shared__ float smem[];
  float* r0 = smem;
  float* r1 = smem + 1;
  float* r1_sub = smem + 48;
  float* r2 = r1_sub + (kR1Groups * 47);
  float* r3 = r2 + 1081;

  const int total_per_ct = num_leaves * num_strat_riv;
  const int ct = blockIdx.x / total_per_ct;
  const int rem = blockIdx.x % total_per_ct;
  const int lf = rem / num_strat_riv;
  const int sr = rem % num_strat_riv;
  const int sr_id = ct * num_strat_riv + sr;

  const int32_t nid = leaf_ids[lf];
  const int tid = threadIdx.x, bdim = blockDim.x, lane = tid & 31;
  float* my_r1 = r1_sub + ((tid >> 7) & (kR1Groups - 1)) * 47;
  float* r4 = r4_all + static_cast<size_t>(blockIdx.x) * kRivR4Size;
  float* tmp_cfv = tmp_cfv_all + static_cast<size_t>(blockIdx.x) * max_sr_combos;

  const int32_t c_start = sr_combo_starts[sr_id];
  const uint32_t* __restrict__ packed = sr_packed_all + c_start;
  const int32_t* __restrict__ s2t = sr_s2t_all + c_start;
  const int32_t* __restrict__ ro = sr_ro_all + sr_ro_starts[sr_id];
  const int num_ranks = sr_num_ranks[sr_id];
  const int active_n = ro[num_ranks];

  const size_t t_node_off = (static_cast<size_t>(ct) * t_num_nodes + nid) * n_turn_stride;
  const float* __restrict__ t_opp = turn_opp_all + t_node_off;
  float* __restrict__ t_cfv = turn_cfv_all + t_node_off;
  const float* __restrict__ t_scale = turn_unb_scale + static_cast<size_t>(ct) * n_turn_stride;

  for (int i = tid; i < kRivSmemFloats; i += bdim) smem[i] = 0.0f;
  for (int i = tid; i < kRivR4Size; i += bdim) r4[i] = 0.0f;
  __syncthreads();

  for (int g = 0; g < num_ranks; ++g) {
    const int beg = ro[g];
    const int end = ro[g + 1];
    const float r0_pre = *r0;
    for (int s = beg + tid; s < end; s += bdim) {
      tmp_cfv[s] = p5_query(packed[s], r0_pre, r1, r2, r3, r4);
    }
    __syncthreads();

    float local_r0 = 0.0f;
    for (int s = beg + tid; s < end; s += bdim) {
      const float w = t_opp[s2t[s]];
      if (w != 0.0f) {
        local_r0 += w;
        p5_accum(packed[s], w, my_r1, r2, r3, r4);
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

    const float r0_post = *r0;
    for (int s = beg + tid; s < end; s += bdim) {
      tmp_cfv[s] += p5_query(packed[s], r0_post, r1, r2, r3, r4) - t_opp[s2t[s]];
    }
    __syncthreads();
  }

  const float c_disj = leaf_hn[lf];
  const float c_ev = leaf_ht[lf];
  const float sr_w = sr_weights[sr_id];
  const float r0_all = *r0;
  for (int s = tid; s < active_n; s += bdim) {
    const int32_t ti = s2t[s];
    const float d_all = p5_query(packed[s], r0_all, r1, r2, r3, r4) - t_opp[ti];
    const float wl = tmp_cfv[s] - d_all;
    const float val = (c_disj * d_all + c_ev * wl) * sr_w * t_scale[ti];
    atomicAdd(&t_cfv[ti], val);
  }
}

// ============================================================================
// Stratified River Card Selector for a 4-Card Turn Board (4 Texture Buckets)
// ============================================================================
struct StratRiverPick {
  int tloc = 0;
  Card card = 0;
  float weight = 0.0f;
};

std::vector<StratRiverPick> select_stratified_rivers(const std::array<Card, 4>& tboard,
                                                     const std::array<Card, kTurnRemaining>& tloc_to_card,
                                                     int target_r) {
  int suit_cnt[4] = {0, 0, 0, 0};
  int rank_cnt[13] = {0};
  for (Card c : tboard) {
    suit_cnt[card_suit(c)]++;
    rank_cnt[card_rank(c)]++;
  }
  // 4 buckets: 0=flush-completing, 1=board-pairing, 2=straight-connected, 3=brick
  std::vector<int> buckets[4];
  for (int tl = 0; tl < kTurnRemaining; ++tl) {
    Card c = tloc_to_card[tl];
    int r = card_rank(c), s = card_suit(c);
    if (suit_cnt[s] >= 2) {
      buckets[0].push_back(tl);
    } else if (rank_cnt[r] >= 1) {
      buckets[1].push_back(tl);
    } else {
      int near = 0;
      for (Card bc : tboard) if (std::abs(card_rank(bc) - r) <= 2) ++near;
      if (near >= 2) buckets[2].push_back(tl);
      else buckets[3].push_back(tl);
    }
  }

  target_r = std::clamp(target_r, 1, kTurnRemaining);
  int picks[4] = {0, 0, 0, 0};
  double rem[4] = {0.0, 0.0, 0.0, 0.0};
  int assigned = 0;
  for (int b = 0; b < 4; ++b) {
    if (buckets[b].empty()) continue;
    double ex = static_cast<double>(target_r) * static_cast<double>(buckets[b].size()) / 48.0;
    picks[b] = std::min<int>(static_cast<int>(buckets[b].size()),
                             std::max<int>(target_r >= 4 ? 1 : 0, static_cast<int>(std::floor(ex))));
    rem[b] = ex - picks[b];
    assigned += picks[b];
  }
  while (assigned > target_r) {
    int best = -1;
    double worst_r = 1e9;
    for (int b = 0; b < 4; ++b) {
      if (picks[b] > 1 && rem[b] < worst_r) { worst_r = rem[b]; best = b; }
    }
    if (best < 0) break;
    --picks[best]; --assigned;
  }
  while (assigned < target_r) {
    int best = -1;
    double best_r = -1e9;
    for (int b = 0; b < 4; ++b) {
      if (picks[b] < static_cast<int>(buckets[b].size()) && rem[b] > best_r) {
        best_r = rem[b]; best = b;
      }
    }
    if (best < 0) break;
    ++picks[best]; rem[best] -= 1.0; ++assigned;
  }

  std::vector<StratRiverPick> out;
  double w_sum = 0.0;
  for (int b = 0; b < 4; ++b) {
    if (picks[b] <= 0) continue;
    double bw = static_cast<double>(buckets[b].size()) / 48.0;
    double pw = bw / static_cast<double>(picks[b]);
    size_t sz = buckets[b].size();
    for (int k = 0; k < picks[b]; ++k) {
      size_t idx = std::min(sz - 1, static_cast<size_t>((k + 0.5) * sz / picks[b]));
      int tl = buckets[b][idx];
      out.push_back({tl, tloc_to_card[tl], static_cast<float>(pw)});
      w_sum += pw;
    }
  }
  for (auto& sp : out) sp.weight = static_cast<float>(sp.weight / w_sum);
  return out;
}

}  // namespace

// ============================================================================
// 1. CudaPlo5RiverSolver Implementation
// ============================================================================

struct CudaPlo5RiverSolver::Impl {
  GameTree tree;
  SortedRiverHands hands;
  std::vector<float> h_init[2];
  int n = 0;
  int iter = 0;
  size_t total_vram = 0;

  uint32_t* d_packed = nullptr;
  int32_t* d_ro = nullptr;
  float* d_init[2] = {nullptr, nullptr};
  float* d_reg = nullptr;
  float* d_lir = nullptr;
  float* d_cur = nullptr;
  float* d_cum = nullptr;
  float* d_rh = nullptr;
  float* d_ro_buf = nullptr;
  float* d_cfv = nullptr;
  int32_t* d_ch = nullptr;
  int32_t* d_fids = nullptr;
  float* d_fpay[2] = {nullptr, nullptr};
  int32_t* d_sdids = nullptr;
  float* d_sdhn = nullptr;
  float* d_sdht = nullptr;
  float* d_r4 = nullptr;

  std::vector<uint8_t*> d_lock_mask;
  std::vector<float*> d_lock_strat;

  template <typename T>
  void alloc(T*& p, size_t cnt, const char* name) {
    size_t bytes = cnt * sizeof(T);
    cuda_check(cudaMalloc(&p, bytes), name);
    total_vram += bytes;
  }

  ~Impl() {
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(d_packed); f(d_ro); f(d_init[0]); f(d_init[1]);
    f(d_reg); f(d_lir); f(d_cur); f(d_cum);
    f(d_rh); f(d_ro_buf); f(d_cfv); f(d_ch);
    f(d_fids); f(d_fpay[0]); f(d_fpay[1]);
    f(d_sdids); f(d_sdhn); f(d_sdht); f(d_r4);
    for (auto*& p : d_lock_mask) f(p);
    for (auto*& p : d_lock_strat) f(p);
  }
};

CudaPlo5RiverSolver::CudaPlo5RiverSolver(const GameTree& tree, const SortedRiverHands& hands,
                                         std::span<const float> oop_init_sorted,
                                         std::span<const float> ip_init_sorted)
    : impl_(std::make_unique<Impl>()) {
  auto& im = *impl_;
  im.tree = tree;
  im.hands = hands;
  im.n = hands.num_combos;
  im.h_init[0].assign(oop_init_sorted.begin(), oop_init_sorted.end());
  im.h_init[1].assign(ip_init_sorted.begin(), ip_init_sorted.end());
  im.d_lock_mask.assign(tree.action_nodes.size(), nullptr);
  im.d_lock_strat.assign(tree.action_nodes.size(), nullptr);

  im.alloc(im.d_packed, im.n, "p5r_pk");
  cudaMemcpy(im.d_packed, hands.sorted_packed.data(), im.n * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_ro, hands.rank_offsets.size(), "p5r_ro");
  cudaMemcpy(im.d_ro, hands.rank_offsets.data(), hands.rank_offsets.size() * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_init[0], im.n, "p5r_i0");
  im.alloc(im.d_init[1], im.n, "p5r_i1");
  cudaMemcpy(im.d_init[0], oop_init_sorted.data(), im.n * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(im.d_init[1], ip_init_sorted.data(), im.n * 4, cudaMemcpyHostToDevice);

  size_t es = static_cast<size_t>(tree.total_action_edges) * im.n;
  size_t ns = static_cast<size_t>(tree.nodes.size()) * im.n;
  im.alloc(im.d_reg, es, "p5r_reg"); cudaMemset(im.d_reg, 0, es * 4);
  im.alloc(im.d_lir, es, "p5r_lir"); cudaMemset(im.d_lir, 0, es * 4);
  im.alloc(im.d_cur, es, "p5r_cur");
  im.alloc(im.d_cum, es, "p5r_cum"); cudaMemset(im.d_cum, 0, es * 4);
  im.alloc(im.d_rh, ns, "p5r_rh");
  im.alloc(im.d_ro_buf, ns, "p5r_rob");
  im.alloc(im.d_cfv, ns, "p5r_cfv");

  if (tree.total_action_edges > 0) {
    std::vector<int32_t> ch(tree.total_action_edges);
    for (size_t aid = 0; aid < tree.action_nodes.size(); ++aid) {
      const TreeNode& node = tree.nodes[tree.action_nodes[aid]];
      for (int a = 0; a < node.num_actions; ++a)
        ch[tree.node_edge_offset[aid] + a] = tree.actions[node.action_offset + a].child;
    }
    im.alloc(im.d_ch, ch.size(), "p5r_ch");
    cudaMemcpy(im.d_ch, ch.data(), ch.size() * 4, cudaMemcpyHostToDevice);
  }

  const float P0 = tree.config.initial_pot;
  const int nf = static_cast<int>(tree.fold_nodes.size());
  if (nf > 0) {
    im.alloc(im.d_fids, nf, "p5r_fids");
    cudaMemcpy(im.d_fids, tree.fold_nodes.data(), nf * 4, cudaMemcpyHostToDevice);
    for (int tr = 0; tr < 2; ++tr) {
      std::vector<float> pay(nf);
      for (int i = 0; i < nf; ++i) {
        const TreeNode& fn = tree.nodes[tree.fold_nodes[i]];
        pay[i] = (fn.player == tr) ? (P0 + fn.invested[1 - tr]) : (-fn.invested[tr]);
      }
      im.alloc(im.d_fpay[tr], nf, "p5r_fpay");
      cudaMemcpy(im.d_fpay[tr], pay.data(), nf * 4, cudaMemcpyHostToDevice);
    }
  }

  const int nsd = static_cast<int>(tree.showdown_nodes.size());
  if (nsd > 0) {
    std::vector<float> hn(nsd), ht(nsd);
    for (int i = 0; i < nsd; ++i) {
      const TreeNode& sn = tree.nodes[tree.showdown_nodes[i]];
      hn[i] = 0.5f * (P0 - sn.rake);
      ht[i] = hn[i] + sn.invested[0];
    }
    im.alloc(im.d_sdids, nsd, "p5r_sdids");
    im.alloc(im.d_sdhn, nsd, "p5r_sdhn");
    im.alloc(im.d_sdht, nsd, "p5r_sdht");
    cudaMemcpy(im.d_sdids, tree.showdown_nodes.data(), nsd * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(im.d_sdhn, hn.data(), nsd * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(im.d_sdht, ht.data(), nsd * 4, cudaMemcpyHostToDevice);
  }

  const int max_b = std::max(1, std::max(nf, nsd));
  im.alloc(im.d_r4, static_cast<size_t>(max_b) * kRivR4Size, "p5r_r4");

  cuda_check(cudaFuncSetAttribute(p5_riv_fold_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  kRivSmemFloats * sizeof(float)), "smem p5rf");
  cuda_check(cudaFuncSetAttribute(p5_riv_showdown_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  kRivSmemFloats * sizeof(float)), "smem p5rs");
}

CudaPlo5RiverSolver::~CudaPlo5RiverSolver() = default;

void CudaPlo5RiverSolver::set_node_lock(const NodeLock& lock) {
  auto& im = *impl_;
  int32_t aid = lock.action_node_id;
  if (aid < 0 || aid >= static_cast<int32_t>(im.tree.action_nodes.size())) return;
  if (!im.d_lock_mask[aid]) im.alloc(im.d_lock_mask[aid], im.n, "p5r_lm");
  if (!im.d_lock_strat[aid]) im.alloc(im.d_lock_strat[aid], lock.fixed_strat.size(), "p5r_ls");
  cudaMemcpy(im.d_lock_mask[aid], lock.is_locked.data(), im.n, cudaMemcpyHostToDevice);
  cudaMemcpy(im.d_lock_strat[aid], lock.fixed_strat.data(), lock.fixed_strat.size() * 4, cudaMemcpyHostToDevice);
}

void CudaPlo5RiverSolver::step(int num_iterations) {
  auto& im = *impl_;
  const int grid = (im.n + 255) / 256;
  constexpr size_t kSmem = kRivSmemFloats * sizeof(float);
  const int nf = static_cast<int>(im.tree.fold_nodes.size());
  const int nsd = static_cast<int>(im.tree.showdown_nodes.size());

  for (int it = 0; it < num_iterations; ++it) {
    ++im.iter;
    const float w_t = static_cast<float>(im.iter) * static_cast<float>(im.iter);
    for (int tr = 0; tr < 2; ++tr) {
      cudaMemcpy(im.d_rh, im.d_init[tr], static_cast<size_t>(im.n) * 4, cudaMemcpyDeviceToDevice);
      cudaMemcpy(im.d_ro_buf, im.d_init[1 - tr], static_cast<size_t>(im.n) * 4, cudaMemcpyDeviceToDevice);

      for (size_t aid = 0; aid < im.tree.action_nodes.size(); ++aid) {
        int32_t nid = im.tree.action_nodes[aid];
        const TreeNode& node = im.tree.nodes[nid];
        int32_t off = im.tree.node_edge_offset[aid];
        p5_riv_forward_fp32_kernel<<<grid, 256>>>(
            im.n, node.num_actions, nid, off, (node.player == tr) ? 1 : 0, w_t,
            im.d_reg, im.d_lir, im.d_cum, im.d_cur, im.d_lock_mask[aid], im.d_lock_strat[aid],
            im.d_ch + off, im.d_rh, im.d_ro_buf);
      }

      if (nf > 0) {
        p5_riv_fold_kernel<<<nf, 1024, kSmem>>>(
            im.n, im.d_packed, im.d_fids, im.d_fpay[tr], im.d_ro_buf, im.d_r4, im.d_cfv);
      }
      if (nsd > 0) {
        p5_riv_showdown_kernel<<<nsd, 1024, kSmem>>>(
            im.n, im.hands.num_ranks, im.d_packed, im.d_ro, im.d_sdids, im.d_sdhn, im.d_sdht,
            im.d_ro_buf, im.d_r4, im.d_cfv);
      }

      for (int aid = static_cast<int>(im.tree.action_nodes.size()) - 1; aid >= 0; --aid) {
        int32_t nid = im.tree.action_nodes[aid];
        const TreeNode& node = im.tree.nodes[nid];
        int32_t off = im.tree.node_edge_offset[aid];
        p5_riv_backward_fp32_kernel<<<grid, 256>>>(
            im.n, node.num_actions, nid, off, (node.player == tr) ? 1 : 0,
            im.d_cur, im.d_reg, im.d_lir, im.d_lock_mask[aid], im.d_ch + off, im.d_cfv);
      }
    }
  }
}

void CudaPlo5RiverSolver::sync() { cuda_check(cudaDeviceSynchronize(), "p5r sync"); }

std::vector<float> CudaPlo5RiverSolver::get_average_strategy() const {
  const auto& im = *impl_;
  size_t total = static_cast<size_t>(im.tree.total_action_edges) * im.n;
  std::vector<float> cum(total);
  cudaMemcpy(cum.data(), im.d_cum, total * 4, cudaMemcpyDeviceToHost);
  std::vector<float> avg(total, 0.0f);
  for (size_t aid = 0; aid < im.tree.action_nodes.size(); ++aid) {
    int na = im.tree.nodes[im.tree.action_nodes[aid]].num_actions;
    size_t base = static_cast<size_t>(im.tree.node_edge_offset[aid]) * im.n;
    float inv_a = 1.0f / static_cast<float>(na);
    for (int h = 0; h < im.n; ++h) {
      float sum = 0.0f;
      for (int a = 0; a < na; ++a) sum += cum[base + static_cast<size_t>(a) * im.n + h];
      for (int a = 0; a < na; ++a)
        avg[base + static_cast<size_t>(a) * im.n + h] =
            (sum > 1e-20f) ? (cum[base + static_cast<size_t>(a) * im.n + h] / sum) : inv_a;
    }
  }
  return avg;
}

ExploitabilityResult CudaPlo5RiverSolver::compute_exploitability() const {
  const auto& im = *impl_;
  auto avg = get_average_strategy();
  return compute_river_exploitability(im.tree, im.hands, im.h_init[0], im.h_init[1], avg);
}

int CudaPlo5RiverSolver::iteration() const noexcept { return impl_->iter; }
size_t CudaPlo5RiverSolver::vram_bytes() const noexcept { return impl_->total_vram; }

// ============================================================================
// 2. CudaPlo5TurnSolver Implementation (Exact Turn + All 48 Rivers!)
// ============================================================================

struct RiverSubgameP5 {
  int32_t turn_chance_nid = -1;
  float turn_invested = 0.0f;
  GameTree riv_tree;
  __nv_bfloat16 *d_reg = nullptr, *d_lir = nullptr;
  float* d_cum = nullptr;
  int32_t *d_ch = nullptr, *d_sdids = nullptr, *d_fids = nullptr;
  float *d_sdhn = nullptr, *d_sdht = nullptr, *d_fpay[2] = {nullptr, nullptr};

  void free_gpu() {
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(d_reg); f(d_lir); f(d_cum); f(d_ch);
    f(d_sdids); f(d_sdhn); f(d_sdht);
    f(d_fids); f(d_fpay[0]); f(d_fpay[1]);
  }
};

struct CudaPlo5TurnSolver::Impl {
  BetTreeConfig turn_cfg, river_cfg;
  std::array<Card, 4> board{};
  GameTree turn_tree;
  std::vector<RiverSubgameP5> riv_groups;

  std::array<Card, kTurnRemaining> tloc_to_card{};
  std::vector<uint32_t> act_turn_packed;
  std::vector<float> act_oop, act_ip;

  int n_turn = 0;
  int n_riv_stride = 0;
  int num_canon_rivs = kTurnRemaining;
  int iter = 0;
  size_t total_vram = 0;

  uint32_t *d_t_packed = nullptr, *d_r_packed = nullptr;
  float *d_t_init[2] = {nullptr, nullptr};
  __nv_bfloat16 *d_t_reg = nullptr, *d_t_lir = nullptr, *d_t_cur = nullptr;
  float *d_t_cum = nullptr, *d_t_rh = nullptr, *d_t_ro = nullptr, *d_t_cfv = nullptr;
  int32_t *d_t_ch = nullptr, *d_t_fids = nullptr;
  float *d_t_fpay[2] = {nullptr, nullptr};

  int32_t *d_canon_r2t = nullptr, *d_full_to_canon = nullptr, *d_full_scat = nullptr;
  int32_t *d_r_ro = nullptr, *d_r_rs = nullptr, *d_r_nr = nullptr, *d_r_an = nullptr;
  int max_r_nodes = 0, max_r_edges = 0;
  __nv_bfloat16* d_r_cur = nullptr;
  float *d_r_rh = nullptr, *d_r_ro_buf = nullptr, *d_r_cfv = nullptr;
  float *d_r4_turn = nullptr, *d_r4_riv = nullptr;

  template <typename T>
  void alloc(T*& p, size_t cnt, const char* name) {
    size_t bytes = cnt * sizeof(T);
    cuda_check(cudaMalloc(&p, bytes), name);
    total_vram += bytes;
  }

  ~Impl() {
    for (auto& rg : riv_groups) rg.free_gpu();
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(d_t_packed); f(d_r_packed); f(d_t_init[0]); f(d_t_init[1]);
    f(d_t_reg); f(d_t_lir); f(d_t_cur); f(d_t_cum);
    f(d_t_rh); f(d_t_ro); f(d_t_cfv); f(d_t_ch);
    f(d_t_fids); f(d_t_fpay[0]); f(d_t_fpay[1]);
    f(d_canon_r2t); f(d_full_to_canon); f(d_full_scat);
    f(d_r_ro); f(d_r_rs); f(d_r_nr); f(d_r_an);
    f(d_r_cur); f(d_r_rh); f(d_r_ro_buf); f(d_r_cfv);
    f(d_r4_turn); f(d_r4_riv);
  }
};

CudaPlo5TurnSolver::CudaPlo5TurnSolver(const BetTreeConfig& turn_cfg,
                                       const BetTreeConfig& river_cfg,
                                       const std::array<Card, 4>& turn_board,
                                       std::span<const float> oop_turn_full,
                                       std::span<const float> ip_turn_full)
    : impl_(std::make_unique<Impl>()) {
  auto& im = *impl_;
  im.turn_cfg = turn_cfg;
  im.river_cfg = river_cfg;
  im.board = turn_board;
  im.turn_tree = GameTree::build_river(turn_cfg);

  std::array<int8_t, kDeckSize> card_to_tloc{};
  card_to_tloc.fill(-1);
  CardMask tmask = 0;
  for (Card c : turn_board) tmask |= card_bit(c);
  int loc = 0;
  for (Card c = 0; c < kDeckSize; ++c) {
    if (!(tmask & card_bit(c))) {
      card_to_tloc[c] = static_cast<int8_t>(loc);
      im.tloc_to_card[loc++] = c;
    }
  }

  std::vector<int32_t> full_to_act(kNumPlo5TurnCombos, -1);
  int32_t tidx = 0;
  for (int c4 = 4; c4 < kTurnRemaining; ++c4)
    for (int c3 = 3; c3 < c4; ++c3)
      for (int c2 = 2; c2 < c3; ++c2)
        for (int c1 = 1; c1 < c2; ++c1)
          for (int c0 = 0; c0 < c1; ++c0) {
            if (oop_turn_full[tidx] > 0.0f || ip_turn_full[tidx] > 0.0f) {
              full_to_act[tidx] = static_cast<int32_t>(im.act_turn_packed.size());
              im.act_turn_packed.push_back(pack5(c0, c1, c2, c3, c4));
              im.act_oop.push_back(oop_turn_full[tidx]);
              im.act_ip.push_back(ip_turn_full[tidx]);
            }
            ++tidx;
          }
  im.n_turn = static_cast<int>(im.act_turn_packed.size());

  const BoardSymmetry sym = BoardSymmetry::from_board(turn_board);
  const bool use_iso = plo5_ranges_symmetric<kTurnRemaining>(
      im.tloc_to_card, card_to_tloc, im.act_turn_packed, full_to_act, sym, im.act_oop, im.act_ip);

  std::vector<int32_t> canon_tloc_riv;
  std::array<int32_t, kTurnRemaining> full_to_canon{};
  std::array<SuitPerm, kTurnRemaining> full_to_inv_perm{};
  if (use_iso) {
    auto crun = build_canonical_runouts(turn_board);
    im.num_canon_rivs = static_cast<int>(crun.canonical_cards.size());
    canon_tloc_riv.resize(im.num_canon_rivs);
    for (int cr = 0; cr < im.num_canon_rivs; ++cr)
      canon_tloc_riv[cr] = card_to_tloc[crun.canonical_cards[cr]];
    for (int r = 0; r < kTurnRemaining; ++r) {
      Card rc = im.tloc_to_card[r];
      full_to_canon[r] = crun.card_to_canon[rc];
      full_to_inv_perm[r] = invert_perm(crun.card_to_perm[rc]);
    }
  } else {
    im.num_canon_rivs = kTurnRemaining;
    canon_tloc_riv.resize(kTurnRemaining);
    for (int r = 0; r < kTurnRemaining; ++r) {
      canon_tloc_riv[r] = r;
      full_to_canon[r] = r;
      full_to_inv_perm[r] = {0, 1, 2, 3};
    }
  }

  struct CanonRivLayout {
    std::vector<uint32_t> sorted_packed;
    std::vector<int32_t> sorted_to_act_turn;
    std::vector<int32_t> rank_offsets;
    int num_ranks = 0;
  };
  std::vector<CanonRivLayout> layouts(im.num_canon_rivs);
  int max_rn = 0;

  for (int cr = 0; cr < im.num_canon_rivs; ++cr) {
    const int r_tloc = canon_tloc_riv[cr];
    std::array<Card, 5> rboard = {turn_board[0], turn_board[1], turn_board[2], turn_board[3],
                                  im.tloc_to_card[r_tloc]};
    auto rtbl = RiverBoardTable::build(rboard);

    auto map_tl = [&](int tl) { return (tl < r_tloc) ? tl : (tl - 1); };
    std::vector<uint32_t> raw_sc, raw_pk;
    std::vector<int32_t> raw_tidx;
    raw_sc.reserve(im.n_turn); raw_pk.reserve(im.n_turn); raw_tidx.reserve(im.n_turn);

    for (int i = 0; i < im.n_turn; ++i) {
      uint32_t p = im.act_turn_packed[i];
      int t0 = p & 63, t1 = (p >> 6) & 63, t2 = (p >> 12) & 63, t3 = (p >> 18) & 63,
          t4 = (p >> 24) & 63;
      if (t0 == r_tloc || t1 == r_tloc || t2 == r_tloc || t3 == r_tloc || t4 == r_tloc) continue;
      int r0 = map_tl(t0), r1 = map_tl(t1), r2 = map_tl(t2), r3 = map_tl(t3), r4 = map_tl(t4);
      uint32_t sc = std::max({rtbl.plo_pair_score[colex2(r0, r1)], rtbl.plo_pair_score[colex2(r0, r2)],
                              rtbl.plo_pair_score[colex2(r0, r3)], rtbl.plo_pair_score[colex2(r0, r4)],
                              rtbl.plo_pair_score[colex2(r1, r2)], rtbl.plo_pair_score[colex2(r1, r3)],
                              rtbl.plo_pair_score[colex2(r1, r4)], rtbl.plo_pair_score[colex2(r2, r3)],
                              rtbl.plo_pair_score[colex2(r2, r4)], rtbl.plo_pair_score[colex2(r3, r4)]});
      raw_sc.push_back(sc);
      raw_pk.push_back(pack5(r0, r1, r2, r3, r4));
      raw_tidx.push_back(i);
    }

    std::vector<uint32_t> uniq = raw_sc;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());

    auto& L = layouts[cr];
    L.num_ranks = static_cast<int>(uniq.size());
    const int rn = static_cast<int>(raw_sc.size());
    max_rn = std::max(max_rn, rn);
    std::vector<uint16_t> dr(rn);
    L.rank_offsets.assign(L.num_ranks + 1, 0);
    for (int i = 0; i < rn; ++i) {
      uint16_t r = static_cast<uint16_t>(
          std::lower_bound(uniq.begin(), uniq.end(), raw_sc[i]) - uniq.begin());
      dr[i] = r;
      ++L.rank_offsets[r + 1];
    }
    for (int r = 0; r < L.num_ranks; ++r) L.rank_offsets[r + 1] += L.rank_offsets[r];
    std::vector<int32_t> wp = L.rank_offsets;
    L.sorted_packed.resize(rn);
    L.sorted_to_act_turn.resize(rn);
    for (int i = 0; i < rn; ++i) {
      int32_t dst = wp[dr[i]]++;
      L.sorted_packed[dst] = raw_pk[i];
      L.sorted_to_act_turn[dst] = raw_tidx[i];
    }
  }
  im.n_riv_stride = max_rn;

  std::vector<int32_t> h_full_scat(static_cast<size_t>(kTurnRemaining) * im.n_riv_stride, -1);
  for (int r_full = 0; r_full < kTurnRemaining; ++r_full) {
    int cr = full_to_canon[r_full];
    const auto& inv_p = full_to_inv_perm[r_full];
    std::array<int8_t, kTurnRemaining> lp{};
    for (int lc = 0; lc < kTurnRemaining; ++lc)
      lp[lc] = card_to_tloc[permute_card(im.tloc_to_card[lc], inv_p)];
    const auto& base_r2t = layouts[cr].sorted_to_act_turn;
    int32_t* dst = h_full_scat.data() + static_cast<size_t>(r_full) * im.n_riv_stride;
    if (inv_p == SuitPerm{0, 1, 2, 3}) {
      std::copy(base_r2t.begin(), base_r2t.end(), dst);
    } else {
      for (size_t s = 0; s < base_r2t.size(); ++s) {
        int32_t full_j = permute_plo5_combo<kTurnRemaining>(im.act_turn_packed[base_r2t[s]], lp);
        dst[s] = full_to_act[full_j];
      }
    }
  }

  std::vector<uint32_t> h_rp(static_cast<size_t>(im.num_canon_rivs) * im.n_riv_stride, 0);
  std::vector<int32_t> h_cr2t(static_cast<size_t>(im.num_canon_rivs) * im.n_riv_stride, -1);
  std::vector<int32_t> h_ro, h_rs(im.num_canon_rivs), h_nr(im.num_canon_rivs), h_an(im.num_canon_rivs);
  for (int cr = 0; cr < im.num_canon_rivs; ++cr) {
    const auto& L = layouts[cr];
    std::copy(L.sorted_packed.begin(), L.sorted_packed.end(), h_rp.begin() + static_cast<size_t>(cr) * im.n_riv_stride);
    std::copy(L.sorted_to_act_turn.begin(), L.sorted_to_act_turn.end(), h_cr2t.begin() + static_cast<size_t>(cr) * im.n_riv_stride);
    h_rs[cr] = static_cast<int32_t>(h_ro.size());
    h_nr[cr] = L.num_ranks;
    h_an[cr] = static_cast<int32_t>(L.sorted_packed.size());
    h_ro.insert(h_ro.end(), L.rank_offsets.begin(), L.rank_offsets.end());
  }

  im.alloc(im.d_t_packed, im.n_turn, "p5t_tp");
  cudaMemcpy(im.d_t_packed, im.act_turn_packed.data(), im.n_turn * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_t_init[0], im.n_turn, "p5t_i0");
  im.alloc(im.d_t_init[1], im.n_turn, "p5t_i1");
  cudaMemcpy(im.d_t_init[0], im.act_oop.data(), im.n_turn * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(im.d_t_init[1], im.act_ip.data(), im.n_turn * 4, cudaMemcpyHostToDevice);

  im.alloc(im.d_r_packed, h_rp.size(), "p5t_rp"); cudaMemcpy(im.d_r_packed, h_rp.data(), h_rp.size() * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_canon_r2t, h_cr2t.size(), "p5t_r2t"); cudaMemcpy(im.d_canon_r2t, h_cr2t.data(), h_cr2t.size() * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_full_to_canon, kTurnRemaining, "p5t_f2c"); cudaMemcpy(im.d_full_to_canon, full_to_canon.data(), kTurnRemaining * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_full_scat, h_full_scat.size(), "p5t_fscat"); cudaMemcpy(im.d_full_scat, h_full_scat.data(), h_full_scat.size() * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_r_ro, h_ro.size(), "p5t_ro"); cudaMemcpy(im.d_r_ro, h_ro.data(), h_ro.size() * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_r_rs, im.num_canon_rivs, "p5t_rs"); cudaMemcpy(im.d_r_rs, h_rs.data(), im.num_canon_rivs * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_r_nr, im.num_canon_rivs, "p5t_nr"); cudaMemcpy(im.d_r_nr, h_nr.data(), im.num_canon_rivs * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_r_an, im.num_canon_rivs, "p5t_an"); cudaMemcpy(im.d_r_an, h_an.data(), im.num_canon_rivs * 4, cudaMemcpyHostToDevice);

  size_t te = static_cast<size_t>(im.turn_tree.total_action_edges) * im.n_turn;
  size_t tn = static_cast<size_t>(im.turn_tree.nodes.size()) * im.n_turn;
  im.alloc(im.d_t_reg, te, "p5t_reg"); cudaMemset(im.d_t_reg, 0, te * 2);
  im.alloc(im.d_t_lir, te, "p5t_lir"); cudaMemset(im.d_t_lir, 0, te * 2);
  im.alloc(im.d_t_cur, te, "p5t_cur");
  im.alloc(im.d_t_cum, te, "p5t_cum"); cudaMemset(im.d_t_cum, 0, te * 4);
  im.alloc(im.d_t_rh, tn, "p5t_rh");
  im.alloc(im.d_t_ro, tn, "p5t_ro");
  im.alloc(im.d_t_cfv, tn, "p5t_cfv");

  auto upload_ch = [&](const GameTree& tr, int32_t*& d_ch) {
    if (tr.total_action_edges == 0) return;
    std::vector<int32_t> ch(tr.total_action_edges);
    for (size_t aid = 0; aid < tr.action_nodes.size(); ++aid) {
      const TreeNode& node = tr.nodes[tr.action_nodes[aid]];
      for (int a = 0; a < node.num_actions; ++a)
        ch[tr.node_edge_offset[aid] + a] = tr.actions[node.action_offset + a].child;
    }
    im.alloc(d_ch, ch.size(), "p5t_ch");
    cudaMemcpy(d_ch, ch.data(), ch.size() * 4, cudaMemcpyHostToDevice);
  };
  upload_ch(im.turn_tree, im.d_t_ch);

  const float P0 = turn_cfg.initial_pot;
  int ntf = static_cast<int>(im.turn_tree.fold_nodes.size());
  if (ntf > 0) {
    im.alloc(im.d_t_fids, ntf, "p5t_fids");
    cudaMemcpy(im.d_t_fids, im.turn_tree.fold_nodes.data(), ntf * 4, cudaMemcpyHostToDevice);
    for (int tr = 0; tr < 2; ++tr) {
      std::vector<float> pay(ntf);
      for (int i = 0; i < ntf; ++i) {
        const TreeNode& fn = im.turn_tree.nodes[im.turn_tree.fold_nodes[i]];
        pay[i] = (fn.player == tr) ? (P0 + fn.invested[1 - tr]) : (-fn.invested[tr]);
      }
      im.alloc(im.d_t_fpay[tr], ntf, "p5t_fpay");
      cudaMemcpy(im.d_t_fpay[tr], pay.data(), ntf * 4, cudaMemcpyHostToDevice);
    }
    im.alloc(im.d_r4_turn, static_cast<size_t>(ntf) * kTurnR4Size, "p5t_r4t");
  }

  im.riv_groups.resize(im.turn_tree.showdown_nodes.size());
  int max_r_blocks = 1;
  for (size_t ti = 0; ti < im.turn_tree.showdown_nodes.size(); ++ti) {
    auto& rg = im.riv_groups[ti];
    rg.turn_chance_nid = im.turn_tree.showdown_nodes[ti];
    const TreeNode& tcn = im.turn_tree.nodes[rg.turn_chance_nid];
    rg.turn_invested = tcn.invested[0];

    BetTreeConfig rcfg = river_cfg;
    rcfg.initial_pot = tcn.pot;
    rcfg.effective_stack = std::max(0.0f, turn_cfg.effective_stack - rg.turn_invested);
    if (rcfg.effective_stack < 1e-3f) {
      rg.riv_tree.config = rcfg;
      TreeNode sd{};
      sd.type = NodeType::Showdown;
      sd.pot = tcn.pot;
      sd.rake = tcn.rake;
      sd.showdown_id = 0;
      rg.riv_tree.nodes.push_back(sd);
      rg.riv_tree.showdown_nodes.push_back(0);
    } else {
      rg.riv_tree = GameTree::build_river(rcfg);
    }

    im.max_r_nodes = std::max<int>(im.max_r_nodes, static_cast<int>(rg.riv_tree.nodes.size()));
    im.max_r_edges = std::max<int>(im.max_r_edges, rg.riv_tree.total_action_edges);
    max_r_blocks = std::max<int>(max_r_blocks,
        im.num_canon_rivs * std::max<int>(static_cast<int>(rg.riv_tree.showdown_nodes.size()),
                                          static_cast<int>(rg.riv_tree.fold_nodes.size())));

    if (rg.riv_tree.total_action_edges > 0) {
      size_t re = static_cast<size_t>(im.num_canon_rivs) * rg.riv_tree.total_action_edges * im.n_riv_stride;
      im.alloc(rg.d_reg, re, "p5r_reg"); cudaMemset(rg.d_reg, 0, re * 2);
      im.alloc(rg.d_lir, re, "p5r_lir"); cudaMemset(rg.d_lir, 0, re * 2);
      im.alloc(rg.d_cum, re, "p5r_cum"); cudaMemset(rg.d_cum, 0, re * 4);
      upload_ch(rg.riv_tree, rg.d_ch);
    }

    int nsd = static_cast<int>(rg.riv_tree.showdown_nodes.size());
    if (nsd > 0) {
      std::vector<float> hn(nsd), ht(nsd);
      for (int i = 0; i < nsd; ++i) {
        const TreeNode& sn = rg.riv_tree.nodes[rg.riv_tree.showdown_nodes[i]];
        hn[i] = 0.5f * (P0 - sn.rake);
        ht[i] = hn[i] + rg.turn_invested + sn.invested[0];
      }
      im.alloc(rg.d_sdids, nsd, "p5r_sdids"); cudaMemcpy(rg.d_sdids, rg.riv_tree.showdown_nodes.data(), nsd * 4, cudaMemcpyHostToDevice);
      im.alloc(rg.d_sdhn, nsd, "p5r_sdhn"); cudaMemcpy(rg.d_sdhn, hn.data(), nsd * 4, cudaMemcpyHostToDevice);
      im.alloc(rg.d_sdht, nsd, "p5r_sdht"); cudaMemcpy(rg.d_sdht, ht.data(), nsd * 4, cudaMemcpyHostToDevice);
    }

    int nrf = static_cast<int>(rg.riv_tree.fold_nodes.size());
    if (nrf > 0) {
      im.alloc(rg.d_fids, nrf, "p5r_fids"); cudaMemcpy(rg.d_fids, rg.riv_tree.fold_nodes.data(), nrf * 4, cudaMemcpyHostToDevice);
      for (int tr = 0; tr < 2; ++tr) {
        std::vector<float> pay(nrf);
        for (int i = 0; i < nrf; ++i) {
          const TreeNode& fn = rg.riv_tree.nodes[rg.riv_tree.fold_nodes[i]];
          pay[i] = (fn.player == tr) ? (P0 + rg.turn_invested + fn.invested[1 - tr])
                                     : (-(rg.turn_invested + fn.invested[tr]));
        }
        im.alloc(rg.d_fpay[tr], nrf, "p5r_fpay"); cudaMemcpy(rg.d_fpay[tr], pay.data(), nrf * 4, cudaMemcpyHostToDevice);
      }
    }
  }

  if (im.max_r_edges > 0) {
    im.alloc(im.d_r_cur, static_cast<size_t>(im.num_canon_rivs) * im.max_r_edges * im.n_riv_stride, "p5r_cur");
  }
  size_t rn_f = static_cast<size_t>(im.num_canon_rivs) * im.max_r_nodes * im.n_riv_stride;
  im.alloc(im.d_r_rh, rn_f, "p5r_rh");
  im.alloc(im.d_r_ro_buf, rn_f, "p5r_rob");
  im.alloc(im.d_r_cfv, rn_f, "p5r_cfv");
  im.alloc(im.d_r4_riv, static_cast<size_t>(max_r_blocks) * kRivR4Size, "p5t_r4r");

  cuda_check(cudaFuncSetAttribute(p5_batch_fold_kernel<48, kTurnSmemFloats, kTurnR4Size>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  kTurnSmemFloats * sizeof(float)), "smem t_tf");
  cuda_check(cudaFuncSetAttribute(p5_batch_fold_kernel<47, kRivSmemFloats, kRivR4Size>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  kRivSmemFloats * sizeof(float)), "smem t_rf");
  cuda_check(cudaFuncSetAttribute(p5_batch_riv_showdown_kernel,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  kRivSmemFloats * sizeof(float)), "smem t_rs");
}

CudaPlo5TurnSolver::~CudaPlo5TurnSolver() = default;

void CudaPlo5TurnSolver::step(int num_iterations) {
  auto& im = *impl_;
  const int nt = im.n_turn;
  const int nr = im.n_riv_stride;
  const int R = im.num_canon_rivs;
  const int grid_t = (nt + 255) / 256;
  const int grid_r = (nr + 255) / 256;
  const float riv_chance_scale = 1.0f / 38.0f;  // 48 - 2*5 = 38 valid river cards per (h, o)!
  constexpr size_t kTSmem = kTurnSmemFloats * sizeof(float);
  constexpr size_t kRSmem = kRivSmemFloats * sizeof(float);

  for (int it = 0; it < num_iterations; ++it) {
    ++im.iter;
    const float w_t = static_cast<float>(im.iter) * static_cast<float>(im.iter);
    for (int tr = 0; tr < 2; ++tr) {
      cudaMemcpy(im.d_t_rh, im.d_t_init[tr], static_cast<size_t>(nt) * 4, cudaMemcpyDeviceToDevice);
      cudaMemcpy(im.d_t_ro, im.d_t_init[1 - tr], static_cast<size_t>(nt) * 4, cudaMemcpyDeviceToDevice);

      for (size_t aid = 0; aid < im.turn_tree.action_nodes.size(); ++aid) {
        int32_t nid = im.turn_tree.action_nodes[aid];
        const TreeNode& node = im.turn_tree.nodes[nid];
        int32_t off = im.turn_tree.node_edge_offset[aid];
        p5_batch_forward_bf16_kernel<<<dim3(grid_t, 1), 256>>>(
            nt, node.num_actions, static_cast<int>(im.turn_tree.nodes.size()),
            im.turn_tree.total_action_edges, nid, off, (node.player == tr) ? 1 : 0, w_t,
            im.d_t_reg, im.d_t_lir, im.d_t_cum, im.d_t_cur, im.d_t_ch + off, im.d_t_rh, im.d_t_ro);
      }

      if (!im.turn_tree.fold_nodes.empty()) {
        int ntf = static_cast<int>(im.turn_tree.fold_nodes.size());
        p5_batch_fold_kernel<48, kTurnSmemFloats, kTurnR4Size><<<ntf, 1024, kTSmem>>>(
            ntf, static_cast<int>(im.turn_tree.nodes.size()), nt, im.d_t_packed, nullptr,
            im.d_t_fids, im.d_t_fpay[tr], im.d_t_ro, im.d_r4_turn, im.d_t_cfv);
      }

      for (const auto& rg : im.riv_groups) {
        const int r_nodes = static_cast<int>(rg.riv_tree.nodes.size());
        const int r_edges = rg.riv_tree.total_action_edges;
        const size_t c_off = static_cast<size_t>(rg.turn_chance_nid) * nt;

        p5_gather_parent_to_child_kernel<<<dim3(grid_r, R), 256>>>(
            nr, r_nodes, im.d_canon_r2t, im.d_t_rh + c_off, im.d_t_ro + c_off,
            im.d_r_rh, im.d_r_ro_buf);

        for (size_t aid = 0; aid < rg.riv_tree.action_nodes.size(); ++aid) {
          int32_t nid = rg.riv_tree.action_nodes[aid];
          const TreeNode& node = rg.riv_tree.nodes[nid];
          int32_t off = rg.riv_tree.node_edge_offset[aid];
          p5_batch_forward_bf16_kernel<<<dim3(grid_r, R), 256>>>(
              nr, node.num_actions, r_nodes, r_edges, nid, off, (node.player == tr) ? 1 : 0, w_t,
              rg.d_reg, rg.d_lir, rg.d_cum, im.d_r_cur, rg.d_ch + off, im.d_r_rh, im.d_r_ro_buf);
        }

        int nsd = static_cast<int>(rg.riv_tree.showdown_nodes.size());
        if (nsd > 0) {
          p5_batch_riv_showdown_kernel<<<R * nsd, 1024, kRSmem>>>(
              nsd, r_nodes, nr, im.d_r_packed, im.d_r_ro, im.d_r_rs, im.d_r_nr,
              rg.d_sdids, rg.d_sdhn, rg.d_sdht, im.d_r_ro_buf, im.d_r4_riv, im.d_r_cfv);
        }

        int nrf = static_cast<int>(rg.riv_tree.fold_nodes.size());
        if (nrf > 0) {
          p5_batch_fold_kernel<47, kRivSmemFloats, kRivR4Size><<<R * nrf, 1024, kRSmem>>>(
              nrf, r_nodes, nr, im.d_r_packed, im.d_r_an, rg.d_fids, rg.d_fpay[tr],
              im.d_r_ro_buf, im.d_r4_riv, im.d_r_cfv);
        }

        for (int aid = static_cast<int>(rg.riv_tree.action_nodes.size()) - 1; aid >= 0; --aid) {
          int32_t nid = rg.riv_tree.action_nodes[aid];
          const TreeNode& node = rg.riv_tree.nodes[nid];
          int32_t off = rg.riv_tree.node_edge_offset[aid];
          p5_batch_backward_bf16_kernel<<<dim3(grid_r, R), 256>>>(
              nr, node.num_actions, r_nodes, r_edges, nid, off, (node.player == tr) ? 1 : 0,
              im.d_r_cur, rg.d_reg, rg.d_lir, rg.d_ch + off, im.d_r_cfv);
        }

        cudaMemset(im.d_t_cfv + c_off, 0, static_cast<size_t>(nt) * 4);
        p5_scatter_child_to_parent_kernel<<<dim3(grid_r, kTurnRemaining), 256>>>(
            nr, r_nodes, riv_chance_scale, im.d_full_to_canon, im.d_full_scat,
            im.d_r_cfv, im.d_t_cfv + c_off);
      }

      for (int aid = static_cast<int>(im.turn_tree.action_nodes.size()) - 1; aid >= 0; --aid) {
        int32_t nid = im.turn_tree.action_nodes[aid];
        const TreeNode& node = im.turn_tree.nodes[nid];
        int32_t off = im.turn_tree.node_edge_offset[aid];
        p5_batch_backward_bf16_kernel<<<dim3(grid_t, 1), 256>>>(
            nt, node.num_actions, static_cast<int>(im.turn_tree.nodes.size()),
            im.turn_tree.total_action_edges, nid, off, (node.player == tr) ? 1 : 0,
            im.d_t_cur, im.d_t_reg, im.d_t_lir, im.d_t_ch + off, im.d_t_cfv);
      }
    }
  }
}

void CudaPlo5TurnSolver::sync() { cuda_check(cudaDeviceSynchronize(), "p5t sync"); }

std::vector<float> CudaPlo5TurnSolver::get_turn_average_strategy() const {
  const auto& im = *impl_;
  size_t total = static_cast<size_t>(im.turn_tree.total_action_edges) * im.n_turn;
  std::vector<float> cum(total);
  cudaMemcpy(cum.data(), im.d_t_cum, total * 4, cudaMemcpyDeviceToHost);
  std::vector<float> avg(total, 0.0f);
  for (size_t aid = 0; aid < im.turn_tree.action_nodes.size(); ++aid) {
    int na = im.turn_tree.nodes[im.turn_tree.action_nodes[aid]].num_actions;
    size_t base = static_cast<size_t>(im.turn_tree.node_edge_offset[aid]) * im.n_turn;
    float inv_a = 1.0f / static_cast<float>(na);
    for (int h = 0; h < im.n_turn; ++h) {
      float sum = 0.0f;
      for (int a = 0; a < na; ++a) sum += cum[base + static_cast<size_t>(a) * im.n_turn + h];
      for (int a = 0; a < na; ++a)
        avg[base + static_cast<size_t>(a) * im.n_turn + h] =
            (sum > 1e-20f) ? (cum[base + static_cast<size_t>(a) * im.n_turn + h] / sum) : inv_a;
    }
  }
  return avg;
}

CudaPlo5TurnSolver::RiverDrillDown CudaPlo5TurnSolver::drill_down_to_river(
    int32_t turn_chance_idx, Card river_card) const {
  const auto& im = *impl_;
  if (turn_chance_idx < 0 || turn_chance_idx >= static_cast<int32_t>(im.turn_tree.showdown_nodes.size())) {
    throw std::out_of_range("turn_chance_idx out of range");
  }
  auto avg = get_turn_average_strategy();
  const int N = static_cast<int>(im.turn_tree.nodes.size());
  std::vector<std::vector<float>> r0(N), r1(N);
  r0[0] = im.act_oop;
  r1[0] = im.act_ip;
  for (size_t aid = 0; aid < im.turn_tree.action_nodes.size(); ++aid) {
    int32_t nid = im.turn_tree.action_nodes[aid];
    const TreeNode& node = im.turn_tree.nodes[nid];
    size_t base = static_cast<size_t>(im.turn_tree.node_edge_offset[aid]) * im.n_turn;
    for (int a = 0; a < node.num_actions; ++a) {
      int32_t ch = im.turn_tree.actions[node.action_offset + a].child;
      r0[ch].resize(im.n_turn);
      r1[ch].resize(im.n_turn);
      const float* sp = &avg[base + static_cast<size_t>(a) * im.n_turn];
      for (int h = 0; h < im.n_turn; ++h) {
        r0[ch][h] = r0[nid][h] * ((node.player == 0) ? sp[h] : 1.0f);
        r1[ch][h] = r1[nid][h] * ((node.player == 1) ? sp[h] : 1.0f);
      }
    }
  }

  int32_t cnid = im.turn_tree.showdown_nodes[turn_chance_idx];
  const TreeNode& tcn = im.turn_tree.nodes[cnid];
  int r_tloc = -1;
  for (int tl = 0; tl < kTurnRemaining; ++tl) {
    if (im.tloc_to_card[tl] == river_card) { r_tloc = tl; break; }
  }
  if (r_tloc < 0) throw std::invalid_argument("river_card collides with turn board");

  RiverDrillDown out;
  out.river_board = {im.board[0], im.board[1], im.board[2], im.board[3], river_card};
  out.pot = tcn.pot;
  out.effective_stack = std::max(0.0f, im.turn_cfg.effective_stack - tcn.invested[0]);

  auto rtbl = RiverBoardTable::build(out.river_board);
  auto map_tl = [&](int tl) { return (tl < r_tloc) ? tl : (tl - 1); };
  std::vector<uint32_t> raw_sc, raw_pk;
  std::vector<float> raw_oop, raw_ip;
  raw_sc.reserve(im.n_turn); raw_pk.reserve(im.n_turn);
  raw_oop.reserve(im.n_turn); raw_ip.reserve(im.n_turn);

  for (int i = 0; i < im.n_turn; ++i) {
    float wo = r0[cnid][i], wi = r1[cnid][i];
    if (wo <= 1e-12f && wi <= 1e-12f) continue;
    uint32_t p = im.act_turn_packed[i];
    int t0 = p & 63, t1 = (p >> 6) & 63, t2 = (p >> 12) & 63, t3 = (p >> 18) & 63,
        t4 = (p >> 24) & 63;
    if (t0 == r_tloc || t1 == r_tloc || t2 == r_tloc || t3 == r_tloc || t4 == r_tloc) continue;
    int c0 = map_tl(t0), c1 = map_tl(t1), c2 = map_tl(t2), c3 = map_tl(t3), c4 = map_tl(t4);
    uint32_t sc = std::max({rtbl.plo_pair_score[colex2(c0, c1)], rtbl.plo_pair_score[colex2(c0, c2)],
                            rtbl.plo_pair_score[colex2(c0, c3)], rtbl.plo_pair_score[colex2(c0, c4)],
                            rtbl.plo_pair_score[colex2(c1, c2)], rtbl.plo_pair_score[colex2(c1, c3)],
                            rtbl.plo_pair_score[colex2(c1, c4)], rtbl.plo_pair_score[colex2(c2, c3)],
                            rtbl.plo_pair_score[colex2(c2, c4)], rtbl.plo_pair_score[colex2(c3, c4)]});
    raw_sc.push_back(sc);
    raw_pk.push_back(pack5(c0, c1, c2, c3, c4));
    raw_oop.push_back(wo);
    raw_ip.push_back(wi);
  }

  std::vector<uint32_t> uniq = raw_sc;
  std::sort(uniq.begin(), uniq.end());
  uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());

  const int rn = static_cast<int>(raw_sc.size());
  out.hands.k = 5;
  out.hands.num_combos = rn;
  out.hands.num_ranks = static_cast<int>(uniq.size());
  out.hands.rank_offsets.assign(out.hands.num_ranks + 1, 0);
  std::vector<uint16_t> dr(rn);
  for (int i = 0; i < rn; ++i) {
    uint16_t r = static_cast<uint16_t>(
        std::lower_bound(uniq.begin(), uniq.end(), raw_sc[i]) - uniq.begin());
    dr[i] = r;
    ++out.hands.rank_offsets[r + 1];
  }
  for (int r = 0; r < out.hands.num_ranks; ++r)
    out.hands.rank_offsets[r + 1] += out.hands.rank_offsets[r];

  std::vector<int32_t> wp = out.hands.rank_offsets;
  out.hands.sorted_packed.resize(rn);
  out.hands.sorted_to_combo.resize(rn);
  out.oop_reach.resize(rn);
  out.ip_reach.resize(rn);
  for (int i = 0; i < rn; ++i) {
    int32_t dst = wp[dr[i]]++;
    out.hands.sorted_packed[dst] = raw_pk[i];
    out.hands.sorted_to_combo[dst] = i;
    out.oop_reach[dst] = raw_oop[i];
    out.ip_reach[dst] = raw_ip[i];
  }
  return out;
}

int CudaPlo5TurnSolver::num_active_turn_combos() const noexcept { return impl_->n_turn; }
int CudaPlo5TurnSolver::num_canonical_rivers() const noexcept { return impl_->num_canon_rivs; }
int CudaPlo5TurnSolver::iteration() const noexcept { return impl_->iter; }
size_t CudaPlo5TurnSolver::vram_bytes() const noexcept { return impl_->total_vram; }

// ============================================================================
// 3. CudaPlo5Depth2FlopSolver (River-Draw-Aware Turn Leaves + Turn Drill-Down)
// ============================================================================

struct TurnSubgameP5D2 {
  int32_t flop_chance_nid = -1;
  float flop_invested = 0.0f;
  GameTree turn_tree;
  __nv_bfloat16 *d_reg = nullptr, *d_lir = nullptr;
  float* d_cum = nullptr;
  int32_t *d_ch = nullptr, *d_lids = nullptr, *d_fids = nullptr;
  float *d_lhn = nullptr, *d_lht = nullptr, *d_fpay[2] = {nullptr, nullptr};

  void free_gpu() {
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(d_reg); f(d_lir); f(d_cum); f(d_ch);
    f(d_lids); f(d_lhn); f(d_lht);
    f(d_fids); f(d_fpay[0]); f(d_fpay[1]);
  }
};

struct CudaPlo5Depth2FlopSolver::Impl {
  BetTreeConfig flop_cfg, turn_cfg;
  std::array<Card, 3> board{};
  GameTree flop_tree;
  std::vector<TurnSubgameP5D2> turn_groups;

  std::array<Card, 49> floc_to_card{};
  std::vector<uint32_t> act_flop_packed;
  std::vector<float> act_oop, act_ip;

  int n_flop = 0;
  int n_turn_stride = 0;
  int num_canon_turns = 49;
  int num_strat_rivs = 8;
  int max_sr_combos = 0;
  int iter = 0;
  size_t total_vram = 0;

  uint32_t *d_f_packed = nullptr, *d_t_packed = nullptr;
  float *d_f_init[2] = {nullptr, nullptr};
  __nv_bfloat16 *d_f_reg = nullptr, *d_f_lir = nullptr, *d_f_cur = nullptr;
  float *d_f_cum = nullptr, *d_f_rh = nullptr, *d_f_ro = nullptr, *d_f_cfv = nullptr;
  int32_t *d_f_ch = nullptr, *d_f_fids = nullptr;
  float *d_f_fpay[2] = {nullptr, nullptr};

  int32_t *d_canon_t2f = nullptr, *d_full_to_canon = nullptr, *d_full_scat = nullptr;
  int32_t *d_t_an = nullptr;
  float* d_t_unb_scale = nullptr;

  // Stratified river layouts for river-draw-aware Turn leaves.
  uint32_t* d_sr_packed = nullptr;
  int32_t *d_sr_s2t = nullptr, *d_sr_ro = nullptr, *d_sr_ro_starts = nullptr;
  int32_t *d_sr_nr = nullptr, *d_sr_cstarts = nullptr;
  float* d_sr_weights = nullptr;

  int max_t_nodes = 0, max_t_edges = 0;
  __nv_bfloat16* d_t_cur = nullptr;
  float *d_t_rh = nullptr, *d_t_ro = nullptr, *d_t_cfv = nullptr;
  float *d_r4_flop = nullptr, *d_r4_turn = nullptr, *d_r4_sr = nullptr, *d_sr_tmp_cfv = nullptr;

  template <typename T>
  void alloc(T*& p, size_t cnt, const char* name) {
    size_t bytes = cnt * sizeof(T);
    cuda_check(cudaMalloc(&p, bytes), name);
    total_vram += bytes;
  }

  ~Impl() {
    for (auto& tg : turn_groups) tg.free_gpu();
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(d_f_packed); f(d_t_packed); f(d_f_init[0]); f(d_f_init[1]);
    f(d_f_reg); f(d_f_lir); f(d_f_cur); f(d_f_cum);
    f(d_f_rh); f(d_f_ro); f(d_f_cfv); f(d_f_ch);
    f(d_f_fids); f(d_f_fpay[0]); f(d_f_fpay[1]);
    f(d_canon_t2f); f(d_full_to_canon); f(d_full_scat); f(d_t_an); f(d_t_unb_scale);
    f(d_sr_packed); f(d_sr_s2t); f(d_sr_ro); f(d_sr_ro_starts);
    f(d_sr_nr); f(d_sr_cstarts); f(d_sr_weights);
    f(d_t_cur); f(d_t_rh); f(d_t_ro); f(d_t_cfv);
    f(d_r4_flop); f(d_r4_turn); f(d_r4_sr); f(d_sr_tmp_cfv);
  }
};

CudaPlo5Depth2FlopSolver::CudaPlo5Depth2FlopSolver(
    const BetTreeConfig& flop_cfg, const BetTreeConfig& turn_cfg,
    const std::array<Card, 3>& flop_board,
    std::span<const float> oop_flop_full, std::span<const float> ip_flop_full,
    int num_stratified_rivers)
    : impl_(std::make_unique<Impl>()) {
  auto& im = *impl_;
  im.flop_cfg = flop_cfg;
  im.turn_cfg = turn_cfg;
  im.board = flop_board;
  im.num_strat_rivs = std::clamp(num_stratified_rivers, 1, 16);
  im.flop_tree = GameTree::build_river(flop_cfg);

  std::array<int8_t, kDeckSize> card_to_floc{};
  card_to_floc.fill(-1);
  CardMask fmask = 0;
  for (Card c : flop_board) fmask |= card_bit(c);
  int loc = 0;
  for (Card c = 0; c < kDeckSize; ++c) {
    if (!(fmask & card_bit(c))) {
      card_to_floc[c] = static_cast<int8_t>(loc);
      im.floc_to_card[loc++] = c;
    }
  }

  std::vector<int32_t> full_to_act(kNumPlo5FlopCombos, -1);
  int32_t fidx = 0;
  for (int c4 = 4; c4 < 49; ++c4)
    for (int c3 = 3; c3 < c4; ++c3)
      for (int c2 = 2; c2 < c3; ++c2)
        for (int c1 = 1; c1 < c2; ++c1)
          for (int c0 = 0; c0 < c1; ++c0) {
            if (oop_flop_full[fidx] > 0.0f || ip_flop_full[fidx] > 0.0f) {
              full_to_act[fidx] = static_cast<int32_t>(im.act_flop_packed.size());
              im.act_flop_packed.push_back(pack5(c0, c1, c2, c3, c4));
              im.act_oop.push_back(oop_flop_full[fidx]);
              im.act_ip.push_back(ip_flop_full[fidx]);
            }
            ++fidx;
          }
  im.n_flop = static_cast<int>(im.act_flop_packed.size());

  const BoardSymmetry sym = BoardSymmetry::from_board(flop_board);
  const bool use_iso = plo5_ranges_symmetric<49>(
      im.floc_to_card, card_to_floc, im.act_flop_packed, full_to_act, sym, im.act_oop, im.act_ip);

  std::vector<int32_t> canon_floc_turn;
  std::array<int32_t, 49> full_to_canon{};
  std::array<SuitPerm, 49> full_to_inv_perm{};
  if (use_iso) {
    auto crun = build_canonical_runouts(flop_board);
    im.num_canon_turns = static_cast<int>(crun.canonical_cards.size());
    canon_floc_turn.resize(im.num_canon_turns);
    for (int ct = 0; ct < im.num_canon_turns; ++ct)
      canon_floc_turn[ct] = card_to_floc[crun.canonical_cards[ct]];
    for (int t = 0; t < 49; ++t) {
      Card tc = im.floc_to_card[t];
      full_to_canon[t] = crun.card_to_canon[tc];
      full_to_inv_perm[t] = invert_perm(crun.card_to_perm[tc]);
    }
  } else {
    im.num_canon_turns = 49;
    canon_floc_turn.resize(49);
    for (int t = 0; t < 49; ++t) {
      canon_floc_turn[t] = t;
      full_to_canon[t] = t;
      full_to_inv_perm[t] = {0, 1, 2, 3};
    }
  }

  // Build Turn combo tables + Stratified River layouts for every canonical turn!
  struct TurnLayout {
    std::vector<uint32_t> packed;
    std::vector<int32_t> t2f;
    std::vector<float> unb_scale;
  };
  std::vector<TurnLayout> tlayouts(im.num_canon_turns);
  int max_tn = 0;

  std::vector<uint32_t> h_sr_packed;
  std::vector<int32_t> h_sr_s2t, h_sr_ro;
  std::vector<int32_t> h_sr_ro_starts(im.num_canon_turns * im.num_strat_rivs);
  std::vector<int32_t> h_sr_nr(im.num_canon_turns * im.num_strat_rivs);
  std::vector<int32_t> h_sr_cstarts(im.num_canon_turns * im.num_strat_rivs);
  std::vector<float> h_sr_weights(im.num_canon_turns * im.num_strat_rivs);

  for (int ct = 0; ct < im.num_canon_turns; ++ct) {
    const int t_floc = canon_floc_turn[ct];
    std::array<Card, 4> tboard = {flop_board[0], flop_board[1], flop_board[2], im.floc_to_card[t_floc]};
    std::array<Card, kTurnRemaining> tloc_to_card{};
    int tl = 0;
    for (int fl = 0; fl < 49; ++fl) if (fl != t_floc) tloc_to_card[tl++] = im.floc_to_card[fl];

    auto map_fl = [&](int fl) { return (fl < t_floc) ? fl : (fl - 1); };
    auto& TL = tlayouts[ct];
    TL.packed.reserve(im.n_flop);
    TL.t2f.reserve(im.n_flop);
    for (int i = 0; i < im.n_flop; ++i) {
      uint32_t p = im.act_flop_packed[i];
      int f0 = p & 63, f1 = (p >> 6) & 63, f2 = (p >> 12) & 63, f3 = (p >> 18) & 63,
          f4 = (p >> 24) & 63;
      if (f0 == t_floc || f1 == t_floc || f2 == t_floc || f3 == t_floc || f4 == t_floc) continue;
      TL.packed.push_back(pack5(map_fl(f0), map_fl(f1), map_fl(f2), map_fl(f3), map_fl(f4)));
      TL.t2f.push_back(i);
    }
    const int tn = static_cast<int>(TL.packed.size());
    max_tn = std::max(max_tn, tn);
    std::vector<float> unb_w(tn, 0.0f);

    auto picks = select_stratified_rivers(tboard, tloc_to_card, im.num_strat_rivs);
    for (int sr = 0; sr < im.num_strat_rivs; ++sr) {
      const auto& pk = picks[static_cast<size_t>(sr)];
      const int sr_id = ct * im.num_strat_rivs + sr;
      h_sr_weights[sr_id] = pk.weight;
      std::array<Card, 5> rboard = {tboard[0], tboard[1], tboard[2], tboard[3], pk.card};
      auto rtbl = RiverBoardTable::build(rboard);

      auto map_tl = [&](int x) { return (x < pk.tloc) ? x : (x - 1); };
      std::vector<uint32_t> raw_sc, raw_pk;
      std::vector<int32_t> raw_ti;
      raw_sc.reserve(tn); raw_pk.reserve(tn); raw_ti.reserve(tn);
      for (int i = 0; i < tn; ++i) {
        uint32_t p = TL.packed[i];
        int t0 = p & 63, t1 = (p >> 6) & 63, t2 = (p >> 12) & 63, t3 = (p >> 18) & 63,
            t4 = (p >> 24) & 63;
        if (t0 == pk.tloc || t1 == pk.tloc || t2 == pk.tloc || t3 == pk.tloc || t4 == pk.tloc) continue;
        unb_w[i] += pk.weight;
        int r0 = map_tl(t0), r1 = map_tl(t1), r2 = map_tl(t2), r3 = map_tl(t3), r4 = map_tl(t4);
        uint32_t sc = std::max({rtbl.plo_pair_score[colex2(r0, r1)], rtbl.plo_pair_score[colex2(r0, r2)],
                                rtbl.plo_pair_score[colex2(r0, r3)], rtbl.plo_pair_score[colex2(r0, r4)],
                                rtbl.plo_pair_score[colex2(r1, r2)], rtbl.plo_pair_score[colex2(r1, r3)],
                                rtbl.plo_pair_score[colex2(r1, r4)], rtbl.plo_pair_score[colex2(r2, r3)],
                                rtbl.plo_pair_score[colex2(r2, r4)], rtbl.plo_pair_score[colex2(r3, r4)]});
        raw_sc.push_back(sc);
        raw_pk.push_back(pack5(r0, r1, r2, r3, r4));
        raw_ti.push_back(i);
      }

      std::vector<uint32_t> uniq = raw_sc;
      std::sort(uniq.begin(), uniq.end());
      uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());

      const int rn = static_cast<int>(raw_sc.size());
      im.max_sr_combos = std::max(im.max_sr_combos, rn);
      const int n_ranks = static_cast<int>(uniq.size());
      std::vector<int32_t> ro(n_ranks + 1, 0);
      std::vector<uint16_t> dr(rn);
      for (int i = 0; i < rn; ++i) {
        uint16_t r = static_cast<uint16_t>(
            std::lower_bound(uniq.begin(), uniq.end(), raw_sc[i]) - uniq.begin());
        dr[i] = r;
        ++ro[r + 1];
      }
      for (int r = 0; r < n_ranks; ++r) ro[r + 1] += ro[r];
      std::vector<int32_t> wp = ro;

      h_sr_cstarts[sr_id] = static_cast<int32_t>(h_sr_packed.size());
      h_sr_ro_starts[sr_id] = static_cast<int32_t>(h_sr_ro.size());
      h_sr_nr[sr_id] = n_ranks;

      size_t old_sz = h_sr_packed.size();
      h_sr_packed.resize(old_sz + rn);
      h_sr_s2t.resize(old_sz + rn);
      for (int i = 0; i < rn; ++i) {
        int32_t dst = wp[dr[i]]++;
        h_sr_packed[old_sz + dst] = raw_pk[i];
        h_sr_s2t[old_sz + dst] = raw_ti[i];
      }
      h_sr_ro.insert(h_sr_ro.end(), ro.begin(), ro.end());
    }

    TL.unb_scale.resize(tn);
    for (int i = 0; i < tn; ++i) {
      TL.unb_scale[i] = (unb_w[i] > 1e-6f) ? ((43.0f / 38.0f) / unb_w[i]) : 0.0f;
    }
  }
  im.n_turn_stride = max_tn;

  std::vector<int32_t> h_full_scat(static_cast<size_t>(49) * im.n_turn_stride, -1);
  for (int t_full = 0; t_full < 49; ++t_full) {
    int ct = full_to_canon[t_full];
    const auto& inv_p = full_to_inv_perm[t_full];
    std::array<int8_t, 49> lp{};
    for (int lc = 0; lc < 49; ++lc)
      lp[lc] = card_to_floc[permute_card(im.floc_to_card[lc], inv_p)];
    const auto& base_t2f = tlayouts[ct].t2f;
    int32_t* dst = h_full_scat.data() + static_cast<size_t>(t_full) * im.n_turn_stride;
    if (inv_p == SuitPerm{0, 1, 2, 3}) {
      std::copy(base_t2f.begin(), base_t2f.end(), dst);
    } else {
      for (size_t s = 0; s < base_t2f.size(); ++s) {
        int32_t full_j = permute_plo5_combo<49>(im.act_flop_packed[base_t2f[s]], lp);
        dst[s] = full_to_act[full_j];
      }
    }
  }

  std::vector<uint32_t> h_tp(static_cast<size_t>(im.num_canon_turns) * im.n_turn_stride, 0);
  std::vector<int32_t> h_ct2f(static_cast<size_t>(im.num_canon_turns) * im.n_turn_stride, -1);
  std::vector<float> h_unb_sc(static_cast<size_t>(im.num_canon_turns) * im.n_turn_stride, 0.0f);
  std::vector<int32_t> h_an(im.num_canon_turns);
  for (int ct = 0; ct < im.num_canon_turns; ++ct) {
    const auto& TL = tlayouts[ct];
    std::copy(TL.packed.begin(), TL.packed.end(), h_tp.begin() + static_cast<size_t>(ct) * im.n_turn_stride);
    std::copy(TL.t2f.begin(), TL.t2f.end(), h_ct2f.begin() + static_cast<size_t>(ct) * im.n_turn_stride);
    std::copy(TL.unb_scale.begin(), TL.unb_scale.end(), h_unb_sc.begin() + static_cast<size_t>(ct) * im.n_turn_stride);
    h_an[ct] = static_cast<int32_t>(TL.packed.size());
  }

  im.alloc(im.d_f_packed, im.n_flop, "p5f_fp"); cudaMemcpy(im.d_f_packed, im.act_flop_packed.data(), im.n_flop * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_f_init[0], im.n_flop, "p5f_i0"); cudaMemcpy(im.d_f_init[0], im.act_oop.data(), im.n_flop * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_f_init[1], im.n_flop, "p5f_i1"); cudaMemcpy(im.d_f_init[1], im.act_ip.data(), im.n_flop * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_t_packed, h_tp.size(), "p5f_tp"); cudaMemcpy(im.d_t_packed, h_tp.data(), h_tp.size() * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_canon_t2f, h_ct2f.size(), "p5f_t2f"); cudaMemcpy(im.d_canon_t2f, h_ct2f.data(), h_ct2f.size() * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_full_to_canon, 49, "p5f_f2c"); cudaMemcpy(im.d_full_to_canon, full_to_canon.data(), 49 * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_full_scat, h_full_scat.size(), "p5f_fscat"); cudaMemcpy(im.d_full_scat, h_full_scat.data(), h_full_scat.size() * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_t_an, im.num_canon_turns, "p5f_an"); cudaMemcpy(im.d_t_an, h_an.data(), im.num_canon_turns * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_t_unb_scale, h_unb_sc.size(), "p5f_unb"); cudaMemcpy(im.d_t_unb_scale, h_unb_sc.data(), h_unb_sc.size() * 4, cudaMemcpyHostToDevice);

  im.alloc(im.d_sr_packed, h_sr_packed.size(), "p5f_srp"); cudaMemcpy(im.d_sr_packed, h_sr_packed.data(), h_sr_packed.size() * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_sr_s2t, h_sr_s2t.size(), "p5f_srs"); cudaMemcpy(im.d_sr_s2t, h_sr_s2t.data(), h_sr_s2t.size() * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_sr_ro, h_sr_ro.size(), "p5f_srro"); cudaMemcpy(im.d_sr_ro, h_sr_ro.data(), h_sr_ro.size() * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_sr_ro_starts, h_sr_ro_starts.size(), "p5f_srrs"); cudaMemcpy(im.d_sr_ro_starts, h_sr_ro_starts.data(), h_sr_ro_starts.size() * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_sr_nr, h_sr_nr.size(), "p5f_srnr"); cudaMemcpy(im.d_sr_nr, h_sr_nr.data(), h_sr_nr.size() * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_sr_cstarts, h_sr_cstarts.size(), "p5f_srcs"); cudaMemcpy(im.d_sr_cstarts, h_sr_cstarts.data(), h_sr_cstarts.size() * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_sr_weights, h_sr_weights.size(), "p5f_srw"); cudaMemcpy(im.d_sr_weights, h_sr_weights.data(), h_sr_weights.size() * 4, cudaMemcpyHostToDevice);

  size_t fe = static_cast<size_t>(im.flop_tree.total_action_edges) * im.n_flop;
  size_t fn = static_cast<size_t>(im.flop_tree.nodes.size()) * im.n_flop;
  im.alloc(im.d_f_reg, fe, "p5f_reg"); cudaMemset(im.d_f_reg, 0, fe * 2);
  im.alloc(im.d_f_lir, fe, "p5f_lir"); cudaMemset(im.d_f_lir, 0, fe * 2);
  im.alloc(im.d_f_cur, fe, "p5f_cur");
  im.alloc(im.d_f_cum, fe, "p5f_cum"); cudaMemset(im.d_f_cum, 0, fe * 4);
  im.alloc(im.d_f_rh, fn, "p5f_rh");
  im.alloc(im.d_f_ro, fn, "p5f_ro");
  im.alloc(im.d_f_cfv, fn, "p5f_cfv");

  auto upload_ch = [&](const GameTree& tr, int32_t*& d_ch) {
    if (tr.total_action_edges == 0) return;
    std::vector<int32_t> ch(tr.total_action_edges);
    for (size_t aid = 0; aid < tr.action_nodes.size(); ++aid) {
      const TreeNode& node = tr.nodes[tr.action_nodes[aid]];
      for (int a = 0; a < node.num_actions; ++a)
        ch[tr.node_edge_offset[aid] + a] = tr.actions[node.action_offset + a].child;
    }
    im.alloc(d_ch, ch.size(), "p5f_ch");
    cudaMemcpy(d_ch, ch.data(), ch.size() * 4, cudaMemcpyHostToDevice);
  };
  upload_ch(im.flop_tree, im.d_f_ch);

  const float P0 = flop_cfg.initial_pot;
  int nff = static_cast<int>(im.flop_tree.fold_nodes.size());
  if (nff > 0) {
    im.alloc(im.d_f_fids, nff, "p5f_fids"); cudaMemcpy(im.d_f_fids, im.flop_tree.fold_nodes.data(), nff * 4, cudaMemcpyHostToDevice);
    for (int tr = 0; tr < 2; ++tr) {
      std::vector<float> pay(nff);
      for (int i = 0; i < nff; ++i) {
        const TreeNode& fn_n = im.flop_tree.nodes[im.flop_tree.fold_nodes[i]];
        pay[i] = (fn_n.player == tr) ? (P0 + fn_n.invested[1 - tr]) : (-fn_n.invested[tr]);
      }
      im.alloc(im.d_f_fpay[tr], nff, "p5f_fpay"); cudaMemcpy(im.d_f_fpay[tr], pay.data(), nff * 4, cudaMemcpyHostToDevice);
    }
    im.alloc(im.d_r4_flop, static_cast<size_t>(nff) * kFlopR4Size, "p5f_r4f");
  }

  im.turn_groups.resize(im.flop_tree.showdown_nodes.size());
  int max_tf_blocks = 1, max_sr_blocks = 1;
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
    max_tf_blocks = std::max<int>(max_tf_blocks, im.num_canon_turns * static_cast<int>(tg.turn_tree.fold_nodes.size()));
    max_sr_blocks = std::max<int>(max_sr_blocks,
        im.num_canon_turns * static_cast<int>(tg.turn_tree.showdown_nodes.size()) * im.num_strat_rivs);

    if (tg.turn_tree.total_action_edges > 0) {
      size_t te = static_cast<size_t>(im.num_canon_turns) * tg.turn_tree.total_action_edges * im.n_turn_stride;
      im.alloc(tg.d_reg, te, "p5f_treg"); cudaMemset(tg.d_reg, 0, te * 2);
      im.alloc(tg.d_lir, te, "p5f_tlir"); cudaMemset(tg.d_lir, 0, te * 2);
      im.alloc(tg.d_cum, te, "p5f_tcum"); cudaMemset(tg.d_cum, 0, te * 4);
      upload_ch(tg.turn_tree, tg.d_ch);
    }

    int nlf = static_cast<int>(tg.turn_tree.showdown_nodes.size());
    if (nlf > 0) {
      std::vector<float> hn(nlf), ht(nlf);
      for (int i = 0; i < nlf; ++i) {
        const TreeNode& sn = tg.turn_tree.nodes[tg.turn_tree.showdown_nodes[i]];
        hn[i] = 0.5f * (P0 - sn.rake);
        ht[i] = hn[i] + tg.flop_invested + sn.invested[0];
      }
      im.alloc(tg.d_lids, nlf, "p5f_tlids"); cudaMemcpy(tg.d_lids, tg.turn_tree.showdown_nodes.data(), nlf * 4, cudaMemcpyHostToDevice);
      im.alloc(tg.d_lhn, nlf, "p5f_tlhn"); cudaMemcpy(tg.d_lhn, hn.data(), nlf * 4, cudaMemcpyHostToDevice);
      im.alloc(tg.d_lht, nlf, "p5f_tlht"); cudaMemcpy(tg.d_lht, ht.data(), nlf * 4, cudaMemcpyHostToDevice);
    }

    int ntf = static_cast<int>(tg.turn_tree.fold_nodes.size());
    if (ntf > 0) {
      im.alloc(tg.d_fids, ntf, "p5f_tfids"); cudaMemcpy(tg.d_fids, tg.turn_tree.fold_nodes.data(), ntf * 4, cudaMemcpyHostToDevice);
      for (int tr = 0; tr < 2; ++tr) {
        std::vector<float> pay(ntf);
        for (int i = 0; i < ntf; ++i) {
          const TreeNode& fnode = tg.turn_tree.nodes[tg.turn_tree.fold_nodes[i]];
          pay[i] = (fnode.player == tr) ? (P0 + tg.flop_invested + fnode.invested[1 - tr])
                                        : (-(tg.flop_invested + fnode.invested[tr]));
        }
        im.alloc(tg.d_fpay[tr], ntf, "p5f_tfpay"); cudaMemcpy(tg.d_fpay[tr], pay.data(), ntf * 4, cudaMemcpyHostToDevice);
      }
    }
  }

  if (im.max_t_edges > 0) {
    im.alloc(im.d_t_cur, static_cast<size_t>(im.num_canon_turns) * im.max_t_edges * im.n_turn_stride, "p5f_tcur");
  }
  size_t tn_f = static_cast<size_t>(im.num_canon_turns) * im.max_t_nodes * im.n_turn_stride;
  im.alloc(im.d_t_rh, tn_f, "p5f_trh");
  im.alloc(im.d_t_ro, tn_f, "p5f_tro");
  im.alloc(im.d_t_cfv, tn_f, "p5f_tcfv");
  im.alloc(im.d_r4_turn, static_cast<size_t>(max_tf_blocks) * kTurnR4Size, "p5f_r4t");

  // Cap concurrent stratified-river blocks to 64 (so r4_sr + tmp_cfv stays < ~200 MB VRAM!).
  const int sr_cap = std::min(max_sr_blocks, 64);
  im.alloc(im.d_r4_sr, static_cast<size_t>(sr_cap) * kRivR4Size, "p5f_r4sr");
  im.alloc(im.d_sr_tmp_cfv, static_cast<size_t>(sr_cap) * im.max_sr_combos, "p5f_srtmp");

  cuda_check(cudaFuncSetAttribute(p5_batch_fold_kernel<49, kFlopSmemFloats, kFlopR4Size>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  kFlopSmemFloats * sizeof(float)), "smem f_ff");
  cuda_check(cudaFuncSetAttribute(p5_batch_fold_kernel<48, kTurnSmemFloats, kTurnR4Size>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  kTurnSmemFloats * sizeof(float)), "smem f_tf");
  cuda_check(cudaFuncSetAttribute(p5_strat_river_leaf_kernel,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  kRivSmemFloats * sizeof(float)), "smem f_sr");
}

CudaPlo5Depth2FlopSolver::~CudaPlo5Depth2FlopSolver() = default;

void CudaPlo5Depth2FlopSolver::step(int num_iterations) {
  auto& im = *impl_;
  const int nf = im.n_flop;
  const int nt = im.n_turn_stride;
  const int T = im.num_canon_turns;
  const int grid_f = (nf + 255) / 256;
  const int grid_t = (nt + 255) / 256;
  const float turn_chance_scale = 1.0f / 39.0f;  // 49 - 2*5 = 39 valid turn cards per (h, o)!
  constexpr size_t kFSmem = kFlopSmemFloats * sizeof(float);
  constexpr size_t kTSmem = kTurnSmemFloats * sizeof(float);
  constexpr size_t kRSmem = kRivSmemFloats * sizeof(float);

  for (int it = 0; it < num_iterations; ++it) {
    ++im.iter;
    const float w_t = static_cast<float>(im.iter) * static_cast<float>(im.iter);
    for (int tr = 0; tr < 2; ++tr) {
      cudaMemcpy(im.d_f_rh, im.d_f_init[tr], static_cast<size_t>(nf) * 4, cudaMemcpyDeviceToDevice);
      cudaMemcpy(im.d_f_ro, im.d_f_init[1 - tr], static_cast<size_t>(nf) * 4, cudaMemcpyDeviceToDevice);

      for (size_t aid = 0; aid < im.flop_tree.action_nodes.size(); ++aid) {
        int32_t nid = im.flop_tree.action_nodes[aid];
        const TreeNode& node = im.flop_tree.nodes[nid];
        int32_t off = im.flop_tree.node_edge_offset[aid];
        p5_batch_forward_bf16_kernel<<<dim3(grid_f, 1), 256>>>(
            nf, node.num_actions, static_cast<int>(im.flop_tree.nodes.size()),
            im.flop_tree.total_action_edges, nid, off, (node.player == tr) ? 1 : 0, w_t,
            im.d_f_reg, im.d_f_lir, im.d_f_cum, im.d_f_cur, im.d_f_ch + off, im.d_f_rh, im.d_f_ro);
      }

      if (!im.flop_tree.fold_nodes.empty()) {
        int nff = static_cast<int>(im.flop_tree.fold_nodes.size());
        p5_batch_fold_kernel<49, kFlopSmemFloats, kFlopR4Size><<<nff, 1024, kFSmem>>>(
            nff, static_cast<int>(im.flop_tree.nodes.size()), nf, im.d_f_packed, nullptr,
            im.d_f_fids, im.d_f_fpay[tr], im.d_f_ro, im.d_r4_flop, im.d_f_cfv);
      }

      for (const auto& tg : im.turn_groups) {
        const int t_nodes = static_cast<int>(tg.turn_tree.nodes.size());
        const int t_edges = tg.turn_tree.total_action_edges;
        const size_t c_off = static_cast<size_t>(tg.flop_chance_nid) * nf;

        p5_gather_parent_to_child_kernel<<<dim3(grid_t, T), 256>>>(
            nt, t_nodes, im.d_canon_t2f, im.d_f_rh + c_off, im.d_f_ro + c_off, im.d_t_rh, im.d_t_ro);

        for (size_t aid = 0; aid < tg.turn_tree.action_nodes.size(); ++aid) {
          int32_t nid = tg.turn_tree.action_nodes[aid];
          const TreeNode& node = tg.turn_tree.nodes[nid];
          int32_t off = tg.turn_tree.node_edge_offset[aid];
          p5_batch_forward_bf16_kernel<<<dim3(grid_t, T), 256>>>(
              nt, node.num_actions, t_nodes, t_edges, nid, off, (node.player == tr) ? 1 : 0, w_t,
              tg.d_reg, tg.d_lir, tg.d_cum, im.d_t_cur, tg.d_ch + off, im.d_t_rh, im.d_t_ro);
        }

        // Zero turn leaf CFVs before atomic-accumulating stratified river showdowns.
        int nlf = static_cast<int>(tg.turn_tree.showdown_nodes.size());
        if (nlf > 0) {
          cudaMemset(im.d_t_cfv, 0, static_cast<size_t>(T) * t_nodes * nt * sizeof(float));
          // Launch in chunks of canonical turns so total blocks <= 64 (keeps scratch VRAM tiny!).
          const int per_ct = nlf * im.num_strat_rivs;
          const int ct_chunk = std::max(1, 64 / std::max(1, per_ct));
          for (int ct0 = 0; ct0 < T; ct0 += ct_chunk) {
            const int ct_cnt = std::min(ct_chunk, T - ct0);
            const int n_blocks = ct_cnt * per_ct;
            p5_strat_river_leaf_kernel<<<n_blocks, 1024, kRSmem>>>(
                nlf, im.num_strat_rivs, t_nodes, nt,
                im.d_sr_packed, im.d_sr_s2t, im.d_sr_ro,
                im.d_sr_ro_starts + ct0 * im.num_strat_rivs,
                im.d_sr_nr + ct0 * im.num_strat_rivs,
                im.d_sr_cstarts + ct0 * im.num_strat_rivs,
                im.d_sr_weights + ct0 * im.num_strat_rivs,
                im.d_t_unb_scale + static_cast<size_t>(ct0) * nt,
                tg.d_lids, tg.d_lhn, tg.d_lht,
                im.d_t_ro + static_cast<size_t>(ct0) * t_nodes * nt,
                im.d_r4_sr, im.d_sr_tmp_cfv, im.max_sr_combos,
                im.d_t_cfv + static_cast<size_t>(ct0) * t_nodes * nt);
          }
        }

        int ntf = static_cast<int>(tg.turn_tree.fold_nodes.size());
        if (ntf > 0) {
          p5_batch_fold_kernel<48, kTurnSmemFloats, kTurnR4Size><<<T * ntf, 1024, kTSmem>>>(
              ntf, t_nodes, nt, im.d_t_packed, im.d_t_an, tg.d_fids, tg.d_fpay[tr],
              im.d_t_ro, im.d_r4_turn, im.d_t_cfv);
        }

        for (int aid = static_cast<int>(tg.turn_tree.action_nodes.size()) - 1; aid >= 0; --aid) {
          int32_t nid = tg.turn_tree.action_nodes[aid];
          const TreeNode& node = tg.turn_tree.nodes[nid];
          int32_t off = tg.turn_tree.node_edge_offset[aid];
          p5_batch_backward_bf16_kernel<<<dim3(grid_t, T), 256>>>(
              nt, node.num_actions, t_nodes, t_edges, nid, off, (node.player == tr) ? 1 : 0,
              im.d_t_cur, tg.d_reg, tg.d_lir, tg.d_ch + off, im.d_t_cfv);
        }

        cudaMemset(im.d_f_cfv + c_off, 0, static_cast<size_t>(nf) * 4);
        p5_scatter_child_to_parent_kernel<<<dim3(grid_t, 49), 256>>>(
            nt, t_nodes, turn_chance_scale, im.d_full_to_canon, im.d_full_scat,
            im.d_t_cfv, im.d_f_cfv + c_off);
      }

      for (int aid = static_cast<int>(im.flop_tree.action_nodes.size()) - 1; aid >= 0; --aid) {
        int32_t nid = im.flop_tree.action_nodes[aid];
        const TreeNode& node = im.flop_tree.nodes[nid];
        int32_t off = im.flop_tree.node_edge_offset[aid];
        p5_batch_backward_bf16_kernel<<<dim3(grid_f, 1), 256>>>(
            nf, node.num_actions, static_cast<int>(im.flop_tree.nodes.size()),
            im.flop_tree.total_action_edges, nid, off, (node.player == tr) ? 1 : 0,
            im.d_f_cur, im.d_f_reg, im.d_f_lir, im.d_f_ch + off, im.d_f_cfv);
      }
    }
  }
}

void CudaPlo5Depth2FlopSolver::sync() { cuda_check(cudaDeviceSynchronize(), "p5f sync"); }

std::vector<float> CudaPlo5Depth2FlopSolver::get_flop_average_strategy() const {
  const auto& im = *impl_;
  size_t total = static_cast<size_t>(im.flop_tree.total_action_edges) * im.n_flop;
  std::vector<float> cum(total);
  cudaMemcpy(cum.data(), im.d_f_cum, total * 4, cudaMemcpyDeviceToHost);
  std::vector<float> avg(total, 0.0f);
  for (size_t aid = 0; aid < im.flop_tree.action_nodes.size(); ++aid) {
    int na = im.flop_tree.nodes[im.flop_tree.action_nodes[aid]].num_actions;
    size_t base = static_cast<size_t>(im.flop_tree.node_edge_offset[aid]) * im.n_flop;
    float inv_a = 1.0f / static_cast<float>(na);
    for (int h = 0; h < im.n_flop; ++h) {
      float sum = 0.0f;
      for (int a = 0; a < na; ++a) sum += cum[base + static_cast<size_t>(a) * im.n_flop + h];
      for (int a = 0; a < na; ++a)
        avg[base + static_cast<size_t>(a) * im.n_flop + h] =
            (sum > 1e-20f) ? (cum[base + static_cast<size_t>(a) * im.n_flop + h] / sum) : inv_a;
    }
  }
  return avg;
}

CudaPlo5Depth2FlopSolver::TurnDrillDown CudaPlo5Depth2FlopSolver::drill_down_to_turn(
    int32_t flop_chance_idx, Card turn_card) const {
  const auto& im = *impl_;
  if (flop_chance_idx < 0 || flop_chance_idx >= static_cast<int32_t>(im.flop_tree.showdown_nodes.size())) {
    throw std::out_of_range("flop_chance_idx out of range");
  }
  auto avg = get_flop_average_strategy();
  const int N = static_cast<int>(im.flop_tree.nodes.size());
  std::vector<std::vector<float>> r0(N), r1(N);
  r0[0] = im.act_oop;
  r1[0] = im.act_ip;
  for (size_t aid = 0; aid < im.flop_tree.action_nodes.size(); ++aid) {
    int32_t nid = im.flop_tree.action_nodes[aid];
    const TreeNode& node = im.flop_tree.nodes[nid];
    size_t base = static_cast<size_t>(im.flop_tree.node_edge_offset[aid]) * im.n_flop;
    for (int a = 0; a < node.num_actions; ++a) {
      int32_t ch = im.flop_tree.actions[node.action_offset + a].child;
      r0[ch].resize(im.n_flop);
      r1[ch].resize(im.n_flop);
      const float* sp = &avg[base + static_cast<size_t>(a) * im.n_flop];
      for (int h = 0; h < im.n_flop; ++h) {
        r0[ch][h] = r0[nid][h] * ((node.player == 0) ? sp[h] : 1.0f);
        r1[ch][h] = r1[nid][h] * ((node.player == 1) ? sp[h] : 1.0f);
      }
    }
  }

  int32_t cnid = im.flop_tree.showdown_nodes[flop_chance_idx];
  const TreeNode& fcn = im.flop_tree.nodes[cnid];
  int t_floc = -1;
  for (int fl = 0; fl < 49; ++fl) {
    if (im.floc_to_card[fl] == turn_card) { t_floc = fl; break; }
  }
  if (t_floc < 0) throw std::invalid_argument("turn_card collides with flop board");

  TurnDrillDown out;
  out.turn_board = {im.board[0], im.board[1], im.board[2], turn_card};
  out.pot = fcn.pot;
  out.effective_stack = std::max(0.0f, im.flop_cfg.effective_stack - fcn.invested[0]);
  out.oop_turn_full.assign(kNumPlo5TurnCombos, 0.0f);
  out.ip_turn_full.assign(kNumPlo5TurnCombos, 0.0f);

  auto map_fl = [&](int fl) { return (fl < t_floc) ? fl : (fl - 1); };
  for (int i = 0; i < im.n_flop; ++i) {
    uint32_t p = im.act_flop_packed[i];
    int f0 = p & 63, f1 = (p >> 6) & 63, f2 = (p >> 12) & 63, f3 = (p >> 18) & 63,
        f4 = (p >> 24) & 63;
    if (f0 == t_floc || f1 == t_floc || f2 == t_floc || f3 == t_floc || f4 == t_floc) continue;
    int32_t tidx = colex5(map_fl(f0), map_fl(f1), map_fl(f2), map_fl(f3), map_fl(f4));
    out.oop_turn_full[tidx] = r0[cnid][i];
    out.ip_turn_full[tidx] = r1[cnid][i];
  }
  return out;
}

int CudaPlo5Depth2FlopSolver::num_active_flop_combos() const noexcept { return impl_->n_flop; }
int CudaPlo5Depth2FlopSolver::num_canonical_turns() const noexcept { return impl_->num_canon_turns; }
int CudaPlo5Depth2FlopSolver::iteration() const noexcept { return impl_->iter; }
size_t CudaPlo5Depth2FlopSolver::vram_bytes() const noexcept { return impl_->total_vram; }

}  // namespace solver
