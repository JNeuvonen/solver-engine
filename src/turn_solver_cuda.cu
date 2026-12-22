#include "solver_engine/turn_solver.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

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

SuitPerm invert_perm(const SuitPerm& p) noexcept {
  SuitPerm inv{};
  for (int i = 0; i < 4; ++i) inv[p[i]] = static_cast<uint8_t>(i);
  return inv;
}

// Permutes a turn colex combo index by suit permutation p (leaving turn board fixed).
int32_t permute_turn_combo(int k, uint32_t packed_turn,
                           const std::array<int8_t, kTurnRemaining>& local_perm) noexcept {
  if (k == 2) {
    int a = local_perm[packed_turn & 0xFF];
    int b = local_perm[(packed_turn >> 8) & 0xFF];
    if (a > b) std::swap(a, b);
    return colex2(a, b);
  }
  int a[4] = {local_perm[packed_turn & 0xFF], local_perm[(packed_turn >> 8) & 0xFF],
              local_perm[(packed_turn >> 16) & 0xFF], local_perm[(packed_turn >> 24) & 0xFF]};
  if (a[0] > a[1]) std::swap(a[0], a[1]);
  if (a[2] > a[3]) std::swap(a[2], a[3]);
  if (a[0] > a[2]) std::swap(a[0], a[2]);
  if (a[1] > a[3]) std::swap(a[1], a[3]);
  if (a[1] > a[2]) std::swap(a[1], a[2]);
  return colex4(a[0], a[1], a[2], a[3]);
}

// Checks whether both OOP and IP turn ranges are invariant under the turn board's suit symmetry.
bool ranges_are_board_symmetric(const TurnBoardData& bd, const BoardSymmetry& sym,
                                std::span<const float> oop, std::span<const float> ip) {
  if (sym.order() <= 1) return false;
  const int full_n = (bd.k == 2) ? kNumNlheTurnCombos : kNumPlo4TurnCombos;
  std::vector<int32_t> full_to_act(full_n, -1);
  for (int i = 0; i < bd.num_turn_combos; ++i) full_to_act[bd.turn_to_full_colex[i]] = i;

  for (int pi = 1; pi < sym.order(); ++pi) {
    std::array<int8_t, kTurnRemaining> lp{};
    for (int lc = 0; lc < kTurnRemaining; ++lc) {
      Card mc = permute_card(bd.local_to_card[lc], sym.perms[pi]);
      lp[lc] = bd.card_to_local[mc];
    }
    for (int i = 0; i < bd.num_turn_combos; ++i) {
      int32_t full_j = permute_turn_combo(bd.k, bd.turn_packed[i], lp);
      int32_t j = full_to_act[full_j];
      if (j < 0) return false;
      if (std::abs(oop[i] - oop[j]) > 1e-6f || std::abs(ip[i] - ip[j]) > 1e-6f) {
        return false;
      }
    }
  }
  return true;
}

struct DcfrParams {
  float pos_disc;
  float neg_disc;
  float strat_w;
};

__global__ void turn_inc_dcfr_kernel(int* d_iter, DcfrParams* d_p) {
  int it = (*d_iter) + 1;
  *d_iter = it;
  float t = static_cast<float>(it);
  float t15 = t * sqrtf(t);
  d_p->pos_disc = t15 / (t15 + 1.0f);
  d_p->neg_disc = 0.5f;
  float r = t / (t + 1.0f);
  d_p->strat_w = r * r;
}

// Batched forward action kernel (DCFR: BF16 regrets/cur_strat, FP32 cum_strat).
__global__ void batched_forward_action_bf16_kernel(
    int n, int num_actions, int num_nodes_per_riv, int total_edges_per_riv,
    int node_id, int edge_off, int acting_is_traverser,
    const DcfrParams* __restrict__ d_dcfr,
    const __nv_bfloat16* __restrict__ reg_all,
    float* __restrict__ cum_all,
    __nv_bfloat16* __restrict__ cur_all,
    const int32_t* __restrict__ child_ids,
    float* __restrict__ reach_hero_all,
    float* __restrict__ reach_opp_all,
    const uint8_t* __restrict__ is_locked = nullptr,
    const float* __restrict__ fixed_strat = nullptr) {
  const int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= n) return;
  const int r = blockIdx.y;

  const size_t e_base = (static_cast<size_t>(r) * total_edges_per_riv + edge_off) * n;
  const size_t n_base_r = static_cast<size_t>(r) * num_nodes_per_riv;
  const size_t parent_off = (n_base_r + node_id) * n + h;

  float s[8];
  if (is_locked != nullptr && is_locked[h] != 0) {
    for (int a = 0; a < num_actions; ++a) {
      s[a] = fixed_strat[static_cast<size_t>(a) * n + h];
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
    const size_t child_off = (n_base_r + child_ids[a]) * n + h;
    if (acting_is_traverser) {
      reach_hero_all[child_off] = p_r * sa;
      reach_opp_all[child_off] = opp_r;
    } else {
      cum_all[e_idx] = cum_all[e_idx] * sw + opp_r * sa;
      reach_hero_all[child_off] = p_r;
      reach_opp_all[child_off] = opp_r * sa;
    }
  }
}

__global__ void batched_backward_action_bf16_kernel(
    int n, int num_actions, int num_nodes_per_riv, int total_edges_per_riv,
    int node_id, int edge_off, int acting_is_traverser,
    const DcfrParams* __restrict__ d_dcfr,
    const __nv_bfloat16* __restrict__ cur_all,
    __nv_bfloat16* __restrict__ reg_all,
    const int32_t* __restrict__ child_ids,
    float* __restrict__ cfv_all,
    const uint8_t* __restrict__ is_locked = nullptr) {
  const int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= n) return;
  const int r = blockIdx.y;

  const size_t e_base = (static_cast<size_t>(r) * total_edges_per_riv + edge_off) * n;
  const size_t n_base_r = static_cast<size_t>(r) * num_nodes_per_riv;
  const size_t parent_off = (n_base_r + node_id) * n + h;

  if (acting_is_traverser) {
    float node_val = 0.0f;
    float child_v[8];
    for (int a = 0; a < num_actions; ++a) {
      const float cv = cfv_all[(n_base_r + child_ids[a]) * n + h];
      child_v[a] = cv;
      node_val += __bfloat162float(cur_all[e_base + static_cast<size_t>(a) * n + h]) * cv;
    }
    cfv_all[parent_off] = node_val;

    if (is_locked != nullptr && is_locked[h] != 0) return;

    const float pd = d_dcfr->pos_disc;
    const float nd = d_dcfr->neg_disc;
    for (int a = 0; a < num_actions; ++a) {
      const float ir = child_v[a] - node_val;
      const size_t idx = e_base + static_cast<size_t>(a) * n + h;
      float cur_r = __bfloat162float(reg_all[idx]);
      cur_r = (cur_r > 0.0f) ? (cur_r * pd) : (cur_r * nd);
      reg_all[idx] = __float2bfloat16(cur_r + ir);
    }
  } else {
    float sum = 0.0f;
    for (int a = 0; a < num_actions; ++a) {
      sum += cfv_all[(n_base_r + child_ids[a]) * n + h];
    }
    cfv_all[parent_off] = sum;
  }
}

// Gather turn reaches into the R_canon canonical river roots (handles padded tail r2t == -1).
__global__ void gather_turn_to_canon_rivers_kernel(
    int n_riv_stride, int num_nodes_per_riv,
    const int32_t* __restrict__ canon_riv_to_turn_all,
    const float* __restrict__ turn_hero,
    const float* __restrict__ turn_opp,
    float* __restrict__ riv_hero_all,
    float* __restrict__ riv_opp_all) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= n_riv_stride) return;
  const int cr = blockIdx.y;
  const int32_t t_idx = canon_riv_to_turn_all[static_cast<size_t>(cr) * n_riv_stride + s];
  const size_t dst = static_cast<size_t>(cr) * num_nodes_per_riv * n_riv_stride + s;
  if (t_idx >= 0) {
    riv_hero_all[dst] = turn_hero[t_idx];
    riv_opp_all[dst] = turn_opp[t_idx];
  } else {
    riv_hero_all[dst] = 0.0f;
    riv_opp_all[dst] = 0.0f;
  }
}

// Scatter-add all 48 rivers back into turn_cfv using exact canonical orbit remapping.
__global__ void scatter_full48_to_turn_kernel(
    int n_riv_stride, int num_nodes_per_riv, float scale,
    const int32_t* __restrict__ full_to_canon,
    const int32_t* __restrict__ full_scatter_turn_idx,
    const float* __restrict__ riv_cfv_all,
    float* __restrict__ turn_cfv) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= n_riv_stride) return;
  const int r_full = blockIdx.y;
  const int cr = full_to_canon[r_full];
  const int32_t t_idx = full_scatter_turn_idx[static_cast<size_t>(r_full) * n_riv_stride + s];
  if (t_idx < 0) return;
  const float val = riv_cfv_all[static_cast<size_t>(cr) * num_nodes_per_riv * n_riv_stride + s];
  atomicAdd(&turn_cfv[t_idx], scale * val);
}

__global__ void multi_river_showdown_nlhe_kernel(
    int num_sd, int num_nodes_per_riv, int n_riv,
    const uint32_t* __restrict__ packed_all,
    const int32_t* __restrict__ rank_offsets_all,
    const int32_t* __restrict__ rank_offset_starts,
    const int32_t* __restrict__ num_ranks_per_riv,
    const int32_t* __restrict__ sd_node_ids,
    const float* __restrict__ sd_half_net_pot,
    const float* __restrict__ sd_half_total_net,
    const float* __restrict__ opp_all,
    float* __restrict__ cfv_all) {
  const int r = blockIdx.x / num_sd;
  const int sd = blockIdx.x % num_sd;
  const int32_t nid = sd_node_ids[sd];
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int lane = tid & 31;

  const uint32_t* __restrict__ packed = packed_all + static_cast<size_t>(r) * n_riv;
  const int32_t* __restrict__ rank_offsets = rank_offsets_all + rank_offset_starts[r];
  const int num_ranks = num_ranks_per_riv[r];

  const size_t node_off = (static_cast<size_t>(r) * num_nodes_per_riv + nid) * n_riv;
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

  const float c_disj = sd_half_net_pot[sd];
  const float c_ev = sd_half_total_net[sd];
  const int active_n = rank_offsets[num_ranks];
  for (int s = tid; s < active_n; s += bdim) {
    const uint32_t p = packed[s];
    const float d_all = r0 - r1[p & 0xFF] - r1[(p >> 8) & 0xFF] + opp[s];
    const float wl = cfv[s] - d_all;
    cfv[s] = c_disj * d_all + c_ev * wl;
  }
}

__global__ void multi_river_fold_nlhe_kernel(
    int num_fold, int num_nodes_per_riv, int n_riv,
    const uint32_t* __restrict__ packed_all,
    const int32_t* __restrict__ fold_node_ids,
    const float* __restrict__ fold_payoffs,
    const float* __restrict__ opp_all,
    float* __restrict__ cfv_all) {
  const int r = blockIdx.x / num_fold;
  const int f = blockIdx.x % num_fold;
  const int32_t nid = fold_node_ids[f];
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int lane = tid & 31;

  const uint32_t* __restrict__ packed = packed_all + static_cast<size_t>(r) * n_riv;
  const size_t node_off = (static_cast<size_t>(r) * num_nodes_per_riv + nid) * n_riv;
  const float* __restrict__ opp = opp_all + node_off;
  float* __restrict__ cfv = cfv_all + node_off;

  __shared__ float r0;
  __shared__ float r1[47];
  if (tid == 0) r0 = 0.0f;
  if (tid < 47) r1[tid] = 0.0f;
  __syncthreads();

  float local_r0 = 0.0f;
  for (int s = tid; s < n_riv; s += bdim) {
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
  for (int s = tid; s < n_riv; s += bdim) {
    const uint32_t p = packed[s];
    const float d_all = r0 - r1[p & 0xFF] - r1[(p >> 8) & 0xFF] + opp[s];
    cfv[s] = pay * d_all;
  }
}

constexpr int kTurnR1Groups = 8;
constexpr int kPlo4RivSmemFloats = 1 + 47 + (kTurnR1Groups * 47) + 1081 + 16215;
constexpr int kPlo4TurnSmemFloats = 1 + 48 + (kTurnR1Groups * 48) + 1128 + 17296;

__global__ void multi_river_showdown_plo4_kernel(
    int num_sd, int num_nodes_per_riv, int n_riv,
    const uint32_t* __restrict__ packed_all,
    const int32_t* __restrict__ rank_offsets_all,
    const int32_t* __restrict__ rank_offset_starts,
    const int32_t* __restrict__ num_ranks_per_riv,
    const int32_t* __restrict__ sd_node_ids,
    const float* __restrict__ sd_half_net_pot,
    const float* __restrict__ sd_half_total_net,
    const float* __restrict__ opp_all,
    float* __restrict__ cfv_all) {
  extern __shared__ float smem[];
  float* r0 = smem;
  float* r1 = smem + 1;
  float* r1_sub = smem + 48;
  float* r2 = r1_sub + (kTurnR1Groups * 47);
  float* r3 = r2 + 1081;

  const int r = blockIdx.x / num_sd;
  const int sd = blockIdx.x % num_sd;
  const int32_t nid = sd_node_ids[sd];
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int lane = tid & 31;
  const int r1_grp = (tid >> 7) & (kTurnR1Groups - 1);
  float* my_r1 = r1_sub + r1_grp * 47;

  const uint32_t* __restrict__ packed = packed_all + static_cast<size_t>(r) * n_riv;
  const int32_t* __restrict__ rank_offsets = rank_offsets_all + rank_offset_starts[r];
  const int num_ranks = num_ranks_per_riv[r];

  const size_t node_off = (static_cast<size_t>(r) * num_nodes_per_riv + nid) * n_riv;
  const float* __restrict__ opp = opp_all + node_off;
  float* __restrict__ cfv = cfv_all + node_off;

  for (int i = tid; i < kPlo4RivSmemFloats; i += bdim) smem[i] = 0.0f;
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

    if (tid < 47) {
      float sum = 0.0f;
      for (int k = 0; k < kTurnR1Groups; ++k) sum += r1_sub[k * 47 + tid];
      r1[tid] = sum;
    }
    __syncthreads();

    for (int s = beg + tid; s < end; s += bdim) cfv[s] += query(packed[s]) + opp[s];
    __syncthreads();
  }

  const float c_disj = sd_half_net_pot[sd];
  const float c_ev = sd_half_total_net[sd];
  const int active_n = rank_offsets[num_ranks];
  for (int s = tid; s < active_n; s += bdim) {
    const float d_all = query(packed[s]) + opp[s];
    const float wl = cfv[s] - d_all;
    cfv[s] = c_disj * d_all + c_ev * wl;
  }
}

__global__ void multi_river_fold_plo4_kernel(
    int num_fold, int num_nodes_per_riv, int n_riv,
    const uint32_t* __restrict__ packed_all,
    const int32_t* __restrict__ fold_node_ids,
    const float* __restrict__ fold_payoffs,
    const float* __restrict__ opp_all,
    float* __restrict__ cfv_all) {
  extern __shared__ float smem[];
  float* r0 = smem;
  float* r1 = smem + 1;
  float* r1_sub = smem + 48;
  float* r2 = r1_sub + (kTurnR1Groups * 47);
  float* r3 = r2 + 1081;

  const int r = blockIdx.x / num_fold;
  const int f = blockIdx.x % num_fold;
  const int32_t nid = fold_node_ids[f];
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int lane = tid & 31;
  const int r1_grp = (tid >> 7) & (kTurnR1Groups - 1);
  float* my_r1 = r1_sub + r1_grp * 47;

  const uint32_t* __restrict__ packed = packed_all + static_cast<size_t>(r) * n_riv;
  const size_t node_off = (static_cast<size_t>(r) * num_nodes_per_riv + nid) * n_riv;
  const float* __restrict__ opp = opp_all + node_off;
  float* __restrict__ cfv = cfv_all + node_off;

  for (int i = tid; i < kPlo4RivSmemFloats; i += bdim) smem[i] = 0.0f;
  __syncthreads();

  float local_r0 = 0.0f;
  for (int s = tid; s < n_riv; s += bdim) {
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
    for (int k = 0; k < kTurnR1Groups; ++k) sum += r1_sub[k * 47 + tid];
    r1[tid] = sum;
  }
  __syncthreads();

  const float pay = fold_payoffs[f];
  for (int s = tid; s < n_riv; s += bdim) {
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

__global__ void turn_fold_nlhe_kernel(int n_turn, const uint32_t* __restrict__ packed,
                                      const int32_t* __restrict__ fold_node_ids,
                                      const float* __restrict__ fold_payoffs,
                                      const float* __restrict__ opp_all,
                                      float* __restrict__ cfv_all) {
  const int f = blockIdx.x;
  const int32_t nid = fold_node_ids[f];
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int lane = tid & 31;

  const float* __restrict__ opp = opp_all + static_cast<size_t>(nid) * n_turn;
  float* __restrict__ cfv = cfv_all + static_cast<size_t>(nid) * n_turn;

  __shared__ float r0;
  __shared__ float r1[48];
  if (tid == 0) r0 = 0.0f;
  if (tid < 48) r1[tid] = 0.0f;
  __syncthreads();

  float local_r0 = 0.0f;
  for (int s = tid; s < n_turn; s += bdim) {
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
  for (int s = tid; s < n_turn; s += bdim) {
    const uint32_t p = packed[s];
    const float d_all = r0 - r1[p & 0xFF] - r1[(p >> 8) & 0xFF] + opp[s];
    cfv[s] = pay * d_all;
  }
}

__global__ void turn_fold_plo4_kernel(int n_turn, const uint32_t* __restrict__ packed,
                                      const int32_t* __restrict__ fold_node_ids,
                                      const float* __restrict__ fold_payoffs,
                                      const float* __restrict__ opp_all,
                                      float* __restrict__ cfv_all) {
  extern __shared__ float smem[];
  float* r0 = smem;
  float* r1 = smem + 1;
  float* r1_sub = smem + 49;
  float* r2 = r1_sub + (kTurnR1Groups * 48);
  float* r3 = r2 + 1128;

  const int f = blockIdx.x;
  const int32_t nid = fold_node_ids[f];
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int lane = tid & 31;
  const int r1_grp = (tid >> 7) & (kTurnR1Groups - 1);
  float* my_r1 = r1_sub + r1_grp * 48;

  const float* __restrict__ opp = opp_all + static_cast<size_t>(nid) * n_turn;
  float* __restrict__ cfv = cfv_all + static_cast<size_t>(nid) * n_turn;

  for (int i = tid; i < kPlo4TurnSmemFloats; i += bdim) smem[i] = 0.0f;
  __syncthreads();

  float local_r0 = 0.0f;
  for (int s = tid; s < n_turn; s += bdim) {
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

  if (tid < 48) {
    float sum = 0.0f;
    for (int k = 0; k < kTurnR1Groups; ++k) sum += r1_sub[k * 48 + tid];
    r1[tid] = sum;
  }
  __syncthreads();

  const float pay = fold_payoffs[f];
  for (int s = tid; s < n_turn; s += bdim) {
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

struct RiverSubgameGpu {
  int32_t turn_chance_node_id = -1;
  float turn_invested = 0.0f;
  GameTree tree;

  // Persistent per-canonical-river DCFR state: BF16 regrets, FP32 cum_strat (no last_ir needed!).
  __nv_bfloat16* d_regrets = nullptr;
  float* d_cum_strat = nullptr;

  int32_t* d_action_children = nullptr;
  int32_t* d_sd_node_ids = nullptr;
  float* d_sd_half_net_pot = nullptr;
  float* d_sd_half_total_net = nullptr;
  int32_t* d_fold_node_ids = nullptr;
  float* d_fold_payoffs[2] = {nullptr, nullptr};

  void free_gpu() {
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(d_regrets);
    f(d_cum_strat);
    f(d_action_children);
    f(d_sd_node_ids);
    f(d_sd_half_net_pot);
    f(d_sd_half_total_net);
    f(d_fold_node_ids);
    f(d_fold_payoffs[0]);
    f(d_fold_payoffs[1]);
  }
};

void disjoint_reach_turn_cpu(const TurnBoardData& bd,
                             std::span<const float> opp,
                             std::span<float> out_disj) {
  const int n = bd.num_turn_combos;
  const uint32_t* packed = bd.turn_packed.data();
  if (bd.k == 2) {
    double r0 = 0.0;
    std::array<double, 48> r1{};
    for (int s = 0; s < n; ++s) {
      double w = opp[s];
      if (w == 0.0) continue;
      uint32_t p = packed[s];
      r0 += w;
      r1[p & 0xFF] += w;
      r1[(p >> 8) & 0xFF] += w;
    }
    for (int s = 0; s < n; ++s) {
      uint32_t p = packed[s];
      out_disj[s] = static_cast<float>(r0 - r1[p & 0xFF] - r1[(p >> 8) & 0xFF] + opp[s]);
    }
    return;
  }

  double r0 = 0.0;
  std::array<double, 48> r1{};
  std::vector<double> r2(1128, 0.0);
  std::vector<double> r3(17296, 0.0);
  for (int s = 0; s < n; ++s) {
    double w = opp[s];
    if (w == 0.0) continue;
    uint32_t p = packed[s];
    int c0 = p & 0xFF, c1 = (p >> 8) & 0xFF, c2 = (p >> 16) & 0xFF, c3 = (p >> 24) & 0xFF;
    r0 += w;
    r1[c0] += w; r1[c1] += w; r1[c2] += w; r1[c3] += w;
    r2[colex2(c0, c1)] += w; r2[colex2(c0, c2)] += w; r2[colex2(c0, c3)] += w;
    r2[colex2(c1, c2)] += w; r2[colex2(c1, c3)] += w; r2[colex2(c2, c3)] += w;
    r3[colex3(c0, c1, c2)] += w; r3[colex3(c0, c1, c3)] += w;
    r3[colex3(c0, c2, c3)] += w; r3[colex3(c1, c2, c3)] += w;
  }
  for (int s = 0; s < n; ++s) {
    uint32_t p = packed[s];
    int c0 = p & 0xFF, c1 = (p >> 8) & 0xFF, c2 = (p >> 16) & 0xFF, c3 = (p >> 24) & 0xFF;
    double s1 = r1[c0] + r1[c1] + r1[c2] + r1[c3];
    double s2 = r2[colex2(c0, c1)] + r2[colex2(c0, c2)] + r2[colex2(c0, c3)] +
                r2[colex2(c1, c2)] + r2[colex2(c1, c3)] + r2[colex2(c2, c3)];
    double s3 = r3[colex3(c0, c1, c2)] + r3[colex3(c0, c1, c3)] +
                r3[colex3(c0, c2, c3)] + r3[colex3(c1, c2, c3)];
    out_disj[s] = static_cast<float>(r0 - s1 + s2 - s3 + opp[s]);
  }
}

}  // namespace

struct CudaTurnSolver::Impl {
  TurnTreeConfig cfg;
  const TurnBoardData& bd;
  GameTree turn_tree;
  std::vector<RiverSubgameGpu> subgames;

  int n_turn = 0;
  int n_riv = 0;
  int num_canon_riv = kTurnRemaining;
  int iter = 0;
  size_t total_vram = 0;

  cudaStream_t stream = nullptr;
  cudaGraph_t step_graph = nullptr;
  cudaGraphExec_t step_graph_exec = nullptr;
  int* d_iter = nullptr;
  DcfrParams* d_dcfr = nullptr;

  // Canonical river mapping metadata.
  std::vector<int32_t> canon_local_riv;        // Size num_canon_riv (local turn card 0..47)
  std::array<int32_t, kTurnRemaining> full_to_canon{};
  std::array<SuitPerm, kTurnRemaining> full_to_inv_perm{};
  // Host copy of exact orbit scatter map [48 * n_riv] (also used for exact 48-river BR).
  std::vector<int32_t> h_full_scatter_turn_idx;

  std::vector<float> host_init[2];

  // Board data on GPU (only num_canon_riv river layouts stored!).
  uint32_t* d_turn_packed = nullptr;
  uint32_t* d_riv_packed_all = nullptr;         // [num_canon_riv * n_riv]
  int32_t* d_canon_riv_to_turn_all = nullptr;   // [num_canon_riv * n_riv]
  int32_t* d_full_to_canon = nullptr;           // [48]
  int32_t* d_full_scatter_turn_idx = nullptr;   // [48 * n_riv]
  int32_t* d_rank_offsets_all = nullptr;
  int32_t* d_rank_offset_starts = nullptr;      // [num_canon_riv]
  int32_t* d_num_ranks_per_riv = nullptr;       // [num_canon_riv]

  // Turn street DCFR buffers (BF16 reg/cur, FP32 cum).
  float* d_turn_init[2] = {nullptr, nullptr};
  __nv_bfloat16* d_turn_regrets = nullptr;
  __nv_bfloat16* d_turn_cur_strat = nullptr;
  float* d_turn_cum_strat = nullptr;
  float* d_turn_reach_hero = nullptr;
  float* d_turn_reach_opp = nullptr;
  float* d_turn_cfv = nullptr;
  int32_t* d_turn_action_children = nullptr;
  int32_t* d_turn_fold_ids = nullptr;
  float* d_turn_fold_payoffs[2] = {nullptr, nullptr};

  // Shared river scratch buffers (sized for num_canon_riv, reused across chance nodes!).
  int max_riv_nodes = 0;
  int max_riv_edges = 0;
  __nv_bfloat16* d_riv_cur_strat = nullptr;
  float* d_riv_reach_hero = nullptr;
  float* d_riv_reach_opp = nullptr;
  float* d_riv_cfv = nullptr;

  struct GpuTurnLock {
    uint8_t* d_is_locked = nullptr;
    float* d_fixed_strat = nullptr;
    void free_gpu() {
      if (d_is_locked) { cudaFree(d_is_locked); d_is_locked = nullptr; }
      if (d_fixed_strat) { cudaFree(d_fixed_strat); d_fixed_strat = nullptr; }
    }
  };
  std::vector<GpuTurnLock> turn_locks;

  Impl(const TurnTreeConfig& c, const TurnBoardData& b)
      : cfg(c), bd(b), n_turn(b.num_turn_combos), n_riv(b.num_river_combos) {}

  ~Impl() {
    if (step_graph_exec) cudaGraphExecDestroy(step_graph_exec);
    if (step_graph) cudaGraphDestroy(step_graph);
    if (stream) cudaStreamDestroy(stream);
    for (auto& sg : subgames) sg.free_gpu();
    for (auto& lk : turn_locks) lk.free_gpu();
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(d_iter);
    f(d_dcfr);
    f(d_turn_packed);
    f(d_riv_packed_all);
    f(d_canon_riv_to_turn_all);
    f(d_full_to_canon);
    f(d_full_scatter_turn_idx);
    f(d_rank_offsets_all);
    f(d_rank_offset_starts);
    f(d_num_ranks_per_riv);
    f(d_turn_init[0]);
    f(d_turn_init[1]);
    f(d_turn_regrets);
    f(d_turn_cur_strat);
    f(d_turn_cum_strat);
    f(d_turn_reach_hero);
    f(d_turn_reach_opp);
    f(d_turn_cfv);
    f(d_turn_action_children);
    f(d_turn_fold_ids);
    f(d_turn_fold_payoffs[0]);
    f(d_turn_fold_payoffs[1]);
    f(d_riv_cur_strat);
    f(d_riv_reach_hero);
    f(d_riv_reach_opp);
    f(d_riv_cfv);
  }

  template <typename T>
  void alloc(T*& ptr, size_t count, const char* name) {
    size_t bytes = count * sizeof(T);
    cuda_check(cudaMalloc(&ptr, bytes), name);
    total_vram += bytes;
  }
};

CudaTurnSolver::CudaTurnSolver(const TurnTreeConfig& cfg,
                               const TurnBoardData& board_data,
                               std::span<const float> oop_turn_init,
                               std::span<const float> ip_turn_init)
    : impl_(std::make_unique<Impl>(cfg, board_data)) {
  auto& im = *impl_;
  cuda_check(cudaStreamCreate(&im.stream), "turn stream create");
  im.alloc(im.d_iter, 1, "t_d_iter");
  im.alloc(im.d_dcfr, 1, "t_d_dcfr");
  cuda_check(cudaMemset(im.d_iter, 0, sizeof(int)), "zero t_d_iter");
  im.turn_tree = GameTree::build_river(cfg.turn_cfg);
  im.host_init[0].assign(oop_turn_init.begin(), oop_turn_init.end());
  im.host_init[1].assign(ip_turn_init.begin(), ip_turn_init.end());

  // Automatically enable lossless canonical river isomorphism when ranges are board-symmetric.
  const BoardSymmetry sym = BoardSymmetry::from_board(board_data.board);
  const bool use_iso = ranges_are_board_symmetric(board_data, sym, oop_turn_init, ip_turn_init);

  if (use_iso) {
    auto crun = build_canonical_runouts(board_data.board);
    im.num_canon_riv = static_cast<int>(crun.canonical_cards.size());
    im.canon_local_riv.resize(im.num_canon_riv);
    for (int ci = 0; ci < im.num_canon_riv; ++ci) {
      im.canon_local_riv[ci] = board_data.card_to_local[crun.canonical_cards[ci]];
    }
    for (int r = 0; r < kTurnRemaining; ++r) {
      Card rc = board_data.local_to_card[r];
      im.full_to_canon[r] = crun.card_to_canon[rc];
      im.full_to_inv_perm[r] = invert_perm(crun.card_to_perm[rc]);
    }
  } else {
    im.num_canon_riv = kTurnRemaining;
    im.canon_local_riv.resize(kTurnRemaining);
    for (int r = 0; r < kTurnRemaining; ++r) {
      im.canon_local_riv[r] = r;
      im.full_to_canon[r] = r;
      im.full_to_inv_perm[r] = {0, 1, 2, 3};
    }
  }

  // Build exact orbit scatter table (handles compacted variable-size rivers padded with -1!).
  const int full_n_turn = (board_data.k == 2) ? kNumNlheTurnCombos : kNumPlo4TurnCombos;
  std::vector<int32_t> full_to_act(full_n_turn, -1);
  for (int i = 0; i < board_data.num_turn_combos; ++i) {
    full_to_act[board_data.turn_to_full_colex[i]] = i;
  }

  im.h_full_scatter_turn_idx.assign(static_cast<size_t>(kTurnRemaining) * im.n_riv, -1);
  for (int r_full = 0; r_full < kTurnRemaining; ++r_full) {
    const int cr = im.full_to_canon[r_full];
    const int canon_r = im.canon_local_riv[cr];
    const auto& inv_p = im.full_to_inv_perm[r_full];
    std::array<int8_t, kTurnRemaining> lp{};
    for (int lc = 0; lc < kTurnRemaining; ++lc) {
      lp[lc] = board_data.card_to_local[permute_card(board_data.local_to_card[lc], inv_p)];
    }
    const auto& base_r2t = board_data.river_to_turn[canon_r];
    const int act_r_n = static_cast<int>(base_r2t.size());
    int32_t* dst = im.h_full_scatter_turn_idx.data() + static_cast<size_t>(r_full) * im.n_riv;
    if (inv_p == SuitPerm{0, 1, 2, 3}) {
      std::copy(base_r2t.begin(), base_r2t.end(), dst);
    } else {
      for (int s = 0; s < act_r_n; ++s) {
        int32_t full_j = permute_turn_combo(board_data.k, board_data.turn_packed[base_r2t[s]], lp);
        dst[s] = full_to_act[full_j];
      }
    }
  }

  // Upload turn & canonical river board layouts (padded to uniform stride im.n_riv).
  im.alloc(im.d_turn_packed, im.n_turn, "turn_packed");
  cuda_check(cudaMemcpy(im.d_turn_packed, board_data.turn_packed.data(),
                        im.n_turn * sizeof(uint32_t), cudaMemcpyHostToDevice), "cpy turn_packed");

  std::vector<uint32_t> h_riv_packed(static_cast<size_t>(im.num_canon_riv) * im.n_riv, 0);
  std::vector<int32_t> h_canon_r2t(static_cast<size_t>(im.num_canon_riv) * im.n_riv, -1);
  std::vector<int32_t> h_rank_offsets_all;
  std::vector<int32_t> h_starts(im.num_canon_riv);
  std::vector<int32_t> h_num_ranks(im.num_canon_riv);

  for (int cr = 0; cr < im.num_canon_riv; ++cr) {
    const int r = im.canon_local_riv[cr];
    const auto& rh = board_data.river_hands[r];
    std::copy(rh.sorted_packed.begin(), rh.sorted_packed.end(),
              h_riv_packed.begin() + static_cast<size_t>(cr) * im.n_riv);
    std::copy(board_data.river_to_turn[r].begin(), board_data.river_to_turn[r].end(),
              h_canon_r2t.begin() + static_cast<size_t>(cr) * im.n_riv);
    h_starts[cr] = static_cast<int32_t>(h_rank_offsets_all.size());
    h_num_ranks[cr] = rh.num_ranks;
    h_rank_offsets_all.insert(h_rank_offsets_all.end(),
                              rh.rank_offsets.begin(), rh.rank_offsets.end());
  }

  im.alloc(im.d_riv_packed_all, h_riv_packed.size(), "riv_packed_all");
  im.alloc(im.d_canon_riv_to_turn_all, h_canon_r2t.size(), "canon_r2t");
  im.alloc(im.d_full_to_canon, kTurnRemaining, "full_to_canon");
  im.alloc(im.d_full_scatter_turn_idx, im.h_full_scatter_turn_idx.size(), "full_scatter");
  im.alloc(im.d_rank_offsets_all, h_rank_offsets_all.size(), "rank_offsets_all");
  im.alloc(im.d_rank_offset_starts, im.num_canon_riv, "rank_starts");
  im.alloc(im.d_num_ranks_per_riv, im.num_canon_riv, "num_ranks");

  cuda_check(cudaMemcpy(im.d_riv_packed_all, h_riv_packed.data(),
                        h_riv_packed.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "cpy rp");
  cuda_check(cudaMemcpy(im.d_canon_riv_to_turn_all, h_canon_r2t.data(),
                        h_canon_r2t.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "cpy cr2t");
  cuda_check(cudaMemcpy(im.d_full_to_canon, im.full_to_canon.data(),
                        kTurnRemaining * sizeof(int32_t), cudaMemcpyHostToDevice), "cpy f2c");
  cuda_check(cudaMemcpy(im.d_full_scatter_turn_idx, im.h_full_scatter_turn_idx.data(),
                        im.h_full_scatter_turn_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice),
             "cpy fscat");
  cuda_check(cudaMemcpy(im.d_rank_offsets_all, h_rank_offsets_all.data(),
                        h_rank_offsets_all.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "cpy ro");
  cuda_check(cudaMemcpy(im.d_rank_offset_starts, h_starts.data(),
                        im.num_canon_riv * sizeof(int32_t), cudaMemcpyHostToDevice), "cpy rs");
  cuda_check(cudaMemcpy(im.d_num_ranks_per_riv, h_num_ranks.data(),
                        im.num_canon_riv * sizeof(int32_t), cudaMemcpyHostToDevice), "cpy nr");

  // Turn street buffers (BF16 reg/lir/cur, FP32 cum).
  const int t_nodes = static_cast<int>(im.turn_tree.nodes.size());
  const size_t t_edge_e = static_cast<size_t>(im.turn_tree.total_action_edges) * im.n_turn;
  const size_t t_node_f = static_cast<size_t>(t_nodes) * im.n_turn;

  for (int p = 0; p < 2; ++p) {
    im.alloc(im.d_turn_init[p], im.n_turn, "t_init");
    cuda_check(cudaMemcpy(im.d_turn_init[p], im.host_init[p].data(),
                          im.n_turn * sizeof(float), cudaMemcpyHostToDevice), "cpy t_init");
  }
  im.alloc(im.d_turn_regrets, t_edge_e, "t_reg_bf16");
  im.alloc(im.d_turn_cur_strat, t_edge_e, "t_cur_bf16");
  im.alloc(im.d_turn_cum_strat, t_edge_e, "t_cum_fp32");
  cuda_check(cudaMemset(im.d_turn_regrets, 0, t_edge_e * sizeof(__nv_bfloat16)), "zero t_reg");
  cuda_check(cudaMemset(im.d_turn_cum_strat, 0, t_edge_e * sizeof(float)), "zero t_cum");

  im.alloc(im.d_turn_reach_hero, t_node_f, "t_rh");
  im.alloc(im.d_turn_reach_opp, t_node_f, "t_ro");
  im.alloc(im.d_turn_cfv, t_node_f, "t_cfv");

  std::vector<int32_t> t_children(im.turn_tree.total_action_edges);
  for (size_t aid = 0; aid < im.turn_tree.action_nodes.size(); ++aid) {
    const TreeNode& node = im.turn_tree.nodes[im.turn_tree.action_nodes[aid]];
    const int32_t off = im.turn_tree.node_edge_offset[aid];
    for (int a = 0; a < node.num_actions; ++a) {
      t_children[off + a] = im.turn_tree.actions[node.action_offset + a].child;
    }
  }
  im.alloc(im.d_turn_action_children, t_children.size(), "t_ac");
  cuda_check(cudaMemcpy(im.d_turn_action_children, t_children.data(),
                        t_children.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "cpy t_ac");

  const int num_tf = static_cast<int>(im.turn_tree.fold_nodes.size());
  if (num_tf > 0) {
    im.alloc(im.d_turn_fold_ids, num_tf, "t_fids");
    cuda_check(cudaMemcpy(im.d_turn_fold_ids, im.turn_tree.fold_nodes.data(),
                          num_tf * sizeof(int32_t), cudaMemcpyHostToDevice), "cpy t_fids");
    for (int tr = 0; tr < 2; ++tr) {
      std::vector<float> pay(num_tf);
      for (int i = 0; i < num_tf; ++i) {
        const TreeNode& fn = im.turn_tree.nodes[im.turn_tree.fold_nodes[i]];
        pay[i] = (fn.player == tr) ? (cfg.turn_cfg.initial_pot + fn.invested[1 - tr])
                                   : (-fn.invested[tr]);
      }
      im.alloc(im.d_turn_fold_payoffs[tr], num_tf, "t_fpay");
      cuda_check(cudaMemcpy(im.d_turn_fold_payoffs[tr], pay.data(),
                            num_tf * sizeof(float), cudaMemcpyHostToDevice), "cpy t_fpay");
    }
  }

  // Build river subgame for every turn chance node (sized for num_canon_riv + BF16!).
  const float P0 = cfg.turn_cfg.initial_pot;
  im.subgames.resize(im.turn_tree.showdown_nodes.size());

  for (size_t ci = 0; ci < im.turn_tree.showdown_nodes.size(); ++ci) {
    auto& sg = im.subgames[ci];
    sg.turn_chance_node_id = im.turn_tree.showdown_nodes[ci];
    const TreeNode& cn = im.turn_tree.nodes[sg.turn_chance_node_id];
    sg.turn_invested = cn.invested[0];

    BetTreeConfig rcfg = cfg.river_cfg;
    rcfg.initial_pot = cn.pot;
    rcfg.effective_stack = std::max(0.0f, cfg.turn_cfg.effective_stack - sg.turn_invested);

    if (rcfg.effective_stack < 1e-3f) {
      sg.tree.config = rcfg;
      TreeNode sd{};
      sd.type = NodeType::Showdown;
      sd.pot = cn.pot;
      sd.rake = cn.rake;
      sd.showdown_id = 0;
      sg.tree.nodes.push_back(sd);
      sg.tree.showdown_nodes.push_back(0);
      sg.tree.total_action_edges = 0;
    } else {
      sg.tree = GameTree::build_river(rcfg);
    }

    im.max_riv_nodes = std::max<int>(im.max_riv_nodes, static_cast<int>(sg.tree.nodes.size()));
    im.max_riv_edges = std::max<int>(im.max_riv_edges, sg.tree.total_action_edges);

    if (sg.tree.total_action_edges > 0) {
      const size_t e_elems =
          static_cast<size_t>(im.num_canon_riv) * sg.tree.total_action_edges * im.n_riv;
      im.alloc(sg.d_regrets, e_elems, "sg_reg_bf16");
      im.alloc(sg.d_cum_strat, e_elems, "sg_cum_fp32");
      cuda_check(cudaMemset(sg.d_regrets, 0, e_elems * sizeof(__nv_bfloat16)), "zero sg_reg");
      cuda_check(cudaMemset(sg.d_cum_strat, 0, e_elems * sizeof(float)), "zero sg_cum");

      std::vector<int32_t> r_ch(sg.tree.total_action_edges);
      for (size_t aid = 0; aid < sg.tree.action_nodes.size(); ++aid) {
        const TreeNode& node = sg.tree.nodes[sg.tree.action_nodes[aid]];
        const int32_t off = sg.tree.node_edge_offset[aid];
        for (int a = 0; a < node.num_actions; ++a) {
          r_ch[off + a] = sg.tree.actions[node.action_offset + a].child;
        }
      }
      im.alloc(sg.d_action_children, r_ch.size(), "sg_ac");
      cuda_check(cudaMemcpy(sg.d_action_children, r_ch.data(),
                            r_ch.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "cpy sg_ac");
    }

    const int num_sd = static_cast<int>(sg.tree.showdown_nodes.size());
    if (num_sd > 0) {
      std::vector<float> hn(num_sd), ht(num_sd);
      for (int i = 0; i < num_sd; ++i) {
        const TreeNode& sn = sg.tree.nodes[sg.tree.showdown_nodes[i]];
        hn[i] = 0.5f * (P0 - sn.rake);
        ht[i] = hn[i] + sg.turn_invested + sn.invested[0];
      }
      im.alloc(sg.d_sd_node_ids, num_sd, "sg_sd_ids");
      im.alloc(sg.d_sd_half_net_pot, num_sd, "sg_sd_hn");
      im.alloc(sg.d_sd_half_total_net, num_sd, "sg_sd_ht");
      cuda_check(cudaMemcpy(sg.d_sd_node_ids, sg.tree.showdown_nodes.data(),
                            num_sd * sizeof(int32_t), cudaMemcpyHostToDevice), "cpy sg_sd");
      cuda_check(cudaMemcpy(sg.d_sd_half_net_pot, hn.data(),
                            num_sd * sizeof(float), cudaMemcpyHostToDevice), "cpy sg_hn");
      cuda_check(cudaMemcpy(sg.d_sd_half_total_net, ht.data(),
                            num_sd * sizeof(float), cudaMemcpyHostToDevice), "cpy sg_ht");
    }

    const int num_f = static_cast<int>(sg.tree.fold_nodes.size());
    if (num_f > 0) {
      im.alloc(sg.d_fold_node_ids, num_f, "sg_f_ids");
      cuda_check(cudaMemcpy(sg.d_fold_node_ids, sg.tree.fold_nodes.data(),
                            num_f * sizeof(int32_t), cudaMemcpyHostToDevice), "cpy sg_f");
      for (int tr = 0; tr < 2; ++tr) {
        std::vector<float> pay(num_f);
        for (int i = 0; i < num_f; ++i) {
          const TreeNode& fn = sg.tree.nodes[sg.tree.fold_nodes[i]];
          pay[i] = (fn.player == tr)
                       ? (P0 + sg.turn_invested + fn.invested[1 - tr])
                       : (-(sg.turn_invested + fn.invested[tr]));
        }
        im.alloc(sg.d_fold_payoffs[tr], num_f, "sg_fpay");
        cuda_check(cudaMemcpy(sg.d_fold_payoffs[tr], pay.data(),
                              num_f * sizeof(float), cudaMemcpyHostToDevice), "cpy sg_fpay");
      }
    }
  }

  if (im.max_riv_edges > 0) {
    im.alloc(im.d_riv_cur_strat,
             static_cast<size_t>(im.num_canon_riv) * im.max_riv_edges * im.n_riv, "riv_cur_bf16");
  }
  const size_t riv_node_f = static_cast<size_t>(im.num_canon_riv) * im.max_riv_nodes * im.n_riv;
  im.alloc(im.d_riv_reach_hero, riv_node_f, "riv_rh");
  im.alloc(im.d_riv_reach_opp, riv_node_f, "riv_ro");
  im.alloc(im.d_riv_cfv, riv_node_f, "riv_cfv");

  if (board_data.k == 4) {
    constexpr int riv_smem = kPlo4RivSmemFloats * sizeof(float);
    constexpr int turn_smem = kPlo4TurnSmemFloats * sizeof(float);
    cuda_check(cudaFuncSetAttribute(multi_river_showdown_plo4_kernel,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, riv_smem),
               "smem mr_sd");
    cuda_check(cudaFuncSetAttribute(multi_river_fold_plo4_kernel,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, riv_smem),
               "smem mr_fold");
    cuda_check(cudaFuncSetAttribute(turn_fold_plo4_kernel,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, turn_smem),
               "smem turn_fold");
  }
}

CudaTurnSolver::~CudaTurnSolver() = default;

void CudaTurnSolver::set_node_lock(const NodeLock& lock) {
  auto& im = *impl_;
  const size_t na_nodes = im.turn_tree.action_nodes.size();
  if (lock.action_node_id < 0 || static_cast<size_t>(lock.action_node_id) >= na_nodes) return;
  if (im.turn_locks.size() < na_nodes) im.turn_locks.resize(na_nodes);
  auto& gl = im.turn_locks[static_cast<size_t>(lock.action_node_id)];
  gl.free_gpu();
  if (!lock.is_locked.empty() && !lock.fixed_strat.empty()) {
    cuda_check(cudaMalloc(&gl.d_is_locked, lock.is_locked.size()), "turn lock mask");
    cuda_check(cudaMemcpy(gl.d_is_locked, lock.is_locked.data(), lock.is_locked.size(),
                          cudaMemcpyHostToDevice), "cpy turn lock mask");
    cuda_check(cudaMalloc(&gl.d_fixed_strat, lock.fixed_strat.size() * sizeof(float)), "turn lock strat");
    cuda_check(cudaMemcpy(gl.d_fixed_strat, lock.fixed_strat.data(),
                          lock.fixed_strat.size() * sizeof(float), cudaMemcpyHostToDevice),
               "cpy turn lock strat");
  }
  if (im.step_graph_exec) { cudaGraphExecDestroy(im.step_graph_exec); im.step_graph_exec = nullptr; }
  if (im.step_graph) { cudaGraphDestroy(im.step_graph); im.step_graph = nullptr; }
}

void CudaTurnSolver::step(int num_iterations) {
  auto& im = *impl_;
  const int n_t = im.n_turn;
  const int n_r = im.n_riv;
  const int R = im.num_canon_riv;
  const int grid_t = (n_t + 255) / 256;
  const int grid_r = (n_r + 255) / 256;
  const dim3 grid_r_canon(grid_r, R);
  const dim3 grid_r_full48(grid_r, kTurnRemaining);
  const int num_tf = static_cast<int>(im.turn_tree.fold_nodes.size());
  const float chance_scale = 1.0f / static_cast<float>(kTurnRemaining - 2 * im.bd.k);
  constexpr size_t kRivSmem = kPlo4RivSmemFloats * sizeof(float);
  constexpr size_t kTurnSmem = kPlo4TurnSmemFloats * sizeof(float);

  if (!im.step_graph_exec) {
    cuda_check(cudaStreamBeginCapture(im.stream, cudaStreamCaptureModeGlobal), "turn graph begin");

    turn_inc_dcfr_kernel<<<1, 1, 0, im.stream>>>(im.d_iter, im.d_dcfr);

    for (int tr = 0; tr < 2; ++tr) {
      cudaMemcpyAsync(im.d_turn_reach_hero, im.d_turn_init[tr], n_t * sizeof(float),
                      cudaMemcpyDeviceToDevice, im.stream);
      cudaMemcpyAsync(im.d_turn_reach_opp, im.d_turn_init[1 - tr], n_t * sizeof(float),
                      cudaMemcpyDeviceToDevice, im.stream);

      for (size_t aid = 0; aid < im.turn_tree.action_nodes.size(); ++aid) {
        const int32_t nid = im.turn_tree.action_nodes[aid];
        const TreeNode& node = im.turn_tree.nodes[nid];
        const int32_t edge_off = im.turn_tree.node_edge_offset[aid];
        const uint8_t* lk_mask = (aid < im.turn_locks.size()) ? im.turn_locks[aid].d_is_locked : nullptr;
        const float* lk_strat = (aid < im.turn_locks.size()) ? im.turn_locks[aid].d_fixed_strat : nullptr;
        batched_forward_action_bf16_kernel<<<dim3(grid_t, 1), 256, 0, im.stream>>>(
            n_t, node.num_actions, static_cast<int>(im.turn_tree.nodes.size()),
            im.turn_tree.total_action_edges, nid, edge_off,
            (node.player == tr) ? 1 : 0, im.d_dcfr,
            im.d_turn_regrets, im.d_turn_cum_strat, im.d_turn_cur_strat,
            im.d_turn_action_children + edge_off,
            im.d_turn_reach_hero, im.d_turn_reach_opp,
            lk_mask, lk_strat);
      }

      if (num_tf > 0) {
        if (im.bd.k == 2) {
          turn_fold_nlhe_kernel<<<num_tf, 256, 0, im.stream>>>(
              n_t, im.d_turn_packed, im.d_turn_fold_ids, im.d_turn_fold_payoffs[tr],
              im.d_turn_reach_opp, im.d_turn_cfv);
        } else {
          turn_fold_plo4_kernel<<<num_tf, 1024, kTurnSmem, im.stream>>>(
              n_t, im.d_turn_packed, im.d_turn_fold_ids, im.d_turn_fold_payoffs[tr],
              im.d_turn_reach_opp, im.d_turn_cfv);
        }
      }

      for (const auto& sg : im.subgames) {
        const int r_nodes = static_cast<int>(sg.tree.nodes.size());
        const int r_edges = sg.tree.total_action_edges;
        const size_t c_off = static_cast<size_t>(sg.turn_chance_node_id) * n_t;

        gather_turn_to_canon_rivers_kernel<<<grid_r_canon, 256, 0, im.stream>>>(
            n_r, r_nodes, im.d_canon_riv_to_turn_all,
            im.d_turn_reach_hero + c_off, im.d_turn_reach_opp + c_off,
            im.d_riv_reach_hero, im.d_riv_reach_opp);

        for (size_t aid = 0; aid < sg.tree.action_nodes.size(); ++aid) {
          const int32_t nid = sg.tree.action_nodes[aid];
          const TreeNode& node = sg.tree.nodes[nid];
          const int32_t edge_off = sg.tree.node_edge_offset[aid];
          batched_forward_action_bf16_kernel<<<grid_r_canon, 256, 0, im.stream>>>(
              n_r, node.num_actions, r_nodes, r_edges, nid, edge_off,
              (node.player == tr) ? 1 : 0, im.d_dcfr,
              sg.d_regrets, sg.d_cum_strat, im.d_riv_cur_strat,
              sg.d_action_children + edge_off,
              im.d_riv_reach_hero, im.d_riv_reach_opp);
        }

        const int num_sd = static_cast<int>(sg.tree.showdown_nodes.size());
        const int num_f = static_cast<int>(sg.tree.fold_nodes.size());
        if (im.bd.k == 2) {
          if (num_sd > 0) {
            multi_river_showdown_nlhe_kernel<<<R * num_sd, 256, 0, im.stream>>>(
                num_sd, r_nodes, n_r, im.d_riv_packed_all, im.d_rank_offsets_all,
                im.d_rank_offset_starts, im.d_num_ranks_per_riv,
                sg.d_sd_node_ids, sg.d_sd_half_net_pot, sg.d_sd_half_total_net,
                im.d_riv_reach_opp, im.d_riv_cfv);
          }
          if (num_f > 0) {
            multi_river_fold_nlhe_kernel<<<R * num_f, 256, 0, im.stream>>>(
                num_f, r_nodes, n_r, im.d_riv_packed_all,
                sg.d_fold_node_ids, sg.d_fold_payoffs[tr],
                im.d_riv_reach_opp, im.d_riv_cfv);
          }
        } else {
          if (num_sd > 0) {
            multi_river_showdown_plo4_kernel<<<R * num_sd, 1024, kRivSmem, im.stream>>>(
                num_sd, r_nodes, n_r, im.d_riv_packed_all, im.d_rank_offsets_all,
                im.d_rank_offset_starts, im.d_num_ranks_per_riv,
                sg.d_sd_node_ids, sg.d_sd_half_net_pot, sg.d_sd_half_total_net,
                im.d_riv_reach_opp, im.d_riv_cfv);
          }
          if (num_f > 0) {
            multi_river_fold_plo4_kernel<<<R * num_f, 1024, kRivSmem, im.stream>>>(
                num_f, r_nodes, n_r, im.d_riv_packed_all,
                sg.d_fold_node_ids, sg.d_fold_payoffs[tr],
                im.d_riv_reach_opp, im.d_riv_cfv);
          }
        }

        for (int aid = static_cast<int>(sg.tree.action_nodes.size()) - 1; aid >= 0; --aid) {
          const int32_t nid = sg.tree.action_nodes[aid];
          const TreeNode& node = sg.tree.nodes[nid];
          const int32_t edge_off = sg.tree.node_edge_offset[aid];
          batched_backward_action_bf16_kernel<<<grid_r_canon, 256, 0, im.stream>>>(
              n_r, node.num_actions, r_nodes, r_edges, nid, edge_off,
              (node.player == tr) ? 1 : 0, im.d_dcfr,
              im.d_riv_cur_strat, sg.d_regrets,
              sg.d_action_children + edge_off, im.d_riv_cfv);
        }

        cudaMemsetAsync(im.d_turn_cfv + c_off, 0, n_t * sizeof(float), im.stream);
        scatter_full48_to_turn_kernel<<<grid_r_full48, 256, 0, im.stream>>>(
            n_r, r_nodes, chance_scale, im.d_full_to_canon,
            im.d_full_scatter_turn_idx, im.d_riv_cfv, im.d_turn_cfv + c_off);
      }

      for (int aid = static_cast<int>(im.turn_tree.action_nodes.size()) - 1; aid >= 0; --aid) {
        const int32_t nid = im.turn_tree.action_nodes[aid];
        const TreeNode& node = im.turn_tree.nodes[nid];
        const int32_t edge_off = im.turn_tree.node_edge_offset[aid];
        const uint8_t* lk_mask = (static_cast<size_t>(aid) < im.turn_locks.size())
                                     ? im.turn_locks[static_cast<size_t>(aid)].d_is_locked
                                     : nullptr;
        batched_backward_action_bf16_kernel<<<dim3(grid_t, 1), 256, 0, im.stream>>>(
            n_t, node.num_actions, static_cast<int>(im.turn_tree.nodes.size()),
            im.turn_tree.total_action_edges, nid, edge_off,
            (node.player == tr) ? 1 : 0, im.d_dcfr,
            im.d_turn_cur_strat, im.d_turn_regrets,
            im.d_turn_action_children + edge_off, im.d_turn_cfv,
            lk_mask);
      }
    }

    cuda_check(cudaStreamEndCapture(im.stream, &im.step_graph), "turn graph end");
    cuda_check(cudaGraphInstantiate(&im.step_graph_exec, im.step_graph, nullptr, nullptr, 0),
               "turn graph instantiate");
  }

  for (int it = 0; it < num_iterations; ++it) {
    ++im.iter;
    cuda_check(cudaGraphLaunch(im.step_graph_exec, im.stream), "turn graph launch");
  }
}

void CudaTurnSolver::sync() { cuda_check(cudaStreamSynchronize(impl_->stream), "CudaTurnSolver sync"); }

std::vector<float> CudaTurnSolver::get_turn_average_strategy() const {
  const auto& im = *impl_;
  cuda_check(cudaStreamSynchronize(im.stream), "sync before turn avg");
  const size_t total = static_cast<size_t>(im.turn_tree.total_action_edges) * im.n_turn;
  std::vector<float> cum(total);
  cuda_check(cudaMemcpy(cum.data(), im.d_turn_cum_strat, total * sizeof(float),
                        cudaMemcpyDeviceToHost), "dl turn cum");
  std::vector<float> avg(total, 0.0f);
  for (size_t aid = 0; aid < im.turn_tree.action_nodes.size(); ++aid) {
    const TreeNode& node = im.turn_tree.nodes[im.turn_tree.action_nodes[aid]];
    const int num_a = node.num_actions;
    const size_t base = static_cast<size_t>(im.turn_tree.node_edge_offset[aid]) * im.n_turn;
    const float inv_a = 1.0f / static_cast<float>(num_a);
    for (int h = 0; h < im.n_turn; ++h) {
      float sum = 0.0f;
      for (int a = 0; a < num_a; ++a) sum += cum[base + static_cast<size_t>(a) * im.n_turn + h];
      if (sum > 1e-20f) {
        const float inv_s = 1.0f / sum;
        for (int a = 0; a < num_a; ++a) {
          avg[base + static_cast<size_t>(a) * im.n_turn + h] =
              cum[base + static_cast<size_t>(a) * im.n_turn + h] * inv_s;
        }
      } else {
        for (int a = 0; a < num_a; ++a) avg[base + static_cast<size_t>(a) * im.n_turn + h] = inv_a;
      }
    }
  }
  return avg;
}

ExploitabilityResult CudaTurnSolver::compute_exploitability() const {
  const auto& im = *impl_;
  const int n_t = im.n_turn;
  const int n_r = im.n_riv;
  const int R = im.num_canon_riv;
  const float P0 = im.cfg.turn_cfg.initial_pot;
  const float chance_scale = 1.0f / static_cast<float>(kTurnRemaining - 2 * im.bd.k);

  auto turn_avg = get_turn_average_strategy();

  // Download normalized river average strategies per canonical river.
  std::vector<std::vector<float>> riv_avgs(im.subgames.size());
  for (size_t ci = 0; ci < im.subgames.size(); ++ci) {
    const auto& sg = im.subgames[ci];
    if (sg.tree.total_action_edges == 0) continue;
    const size_t total = static_cast<size_t>(R) * sg.tree.total_action_edges * n_r;
    std::vector<float> cum(total);
    cuda_check(cudaMemcpy(cum.data(), sg.d_cum_strat, total * sizeof(float),
                          cudaMemcpyDeviceToHost), "dl riv cum");
    auto& avg = riv_avgs[ci];
    avg.assign(total, 0.0f);
    for (int cr = 0; cr < R; ++cr) {
      const size_t r_off = static_cast<size_t>(cr) * sg.tree.total_action_edges * n_r;
      for (size_t aid = 0; aid < sg.tree.action_nodes.size(); ++aid) {
        const TreeNode& node = sg.tree.nodes[sg.tree.action_nodes[aid]];
        const int num_a = node.num_actions;
        const size_t base = r_off + static_cast<size_t>(sg.tree.node_edge_offset[aid]) * n_r;
        const float inv_a = 1.0f / static_cast<float>(num_a);
        for (int h = 0; h < n_r; ++h) {
          float sum = 0.0f;
          for (int a = 0; a < num_a; ++a) sum += cum[base + static_cast<size_t>(a) * n_r + h];
          if (sum > 1e-20f) {
            float inv_s = 1.0f / sum;
            for (int a = 0; a < num_a; ++a) {
              avg[base + static_cast<size_t>(a) * n_r + h] =
                  cum[base + static_cast<size_t>(a) * n_r + h] * inv_s;
            }
          } else {
            for (int a = 0; a < num_a; ++a) avg[base + static_cast<size_t>(a) * n_r + h] = inv_a;
          }
        }
      }
    }
  }

  std::vector<float> tmp_r_disj(n_r);
  std::function<void(const RiverSubgameGpu&, int, int32_t, int, const float*, const float*, float*)>
      br_river = [&](const RiverSubgameGpu& sg, int canon_local_r, int32_t nid, int br_p,
                     const float* r_avg, const float* opp, float* out_ev) {
        const TreeNode& node = sg.tree.nodes[nid];
        const auto& rh = im.bd.river_hands[canon_local_r];
        if (node.type == NodeType::Fold) {
          disjoint_reach_cpu(rh, {opp, static_cast<size_t>(rh.num_combos)},
                             {tmp_r_disj.data(), static_cast<size_t>(rh.num_combos)});
          float pay = (node.player == br_p)
                          ? (P0 + sg.turn_invested + node.invested[1 - br_p])
                          : (-(sg.turn_invested + node.invested[br_p]));
          for (int h = 0; h < rh.num_combos; ++h) out_ev[h] = pay * tmp_r_disj[h];
          return;
        }
        if (node.type == NodeType::Showdown) {
          showdown_cpu(rh, {opp, static_cast<size_t>(rh.num_combos)},
                       {out_ev, static_cast<size_t>(rh.num_combos)},
                       {tmp_r_disj.data(), static_cast<size_t>(rh.num_combos)});
          float hn = 0.5f * (P0 - node.rake);
          float ht = hn + sg.turn_invested + node.invested[0];
          for (int h = 0; h < rh.num_combos; ++h) out_ev[h] = hn * tmp_r_disj[h] + ht * out_ev[h];
          return;
        }
        const int num_a = node.num_actions;
        std::vector<float> child_ev(n_r);
        if (node.player == br_p) {
          for (int a = 0; a < num_a; ++a) {
            br_river(sg, canon_local_r, sg.tree.actions[node.action_offset + a].child, br_p, r_avg,
                     opp, child_ev.data());
            if (a == 0) std::memcpy(out_ev, child_ev.data(), n_r * sizeof(float));
            else for (int h = 0; h < n_r; ++h) if (child_ev[h] > out_ev[h]) out_ev[h] = child_ev[h];
          }
        } else {
          std::memset(out_ev, 0, n_r * sizeof(float));
          std::vector<float> child_opp(n_r);
          const size_t base = static_cast<size_t>(sg.tree.node_edge_offset[node.action_node_id]) * n_r;
          for (int a = 0; a < num_a; ++a) {
            const float* sa = r_avg + base + static_cast<size_t>(a) * n_r;
            for (int h = 0; h < n_r; ++h) child_opp[h] = opp[h] * sa[h];
            br_river(sg, canon_local_r, sg.tree.actions[node.action_offset + a].child, br_p, r_avg,
                     child_opp.data(), child_ev.data());
            for (int h = 0; h < n_r; ++h) out_ev[h] += child_ev[h];
          }
        }
      };

  // Exact 48-river Turn Best Response (evaluates every single one of the 48 river runouts!).
  std::vector<float> tmp_t_disj(n_t);
  std::function<void(int32_t, int, const float*, float*)> br_turn =
      [&](int32_t nid, int br_p, const float* opp, float* out_ev) {
        const TreeNode& node = im.turn_tree.nodes[nid];
        if (node.type == NodeType::Fold) {
          disjoint_reach_turn_cpu(im.bd, {opp, static_cast<size_t>(n_t)}, tmp_t_disj);
          float pay = (node.player == br_p) ? (P0 + node.invested[1 - br_p])
                                            : (-node.invested[br_p]);
          for (int h = 0; h < n_t; ++h) out_ev[h] = pay * tmp_t_disj[h];
          return;
        }
        if (node.type == NodeType::Showdown) {
          const int ci = node.showdown_id;
          const auto& sg = im.subgames[ci];
          std::memset(out_ev, 0, n_t * sizeof(float));
          std::vector<float> r_opp(n_r, 0.0f), r_ev(n_r, 0.0f);
          for (int r_full = 0; r_full < kTurnRemaining; ++r_full) {
            const int cr = im.full_to_canon[r_full];
            const int canon_local_r = im.canon_local_riv[cr];
            const int act_r_n = im.bd.river_hands[canon_local_r].num_combos;
            const int32_t* scat =
                im.h_full_scatter_turn_idx.data() + static_cast<size_t>(r_full) * n_r;
            for (int s = 0; s < act_r_n; ++s) r_opp[s] = opp[scat[s]];
            const float* r_avg =
                riv_avgs[ci].empty()
                    ? nullptr
                    : (riv_avgs[ci].data() +
                       static_cast<size_t>(cr) * sg.tree.total_action_edges * n_r);
            br_river(sg, canon_local_r, 0, br_p, r_avg, r_opp.data(), r_ev.data());
            for (int s = 0; s < act_r_n; ++s) out_ev[scat[s]] += chance_scale * r_ev[s];
          }
          return;
        }
        const int num_a = node.num_actions;
        std::vector<float> child_ev(n_t);
        if (node.player == br_p) {
          for (int a = 0; a < num_a; ++a) {
            br_turn(im.turn_tree.actions[node.action_offset + a].child, br_p, opp, child_ev.data());
            if (a == 0) std::memcpy(out_ev, child_ev.data(), n_t * sizeof(float));
            else for (int h = 0; h < n_t; ++h) if (child_ev[h] > out_ev[h]) out_ev[h] = child_ev[h];
          }
        } else {
          std::memset(out_ev, 0, n_t * sizeof(float));
          std::vector<float> child_opp(n_t);
          const size_t base =
              static_cast<size_t>(im.turn_tree.node_edge_offset[node.action_node_id]) * n_t;
          for (int a = 0; a < num_a; ++a) {
            const float* sa = turn_avg.data() + base + static_cast<size_t>(a) * n_t;
            for (int h = 0; h < n_t; ++h) child_opp[h] = opp[h] * sa[h];
            br_turn(im.turn_tree.actions[node.action_offset + a].child, br_p, child_opp.data(),
                    child_ev.data());
            for (int h = 0; h < n_t; ++h) out_ev[h] += child_ev[h];
          }
        }
      };

  disjoint_reach_turn_cpu(im.bd, im.host_init[1], tmp_t_disj);
  double z = 0.0;
  for (int h = 0; h < n_t; ++h) {
    z += static_cast<double>(im.host_init[0][h]) * static_cast<double>(tmp_t_disj[h]);
  }

  std::vector<float> oop_ev(n_t), ip_ev(n_t);
  br_turn(0, 0, im.host_init[1].data(), oop_ev.data());
  br_turn(0, 1, im.host_init[0].data(), ip_ev.data());

  double oop_tot = 0.0, ip_tot = 0.0;
  for (int h = 0; h < n_t; ++h) {
    oop_tot += static_cast<double>(im.host_init[0][h]) * static_cast<double>(oop_ev[h]);
    ip_tot += static_cast<double>(im.host_init[1][h]) * static_cast<double>(ip_ev[h]);
  }

  ExploitabilityResult res{};
  res.oop_br_ev = oop_tot / z;
  res.ip_br_ev = ip_tot / z;
  res.exploitability = 0.5 * (res.oop_br_ev + res.ip_br_ev - static_cast<double>(P0));
  res.exploitability_pct = 100.0 * res.exploitability / static_cast<double>(P0);
  return res;
}

std::vector<float> CudaTurnSolver::compute_turn_action_evs() const {
  const auto& im = *impl_;
  const int n_t = im.n_turn;
  const int n_r = im.n_riv;
  const int R = im.num_canon_riv;
  const float P0 = im.cfg.turn_cfg.initial_pot;
  const float chance_scale = 1.0f / static_cast<float>(kTurnRemaining - 2 * im.bd.k);

  if (im.bd.k == 4) {
    // GPU-accelerated exact Turn action EV pass (~60ms on RTX 5070 Ti vs ~30s on CPU for PLO4).
    cuda_check(cudaStreamSynchronize(im.stream), "turn ev sync0");
    std::vector<float> action_evs(static_cast<size_t>(im.turn_tree.total_action_edges) * n_t, 0.0f);
    const int grid_t = (n_t + 255) / 256;
    const int grid_r = (n_r + 255) / 256;
    const dim3 grid_r_canon(grid_r, R);
    const dim3 grid_r_full48(grid_r, kTurnRemaining);
    const int num_tf = static_cast<int>(im.turn_tree.fold_nodes.size());
    constexpr size_t kRivSmem = kPlo4RivSmemFloats * sizeof(float);
    constexpr size_t kTurnSmem = kPlo4TurnSmemFloats * sizeof(float);
    const size_t tn_total = im.turn_tree.nodes.size() * static_cast<size_t>(n_t);
    std::vector<float> h_cfv(tn_total), h_opp(tn_total), node_disj(n_t);

    for (int tr = 0; tr < 2; ++tr) {
      cudaMemcpyAsync(im.d_turn_reach_hero, im.d_turn_init[tr], n_t * sizeof(float),
                      cudaMemcpyDeviceToDevice, im.stream);
      cudaMemcpyAsync(im.d_turn_reach_opp, im.d_turn_init[1 - tr], n_t * sizeof(float),
                      cudaMemcpyDeviceToDevice, im.stream);
      for (size_t aid = 0; aid < im.turn_tree.action_nodes.size(); ++aid) {
        const int32_t nid = im.turn_tree.action_nodes[aid];
        const TreeNode& node = im.turn_tree.nodes[nid];
        const int32_t edge_off = im.turn_tree.node_edge_offset[aid];
        const uint8_t* lk_mask = (aid < im.turn_locks.size()) ? im.turn_locks[aid].d_is_locked : nullptr;
        const float* lk_strat = (aid < im.turn_locks.size()) ? im.turn_locks[aid].d_fixed_strat : nullptr;
        batched_forward_action_bf16_kernel<<<dim3(grid_t, 1), 256, 0, im.stream>>>(
            n_t, node.num_actions, static_cast<int>(im.turn_tree.nodes.size()),
            im.turn_tree.total_action_edges, nid, edge_off,
            (node.player == tr) ? 1 : 0, im.d_dcfr,
            im.d_turn_regrets, im.d_turn_cum_strat, im.d_turn_cur_strat,
            im.d_turn_action_children + edge_off,
            im.d_turn_reach_hero, im.d_turn_reach_opp,
            lk_mask, lk_strat);
      }
      if (num_tf > 0) {
        turn_fold_plo4_kernel<<<num_tf, 1024, kTurnSmem, im.stream>>>(
            n_t, im.d_turn_packed, im.d_turn_fold_ids, im.d_turn_fold_payoffs[tr],
            im.d_turn_reach_opp, im.d_turn_cfv);
      }
      for (const auto& sg : im.subgames) {
        const int r_nodes = static_cast<int>(sg.tree.nodes.size());
        const int r_edges = sg.tree.total_action_edges;
        const size_t c_off = static_cast<size_t>(sg.turn_chance_node_id) * n_t;
        gather_turn_to_canon_rivers_kernel<<<grid_r_canon, 256, 0, im.stream>>>(
            n_r, r_nodes, im.d_canon_riv_to_turn_all,
            im.d_turn_reach_hero + c_off, im.d_turn_reach_opp + c_off,
            im.d_riv_reach_hero, im.d_riv_reach_opp);
        for (size_t aid = 0; aid < sg.tree.action_nodes.size(); ++aid) {
          const int32_t nid = sg.tree.action_nodes[aid];
          const TreeNode& node = sg.tree.nodes[nid];
          const int32_t edge_off = sg.tree.node_edge_offset[aid];
          batched_forward_action_bf16_kernel<<<grid_r_canon, 256, 0, im.stream>>>(
              n_r, node.num_actions, r_nodes, r_edges, nid, edge_off,
              (node.player == tr) ? 1 : 0, im.d_dcfr,
              sg.d_regrets, sg.d_cum_strat, im.d_riv_cur_strat,
              sg.d_action_children + edge_off,
              im.d_riv_reach_hero, im.d_riv_reach_opp);
        }
        const int num_sd = static_cast<int>(sg.tree.showdown_nodes.size());
        const int num_f = static_cast<int>(sg.tree.fold_nodes.size());
        if (num_sd > 0) {
          multi_river_showdown_plo4_kernel<<<R * num_sd, 1024, kRivSmem, im.stream>>>(
              num_sd, r_nodes, n_r, im.d_riv_packed_all, im.d_rank_offsets_all,
              im.d_rank_offset_starts, im.d_num_ranks_per_riv,
              sg.d_sd_node_ids, sg.d_sd_half_net_pot, sg.d_sd_half_total_net,
              im.d_riv_reach_opp, im.d_riv_cfv);
        }
        if (num_f > 0) {
          multi_river_fold_plo4_kernel<<<R * num_f, 1024, kRivSmem, im.stream>>>(
              num_f, r_nodes, n_r, im.d_riv_packed_all,
              sg.d_fold_node_ids, sg.d_fold_payoffs[tr],
              im.d_riv_reach_opp, im.d_riv_cfv);
        }
        for (int aid = static_cast<int>(sg.tree.action_nodes.size()) - 1; aid >= 0; --aid) {
          const int32_t nid = sg.tree.action_nodes[aid];
          const TreeNode& node = sg.tree.nodes[nid];
          const int32_t edge_off = sg.tree.node_edge_offset[aid];
          batched_backward_action_bf16_kernel<<<grid_r_canon, 256, 0, im.stream>>>(
              n_r, node.num_actions, r_nodes, r_edges, nid, edge_off,
              (node.player == tr) ? 1 : 0, im.d_dcfr,
              im.d_riv_cur_strat, sg.d_regrets,
              sg.d_action_children + edge_off, im.d_riv_cfv);
        }
        cudaMemsetAsync(im.d_turn_cfv + c_off, 0, n_t * sizeof(float), im.stream);
        scatter_full48_to_turn_kernel<<<grid_r_full48, 256, 0, im.stream>>>(
            n_r, r_nodes, chance_scale, im.d_full_to_canon,
            im.d_full_scatter_turn_idx, im.d_riv_cfv, im.d_turn_cfv + c_off);
      }
      for (int aid = static_cast<int>(im.turn_tree.action_nodes.size()) - 1; aid >= 0; --aid) {
        const int32_t nid = im.turn_tree.action_nodes[aid];
        const TreeNode& node = im.turn_tree.nodes[nid];
        const int32_t edge_off = im.turn_tree.node_edge_offset[aid];
        const uint8_t* lk_mask = (static_cast<size_t>(aid) < im.turn_locks.size())
                                     ? im.turn_locks[static_cast<size_t>(aid)].d_is_locked
                                     : nullptr;
        batched_backward_action_bf16_kernel<<<dim3(grid_t, 1), 256, 0, im.stream>>>(
            n_t, node.num_actions, static_cast<int>(im.turn_tree.nodes.size()),
            im.turn_tree.total_action_edges, nid, edge_off,
            (node.player == tr) ? 1 : 0, im.d_dcfr,
            im.d_turn_cur_strat, im.d_turn_regrets,
            im.d_turn_action_children + edge_off, im.d_turn_cfv,
            lk_mask);
      }
      cuda_check(cudaStreamSynchronize(im.stream), "turn ev sync1");
      cudaMemcpy(h_cfv.data(), im.d_turn_cfv, tn_total * sizeof(float), cudaMemcpyDeviceToHost);
      cudaMemcpy(h_opp.data(), im.d_turn_reach_opp, tn_total * sizeof(float), cudaMemcpyDeviceToHost);
      for (size_t aid = 0; aid < im.turn_tree.action_nodes.size(); ++aid) {
        const int32_t nid = im.turn_tree.action_nodes[aid];
        const TreeNode& node = im.turn_tree.nodes[nid];
        if (node.player != tr) continue;
        const float* opp_ptr = h_opp.data() + static_cast<size_t>(nid) * n_t;
        disjoint_reach_turn_cpu(im.bd, {opp_ptr, static_cast<size_t>(n_t)}, node_disj);
        const int32_t off = im.turn_tree.node_edge_offset[aid];
        const float inv_p = node.invested[tr];
        for (int a = 0; a < node.num_actions; ++a) {
          const int32_t ch = im.turn_tree.actions[node.action_offset + a].child;
          const float* ch_cfv = h_cfv.data() + static_cast<size_t>(ch) * n_t;
          float* dst = action_evs.data() + static_cast<size_t>(off + a) * n_t;
          for (int h = 0; h < n_t; ++h) {
            dst[h] = (node_disj[h] > 1e-12f) ? (ch_cfv[h] / node_disj[h] + inv_p) : 0.0f;
          }
        }
      }
    }
    return action_evs;
  }

  auto turn_avg = get_turn_average_strategy();
  std::vector<float> action_evs(static_cast<size_t>(im.turn_tree.total_action_edges) * n_t, 0.0f);

  std::vector<std::vector<float>> riv_avgs(im.subgames.size());
  for (size_t ci = 0; ci < im.subgames.size(); ++ci) {
    const auto& sg = im.subgames[ci];
    if (sg.tree.total_action_edges == 0) continue;
    const size_t total = static_cast<size_t>(R) * sg.tree.total_action_edges * n_r;
    std::vector<float> cum(total);
    cuda_check(cudaMemcpy(cum.data(), sg.d_cum_strat, total * sizeof(float),
                          cudaMemcpyDeviceToHost), "dl riv cum ev");
    auto& avg = riv_avgs[ci];
    avg.assign(total, 0.0f);
    for (int cr = 0; cr < R; ++cr) {
      const size_t r_off = static_cast<size_t>(cr) * sg.tree.total_action_edges * n_r;
      for (size_t aid = 0; aid < sg.tree.action_nodes.size(); ++aid) {
        const TreeNode& node = sg.tree.nodes[sg.tree.action_nodes[aid]];
        const int num_a = node.num_actions;
        const size_t base = r_off + static_cast<size_t>(sg.tree.node_edge_offset[aid]) * n_r;
        const float inv_a = 1.0f / static_cast<float>(num_a);
        for (int h = 0; h < n_r; ++h) {
          float sum = 0.0f;
          for (int a = 0; a < num_a; ++a) sum += cum[base + static_cast<size_t>(a) * n_r + h];
          if (sum > 1e-20f) {
            float inv_s = 1.0f / sum;
            for (int a = 0; a < num_a; ++a) {
              avg[base + static_cast<size_t>(a) * n_r + h] =
                  cum[base + static_cast<size_t>(a) * n_r + h] * inv_s;
            }
          } else {
            for (int a = 0; a < num_a; ++a) avg[base + static_cast<size_t>(a) * n_r + h] = inv_a;
          }
        }
      }
    }
  }

  std::vector<float> tmp_r_disj(n_r);
  std::function<void(const RiverSubgameGpu&, int, int32_t, int, const float*, const float*, float*)>
      ev_river = [&](const RiverSubgameGpu& sg, int canon_local_r, int32_t nid, int hero_p,
                     const float* r_avg, const float* opp, float* out_ev) {
        const TreeNode& node = sg.tree.nodes[nid];
        const auto& rh = im.bd.river_hands[canon_local_r];
        if (node.type == NodeType::Fold) {
          disjoint_reach_cpu(rh, {opp, static_cast<size_t>(rh.num_combos)},
                             {tmp_r_disj.data(), static_cast<size_t>(rh.num_combos)});
          float pay = (node.player == hero_p)
                          ? (P0 + sg.turn_invested + node.invested[1 - hero_p])
                          : (-(sg.turn_invested + node.invested[hero_p]));
          for (int h = 0; h < rh.num_combos; ++h) out_ev[h] = pay * tmp_r_disj[h];
          return;
        }
        if (node.type == NodeType::Showdown) {
          showdown_cpu(rh, {opp, static_cast<size_t>(rh.num_combos)},
                       {out_ev, static_cast<size_t>(rh.num_combos)},
                       {tmp_r_disj.data(), static_cast<size_t>(rh.num_combos)});
          float hn = 0.5f * (P0 - node.rake);
          float ht = hn + sg.turn_invested + node.invested[0];
          for (int h = 0; h < rh.num_combos; ++h) out_ev[h] = hn * tmp_r_disj[h] + ht * out_ev[h];
          return;
        }
        const int num_a = node.num_actions;
        std::vector<float> child_ev(n_r);
        std::memset(out_ev, 0, n_r * sizeof(float));
        const size_t base = static_cast<size_t>(sg.tree.node_edge_offset[node.action_node_id]) * n_r;
        if (node.player == hero_p) {
          for (int a = 0; a < num_a; ++a) {
            const float* sa = r_avg + base + static_cast<size_t>(a) * n_r;
            ev_river(sg, canon_local_r, sg.tree.actions[node.action_offset + a].child, hero_p, r_avg,
                     opp, child_ev.data());
            for (int h = 0; h < n_r; ++h) out_ev[h] += sa[h] * child_ev[h];
          }
        } else {
          std::vector<float> child_opp(n_r);
          for (int a = 0; a < num_a; ++a) {
            const float* sa = r_avg + base + static_cast<size_t>(a) * n_r;
            for (int h = 0; h < n_r; ++h) child_opp[h] = opp[h] * sa[h];
            ev_river(sg, canon_local_r, sg.tree.actions[node.action_offset + a].child, hero_p, r_avg,
                     child_opp.data(), child_ev.data());
            for (int h = 0; h < n_r; ++h) out_ev[h] += child_ev[h];
          }
        }
      };

  std::vector<float> tmp_t_disj(n_t);
  std::function<void(int32_t, int, const float*, float*)> ev_turn =
      [&](int32_t nid, int hero_p, const float* opp, float* out_ev) {
        const TreeNode& node = im.turn_tree.nodes[nid];
        if (node.type == NodeType::Fold) {
          disjoint_reach_turn_cpu(im.bd, {opp, static_cast<size_t>(n_t)}, tmp_t_disj);
          float pay = (node.player == hero_p) ? (P0 + node.invested[1 - hero_p])
                                              : (-node.invested[hero_p]);
          for (int h = 0; h < n_t; ++h) out_ev[h] = pay * tmp_t_disj[h];
          return;
        }
        if (node.type == NodeType::Showdown) {
          const int ci = node.showdown_id;
          const auto& sg = im.subgames[ci];
          std::memset(out_ev, 0, n_t * sizeof(float));
          std::vector<float> r_opp(n_r, 0.0f), r_ev(n_r, 0.0f);
          for (int r_full = 0; r_full < kTurnRemaining; ++r_full) {
            const int cr = im.full_to_canon[r_full];
            const int canon_local_r = im.canon_local_riv[cr];
            const int act_r_n = im.bd.river_hands[canon_local_r].num_combos;
            const int32_t* scat =
                im.h_full_scatter_turn_idx.data() + static_cast<size_t>(r_full) * n_r;
            for (int s = 0; s < act_r_n; ++s) r_opp[s] = opp[scat[s]];
            const float* r_avg =
                riv_avgs[ci].empty()
                    ? nullptr
                    : (riv_avgs[ci].data() +
                       static_cast<size_t>(cr) * sg.tree.total_action_edges * n_r);
            ev_river(sg, canon_local_r, 0, hero_p, r_avg, r_opp.data(), r_ev.data());
            for (int s = 0; s < act_r_n; ++s) out_ev[scat[s]] += chance_scale * r_ev[s];
          }
          return;
        }
        const int num_a = node.num_actions;
        std::vector<float> child_ev(n_t);
        std::memset(out_ev, 0, n_t * sizeof(float));
        const size_t base =
            static_cast<size_t>(im.turn_tree.node_edge_offset[node.action_node_id]) * n_t;
        if (node.player == hero_p) {
          std::vector<float> node_disj(n_t);
          disjoint_reach_turn_cpu(im.bd, {opp, static_cast<size_t>(n_t)}, node_disj);
          const float inv_p = node.invested[hero_p];
          for (int a = 0; a < num_a; ++a) {
            const float* sa = turn_avg.data() + base + static_cast<size_t>(a) * n_t;
            ev_turn(im.turn_tree.actions[node.action_offset + a].child, hero_p, opp, child_ev.data());
            float* dst = action_evs.data() + base + static_cast<size_t>(a) * n_t;
            for (int h = 0; h < n_t; ++h) {
              out_ev[h] += sa[h] * child_ev[h];
              dst[h] = (node_disj[h] > 1e-12f) ? (child_ev[h] / node_disj[h] + inv_p) : 0.0f;
            }
          }
        } else {
          std::vector<float> child_opp(n_t);
          for (int a = 0; a < num_a; ++a) {
            const float* sa = turn_avg.data() + base + static_cast<size_t>(a) * n_t;
            for (int h = 0; h < n_t; ++h) child_opp[h] = opp[h] * sa[h];
            ev_turn(im.turn_tree.actions[node.action_offset + a].child, hero_p, child_opp.data(),
                    child_ev.data());
            for (int h = 0; h < n_t; ++h) out_ev[h] += child_ev[h];
          }
        }
      };

  std::vector<float> oop_ev(n_t), ip_ev(n_t);
  ev_turn(0, 0, im.host_init[1].data(), oop_ev.data());
  ev_turn(0, 1, im.host_init[0].data(), ip_ev.data());
  return action_evs;
}

int CudaTurnSolver::iteration() const noexcept { return impl_->iter; }
int CudaTurnSolver::num_canonical_rivers() const noexcept { return impl_->num_canon_riv; }
size_t CudaTurnSolver::vram_bytes() const noexcept { return impl_->total_vram; }

}  // namespace solver
