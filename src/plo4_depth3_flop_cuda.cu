#include "solver_engine/flop_solver.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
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

int32_t permute_flop_combo4(uint32_t pk, const std::array<int8_t, kFlopRemaining>& lp) noexcept {
  int a[4] = {lp[pk & 0xFF], lp[(pk >> 8) & 0xFF], lp[(pk >> 16) & 0xFF], lp[(pk >> 24) & 0xFF]};
  std::sort(a, a + 4);
  return colex4(a[0], a[1], a[2], a[3]);
}

bool flop_ranges_sym4(const std::array<Card, kFlopRemaining>& floc_to_card,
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
      int32_t j = full_to_act[static_cast<size_t>(permute_flop_combo4(act_flop_packed[i], lp))];
      if (j < 0) return false;
      if (std::abs(oop[i] - oop[static_cast<size_t>(j)]) > 1e-6f ||
          std::abs(ip[i] - ip[static_cast<size_t>(j)]) > 1e-6f) {
        return false;
      }
    }
  }
  return true;
}

constexpr int kD3R1Groups = 8;
constexpr int kD3RivSmem = 1 + 47 + (kD3R1Groups * 47) + 1081 + 16215;   // 70.9 KB
constexpr int kD3TurnSmem = 1 + 48 + (kD3R1Groups * 48) + 1128 + 17296;  // 75.4 KB
constexpr int kD3FlopSmem = 1 + 49 + (kD3R1Groups * 49) + 1176 + 18424;  // 80.1 KB

__global__ void d3_forward_bf16_kernel(
    int n, int num_actions, int num_nodes, int total_edges,
    int node_id, int edge_off, int acting_is_traverser, float w_t,
    const __nv_bfloat16* __restrict__ reg_all,
    const __nv_bfloat16* __restrict__ lir_all,
    float* __restrict__ cum_all,  // Optional (nullptr for River to save VRAM!)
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
      if (cum_all) cum_all[e_idx] += w_t * opp_r * sa;
      rh_all[ch_off] = p_r;
      ro_all[ch_off] = opp_r * sa;
    }
  }
}

__global__ void d3_backward_bf16_kernel(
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
    if (reg_all) {
      for (int a = 0; a < num_actions; ++a) {
        const float ir = cv[a] - node_val;
        const size_t idx = e_base + static_cast<size_t>(a) * n + h;
        float nr = __bfloat162float(reg_all[idx]) + ir;
        reg_all[idx] = __float2bfloat16((nr > 0.0f) ? nr : 0.0f);
        lir_all[idx] = __float2bfloat16(ir);
      }
    }
  } else {
    float sum = 0.0f;
    for (int a = 0; a < num_actions; ++a) sum += cfv_all[(n_base + child_ids[a]) * n + h];
    cfv_all[parent_off] = sum;
  }
}

__global__ void d3_gather_f2t_kernel(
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

__global__ void d3_scatter_t2f_kernel(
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

// Gather Turn chance node reaches into chunk of stratified rivers [sr0 .. sr0 + chunk - 1].
__global__ void d3_gather_t2r_kernel(
    int r_stride, int r_num_nodes, int t_num_nodes, int n_turn_stride,
    int turn_chance_nid, int num_strat_riv, int sr0,
    const int32_t* __restrict__ sr_s2t_all,  // [total_sr * r_stride]
    const float* __restrict__ turn_hero_all,
    const float* __restrict__ turn_opp_all,
    float* __restrict__ riv_hero_chunk,
    float* __restrict__ riv_opp_chunk) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= r_stride) return;
  const int loc_b = blockIdx.y;
  const int sr_id = sr0 + loc_b;
  const int ct = sr_id / num_strat_riv;
  const int32_t ti = sr_s2t_all[static_cast<size_t>(sr_id) * r_stride + s];
  const size_t dst = static_cast<size_t>(loc_b) * r_num_nodes * r_stride + s;
  if (ti >= 0) {
    const size_t src = (static_cast<size_t>(ct) * t_num_nodes + turn_chance_nid) * n_turn_stride + ti;
    riv_hero_chunk[dst] = turn_hero_all[src];
    riv_opp_chunk[dst] = turn_opp_all[src];
  } else {
    riv_hero_chunk[dst] = 0.0f;
    riv_opp_chunk[dst] = 0.0f;
  }
}

// Scatter River root CFVs from chunk back into Turn chance node CFVs with exact unbiased weights.
__global__ void d3_scatter_r2t_kernel(
    int r_stride, int r_num_nodes, int t_num_nodes, int n_turn_stride,
    int turn_chance_nid, int num_strat_riv, int sr0,
    const int32_t* __restrict__ sr_s2t_all,
    const float* __restrict__ sr_weights,
    const float* __restrict__ turn_unb_scale,  // [T * n_turn_stride]: (44/40) / unb_w
    const float* __restrict__ riv_cfv_chunk,
    float* __restrict__ turn_cfv_all) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= r_stride) return;
  const int loc_b = blockIdx.y;
  const int sr_id = sr0 + loc_b;
  const int ct = sr_id / num_strat_riv;
  const int32_t ti = sr_s2t_all[static_cast<size_t>(sr_id) * r_stride + s];
  if (ti < 0) return;
  const float rv = riv_cfv_chunk[static_cast<size_t>(loc_b) * r_num_nodes * r_stride + s];
  const float w = sr_weights[sr_id] * turn_unb_scale[static_cast<size_t>(ct) * n_turn_stride + ti];
  const size_t dst = (static_cast<size_t>(ct) * t_num_nodes + turn_chance_nid) * n_turn_stride + ti;
  atomicAdd(&turn_cfv_all[dst], w * rv);
}

template <int N, int kSmem>
__global__ void d3_batch_fold_plo4_kernel(int num_fold, int num_nodes, int stride,
                                          const uint32_t* __restrict__ packed_all,
                                          const int32_t* __restrict__ active_n_per_batch,
                                          const int32_t* __restrict__ fold_ids,
                                          const float* __restrict__ fold_payoffs,
                                          const float* __restrict__ opp_all,
                                          float* __restrict__ cfv_all) {
  extern __shared__ float smem[];
  float* r0 = smem;
  float* r1 = smem + 1;
  float* r1_sub = smem + 1 + N;
  float* r2 = r1_sub + (kD3R1Groups * N);
  float* r3 = r2 + (N * (N - 1) / 2);

  const int b = blockIdx.x / num_fold;
  const int f = blockIdx.x % num_fold;
  const int32_t nid = fold_ids[f];
  const int tid = threadIdx.x, bdim = blockDim.x, lane = tid & 31;
  float* my_r1 = r1_sub + ((tid >> 7) & (kD3R1Groups - 1)) * N;

  const int active_n = active_n_per_batch ? active_n_per_batch[b] : stride;
  const uint32_t* __restrict__ packed = packed_all + static_cast<size_t>(b) * stride;
  const size_t node_off = (static_cast<size_t>(b) * num_nodes + nid) * stride;
  const float* __restrict__ opp = opp_all + node_off;
  float* __restrict__ cfv = cfv_all + node_off;

  for (int i = tid; i < kSmem; i += bdim) smem[i] = 0.0f;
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

  if (tid < N) {
    float sum = 0.0f;
    for (int k = 0; k < kD3R1Groups; ++k) sum += r1_sub[k * N + tid];
    r1[tid] = sum;
  }
  __syncthreads();

  const float pay = fold_payoffs[f];
  const float r0v = *r0;
  for (int s = tid; s < active_n; s += bdim) {
    const uint32_t p = packed[s];
    const int c0 = p & 0xFF, c1 = (p >> 8) & 0xFF, c2 = (p >> 16) & 0xFF, c3 = (p >> 24) & 0xFF;
    const float s1 = r1[c0] + r1[c1] + r1[c2] + r1[c3];
    const float s2 = r2[d_colex2(c0, c1)] + r2[d_colex2(c0, c2)] + r2[d_colex2(c0, c3)] +
                     r2[d_colex2(c1, c2)] + r2[d_colex2(c1, c3)] + r2[d_colex2(c2, c3)];
    const float s3 = r3[d_colex3(c0, c1, c2)] + r3[d_colex3(c0, c1, c3)] +
                     r3[d_colex3(c0, c2, c3)] + r3[d_colex3(c1, c2, c3)];
    cfv[s] = pay * (r0v - s1 + s2 - s3 + opp[s]);
  }
}

__global__ void d3_batch_riv_showdown_plo4_kernel(
    int num_sd, int r_num_nodes, int r_stride,
    const uint32_t* __restrict__ packed_chunk,
    const int32_t* __restrict__ ro_all,
    const int32_t* __restrict__ ro_starts_chunk,
    const int32_t* __restrict__ num_ranks_chunk,
    const int32_t* __restrict__ sd_ids,
    const float* __restrict__ sd_hn,
    const float* __restrict__ sd_ht,
    const float* __restrict__ opp_chunk,
    float* __restrict__ cfv_chunk) {
  extern __shared__ float smem[];
  float* r0 = smem;
  float* r1 = smem + 1;
  float* r1_sub = smem + 48;
  float* r2 = r1_sub + (kD3R1Groups * 47);
  float* r3 = r2 + 1081;

  const int b = blockIdx.x / num_sd;
  const int sd = blockIdx.x % num_sd;
  const int32_t nid = sd_ids[sd];
  const int tid = threadIdx.x, bdim = blockDim.x, lane = tid & 31;
  float* my_r1 = r1_sub + ((tid >> 7) & (kD3R1Groups - 1)) * 47;

  const uint32_t* __restrict__ packed = packed_chunk + static_cast<size_t>(b) * r_stride;
  const int32_t* __restrict__ ro = ro_all + ro_starts_chunk[b];
  const int num_ranks = num_ranks_chunk[b];
  const int active_n = ro[num_ranks];

  const size_t node_off = (static_cast<size_t>(b) * r_num_nodes + nid) * r_stride;
  const float* __restrict__ opp = opp_chunk + node_off;
  float* __restrict__ cfv = cfv_chunk + node_off;

  for (int i = tid; i < kD3RivSmem; i += bdim) smem[i] = 0.0f;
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

    if (tid < 47) {
      float sum = 0.0f;
      for (int k = 0; k < kD3R1Groups; ++k) sum += r1_sub[k * 47 + tid];
      r1[tid] = sum;
    }
    __syncthreads();

    for (int s = beg + tid; s < end; s += bdim) cfv[s] += query(packed[s]) + opp[s];
    __syncthreads();
  }

  const float c_disj = sd_hn[sd];
  const float c_ev = sd_ht[sd];
  for (int s = tid; s < active_n; s += bdim) {
    const float d_all = query(packed[s]) + opp[s];
    const float wl = cfv[s] - d_all;
    cfv[s] = c_disj * d_all + c_ev * wl;
  }
}

struct StratRiverPick4 {
  int tloc = 0;
  Card card = 0;
  float weight = 0.0f;
};

std::vector<StratRiverPick4> select_stratified_rivers4(
    const std::array<Card, 4>& tboard, const std::array<Card, kTurnRemaining>& tloc_to_card,
    int target_r) {
  int suit_cnt[4] = {0, 0, 0, 0};
  int rank_cnt[13] = {0};
  for (Card c : tboard) {
    suit_cnt[card_suit(c)]++;
    rank_cnt[card_rank(c)]++;
  }
  std::vector<int> buckets[4];
  for (int tl = 0; tl < kTurnRemaining; ++tl) {
    Card c = tloc_to_card[tl];
    int r = card_rank(c), s = card_suit(c);
    if (suit_cnt[s] >= 2) buckets[0].push_back(tl);
    else if (rank_cnt[r] >= 1) buckets[1].push_back(tl);
    else {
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
    int best = -1; double worst_r = 1e9;
    for (int b = 0; b < 4; ++b) if (picks[b] > 1 && rem[b] < worst_r) { worst_r = rem[b]; best = b; }
    if (best < 0) break;
    --picks[best]; --assigned;
  }
  while (assigned < target_r) {
    int best = -1; double best_r = -1e9;
    for (int b = 0; b < 4; ++b) {
      if (picks[b] < static_cast<int>(buckets[b].size()) && rem[b] > best_r) {
        best_r = rem[b]; best = b;
      }
    }
    if (best < 0) break;
    ++picks[best]; rem[best] -= 1.0; ++assigned;
  }

  std::vector<StratRiverPick4> out;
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

struct RivSubD3 {
  int32_t turn_chance_nid = -1;
  float cum_invested = 0.0f;
  GameTree riv_tree;
  __nv_bfloat16 *d_reg = nullptr, *d_lir = nullptr;
  int32_t *d_ch = nullptr, *d_sdids = nullptr, *d_fids = nullptr;
  float *d_sdhn = nullptr, *d_sdht = nullptr, *d_fpay[2] = {nullptr, nullptr};

  void free_gpu() {
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(d_reg); f(d_lir); f(d_ch);
    f(d_sdids); f(d_sdhn); f(d_sdht);
    f(d_fids); f(d_fpay[0]); f(d_fpay[1]);
  }
};

struct TurnSubD3 {
  int32_t flop_chance_nid = -1;
  float flop_invested = 0.0f;
  GameTree turn_tree;
  __nv_bfloat16 *d_reg = nullptr, *d_lir = nullptr;
  int32_t *d_ch = nullptr, *d_fids = nullptr;
  float *d_fpay[2] = {nullptr, nullptr};
  std::vector<RivSubD3> riv_subs;

  void free_gpu() {
    for (auto& rs : riv_subs) rs.free_gpu();
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(d_reg); f(d_lir); f(d_ch); f(d_fids); f(d_fpay[0]); f(d_fpay[1]);
  }
};

}  // namespace

struct CudaPlo4Depth3FlopSolver::Impl {
  BetTreeConfig flop_cfg, turn_cfg, river_cfg;
  std::array<Card, 3> board{};
  GameTree flop_tree;
  std::vector<TurnSubD3> turn_groups;
  std::vector<int32_t> active_to_full;

  int n_flop = 0;
  int n_turn_stride = 0;
  int n_riv_stride = 0;
  int num_canon_turns = 49;
  int num_strat_riv = 4;
  int total_sr = 0;
  int iter = 0;
  bool freeze_flop = false;
  size_t total_vram = 0;

  uint32_t *d_f_packed = nullptr, *d_t_packed = nullptr, *d_sr_packed = nullptr;
  float *d_f_init[2] = {nullptr, nullptr};
  float *d_root_cfv[2] = {nullptr, nullptr};
  double root_cfv_wsum = 0.0;
  __nv_bfloat16 *d_f_reg = nullptr, *d_f_lir = nullptr, *d_f_cur = nullptr;
  float *d_f_cum = nullptr, *d_f_rh = nullptr, *d_f_ro = nullptr, *d_f_cfv = nullptr;
  int32_t *d_f_ch = nullptr, *d_f_fids = nullptr;
  float *d_f_fpay[2] = {nullptr, nullptr};

  int32_t *d_canon_t2f = nullptr, *d_full_to_canon = nullptr, *d_full_scat = nullptr;
  int32_t *d_t_an = nullptr;
  float* d_t_unb_scale = nullptr;

  int32_t *d_sr_s2t = nullptr, *d_sr_ro = nullptr, *d_sr_ro_starts = nullptr;
  int32_t *d_sr_nr = nullptr, *d_sr_an = nullptr;
  float* d_sr_weights = nullptr;

  int max_t_nodes = 0, max_t_edges = 0;
  int max_r_nodes = 0, max_r_edges = 0;
  int r_chunk_cap = 32;
  __nv_bfloat16 *d_t_cur = nullptr, *d_r_cur = nullptr;
  float *d_t_rh = nullptr, *d_t_ro = nullptr, *d_t_cfv = nullptr;
  float *d_r_rh = nullptr, *d_r_ro = nullptr, *d_r_cfv = nullptr;

  template <typename T>
  void alloc(T*& p, size_t cnt, const char* name) {
    size_t bytes = cnt * sizeof(T);
    cuda_check(cudaMalloc(&p, bytes), name);
    total_vram += bytes;
  }

  ~Impl() {
    for (auto& tg : turn_groups) tg.free_gpu();
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(d_f_packed); f(d_t_packed); f(d_sr_packed);
    f(d_f_init[0]); f(d_f_init[1]); f(d_root_cfv[0]); f(d_root_cfv[1]);
    f(d_f_reg); f(d_f_lir); f(d_f_cur); f(d_f_cum);
    f(d_f_rh); f(d_f_ro); f(d_f_cfv); f(d_f_ch);
    f(d_f_fids); f(d_f_fpay[0]); f(d_f_fpay[1]);
    f(d_canon_t2f); f(d_full_to_canon); f(d_full_scat); f(d_t_an); f(d_t_unb_scale);
    f(d_sr_s2t); f(d_sr_ro); f(d_sr_ro_starts); f(d_sr_nr); f(d_sr_an); f(d_sr_weights);
    f(d_t_cur); f(d_r_cur);
    f(d_t_rh); f(d_t_ro); f(d_t_cfv);
    f(d_r_rh); f(d_r_ro); f(d_r_cfv);
  }
};

CudaPlo4Depth3FlopSolver::CudaPlo4Depth3FlopSolver(
    const BetTreeConfig& flop_cfg, const BetTreeConfig& turn_cfg, const BetTreeConfig& river_cfg,
    const std::array<Card, 3>& flop_board,
    std::span<const float> oop_flop_full, std::span<const float> ip_flop_full,
    int max_total_rivers)
    : impl_(std::make_unique<Impl>()) {
  auto& im = *impl_;
  im.flop_cfg = flop_cfg;
  im.turn_cfg = turn_cfg;
  im.river_cfg = river_cfg;
  im.board = flop_board;
  im.flop_tree = GameTree::build_river(flop_cfg);

  std::array<int8_t, kDeckSize> card_to_floc{};
  card_to_floc.fill(-1);
  std::array<Card, kFlopRemaining> floc_to_card{};
  CardMask fmask = card_bit(flop_board[0]) | card_bit(flop_board[1]) | card_bit(flop_board[2]);
  int loc = 0;
  for (Card c = 0; c < kDeckSize; ++c) {
    if (!(fmask & card_bit(c))) {
      card_to_floc[c] = static_cast<int8_t>(loc);
      floc_to_card[loc++] = c;
    }
  }

  std::vector<int32_t> full_to_act(kNumPlo4FlopCombos, -1);
  std::vector<uint32_t> act_flop_packed;
  std::vector<float> act_oop, act_ip;
  int32_t fidx = 0;
  for (int c3 = 3; c3 < kFlopRemaining; ++c3)
    for (int c2 = 2; c2 < c3; ++c2)
      for (int c1 = 1; c1 < c2; ++c1)
        for (int c0 = 0; c0 < c1; ++c0) {
          if (oop_flop_full[fidx] > 0.0f || ip_flop_full[fidx] > 0.0f) {
            full_to_act[fidx] = static_cast<int32_t>(act_flop_packed.size());
            im.active_to_full.push_back(fidx);
            act_flop_packed.push_back(static_cast<uint32_t>(c0) | (static_cast<uint32_t>(c1) << 8) |
                                      (static_cast<uint32_t>(c2) << 16) | (static_cast<uint32_t>(c3) << 24));
            act_oop.push_back(oop_flop_full[fidx]);
            act_ip.push_back(ip_flop_full[fidx]);
          }
          ++fidx;
        }
  im.n_flop = static_cast<int>(act_flop_packed.size());

  const BoardSymmetry sym = BoardSymmetry::from_board(flop_board);
  const bool use_iso = flop_ranges_sym4(floc_to_card, card_to_floc, act_flop_packed, full_to_act,
                                        sym, act_oop, act_ip);

  std::vector<int32_t> canon_floc_turn;
  std::array<int32_t, kFlopRemaining> full_to_canon{};
  std::array<SuitPerm, kFlopRemaining> full_to_inv_perm{};
  if (use_iso) {
    auto crun = build_canonical_runouts(flop_board);
    im.num_canon_turns = static_cast<int>(crun.canonical_cards.size());
    canon_floc_turn.resize(im.num_canon_turns);
    for (int ct = 0; ct < im.num_canon_turns; ++ct)
      canon_floc_turn[ct] = card_to_floc[crun.canonical_cards[ct]];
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

  // Adaptive stratified rivers per canonical turn: 4 on rainbow (49 turns -> 196 rivers),
  // 6 on two-tone (~25-36 turns -> ~150-200 rivers), 8 on monotone (~17 turns -> 136 rivers).
  im.num_strat_riv = std::clamp(max_total_rivers / std::max(1, im.num_canon_turns), 2, 8);
  im.total_sr = im.num_canon_turns * im.num_strat_riv;

  struct TurnL {
    std::vector<uint32_t> packed;
    std::vector<int32_t> t2f;
    std::vector<float> unb_scale;
  };
  struct RivL {
    std::vector<uint32_t> sorted_packed;
    std::vector<int32_t> s2t;
    std::vector<int32_t> ro;
    int num_ranks = 0;
    float weight = 0.0f;
  };
  std::vector<TurnL> tlayouts(im.num_canon_turns);
  std::vector<RivL> rlayouts(im.total_sr);
  int max_tn = 0, max_rn = 0;

  for (int ct = 0; ct < im.num_canon_turns; ++ct) {
    const int t_floc = canon_floc_turn[ct];
    std::array<Card, 4> tboard = {flop_board[0], flop_board[1], flop_board[2], floc_to_card[t_floc]};
    std::array<Card, kTurnRemaining> tloc_to_card{};
    int tl = 0;
    for (int fl = 0; fl < kFlopRemaining; ++fl) if (fl != t_floc) tloc_to_card[tl++] = floc_to_card[fl];

    auto map_fl = [&](int fl) { return (fl < t_floc) ? fl : (fl - 1); };
    auto& TL = tlayouts[ct];
    TL.packed.reserve(im.n_flop);
    TL.t2f.reserve(im.n_flop);
    for (int i = 0; i < im.n_flop; ++i) {
      uint32_t p = act_flop_packed[i];
      int f0 = p & 0xFF, f1 = (p >> 8) & 0xFF, f2 = (p >> 16) & 0xFF, f3 = (p >> 24) & 0xFF;
      if (f0 == t_floc || f1 == t_floc || f2 == t_floc || f3 == t_floc) continue;
      TL.packed.push_back(static_cast<uint32_t>(map_fl(f0)) | (static_cast<uint32_t>(map_fl(f1)) << 8) |
                          (static_cast<uint32_t>(map_fl(f2)) << 16) | (static_cast<uint32_t>(map_fl(f3)) << 24));
      TL.t2f.push_back(i);
    }
    const int tn = static_cast<int>(TL.packed.size());
    max_tn = std::max(max_tn, tn);
    std::vector<float> unb_w(tn, 0.0f);

    auto picks = select_stratified_rivers4(tboard, tloc_to_card, im.num_strat_riv);
    for (int sr = 0; sr < im.num_strat_riv; ++sr) {
      const auto& pk = picks[static_cast<size_t>(sr)];
      auto& RL = rlayouts[ct * im.num_strat_riv + sr];
      RL.weight = pk.weight;
      std::array<Card, 5> rboard = {tboard[0], tboard[1], tboard[2], tboard[3], pk.card};
      auto rtbl = RiverBoardTable::build(rboard);

      auto map_tl = [&](int x) { return (x < pk.tloc) ? x : (x - 1); };
      std::vector<uint32_t> raw_sc, raw_pk;
      std::vector<int32_t> raw_ti;
      raw_sc.reserve(tn); raw_pk.reserve(tn); raw_ti.reserve(tn);
      for (int i = 0; i < tn; ++i) {
        uint32_t p = TL.packed[i];
        int t0 = p & 0xFF, t1 = (p >> 8) & 0xFF, t2 = (p >> 16) & 0xFF, t3 = (p >> 24) & 0xFF;
        if (t0 == pk.tloc || t1 == pk.tloc || t2 == pk.tloc || t3 == pk.tloc) continue;
        unb_w[i] += pk.weight;
        int r0 = map_tl(t0), r1 = map_tl(t1), r2 = map_tl(t2), r3 = map_tl(t3);
        uint32_t sc = std::max({rtbl.plo_pair_score[colex2(r0, r1)], rtbl.plo_pair_score[colex2(r0, r2)],
                                rtbl.plo_pair_score[colex2(r0, r3)], rtbl.plo_pair_score[colex2(r1, r2)],
                                rtbl.plo_pair_score[colex2(r1, r3)], rtbl.plo_pair_score[colex2(r2, r3)]});
        raw_sc.push_back(sc);
        raw_pk.push_back(static_cast<uint32_t>(r0) | (static_cast<uint32_t>(r1) << 8) |
                         (static_cast<uint32_t>(r2) << 16) | (static_cast<uint32_t>(r3) << 24));
        raw_ti.push_back(i);
      }

      std::vector<uint32_t> uniq = raw_sc;
      std::sort(uniq.begin(), uniq.end());
      uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());

      const int rn = static_cast<int>(raw_sc.size());
      max_rn = std::max(max_rn, rn);
      RL.num_ranks = static_cast<int>(uniq.size());
      RL.ro.assign(RL.num_ranks + 1, 0);
      std::vector<uint16_t> dr(rn);
      for (int i = 0; i < rn; ++i) {
        uint16_t r = static_cast<uint16_t>(
            std::lower_bound(uniq.begin(), uniq.end(), raw_sc[i]) - uniq.begin());
        dr[i] = r;
        ++RL.ro[r + 1];
      }
      for (int r = 0; r < RL.num_ranks; ++r) RL.ro[r + 1] += RL.ro[r];
      std::vector<int32_t> wp = RL.ro;
      RL.sorted_packed.resize(rn);
      RL.s2t.resize(rn);
      for (int i = 0; i < rn; ++i) {
        int32_t dst = wp[dr[i]]++;
        RL.sorted_packed[dst] = raw_pk[i];
        RL.s2t[dst] = raw_ti[i];
      }
    }

    TL.unb_scale.resize(tn);
    for (int i = 0; i < tn; ++i) {
      TL.unb_scale[i] = (unb_w[i] > 1e-6f) ? ((44.0f / 40.0f) / unb_w[i]) : 0.0f;
    }
  }
  im.n_turn_stride = max_tn;
  im.n_riv_stride = max_rn;

  std::vector<int32_t> h_full_scat(static_cast<size_t>(kFlopRemaining) * im.n_turn_stride, -1);
  for (int t_full = 0; t_full < kFlopRemaining; ++t_full) {
    int ct = full_to_canon[t_full];
    const auto& inv_p = full_to_inv_perm[t_full];
    std::array<int8_t, kFlopRemaining> lp{};
    for (int lc = 0; lc < kFlopRemaining; ++lc)
      lp[lc] = card_to_floc[permute_card(floc_to_card[lc], inv_p)];
    const auto& base_t2f = tlayouts[ct].t2f;
    int32_t* dst = h_full_scat.data() + static_cast<size_t>(t_full) * im.n_turn_stride;
    if (inv_p == SuitPerm{0, 1, 2, 3}) {
      std::copy(base_t2f.begin(), base_t2f.end(), dst);
    } else {
      for (size_t s = 0; s < base_t2f.size(); ++s) {
        dst[s] = full_to_act[static_cast<size_t>(permute_flop_combo4(act_flop_packed[base_t2f[s]], lp))];
      }
    }
  }

  std::vector<uint32_t> h_tp(static_cast<size_t>(im.num_canon_turns) * im.n_turn_stride, 0);
  std::vector<int32_t> h_ct2f(static_cast<size_t>(im.num_canon_turns) * im.n_turn_stride, -1);
  std::vector<float> h_unb(static_cast<size_t>(im.num_canon_turns) * im.n_turn_stride, 0.0f);
  std::vector<int32_t> h_tan(im.num_canon_turns);
  for (int ct = 0; ct < im.num_canon_turns; ++ct) {
    const auto& TL = tlayouts[ct];
    std::copy(TL.packed.begin(), TL.packed.end(), h_tp.begin() + static_cast<size_t>(ct) * im.n_turn_stride);
    std::copy(TL.t2f.begin(), TL.t2f.end(), h_ct2f.begin() + static_cast<size_t>(ct) * im.n_turn_stride);
    std::copy(TL.unb_scale.begin(), TL.unb_scale.end(), h_unb.begin() + static_cast<size_t>(ct) * im.n_turn_stride);
    h_tan[ct] = static_cast<int32_t>(TL.packed.size());
  }

  std::vector<uint32_t> h_srp(static_cast<size_t>(im.total_sr) * im.n_riv_stride, 0);
  std::vector<int32_t> h_srs(static_cast<size_t>(im.total_sr) * im.n_riv_stride, -1);
  std::vector<int32_t> h_sr_ro, h_sr_rs(im.total_sr), h_sr_nr(im.total_sr), h_sr_an(im.total_sr);
  std::vector<float> h_sr_w(im.total_sr);
  for (int id = 0; id < im.total_sr; ++id) {
    const auto& RL = rlayouts[id];
    std::copy(RL.sorted_packed.begin(), RL.sorted_packed.end(), h_srp.begin() + static_cast<size_t>(id) * im.n_riv_stride);
    std::copy(RL.s2t.begin(), RL.s2t.end(), h_srs.begin() + static_cast<size_t>(id) * im.n_riv_stride);
    h_sr_rs[id] = static_cast<int32_t>(h_sr_ro.size());
    h_sr_nr[id] = RL.num_ranks;
    h_sr_an[id] = static_cast<int32_t>(RL.sorted_packed.size());
    h_sr_w[id] = RL.weight;
    h_sr_ro.insert(h_sr_ro.end(), RL.ro.begin(), RL.ro.end());
  }

  im.alloc(im.d_f_packed, im.n_flop, "d3_fp"); cudaMemcpy(im.d_f_packed, act_flop_packed.data(), im.n_flop * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_f_init[0], im.n_flop, "d3_i0"); cudaMemcpy(im.d_f_init[0], act_oop.data(), im.n_flop * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_f_init[1], im.n_flop, "d3_i1"); cudaMemcpy(im.d_f_init[1], act_ip.data(), im.n_flop * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_root_cfv[0], im.n_flop, "d3_rc0"); cudaMemset(im.d_root_cfv[0], 0, im.n_flop * 4);
  im.alloc(im.d_root_cfv[1], im.n_flop, "d3_rc1"); cudaMemset(im.d_root_cfv[1], 0, im.n_flop * 4);

  im.alloc(im.d_t_packed, h_tp.size(), "d3_tp"); cudaMemcpy(im.d_t_packed, h_tp.data(), h_tp.size() * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_canon_t2f, h_ct2f.size(), "d3_t2f"); cudaMemcpy(im.d_canon_t2f, h_ct2f.data(), h_ct2f.size() * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_full_to_canon, kFlopRemaining, "d3_f2c"); cudaMemcpy(im.d_full_to_canon, full_to_canon.data(), kFlopRemaining * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_full_scat, h_full_scat.size(), "d3_fscat"); cudaMemcpy(im.d_full_scat, h_full_scat.data(), h_full_scat.size() * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_t_an, im.num_canon_turns, "d3_tan"); cudaMemcpy(im.d_t_an, h_tan.data(), im.num_canon_turns * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_t_unb_scale, h_unb.size(), "d3_unb"); cudaMemcpy(im.d_t_unb_scale, h_unb.data(), h_unb.size() * 4, cudaMemcpyHostToDevice);

  im.alloc(im.d_sr_packed, h_srp.size(), "d3_srp"); cudaMemcpy(im.d_sr_packed, h_srp.data(), h_srp.size() * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_sr_s2t, h_srs.size(), "d3_srs"); cudaMemcpy(im.d_sr_s2t, h_srs.data(), h_srs.size() * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_sr_ro, h_sr_ro.size(), "d3_srro"); cudaMemcpy(im.d_sr_ro, h_sr_ro.data(), h_sr_ro.size() * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_sr_ro_starts, im.total_sr, "d3_srrs"); cudaMemcpy(im.d_sr_ro_starts, h_sr_rs.data(), im.total_sr * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_sr_nr, im.total_sr, "d3_srnr"); cudaMemcpy(im.d_sr_nr, h_sr_nr.data(), im.total_sr * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_sr_an, im.total_sr, "d3_sran"); cudaMemcpy(im.d_sr_an, h_sr_an.data(), im.total_sr * 4, cudaMemcpyHostToDevice);
  im.alloc(im.d_sr_weights, im.total_sr, "d3_srw"); cudaMemcpy(im.d_sr_weights, h_sr_w.data(), im.total_sr * 4, cudaMemcpyHostToDevice);

  size_t fe = static_cast<size_t>(im.flop_tree.total_action_edges) * im.n_flop;
  size_t fn = static_cast<size_t>(im.flop_tree.nodes.size()) * im.n_flop;
  im.alloc(im.d_f_reg, fe, "d3_freg"); cudaMemset(im.d_f_reg, 0, fe * 2);
  im.alloc(im.d_f_lir, fe, "d3_flir"); cudaMemset(im.d_f_lir, 0, fe * 2);
  im.alloc(im.d_f_cur, fe, "d3_fcur");
  im.alloc(im.d_f_cum, fe, "d3_fcum"); cudaMemset(im.d_f_cum, 0, fe * 4);
  im.alloc(im.d_f_rh, fn, "d3_frh");
  im.alloc(im.d_f_ro, fn, "d3_fro");
  im.alloc(im.d_f_cfv, fn, "d3_fcfv");

  auto upload_ch = [&](const GameTree& tr, int32_t*& d_ch) {
    if (tr.total_action_edges == 0) return;
    std::vector<int32_t> ch(tr.total_action_edges);
    for (size_t aid = 0; aid < tr.action_nodes.size(); ++aid) {
      const TreeNode& node = tr.nodes[tr.action_nodes[aid]];
      for (int a = 0; a < node.num_actions; ++a)
        ch[tr.node_edge_offset[aid] + a] = tr.actions[node.action_offset + a].child;
    }
    im.alloc(d_ch, ch.size(), "d3_ch");
    cudaMemcpy(d_ch, ch.data(), ch.size() * 4, cudaMemcpyHostToDevice);
  };
  upload_ch(im.flop_tree, im.d_f_ch);

  const float P0 = flop_cfg.initial_pot;
  int nff = static_cast<int>(im.flop_tree.fold_nodes.size());
  if (nff > 0) {
    im.alloc(im.d_f_fids, nff, "d3_ffids"); cudaMemcpy(im.d_f_fids, im.flop_tree.fold_nodes.data(), nff * 4, cudaMemcpyHostToDevice);
    for (int tr = 0; tr < 2; ++tr) {
      std::vector<float> pay(nff);
      for (int i = 0; i < nff; ++i) {
        const TreeNode& fn_n = im.flop_tree.nodes[im.flop_tree.fold_nodes[i]];
        pay[i] = (fn_n.player == tr) ? (P0 + fn_n.invested[1 - tr]) : (-fn_n.invested[tr]);
      }
      im.alloc(im.d_f_fpay[tr], nff, "d3_ffp"); cudaMemcpy(im.d_f_fpay[tr], pay.data(), nff * 4, cudaMemcpyHostToDevice);
    }
  }

  auto ip_was_last_aggressor = [](const GameTree& tr, int32_t sd_nid) -> bool {
    const TreeNode& sd = tr.nodes[static_cast<size_t>(sd_nid)];
    if (sd.parent < 0) return false;
    const TreeNode& par = tr.nodes[static_cast<size_t>(sd.parent)];
    // Showdown child of a Call by OOP (player 0) means IP (player 1) was the last aggressor.
    return (par.player == 0) && (std::abs(par.invested[0] - par.invested[1]) > 1e-4f);
  };

  // Build Turn + River betting subgames for every Flop chance node & Turn chance node!
  im.turn_groups.resize(im.flop_tree.showdown_nodes.size());
  for (size_t fi = 0; fi < im.flop_tree.showdown_nodes.size(); ++fi) {
    auto& tg = im.turn_groups[fi];
    tg.flop_chance_nid = im.flop_tree.showdown_nodes[fi];
    const TreeNode& fcn = im.flop_tree.nodes[tg.flop_chance_nid];
    tg.flop_invested = fcn.invested[0];

    BetTreeConfig tcfg = turn_cfg;
    tcfg.initial_pot = fcn.pot;
    tcfg.effective_stack = std::max(0.0f, flop_cfg.effective_stack - tg.flop_invested);
    if (tcfg.no_donk && ip_was_last_aggressor(im.flop_tree, tg.flop_chance_nid)) {
      tcfg.oop_bet_sizes.clear();
    }
    if (tcfg.effective_stack < 1e-3f) {
      tg.turn_tree.config = tcfg;
      TreeNode sd{}; sd.type = NodeType::Showdown; sd.pot = fcn.pot; sd.rake = fcn.rake; sd.showdown_id = 0;
      tg.turn_tree.nodes.push_back(sd);
      tg.turn_tree.showdown_nodes.push_back(0);
    } else {
      tg.turn_tree = GameTree::build_river(tcfg);
    }
    im.max_t_nodes = std::max<int>(im.max_t_nodes, static_cast<int>(tg.turn_tree.nodes.size()));
    im.max_t_edges = std::max<int>(im.max_t_edges, tg.turn_tree.total_action_edges);

    if (tg.turn_tree.total_action_edges > 0) {
      size_t te = static_cast<size_t>(im.num_canon_turns) * tg.turn_tree.total_action_edges * im.n_turn_stride;
      im.alloc(tg.d_reg, te, "d3_treg"); cudaMemset(tg.d_reg, 0, te * 2);
      im.alloc(tg.d_lir, te, "d3_tlir"); cudaMemset(tg.d_lir, 0, te * 2);
      upload_ch(tg.turn_tree, tg.d_ch);
    }

    int ntf = static_cast<int>(tg.turn_tree.fold_nodes.size());
    if (ntf > 0) {
      im.alloc(tg.d_fids, ntf, "d3_tfids"); cudaMemcpy(tg.d_fids, tg.turn_tree.fold_nodes.data(), ntf * 4, cudaMemcpyHostToDevice);
      for (int tr = 0; tr < 2; ++tr) {
        std::vector<float> pay(ntf);
        for (int i = 0; i < ntf; ++i) {
          const TreeNode& fn_n = tg.turn_tree.nodes[tg.turn_tree.fold_nodes[i]];
          pay[i] = (fn_n.player == tr) ? (P0 + tg.flop_invested + fn_n.invested[1 - tr])
                                       : (-(tg.flop_invested + fn_n.invested[tr]));
        }
        im.alloc(tg.d_fpay[tr], ntf, "d3_tfp"); cudaMemcpy(tg.d_fpay[tr], pay.data(), ntf * 4, cudaMemcpyHostToDevice);
      }
    }

    tg.riv_subs.resize(tg.turn_tree.showdown_nodes.size());
    for (size_t ti = 0; ti < tg.turn_tree.showdown_nodes.size(); ++ti) {
      auto& rs = tg.riv_subs[ti];
      rs.turn_chance_nid = tg.turn_tree.showdown_nodes[ti];
      const TreeNode& tcn = tg.turn_tree.nodes[rs.turn_chance_nid];
      rs.cum_invested = tg.flop_invested + tcn.invested[0];

      BetTreeConfig rcfg = river_cfg;
      rcfg.initial_pot = tcn.pot;
      rcfg.effective_stack = std::max(0.0f, flop_cfg.effective_stack - rs.cum_invested);
      if (rcfg.no_donk && ip_was_last_aggressor(tg.turn_tree, rs.turn_chance_nid)) {
        rcfg.oop_bet_sizes.clear();
      }
      if (rcfg.effective_stack < 1e-3f) {
        rs.riv_tree.config = rcfg;
        TreeNode sd{}; sd.type = NodeType::Showdown; sd.pot = tcn.pot; sd.rake = tcn.rake; sd.showdown_id = 0;
        rs.riv_tree.nodes.push_back(sd);
        rs.riv_tree.showdown_nodes.push_back(0);
      } else {
        rs.riv_tree = GameTree::build_river(rcfg);
      }
      im.max_r_nodes = std::max<int>(im.max_r_nodes, static_cast<int>(rs.riv_tree.nodes.size()));
      im.max_r_edges = std::max<int>(im.max_r_edges, rs.riv_tree.total_action_edges);

      if (rs.riv_tree.total_action_edges > 0) {
        size_t re = static_cast<size_t>(im.total_sr) * rs.riv_tree.total_action_edges * im.n_riv_stride;
        im.alloc(rs.d_reg, re, "d3_rreg"); cudaMemset(rs.d_reg, 0, re * 2);
        im.alloc(rs.d_lir, re, "d3_rlir"); cudaMemset(rs.d_lir, 0, re * 2);
        upload_ch(rs.riv_tree, rs.d_ch);
      }

      int nsd = static_cast<int>(rs.riv_tree.showdown_nodes.size());
      if (nsd > 0) {
        std::vector<float> hn(nsd), ht(nsd);
        for (int i = 0; i < nsd; ++i) {
          const TreeNode& sn = rs.riv_tree.nodes[rs.riv_tree.showdown_nodes[i]];
          hn[i] = 0.5f * (P0 - sn.rake);
          ht[i] = hn[i] + rs.cum_invested + sn.invested[0];
        }
        im.alloc(rs.d_sdids, nsd, "d3_rsd"); cudaMemcpy(rs.d_sdids, rs.riv_tree.showdown_nodes.data(), nsd * 4, cudaMemcpyHostToDevice);
        im.alloc(rs.d_sdhn, nsd, "d3_rhn"); cudaMemcpy(rs.d_sdhn, hn.data(), nsd * 4, cudaMemcpyHostToDevice);
        im.alloc(rs.d_sdht, nsd, "d3_rht"); cudaMemcpy(rs.d_sdht, ht.data(), nsd * 4, cudaMemcpyHostToDevice);
      }

      int nrf = static_cast<int>(rs.riv_tree.fold_nodes.size());
      if (nrf > 0) {
        im.alloc(rs.d_fids, nrf, "d3_rfids"); cudaMemcpy(rs.d_fids, rs.riv_tree.fold_nodes.data(), nrf * 4, cudaMemcpyHostToDevice);
        for (int tr = 0; tr < 2; ++tr) {
          std::vector<float> pay(nrf);
          for (int i = 0; i < nrf; ++i) {
            const TreeNode& fn_n = rs.riv_tree.nodes[rs.riv_tree.fold_nodes[i]];
            pay[i] = (fn_n.player == tr) ? (P0 + rs.cum_invested + fn_n.invested[1 - tr])
                                         : (-(rs.cum_invested + fn_n.invested[tr]));
          }
          im.alloc(rs.d_fpay[tr], nrf, "d3_rfp"); cudaMemcpy(rs.d_fpay[tr], pay.data(), nrf * 4, cudaMemcpyHostToDevice);
        }
      }
    }
  }

  if (im.max_t_edges > 0) {
    im.alloc(im.d_t_cur, static_cast<size_t>(im.num_canon_turns) * im.max_t_edges * im.n_turn_stride, "d3_tcur");
  }
  size_t tn_f = static_cast<size_t>(im.num_canon_turns) * im.max_t_nodes * im.n_turn_stride;
  im.alloc(im.d_t_rh, tn_f, "d3_trh");
  im.alloc(im.d_t_ro, tn_f, "d3_tro");
  im.alloc(im.d_t_cfv, tn_f, "d3_tcfv");

  // Chunked River scratch (32 rivers at a time -> ~220 MB total scratch VRAM!).
  im.r_chunk_cap = std::min(im.total_sr, 32);
  if (im.max_r_edges > 0) {
    im.alloc(im.d_r_cur, static_cast<size_t>(im.r_chunk_cap) * im.max_r_edges * im.n_riv_stride, "d3_rcur");
  }
  size_t rn_f = static_cast<size_t>(im.r_chunk_cap) * im.max_r_nodes * im.n_riv_stride;
  im.alloc(im.d_r_rh, rn_f, "d3_rrh");
  im.alloc(im.d_r_ro, rn_f, "d3_rro");
  im.alloc(im.d_r_cfv, rn_f, "d3_rcfv");

  cuda_check(cudaFuncSetAttribute(d3_batch_fold_plo4_kernel<49, kD3FlopSmem>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize, kD3FlopSmem * 4), "smem d3f");
  cuda_check(cudaFuncSetAttribute(d3_batch_fold_plo4_kernel<48, kD3TurnSmem>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize, kD3TurnSmem * 4), "smem d3t");
  cuda_check(cudaFuncSetAttribute(d3_batch_fold_plo4_kernel<47, kD3RivSmem>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize, kD3RivSmem * 4), "smem d3rf");
  cuda_check(cudaFuncSetAttribute(d3_batch_riv_showdown_plo4_kernel,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize, kD3RivSmem * 4), "smem d3rs");
}

CudaPlo4Depth3FlopSolver::~CudaPlo4Depth3FlopSolver() = default;

__global__ void d3_accum_root_cfv_kernel(int n, float disc, const float* __restrict__ src,
                                         float* __restrict__ dst) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  dst[i] = dst[i] * disc + src[i];
}

void CudaPlo4Depth3FlopSolver::step(int num_iterations) {
  auto& im = *impl_;
  const int nf = im.n_flop;
  const int nt = im.n_turn_stride;
  const int nr = im.n_riv_stride;
  const int T = im.num_canon_turns;
  const int grid_f = (nf + 255) / 256;
  const int grid_t = (nt + 255) / 256;
  const int grid_r = (nr + 255) / 256;
  const float turn_chance_scale = 1.0f / 41.0f;

  auto run_pass = [&](bool update_regrets, float w_t, float cfv_disc) {
    for (int tr = 0; tr < 2; ++tr) {
      cudaMemcpy(im.d_f_rh, im.d_f_init[tr], static_cast<size_t>(nf) * 4, cudaMemcpyDeviceToDevice);
      cudaMemcpy(im.d_f_ro, im.d_f_init[1 - tr], static_cast<size_t>(nf) * 4, cudaMemcpyDeviceToDevice);

      for (size_t aid = 0; aid < im.flop_tree.action_nodes.size(); ++aid) {
        int32_t nid = im.flop_tree.action_nodes[aid];
        const TreeNode& node = im.flop_tree.nodes[nid];
        int32_t off = im.flop_tree.node_edge_offset[aid];
        d3_forward_bf16_kernel<<<dim3(grid_f, 1), 256>>>(
            nf, node.num_actions, static_cast<int>(im.flop_tree.nodes.size()),
            im.flop_tree.total_action_edges, nid, off, (node.player == tr) ? 1 : 0, w_t,
            im.d_f_reg, im.d_f_lir, (update_regrets && !im.freeze_flop) ? im.d_f_cum : nullptr, im.d_f_cur,
            im.d_f_ch + off, im.d_f_rh, im.d_f_ro);
      }

      if (!im.flop_tree.fold_nodes.empty()) {
        int nff = static_cast<int>(im.flop_tree.fold_nodes.size());
        d3_batch_fold_plo4_kernel<49, kD3FlopSmem><<<nff, 1024, kD3FlopSmem * 4>>>(
            nff, static_cast<int>(im.flop_tree.nodes.size()), nf, im.d_f_packed, nullptr,
            im.d_f_fids, im.d_f_fpay[tr], im.d_f_ro, im.d_f_cfv);
      }

      for (const auto& tg : im.turn_groups) {
        const int t_nodes = static_cast<int>(tg.turn_tree.nodes.size());
        const int t_edges = tg.turn_tree.total_action_edges;
        const size_t c_off = static_cast<size_t>(tg.flop_chance_nid) * nf;

        d3_gather_f2t_kernel<<<dim3(grid_t, T), 256>>>(
            nt, t_nodes, im.d_canon_t2f, im.d_f_rh + c_off, im.d_f_ro + c_off, im.d_t_rh, im.d_t_ro);

        for (size_t aid = 0; aid < tg.turn_tree.action_nodes.size(); ++aid) {
          int32_t nid = tg.turn_tree.action_nodes[aid];
          const TreeNode& node = tg.turn_tree.nodes[nid];
          int32_t off = tg.turn_tree.node_edge_offset[aid];
          d3_forward_bf16_kernel<<<dim3(grid_t, T), 256>>>(
              nt, node.num_actions, t_nodes, t_edges, nid, off, (node.player == tr) ? 1 : 0, w_t,
              tg.d_reg, tg.d_lir, nullptr, im.d_t_cur, tg.d_ch + off, im.d_t_rh, im.d_t_ro);
        }

        cudaMemset(im.d_t_cfv, 0, static_cast<size_t>(T) * t_nodes * nt * 4);

        for (const auto& rs : tg.riv_subs) {
          const int r_nodes = static_cast<int>(rs.riv_tree.nodes.size());
          const int r_edges = rs.riv_tree.total_action_edges;

          for (int sr0 = 0; sr0 < im.total_sr; sr0 += im.r_chunk_cap) {
            const int cnt = std::min(im.r_chunk_cap, im.total_sr - sr0);
            const size_t reg_off = static_cast<size_t>(sr0) * r_edges * nr;

            d3_gather_t2r_kernel<<<dim3(grid_r, cnt), 256>>>(
                nr, r_nodes, t_nodes, nt, rs.turn_chance_nid, im.num_strat_riv, sr0,
                im.d_sr_s2t, im.d_t_rh, im.d_t_ro, im.d_r_rh, im.d_r_ro);

            for (size_t aid = 0; aid < rs.riv_tree.action_nodes.size(); ++aid) {
              int32_t nid = rs.riv_tree.action_nodes[aid];
              const TreeNode& node = rs.riv_tree.nodes[nid];
              int32_t off = rs.riv_tree.node_edge_offset[aid];
              d3_forward_bf16_kernel<<<dim3(grid_r, cnt), 256>>>(
                  nr, node.num_actions, r_nodes, r_edges, nid, off, (node.player == tr) ? 1 : 0, w_t,
                  rs.d_reg + reg_off, rs.d_lir + reg_off, nullptr, im.d_r_cur, rs.d_ch + off,
                  im.d_r_rh, im.d_r_ro);
            }

            int nsd = static_cast<int>(rs.riv_tree.showdown_nodes.size());
            if (nsd > 0) {
              d3_batch_riv_showdown_plo4_kernel<<<cnt * nsd, 1024, kD3RivSmem * 4>>>(
                  nsd, r_nodes, nr, im.d_sr_packed + static_cast<size_t>(sr0) * nr,
                  im.d_sr_ro, im.d_sr_ro_starts + sr0, im.d_sr_nr + sr0,
                  rs.d_sdids, rs.d_sdhn, rs.d_sdht, im.d_r_ro, im.d_r_cfv);
            }

            int nrf = static_cast<int>(rs.riv_tree.fold_nodes.size());
            if (nrf > 0) {
              d3_batch_fold_plo4_kernel<47, kD3RivSmem><<<cnt * nrf, 1024, kD3RivSmem * 4>>>(
                  nrf, r_nodes, nr, im.d_sr_packed + static_cast<size_t>(sr0) * nr,
                  im.d_sr_an + sr0, rs.d_fids, rs.d_fpay[tr], im.d_r_ro, im.d_r_cfv);
            }

            for (int aid = static_cast<int>(rs.riv_tree.action_nodes.size()) - 1; aid >= 0; --aid) {
              int32_t nid = rs.riv_tree.action_nodes[aid];
              const TreeNode& node = rs.riv_tree.nodes[nid];
              int32_t off = rs.riv_tree.node_edge_offset[aid];
              d3_backward_bf16_kernel<<<dim3(grid_r, cnt), 256>>>(
                  nr, node.num_actions, r_nodes, r_edges, nid, off, (node.player == tr) ? 1 : 0,
                  im.d_r_cur, update_regrets ? (rs.d_reg + reg_off) : nullptr,
                  rs.d_lir + reg_off, rs.d_ch + off, im.d_r_cfv);
            }

            d3_scatter_r2t_kernel<<<dim3(grid_r, cnt), 256>>>(
                nr, r_nodes, t_nodes, nt, rs.turn_chance_nid, im.num_strat_riv, sr0,
                im.d_sr_s2t, im.d_sr_weights, im.d_t_unb_scale, im.d_r_cfv, im.d_t_cfv);
          }
        }

        int ntf = static_cast<int>(tg.turn_tree.fold_nodes.size());
        if (ntf > 0) {
          d3_batch_fold_plo4_kernel<48, kD3TurnSmem><<<T * ntf, 1024, kD3TurnSmem * 4>>>(
              ntf, t_nodes, nt, im.d_t_packed, im.d_t_an, tg.d_fids, tg.d_fpay[tr],
              im.d_t_ro, im.d_t_cfv);
        }

        for (int aid = static_cast<int>(tg.turn_tree.action_nodes.size()) - 1; aid >= 0; --aid) {
          int32_t nid = tg.turn_tree.action_nodes[aid];
          const TreeNode& node = tg.turn_tree.nodes[nid];
          int32_t off = tg.turn_tree.node_edge_offset[aid];
          d3_backward_bf16_kernel<<<dim3(grid_t, T), 256>>>(
              nt, node.num_actions, t_nodes, t_edges, nid, off, (node.player == tr) ? 1 : 0,
              im.d_t_cur, update_regrets ? tg.d_reg : nullptr, tg.d_lir, tg.d_ch + off, im.d_t_cfv);
        }

        cudaMemset(im.d_f_cfv + c_off, 0, static_cast<size_t>(nf) * 4);
        d3_scatter_t2f_kernel<<<dim3(grid_t, kFlopRemaining), 256>>>(
            nt, t_nodes, turn_chance_scale, im.d_full_to_canon, im.d_full_scat,
            im.d_t_cfv, im.d_f_cfv + c_off);
      }

      for (int aid = static_cast<int>(im.flop_tree.action_nodes.size()) - 1; aid >= 0; --aid) {
        int32_t nid = im.flop_tree.action_nodes[aid];
        const TreeNode& node = im.flop_tree.nodes[nid];
        int32_t off = im.flop_tree.node_edge_offset[aid];
        d3_backward_bf16_kernel<<<dim3(grid_f, 1), 256>>>(
            nf, node.num_actions, static_cast<int>(im.flop_tree.nodes.size()),
            im.flop_tree.total_action_edges, nid, off, (node.player == tr) ? 1 : 0,
            im.d_f_cur, (update_regrets && !im.freeze_flop) ? im.d_f_reg : nullptr, im.d_f_lir, im.d_f_ch + off, im.d_f_cfv);
      }
      if (!update_regrets) {
        d3_accum_root_cfv_kernel<<<grid_f, 256>>>(nf, cfv_disc, im.d_f_cfv, im.d_root_cfv[tr]);
      }
    }
  };

  if (num_iterations < 0) {
    // Sentinel used by eval_frozen_root_cfvs() to run one read-only frozen-profile evaluation pass.
    const float t_f = static_cast<float>(std::max(1, im.iter));
    const float r_disc = t_f / (t_f + 1.0f);
    const float cfv_disc = r_disc * r_disc;
    im.root_cfv_wsum = im.root_cfv_wsum * static_cast<double>(cfv_disc) + 1.0;
    run_pass(false, 0.0f, cfv_disc);
    return;
  }

  for (int it = 0; it < num_iterations; ++it) {
    ++im.iter;
    const float t_f = static_cast<float>(im.iter);
    run_pass(true, t_f * t_f, 1.0f);
  }
}

void CudaPlo4Depth3FlopSolver::eval_frozen_root_cfvs() { step(-1); }

void CudaPlo4Depth3FlopSolver::sync() { cuda_check(cudaDeviceSynchronize(), "d3 sync"); }

void CudaPlo4Depth3FlopSolver::set_root_ranges(std::span<const float> oop_flop_full,
                                               std::span<const float> ip_flop_full) {
  auto& im = *impl_;
  std::vector<float> act_oop(im.n_flop), act_ip(im.n_flop);
  for (int i = 0; i < im.n_flop; ++i) {
    int32_t full_idx = im.active_to_full[i];
    act_oop[i] = oop_flop_full[full_idx];
    act_ip[i] = ip_flop_full[full_idx];
  }
  cudaMemcpy(im.d_f_init[0], act_oop.data(), static_cast<size_t>(im.n_flop) * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(im.d_f_init[1], act_ip.data(), static_cast<size_t>(im.n_flop) * 4, cudaMemcpyHostToDevice);
  reset_root_cfv_avg();
}

void CudaPlo4Depth3FlopSolver::reset_root_cfv_avg() {
  auto& im = *impl_;
  cudaMemset(im.d_root_cfv[0], 0, static_cast<size_t>(im.n_flop) * 4);
  cudaMemset(im.d_root_cfv[1], 0, static_cast<size_t>(im.n_flop) * 4);
  im.root_cfv_wsum = 0.0;
}

void CudaPlo4Depth3FlopSolver::get_last_root_cfvs(std::vector<float>& out_oop_full,
                                                  std::vector<float>& out_ip_full) const {
  const auto& im = *impl_;
  cuda_check(cudaDeviceSynchronize(), "d3 sync rcfv");
  std::vector<float> r0(im.n_flop), r1(im.n_flop);
  cudaMemcpy(r0.data(), im.d_root_cfv[0], static_cast<size_t>(im.n_flop) * 4, cudaMemcpyDeviceToHost);
  cudaMemcpy(r1.data(), im.d_root_cfv[1], static_cast<size_t>(im.n_flop) * 4, cudaMemcpyDeviceToHost);
  const float inv_w = (im.root_cfv_wsum > 1e-12) ? static_cast<float>(1.0 / im.root_cfv_wsum) : 1.0f;
  out_oop_full.assign(kNumPlo4FlopCombos, 0.0f);
  out_ip_full.assign(kNumPlo4FlopCombos, 0.0f);
  for (int i = 0; i < im.n_flop; ++i) {
    int32_t full_idx = im.active_to_full[i];
    out_oop_full[full_idx] = r0[i] * inv_w;
    out_ip_full[full_idx] = r1[i] * inv_w;
  }
}

namespace {

__global__ void d3_max_bf16_kernel(const __nv_bfloat16* __restrict__ src, size_t n,
                                   uint32_t* __restrict__ out_max_bits) {
  float local_max = 0.0f;
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (; idx < n; idx += stride) {
    float v = __bfloat162float(src[idx]);
    if (v > local_max) local_max = v;
  }
  for (int off = 16; off > 0; off >>= 1) {
    float other = __shfl_down_sync(0xFFFFFFFFu, local_max, off);
    if (other > local_max) local_max = other;
  }
  if ((threadIdx.x & 31) == 0 && local_max > 0.0f) {
    atomicMax(out_max_bits, __float_as_uint(local_max));
  }
}

__global__ void d3_pack_u8_sqrt_kernel(const __nv_bfloat16* __restrict__ src, size_t n,
                                       float inv_max, uint8_t* __restrict__ dst) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (; idx < n; idx += stride) {
    float v = __bfloat162float(src[idx]);
    float norm = (v > 0.0f) ? (v * inv_max) : 0.0f;
    if (norm > 1.0f) norm = 1.0f;
    int q = static_cast<int>(255.0f * sqrtf(norm) + 0.5f);
    if (q > 255) q = 255;
    dst[idx] = static_cast<uint8_t>(q);
  }
}

__global__ void d3_unpack_u8_sqrt_kernel(const uint8_t* __restrict__ src, size_t n,
                                         float max_val, __nv_bfloat16* __restrict__ dst) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  constexpr float kInv255 = 1.0f / 255.0f;
  for (; idx < n; idx += stride) {
    float t = static_cast<float>(src[idx]) * kInv255;
    dst[idx] = __float2bfloat16(max_val * t * t);
  }
}

}  // namespace

void CudaPlo4Depth3FlopSolver::save_ram_checkpoint(RamCheckpoint& out) const {
  const auto& im = *impl_;
  cuda_check(cudaDeviceSynchronize(), "d3 save_ram sync");
  out.iter = im.iter;

  size_t fe = static_cast<size_t>(im.flop_tree.total_action_edges) * im.n_flop;
  out.f_reg.resize(fe);
  if (fe > 0 && im.d_f_reg) {
    cudaMemcpy(out.f_reg.data(), im.d_f_reg, fe * 2, cudaMemcpyDeviceToHost);
  }

  out.t_regs.resize(im.turn_groups.size());
  size_t total_rs = 0;
  size_t max_re = 0;
  for (size_t gi = 0; gi < im.turn_groups.size(); ++gi) {
    const auto& tg = im.turn_groups[gi];
    size_t te = static_cast<size_t>(im.num_canon_turns) * tg.turn_tree.total_action_edges * im.n_turn_stride;
    out.t_regs[gi].resize(te);
    if (te > 0 && tg.d_reg) {
      cudaMemcpy(out.t_regs[gi].data(), tg.d_reg, te * 2, cudaMemcpyDeviceToHost);
    }
    for (const auto& rs : tg.riv_subs) {
      ++total_rs;
      size_t re = static_cast<size_t>(im.total_sr) * rs.riv_tree.total_action_edges * im.n_riv_stride;
      if (re > max_re) max_re = re;
    }
  }

  out.r_scales.assign(total_rs, 0.0f);
  out.r_regs_u8.resize(total_rs);
  if (max_re == 0) return;

  uint8_t* d_u8 = nullptr;
  uint32_t* d_max_bits = nullptr;
  cuda_check(cudaMalloc(&d_u8, max_re), "d3_save_u8");
  cuda_check(cudaMalloc(&d_max_bits, 4), "d3_save_max");

  size_t idx = 0;
  for (const auto& tg : im.turn_groups) {
    for (const auto& rs : tg.riv_subs) {
      size_t re = static_cast<size_t>(im.total_sr) * rs.riv_tree.total_action_edges * im.n_riv_stride;
      if (re > 0 && rs.d_reg) {
        cudaMemset(d_max_bits, 0, 4);
        int blocks = static_cast<int>(std::min<size_t>((re + 255) / 256, 4096));
        d3_max_bf16_kernel<<<blocks, 256>>>(rs.d_reg, re, d_max_bits);
        uint32_t h_max_bits = 0;
        cudaMemcpy(&h_max_bits, d_max_bits, 4, cudaMemcpyDeviceToHost);
        float max_v = 0.0f;
        std::memcpy(&max_v, &h_max_bits, 4);
        out.r_scales[idx] = max_v;
        if (max_v > 0.0f) {
          d3_pack_u8_sqrt_kernel<<<blocks, 256>>>(rs.d_reg, re, 1.0f / max_v, d_u8);
          out.r_regs_u8[idx].resize(re);
          cudaMemcpy(out.r_regs_u8[idx].data(), d_u8, re, cudaMemcpyDeviceToHost);
        } else {
          out.r_regs_u8[idx].clear();
        }
      } else {
        out.r_scales[idx] = 0.0f;
        out.r_regs_u8[idx].clear();
      }
      ++idx;
    }
  }
  cudaFree(d_max_bits);
  cudaFree(d_u8);
}

bool CudaPlo4Depth3FlopSolver::load_ram_checkpoint(const RamCheckpoint& in) {
  auto& im = *impl_;
  size_t fe = static_cast<size_t>(im.flop_tree.total_action_edges) * im.n_flop;
  if (in.f_reg.size() != fe || in.t_regs.size() != im.turn_groups.size()) return false;

  size_t total_rs = 0;
  size_t max_re = 0;
  for (size_t gi = 0; gi < im.turn_groups.size(); ++gi) {
    const auto& tg = im.turn_groups[gi];
    size_t te = static_cast<size_t>(im.num_canon_turns) * tg.turn_tree.total_action_edges * im.n_turn_stride;
    if (in.t_regs[gi].size() != te) return false;
    for (const auto& rs : tg.riv_subs) {
      ++total_rs;
      size_t re = static_cast<size_t>(im.total_sr) * rs.riv_tree.total_action_edges * im.n_riv_stride;
      if (re > max_re) max_re = re;
    }
  }
  if (in.r_scales.size() != total_rs || in.r_regs_u8.size() != total_rs) return false;

  im.iter = in.iter;
  if (fe > 0 && im.d_f_reg) {
    cudaMemcpy(im.d_f_reg, in.f_reg.data(), fe * 2, cudaMemcpyHostToDevice);
    cudaMemset(im.d_f_lir, 0, fe * 2);
  }
  for (size_t gi = 0; gi < im.turn_groups.size(); ++gi) {
    const auto& tg = im.turn_groups[gi];
    size_t te = in.t_regs[gi].size();
    if (te > 0 && tg.d_reg) {
      cudaMemcpy(tg.d_reg, in.t_regs[gi].data(), te * 2, cudaMemcpyHostToDevice);
      cudaMemset(tg.d_lir, 0, te * 2);
    }
  }

  if (max_re > 0) {
    uint8_t* d_u8 = nullptr;
    cuda_check(cudaMalloc(&d_u8, max_re), "d3_load_u8");
    size_t idx = 0;
    for (const auto& tg : im.turn_groups) {
      for (const auto& rs : tg.riv_subs) {
        size_t re = static_cast<size_t>(im.total_sr) * rs.riv_tree.total_action_edges * im.n_riv_stride;
        if (re > 0 && rs.d_reg) {
          float max_v = in.r_scales[idx];
          if (max_v > 0.0f && in.r_regs_u8[idx].size() == re) {
            cudaMemcpy(d_u8, in.r_regs_u8[idx].data(), re, cudaMemcpyHostToDevice);
            int blocks = static_cast<int>(std::min<size_t>((re + 255) / 256, 4096));
            d3_unpack_u8_sqrt_kernel<<<blocks, 256>>>(d_u8, re, max_v, rs.d_reg);
          } else {
            cudaMemset(rs.d_reg, 0, re * 2);
          }
          cudaMemset(rs.d_lir, 0, re * 2);
        }
        ++idx;
      }
    }
    cuda_check(cudaDeviceSynchronize(), "d3 load_ram sync");
    cudaFree(d_u8);
  }
  return true;
}

std::vector<float> CudaPlo4Depth3FlopSolver::get_flop_average_strategy() const {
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

__global__ void d3_write_flop_action_evs_kernel(
    int nf, int num_a, int nid, int off, float inv_p,
    const int32_t* __restrict__ ch,
    const float* __restrict__ d_f_cfv,
    const float* __restrict__ d_node_disj,
    float* __restrict__ d_out_evs) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nf) return;
  const float denom = d_node_disj[static_cast<size_t>(nid) * nf + i];
  for (int a = 0; a < num_a; ++a) {
    const int32_t child = ch[a];
    const float cfv = d_f_cfv[static_cast<size_t>(child) * nf + i];
    d_out_evs[static_cast<size_t>(off + a) * nf + i] =
        (denom > 1e-12f) ? (cfv / denom + inv_p) : 0.0f;
  }
}

void CudaPlo4Depth3FlopSolver::set_frozen_flop_strategy(std::span<const float> flop_avg) {
  auto& im = *impl_;
  const size_t total = static_cast<size_t>(im.flop_tree.total_action_edges) * im.n_flop;
  if (flop_avg.size() != total) {
    throw std::runtime_error("set_frozen_flop_strategy: size mismatch");
  }
  std::vector<__nv_bfloat16> reg_bf16(total);
  for (size_t i = 0; i < total; ++i) {
    float p = std::max(0.0f, flop_avg[i]);
    reg_bf16[i] = __float2bfloat16(p * 100.0f);
  }
  cudaMemcpy(im.d_f_reg, reg_bf16.data(), total * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
  cudaMemset(im.d_f_lir, 0, total * sizeof(__nv_bfloat16));
  cudaMemcpy(im.d_f_cum, flop_avg.data(), total * sizeof(float), cudaMemcpyHostToDevice);
  im.freeze_flop = true;
}

std::vector<float> CudaPlo4Depth3FlopSolver::compute_flop_action_evs() const {
  auto& im = *impl_;
  const int nf = im.n_flop;
  const int nt = im.n_turn_stride;
  const int nr = im.n_riv_stride;
  const int T = im.num_canon_turns;
  const int grid_f = (nf + 255) / 256;
  const int grid_t = (nt + 255) / 256;
  const int grid_r = (nr + 255) / 256;
  const float turn_chance_scale = 1.0f / 41.0f;
  const size_t total_f = static_cast<size_t>(im.flop_tree.total_action_edges) * nf;

  std::vector<__nv_bfloat16> saved_reg(total_f), saved_lir(total_f);
  cudaMemcpy(saved_reg.data(), im.d_f_reg, total_f * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
  cudaMemcpy(saved_lir.data(), im.d_f_lir, total_f * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
  {
    auto avg = get_flop_average_strategy();
    std::vector<__nv_bfloat16> avg_bf16(total_f);
    for (size_t i = 0; i < total_f; ++i) avg_bf16[i] = __float2bfloat16(std::max(0.0f, avg[i]) * 100.0f);
    cudaMemcpy(im.d_f_reg, avg_bf16.data(), total_f * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    cudaMemset(im.d_f_lir, 0, total_f * sizeof(__nv_bfloat16));
  }

  float* d_out_evs = nullptr;
  int32_t* d_anids = nullptr;
  float* d_ones = nullptr;
  const int nan = static_cast<int>(im.flop_tree.action_nodes.size());
  cuda_check(cudaMalloc(&d_out_evs, total_f * sizeof(float)), "d3_ev out");
  cudaMemset(d_out_evs, 0, total_f * sizeof(float));
  cuda_check(cudaMalloc(&d_anids, static_cast<size_t>(nan) * sizeof(int32_t)), "d3_ev anids");
  cuda_check(cudaMalloc(&d_ones, static_cast<size_t>(nan) * sizeof(float)), "d3_ev ones");
  cudaMemcpy(d_anids, im.flop_tree.action_nodes.data(), static_cast<size_t>(nan) * sizeof(int32_t), cudaMemcpyHostToDevice);
  std::vector<float> ones(static_cast<size_t>(nan), 1.0f);
  cudaMemcpy(d_ones, ones.data(), static_cast<size_t>(nan) * sizeof(float), cudaMemcpyHostToDevice);

  for (int tr = 0; tr < 2; ++tr) {
    cudaMemcpy(im.d_f_rh, im.d_f_init[tr], static_cast<size_t>(nf) * 4, cudaMemcpyDeviceToDevice);
    cudaMemcpy(im.d_f_ro, im.d_f_init[1 - tr], static_cast<size_t>(nf) * 4, cudaMemcpyDeviceToDevice);

    for (size_t aid = 0; aid < im.flop_tree.action_nodes.size(); ++aid) {
      int32_t nid = im.flop_tree.action_nodes[aid];
      const TreeNode& node = im.flop_tree.nodes[nid];
      int32_t off = im.flop_tree.node_edge_offset[aid];
      d3_forward_bf16_kernel<<<dim3(grid_f, 1), 256>>>(
          nf, node.num_actions, static_cast<int>(im.flop_tree.nodes.size()),
          im.flop_tree.total_action_edges, nid, off, (node.player == tr) ? 1 : 0, 0.0f,
          im.d_f_reg, im.d_f_lir, nullptr, im.d_f_cur,
          im.d_f_ch + off, im.d_f_rh, im.d_f_ro);
    }

    if (!im.flop_tree.fold_nodes.empty()) {
      int nff = static_cast<int>(im.flop_tree.fold_nodes.size());
      d3_batch_fold_plo4_kernel<49, kD3FlopSmem><<<nff, 1024, kD3FlopSmem * 4>>>(
          nff, static_cast<int>(im.flop_tree.nodes.size()), nf, im.d_f_packed, nullptr,
          im.d_f_fids, im.d_f_fpay[tr], im.d_f_ro, im.d_f_cfv);
    }

    for (const auto& tg : im.turn_groups) {
      const int t_nodes = static_cast<int>(tg.turn_tree.nodes.size());
      const int t_edges = tg.turn_tree.total_action_edges;
      const size_t c_off = static_cast<size_t>(tg.flop_chance_nid) * nf;

      d3_gather_f2t_kernel<<<dim3(grid_t, T), 256>>>(
          nt, t_nodes, im.d_canon_t2f, im.d_f_rh + c_off, im.d_f_ro + c_off, im.d_t_rh, im.d_t_ro);

      for (size_t aid = 0; aid < tg.turn_tree.action_nodes.size(); ++aid) {
        int32_t nid = tg.turn_tree.action_nodes[aid];
        const TreeNode& node = tg.turn_tree.nodes[nid];
        int32_t off = tg.turn_tree.node_edge_offset[aid];
        d3_forward_bf16_kernel<<<dim3(grid_t, T), 256>>>(
            nt, node.num_actions, t_nodes, t_edges, nid, off, (node.player == tr) ? 1 : 0, 0.0f,
            tg.d_reg, tg.d_lir, nullptr, im.d_t_cur, tg.d_ch + off, im.d_t_rh, im.d_t_ro);
      }

      cudaMemset(im.d_t_cfv, 0, static_cast<size_t>(T) * t_nodes * nt * 4);

      for (const auto& rs : tg.riv_subs) {
        const int r_nodes = static_cast<int>(rs.riv_tree.nodes.size());
        const int r_edges = rs.riv_tree.total_action_edges;
        for (int sr0 = 0; sr0 < im.total_sr; sr0 += im.r_chunk_cap) {
          const int cnt = std::min(im.r_chunk_cap, im.total_sr - sr0);
          const size_t reg_off = static_cast<size_t>(sr0) * r_edges * nr;

          d3_gather_t2r_kernel<<<dim3(grid_r, cnt), 256>>>(
              nr, r_nodes, t_nodes, nt, rs.turn_chance_nid, im.num_strat_riv, sr0,
              im.d_sr_s2t, im.d_t_rh, im.d_t_ro, im.d_r_rh, im.d_r_ro);

          for (size_t aid = 0; aid < rs.riv_tree.action_nodes.size(); ++aid) {
            int32_t nid = rs.riv_tree.action_nodes[aid];
            const TreeNode& node = rs.riv_tree.nodes[nid];
            int32_t off = rs.riv_tree.node_edge_offset[aid];
            d3_forward_bf16_kernel<<<dim3(grid_r, cnt), 256>>>(
                nr, node.num_actions, r_nodes, r_edges, nid, off, (node.player == tr) ? 1 : 0, 0.0f,
                rs.d_reg + reg_off, rs.d_lir + reg_off, nullptr, im.d_r_cur, rs.d_ch + off,
                im.d_r_rh, im.d_r_ro);
          }

          int nsd = static_cast<int>(rs.riv_tree.showdown_nodes.size());
          if (nsd > 0) {
            d3_batch_riv_showdown_plo4_kernel<<<cnt * nsd, 1024, kD3RivSmem * 4>>>(
                nsd, r_nodes, nr, im.d_sr_packed + static_cast<size_t>(sr0) * nr,
                im.d_sr_ro, im.d_sr_ro_starts + sr0, im.d_sr_nr + sr0,
                rs.d_sdids, rs.d_sdhn, rs.d_sdht, im.d_r_ro, im.d_r_cfv);
          }

          int nrf = static_cast<int>(rs.riv_tree.fold_nodes.size());
          if (nrf > 0) {
            d3_batch_fold_plo4_kernel<47, kD3RivSmem><<<cnt * nrf, 1024, kD3RivSmem * 4>>>(
                nrf, r_nodes, nr, im.d_sr_packed + static_cast<size_t>(sr0) * nr,
                im.d_sr_an + sr0, rs.d_fids, rs.d_fpay[tr], im.d_r_ro, im.d_r_cfv);
          }

          for (int aid = static_cast<int>(rs.riv_tree.action_nodes.size()) - 1; aid >= 0; --aid) {
            int32_t nid = rs.riv_tree.action_nodes[aid];
            const TreeNode& node = rs.riv_tree.nodes[nid];
            int32_t off = rs.riv_tree.node_edge_offset[aid];
            d3_backward_bf16_kernel<<<dim3(grid_r, cnt), 256>>>(
                nr, node.num_actions, r_nodes, r_edges, nid, off, (node.player == tr) ? 1 : 0,
                im.d_r_cur, nullptr, rs.d_lir + reg_off, rs.d_ch + off, im.d_r_cfv);
          }

          d3_scatter_r2t_kernel<<<dim3(grid_r, cnt), 256>>>(
              nr, r_nodes, t_nodes, nt, rs.turn_chance_nid, im.num_strat_riv, sr0,
              im.d_sr_s2t, im.d_sr_weights, im.d_t_unb_scale, im.d_r_cfv, im.d_t_cfv);
        }
      }

      int ntf = static_cast<int>(tg.turn_tree.fold_nodes.size());
      if (ntf > 0) {
        d3_batch_fold_plo4_kernel<48, kD3TurnSmem><<<T * ntf, 1024, kD3TurnSmem * 4>>>(
            ntf, t_nodes, nt, im.d_t_packed, im.d_t_an, tg.d_fids, tg.d_fpay[tr],
            im.d_t_ro, im.d_t_cfv);
      }

      for (int aid = static_cast<int>(tg.turn_tree.action_nodes.size()) - 1; aid >= 0; --aid) {
        int32_t nid = tg.turn_tree.action_nodes[aid];
        const TreeNode& node = tg.turn_tree.nodes[nid];
        int32_t off = tg.turn_tree.node_edge_offset[aid];
        d3_backward_bf16_kernel<<<dim3(grid_t, T), 256>>>(
            nt, node.num_actions, t_nodes, t_edges, nid, off, (node.player == tr) ? 1 : 0,
            im.d_t_cur, nullptr, tg.d_lir, tg.d_ch + off, im.d_t_cfv);
      }

      cudaMemset(im.d_f_cfv + c_off, 0, static_cast<size_t>(nf) * 4);
      d3_scatter_t2f_kernel<<<dim3(grid_t, kFlopRemaining), 256>>>(
          nt, t_nodes, turn_chance_scale, im.d_full_to_canon, im.d_full_scat,
          im.d_t_cfv, im.d_f_cfv + c_off);
    }

    for (int aid = static_cast<int>(im.flop_tree.action_nodes.size()) - 1; aid >= 0; --aid) {
      int32_t nid = im.flop_tree.action_nodes[aid];
      const TreeNode& node = im.flop_tree.nodes[nid];
      int32_t off = im.flop_tree.node_edge_offset[aid];
      d3_backward_bf16_kernel<<<dim3(grid_f, 1), 256>>>(
          nf, node.num_actions, static_cast<int>(im.flop_tree.nodes.size()),
          im.flop_tree.total_action_edges, nid, off, (node.player == tr) ? 1 : 0,
          im.d_f_cur, nullptr, im.d_f_lir, im.d_f_ch + off, im.d_f_cfv);
    }

    d3_batch_fold_plo4_kernel<49, kD3FlopSmem><<<nan, 1024, kD3FlopSmem * 4>>>(
        nan, static_cast<int>(im.flop_tree.nodes.size()), nf, im.d_f_packed, nullptr,
        d_anids, d_ones, im.d_f_ro, im.d_f_rh);

    for (size_t aid = 0; aid < im.flop_tree.action_nodes.size(); ++aid) {
      int32_t nid = im.flop_tree.action_nodes[aid];
      const TreeNode& node = im.flop_tree.nodes[nid];
      if (node.player != tr) continue;
      int32_t off = im.flop_tree.node_edge_offset[aid];
      d3_write_flop_action_evs_kernel<<<grid_f, 256>>>(
          nf, node.num_actions, nid, off, node.invested[tr],
          im.d_f_ch + off, im.d_f_cfv, im.d_f_rh, d_out_evs);
    }
  }

  std::vector<float> out_evs(total_f, 0.0f);
  cuda_check(cudaDeviceSynchronize(), "d3_ev sync");
  cudaMemcpy(out_evs.data(), d_out_evs, total_f * sizeof(float), cudaMemcpyDeviceToHost);
  cudaFree(d_out_evs);
  cudaFree(d_anids);
  cudaFree(d_ones);
  cudaMemcpy(im.d_f_reg, saved_reg.data(), total_f * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
  cudaMemcpy(im.d_f_lir, saved_lir.data(), total_f * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
  return out_evs;
}

int CudaPlo4Depth3FlopSolver::num_active_flop_combos() const noexcept { return impl_->n_flop; }
int CudaPlo4Depth3FlopSolver::num_canonical_turns() const noexcept { return impl_->num_canon_turns; }
int CudaPlo4Depth3FlopSolver::num_stratified_rivers_per_turn() const noexcept { return impl_->num_strat_riv; }
int CudaPlo4Depth3FlopSolver::iteration() const noexcept { return impl_->iter; }
size_t CudaPlo4Depth3FlopSolver::vram_bytes() const noexcept { return impl_->total_vram; }

}  // namespace solver
