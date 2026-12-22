#include "solver_engine/preflop_solver.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#include "solver_engine/hand_eval.hpp"
#include "solver_engine/showdown.hpp"

namespace solver {

namespace {

inline void cuda_check(cudaError_t err, const char* msg) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA preflop error (") + msg +
                             "): " + cudaGetErrorString(err));
  }
}

static constexpr uint8_t kS4[24][4] = {
    {0, 1, 2, 3}, {0, 1, 3, 2}, {0, 2, 1, 3}, {0, 2, 3, 1}, {0, 3, 1, 2}, {0, 3, 2, 1},
    {1, 0, 2, 3}, {1, 0, 3, 2}, {1, 2, 0, 3}, {1, 2, 3, 0}, {1, 3, 0, 2}, {1, 3, 2, 0},
    {2, 0, 1, 3}, {2, 0, 3, 1}, {2, 1, 0, 3}, {2, 1, 3, 0}, {2, 3, 0, 1}, {2, 3, 1, 0},
    {3, 0, 1, 2}, {3, 0, 2, 1}, {3, 1, 0, 2}, {3, 1, 2, 0}, {3, 2, 0, 1}, {3, 2, 1, 0},
};

inline void sort4(int& a, int& b, int& c, int& d) noexcept {
  if (a > b) std::swap(a, b);
  if (c > d) std::swap(c, d);
  if (a > c) std::swap(a, c);
  if (b > d) std::swap(b, d);
  if (b > c) std::swap(b, c);
}

// Device helper: 52-card colex2/3/4
__device__ __forceinline__ int d_colex2(int c0, int c1) {
  return c0 + (c1 * (c1 - 1)) / 2;
}

__device__ __forceinline__ int d_colex3(int c0, int c1, int c2) {
  return c0 + (c1 * (c1 - 1)) / 2 + (c2 * (c2 - 1) * (c2 - 2)) / 6;
}

// ============================================================================
// CUDA Kernels for Exact 52-Card 4-Card Inclusion-Exclusion Fold Evaluation
// ============================================================================

__global__ void k_pf_accum_ie52(const uint32_t* __restrict__ packed52,
                                const float* __restrict__ opp_reach,
                                int n,
                                float* __restrict__ r0,
                                float* __restrict__ r1,
                                float* __restrict__ r2,
                                float* __restrict__ r3) {
  int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= n) return;
  float w = opp_reach[h];
  if (w == 0.0f) return;

  uint32_t pk = packed52[h];
  int c0 = pk & 0xFF;
  int c1 = (pk >> 8) & 0xFF;
  int c2 = (pk >> 16) & 0xFF;
  int c3 = (pk >> 24) & 0xFF;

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

__global__ void k_pf_fold_cfv(const uint32_t* __restrict__ packed52,
                              const float* __restrict__ opp_reach,
                              const float* __restrict__ r0,
                              const float* __restrict__ r1,
                              const float* __restrict__ r2,
                              const float* __restrict__ r3,
                              int n,
                              float payoff_scalar,
                              float* __restrict__ out_cfv) {
  int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= n) return;
  uint32_t pk = packed52[h];
  int c0 = pk & 0xFF;
  int c1 = (pk >> 8) & 0xFF;
  int c2 = (pk >> 16) & 0xFF;
  int c3 = (pk >> 24) & 0xFF;

  float s1 = r1[c0] + r1[c1] + r1[c2] + r1[c3];
  float s2 = r2[d_colex2(c0, c1)] + r2[d_colex2(c0, c2)] + r2[d_colex2(c0, c3)] +
             r2[d_colex2(c1, c2)] + r2[d_colex2(c1, c3)] + r2[d_colex2(c2, c3)];
  float s3 = r3[d_colex3(c0, c1, c2)] + r3[d_colex3(c0, c1, c3)] +
             r3[d_colex3(c0, c2, c3)] + r3[d_colex3(c1, c2, c3)];
  float disj = (*r0) - s1 + s2 - s3 + opp_reach[h];
  out_cfv[h] = disj * payoff_scalar;
}

// Exact 47-card 1-block-per-board O(N) PLO4 showdown + disjoint reach kernel.
// Runs in a single launch with 256 threads per board: sweeps ranks [0..n_ranks-1] with
// exact inclusion-exclusion (r0, r1[47], r2[1081], r3[16215]), outputting BOTH:
//   win_opp - lose_opp  AND  total_disjoint_opp  directly scattered into 270k pf_cfv!
__global__ void k_riv_ie47_showdown_scatter(
    const int32_t* __restrict__ riv_to_pf,
    const uint32_t* __restrict__ sorted_packed,
    const int32_t* __restrict__ rank_offsets,
    int n_riv,
    int n_ranks,
    const float* __restrict__ pf_opp_reach,
    float* __restrict__ total_r0,
    float* __restrict__ total_r1,
    float* __restrict__ total_r2,
    float* __restrict__ total_r3,
    float* __restrict__ pref_r0,
    float* __restrict__ pref_r1,
    float* __restrict__ pref_r2,
    float* __restrict__ pref_r3,
    float win_mult,
    float base_mult,
    float board_weight,
    float* __restrict__ pf_cfv) {
  const int tid = threadIdx.x;
  const int nthreads = blockDim.x;

  // 1. Zero total & prefix IE tables (total 17,344 floats * 2)
  if (tid == 0) {
    *total_r0 = 0.0f;
    *pref_r0 = 0.0f;
  }
  for (int i = tid; i < 47; i += nthreads) {
    total_r1[i] = 0.0f;
    pref_r1[i] = 0.0f;
  }
  for (int i = tid; i < 1081; i += nthreads) {
    total_r2[i] = 0.0f;
    pref_r2[i] = 0.0f;
  }
  for (int i = tid; i < 16215; i += nthreads) {
    total_r3[i] = 0.0f;
    pref_r3[i] = 0.0f;
  }
  __syncthreads();

  // 2. Accumulate total opp reach across all 178,365 river hands
  for (int s = tid; s < n_riv; s += nthreads) {
    float w = pf_opp_reach[riv_to_pf[s]];
    if (w == 0.0f) continue;
    uint32_t pk = sorted_packed[s];
    int c0 = pk & 0xFF;
    int c1 = (pk >> 8) & 0xFF;
    int c2 = (pk >> 16) & 0xFF;
    int c3 = (pk >> 24) & 0xFF;
    atomicAdd(total_r0, w);
    atomicAdd(&total_r1[c0], w);
    atomicAdd(&total_r1[c1], w);
    atomicAdd(&total_r1[c2], w);
    atomicAdd(&total_r1[c3], w);
    atomicAdd(&total_r2[d_colex2(c0, c1)], w);
    atomicAdd(&total_r2[d_colex2(c0, c2)], w);
    atomicAdd(&total_r2[d_colex2(c0, c3)], w);
    atomicAdd(&total_r2[d_colex2(c1, c2)], w);
    atomicAdd(&total_r2[d_colex2(c1, c3)], w);
    atomicAdd(&total_r2[d_colex2(c2, c3)], w);
    atomicAdd(&total_r3[d_colex3(c0, c1, c2)], w);
    atomicAdd(&total_r3[d_colex3(c0, c1, c3)], w);
    atomicAdd(&total_r3[d_colex3(c0, c2, c3)], w);
    atomicAdd(&total_r3[d_colex3(c1, c2, c3)], w);
  }
  __syncthreads();

  const float tot_r0 = *total_r0;

  // 3. Sweep ranks in ascending order:
  //    Before adding rank g: pref holds strictly weaker hands (win_opp).
  //    After adding rank g:  pref holds weaker + tied hands (win_opp + tie_opp).
  //    Wait: we want exact win_opp + 0.5*tie_opp!
  //    Compute eq_reach = 0.5 * (win_before + win_plus_tie_after) — wait, we can compute
  //    win_before before adding rank g, add rank g, then compute win_plus_tie_after!
  //    Even simpler: store win_before in register per hand if group <= 256, or simply do
  //    two passes per rank group (super fast since sum of group sizes == n_riv = 178,365!).
  for (int g = 0; g < n_ranks; ++g) {
    const int beg = rank_offsets[g];
    const int end = rank_offsets[g + 1];

    // Pass A: query strictly-weaker disjoint opp reach (win_opp) & total disjoint opp reach
    const float p0_before = *pref_r0;
    for (int s = beg + tid; s < end; s += nthreads) {
      int32_t pf_idx = riv_to_pf[s];
      uint32_t pk = sorted_packed[s];
      int c0 = pk & 0xFF;
      int c1 = (pk >> 8) & 0xFF;
      int c2 = (pk >> 16) & 0xFF;
      int c3 = (pk >> 24) & 0xFF;

      int i01 = d_colex2(c0, c1), i02 = d_colex2(c0, c2), i03 = d_colex2(c0, c3);
      int i12 = d_colex2(c1, c2), i13 = d_colex2(c1, c3), i23 = d_colex2(c2, c3);
      int j012 = d_colex3(c0, c1, c2), j013 = d_colex3(c0, c1, c3);
      int j023 = d_colex3(c0, c2, c3), j123 = d_colex3(c1, c2, c3);

      float win_opp = p0_before - (pref_r1[c0] + pref_r1[c1] + pref_r1[c2] + pref_r1[c3]) +
                      (pref_r2[i01] + pref_r2[i02] + pref_r2[i03] + pref_r2[i12] + pref_r2[i13] + pref_r2[i23]) -
                      (pref_r3[j012] + pref_r3[j013] + pref_r3[j023] + pref_r3[j123]);

      float disj = tot_r0 - (total_r1[c0] + total_r1[c1] + total_r1[c2] + total_r1[c3]) +
                   (total_r2[i01] + total_r2[i02] + total_r2[i03] + total_r2[i12] + total_r2[i13] + total_r2[i23]) -
                   (total_r3[j012] + total_r3[j013] + total_r3[j023] + total_r3[j123]) +
                   pf_opp_reach[pf_idx];

      // Add 0.5 * win_opp * win_mult + disj * base_mult now; after adding rank g we add 0.5 * win_plus_tie * win_mult!
      float half_val = (0.5f * win_opp * win_mult + disj * base_mult) * board_weight;
      atomicAdd(&pf_cfv[pf_idx], half_val);
    }
    __syncthreads();

    // Pass B: add rank g to pref tables
    for (int s = beg + tid; s < end; s += nthreads) {
      float w = pf_opp_reach[riv_to_pf[s]];
      if (w == 0.0f) continue;
      uint32_t pk = sorted_packed[s];
      int c0 = pk & 0xFF;
      int c1 = (pk >> 8) & 0xFF;
      int c2 = (pk >> 16) & 0xFF;
      int c3 = (pk >> 24) & 0xFF;
      atomicAdd(pref_r0, w);
      atomicAdd(&pref_r1[c0], w);
      atomicAdd(&pref_r1[c1], w);
      atomicAdd(&pref_r1[c2], w);
      atomicAdd(&pref_r1[c3], w);
      atomicAdd(&pref_r2[d_colex2(c0, c1)], w);
      atomicAdd(&pref_r2[d_colex2(c0, c2)], w);
      atomicAdd(&pref_r2[d_colex2(c0, c3)], w);
      atomicAdd(&pref_r2[d_colex2(c1, c2)], w);
      atomicAdd(&pref_r2[d_colex2(c1, c3)], w);
      atomicAdd(&pref_r2[d_colex2(c2, c3)], w);
      atomicAdd(&pref_r3[d_colex3(c0, c1, c2)], w);
      atomicAdd(&pref_r3[d_colex3(c0, c1, c3)], w);
      atomicAdd(&pref_r3[d_colex3(c0, c2, c3)], w);
      atomicAdd(&pref_r3[d_colex3(c1, c2, c3)], w);
    }
    __syncthreads();

    // Pass C: query win_opp + tie_opp (now that rank g is in pref!) and add 0.5 * (win+tie) * win_mult!
    const float p0_after = *pref_r0;
    for (int s = beg + tid; s < end; s += nthreads) {
      int32_t pf_idx = riv_to_pf[s];
      uint32_t pk = sorted_packed[s];
      int c0 = pk & 0xFF;
      int c1 = (pk >> 8) & 0xFF;
      int c2 = (pk >> 16) & 0xFF;
      int c3 = (pk >> 24) & 0xFF;

      int i01 = d_colex2(c0, c1), i02 = d_colex2(c0, c2), i03 = d_colex2(c0, c3);
      int i12 = d_colex2(c1, c2), i13 = d_colex2(c1, c3), i23 = d_colex2(c2, c3);
      int j012 = d_colex3(c0, c1, c2), j013 = d_colex3(c0, c1, c3);
      int j023 = d_colex3(c0, c2, c3), j123 = d_colex3(c1, c2, c3);

      float win_plus_tie = p0_after - (pref_r1[c0] + pref_r1[c1] + pref_r1[c2] + pref_r1[c3]) +
                           (pref_r2[i01] + pref_r2[i02] + pref_r2[i03] + pref_r2[i12] + pref_r2[i13] + pref_r2[i23]) -
                           (pref_r3[j012] + pref_r3[j013] + pref_r3[j023] + pref_r3[j123]) +
                           pf_opp_reach[pf_idx];

      atomicAdd(&pf_cfv[pf_idx], 0.5f * win_plus_tie * win_mult * board_weight);
    }
    __syncthreads();
  }
}

// ============================================================================
// CUDA Kernels for Canonical Strategy / Reach / Regret Updates
// ============================================================================

__global__ void k_regret_matching_canon(const float* __restrict__ regrets,
                                        int num_actions,
                                        int n_canon,
                                        float* __restrict__ strat) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= n_canon) return;
  float sum = 0.0f;
  for (int a = 0; a < num_actions; ++a) {
    float r = regrets[a * n_canon + c];
    if (r > 0.0f) sum += r;
  }
  if (sum > 1e-20f) {
    float inv = 1.0f / sum;
    for (int a = 0; a < num_actions; ++a) {
      float r = regrets[a * n_canon + c];
      strat[a * n_canon + c] = (r > 0.0f) ? (r * inv) : 0.0f;
    }
  } else {
    float u = 1.0f / static_cast<float>(num_actions);
    for (int a = 0; a < num_actions; ++a) strat[a * n_canon + c] = u;
  }
}

__global__ void k_mul_reach_canon(const float* __restrict__ parent_reach,
                                  const float* __restrict__ canon_strat_a,
                                  const uint16_t* __restrict__ combo_to_canon,
                                  int n_pf,
                                  float* __restrict__ child_reach) {
  int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= n_pf) return;
  child_reach[h] = parent_reach[h] * canon_strat_a[combo_to_canon[h]];
}

__global__ void k_scatter_cfv_to_canon(const float* __restrict__ pf_cfv,
                                       const uint16_t* __restrict__ combo_to_canon,
                                       int n_pf,
                                       float* __restrict__ canon_cfv) {
  int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= n_pf) return;
  atomicAdd(&canon_cfv[combo_to_canon[h]], pf_cfv[h]);
}

__global__ void k_dcfr_update_canon(float* __restrict__ regrets,
                                    float* __restrict__ cum_strat,
                                    const float* __restrict__ strat,
                                    const float* __restrict__ action_canon_cfv,
                                    const uint8_t* __restrict__ canon_mult,
                                    int num_actions,
                                    int n_canon,
                                    float pos_disc,
                                    float neg_disc,
                                    float strat_weight,
                                    float* __restrict__ out_node_canon_cfv) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= n_canon) return;
  float inv_m = 1.0f / static_cast<float>(canon_mult[c]);
  float node_val = 0.0f;
  for (int a = 0; a < num_actions; ++a) {
    float p = strat[a * n_canon + c];
    float v = action_canon_cfv[a * n_canon + c] * inv_m;
    node_val += p * v;
  }
  out_node_canon_cfv[c] = node_val;

  for (int a = 0; a < num_actions; ++a) {
    int idx = a * n_canon + c;
    float p = strat[idx];
    float v = action_canon_cfv[idx] * inv_m;
    float inst_r = v - node_val;
    float old_r = regrets[idx];
    float d = (old_r >= 0.0f) ? pos_disc : neg_disc;
    regrets[idx] = old_r * d + inst_r;
    cum_strat[idx] += strat_weight * p;
  }
}

__global__ void k_expand_canon_cfv(const float* __restrict__ canon_cfv,
                                   const uint16_t* __restrict__ combo_to_canon,
                                   int n_pf,
                                   float* __restrict__ pf_cfv) {
  int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= n_pf) return;
  pf_cfv[h] = canon_cfv[combo_to_canon[h]];
}

__global__ void k_add_pf_cfv(float* __restrict__ dst, const float* __restrict__ src, int n_pf) {
  int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= n_pf) return;
  dst[h] += src[h];
}

}  // namespace

// ============================================================================
// Plo4PreflopIsoMap::build() — Exact S_4 Burnside Orbit Compression (16,432)
// ============================================================================

Plo4PreflopIsoMap Plo4PreflopIsoMap::build() {
  Plo4PreflopIsoMap out;
  out.combo_to_canon.assign(kNumPlo4PreflopCombos, 0);
  std::unordered_map<int32_t, uint16_t> rep_to_id;
  rep_to_id.reserve(20000);
  out.canon_mult.reserve(kNumPlo4CanonicalHands);
  out.canon_rep_cards.reserve(kNumPlo4CanonicalHands);

  for (int c3 = 3; c3 < 52; ++c3) {
    int r3 = c3 >> 2, s3 = c3 & 3;
    for (int c2 = 2; c2 < c3; ++c2) {
      int r2 = c2 >> 2, s2 = c2 & 3;
      for (int c1 = 1; c1 < c2; ++c1) {
        int r1 = c1 >> 2, s1 = c1 & 3;
        for (int c0 = 0; c0 < c1; ++c0) {
          int r0 = c0 >> 2, s0 = c0 & 3;
          int32_t idx = colex4(c0, c1, c2, c3);

          int32_t best = idx;
          uint32_t best_pk = static_cast<uint32_t>(c0) | (static_cast<uint32_t>(c1) << 8) |
                             (static_cast<uint32_t>(c2) << 16) | (static_cast<uint32_t>(c3) << 24);
          for (int p = 1; p < 24; ++p) {
            int m0 = (r0 << 2) | kS4[p][s0];
            int m1 = (r1 << 2) | kS4[p][s1];
            int m2 = (r2 << 2) | kS4[p][s2];
            int m3 = (r3 << 2) | kS4[p][s3];
            sort4(m0, m1, m2, m3);
            int32_t mi = colex4(m0, m1, m2, m3);
            if (mi < best) {
              best = mi;
              best_pk = static_cast<uint32_t>(m0) | (static_cast<uint32_t>(m1) << 8) |
                        (static_cast<uint32_t>(m2) << 16) | (static_cast<uint32_t>(m3) << 24);
            }
          }

          auto it = rep_to_id.find(best);
          uint16_t cid = 0;
          if (it == rep_to_id.end()) {
            cid = static_cast<uint16_t>(out.canon_mult.size());
            rep_to_id.emplace(best, cid);
            out.canon_mult.push_back(1);
            out.canon_rep_cards.push_back(best_pk);
          } else {
            cid = it->second;
            out.canon_mult[cid]++;
          }
          out.combo_to_canon[static_cast<size_t>(idx)] = cid;
        }
      }
    }
  }

  out.num_canonical = static_cast<int>(out.canon_mult.size());
  return out;
}

// ============================================================================
// PreflopGameTree::build_hu_plo4() — Pot-Limit HU PLO4 100bb Preflop Tree
// ============================================================================

PreflopGameTree PreflopGameTree::build_hu_plo4(const PreflopTreeConfig& cfg) {
  PreflopGameTree tree;
  tree.config = cfg;

  auto add_node = [&](PreflopNodeType type, uint8_t player, int32_t parent, float inv0, float inv1,
                      const std::string& label) -> int32_t {
    int32_t id = static_cast<int32_t>(tree.nodes.size());
    PreflopNode n;
    n.type = type;
    n.player = player;
    n.parent = parent;
    n.invested[0] = inv0;
    n.invested[1] = inv1;
    n.pot = inv0 + inv1;
    n.label = label;
    if (type == PreflopNodeType::Action) {
      n.action_node_id = static_cast<int32_t>(tree.action_nodes.size());
      tree.action_nodes.push_back(id);
    } else if (type == PreflopNodeType::Fold) {
      n.terminal_id = static_cast<int32_t>(tree.fold_nodes.size());
      tree.fold_nodes.push_back(id);
    } else {
      n.terminal_id = static_cast<int32_t>(tree.showdown_nodes.size());
      tree.showdown_nodes.push_back(id);
    }
    tree.nodes.push_back(std::move(n));
    return id;
  };

  const float S = cfg.effective_stack;
  const float open_to = std::min(S, cfg.open_size);
  const float three_bet_to = std::min(S, open_to * 3.0f);         // Pot 3-bet (9bb)
  const float four_bet_to = std::min(S, three_bet_to * 3.0f);     // Pot 4-bet (27bb)
  const float five_bet_to = std::min(S, four_bet_to * 3.0f);      // Pot 5-bet (81bb -> all-in if close)
  const float jam_to = (five_bet_to >= 0.72f * S) ? S : five_bet_to;

  // Root: SB/BTN (player 0) acts first with inv = {0.5, 1.0}
  int32_t root = add_node(PreflopNodeType::Action, 0, -1, cfg.sb, cfg.bb, "BTN_Root");

  // Helper to attach actions to a node
  auto set_actions = [&](int32_t nid, const std::vector<PreflopAction>& acts) {
    tree.nodes[static_cast<size_t>(nid)].action_offset = static_cast<int32_t>(tree.actions.size());
    tree.nodes[static_cast<size_t>(nid)].num_actions = static_cast<uint8_t>(acts.size());
    for (const auto& a : acts) tree.actions.push_back(a);
  };

  // --- Branch 1: BTN Folds ---
  int32_t n_btn_fold = add_node(PreflopNodeType::Fold, 1, root, cfg.sb, cfg.bb, "BTN_Fold");

  // --- Branch 2 (optional): BTN Limps to 1.0bb ---
  int32_t n_bb_vs_limp = -1;
  if (cfg.allow_limp) {
    n_bb_vs_limp = add_node(PreflopNodeType::Action, 1, root, cfg.bb, cfg.bb, "BB_vs_Limp");
    int32_t n_limp_chk = add_node(PreflopNodeType::PostflopEntry, 0, n_bb_vs_limp, cfg.bb, cfg.bb, "Limped_Pot");
    float iso_to = std::min(S, cfg.open_size);
    int32_t n_btn_vs_iso = add_node(PreflopNodeType::Action, 0, n_bb_vs_limp, cfg.bb, iso_to, "BTN_vs_Iso");
    set_actions(n_bb_vs_limp, {
        {PreflopAction::Kind::Check, cfg.bb, n_limp_chk},
        {PreflopAction::Kind::Raise, iso_to, n_btn_vs_iso},
    });
    int32_t n_btn_fold_iso = add_node(PreflopNodeType::Fold, 1, n_btn_vs_iso, cfg.bb, iso_to, "BTN_Fold_Iso");
    int32_t n_btn_call_iso = add_node(PreflopNodeType::PostflopEntry, 0, n_btn_vs_iso, iso_to, iso_to, "Iso_SRP");
    set_actions(n_btn_vs_iso, {
        {PreflopAction::Kind::Fold, cfg.bb, n_btn_fold_iso},
        {PreflopAction::Kind::Call, iso_to, n_btn_call_iso},
    });
  }

  // --- Branch 3: BTN Pot Opens (e.g. 3.0bb) ---
  int32_t n_bb_vs_open = add_node(PreflopNodeType::Action, 1, root, open_to, cfg.bb, "BB_vs_Open");
  if (cfg.allow_limp) {
    set_actions(root, {
        {PreflopAction::Kind::Fold, cfg.sb, n_btn_fold},
        {PreflopAction::Kind::Call, cfg.bb, n_bb_vs_limp},
        {PreflopAction::Kind::Raise, open_to, n_bb_vs_open},
    });
  } else {
    set_actions(root, {
        {PreflopAction::Kind::Fold, cfg.sb, n_btn_fold},
        {PreflopAction::Kind::Raise, open_to, n_bb_vs_open},
    });
  }

  // BB vs Open: Fold, Call (SRP), Pot 3-Bet (9bb)
  int32_t n_bb_fold_open = add_node(PreflopNodeType::Fold, 0, n_bb_vs_open, open_to, cfg.bb, "BB_Fold_Open");
  int32_t n_srp = add_node(PreflopNodeType::PostflopEntry, 0, n_bb_vs_open, open_to, open_to, "SRP");
  int32_t n_btn_vs_3b = add_node(PreflopNodeType::Action, 0, n_bb_vs_open, open_to, three_bet_to, "BTN_vs_3Bet");
  set_actions(n_bb_vs_open, {
      {PreflopAction::Kind::Fold, cfg.bb, n_bb_fold_open},
      {PreflopAction::Kind::Call, open_to, n_srp},
      {PreflopAction::Kind::Raise, three_bet_to, n_btn_vs_3b},
  });

  // BTN vs 3-Bet: Fold, Call (3BP), Pot 4-Bet (27bb)
  int32_t n_btn_fold_3b = add_node(PreflopNodeType::Fold, 1, n_btn_vs_3b, open_to, three_bet_to, "BTN_Fold_3Bet");
  int32_t n_3bp = add_node(PreflopNodeType::PostflopEntry, 0, n_btn_vs_3b, three_bet_to, three_bet_to, "3BP");
  int32_t n_bb_vs_4b = add_node(PreflopNodeType::Action, 1, n_btn_vs_3b, four_bet_to, three_bet_to, "BB_vs_4Bet");
  set_actions(n_btn_vs_3b, {
      {PreflopAction::Kind::Fold, open_to, n_btn_fold_3b},
      {PreflopAction::Kind::Call, three_bet_to, n_3bp},
      {PreflopAction::Kind::Raise, four_bet_to, n_bb_vs_4b},
  });

  // BB vs 4-Bet: Fold, Call (4BP), All-In / 5-Bet (100bb)
  int32_t n_bb_fold_4b = add_node(PreflopNodeType::Fold, 0, n_bb_vs_4b, four_bet_to, three_bet_to, "BB_Fold_4Bet");
  int32_t n_4bp = add_node(PreflopNodeType::PostflopEntry, 0, n_bb_vs_4b, four_bet_to, four_bet_to, "4BP");
  int32_t n_btn_vs_5b = add_node(PreflopNodeType::Action, 0, n_bb_vs_4b, four_bet_to, jam_to, "BTN_vs_5Bet");
  set_actions(n_bb_vs_4b, {
      {PreflopAction::Kind::Fold, three_bet_to, n_bb_fold_4b},
      {PreflopAction::Kind::Call, four_bet_to, n_4bp},
      {PreflopAction::Kind::AllIn, jam_to, n_btn_vs_5b},
  });

  // BTN vs 5-Bet Jam: Fold, Call All-In
  int32_t n_btn_fold_5b = add_node(PreflopNodeType::Fold, 1, n_btn_vs_5b, four_bet_to, jam_to, "BTN_Fold_5Bet");
  int32_t n_allin = add_node(PreflopNodeType::AllInShowdown, 0, n_btn_vs_5b, jam_to, jam_to, "AllIn_Showdown");
  set_actions(n_btn_vs_5b, {
      {PreflopAction::Kind::Fold, four_bet_to, n_btn_fold_5b},
      {PreflopAction::Kind::Call, jam_to, n_allin},
  });

  tree.node_edge_offset.resize(tree.action_nodes.size());
  int32_t off = 0;
  for (size_t i = 0; i < tree.action_nodes.size(); ++i) {
    tree.node_edge_offset[i] = off;
    off += tree.nodes[static_cast<size_t>(tree.action_nodes[i])].num_actions;
  }
  tree.total_action_edges = off;
  return tree;
}

std::string PreflopGameTree::action_label(const PreflopAction& a) const {
  std::ostringstream oss;
  oss.precision(1);
  oss << std::fixed;
  switch (a.kind) {
    case PreflopAction::Kind::Fold: return "Fold";
    case PreflopAction::Kind::Check: return "Check";
    case PreflopAction::Kind::Call: return (a.raise_to <= config.bb + 0.01f) ? "Limp" : "Call";
    case PreflopAction::Kind::Raise: oss << "Raise " << a.raise_to << "bb"; return oss.str();
    case PreflopAction::Kind::AllIn: oss << "AllIn " << a.raise_to << "bb"; return oss.str();
  }
  return "Action";
}

// ============================================================================
// CudaPlo4PreflopSolver Implementation
// ============================================================================

struct BoardGpuData {
  int n_riv = 0;
  int n_ranks = 0;
  int32_t* d_riv_to_pf = nullptr;
  uint32_t* d_sorted_packed = nullptr;
  int32_t* d_rank_offsets = nullptr;
};

struct CudaPlo4PreflopSolver::Impl {
  PreflopTreeConfig cfg;
  PreflopGameTree tree;
  Plo4PreflopIsoMap iso;
  int iter = 0;
  size_t total_vram = 0;
  std::chrono::steady_clock::time_point start_time;

  cudaStream_t stream = nullptr;

  uint32_t* d_packed52 = nullptr;       // [270,725]
  uint16_t* d_combo_to_canon = nullptr; // [270,725]
  uint8_t* d_canon_mult = nullptr;      // [16,432]

  // Canonical regret, cumulative strategy, and current strategy buffers
  float* d_regrets = nullptr;           // [total_action_edges * 16,432]
  float* d_cum_strat = nullptr;         // [total_action_edges * 16,432]
  float* d_cur_strat = nullptr;         // [total_action_edges * 16,432]

  // Full 270k reach & CFV scratch buffers per tree node
  std::vector<float*> d_reach[2];       // [num_nodes][270,725]
  std::vector<float*> d_cfv;            // [num_nodes][270,725]

  // Canonical action CFV scratch for DCFR updates
  float* d_action_canon_cfv = nullptr;  // [max_actions * 16,432]
  float* d_node_canon_cfv = nullptr;    // [16,432]

  // 52-card inclusion-exclusion scratch (94 KB total)
  float* d_r0 = nullptr;
  float* d_r1 = nullptr;  // [52]
  float* d_r2 = nullptr;  // [1,326]
  float* d_r3 = nullptr;  // [22,100]

  // River 47-card inclusion-exclusion scratch buffers (138 KB total)
  float* d_riv_tot_r0 = nullptr;
  float* d_riv_tot_r1 = nullptr;
  float* d_riv_tot_r2 = nullptr;
  float* d_riv_tot_r3 = nullptr;
  float* d_riv_pre_r0 = nullptr;
  float* d_riv_pre_r1 = nullptr;
  float* d_riv_pre_r2 = nullptr;
  float* d_riv_pre_r3 = nullptr;

  // Stratified 5-card board sample on GPU
  std::vector<BoardGpuData> boards;

  ~Impl() {
    auto freep = [](void* p) { if (p) cudaFree(p); };
    freep(d_packed52);
    freep(d_combo_to_canon);
    freep(d_canon_mult);
    freep(d_regrets);
    freep(d_cum_strat);
    freep(d_cur_strat);
    for (int p = 0; p < 2; ++p) for (float* ptr : d_reach[p]) freep(ptr);
    for (float* ptr : d_cfv) freep(ptr);
    freep(d_action_canon_cfv);
    freep(d_node_canon_cfv);
    freep(d_r0);
    freep(d_r1);
    freep(d_r2);
    freep(d_r3);
    freep(d_riv_tot_r0);
    freep(d_riv_tot_r1);
    freep(d_riv_tot_r2);
    freep(d_riv_tot_r3);
    freep(d_riv_pre_r0);
    freep(d_riv_pre_r1);
    freep(d_riv_pre_r2);
    freep(d_riv_pre_r3);
    for (auto& b : boards) {
      freep(b.d_riv_to_pf);
      freep(b.d_sorted_packed);
      freep(b.d_rank_offsets);
    }
    if (stream) cudaStreamDestroy(stream);
  }
};

CudaPlo4PreflopSolver::CudaPlo4PreflopSolver(const PreflopTreeConfig& cfg)
    : impl_(std::make_unique<Impl>()) {
  auto& im = *impl_;
  im.cfg = cfg;
  im.start_time = std::chrono::steady_clock::now();
  im.iso = Plo4PreflopIsoMap::build();
  im.tree = PreflopGameTree::build_hu_plo4(cfg);

  cuda_check(cudaStreamCreate(&im.stream), "create stream");

  auto alloc = [&](auto** ptr, size_t count) {
    size_t bytes = count * sizeof(**ptr);
    cuda_check(cudaMalloc(reinterpret_cast<void**>(ptr), bytes), "malloc");
    im.total_vram += bytes;
  };

  // Build packed 52-card table [270,725]
  std::vector<uint32_t> h_packed52(kNumPlo4PreflopCombos);
  for (int c3 = 3; c3 < 52; ++c3) {
    for (int c2 = 2; c2 < c3; ++c2) {
      for (int c1 = 1; c1 < c2; ++c1) {
        for (int c0 = 0; c0 < c1; ++c0) {
          h_packed52[static_cast<size_t>(colex4(c0, c1, c2, c3))] =
              static_cast<uint32_t>(c0) | (static_cast<uint32_t>(c1) << 8) |
              (static_cast<uint32_t>(c2) << 16) | (static_cast<uint32_t>(c3) << 24);
        }
      }
    }
  }

  alloc(&im.d_packed52, kNumPlo4PreflopCombos);
  alloc(&im.d_combo_to_canon, kNumPlo4PreflopCombos);
  alloc(&im.d_canon_mult, kNumPlo4CanonicalHands);
  cuda_check(cudaMemcpy(im.d_packed52, h_packed52.data(),
                        kNumPlo4PreflopCombos * sizeof(uint32_t), cudaMemcpyHostToDevice), "cp pk");
  cuda_check(cudaMemcpy(im.d_combo_to_canon, im.iso.combo_to_canon.data(),
                        kNumPlo4PreflopCombos * sizeof(uint16_t), cudaMemcpyHostToDevice), "cp c2c");
  cuda_check(cudaMemcpy(im.d_canon_mult, im.iso.canon_mult.data(),
                        kNumPlo4CanonicalHands * sizeof(uint8_t), cudaMemcpyHostToDevice), "cp mult");

  const size_t edge_elems = static_cast<size_t>(im.tree.total_action_edges) * kNumPlo4CanonicalHands;
  alloc(&im.d_regrets, edge_elems);
  alloc(&im.d_cum_strat, edge_elems);
  alloc(&im.d_cur_strat, edge_elems);
  cuda_check(cudaMemset(im.d_regrets, 0, edge_elems * sizeof(float)), "zero reg");
  cuda_check(cudaMemset(im.d_cum_strat, 0, edge_elems * sizeof(float)), "zero cum");

  const size_t num_nodes = im.tree.nodes.size();
  im.d_reach[0].resize(num_nodes, nullptr);
  im.d_reach[1].resize(num_nodes, nullptr);
  im.d_cfv.resize(num_nodes, nullptr);
  for (size_t i = 0; i < num_nodes; ++i) {
    alloc(&im.d_reach[0][i], kNumPlo4PreflopCombos);
    alloc(&im.d_reach[1][i], kNumPlo4PreflopCombos);
    alloc(&im.d_cfv[i], kNumPlo4PreflopCombos);
  }
  // Initialize root reaches to 1.0 (uniform prior over all 270,725 combos!)
  std::vector<float> ones(kNumPlo4PreflopCombos, 1.0f);
  cuda_check(cudaMemcpy(im.d_reach[0][0], ones.data(), kNumPlo4PreflopCombos * sizeof(float),
                        cudaMemcpyHostToDevice), "init r0");
  cuda_check(cudaMemcpy(im.d_reach[1][0], ones.data(), kNumPlo4PreflopCombos * sizeof(float),
                        cudaMemcpyHostToDevice), "init r1");

  alloc(&im.d_action_canon_cfv, 8 * kNumPlo4CanonicalHands);
  alloc(&im.d_node_canon_cfv, kNumPlo4CanonicalHands);

  alloc(&im.d_r0, 1);
  alloc(&im.d_r1, 52);
  alloc(&im.d_r2, 1326);
  alloc(&im.d_r3, 22100);

  alloc(&im.d_riv_tot_r0, 1);
  alloc(&im.d_riv_tot_r1, 47);
  alloc(&im.d_riv_tot_r2, 1081);
  alloc(&im.d_riv_tot_r3, 16215);
  alloc(&im.d_riv_pre_r0, 1);
  alloc(&im.d_riv_pre_r1, 47);
  alloc(&im.d_riv_pre_r2, 1081);
  alloc(&im.d_riv_pre_r3, 16215);

  // Build stratified random 5-card board sample on GPU.
  std::mt19937_64 rng(cfg.seed);
  std::array<Card, 52> deck{};
  for (int i = 0; i < 52; ++i) deck[static_cast<size_t>(i)] = static_cast<Card>(i);

  const int num_boards = std::max(8, cfg.num_board_samples);
  im.boards.resize(static_cast<size_t>(num_boards));
  for (int b = 0; b < num_boards; ++b) {
    std::shuffle(deck.begin(), deck.end(), rng);
    std::array<Card, 5> brd = {deck[0], deck[1], deck[2], deck[3], deck[4]};
    RiverBoardTable tbl = RiverBoardTable::build(brd);
    SortedRiverHands hands = build_plo4_river_hands(tbl);

    std::vector<int32_t> riv_to_pf(static_cast<size_t>(hands.num_combos));
    for (int s = 0; s < hands.num_combos; ++s) {
      uint32_t pk = hands.sorted_packed[static_cast<size_t>(s)];
      int g0 = tbl.local_to_card[pk & 0xFF];
      int g1 = tbl.local_to_card[(pk >> 8) & 0xFF];
      int g2 = tbl.local_to_card[(pk >> 16) & 0xFF];
      int g3 = tbl.local_to_card[(pk >> 24) & 0xFF];
      sort4(g0, g1, g2, g3);
      riv_to_pf[static_cast<size_t>(s)] = colex4(g0, g1, g2, g3);
    }

    auto& bd = im.boards[static_cast<size_t>(b)];
    bd.n_riv = hands.num_combos;
    bd.n_ranks = hands.num_ranks;
    alloc(&bd.d_riv_to_pf, static_cast<size_t>(bd.n_riv));
    alloc(&bd.d_sorted_packed, static_cast<size_t>(bd.n_riv));
    alloc(&bd.d_rank_offsets, static_cast<size_t>(bd.n_ranks + 1));
    cuda_check(cudaMemcpy(bd.d_riv_to_pf, riv_to_pf.data(),
                          static_cast<size_t>(bd.n_riv) * sizeof(int32_t), cudaMemcpyHostToDevice), "cp r2p");
    cuda_check(cudaMemcpy(bd.d_sorted_packed, hands.sorted_packed.data(),
                          static_cast<size_t>(bd.n_riv) * sizeof(uint32_t), cudaMemcpyHostToDevice), "cp spk");
    cuda_check(cudaMemcpy(bd.d_rank_offsets, hands.rank_offsets.data(),
                          static_cast<size_t>(bd.n_ranks + 1) * sizeof(int32_t), cudaMemcpyHostToDevice), "cp roff");
  }
}

CudaPlo4PreflopSolver::~CudaPlo4PreflopSolver() = default;

void CudaPlo4PreflopSolver::step(int num_iterations) {
  auto& im = *impl_;
  const int n_pf = kNumPlo4PreflopCombos;
  const int n_c = kNumPlo4CanonicalHands;
  const int blk_pf = (n_pf + 255) / 256;
  const int blk_c = (n_c + 255) / 256;
  const int num_boards = static_cast<int>(im.boards.size());
  const int batch_boards = std::min(num_boards, 8);  // 8 exact 5-card runouts per iteration

  for (int it = 0; it < num_iterations; ++it) {
    im.iter++;
    const float t = static_cast<float>(im.iter);
    const float pos_disc = std::pow(t, 1.5f) / (std::pow(t, 1.5f) + 1.0f);
    const float neg_disc = 0.0f;  // DCFR (alpha=1.5, beta=0, gamma=2.0)
    const float strat_w = t * t;

    // Alternating traverser DCFR (traverser = 0: SB/BTN, traverser = 1: BB)
    for (int trav = 0; trav < 2; ++trav) {
      const int opp = 1 - trav;

      // 1. Compute current strategies for all action nodes (16,432 canonical hands)
      for (size_t aid = 0; aid < im.tree.action_nodes.size(); ++aid) {
        const auto& node = im.tree.nodes[static_cast<size_t>(im.tree.action_nodes[aid])];
        size_t off = static_cast<size_t>(im.tree.node_edge_offset[aid]) * n_c;
        k_regret_matching_canon<<<blk_c, 256, 0, im.stream>>>(
            im.d_regrets + off, node.num_actions, n_c, im.d_cur_strat + off);
      }

      // 2. Forward reach propagation (top-down topological order)
      for (size_t nid = 0; nid < im.tree.nodes.size(); ++nid) {
        const auto& node = im.tree.nodes[nid];
        if (node.type != PreflopNodeType::Action) continue;
        size_t edge_off = static_cast<size_t>(im.tree.node_edge_offset[static_cast<size_t>(node.action_node_id)]);
        for (int a = 0; a < node.num_actions; ++a) {
          int32_t child = im.tree.actions[static_cast<size_t>(node.action_offset + a)].child;
          if (node.player == 0) {
            k_mul_reach_canon<<<blk_pf, 256, 0, im.stream>>>(
                im.d_reach[0][nid], im.d_cur_strat + (edge_off + a) * n_c,
                im.d_combo_to_canon, n_pf, im.d_reach[0][static_cast<size_t>(child)]);
            cuda_check(cudaMemcpyAsync(im.d_reach[1][static_cast<size_t>(child)],
                                       im.d_reach[1][nid], n_pf * sizeof(float),
                                       cudaMemcpyDeviceToDevice, im.stream), "cp r1");
          } else {
            cuda_check(cudaMemcpyAsync(im.d_reach[0][static_cast<size_t>(child)],
                                       im.d_reach[0][nid], n_pf * sizeof(float),
                                       cudaMemcpyDeviceToDevice, im.stream), "cp r0");
            k_mul_reach_canon<<<blk_pf, 256, 0, im.stream>>>(
                im.d_reach[1][nid], im.d_cur_strat + (edge_off + a) * n_c,
                im.d_combo_to_canon, n_pf, im.d_reach[1][static_cast<size_t>(child)]);
          }
        }
      }

      // 3. Evaluate all Fold terminals via exact 52-card 4-card inclusion-exclusion
      for (int32_t fnid : im.tree.fold_nodes) {
        const auto& node = im.tree.nodes[static_cast<size_t>(fnid)];
        cuda_check(cudaMemsetAsync(im.d_r0, 0, sizeof(float), im.stream), "z r0");
        cuda_check(cudaMemsetAsync(im.d_r1, 0, 52 * sizeof(float), im.stream), "z r1");
        cuda_check(cudaMemsetAsync(im.d_r2, 0, 1326 * sizeof(float), im.stream), "z r2");
        cuda_check(cudaMemsetAsync(im.d_r3, 0, 22100 * sizeof(float), im.stream), "z r3");

        k_pf_accum_ie52<<<blk_pf, 256, 0, im.stream>>>(
            im.d_packed52, im.d_reach[opp][static_cast<size_t>(fnid)], n_pf,
            im.d_r0, im.d_r1, im.d_r2, im.d_r3);

        // Net chips won/lost relative to starting stack
        float payoff = (node.player == trav) ? node.invested[opp] : -node.invested[trav];
        k_pf_fold_cfv<<<blk_pf, 256, 0, im.stream>>>(
            im.d_packed52, im.d_reach[opp][static_cast<size_t>(fnid)],
            im.d_r0, im.d_r1, im.d_r2, im.d_r3, n_pf, payoff,
            im.d_cfv[static_cast<size_t>(fnid)]);
      }

      // 4. Evaluate Showdown & PostflopEntry terminals across rotating batch of exact 5-card boards
      // Unbiased Horvitz-Thompson board-sampling weight:
      // Each random 5-card board from 52 cards misses a given disjoint (hero, opp) 8-card pair with
      // exact probability C(44, 5) / C(52, 5) = 1,086,008 / 2,598,960. Dividing by this puts
      // Showdown/PostflopEntry CFVs on the exact same scale as 52-card Fold CFVs!
      constexpr float kBoardInclusionInv = 2598960.0f / 1086008.0f;
      const float board_w = kBoardInclusionInv / static_cast<float>(batch_boards);
      const int b_start = ((im.iter - 1) * batch_boards) % num_boards;

      for (int32_t snid : im.tree.showdown_nodes) {
        const auto& node = im.tree.nodes[static_cast<size_t>(snid)];
        cuda_check(cudaMemsetAsync(im.d_cfv[static_cast<size_t>(snid)], 0,
                                   n_pf * sizeof(float), im.stream), "z sd cfv");

        float net_pot = node.pot;
        float ip_shift = 0.0f;
        if (node.type == PreflopNodeType::PostflopEntry) {
          float rake = std::min(im.cfg.rake_cap, node.pot * im.cfg.rake_rate);
          net_pot = std::max(0.0f, node.pot - rake);
          float eff_rem = std::max(0.0f, im.cfg.effective_stack - node.invested[0]);
          float spr = (node.pot > 1e-3f) ? (eff_rem / node.pot) : 0.0f;
          ip_shift = im.cfg.ip_realization_bonus * (spr / (spr + 4.0f));
        }

        // Player 0 = SB/BTN (IP postflop), Player 1 = BB (OOP postflop)
        float shift_for_trav = (trav == 0) ? ip_shift : -ip_shift;
        float win_mult = net_pot;
        float base_mult = shift_for_trav * net_pot - node.invested[trav];

        for (int bi = 0; bi < batch_boards; ++bi) {
          const auto& bd = im.boards[static_cast<size_t>((b_start + bi) % num_boards)];
          k_riv_ie47_showdown_scatter<<<1, 256, 0, im.stream>>>(
              bd.d_riv_to_pf, bd.d_sorted_packed, bd.d_rank_offsets, bd.n_riv, bd.n_ranks,
              im.d_reach[opp][static_cast<size_t>(snid)],
              im.d_riv_tot_r0, im.d_riv_tot_r1, im.d_riv_tot_r2, im.d_riv_tot_r3,
              im.d_riv_pre_r0, im.d_riv_pre_r1, im.d_riv_pre_r2, im.d_riv_pre_r3,
              win_mult, base_mult, board_w, im.d_cfv[static_cast<size_t>(snid)]);
        }
      }

      // 5. Backward pass (bottom-up): update canonical DCFR regrets at traverser's nodes
      for (int nid = static_cast<int>(im.tree.nodes.size()) - 1; nid >= 0; --nid) {
        const auto& node = im.tree.nodes[static_cast<size_t>(nid)];
        if (node.type != PreflopNodeType::Action) continue;
        size_t edge_off =
            static_cast<size_t>(im.tree.node_edge_offset[static_cast<size_t>(node.action_node_id)]);

        if (node.player == trav) {
          cuda_check(cudaMemsetAsync(im.d_action_canon_cfv, 0,
                                     static_cast<size_t>(node.num_actions) * n_c * sizeof(float),
                                     im.stream), "z acfv");
          for (int a = 0; a < node.num_actions; ++a) {
            int32_t child = im.tree.actions[static_cast<size_t>(node.action_offset + a)].child;
            k_scatter_cfv_to_canon<<<blk_pf, 256, 0, im.stream>>>(
                im.d_cfv[static_cast<size_t>(child)], im.d_combo_to_canon, n_pf,
                im.d_action_canon_cfv + static_cast<size_t>(a) * n_c);
          }

          k_dcfr_update_canon<<<blk_c, 256, 0, im.stream>>>(
              im.d_regrets + edge_off * n_c, im.d_cum_strat + edge_off * n_c,
              im.d_cur_strat + edge_off * n_c, im.d_action_canon_cfv, im.d_canon_mult,
              node.num_actions, n_c, pos_disc, neg_disc, strat_w, im.d_node_canon_cfv);

          k_expand_canon_cfv<<<blk_pf, 256, 0, im.stream>>>(
              im.d_node_canon_cfv, im.d_combo_to_canon, n_pf, im.d_cfv[static_cast<size_t>(nid)]);
        } else {
          // Opponent node: sum child CFVs (opponent's strategy was already multiplied in forward pass!)
          cuda_check(cudaMemsetAsync(im.d_cfv[static_cast<size_t>(nid)], 0,
                                     n_pf * sizeof(float), im.stream), "z ocfv");
          for (int a = 0; a < node.num_actions; ++a) {
            int32_t child = im.tree.actions[static_cast<size_t>(node.action_offset + a)].child;
            k_add_pf_cfv<<<blk_pf, 256, 0, im.stream>>>(
                im.d_cfv[static_cast<size_t>(nid)], im.d_cfv[static_cast<size_t>(child)], n_pf);
          }
        }
      }
    }
  }
}

void CudaPlo4PreflopSolver::sync() {
  cuda_check(cudaStreamSynchronize(impl_->stream), "sync preflop");
}

const PreflopGameTree& CudaPlo4PreflopSolver::tree() const noexcept { return impl_->tree; }
const Plo4PreflopIsoMap& CudaPlo4PreflopSolver::iso_map() const noexcept { return impl_->iso; }
int CudaPlo4PreflopSolver::iteration() const noexcept { return impl_->iter; }
size_t CudaPlo4PreflopSolver::vram_bytes() const noexcept { return impl_->total_vram; }

std::vector<float> CudaPlo4PreflopSolver::get_canonical_average_strategy() const {
  const auto& im = *impl_;
  cuda_check(cudaStreamSynchronize(im.stream), "sync avg");
  const int n_c = kNumPlo4CanonicalHands;
  const size_t total = static_cast<size_t>(im.tree.total_action_edges) * n_c;
  std::vector<float> cum(total);
  cuda_check(cudaMemcpy(cum.data(), im.d_cum_strat, total * sizeof(float), cudaMemcpyDeviceToHost),
             "dl cum");
  std::vector<float> avg(total, 0.0f);
  for (size_t aid = 0; aid < im.tree.action_nodes.size(); ++aid) {
    const auto& node = im.tree.nodes[static_cast<size_t>(im.tree.action_nodes[aid])];
    const int na = node.num_actions;
    const size_t base = static_cast<size_t>(im.tree.node_edge_offset[aid]) * n_c;
    const float inv_a = 1.0f / static_cast<float>(na);
    for (int c = 0; c < n_c; ++c) {
      float sum = 0.0f;
      for (int a = 0; a < na; ++a) sum += cum[base + static_cast<size_t>(a) * n_c + c];
      if (sum > 1e-20f) {
        for (int a = 0; a < na; ++a)
          avg[base + static_cast<size_t>(a) * n_c + c] =
              cum[base + static_cast<size_t>(a) * n_c + c] / sum;
      } else {
        for (int a = 0; a < na; ++a) avg[base + static_cast<size_t>(a) * n_c + c] = inv_a;
      }
    }
  }
  return avg;
}

std::vector<float> CudaPlo4PreflopSolver::extract_node_action_range_270k(int32_t action_node_id,
                                                                         int action_idx) const {
  const auto& im = *impl_;
  auto avg = get_canonical_average_strategy();
  const int n_c = kNumPlo4CanonicalHands;
  const int32_t target_nid = im.tree.action_nodes[static_cast<size_t>(action_node_id)];
  const int actor = im.tree.nodes[static_cast<size_t>(target_nid)].player;

  // Walk path from root to target_nid to accumulate hero's canonical reach.
  std::vector<int32_t> path;
  for (int32_t cur = target_nid; cur != 0; cur = im.tree.nodes[static_cast<size_t>(cur)].parent) {
    path.push_back(cur);
  }
  std::reverse(path.begin(), path.end());

  std::vector<float> reach_c(n_c, 1.0f);
  int32_t cur = 0;
  for (int32_t nxt : path) {
    const auto& node = im.tree.nodes[static_cast<size_t>(cur)];
    int chosen = -1;
    for (int a = 0; a < node.num_actions; ++a) {
      if (im.tree.actions[static_cast<size_t>(node.action_offset + a)].child == nxt) {
        chosen = a;
        break;
      }
    }
    if (node.player == actor && chosen >= 0) {
      size_t off = static_cast<size_t>(im.tree.node_edge_offset[static_cast<size_t>(node.action_node_id)] + chosen) * n_c;
      for (int c = 0; c < n_c; ++c) reach_c[static_cast<size_t>(c)] *= avg[off + c];
    }
    cur = nxt;
  }

  size_t off = static_cast<size_t>(im.tree.node_edge_offset[static_cast<size_t>(action_node_id)] + action_idx) * n_c;
  for (int c = 0; c < n_c; ++c) reach_c[static_cast<size_t>(c)] *= avg[off + c];

  std::vector<float> out(kNumPlo4PreflopCombos);
  for (int h = 0; h < kNumPlo4PreflopCombos; ++h) {
    out[static_cast<size_t>(h)] = reach_c[im.iso.combo_to_canon[static_cast<size_t>(h)]];
  }
  return out;
}

void CudaPlo4PreflopSolver::extract_postflop_ranges_270k(int32_t postflop_tree_node_id,
                                                         std::vector<float>& out_oop_bb,
                                                         std::vector<float>& out_ip_btn) const {
  const auto& im = *impl_;
  auto avg = get_canonical_average_strategy();
  const int n_c = kNumPlo4CanonicalHands;

  std::vector<int32_t> path;
  for (int32_t cur = postflop_tree_node_id; cur != 0;
       cur = im.tree.nodes[static_cast<size_t>(cur)].parent) {
    path.push_back(cur);
  }
  std::reverse(path.begin(), path.end());

  std::vector<float> rc[2] = {std::vector<float>(n_c, 1.0f), std::vector<float>(n_c, 1.0f)};
  int32_t cur = 0;
  for (int32_t nxt : path) {
    const auto& node = im.tree.nodes[static_cast<size_t>(cur)];
    int chosen = -1;
    for (int a = 0; a < node.num_actions; ++a) {
      if (im.tree.actions[static_cast<size_t>(node.action_offset + a)].child == nxt) {
        chosen = a;
        break;
      }
    }
    if (chosen >= 0) {
      size_t off = static_cast<size_t>(im.tree.node_edge_offset[static_cast<size_t>(node.action_node_id)] + chosen) * n_c;
      for (int c = 0; c < n_c; ++c) rc[node.player][static_cast<size_t>(c)] *= avg[off + c];
    }
    cur = nxt;
  }

  out_ip_btn.resize(kNumPlo4PreflopCombos);
  out_oop_bb.resize(kNumPlo4PreflopCombos);
  for (int h = 0; h < kNumPlo4PreflopCombos; ++h) {
    uint16_t cid = im.iso.combo_to_canon[static_cast<size_t>(h)];
    out_ip_btn[static_cast<size_t>(h)] = rc[0][cid];
    out_oop_bb[static_cast<size_t>(h)] = rc[1][cid];
  }
}

PreflopSolveStats CudaPlo4PreflopSolver::compute_stats() const {
  const auto& im = *impl_;
  PreflopSolveStats st;
  st.iteration = im.iter;
  st.elapsed_ms = std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - im.start_time)
                      .count();
  st.vram_bytes = im.total_vram;
  return st;
}

}  // namespace solver
