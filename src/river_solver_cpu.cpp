#include "solver_engine/river_solver.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <functional>

#include "solver_engine/showdown.hpp"

namespace solver {
namespace {

inline int32_t fast_colex2(int c0, int c1) noexcept {
  return c0 + ((c1 * (c1 - 1)) >> 1);
}

inline int32_t fast_colex3(int c0, int c1, int c2) noexcept {
  return c0 + ((c1 * (c1 - 1)) >> 1) + ((c2 * (c2 - 1) * (c2 - 2)) / 6);
}

void eval_terminal_fold_cpu(const TreeNode& node, int traverser, float initial_pot,
                            const SortedRiverHands& hands,
                            const float* opp_reach,
                            float* out_cfv,
                            std::span<float> tmp_disjoint) {
  disjoint_reach_cpu(hands, {opp_reach, static_cast<size_t>(hands.num_combos)}, tmp_disjoint);
  const float payoff =
      (node.player == traverser) ? (initial_pot + node.invested[1 - traverser])
                                 : (-node.invested[traverser]);
  const int n = hands.num_combos;
  for (int h = 0; h < n; ++h) {
    out_cfv[h] = payoff * tmp_disjoint[h];
  }
}

void eval_terminal_showdown_cpu(const TreeNode& node, float initial_pot,
                                const SortedRiverHands& hands,
                                const float* opp_reach,
                                float* out_cfv,
                                std::span<float> tmp_disjoint) {
  const int n = hands.num_combos;
  showdown_cpu(hands, {opp_reach, static_cast<size_t>(n)},
               {out_cfv, static_cast<size_t>(n)}, tmp_disjoint);
  // At showdown invested[0] == invested[1] == B.
  // Payoff = ((P0 - rake)/2) * D_all + ((P0 - rake)/2 + B) * (W - L)
  const float half_net_pot = 0.5f * (initial_pot - node.rake);
  const float half_total_net = half_net_pot + node.invested[0];
  for (int h = 0; h < n; ++h) {
    out_cfv[h] = half_net_pot * tmp_disjoint[h] + half_total_net * out_cfv[h];
  }
}

// Recursive exact Best Response traversal for player `br_player`.
void best_response_traverse(const GameTree& tree, int32_t node_id, int br_player,
                            const SortedRiverHands& hands,
                            std::span<const float> avg_strategy,
                            const float* opp_reach,
                            float* out_ev,
                            std::span<float> tmp_disjoint) {
  const TreeNode& node = tree.nodes[node_id];
  const int n = hands.num_combos;

  if (node.type == NodeType::Fold) {
    eval_terminal_fold_cpu(node, br_player, tree.config.initial_pot, hands, opp_reach, out_ev,
                           tmp_disjoint);
    return;
  }
  if (node.type == NodeType::Showdown) {
    eval_terminal_showdown_cpu(node, tree.config.initial_pot, hands, opp_reach, out_ev,
                               tmp_disjoint);
    return;
  }

  const int num_a = node.num_actions;
  std::vector<float> child_ev(n);

  if (node.player == br_player) {
    // Best-responder takes max EV action per hand.
    for (int a = 0; a < num_a; ++a) {
      int32_t child = tree.actions[node.action_offset + a].child;
      best_response_traverse(tree, child, br_player, hands, avg_strategy, opp_reach,
                             child_ev.data(), tmp_disjoint);
      if (a == 0) {
        std::memcpy(out_ev, child_ev.data(), n * sizeof(float));
      } else {
        for (int h = 0; h < n; ++h) {
          if (child_ev[h] > out_ev[h]) out_ev[h] = child_ev[h];
        }
      }
    }
  } else {
    // Opponent plays avg_strategy; sum EVs across opponent's actions.
    std::memset(out_ev, 0, n * sizeof(float));
    std::vector<float> child_opp(n);
    const int32_t edge_off = tree.node_edge_offset[node.action_node_id];
    for (int a = 0; a < num_a; ++a) {
      const float* strat = avg_strategy.data() + static_cast<size_t>(edge_off + a) * n;
      for (int h = 0; h < n; ++h) child_opp[h] = opp_reach[h] * strat[h];
      int32_t child = tree.actions[node.action_offset + a].child;
      best_response_traverse(tree, child, br_player, hands, avg_strategy, child_opp.data(),
                             child_ev.data(), tmp_disjoint);
      for (int h = 0; h < n; ++h) out_ev[h] += child_ev[h];
    }
  }
}

}  // namespace

void disjoint_reach_cpu(const SortedRiverHands& hands,
                        std::span<const float> opp_sorted,
                        std::span<float> out_disjoint) {
  const int n = hands.num_combos;
  const uint32_t* __restrict__ packed = hands.sorted_packed.data();

  if (hands.k == 2) {
    double r0 = 0.0;
    std::array<double, kRiverRemaining> r1{};
    for (int s = 0; s < n; ++s) {
      const double w = static_cast<double>(opp_sorted[s]);
      if (w == 0.0) continue;
      const uint32_t p = packed[s];
      r0 += w;
      r1[p & 0xFF] += w;
      r1[(p >> 8) & 0xFF] += w;
    }
    for (int s = 0; s < n; ++s) {
      const uint32_t p = packed[s];
      const double d = r0 - r1[p & 0xFF] - r1[(p >> 8) & 0xFF] + static_cast<double>(opp_sorted[s]);
      out_disjoint[s] = static_cast<float>(d);
    }
    return;
  }

  if (hands.k == 5) {
    constexpr int kR2Size = choose(kRiverRemaining, 2);
    constexpr int kR3Size = choose(kRiverRemaining, 3);
    constexpr int kR4Size = choose(kRiverRemaining, 4);
    double r0 = 0.0;
    std::array<double, kRiverRemaining> r1{};
    std::vector<double> r2(kR2Size, 0.0);
    std::vector<double> r3(kR3Size, 0.0);
    std::vector<double> r4(kR4Size, 0.0);

    for (int s = 0; s < n; ++s) {
      const double w = static_cast<double>(opp_sorted[s]);
      if (w == 0.0) continue;
      const uint32_t p = packed[s];
      const int c0 = p & 63, c1 = (p >> 6) & 63, c2 = (p >> 12) & 63,
                c3 = (p >> 18) & 63, c4 = (p >> 24) & 63;
      r0 += w;
      r1[c0] += w; r1[c1] += w; r1[c2] += w; r1[c3] += w; r1[c4] += w;
      r2[fast_colex2(c0, c1)] += w; r2[fast_colex2(c0, c2)] += w; r2[fast_colex2(c0, c3)] += w;
      r2[fast_colex2(c0, c4)] += w; r2[fast_colex2(c1, c2)] += w; r2[fast_colex2(c1, c3)] += w;
      r2[fast_colex2(c1, c4)] += w; r2[fast_colex2(c2, c3)] += w; r2[fast_colex2(c2, c4)] += w;
      r2[fast_colex2(c3, c4)] += w;
      r3[fast_colex3(c0, c1, c2)] += w; r3[fast_colex3(c0, c1, c3)] += w; r3[fast_colex3(c0, c1, c4)] += w;
      r3[fast_colex3(c0, c2, c3)] += w; r3[fast_colex3(c0, c2, c4)] += w; r3[fast_colex3(c0, c3, c4)] += w;
      r3[fast_colex3(c1, c2, c3)] += w; r3[fast_colex3(c1, c2, c4)] += w; r3[fast_colex3(c1, c3, c4)] += w;
      r3[fast_colex3(c2, c3, c4)] += w;
      r4[colex4(c0, c1, c2, c3)] += w; r4[colex4(c0, c1, c2, c4)] += w;
      r4[colex4(c0, c1, c3, c4)] += w; r4[colex4(c0, c2, c3, c4)] += w;
      r4[colex4(c1, c2, c3, c4)] += w;
    }

    for (int s = 0; s < n; ++s) {
      const uint32_t p = packed[s];
      const int c0 = p & 63, c1 = (p >> 6) & 63, c2 = (p >> 12) & 63,
                c3 = (p >> 18) & 63, c4 = (p >> 24) & 63;
      const double s1 = r1[c0] + r1[c1] + r1[c2] + r1[c3] + r1[c4];
      const double s2 = r2[fast_colex2(c0, c1)] + r2[fast_colex2(c0, c2)] + r2[fast_colex2(c0, c3)] +
                        r2[fast_colex2(c0, c4)] + r2[fast_colex2(c1, c2)] + r2[fast_colex2(c1, c3)] +
                        r2[fast_colex2(c1, c4)] + r2[fast_colex2(c2, c3)] + r2[fast_colex2(c2, c4)] +
                        r2[fast_colex2(c3, c4)];
      const double s3 = r3[fast_colex3(c0, c1, c2)] + r3[fast_colex3(c0, c1, c3)] + r3[fast_colex3(c0, c1, c4)] +
                        r3[fast_colex3(c0, c2, c3)] + r3[fast_colex3(c0, c2, c4)] + r3[fast_colex3(c0, c3, c4)] +
                        r3[fast_colex3(c1, c2, c3)] + r3[fast_colex3(c1, c2, c4)] + r3[fast_colex3(c1, c3, c4)] +
                        r3[fast_colex3(c2, c3, c4)];
      const double s4 = r4[colex4(c0, c1, c2, c3)] + r4[colex4(c0, c1, c2, c4)] +
                        r4[colex4(c0, c1, c3, c4)] + r4[colex4(c0, c2, c3, c4)] +
                        r4[colex4(c1, c2, c3, c4)];
      out_disjoint[s] = static_cast<float>(r0 - s1 + s2 - s3 + s4 - static_cast<double>(opp_sorted[s]));
    }
    return;
  }

  constexpr int kR2Size = choose(kRiverRemaining, 2);
  constexpr int kR3Size = choose(kRiverRemaining, 3);
  double r0 = 0.0;
  std::array<double, kRiverRemaining> r1{};
  std::vector<double> r2(kR2Size, 0.0);
  std::vector<double> r3(kR3Size, 0.0);

  for (int s = 0; s < n; ++s) {
    const double w = static_cast<double>(opp_sorted[s]);
    if (w == 0.0) continue;
    const uint32_t p = packed[s];
    const int c0 = p & 0xFF;
    const int c1 = (p >> 8) & 0xFF;
    const int c2 = (p >> 16) & 0xFF;
    const int c3 = (p >> 24) & 0xFF;

    r0 += w;
    r1[c0] += w;
    r1[c1] += w;
    r1[c2] += w;
    r1[c3] += w;
    r2[fast_colex2(c0, c1)] += w;
    r2[fast_colex2(c0, c2)] += w;
    r2[fast_colex2(c0, c3)] += w;
    r2[fast_colex2(c1, c2)] += w;
    r2[fast_colex2(c1, c3)] += w;
    r2[fast_colex2(c2, c3)] += w;
    r3[fast_colex3(c0, c1, c2)] += w;
    r3[fast_colex3(c0, c1, c3)] += w;
    r3[fast_colex3(c0, c2, c3)] += w;
    r3[fast_colex3(c1, c2, c3)] += w;
  }

  for (int s = 0; s < n; ++s) {
    const uint32_t p = packed[s];
    const int c0 = p & 0xFF;
    const int c1 = (p >> 8) & 0xFF;
    const int c2 = (p >> 16) & 0xFF;
    const int c3 = (p >> 24) & 0xFF;
    const double s1 = r1[c0] + r1[c1] + r1[c2] + r1[c3];
    const double s2 = r2[fast_colex2(c0, c1)] + r2[fast_colex2(c0, c2)] +
                      r2[fast_colex2(c0, c3)] + r2[fast_colex2(c1, c2)] +
                      r2[fast_colex2(c1, c3)] + r2[fast_colex2(c2, c3)];
    const double s3 = r3[fast_colex3(c0, c1, c2)] + r3[fast_colex3(c0, c1, c3)] +
                      r3[fast_colex3(c0, c2, c3)] + r3[fast_colex3(c1, c2, c3)];
    out_disjoint[s] = static_cast<float>(r0 - s1 + s2 - s3 + static_cast<double>(opp_sorted[s]));
  }
}

ExploitabilityResult compute_river_exploitability(
    const GameTree& tree,
    const SortedRiverHands& hands,
    std::span<const float> oop_init_sorted,
    std::span<const float> ip_init_sorted,
    std::span<const float> avg_strategy) {
  const int n = hands.num_combos;
  std::vector<float> tmp_disjoint(n);

  // Total probability mass Z of valid disjoint (OOP, IP) pairs at root.
  disjoint_reach_cpu(hands, ip_init_sorted, tmp_disjoint);
  double z = 0.0;
  for (int h = 0; h < n; ++h) {
    z += static_cast<double>(oop_init_sorted[h]) * static_cast<double>(tmp_disjoint[h]);
  }

  std::vector<float> oop_ev(n), ip_ev(n);
  best_response_traverse(tree, 0, 0, hands, avg_strategy, ip_init_sorted.data(),
                         oop_ev.data(), tmp_disjoint);
  best_response_traverse(tree, 0, 1, hands, avg_strategy, oop_init_sorted.data(),
                         ip_ev.data(), tmp_disjoint);

  double oop_tot = 0.0, ip_tot = 0.0;
  for (int h = 0; h < n; ++h) {
    oop_tot += static_cast<double>(oop_init_sorted[h]) * static_cast<double>(oop_ev[h]);
    ip_tot += static_cast<double>(ip_init_sorted[h]) * static_cast<double>(ip_ev[h]);
  }

  ExploitabilityResult res{};
  res.oop_br_ev = oop_tot / z;
  res.ip_br_ev = ip_tot / z;
  const double pot = static_cast<double>(tree.config.initial_pot);
  res.exploitability = 0.5 * (res.oop_br_ev + res.ip_br_ev - pot);
  res.exploitability_pct = 100.0 * res.exploitability / pot;
  return res;
}

RiverActionEvResult compute_river_action_evs(
    const GameTree& tree,
    const SortedRiverHands& hands,
    std::span<const float> oop_init_sorted,
    std::span<const float> ip_init_sorted,
    std::span<const float> avg_strategy) {
  const int n = hands.num_combos;
  RiverActionEvResult res;
  res.action_ev.assign(static_cast<size_t>(tree.total_action_edges) * n, 0.0f);
  res.node_ev.assign(static_cast<size_t>(tree.action_nodes.size()) * n, 0.0f);
  res.hero_reach.assign(static_cast<size_t>(tree.action_nodes.size()) * n, 0.0f);

  std::vector<float> tmp_disjoint(n);

  std::function<void(int32_t, int, const float*, const float*, float*)> eval_node =
      [&](int32_t nid, int traverser, const float* oop_r, const float* ip_r, float* out_cfv) {
        const TreeNode& node = tree.nodes[nid];
        const float* opp_r = (traverser == 0) ? ip_r : oop_r;
        const float* hero_r = (traverser == 0) ? oop_r : ip_r;

        if (node.type == NodeType::Fold) {
          eval_terminal_fold_cpu(node, traverser, tree.config.initial_pot, hands, opp_r,
                                 out_cfv, tmp_disjoint);
          return;
        }
        if (node.type == NodeType::Showdown) {
          eval_terminal_showdown_cpu(node, tree.config.initial_pot, hands, opp_r,
                                     out_cfv, tmp_disjoint);
          return;
        }

        const int num_a = node.num_actions;
        const int32_t aid = node.action_node_id;
        const size_t edge_base = static_cast<size_t>(tree.node_edge_offset[aid]) * n;

        if (node.player == traverser) {
          // Compute disjoint opponent reach arriving at this node for conditional EV normalization.
          std::vector<float> opp_disj_node(n);
          disjoint_reach_cpu(hands, {opp_r, static_cast<size_t>(n)}, opp_disj_node);

          std::memcpy(res.hero_reach.data() + static_cast<size_t>(aid) * n, hero_r,
                      n * sizeof(float));

          std::vector<float> child_cfv(n);
          std::vector<float> child_hero(n);
          std::memset(out_cfv, 0, n * sizeof(float));

          for (int a = 0; a < num_a; ++a) {
            const float* sa = avg_strategy.data() + edge_base + static_cast<size_t>(a) * n;
            for (int h = 0; h < n; ++h) child_hero[h] = hero_r[h] * sa[h];
            int32_t child = tree.actions[node.action_offset + a].child;
            if (traverser == 0) {
              eval_node(child, traverser, child_hero.data(), ip_r, child_cfv.data());
            } else {
              eval_node(child, traverser, oop_r, child_hero.data(), child_cfv.data());
            }

            float* aev_dst = res.action_ev.data() + edge_base + static_cast<size_t>(a) * n;
            for (int h = 0; h < n; ++h) {
              out_cfv[h] += sa[h] * child_cfv[h];
              aev_dst[h] = (opp_disj_node[h] > 1e-20f) ? (child_cfv[h] / opp_disj_node[h]) : 0.0f;
            }
          }

          float* nev_dst = res.node_ev.data() + static_cast<size_t>(aid) * n;
          for (int h = 0; h < n; ++h) {
            nev_dst[h] = (opp_disj_node[h] > 1e-20f) ? (out_cfv[h] / opp_disj_node[h]) : 0.0f;
          }
        } else {
          std::memset(out_cfv, 0, n * sizeof(float));
          std::vector<float> child_opp(n);
          std::vector<float> child_cfv(n);
          for (int a = 0; a < num_a; ++a) {
            const float* sa = avg_strategy.data() + edge_base + static_cast<size_t>(a) * n;
            for (int h = 0; h < n; ++h) child_opp[h] = opp_r[h] * sa[h];
            int32_t child = tree.actions[node.action_offset + a].child;
            if (traverser == 0) {
              eval_node(child, traverser, oop_r, child_opp.data(), child_cfv.data());
            } else {
              eval_node(child, traverser, child_opp.data(), ip_r, child_cfv.data());
            }
            for (int h = 0; h < n; ++h) out_cfv[h] += child_cfv[h];
          }
        }
      };

  std::vector<float> root_cfv(n);
  eval_node(0, 0, oop_init_sorted.data(), ip_init_sorted.data(), root_cfv.data());
  eval_node(0, 1, oop_init_sorted.data(), ip_init_sorted.data(), root_cfv.data());
  return res;
}

CpuRiverSolver::CpuRiverSolver(const GameTree& tree,
                               const SortedRiverHands& hands,
                               std::span<const float> oop_init_sorted,
                               std::span<const float> ip_init_sorted)
    : tree_(tree), hands_(hands), n_(hands.num_combos) {
  init_reach_[0].assign(oop_init_sorted.begin(), oop_init_sorted.end());
  init_reach_[1].assign(ip_init_sorted.begin(), ip_init_sorted.end());

  const size_t total = static_cast<size_t>(tree_.total_action_edges) * n_;
  regrets_.assign(total, 0.0f);
  last_inst_reg_.assign(total, 0.0f);
  cum_strategy_.assign(total, 0.0f);
  locks_.resize(tree_.action_nodes.size());

  tmp_strat_.resize(total);
  tmp_reach_.resize(static_cast<size_t>(tree_.action_nodes.size()) * n_);
  tmp_cfv_.resize(static_cast<size_t>(tree_.action_nodes.size()) * n_);
  tmp_disjoint_.resize(n_);
}

void CpuRiverSolver::set_node_lock(const NodeLock& lock) {
  assert(lock.action_node_id >= 0 && lock.action_node_id < static_cast<int32_t>(locks_.size()));
  locks_[lock.action_node_id] = lock;
}

void CpuRiverSolver::traverse(int32_t node_id, int traverser,
                              const float* oop_reach, const float* ip_reach,
                              float* out_cfv) {
  const TreeNode& node = tree_.nodes[node_id];
  const float* opp_reach = (traverser == 0) ? ip_reach : oop_reach;

  if (node.type == NodeType::Fold) {
    eval_terminal_fold_cpu(node, traverser, tree_.config.initial_pot, hands_, opp_reach,
                           out_cfv, tmp_disjoint_);
    return;
  }
  if (node.type == NodeType::Showdown) {
    eval_terminal_showdown_cpu(node, tree_.config.initial_pot, hands_, opp_reach,
                               out_cfv, tmp_disjoint_);
    return;
  }

  const int num_a = node.num_actions;
  const int32_t aid = node.action_node_id;
  const size_t base = static_cast<size_t>(tree_.node_edge_offset[aid]) * n_;
  const NodeLock* lock = locks_[aid].is_locked.empty() ? nullptr : &locks_[aid];

  // Zero-allocation arena slices per action node!
  float* strat = tmp_strat_.data() + base;
  // DCFR (alpha=1.5, beta=0.5, gamma=2.0) regret matching (pos regrets only).
  {
    const float inv_a = 1.0f / static_cast<float>(num_a);
    const float* reg = regrets_.data() + base;
    for (int h = 0; h < n_; ++h) {
      if (lock && lock->is_locked[h]) {
        for (int a = 0; a < num_a; ++a) strat[a * n_ + h] = lock->fixed_strat[a * n_ + h];
        continue;
      }
      float sum = 0.0f;
      for (int a = 0; a < num_a; ++a) {
        float r = reg[a * n_ + h];
        float pr = (r > 0.0f) ? r : 0.0f;
        strat[a * n_ + h] = pr;
        sum += pr;
      }
      if (sum > 1e-20f) {
        const float inv_s = 1.0f / sum;
        for (int a = 0; a < num_a; ++a) strat[a * n_ + h] *= inv_s;
      } else {
        for (int a = 0; a < num_a; ++a) strat[a * n_ + h] = inv_a;
      }
    }
  }

  const float t_f = static_cast<float>(iter_);
  const float pos_disc = std::pow(t_f, 1.5f) / (std::pow(t_f, 1.5f) + 1.0f);
  const float neg_disc = 0.5f;  // DCFR beta=0 (t^0 / (t^0 + 1) = 0.5)
  const float strat_w = (t_f / (t_f + 1.0f)) * (t_f / (t_f + 1.0f));

  if (node.player == traverser) {
    float* child_cfvs = last_inst_reg_.data() + base;  // Reuse preallocated buffer!
    float* child_reach = tmp_reach_.data() + static_cast<size_t>(aid) * n_;
    const float* hero_reach = (traverser == 0) ? oop_reach : ip_reach;

    for (int a = 0; a < num_a; ++a) {
      const float* sa = strat + static_cast<size_t>(a) * n_;
      for (int h = 0; h < n_; ++h) child_reach[h] = hero_reach[h] * sa[h];
      int32_t child = tree_.actions[node.action_offset + a].child;
      if (traverser == 0) {
        traverse(child, traverser, child_reach, ip_reach,
                 child_cfvs + static_cast<size_t>(a) * n_);
      } else {
        traverse(child, traverser, oop_reach, child_reach,
                 child_cfvs + static_cast<size_t>(a) * n_);
      }
    }

    std::memset(out_cfv, 0, n_ * sizeof(float));
    for (int a = 0; a < num_a; ++a) {
      const float* sa = strat + static_cast<size_t>(a) * n_;
      const float* ca = child_cfvs + static_cast<size_t>(a) * n_;
      for (int h = 0; h < n_; ++h) out_cfv[h] += sa[h] * ca[h];
    }

    float* reg = regrets_.data() + base;
    for (int a = 0; a < num_a; ++a) {
      const float* ca = child_cfvs + static_cast<size_t>(a) * n_;
      float* ra = reg + static_cast<size_t>(a) * n_;
      for (int h = 0; h < n_; ++h) {
        if (lock && lock->is_locked[h]) continue;
        float r = ra[h];
        r = (r > 0.0f) ? (r * pos_disc) : (r * neg_disc);
        ra[h] = r + (ca[h] - out_cfv[h]);
      }
    }
  } else {
    float* cum = cum_strategy_.data() + base;
    for (int a = 0; a < num_a; ++a) {
      const float* sa = strat + static_cast<size_t>(a) * n_;
      float* cuma = cum + static_cast<size_t>(a) * n_;
      for (int h = 0; h < n_; ++h) cuma[h] = cuma[h] * strat_w + opp_reach[h] * sa[h];
    }

    std::memset(out_cfv, 0, n_ * sizeof(float));
    float* child_opp = tmp_reach_.data() + static_cast<size_t>(aid) * n_;
    float* child_cfv = tmp_cfv_.data() + static_cast<size_t>(aid) * n_;
    for (int a = 0; a < num_a; ++a) {
      const float* sa = strat + static_cast<size_t>(a) * n_;
      for (int h = 0; h < n_; ++h) child_opp[h] = opp_reach[h] * sa[h];
      int32_t child = tree_.actions[node.action_offset + a].child;
      if (traverser == 0) {
        traverse(child, traverser, oop_reach, child_opp, child_cfv);
      } else {
        traverse(child, traverser, child_opp, ip_reach, child_cfv);
      }
      for (int h = 0; h < n_; ++h) out_cfv[h] += child_cfv[h];
    }
  }
}

void CpuRiverSolver::step(int num_iterations) {
  std::vector<float> root_cfv(n_);
  for (int i = 0; i < num_iterations; ++i) {
    ++iter_;
    traverse(0, 0, init_reach_[0].data(), init_reach_[1].data(), root_cfv.data());
    traverse(0, 1, init_reach_[0].data(), init_reach_[1].data(), root_cfv.data());
  }
}

std::vector<float> CpuRiverSolver::get_average_strategy() const {
  std::vector<float> avg(cum_strategy_.size(), 0.0f);
  for (size_t aid = 0; aid < tree_.action_nodes.size(); ++aid) {
    const TreeNode& node = tree_.nodes[tree_.action_nodes[aid]];
    const int num_a = node.num_actions;
    const size_t base = static_cast<size_t>(tree_.node_edge_offset[aid]) * n_;
    const float inv_a = 1.0f / static_cast<float>(num_a);
    const NodeLock* lock = locks_[aid].is_locked.empty() ? nullptr : &locks_[aid];

    for (int h = 0; h < n_; ++h) {
      if (lock && lock->is_locked[h]) {
        for (int a = 0; a < num_a; ++a) {
          avg[base + static_cast<size_t>(a) * n_ + h] = lock->fixed_strat[a * n_ + h];
        }
        continue;
      }
      float sum = 0.0f;
      for (int a = 0; a < num_a; ++a) sum += cum_strategy_[base + static_cast<size_t>(a) * n_ + h];
      if (sum > 1e-20f) {
        const float inv_s = 1.0f / sum;
        for (int a = 0; a < num_a; ++a) {
          avg[base + static_cast<size_t>(a) * n_ + h] =
              cum_strategy_[base + static_cast<size_t>(a) * n_ + h] * inv_s;
        }
      } else {
        for (int a = 0; a < num_a; ++a) {
          avg[base + static_cast<size_t>(a) * n_ + h] = inv_a;
        }
      }
    }
  }
  return avg;
}

ExploitabilityResult CpuRiverSolver::compute_exploitability() const {
  auto avg = get_average_strategy();
  return compute_river_exploitability(tree_, hands_, init_reach_[0], init_reach_[1], avg);
}

}  // namespace solver
