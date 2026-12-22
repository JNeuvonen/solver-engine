#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "solver_engine/preflop_solver.hpp"

namespace solver {

struct PreflopInvariantMetrics {
  double ev0_bb = 0.0;            // BTN EV (bb/hand)
  double ev1_bb = 0.0;            // BB EV (bb/hand)
  double zero_sum_gap_bb = 0.0;   // ev0 + ev1 (exact 0.0 for zero-sum)
  double br0_bb = 0.0;            // BTN Best-Response EV given current terminal CFVs
  double br1_bb = 0.0;            // BB Best-Response EV given current terminal CFVs
  double preflop_exploit_bb100 = 0.0;  // 50 * ((br0 - ev0) + (br1 - ev1)) in bb/100
};

// Unified preflop solver session infrastructure shared by NLHE, PLO4, and PLO5:
// - Atomic binary checkpointing with tree-fingerprint verification & --resume
// - Graceful SIGINT/SIGTERM stop flag (never loses an outer pass)
// - Ghost-weight-free DCFR strategy averaging (doubling cum_strat resets + t^2)
// - Exact hero reach propagation & reach-weighted JSON export
// - Exact preflop Best-Response exploitability & zero-sum conservation metrics
class PreflopSession {
 public:
  static void install_signal_handlers();
  static bool stop_requested() noexcept;
  static void clear_stop_request() noexcept;

  static uint64_t compute_tree_hash(const PreflopGameTree& tree, int num_canon_hands) noexcept;

  static bool save_checkpoint(const std::string& path,
                              const PreflopGameTree& tree,
                              int num_canon_hands,
                              int completed_iter,
                              std::span<const float> regrets,
                              std::span<const float> cum_strat);

  // Returns true and populates out_completed_iter/regrets/cum_strat if valid & matching tree hash.
  static bool load_checkpoint(const std::string& path,
                              const PreflopGameTree& tree,
                              int num_canon_hands,
                              int& out_completed_iter,
                              std::vector<float>& regrets,
                              std::vector<float>& cum_strat);

  // Standard ghost-weight-free DCFR schedule: reset cum_strat at doubling milestones 5, 10, 20.
  static bool should_reset_cum_strat(int iter) noexcept {
    return iter == 5 || iter == 10 || iter == 20;
  }
  static float dcfr_strategy_weight(int iter) noexcept {
    const float t = static_cast<float>(iter);
    return t * t;
  }

  static void compute_average_strategy(const PreflopGameTree& tree,
                                       int num_canon_hands,
                                       std::span<const float> cum_strat,
                                       std::vector<float>& out_avg);

  static void propagate_reaches(const PreflopGameTree& tree,
                                int num_canon_hands,
                                std::span<const float> strat,
                                std::vector<std::vector<float>>& out_r0,
                                std::vector<std::vector<float>>& out_r1);

  static bool export_ranges_json(const std::string& path,
                                 const PreflopGameTree& tree,
                                 int num_canon_hands,
                                 int completed_iter,
                                 int total_outer_iters,
                                 std::span<const float> avg_strat);

  // Computes exact preflop Best-Response exploitability (holding terminal CFVs fixed)
  // and zero-sum residual ev0 + ev1.
  static PreflopInvariantMetrics compute_invariants(
      const PreflopGameTree& tree,
      int num_canon_hands,
      std::span<const uint16_t> canon_mult,
      double total_pair_norm,
      const std::vector<std::vector<float>>& cfv0,
      const std::vector<std::vector<float>>& cfv1);
};

}  // namespace solver
