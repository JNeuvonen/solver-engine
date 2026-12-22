#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "solver_engine/game_tree.hpp"
#include "solver_engine/hand_eval.hpp"

namespace solver {

struct ExploitabilityResult {
  double oop_br_ev = 0.0;        // OOP best-response EV (chips per dealt hand)
  double ip_br_ev = 0.0;         // IP best-response EV (chips per dealt hand)
  double exploitability = 0.0;   // (oop_br_ev + ip_br_ev - pot) / 2 in chips
  double exploitability_pct = 0.0;  // Exploitability as % of initial pot
};

// Node-lock specification for a single Action node (indexed in sorted-hand order).
struct NodeLock {
  int32_t action_node_id = -1;
  std::vector<uint8_t> is_locked;  // Size num_combos (1 = locked, 0 = unlocked)
  std::vector<float> fixed_strat;  // Size num_actions * num_combos (action-major)
};

// Fast O(N) disjoint reach computation (for Fold terminal nodes — 10x faster than showdown).
void disjoint_reach_cpu(const SortedRiverHands& hands,
                        std::span<const float> opp_sorted,
                        std::span<float> out_disjoint);

// Exact Best Response & Exploitability verifier (independent correctness oracle).
// avg_strategy has layout [total_action_edges * num_combos], indexed by
// (node_edge_offset[action_node_id] + a) * num_combos + sorted_combo.
ExploitabilityResult compute_river_exploitability(
    const GameTree& tree,
    const SortedRiverHands& hands,
    std::span<const float> oop_init_sorted,
    std::span<const float> ip_init_sorted,
    std::span<const float> avg_strategy);

// Exact conditional per-hand, per-action EVs (in chips) and hero reaches at every action node.
struct RiverActionEvResult {
  std::vector<float> action_ev;   // [total_action_edges * num_combos], conditional EV in chips
  std::vector<float> node_ev;     // [num_action_nodes * num_combos], equilibrium EV of node
  std::vector<float> hero_reach;  // [num_action_nodes * num_combos], hero reach arriving at node
};

RiverActionEvResult compute_river_action_evs(
    const GameTree& tree,
    const SortedRiverHands& hands,
    std::span<const float> oop_init_sorted,
    std::span<const float> ip_init_sorted,
    std::span<const float> avg_strategy);

// Exact CPU PCFR+ (Predictive CFR+) River Solver for both NLHE and PLO4.
class CpuRiverSolver {
 public:
  CpuRiverSolver(const GameTree& tree,
                 const SortedRiverHands& hands,
                 std::span<const float> oop_init_sorted,
                 std::span<const float> ip_init_sorted);

  void set_node_lock(const NodeLock& lock);
  void step(int num_iterations = 1);

  // Returns normalized average strategy [total_action_edges * num_combos].
  std::vector<float> get_average_strategy() const;
  ExploitabilityResult compute_exploitability() const;
  int iteration() const noexcept { return iter_; }

 private:
  void traverse(int32_t node_id, int traverser,
                const float* oop_reach, const float* ip_reach,
                float* out_cfv);

  const GameTree& tree_;
  const SortedRiverHands& hands_;
  int n_ = 0;
  int iter_ = 0;

  std::vector<float> init_reach_[2];
  std::vector<float> regrets_;        // [total_action_edges * n_]
  std::vector<float> last_inst_reg_;  // [total_action_edges * n_] (PCFR+ predictor)
  std::vector<float> cum_strategy_;   // [total_action_edges * n_]

  // Optional node-locks per action_node_id.
  std::vector<NodeLock> locks_;

  // Scratch buffers to guarantee zero heap allocations inside step().
  std::vector<float> tmp_strat_;
  std::vector<float> tmp_reach_;
  std::vector<float> tmp_cfv_;
  std::vector<float> tmp_disjoint_;
};

#ifdef SOLVER_HAS_CUDA
// GPU-resident CUDA PCFR+ River Solver (zero PCIe traffic during iterations).
// Batches all terminal showdown & fold evaluations across the tree in single launches.
class CudaRiverSolver {
 public:
  CudaRiverSolver(const GameTree& tree,
                  const SortedRiverHands& hands,
                  std::span<const float> oop_init_sorted,
                  std::span<const float> ip_init_sorted);
  ~CudaRiverSolver();

  CudaRiverSolver(const CudaRiverSolver&) = delete;
  CudaRiverSolver& operator=(const CudaRiverSolver&) = delete;

  void set_node_lock(const NodeLock& lock);
  void step(int num_iterations = 1);
  void sync();

  std::vector<float> get_average_strategy() const;
  ExploitabilityResult compute_exploitability() const;
  int iteration() const noexcept;
  size_t vram_bytes() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
#endif

}  // namespace solver
