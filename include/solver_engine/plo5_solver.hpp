#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "solver_engine/cards.hpp"
#include "solver_engine/game_tree.hpp"
#include "solver_engine/hand_eval.hpp"
#include "solver_engine/river_solver.hpp"

namespace solver {

inline constexpr int kNumPlo5TurnCombos = 1712304;  // C(48, 5)
inline constexpr int kNumPlo5FlopCombos = 1906884;  // C(49, 5)

// Co-lexicographic index for 5 sorted local card IDs (c0 < c1 < c2 < c3 < c4).
constexpr int32_t colex5(int c0, int c1, int c2, int c3, int c4) noexcept {
  return c0 + choose(c1, 2) + choose(c2, 3) + choose(c3, 4) + choose(c4, 5);
}

#ifdef SOLVER_HAS_CUDA

// Exact GPU PCFR+ River Solver for 5-Card Omaha (PLO5, up to 1,533,939 combos).
// Uses exact 5-card inclusion-exclusion (r0..r3 in shared memory, r4 in L2-cached global scratch).
class CudaPlo5RiverSolver {
 public:
  CudaPlo5RiverSolver(const GameTree& tree,
                      const SortedRiverHands& hands,
                      std::span<const float> oop_init_sorted,
                      std::span<const float> ip_init_sorted);
  ~CudaPlo5RiverSolver();

  CudaPlo5RiverSolver(const CudaPlo5RiverSolver&) = delete;
  CudaPlo5RiverSolver& operator=(const CudaPlo5RiverSolver&) = delete;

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

// Exact GPU PCFR+ Turn + All-48-Rivers Solver for 5-Card Omaha (PLO5).
// Active-range compacted with lossless S_4 canonical river isomorphism, BF16 regrets,
// and on-demand River drill-down into CudaPlo5RiverSolver.
class CudaPlo5TurnSolver {
 public:
  CudaPlo5TurnSolver(const BetTreeConfig& turn_cfg,
                     const BetTreeConfig& river_cfg,
                     const std::array<Card, 4>& turn_board,
                     std::span<const float> oop_turn_full,  // Size 1,712,304 (compacted internally)
                     std::span<const float> ip_turn_full);  // Size 1,712,304 (compacted internally)
  ~CudaPlo5TurnSolver();

  CudaPlo5TurnSolver(const CudaPlo5TurnSolver&) = delete;
  CudaPlo5TurnSolver& operator=(const CudaPlo5TurnSolver&) = delete;

  void step(int num_iterations = 1);
  void sync();

  std::vector<float> get_turn_average_strategy() const;

  struct RiverDrillDown {
    std::array<Card, 5> river_board{};
    float pot = 0.0f;
    float effective_stack = 0.0f;
    SortedRiverHands hands;        // Compacted active PLO5 river hands ready for CudaPlo5RiverSolver
    std::vector<float> oop_reach;  // Sorted/compacted OOP reaches
    std::vector<float> ip_reach;   // Sorted/compacted IP reaches
  };
  RiverDrillDown drill_down_to_river(int32_t turn_chance_idx, Card river_card) const;

  int num_active_turn_combos() const noexcept;
  int num_canonical_rivers() const noexcept;
  int iteration() const noexcept;
  size_t vram_bytes() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// GPU Depth-2 Exact Flop + Canonical-Turn Solver for 5-Card Omaha (PLO5)
// with River-Draw-Aware Turn Leaves (averages exact 5-card showdown equity over stratified
// river runouts per canonical turn so wraps, nut flush draws, and boat outs realize true equity)
// and on-demand Turn drill-down into CudaPlo5TurnSolver.
class CudaPlo5Depth2FlopSolver {
 public:
  CudaPlo5Depth2FlopSolver(const BetTreeConfig& flop_cfg,
                           const BetTreeConfig& turn_cfg,
                           const std::array<Card, 3>& flop_board,
                           std::span<const float> oop_flop_full,  // Size 1,906,884
                           std::span<const float> ip_flop_full,   // Size 1,906,884
                           int num_stratified_rivers = 8);        // Stratified river cards per turn leaf
  ~CudaPlo5Depth2FlopSolver();

  CudaPlo5Depth2FlopSolver(const CudaPlo5Depth2FlopSolver&) = delete;
  CudaPlo5Depth2FlopSolver& operator=(const CudaPlo5Depth2FlopSolver&) = delete;

  void step(int num_iterations = 1);
  void sync();

  std::vector<float> get_flop_average_strategy() const;

  struct TurnDrillDown {
    std::array<Card, 4> turn_board{};
    float pot = 0.0f;
    float effective_stack = 0.0f;
    std::vector<float> oop_turn_full;  // Size 1,712,304
    std::vector<float> ip_turn_full;   // Size 1,712,304
  };
  TurnDrillDown drill_down_to_turn(int32_t flop_chance_idx, Card turn_card) const;

  int num_active_flop_combos() const noexcept;
  int num_canonical_turns() const noexcept;
  int iteration() const noexcept;
  size_t vram_bytes() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

#endif

}  // namespace solver
