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

inline constexpr int kTurnRemaining = 48;
inline constexpr int kNumNlheTurnCombos = 1128;    // C(48, 2)
inline constexpr int kNumPlo4TurnCombos = 194580;  // C(48, 4)

struct TurnTreeConfig {
  BetTreeConfig turn_cfg;
  BetTreeConfig river_cfg;  // Template for river bet sizes (pot & stack overridden per chance node)
};

// Precomputed Turn board + all 48 river runout tables & turn<->river combo mappings.
struct TurnBoardData {
  int k = 0;  // 2 = NLHE, 4 = PLO4
  std::array<Card, 4> board{};
  CardMask board_mask = 0;
  std::array<int8_t, kDeckSize> card_to_local{};
  std::array<Card, kTurnRemaining> local_to_card{};

  int num_turn_combos = 0;
  int num_river_combos = 0;  // Uniform stride >= river_hands[r].num_combos for all r
  std::vector<uint32_t> turn_packed;  // Packed local turn card IDs [0..47]
  std::vector<int32_t> turn_to_full_colex;  // Maps active turn idx -> full colex idx

  // All 48 river runouts (indexed by local turn card r in [0..47]).
  std::vector<SortedRiverHands> river_hands;
  // For each river r, river_to_turn[r][s] gives the active turn idx for sorted river combo s.
  std::vector<std::vector<int32_t>> river_to_turn;

  static TurnBoardData build(const std::array<Card, 4>& turn_board, int k);

  // Active-range compacted build: strips all dead combos (oop == 0 && ip == 0) across turn & all 48 rivers!
  static TurnBoardData build_compacted(const std::array<Card, 4>& turn_board, int k,
                                       std::span<const float> oop_turn_full,
                                       std::span<const float> ip_turn_full,
                                       std::vector<float>& out_oop_compact,
                                       std::vector<float>& out_ip_compact);
};

#ifdef SOLVER_HAS_CUDA
// GPU-resident Batched CUDA PCFR+ Turn Solver (NLHE & PLO4).
// Solves all 48 river runouts simultaneously in parallel across all GPU SMs!
class CudaTurnSolver {
 public:
  CudaTurnSolver(const TurnTreeConfig& cfg,
                 const TurnBoardData& board_data,
                 std::span<const float> oop_turn_init,
                 std::span<const float> ip_turn_init);
  ~CudaTurnSolver();

  CudaTurnSolver(const CudaTurnSolver&) = delete;
  CudaTurnSolver& operator=(const CudaTurnSolver&) = delete;

  void set_node_lock(const NodeLock& lock);
  void step(int num_iterations = 1);
  void sync();

  // Exact Turn + River Best Response exploitability (computed over all 48 river runouts).
  ExploitabilityResult compute_exploitability() const;

  // Returns root turn strategy [num_root_actions * num_turn_combos].
  std::vector<float> get_turn_average_strategy() const;
  std::vector<float> compute_turn_action_evs() const;

  int iteration() const noexcept;
  int num_canonical_rivers() const noexcept;
  size_t vram_bytes() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
#endif

}  // namespace solver
