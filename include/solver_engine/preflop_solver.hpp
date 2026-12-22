#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "solver_engine/cards.hpp"
#include "solver_engine/game_tree.hpp"

namespace solver {

inline constexpr int kNumPlo4PreflopCombos = 270725;  // C(52, 4)
inline constexpr int kNumPlo4CanonicalHands = 16432;  // Exact S_4 Burnside orbit count

// Maps every one of the 270,725 4-card PLO4 hands to its exact S_4 canonical class [0..16431].
struct Plo4PreflopIsoMap {
  int num_canonical = 0;
  std::vector<uint16_t> combo_to_canon;   // Size 270,725
  std::vector<uint8_t> canon_mult;        // Size 16,432 (orbit size: 1, 4, 6, 12, or 24)
  std::vector<uint32_t> canon_rep_cards;  // Size 16,432 (representative packed 4 cards)

  static Plo4PreflopIsoMap build();
};

struct PreflopTreeConfig {
  float sb = 0.5f;
  float bb = 1.0f;
  float effective_stack = 100.0f;  // Total stack in bb before blinds
  float open_size = 3.0f;          // Pot open (3.0bb or 3.5bb)
  bool allow_limp = true;
  float rake_rate = 0.05f;         // 5% postflop rake
  float rake_cap = 3.0f;           // 3bb cap
  int num_board_samples = 64;      // Stratified 5-card runouts per GPU DCFR batch
  float ip_realization_bonus = 0.045f;  // IP positional EV realization edge at deep SPR (decays with SPR)
  uint64_t seed = 42;
};

struct PreflopAction {
  enum class Kind : uint8_t { Fold, Check, Call, Raise, AllIn };
  Kind kind = Kind::Check;
  float raise_to = 0.0f;  // Total chips committed by acting player after action
  int32_t child = -1;
};

enum class PreflopNodeType : uint8_t {
  Action = 0,
  Fold = 1,
  AllInShowdown = 2,
  PostflopEntry = 3,  // Enters Flop with remaining stack > 0 (SRP, 3BP, 4BP, Limped)
};

struct PreflopNode {
  PreflopNodeType type = PreflopNodeType::Action;
  uint8_t player = 0;  // 0 = SB/BTN (IP postflop), 1 = BB (OOP postflop); Winner for Fold
  uint8_t num_actions = 0;
  int32_t action_offset = 0;
  int32_t parent = -1;
  int32_t action_node_id = -1;
  int32_t terminal_id = -1;

  float pot = 0.0f;
  float invested[2] = {0.0f, 0.0f};  // [0] = SB/BTN, [1] = BB
  std::string label;                 // e.g. "BTN_Root", "BB_vs_Open", "BTN_vs_3Bet", "SRP", "3BP"
};

struct PreflopGameTree {
  PreflopTreeConfig config;
  std::vector<PreflopNode> nodes;
  std::vector<PreflopAction> actions;
  std::vector<int32_t> action_nodes;
  std::vector<int32_t> fold_nodes;
  std::vector<int32_t> showdown_nodes;   // AllInShowdown + PostflopEntry
  int32_t total_action_edges = 0;
  std::vector<int32_t> node_edge_offset;

  static PreflopGameTree build_hu_plo4(const PreflopTreeConfig& cfg);
  std::string action_label(const PreflopAction& a) const;
};

struct PreflopSolveStats {
  int iteration = 0;
  double elapsed_ms = 0.0;
  double sb_ev_bb = 0.0;      // Net EV relative to stack (in bb/hand)
  double bb_ev_bb = 0.0;
  double exploitability_bb = 0.0;
  size_t vram_bytes = 0;
};

#ifdef SOLVER_HAS_CUDA
// GPU-resident HU PLO4 Preflop DCFR Solver over all 270,725 combos (16,432 canonical classes).
// Uses exact 4-card inclusion-exclusion for folds and GPU-batched stratified exact board showdowns
// with SPR-aware IP equity realization for postflop entries.
class CudaPlo4PreflopSolver {
 public:
  CudaPlo4PreflopSolver(const PreflopTreeConfig& cfg);
  ~CudaPlo4PreflopSolver();

  CudaPlo4PreflopSolver(const CudaPlo4PreflopSolver&) = delete;
  CudaPlo4PreflopSolver& operator=(const CudaPlo4PreflopSolver&) = delete;

  void step(int num_iterations = 1);
  void sync();

  const PreflopGameTree& tree() const noexcept;
  const Plo4PreflopIsoMap& iso_map() const noexcept;

  // Returns normalized average strategy [total_action_edges * kNumPlo4CanonicalHands].
  std::vector<float> get_canonical_average_strategy() const;

  // Expands a specific action node's strategy to full 270,725-combo reach vector for a given action.
  std::vector<float> extract_node_action_range_270k(int32_t action_node_id, int action_idx) const;

  // Extracts the OOP (BB) and IP (BTN) 270,725-combo ranges arriving at any PostflopEntry node.
  void extract_postflop_ranges_270k(int32_t postflop_tree_node_id,
                                    std::vector<float>& out_oop_bb,
                                    std::vector<float>& out_ip_btn) const;

  PreflopSolveStats compute_stats() const;
  int iteration() const noexcept;
  size_t vram_bytes() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
#endif

}  // namespace solver
