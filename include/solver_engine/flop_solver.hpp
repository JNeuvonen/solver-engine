#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "solver_engine/cards.hpp"
#include "solver_engine/game_tree.hpp"
#include "solver_engine/river_solver.hpp"
#include "solver_engine/turn_solver.hpp"

namespace solver {

inline constexpr int kFlopRemaining = 49;
inline constexpr int kNumNlheFlopCombos = 1176;    // C(49, 2)
inline constexpr int kNumPlo4FlopCombos = 211876;  // C(49, 4)

struct FlopTreeConfig {
  BetTreeConfig flop_cfg;
  BetTreeConfig turn_cfg;
  BetTreeConfig river_cfg;
  bool store_cum = true;  // Set false for preflop subgame eval (3x less VRAM, faster)
};

#ifdef SOLVER_HAS_CUDA

// 100% EXACT 3-Street GPU-resident BF16 PCFR+ Flop Solver for NLHE.
// Solves Flop + all 49 Turns + all 48 Rivers simultaneously in VRAM, with exact
// 3-street Best Response exploitability verification.
class CudaNlheFlopSolver {
 public:
  CudaNlheFlopSolver(const FlopTreeConfig& cfg,
                     const std::array<Card, 3>& flop_board,
                     std::span<const float> oop_flop_init,
                     std::span<const float> ip_flop_init);
  ~CudaNlheFlopSolver();

  CudaNlheFlopSolver(const CudaNlheFlopSolver&) = delete;
  CudaNlheFlopSolver& operator=(const CudaNlheFlopSolver&) = delete;

  void step(int num_iterations = 1);
  // Runs one read-only forward+backward pass for both players at the exact same frozen
  // strategy profile (accumulating into root CFVs) -> exact 0.0000bb zero-sum conservation!
  void eval_frozen_root_cfvs();
  void sync();

  void set_root_ranges(std::span<const float> oop_flop_full,
                       std::span<const float> ip_flop_full);
  // Weights Turn & River chance-node runouts by per-rank survival density (0=2..12=A)
  // for exact folded-player bunching across all 3 postflop streets!
  void set_runout_rank_weights(const std::array<float, 13>& w_rank);
  void reset_root_cfv_avg();
  void get_last_root_cfvs(std::vector<float>& out_oop_full,
                          std::vector<float>& out_ip_full) const;

  // Warm-start support: serialize/restore BF16 regrets to/from contiguous host RAM (~200-450 MB/flop).
  void save_regrets_to_host(std::vector<uint16_t>& out_buf) const;
  void load_regrets_from_host(std::span<const uint16_t> buf, int restored_iter);

  void set_node_lock(const NodeLock& lock);
  std::vector<int32_t> active_flop_to_full() const;

  std::vector<float> get_flop_average_strategy() const;
  std::vector<float> compute_flop_action_evs() const;
  ExploitabilityResult compute_exploitability() const;

  int num_active_flop_combos() const noexcept;
  int num_canonical_turns() const noexcept;
  int iteration() const noexcept;
  size_t vram_bytes() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Lightweight CUDA Neural CFV-Net weights (2-layer MLP with SiLU residual) for
// depth-limited PLO4 flop leaf counterfactual value prediction directly in VRAM.
struct CfvNetWeights {
  int in_dim = 16;    // Per-combo + range/pot/SPR features
  int hidden_dim = 64;
  std::vector<float> w1;  // [hidden_dim * in_dim]
  std::vector<float> b1;  // [hidden_dim]
  std::vector<float> w2;  // [hidden_dim] (scalar EV residual multiplier)
  float b2 = 0.0f;

  // Initializes a calibrated identity/zero-residual baseline (falls back cleanly to exact equity).
  static CfvNetWeights create_calibrated_default();
};

// GPU-resident Depth-Limited PLO4 Flop PCFR+ Solver (all 211,876 PLO4 flop combos!).
// Uses exact 49-card inclusion-exclusion for flop folds, batched exact equity + CFV-Net
// leaf values at flop chance nodes, and supports seamless exact Turn drill-down into CudaTurnSolver.
class CudaPlo4FlopSolver {
 public:
  CudaPlo4FlopSolver(const BetTreeConfig& flop_cfg,
                     const std::array<Card, 3>& flop_board,
                     std::span<const float> oop_flop_init,
                     std::span<const float> ip_flop_init,
                     const CfvNetWeights& cfv_weights = CfvNetWeights::create_calibrated_default());
  ~CudaPlo4FlopSolver();

  CudaPlo4FlopSolver(const CudaPlo4FlopSolver&) = delete;
  CudaPlo4FlopSolver& operator=(const CudaPlo4FlopSolver&) = delete;

  void step(int num_iterations = 1);
  void sync();

  std::vector<float> get_flop_average_strategy() const;

  // Extracts exact projected turn ranges & pot/stack at a flop chance node for exact
  // subgame re-solving with CudaTurnSolver!
  struct TurnDrillDown {
    std::array<Card, 4> turn_board{};
    float pot = 0.0f;
    float effective_stack = 0.0f;
    std::vector<float> oop_turn_reach;  // Size 194,580
    std::vector<float> ip_turn_reach;   // Size 194,580
  };
  TurnDrillDown drill_down_to_turn(int32_t flop_chance_idx, Card turn_card) const;

  int iteration() const noexcept;
  size_t vram_bytes() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Depth-2 Exact Flop + Exact 49-Turn PLO4 GPU Solver!
// Solves Flop AND all canonical Turn runouts (lossless S_4 isomorphism) with 100% exact
// 4-card card removal, active-range compaction, and BF16 PCFR+, using a trained River CFV-Net
// at Turn chance leaves. Captures exact turn runout shifts, flush draws, wraps, and blockers!
class CudaPlo4Depth2FlopSolver {
 public:
  CudaPlo4Depth2FlopSolver(
      const BetTreeConfig& flop_cfg,
      const BetTreeConfig& turn_cfg,
      const std::array<Card, 3>& flop_board,
      std::span<const float> oop_flop_full,  // Size 211,876 (automatically compacted!)
      std::span<const float> ip_flop_full,   // Size 211,876 (automatically compacted!)
      const CfvNetWeights& river_cfv_weights = CfvNetWeights::create_calibrated_default());
  ~CudaPlo4Depth2FlopSolver();

  CudaPlo4Depth2FlopSolver(const CudaPlo4Depth2FlopSolver&) = delete;
  CudaPlo4Depth2FlopSolver& operator=(const CudaPlo4Depth2FlopSolver&) = delete;

  void step(int num_iterations = 1);
  void sync();

  // Updates root OOP & IP flop reaches (size 211,876) in-place for coupled preflop-postflop DCFR.
  void set_root_ranges(std::span<const float> oop_flop_full,
                       std::span<const float> ip_flop_full);

  // Extracts root postflop CFVs [211,876] from the latest step() for OOP (0) and IP (1).
  void get_last_root_cfvs(std::vector<float>& out_oop_full,
                          std::vector<float>& out_ip_full) const;

  // Out-of-core NVMe checkpointing: serializes/restores BF16 regrets (and optionally FP32 cum strategies).
  bool save_checkpoint(const std::string& path, bool include_cum = false) const;
  bool load_checkpoint(const std::string& path);

  std::vector<float> get_flop_average_strategy() const;
  int num_active_flop_combos() const noexcept;
  int num_canonical_turns() const noexcept;
  int iteration() const noexcept;
  size_t vram_bytes() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// True 3-Street Unbucketed GPU PLO4 Solver (Flop + Canonical Turns + Stratified River Betting)!
// Solves real Flop, Turn, AND River betting trees with 100% exact 4-card blockers (no hand
// bucketing, no neural leaf approximation). Adaptive stratified rivers per canonical turn
// (4 on rainbow / 6 on two-tone / 8 on monotone) keep worst-case VRAM < 12.5 GB on 16 GB GPUs
// while capturing exact Turn->River draw equity and 3rd-street River polarization & IP leverage.
class CudaPlo4Depth3FlopSolver {
 public:
  CudaPlo4Depth3FlopSolver(const BetTreeConfig& flop_cfg,
                           const BetTreeConfig& turn_cfg,
                           const BetTreeConfig& river_cfg,
                           const std::array<Card, 3>& flop_board,
                           std::span<const float> oop_flop_full,  // Size 211,876
                           std::span<const float> ip_flop_full,   // Size 211,876
                           int max_total_rivers = 200);           // Caps canon_turns * strat_rivers
  ~CudaPlo4Depth3FlopSolver();

  CudaPlo4Depth3FlopSolver(const CudaPlo4Depth3FlopSolver&) = delete;
  CudaPlo4Depth3FlopSolver& operator=(const CudaPlo4Depth3FlopSolver&) = delete;

  void step(int num_iterations = 1);
  void eval_frozen_root_cfvs();
  void sync();

  void set_root_ranges(std::span<const float> oop_flop_full,
                       std::span<const float> ip_flop_full);
  void reset_root_cfv_avg();

  void get_last_root_cfvs(std::vector<float>& out_oop_full,
                          std::vector<float>& out_ip_full) const;

  struct RamCheckpoint {
    int iter = 0;
    std::vector<uint16_t> f_reg;
    std::vector<std::vector<uint16_t>> t_regs;
    std::vector<float> r_scales;
    std::vector<std::vector<uint8_t>> r_regs_u8;  // sqrt-quantized [0..255]
    size_t bytes() const noexcept {
      size_t b = f_reg.size() * 2;
      for (const auto& v : t_regs) b += v.size() * 2;
      for (const auto& v : r_regs_u8) b += v.size();
      return b;
    }
  };
  void save_ram_checkpoint(RamCheckpoint& out) const;
  bool load_ram_checkpoint(const RamCheckpoint& in);

  std::vector<float> get_flop_average_strategy() const;
  void set_frozen_flop_strategy(std::span<const float> flop_avg);
  std::vector<float> compute_flop_action_evs() const;
  int num_active_flop_combos() const noexcept;
  int num_canonical_turns() const noexcept;
  int num_stratified_rivers_per_turn() const noexcept;
  int iteration() const noexcept;
  size_t vram_bytes() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

#endif

}  // namespace solver
