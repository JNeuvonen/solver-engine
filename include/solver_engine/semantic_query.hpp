#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "solver_engine/cards.hpp"
#include "solver_engine/hand_eval.hpp"

namespace solver {

enum class MadeBucket : uint8_t {
  HighCard = 0,
  LowPair = 1,
  TopPair = 2,
  Overpair = 3,
  TwoPair = 4,
  Set = 5,
  Straight = 6,
  Flush = 7,
  FullHouse = 8,
  Quads = 9,
  StraightFlush = 10,
  Nuts = 11,
  kCount = 12,
};

enum class DrawBucket : uint8_t {
  NoDraw = 0,
  BackdoorFD = 1,
  Gutshot = 2,
  OESD_Wrap8 = 3,
  MonsterWrap13 = 4,
  NonNutFD = 5,
  NutFD = 6,
  kCount = 7,
};

enum BlockerFlag : uint8_t {
  kBlockNone = 0,
  kBlockNutFlush = 1 << 0,
  kBlock2ndFlush = 1 << 1,
  kBlockTopSet = 1 << 2,
  kBlockNutStraight = 1 << 3,
};

const char* made_bucket_name(MadeBucket b) noexcept;
const char* draw_bucket_name(DrawBucket b) noexcept;

struct SemanticTable {
  int k = 0;
  int num_combos = 0;
  std::vector<MadeBucket> made;
  std::vector<DrawBucket> draw;
  std::vector<uint8_t> blockers;

  // Classifies all combos on a 5-card river board in < 5 ms.
  static SemanticTable build_river(const RiverBoardTable& table, const SortedRiverHands& hands);

  // Classifies all combos on a 4-card turn board (including exact flush draws & wrap outs!).
  static SemanticTable build_turn(const std::array<Card, 4>& board, int k,
                                  const std::array<Card, 48>& local_to_card,
                                  std::span<const uint32_t> turn_packed);
};

struct SemanticMatrixCell {
  int32_t combo_count = 0;
  double reach_sum = 0.0;
  std::array<double, 8> action_freq{};  // Weighted average action frequencies
  double avg_ev = 0.0;                  // Weighted average EV
};

struct SemanticMatrix {
  int num_actions = 0;
  std::array<std::array<SemanticMatrixCell, static_cast<size_t>(DrawBucket::kCount)>,
             static_cast<size_t>(MadeBucket::kCount)>
      cells{};
};

// Aggregates a node's strategy & EV into a 12 x 7 (Made x Draw) matrix in < 1 ms.
SemanticMatrix aggregate_semantic_matrix(const SemanticTable& sem,
                                         std::span<const float> hero_reach,
                                         std::span<const float> node_strat,
                                         std::span<const float> node_ev,
                                         int num_actions,
                                         uint8_t required_blockers = kBlockNone);

// "Why Does the Solver Do This?" — 1-card neighbor diff explaining strategic drivers.
struct WhyNeighbor {
  int32_t neighbor_sorted_idx = -1;
  std::string hand_str;
  std::string swap_desc;            // e.g. "As -> Ac"
  float l1_strategy_diff = 0.0f;    // Sum |p_target(a) - p_neighbor(a)|
  float ev_delta = 0.0f;            // neighbor_ev - target_ev
  std::array<float, 8> freqs{};
  std::vector<std::string> reasons; // e.g. "-Nut Flush Blocker", "+Flush", "-Top Set Blocker"
};

std::vector<WhyNeighbor> find_why_neighbors(const RiverBoardTable& table,
                                            const SortedRiverHands& hands,
                                            const SemanticTable& sem,
                                            std::span<const float> hero_reach,
                                            std::span<const float> node_strat,
                                            std::span<const float> node_ev,
                                            int num_actions,
                                            int32_t target_sorted_idx,
                                            int max_neighbors = 5);

}  // namespace solver
