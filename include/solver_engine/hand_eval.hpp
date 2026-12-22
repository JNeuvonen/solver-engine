#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "solver_engine/cards.hpp"

namespace solver {

// Exact 5-card hand score. Higher value = strictly stronger poker hand.
// Encoding: (category << 20) | (r0 << 16) | (r1 << 12) | (r2 << 8) | (r3 << 4) | r4
// Categories: 0=HighCard, 1=OnePair, 2=TwoPair, 3=Trips, 4=Straight,
//             5=Flush, 6=FullHouse, 7=Quads, 8=StraightFlush.
uint32_t eval_5cards(Card c0, Card c1, Card c2, Card c3, Card c4) noexcept;

// Precomputed board-conditioned tables for a fixed 5-card river board.
struct RiverBoardTable {
  std::array<Card, 5> board{};
  CardMask board_mask = 0;

  // Compact local card indices [0..46] for the 47 non-board cards.
  std::array<int8_t, kDeckSize> card_to_local{};
  std::array<Card, kRiverRemaining> local_to_card{};

  // For PLO: best 5-card score using exact 2 local hole cards + 3 of 5 board cards.
  // Indexed by colex2(local_c0, local_c1) in [0..1080].
  std::array<uint32_t, kNumNlheRiverCombos> plo_pair_score{};

  // For NLHE: best 5-card score out of 7 cards (2 local hole cards + 5 board cards).
  // Indexed by colex2(local_c0, local_c1) in [0..1080].
  std::array<uint32_t, kNumNlheRiverCombos> nlhe_score{};

  static RiverBoardTable build(const std::array<Card, 5>& board);
};

// Rank-grouped Structure-of-Arrays layout ready for O(N) inclusion-exclusion showdown.
// Hands are sorted in ascending order of dense_rank [0 .. num_ranks - 1].
struct SortedRiverHands {
  int k = 0;                               // 2 for NLHE, 4 for PLO4
  int num_combos = 0;                      // 1081 (NLHE) or 178365 (PLO4)
  int num_ranks = 0;                       // Distinct equivalence classes on this board
  std::vector<int32_t> rank_offsets;       // Size num_ranks + 1; group g is [rank_offsets[g], rank_offsets[g+1])
  std::vector<uint32_t> sorted_packed;     // Local card IDs packed: c0 | (c1<<8) | (c2<<16) | (c3<<24)
  std::vector<int32_t> sorted_to_combo;    // Maps sorted index -> original colex combo index
  std::vector<int32_t> combo_to_sorted;    // Maps original colex combo index -> sorted index
  std::vector<uint16_t> combo_dense_rank;  // Dense rank per original colex combo index
};

// Evaluates all 178,365 PLO4 combos in microseconds using L1-resident plo_pair_score.
SortedRiverHands build_plo4_river_hands(const RiverBoardTable& table);

// Evaluates all 1,533,939 PLO5 combos using 6-bit packing (5 cards in 30 bits of uint32_t!).
SortedRiverHands build_plo5_river_hands(const RiverBoardTable& table);

// Evaluates all 1,081 NLHE combos and packs them into SortedRiverHands.
SortedRiverHands build_nlhe_river_hands(const RiverBoardTable& table);

// Active-range compaction: strips combos where both oop_sorted[s] == 0 and ip_sorted[s] == 0.
// Preserves rank-grouped invariants and exact sorted_to_combo mapping back to full colex indices.
struct CompactedRiverSpot {
  SortedRiverHands hands;
  std::vector<float> oop_compact;
  std::vector<float> ip_compact;
  std::vector<int32_t> compact_to_orig_sorted;  // Maps compact index -> original sorted index
};

CompactedRiverSpot compact_river_hands(const SortedRiverHands& full_hands,
                                       const std::vector<float>& oop_sorted,
                                       const std::vector<float>& ip_sorted);

}  // namespace solver
