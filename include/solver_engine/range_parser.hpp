#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "solver_engine/cards.hpp"

namespace solver {

// Parses standard NLHE and PLO4 range syntax into a flat weight vector.
//
// Supported NLHE syntax:
//   "AA, KK, QQ, AKs, AKo, JTs-87s, 99+, AQo+, 55:0.5"
//   "100%" or "*" for full range.
//
// Supported PLO4 (PPT / Monker) syntax:
//   Rank patterns: "AA", "AAKK", "KQJT", "A**", "AK**" (4 ranks or prefix padded with '*')
//   Rank classes:  "[A-J]", "[T-7]", "R" (any rank), "*" (any card)
//   Specific cards: "AsKs**", "AhKhQh**"
//   Suit modifiers: "$ds" (double-suited), "$ss" (single-suited), "$r" / "$rb" (rainbow),
//                   "$m" (monotone), "$np" (no pair), "$op" (one pair), "$2p" (two pair),
//                   "!" negation (e.g. "AA!RR" = AA not rainbow, "KQJT!$np")
//   Combinators: "," (OR / union, takes max weight), ":" (AND / weight suffix like "AA$ds:0.5")
//   "100%" or "*" for full range.
//
// Output: weights indexed by 52-card colex combo index (1,326 for NLHE, 270,725 for PLO4).
std::vector<float> parse_nlhe_range(std::string_view expr);
std::vector<float> parse_plo4_range(std::string_view expr);

// Projects a full 52-card range onto a specific river board's SortedRiverHands order,
// or onto a specific turn board's colex order [0..num_turn_combos-1].
std::vector<float> project_range_to_river(const std::vector<float>& full_52_range,
                                          const std::array<Card, 5>& board,
                                          int k,
                                          std::span<const int32_t> sorted_to_combo,
                                          const std::array<Card, kRiverRemaining>& local_to_card);

std::vector<float> project_range_to_turn(const std::vector<float>& full_52_range,
                                         const std::array<Card, 4>& board,
                                         int k,
                                         const std::array<Card, 48>& local_to_card);

}  // namespace solver
