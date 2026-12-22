#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <vector>

#include "solver_engine/cards.hpp"
#include "solver_engine/hand_eval.hpp"

namespace solver {

using SuitPerm = std::array<uint8_t, 4>;

inline Card permute_card(Card c, const SuitPerm& perm) noexcept {
  return make_card(card_rank(c), perm[card_suit(c)]);
}

// Exact suit symmetry group G <= S_4 fixing a board's card multiset.
struct BoardSymmetry {
  std::vector<SuitPerm> perms;  // Size 1, 2, 4, 6, 8, or 24

  static BoardSymmetry from_board(std::span<const Card> board);

  int order() const noexcept { return static_cast<int>(perms.size()); }
};

// Canonical next-street runout mapping (e.g., flop -> 49 turns, turn -> 48 rivers).
struct CanonicalRunouts {
  std::vector<Card> canonical_cards;              // Unique strategic runout cards
  std::array<int8_t, kDeckSize> card_to_canon{};  // Index into canonical_cards (-1 if on board)
  std::array<SuitPerm, kDeckSize> card_to_perm{}; // Suit perm mapping card -> its canonical card
  std::vector<int> weights;                       // Multiplicity of each canonical card
};

CanonicalRunouts build_canonical_runouts(std::span<const Card> board);

// Lossless river hand isomorphism mapping (maps N combos -> M <= N canonical orbits).
struct RiverHandIsomorphism {
  int num_combos = 0;
  int num_iso = 0;
  std::vector<int32_t> combo_to_iso;  // Size num_combos
  std::vector<int32_t> iso_to_rep;    // Size num_iso (representative colex combo index)
  std::vector<uint8_t> iso_weight;    // Size num_iso (number of combos in orbit)
};

RiverHandIsomorphism build_river_hand_isomorphism(const RiverBoardTable& table, int k);

}  // namespace solver
