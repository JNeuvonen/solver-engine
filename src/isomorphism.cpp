#include "solver_engine/isomorphism.hpp"

#include <algorithm>
#include <numeric>

namespace solver {

BoardSymmetry BoardSymmetry::from_board(std::span<const Card> board) {
  static constexpr std::array<SuitPerm, 24> kAllS4 = {{
      {0, 1, 2, 3}, {0, 1, 3, 2}, {0, 2, 1, 3}, {0, 2, 3, 1}, {0, 3, 1, 2}, {0, 3, 2, 1},
      {1, 0, 2, 3}, {1, 0, 3, 2}, {1, 2, 0, 3}, {1, 2, 3, 0}, {1, 3, 0, 2}, {1, 3, 2, 0},
      {2, 0, 1, 3}, {2, 0, 3, 1}, {2, 1, 0, 3}, {2, 1, 3, 0}, {2, 3, 0, 1}, {2, 3, 1, 0},
      {3, 0, 1, 2}, {3, 0, 2, 1}, {3, 1, 0, 2}, {3, 1, 2, 0}, {3, 2, 0, 1}, {3, 2, 1, 0},
  }};

  CardMask board_mask = 0;
  for (Card c : board) board_mask |= card_bit(c);

  BoardSymmetry sym;
  for (const auto& p : kAllS4) {
    CardMask mapped = 0;
    for (Card c : board) mapped |= card_bit(permute_card(c, p));
    if (mapped == board_mask) sym.perms.push_back(p);
  }

  return sym;
}

CanonicalRunouts build_canonical_runouts(std::span<const Card> board) {
  const BoardSymmetry sym = BoardSymmetry::from_board(board);
  CardMask board_mask = 0;
  for (Card c : board) board_mask |= card_bit(c);

  CanonicalRunouts out;
  out.card_to_canon.fill(-1);

  std::array<int8_t, kDeckSize> card_to_idx{};
  card_to_idx.fill(-1);

  for (Card c = 0; c < kDeckSize; ++c) {
    if (board_mask & card_bit(c)) continue;

    Card best_card = c;
    SuitPerm best_perm = {0, 1, 2, 3};
    for (const auto& p : sym.perms) {
      Card mc = permute_card(c, p);
      if (mc < best_card) {
        best_card = mc;
        best_perm = p;
      }
    }

    if (card_to_idx[best_card] < 0) {
      int8_t new_id = static_cast<int8_t>(out.canonical_cards.size());
      card_to_idx[best_card] = new_id;
      out.canonical_cards.push_back(best_card);
      out.weights.push_back(0);
    }

    int8_t id = card_to_idx[best_card];
    out.card_to_canon[c] = id;
    out.card_to_perm[c] = best_perm;
    ++out.weights[id];
  }

  return out;
}

RiverHandIsomorphism build_river_hand_isomorphism(const RiverBoardTable& table, int k) {
  const BoardSymmetry sym = BoardSymmetry::from_board(table.board);
  const int num_combos = (k == 2) ? kNumNlheRiverCombos : kNumPlo4RiverCombos;

  RiverHandIsomorphism iso;
  iso.num_combos = num_combos;
  iso.combo_to_iso.assign(num_combos, -1);

  if (sym.order() == 1) {
    iso.num_iso = num_combos;
    iso.iso_to_rep.resize(num_combos);
    iso.iso_weight.assign(num_combos, 1);
    for (int i = 0; i < num_combos; ++i) {
      iso.combo_to_iso[i] = i;
      iso.iso_to_rep[i] = i;
    }
    return iso;
  }

  // Precompute local card permutation tables for each board symmetry.
  std::vector<std::array<int8_t, kRiverRemaining>> local_perms(sym.order());
  for (int pi = 0; pi < sym.order(); ++pi) {
    for (int lc = 0; lc < kRiverRemaining; ++lc) {
      Card mapped = permute_card(table.local_to_card[lc], sym.perms[pi]);
      local_perms[pi][lc] = table.card_to_local[mapped];
    }
  }

  auto assign_orbit = [&](int32_t combo_idx, auto&& get_mapped_idx) {
    int32_t best = combo_idx;
    for (int pi = 1; pi < sym.order(); ++pi) {
      int32_t m = get_mapped_idx(local_perms[pi]);
      if (m < best) best = m;
    }
    if (best == combo_idx) {
      int32_t id = iso.num_iso++;
      iso.combo_to_iso[combo_idx] = id;
      iso.iso_to_rep.push_back(combo_idx);
      iso.iso_weight.push_back(1);
    } else {
      int32_t id = iso.combo_to_iso[best];
      iso.combo_to_iso[combo_idx] = id;
      ++iso.iso_weight[id];
    }
  };

  if (k == 2) {
    int32_t idx = 0;
    for (int c1 = 1; c1 < kRiverRemaining; ++c1) {
      for (int c0 = 0; c0 < c1; ++c0) {
        assign_orbit(idx, [&](const auto& lp) {
          int a = lp[c0], b = lp[c1];
          if (a > b) std::swap(a, b);
          return colex2(a, b);
        });
        ++idx;
      }
    }
  } else {
    int32_t idx = 0;
    for (int c3 = 3; c3 < kRiverRemaining; ++c3) {
      for (int c2 = 2; c2 < c3; ++c2) {
        for (int c1 = 1; c1 < c2; ++c1) {
          for (int c0 = 0; c0 < c1; ++c0) {
            assign_orbit(idx, [&](const auto& lp) {
              int a[4] = {lp[c0], lp[c1], lp[c2], lp[c3]};
              // 4-element sorting network (5 comparisons).
              if (a[0] > a[1]) std::swap(a[0], a[1]);
              if (a[2] > a[3]) std::swap(a[2], a[3]);
              if (a[0] > a[2]) std::swap(a[0], a[2]);
              if (a[1] > a[3]) std::swap(a[1], a[3]);
              if (a[1] > a[2]) std::swap(a[1], a[2]);
              return colex4(a[0], a[1], a[2], a[3]);
            });
            ++idx;
          }
        }
      }
    }
  }

  return iso;
}

}  // namespace solver
