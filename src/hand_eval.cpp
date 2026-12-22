#include "solver_engine/hand_eval.hpp"

#include <algorithm>
#include <bit>
#include <numeric>

namespace solver {
namespace {

constexpr uint32_t pack_score(uint32_t cat, uint32_t r0, uint32_t r1, uint32_t r2,
                              uint32_t r3, uint32_t r4) noexcept {
  return (cat << 20) | (r0 << 16) | (r1 << 12) | (r2 << 8) | (r3 << 4) | r4;
}

// Straight high-card lookup for a 13-bit rank mask (returns high rank 3..12, or 0 if not straight).
// Wheel A-2-3-4-5 has mask 0x100F and high rank 3 (5-high).
constexpr std::array<uint8_t, 8192> make_straight_table() noexcept {
  std::array<uint8_t, 8192> tbl{};
  tbl[0x100F] = 3;  // A-2-3-4-5
  for (int hi = 4; hi < 13; ++hi) {
    uint32_t mask = 0x1Fu << (hi - 4);
    tbl[mask] = static_cast<uint8_t>(hi);
  }
  return tbl;
}

// Precomputed score for any 5 distinct ranks (bitmask of popcount 5), non-flush.
constexpr std::array<uint32_t, 8192> make_unique5_table() noexcept {
  std::array<uint32_t, 8192> tbl{};
  const auto straights = make_straight_table();
  for (uint32_t mask = 0; mask < 8192; ++mask) {
    if (std::popcount(mask) != 5) continue;
    if (straights[mask]) {
      tbl[mask] = pack_score(4, straights[mask], 0, 0, 0, 0);
    } else {
      uint32_t r[5]{};
      int idx = 0;
      for (int bit = 12; bit >= 0; --bit) {
        if (mask & (1u << bit)) r[idx++] = static_cast<uint32_t>(bit);
      }
      tbl[mask] = pack_score(0, r[0], r[1], r[2], r[3], r[4]);
    }
  }
  return tbl;
}

// Precomputed score for any 5 distinct ranks of the same suit (flush or straight flush).
constexpr std::array<uint32_t, 8192> make_flush5_table() noexcept {
  std::array<uint32_t, 8192> tbl{};
  const auto straights = make_straight_table();
  for (uint32_t mask = 0; mask < 8192; ++mask) {
    if (std::popcount(mask) != 5) continue;
    if (straights[mask]) {
      tbl[mask] = pack_score(8, straights[mask], 0, 0, 0, 0);
    } else {
      uint32_t r[5]{};
      int idx = 0;
      for (int bit = 12; bit >= 0; --bit) {
        if (mask & (1u << bit)) r[idx++] = static_cast<uint32_t>(bit);
      }
      tbl[mask] = pack_score(5, r[0], r[1], r[2], r[3], r[4]);
    }
  }
  return tbl;
}

inline constexpr auto kUnique5 = make_unique5_table();
inline constexpr auto kFlush5 = make_flush5_table();

}  // namespace

uint32_t eval_5cards(Card c0, Card c1, Card c2, Card c3, Card c4) noexcept {
  const uint32_t r0 = card_rank(c0);
  const uint32_t r1 = card_rank(c1);
  const uint32_t r2 = card_rank(c2);
  const uint32_t r3 = card_rank(c3);
  const uint32_t r4 = card_rank(c4);

  const uint32_t rmask =
      (1u << r0) | (1u << r1) | (1u << r2) | (1u << r3) | (1u << r4);

  const bool is_flush = (card_suit(c0) == card_suit(c1)) &&
                        (card_suit(c0) == card_suit(c2)) &&
                        (card_suit(c0) == card_suit(c3)) &&
                        (card_suit(c0) == card_suit(c4));

  if (is_flush) return kFlush5[rmask];
  if (std::popcount(rmask) == 5) return kUnique5[rmask];

  uint8_t counts[13]{};
  ++counts[r0];
  ++counts[r1];
  ++counts[r2];
  ++counts[r3];
  ++counts[r4];

  int quad = -1, trip = -1, pair_hi = -1, pair_lo = -1;
  uint32_t kickers[3]{};
  int num_kickers = 0;

  for (int r = 12; r >= 0; --r) {
    switch (counts[r]) {
      case 4: quad = r; break;
      case 3: trip = r; break;
      case 2:
        if (pair_hi < 0) pair_hi = r;
        else pair_lo = r;
        break;
      case 1:
        kickers[num_kickers++] = static_cast<uint32_t>(r);
        break;
      default: break;
    }
  }

  if (quad >= 0) return pack_score(7, quad, kickers[0], 0, 0, 0);
  if (trip >= 0 && pair_hi >= 0) return pack_score(6, trip, pair_hi, 0, 0, 0);
  if (trip >= 0) return pack_score(3, trip, kickers[0], kickers[1], 0, 0);
  if (pair_lo >= 0) return pack_score(2, pair_hi, pair_lo, kickers[0], 0, 0);
  return pack_score(1, pair_hi, kickers[0], kickers[1], kickers[2], 0);
}

RiverBoardTable RiverBoardTable::build(const std::array<Card, 5>& board) {
  RiverBoardTable t{};
  t.board = board;
  t.card_to_local.fill(-1);

  for (Card c : board) t.board_mask |= card_bit(c);

  int local_idx = 0;
  for (Card c = 0; c < kDeckSize; ++c) {
    if (!(t.board_mask & card_bit(c))) {
      t.card_to_local[c] = static_cast<int8_t>(local_idx);
      t.local_to_card[local_idx] = c;
      ++local_idx;
    }
  }

  // Board-only 5-card score (for NLHE when playing the board).
  const uint32_t board_only_score =
      eval_5cards(board[0], board[1], board[2], board[3], board[4]);

  // All 10 board triples (i < j < k) for PLO, and all 5 board quads for NLHE 1-hole-card hands.
  constexpr int kTriples[10][3] = {
      {0, 1, 2}, {0, 1, 3}, {0, 1, 4}, {0, 2, 3}, {0, 2, 4},
      {0, 3, 4}, {1, 2, 3}, {1, 2, 4}, {1, 3, 4}, {2, 3, 4}};
  constexpr int kQuads[5][4] = {
      {0, 1, 2, 3}, {0, 1, 2, 4}, {0, 1, 3, 4}, {0, 2, 3, 4}, {1, 2, 3, 4}};

  // Best 1-hole-card score per local card (for NLHE).
  std::array<uint32_t, kRiverRemaining> one_card_best{};
  for (int i = 0; i < kRiverRemaining; ++i) {
    Card c = t.local_to_card[i];
    uint32_t best = board_only_score;
    for (const auto& q : kQuads) {
      best = std::max(best, eval_5cards(c, board[q[0]], board[q[1]], board[q[2]], board[q[3]]));
    }
    one_card_best[i] = best;
  }

  for (int c1 = 1; c1 < kRiverRemaining; ++c1) {
    const Card card1 = t.local_to_card[c1];
    const int32_t base = kComb.ncr[c1][2];
    for (int c0 = 0; c0 < c1; ++c0) {
      const Card card0 = t.local_to_card[c0];
      uint32_t best_plo = 0;
      for (const auto& tr : kTriples) {
        best_plo = std::max(best_plo, eval_5cards(card0, card1, board[tr[0]], board[tr[1]], board[tr[2]]));
      }
      const int32_t idx = c0 + base;
      t.plo_pair_score[idx] = best_plo;
      t.nlhe_score[idx] = std::max({best_plo, one_card_best[c0], one_card_best[c1]});
    }
  }

  return t;
}

namespace {

SortedRiverHands pack_sorted_hands(int k, const std::vector<uint32_t>& raw_scores,
                                   const std::vector<uint32_t>& raw_packed) {
  const int n = static_cast<int>(raw_scores.size());
  SortedRiverHands out;
  out.k = k;
  out.num_combos = n;

  // Compress distinct raw scores into dense ranks [0 .. num_ranks - 1].
  std::vector<uint32_t> uniq = raw_scores;
  std::sort(uniq.begin(), uniq.end());
  uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());

  const int num_ranks = static_cast<int>(uniq.size());
  out.num_ranks = num_ranks;
  out.combo_dense_rank.resize(n);
  out.rank_offsets.assign(num_ranks + 1, 0);

  for (int i = 0; i < n; ++i) {
    auto it = std::lower_bound(uniq.begin(), uniq.end(), raw_scores[i]);
    uint16_t r = static_cast<uint16_t>(it - uniq.begin());
    out.combo_dense_rank[i] = r;
    ++out.rank_offsets[r + 1];
  }

  for (int r = 0; r < num_ranks; ++r) {
    out.rank_offsets[r + 1] += out.rank_offsets[r];
  }

  std::vector<int32_t> write_pos = out.rank_offsets;
  out.sorted_packed.resize(n);
  out.sorted_to_combo.resize(n);
  out.combo_to_sorted.resize(n);

  for (int i = 0; i < n; ++i) {
    int32_t dst = write_pos[out.combo_dense_rank[i]]++;
    out.sorted_packed[dst] = raw_packed[i];
    out.sorted_to_combo[dst] = i;
    out.combo_to_sorted[i] = dst;
  }

  return out;
}

}  // namespace

SortedRiverHands build_plo4_river_hands(const RiverBoardTable& table) {
  std::vector<uint32_t> scores(kNumPlo4RiverCombos);
  std::vector<uint32_t> packed(kNumPlo4RiverCombos);

  const uint32_t* __restrict__ p = table.plo_pair_score.data();

  // Iterate in co-lexicographic order so index increments sequentially (zero index math in inner loop).
  int32_t idx = 0;
  for (int c3 = 3; c3 < kRiverRemaining; ++c3) {
    const int32_t b3 = kComb.ncr[c3][2];
    const uint32_t p3 = static_cast<uint32_t>(c3) << 24;
    for (int c2 = 2; c2 < c3; ++c2) {
      const int32_t b2 = kComb.ncr[c2][2];
      const uint32_t s23 = p[c2 + b3];
      const uint32_t p23 = p3 | (static_cast<uint32_t>(c2) << 16);
      for (int c1 = 1; c1 < c2; ++c1) {
        const int32_t b1 = kComb.ncr[c1][2];
        const uint32_t s123 = std::max({s23, p[c1 + b2], p[c1 + b3]});
        const uint32_t p123 = p23 | (static_cast<uint32_t>(c1) << 8);
        for (int c0 = 0; c0 < c1; ++c0) {
          uint32_t best = std::max({s123, p[c0 + b1], p[c0 + b2], p[c0 + b3]});
          scores[idx] = best;
          packed[idx] = p123 | static_cast<uint32_t>(c0);
          ++idx;
        }
      }
    }
  }

  return pack_sorted_hands(4, scores, packed);
}

SortedRiverHands build_plo5_river_hands(const RiverBoardTable& table) {
  std::vector<uint32_t> scores(kNumPlo5RiverCombos);
  std::vector<uint32_t> packed(kNumPlo5RiverCombos);

  const uint32_t* __restrict__ p = table.plo_pair_score.data();

  // 6-bit card packing fits all 5 local river card IDs [0..46] in 30 bits of a single uint32_t.
  int32_t idx = 0;
  for (int c4 = 4; c4 < kRiverRemaining; ++c4) {
    const int32_t b4 = kComb.ncr[c4][2];
    const uint32_t p4 = static_cast<uint32_t>(c4) << 24;
    for (int c3 = 3; c3 < c4; ++c3) {
      const int32_t b3 = kComb.ncr[c3][2];
      const uint32_t s34 = p[c3 + b4];
      const uint32_t p34 = p4 | (static_cast<uint32_t>(c3) << 18);
      for (int c2 = 2; c2 < c3; ++c2) {
        const int32_t b2 = kComb.ncr[c2][2];
        const uint32_t s234 = std::max({s34, p[c2 + b3], p[c2 + b4]});
        const uint32_t p234 = p34 | (static_cast<uint32_t>(c2) << 12);
        for (int c1 = 1; c1 < c2; ++c1) {
          const int32_t b1 = kComb.ncr[c1][2];
          const uint32_t s1234 = std::max({s234, p[c1 + b2], p[c1 + b3], p[c1 + b4]});
          const uint32_t p1234 = p234 | (static_cast<uint32_t>(c1) << 6);
          for (int c0 = 0; c0 < c1; ++c0) {
            uint32_t best = std::max({s1234, p[c0 + b1], p[c0 + b2], p[c0 + b3], p[c0 + b4]});
            scores[idx] = best;
            packed[idx] = p1234 | static_cast<uint32_t>(c0);
            ++idx;
          }
        }
      }
    }
  }

  return pack_sorted_hands(5, scores, packed);
}

SortedRiverHands build_nlhe_river_hands(const RiverBoardTable& table) {
  std::vector<uint32_t> scores(kNumNlheRiverCombos);
  std::vector<uint32_t> packed(kNumNlheRiverCombos);

  int32_t idx = 0;
  for (int c1 = 1; c1 < kRiverRemaining; ++c1) {
    const uint32_t p1 = static_cast<uint32_t>(c1) << 8;
    for (int c0 = 0; c0 < c1; ++c0) {
      scores[idx] = table.nlhe_score[idx];
      packed[idx] = p1 | static_cast<uint32_t>(c0);
      ++idx;
    }
  }

  return pack_sorted_hands(2, scores, packed);
}

CompactedRiverSpot compact_river_hands(const SortedRiverHands& full_hands,
                                       const std::vector<float>& oop_sorted,
                                       const std::vector<float>& ip_sorted) {
  CompactedRiverSpot out;
  out.hands.k = full_hands.k;
  out.hands.rank_offsets.push_back(0);
  out.hands.combo_to_sorted.assign(full_hands.combo_to_sorted.size(), -1);
  out.hands.combo_dense_rank = full_hands.combo_dense_rank;

  for (int g = 0; g < full_hands.num_ranks; ++g) {
    const int beg = full_hands.rank_offsets[g];
    const int end = full_hands.rank_offsets[g + 1];
    int group_added = 0;
    for (int s = beg; s < end; ++s) {
      if (oop_sorted[s] == 0.0f && ip_sorted[s] == 0.0f) continue;
      int32_t dst = static_cast<int32_t>(out.hands.sorted_packed.size());
      out.hands.sorted_packed.push_back(full_hands.sorted_packed[s]);
      int32_t orig_combo = full_hands.sorted_to_combo[s];
      out.hands.sorted_to_combo.push_back(orig_combo);
      out.hands.combo_to_sorted[orig_combo] = dst;
      out.oop_compact.push_back(oop_sorted[s]);
      out.ip_compact.push_back(ip_sorted[s]);
      out.compact_to_orig_sorted.push_back(s);
      ++group_added;
    }
    if (group_added > 0) {
      out.hands.rank_offsets.push_back(static_cast<int32_t>(out.hands.sorted_packed.size()));
    }
  }

  out.hands.num_combos = static_cast<int>(out.hands.sorted_packed.size());
  out.hands.num_ranks = static_cast<int>(out.hands.rank_offsets.size()) - 1;
  return out;
}

}  // namespace solver
