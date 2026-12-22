#include "solver_engine/semantic_query.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <numeric>

namespace solver {

const char* made_bucket_name(MadeBucket b) noexcept {
  switch (b) {
    case MadeBucket::HighCard: return "High Card";
    case MadeBucket::LowPair: return "Mid/Low Pair";
    case MadeBucket::TopPair: return "Top Pair";
    case MadeBucket::Overpair: return "Overpair";
    case MadeBucket::TwoPair: return "Two Pair";
    case MadeBucket::Set: return "Set/Trips";
    case MadeBucket::Straight: return "Straight";
    case MadeBucket::Flush: return "Flush";
    case MadeBucket::FullHouse: return "Full House";
    case MadeBucket::Quads: return "Quads";
    case MadeBucket::StraightFlush: return "Straight Flush";
    case MadeBucket::Nuts: return "Nuts";
    default: return "?";
  }
}

const char* draw_bucket_name(DrawBucket b) noexcept {
  switch (b) {
    case DrawBucket::NoDraw: return "No Draw";
    case DrawBucket::BackdoorFD: return "Backdoor FD";
    case DrawBucket::Gutshot: return "Gutshot";
    case DrawBucket::OESD_Wrap8: return "OESD / 8+ Wrap";
    case DrawBucket::MonsterWrap13: return "13+ Nut Wrap";
    case DrawBucket::NonNutFD: return "Non-Nut FD";
    case DrawBucket::NutFD: return "Nut FD";
    default: return "?";
  }
}

namespace {

MadeBucket classify_made_from_score(uint32_t score, uint32_t nuts_score, int board_top_rank,
                                    const int hole_ranks[4], int k) noexcept {
  if (score == nuts_score) return MadeBucket::Nuts;
  const uint32_t cat = score >> 20;
  switch (cat) {
    case 8: return MadeBucket::StraightFlush;
    case 7: return MadeBucket::Quads;
    case 6: return MadeBucket::FullHouse;
    case 5: return MadeBucket::Flush;
    case 4: return MadeBucket::Straight;
    case 3: return MadeBucket::Set;
    case 2: return MadeBucket::TwoPair;
    case 1: {
      int pair_rank = static_cast<int>((score >> 16) & 0xF);
      int pocket_count = 0;
      for (int i = 0; i < k; ++i) {
        if (hole_ranks[i] == pair_rank) ++pocket_count;
      }
      if (pocket_count >= 2 && pair_rank > board_top_rank) return MadeBucket::Overpair;
      if (pair_rank >= board_top_rank) return MadeBucket::TopPair;
      return MadeBucket::LowPair;
    }
    default: return MadeBucket::HighCard;
  }
}

struct BoardBlockerInfo {
  int flush_suit = -1;       // Suit with >= 3 cards on board (-1 if none)
  int nut_flush_rank = -1;   // Highest rank of flush_suit NOT on board
  int snd_flush_rank = -1;   // 2nd highest rank of flush_suit NOT on board
  int top_board_rank = -1;
};

BoardBlockerInfo analyze_board_blockers(std::span<const Card> board) noexcept {
  BoardBlockerInfo info;
  int sc[4] = {0, 0, 0, 0};
  uint16_t suit_rank_mask[4] = {0, 0, 0, 0};
  for (Card c : board) {
    int r = card_rank(c), s = card_suit(c);
    if (r > info.top_board_rank) info.top_board_rank = r;
    ++sc[s];
    suit_rank_mask[s] |= static_cast<uint16_t>(1u << r);
  }
  for (int s = 0; s < 4; ++s) {
    if (sc[s] >= 3) {
      info.flush_suit = s;
      for (int r = 12; r >= 0; --r) {
        if (!(suit_rank_mask[s] & (1u << r))) {
          if (info.nut_flush_rank < 0) info.nut_flush_rank = r;
          else if (info.snd_flush_rank < 0) { info.snd_flush_rank = r; break; }
        }
      }
      break;
    }
  }
  return info;
}

uint8_t classify_blockers(const BoardBlockerInfo& bi, const Card hole[4], int k) noexcept {
  uint8_t flags = kBlockNone;
  for (int i = 0; i < k; ++i) {
    int r = card_rank(hole[i]);
    int s = card_suit(hole[i]);
    if (r == bi.top_board_rank) flags |= kBlockTopSet;
    if (bi.flush_suit >= 0 && s == bi.flush_suit) {
      if (r == bi.nut_flush_rank) flags |= kBlockNutFlush;
      if (r == bi.snd_flush_rank) flags |= kBlock2ndFlush;
    }
  }
  return flags;
}

}  // namespace

SemanticTable SemanticTable::build_river(const RiverBoardTable& table,
                                         const SortedRiverHands& hands) {
  SemanticTable sem;
  sem.k = hands.k;
  sem.num_combos = hands.num_combos;
  sem.made.resize(hands.num_combos);
  sem.draw.assign(hands.num_combos, DrawBucket::NoDraw);
  sem.blockers.resize(hands.num_combos);

  const BoardBlockerInfo bi = analyze_board_blockers(table.board);

  // Find exact nuts score on this board.
  uint32_t nuts_score = 0;
  if (hands.k == 2) {
    for (uint32_t sc : table.nlhe_score) nuts_score = std::max(nuts_score, sc);
  } else {
    for (uint32_t sc : table.plo_pair_score) nuts_score = std::max(nuts_score, sc);
  }

  for (int s = 0; s < hands.num_combos; ++s) {
    const uint32_t p = hands.sorted_packed[s];
    Card hole[4]{};
    int hr[4]{};
    uint32_t score = 0;

    if (hands.k == 2) {
      int c0 = p & 0xFF, c1 = (p >> 8) & 0xFF;
      hole[0] = table.local_to_card[c0];
      hole[1] = table.local_to_card[c1];
      hr[0] = card_rank(hole[0]);
      hr[1] = card_rank(hole[1]);
      score = table.nlhe_score[colex2(c0, c1)];
    } else {
      int c0 = p & 0xFF, c1 = (p >> 8) & 0xFF, c2 = (p >> 16) & 0xFF, c3 = (p >> 24) & 0xFF;
      hole[0] = table.local_to_card[c0];
      hole[1] = table.local_to_card[c1];
      hole[2] = table.local_to_card[c2];
      hole[3] = table.local_to_card[c3];
      for (int i = 0; i < 4; ++i) hr[i] = card_rank(hole[i]);
      score = std::max({table.plo_pair_score[colex2(c0, c1)],
                        table.plo_pair_score[colex2(c0, c2)],
                        table.plo_pair_score[colex2(c0, c3)],
                        table.plo_pair_score[colex2(c1, c2)],
                        table.plo_pair_score[colex2(c1, c3)],
                        table.plo_pair_score[colex2(c2, c3)]});
    }

    sem.made[s] = classify_made_from_score(score, nuts_score, bi.top_board_rank, hr, hands.k);
    sem.blockers[s] = classify_blockers(bi, hole, hands.k);
  }

  return sem;
}

SemanticTable SemanticTable::build_turn(const std::array<Card, 4>& board, int k,
                                        const std::array<Card, 48>& local_to_card,
                                        std::span<const uint32_t> turn_packed) {
  const int n = static_cast<int>(turn_packed.size());
  SemanticTable sem;
  sem.k = k;
  sem.num_combos = n;
  sem.made.assign(n, MadeBucket::HighCard);
  sem.draw.assign(n, DrawBucket::NoDraw);
  sem.blockers.assign(n, kBlockNone);

  const BoardBlockerInfo bi = analyze_board_blockers(board);

  // Detect flush-draw suits on the 4-card turn (any suit with exactly 2 cards on board).
  int b_suit_cnt[4] = {0, 0, 0, 0};
  uint16_t b_suit_rmask[4] = {0, 0, 0, 0};
  uint16_t board_rmask = 0;
  for (Card c : board) {
    ++b_suit_cnt[card_suit(c)];
    b_suit_rmask[card_suit(c)] |= static_cast<uint16_t>(1u << card_rank(c));
    board_rmask |= static_cast<uint16_t>(1u << card_rank(c));
  }

  int fd_nut_rank[4] = {-1, -1, -1, -1};
  for (int s = 0; s < 4; ++s) {
    if (b_suit_cnt[s] == 2) {
      for (int r = 12; r >= 0; --r) {
        if (!(b_suit_rmask[s] & (1u << r))) { fd_nut_rank[s] = r; break; }
      }
    }
  }

  // All 10 5-card straight rank bitmasks (A2345 .. TJQKA).
  constexpr uint16_t kStraightMasks[10] = {
      0x100F, 0x001F, 0x003E, 0x007C, 0x00F8, 0x01F0, 0x03E0, 0x07C0, 0x0F80, 0x1F00};

  // Precompute 2-card board rank masks (6 pairs of board cards) for exact PLO straight-out counting.
  uint16_t board_2masks[6]{};
  int m2 = 0;
  for (int i = 0; i < 4; ++i)
    for (int j = i + 1; j < 4; ++j)
      board_2masks[m2++] = static_cast<uint16_t>((1u << card_rank(board[i])) | (1u << card_rank(board[j])));

  for (int s = 0; s < n; ++s) {
    const uint32_t p = turn_packed[s];
    Card hole[4]{};
    int hr[4]{}, hs[4]{};
    int h_suit_cnt[4] = {0, 0, 0, 0};
    int h_suit_hi[4] = {-1, -1, -1, -1};
    uint16_t h_rmask = 0;

    for (int i = 0; i < k; ++i) {
      hole[i] = local_to_card[(p >> (8 * i)) & 0xFF];
      hr[i] = card_rank(hole[i]);
      hs[i] = card_suit(hole[i]);
      ++h_suit_cnt[hs[i]];
      h_suit_hi[hs[i]] = std::max(h_suit_hi[hs[i]], hr[i]);
      h_rmask |= static_cast<uint16_t>(1u << hr[i]);
    }

    sem.blockers[s] = classify_blockers(bi, hole, k);

    // Flush draw detection (requires 2 hole cards of a 2-board-card suit in PLO, or 2 in NLHE).
    DrawBucket db = DrawBucket::NoDraw;
    for (int suit = 0; suit < 4; ++suit) {
      if (b_suit_cnt[suit] == 2 && h_suit_cnt[suit] >= 2) {
        if (h_suit_hi[suit] == fd_nut_rank[suit]) db = DrawBucket::NutFD;
        else if (db < DrawBucket::NonNutFD) db = DrawBucket::NonNutFD;
      }
    }

    // Exact straight out counting (ranks that complete a straight on the river).
    uint16_t out_ranks = 0;
    if (k == 4) {
      // PLO4: needs 2 hole cards + 2 of 4 turn board cards + 1 river card = 5-card straight.
      for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
          if (hr[i] == hr[j]) continue;
          uint16_t h2 = static_cast<uint16_t>((1u << hr[i]) | (1u << hr[j]));
          for (int b = 0; b < 6; ++b) {
            uint16_t comb4 = h2 | board_2masks[b];
            if (std::popcount(comb4) != 4) continue;
            for (uint16_t sm : kStraightMasks) {
              if ((comb4 & sm) == comb4) out_ranks |= static_cast<uint16_t>(sm ^ comb4);
            }
          }
        }
      }
    } else {
      uint16_t all_r = h_rmask | board_rmask;
      for (uint16_t sm : kStraightMasks) {
        uint16_t miss = static_cast<uint16_t>(sm & ~all_r);
        if (std::popcount(miss) == 1) out_ranks |= miss;
      }
    }

    int approx_outs = std::popcount(out_ranks) * 4;
    if (db == DrawBucket::NoDraw) {
      if (approx_outs >= 13) db = DrawBucket::MonsterWrap13;
      else if (approx_outs >= 8) db = DrawBucket::OESD_Wrap8;
      else if (approx_outs >= 4) db = DrawBucket::Gutshot;
    }
    sem.draw[s] = db;
  }

  return sem;
}

SemanticMatrix aggregate_semantic_matrix(const SemanticTable& sem,
                                         std::span<const float> hero_reach,
                                         std::span<const float> node_strat,
                                         std::span<const float> node_ev,
                                         int num_actions,
                                         uint8_t required_blockers) {
  SemanticMatrix mat;
  mat.num_actions = num_actions;
  const int n = sem.num_combos;

  for (int s = 0; s < n; ++s) {
    const float r = hero_reach[s];
    if (r <= 1e-20f) continue;
    if ((sem.blockers[s] & required_blockers) != required_blockers) continue;

    auto& cell = mat.cells[static_cast<size_t>(sem.made[s])][static_cast<size_t>(sem.draw[s])];
    ++cell.combo_count;
    cell.reach_sum += static_cast<double>(r);
    cell.avg_ev += static_cast<double>(r) * static_cast<double>(node_ev[s]);
    for (int a = 0; a < num_actions; ++a) {
      cell.action_freq[a] +=
          static_cast<double>(r) * static_cast<double>(node_strat[static_cast<size_t>(a) * n + s]);
    }
  }

  for (auto& row : mat.cells) {
    for (auto& cell : row) {
      if (cell.reach_sum > 1e-20) {
        cell.avg_ev /= cell.reach_sum;
        for (int a = 0; a < num_actions; ++a) cell.action_freq[a] /= cell.reach_sum;
      }
    }
  }
  return mat;
}

std::vector<WhyNeighbor> find_why_neighbors(const RiverBoardTable& table,
                                            const SortedRiverHands& hands,
                                            const SemanticTable& sem,
                                            std::span<const float> hero_reach,
                                            std::span<const float> node_strat,
                                            std::span<const float> node_ev,
                                            int num_actions,
                                            int32_t target_sorted_idx,
                                            int max_neighbors) {
  const int n = hands.num_combos;
  const int k = hands.k;
  const uint32_t tp = hands.sorted_packed[target_sorted_idx];

  int t_cards[4]{};
  uint64_t t_mask = 0;
  for (int i = 0; i < k; ++i) {
    t_cards[i] = (tp >> (8 * i)) & 0xFF;
    t_mask |= (1ULL << t_cards[i]);
  }

  float t_freq[8]{};
  int t_primary = 0;
  for (int a = 0; a < num_actions; ++a) {
    t_freq[a] = node_strat[static_cast<size_t>(a) * n + target_sorted_idx];
    if (t_freq[a] > t_freq[t_primary]) t_primary = a;
  }
  const float t_ev = node_ev[target_sorted_idx];
  const MadeBucket t_made = sem.made[target_sorted_idx];
  const uint8_t t_blk = sem.blockers[target_sorted_idx];

  auto format_hand = [&](uint32_t p) {
    std::string out;
    for (int i = k - 1; i >= 0; --i) {
      out += card_to_str(table.local_to_card[(p >> (8 * i)) & 0xFF]);
    }
    return out;
  };

  std::vector<WhyNeighbor> candidates;
  // Enumerate all 1-card-different neighbors in O(k * 47) = ~188 lookups (microseconds!).
  for (int drop = 0; drop < k; ++drop) {
    for (int add = 0; add < kRiverRemaining; ++add) {
      if (t_mask & (1ULL << add)) continue;

      int nc[4] = {0, 0, 0, 0};
      for (int i = 0; i < k; ++i) nc[i] = (i == drop) ? add : t_cards[i];
      if (k == 2) {
        if (nc[0] > nc[1]) std::swap(nc[0], nc[1]);
      } else {
        if (nc[0] > nc[1]) std::swap(nc[0], nc[1]);
        if (nc[2] > nc[3]) std::swap(nc[2], nc[3]);
        if (nc[0] > nc[2]) std::swap(nc[0], nc[2]);
        if (nc[1] > nc[3]) std::swap(nc[1], nc[3]);
        if (nc[1] > nc[2]) std::swap(nc[1], nc[2]);
      }

      int32_t colex = (k == 2) ? colex2(nc[0], nc[1]) : colex4(nc[0], nc[1], nc[2], nc[3]);
      int32_t ns = hands.combo_to_sorted[colex];
      if (ns < 0 || hero_reach[ns] <= 1e-20f) continue;

      float l1 = 0.0f;
      int n_primary = 0;
      std::array<float, 8> n_freq{};
      for (int a = 0; a < num_actions; ++a) {
        n_freq[a] = node_strat[static_cast<size_t>(a) * n + ns];
        l1 += std::abs(n_freq[a] - t_freq[a]);
        if (n_freq[a] > n_freq[n_primary]) n_primary = a;
      }
      if (l1 < 0.15f && n_primary == t_primary) continue;

      WhyNeighbor wn;
      wn.neighbor_sorted_idx = ns;
      wn.hand_str = format_hand(hands.sorted_packed[ns]);
      wn.swap_desc = card_to_str(table.local_to_card[t_cards[drop]]) + " -> " +
                     card_to_str(table.local_to_card[add]);
      wn.l1_strategy_diff = l1;
      wn.ev_delta = node_ev[ns] - t_ev;
      wn.freqs = n_freq;

      if (sem.made[ns] != t_made) {
        wn.reasons.push_back(std::string(made_bucket_name(t_made)) + " -> " +
                             made_bucket_name(sem.made[ns]));
      }
      uint8_t n_blk = sem.blockers[ns];
      if ((n_blk & kBlockNutFlush) != (t_blk & kBlockNutFlush)) {
        wn.reasons.push_back((n_blk & kBlockNutFlush) ? "+Nut Flush Blocker" : "-Nut Flush Blocker");
      }
      if ((n_blk & kBlock2ndFlush) != (t_blk & kBlock2ndFlush)) {
        wn.reasons.push_back((n_blk & kBlock2ndFlush) ? "+2nd Flush Blocker" : "-2nd Flush Blocker");
      }
      if ((n_blk & kBlockTopSet) != (t_blk & kBlockTopSet)) {
        wn.reasons.push_back((n_blk & kBlockTopSet) ? "+Top Set Blocker" : "-Top Set Blocker");
      }
      if (wn.reasons.empty()) {
        wn.reasons.push_back("Kicker / Secondary Card Removal");
      }
      candidates.push_back(std::move(wn));
    }
  }

  std::sort(candidates.begin(), candidates.end(), [](const WhyNeighbor& a, const WhyNeighbor& b) {
    return a.l1_strategy_diff > b.l1_strategy_diff;
  });
  if (static_cast<int>(candidates.size()) > max_neighbors) {
    candidates.resize(max_neighbors);
  }
  return candidates;
}

}  // namespace solver
