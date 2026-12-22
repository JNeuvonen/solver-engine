#include "solver_engine/turn_solver.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <thread>

namespace solver {

TurnBoardData TurnBoardData::build(const std::array<Card, 4>& turn_board, int k) {
  assert(k == 2 || k == 4);
  TurnBoardData d;
  d.k = k;
  d.board = turn_board;
  d.card_to_local.fill(-1);

  for (Card c : turn_board) d.board_mask |= card_bit(c);

  int loc = 0;
  for (Card c = 0; c < kDeckSize; ++c) {
    if (!(d.board_mask & card_bit(c))) {
      d.card_to_local[c] = static_cast<int8_t>(loc);
      d.local_to_card[loc] = c;
      ++loc;
    }
  }
  assert(loc == kTurnRemaining);

  d.num_turn_combos = (k == 2) ? kNumNlheTurnCombos : kNumPlo4TurnCombos;
  d.num_river_combos = (k == 2) ? kNumNlheRiverCombos : kNumPlo4RiverCombos;
  d.turn_packed.resize(d.num_turn_combos);
  d.turn_to_full_colex.resize(d.num_turn_combos);
  for (int i = 0; i < d.num_turn_combos; ++i) d.turn_to_full_colex[i] = i;

  if (k == 2) {
    int32_t idx = 0;
    for (int c1 = 1; c1 < kTurnRemaining; ++c1) {
      for (int c0 = 0; c0 < c1; ++c0) {
        d.turn_packed[idx++] = static_cast<uint32_t>(c0) | (static_cast<uint32_t>(c1) << 8);
      }
    }
  } else {
    int32_t idx = 0;
    for (int c3 = 3; c3 < kTurnRemaining; ++c3) {
      for (int c2 = 2; c2 < c3; ++c2) {
        for (int c1 = 1; c1 < c2; ++c1) {
          for (int c0 = 0; c0 < c1; ++c0) {
            d.turn_packed[idx++] = static_cast<uint32_t>(c0) |
                                   (static_cast<uint32_t>(c1) << 8) |
                                   (static_cast<uint32_t>(c2) << 16) |
                                   (static_cast<uint32_t>(c3) << 24);
          }
        }
      }
    }
  }

  d.river_hands.resize(kTurnRemaining);
  d.river_to_turn.resize(kTurnRemaining);

  const int n_threads = (k == 4)
      ? std::min<int>(kTurnRemaining, std::max<int>(1, static_cast<int>(std::thread::hardware_concurrency())))
      : 1;
  std::atomic<int> next_r{0};
  auto build_worker = [&]() {
    while (true) {
      int r = next_r.fetch_add(1);
      if (r >= kTurnRemaining) break;
      std::array<Card, 5> rboard = {turn_board[0], turn_board[1], turn_board[2], turn_board[3],
                                    d.local_to_card[r]};
      auto rtable = RiverBoardTable::build(rboard);
      d.river_hands[r] = (k == 2) ? build_nlhe_river_hands(rtable) : build_plo4_river_hands(rtable);

      std::array<int, kRiverRemaining> rloc_to_tloc{};
      for (int rc = 0; rc < kRiverRemaining; ++rc) {
        rloc_to_tloc[rc] = d.card_to_local[rtable.local_to_card[rc]];
      }

      auto& map_vec = d.river_to_turn[r];
      map_vec.resize(d.num_river_combos);
      const auto& packed = d.river_hands[r].sorted_packed;

      if (k == 2) {
        for (int s = 0; s < d.num_river_combos; ++s) {
          uint32_t p = packed[s];
          int t0 = rloc_to_tloc[p & 0xFF];
          int t1 = rloc_to_tloc[(p >> 8) & 0xFF];
          map_vec[s] = colex2(t0, t1);
        }
      } else {
        for (int s = 0; s < d.num_river_combos; ++s) {
          uint32_t p = packed[s];
          int t0 = rloc_to_tloc[p & 0xFF];
          int t1 = rloc_to_tloc[(p >> 8) & 0xFF];
          int t2 = rloc_to_tloc[(p >> 16) & 0xFF];
          int t3 = rloc_to_tloc[(p >> 24) & 0xFF];
          map_vec[s] = colex4(t0, t1, t2, t3);
        }
      }
    }
  };
  if (n_threads <= 1) {
    build_worker();
  } else {
    std::vector<std::thread> ths;
    ths.reserve(static_cast<size_t>(n_threads));
    for (int t = 0; t < n_threads; ++t) ths.emplace_back(build_worker);
    for (auto& th : ths) th.join();
  }

  return d;
}

TurnBoardData TurnBoardData::build_compacted(const std::array<Card, 4>& turn_board, int k,
                                             std::span<const float> oop_turn_full,
                                             std::span<const float> ip_turn_full,
                                             std::vector<float>& out_oop_compact,
                                             std::vector<float>& out_ip_compact) {
  TurnBoardData full = TurnBoardData::build(turn_board, k);
  const int full_n_turn = full.num_turn_combos;

  std::vector<int32_t> full_to_act(full_n_turn, -1);
  TurnBoardData cmp;
  cmp.k = k;
  cmp.board = full.board;
  cmp.board_mask = full.board_mask;
  cmp.card_to_local = full.card_to_local;
  cmp.local_to_card = full.local_to_card;

  out_oop_compact.clear();
  out_ip_compact.clear();
  for (int t = 0; t < full_n_turn; ++t) {
    if (oop_turn_full[t] == 0.0f && ip_turn_full[t] == 0.0f) continue;
    int32_t act_id = static_cast<int32_t>(cmp.turn_packed.size());
    full_to_act[t] = act_id;
    cmp.turn_packed.push_back(full.turn_packed[t]);
    cmp.turn_to_full_colex.push_back(t);
    out_oop_compact.push_back(oop_turn_full[t]);
    out_ip_compact.push_back(ip_turn_full[t]);
  }
  cmp.num_turn_combos = static_cast<int>(cmp.turn_packed.size());

  cmp.river_hands.resize(kTurnRemaining);
  cmp.river_to_turn.resize(kTurnRemaining);
  const int n_threads = (k == 4)
      ? std::min<int>(kTurnRemaining, std::max<int>(1, static_cast<int>(std::thread::hardware_concurrency())))
      : 1;
  std::atomic<int> next_r{0};
  auto cmp_worker = [&]() {
    while (true) {
      int r = next_r.fetch_add(1);
      if (r >= kTurnRemaining) break;
      const auto& rh = full.river_hands[r];
      const auto& r2t = full.river_to_turn[r];

      SortedRiverHands crh;
      crh.k = k;
      crh.rank_offsets.push_back(0);
      auto& cr2t = cmp.river_to_turn[r];

      for (int g = 0; g < rh.num_ranks; ++g) {
        int added = 0;
        for (int s = rh.rank_offsets[g]; s < rh.rank_offsets[g + 1]; ++s) {
          int32_t act_t = full_to_act[r2t[s]];
          if (act_t < 0) continue;
          crh.sorted_packed.push_back(rh.sorted_packed[s]);
          crh.sorted_to_combo.push_back(rh.sorted_to_combo[s]);
          cr2t.push_back(act_t);
          ++added;
        }
        if (added > 0) {
          crh.rank_offsets.push_back(static_cast<int32_t>(crh.sorted_packed.size()));
        }
      }
      crh.num_combos = static_cast<int>(crh.sorted_packed.size());
      crh.num_ranks = static_cast<int>(crh.rank_offsets.size()) - 1;
      cmp.river_hands[r] = std::move(crh);
    }
  };
  if (n_threads <= 1) {
    cmp_worker();
  } else {
    std::vector<std::thread> ths;
    ths.reserve(static_cast<size_t>(n_threads));
    for (int t = 0; t < n_threads; ++t) ths.emplace_back(cmp_worker);
    for (auto& th : ths) th.join();
  }
  int max_riv_n = 0;
  for (int r = 0; r < kTurnRemaining; ++r) {
    max_riv_n = std::max(max_riv_n, cmp.river_hands[r].num_combos);
  }

  cmp.num_river_combos = max_riv_n;
  return cmp;
}

}  // namespace solver
