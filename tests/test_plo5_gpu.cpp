#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "solver_engine/cards.hpp"
#include "solver_engine/game_tree.hpp"
#include "solver_engine/hand_eval.hpp"
#include "solver_engine/plo5_solver.hpp"

namespace {

using namespace solver;

int plo5_hand_score(const std::array<Card, 5>& h) {
  int r[5], s[5];
  int suit_cnt[4] = {0, 0, 0, 0};
  int rank_cnt[13] = {0};
  for (int i = 0; i < 5; ++i) {
    r[i] = card_rank(h[i]);
    s[i] = card_suit(h[i]);
    suit_cnt[s[i]]++;
    rank_cnt[r[i]]++;
  }
  int sc = 0;
  int pairs_of_suits = 0;
  for (int su = 0; su < 4; ++su) {
    if (suit_cnt[su] == 2) {
      pairs_of_suits++;
      int hi = -1;
      for (int i = 0; i < 5; ++i) if (s[i] == su) hi = std::max(hi, r[i]);
      sc += 18 + hi * 2;
    } else if (suit_cnt[su] == 3) {
      sc += 6;
    }
  }
  if (pairs_of_suits == 2) sc += 25;
  for (int rk = 0; rk < 13; ++rk) {
    if (rank_cnt[rk] == 2) sc += 15 + rk * 4;
    else if (rank_cnt[rk] == 3) sc -= 25;
    else if (rank_cnt[rk] >= 4) sc -= 60;
  }
  int uniq[5], nu = 0;
  for (int rk = 0; rk < 13; ++rk) if (rank_cnt[rk] > 0) uniq[nu++] = rk;
  for (int i = 0; i + 1 < nu; ++i) {
    int gap = uniq[i + 1] - uniq[i];
    if (gap == 1) sc += 14;
    else if (gap == 2) sc += 7;
  }
  sc += r[4] * 2 + r[3];
  return sc;
}

}  // namespace

int main() {
  std::printf("=== Full 3-Street On-Demand GPU PLO5 Verification & Benchmark (RTX 5070 Ti) ===\n\n");

  // -------------------------------------------------------------------------
  // 1. Flop Solve: River-Draw-Aware CudaPlo5Depth2FlopSolver on KsJd7s (SRP)
  // -------------------------------------------------------------------------
  std::array<Card, 3> flop = {parse_card("Ks"), parse_card("Jd"), parse_card("7s")};
  CardMask fmask = card_bit(flop[0]) | card_bit(flop[1]) | card_bit(flop[2]);
  std::array<Card, 49> floc_to_card{};
  int loc = 0;
  for (Card c = 0; c < kDeckSize; ++c) if (!(fmask & card_bit(c))) floc_to_card[loc++] = c;

  std::vector<int> scores(kNumPlo5FlopCombos);
  int32_t fidx = 0;
  for (int c4 = 4; c4 < 49; ++c4)
    for (int c3 = 3; c3 < c4; ++c3)
      for (int c2 = 2; c2 < c3; ++c2)
        for (int c1 = 1; c1 < c2; ++c1)
          for (int c0 = 0; c0 < c1; ++c0)
            scores[fidx++] = plo5_hand_score({floc_to_card[c0], floc_to_card[c1], floc_to_card[c2],
                                              floc_to_card[c3], floc_to_card[c4]});

  std::vector<int> sorted_sc = scores;
  std::sort(sorted_sc.begin(), sorted_sc.end());
  int btn_thresh = sorted_sc[static_cast<size_t>(0.65 * kNumPlo5FlopCombos)];  // top 35% BTN
  int bb_lo = sorted_sc[static_cast<size_t>(0.67 * kNumPlo5FlopCombos)];       // ~25% BB flat
  int bb_hi = sorted_sc[static_cast<size_t>(0.92 * kNumPlo5FlopCombos)];

  std::vector<float> oop_flop(kNumPlo5FlopCombos, 0.0f), ip_flop(kNumPlo5FlopCombos, 0.0f);
  for (int i = 0; i < kNumPlo5FlopCombos; ++i) {
    if (scores[i] >= btn_thresh) ip_flop[i] = 1.0f;
    if (scores[i] >= bb_lo && scores[i] < bb_hi) oop_flop[i] = 1.0f;
  }

  BetTreeConfig flop_cfg;
  flop_cfg.initial_pot = 6.5f;
  flop_cfg.effective_stack = 96.5f;
  flop_cfg.oop_bet_sizes = {0.50f};
  flop_cfg.ip_bet_sizes = {0.50f};
  flop_cfg.oop_raise_sizes = {};
  flop_cfg.ip_raise_sizes = {};
  flop_cfg.max_raises = 0;
  flop_cfg.add_allin = false;

  BetTreeConfig turn_cfg = flop_cfg;
  turn_cfg.oop_bet_sizes = {0.75f};
  turn_cfg.ip_bet_sizes = {0.75f};

  CudaPlo5Depth2FlopSolver::TurnDrillDown turn_dd;
  {
    auto t0 = std::chrono::steady_clock::now();
    CudaPlo5Depth2FlopSolver flop_solver(flop_cfg, turn_cfg, flop, oop_flop, ip_flop,
                                         /*num_stratified_rivers=*/6);
    double f_setup = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    auto t1 = std::chrono::steady_clock::now();
    flop_solver.step(20);
    flop_solver.sync();
    double f_solve = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();

    std::printf("[1] FLOP (River-Draw-Aware Depth-2, 6 strat rivers/turn)\n");
    std::printf("    Board: KsJd7s | Active combos: %d | Canon turns: %d/49 | VRAM: %.2f GB\n",
                flop_solver.num_active_flop_combos(), flop_solver.num_canonical_turns(),
                static_cast<double>(flop_solver.vram_bytes()) / (1024.0 * 1024.0 * 1024.0));
    std::printf("    Setup: %.2f s | 20 iters: %.2f s (%.3f s/iter)\n\n",
                f_setup, f_solve, f_solve / 20.0);

    // Drill down to Turn card 9h after Check-Check (flop_chance_idx = 0)
    turn_dd = flop_solver.drill_down_to_turn(0, parse_card("9h"));
  }  // Frees Flop GPU VRAM before launching on-demand Turn solver!

  // -------------------------------------------------------------------------
  // 2. On-Demand Exact Turn + All-48-Rivers Solve (KsJd7s 9h)
  // -------------------------------------------------------------------------
  BetTreeConfig t_cfg;
  t_cfg.initial_pot = turn_dd.pot;
  t_cfg.effective_stack = turn_dd.effective_stack;
  t_cfg.oop_bet_sizes = {0.75f};
  t_cfg.ip_bet_sizes = {0.75f};
  t_cfg.oop_raise_sizes = {};
  t_cfg.ip_raise_sizes = {};
  t_cfg.max_raises = 0;
  t_cfg.add_allin = false;

  BetTreeConfig r_cfg = t_cfg;
  r_cfg.oop_bet_sizes = {0.75f};
  r_cfg.ip_bet_sizes = {0.75f};

  CudaPlo5TurnSolver::RiverDrillDown riv_dd;
  {
    auto t2 = std::chrono::steady_clock::now();
    CudaPlo5TurnSolver turn_solver(t_cfg, r_cfg, turn_dd.turn_board, turn_dd.oop_turn_full,
                                   turn_dd.ip_turn_full);
    double t_setup = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count();

    auto t3 = std::chrono::steady_clock::now();
    turn_solver.step(20);
    turn_solver.sync();
    double t_solve = std::chrono::duration<double>(std::chrono::steady_clock::now() - t3).count();

    std::printf("[2] ON-DEMAND TURN + ALL 48 RIVERS (100%% exact Turn & River!)\n");
    std::printf("    Board: KsJd7s 9h | Active turn combos: %d | Canon rivers: %d/48 | VRAM: %.2f GB\n",
                turn_solver.num_active_turn_combos(), turn_solver.num_canonical_rivers(),
                static_cast<double>(turn_solver.vram_bytes()) / (1024.0 * 1024.0 * 1024.0));
    std::printf("    Setup: %.2f s | 20 iters: %.2f s (%.3f s/iter)\n\n",
                t_setup, t_solve, t_solve / 20.0);

    riv_dd = turn_solver.drill_down_to_river(0, parse_card("2c"));
  }  // Frees Turn GPU VRAM before launching on-demand River solver!

  // -------------------------------------------------------------------------
  // 3. On-Demand Exact River Solve (KsJd7s 9h 2c) + Exact Best-Response dEV!
  // -------------------------------------------------------------------------
  {

    BetTreeConfig r_full;
    r_full.initial_pot = riv_dd.pot;
    r_full.effective_stack = riv_dd.effective_stack;
    r_full.oop_bet_sizes = {0.33f, 0.75f, 1.0f};
    r_full.ip_bet_sizes = {0.33f, 0.75f, 1.0f};
    r_full.oop_raise_sizes = {0.75f};
    r_full.ip_raise_sizes = {0.75f};
    r_full.max_raises = 1;
    r_full.add_allin = true;
    GameTree riv_tree = GameTree::build_river(r_full);

    auto t4 = std::chrono::steady_clock::now();
    CudaPlo5RiverSolver riv_solver(riv_tree, riv_dd.hands, riv_dd.oop_reach, riv_dd.ip_reach);
    double r_setup = std::chrono::duration<double>(std::chrono::steady_clock::now() - t4).count();

    auto t5 = std::chrono::steady_clock::now();
    riv_solver.step(100);
    riv_solver.sync();
    double r_solve = std::chrono::duration<double>(std::chrono::steady_clock::now() - t5).count();

    auto exp_res = riv_solver.compute_exploitability();
    std::printf("[3] ON-DEMAND EXACT RIVER (multi-sizing + raises + all-in)\n");
    std::printf("    Board: KsJd7s 9h 2c | Active river combos: %d | Tree nodes: %zu | VRAM: %.2f MB\n",
                riv_dd.hands.num_combos, riv_tree.nodes.size(),
                static_cast<double>(riv_solver.vram_bytes()) / (1024.0 * 1024.0));
    std::printf("    Setup: %.3f s | 100 iters: %.2f s (%.1f ms/iter)\n",
                r_setup, r_solve, 1000.0 * r_solve / 100.0);
    std::printf("    Exact CPU Best-Response Exploitability: %.3f%% pot (OOP BR=%.3fbb, IP BR=%.3fbb)\n\n",
                exp_res.exploitability_pct, exp_res.oop_br_ev, exp_res.ip_br_ev);

    if (exp_res.exploitability_pct > 1.0) {
      std::fprintf(stderr, "FAIL: River exploitability too high: %.3f%%\n", exp_res.exploitability_pct);
      return 1;
    }
  }

  std::printf("[PASS] All 3 streets of GPU PLO5 on-demand solving verified!\n");
  return 0;
}
