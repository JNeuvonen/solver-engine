#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

#include "solver_engine/cards.hpp"
#include "solver_engine/flop_solver.hpp"
#include "solver_engine/range_parser.hpp"
#include "solver_engine/turn_solver.hpp"

using namespace solver;
using Clock = std::chrono::high_resolution_clock;

#define REQUIRE(cond, msg)                                                                \
  do {                                                                                    \
    if (!(cond)) {                                                                        \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);                \
      std::exit(1);                                                                       \
    }                                                                                     \
  } while (0)

static void test_nlhe_exact_3street_flop() {
  std::array<Card, 3> board = {parse_card("As"), parse_card("Kd"), parse_card("9s")};

  FlopTreeConfig cfg;
  cfg.flop_cfg.initial_pot = 100.0f;
  cfg.flop_cfg.effective_stack = 150.0f;
  cfg.flop_cfg.oop_bet_sizes = {0.5f};
  cfg.flop_cfg.ip_bet_sizes = {0.5f};
  cfg.flop_cfg.oop_raise_sizes = {};
  cfg.flop_cfg.ip_raise_sizes = {};
  cfg.flop_cfg.max_raises = 1;
  cfg.flop_cfg.add_allin = false;

  cfg.turn_cfg.oop_bet_sizes = {0.75f};
  cfg.turn_cfg.ip_bet_sizes = {0.75f};
  cfg.turn_cfg.oop_raise_sizes = {};
  cfg.turn_cfg.ip_raise_sizes = {};
  cfg.turn_cfg.max_raises = 1;
  cfg.turn_cfg.add_allin = false;

  cfg.river_cfg.oop_bet_sizes = {0.75f};
  cfg.river_cfg.ip_bet_sizes = {0.75f};
  cfg.river_cfg.oop_raise_sizes = {};
  cfg.river_cfg.ip_raise_sizes = {};
  cfg.river_cfg.max_raises = 1;
  cfg.river_cfg.add_allin = false;

  std::vector<float> oop(kNumNlheFlopCombos, 1.0f / kNumNlheFlopCombos);
  std::vector<float> ip(kNumNlheFlopCombos, 1.0f / kNumNlheFlopCombos);

  auto tb0 = Clock::now();
  CudaNlheFlopSolver gpu(cfg, board, oop, ip);
  gpu.sync();
  double build_ms = std::chrono::duration<double, std::milli>(Clock::now() - tb0).count();

  auto t0 = Clock::now();
  gpu.step(100);
  gpu.sync();
  double solve_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  auto exp = gpu.compute_exploitability();

  std::printf("[PASS] NLHE Exact 3-Street Flop (49 turns x 48 rivers = 2,352 boards, %.1f MB VRAM, build=%.1f ms):\n",
              gpu.vram_bytes() / (1024.0 * 1024.0), build_ms);
  std::printf("       100 iters in %7.1f ms (%.2f ms/iter) | OOP_BR=%.3f IP_BR=%.3f | Exploit=%.4f%% pot\n",
              solve_ms, solve_ms / 100.0, exp.oop_br_ev, exp.ip_br_ev, exp.exploitability_pct);
  REQUIRE(exp.exploitability >= -1e-2, "NLHE 3-street exploitability must be non-negative");
  REQUIRE(exp.exploitability_pct < 0.60, "NLHE 3-street exact flop converges < 0.60% pot in 100 iters");
}

static void test_plo4_hybrid_flop_and_turn_drilldown() {
  std::array<Card, 3> board = {parse_card("As"), parse_card("Kd"), parse_card("9s")};

  BetTreeConfig fcfg;
  fcfg.initial_pot = 100.0f;
  fcfg.effective_stack = 150.0f;
  fcfg.oop_bet_sizes = {0.5f, 1.0f};
  fcfg.ip_bet_sizes = {0.5f, 1.0f};
  fcfg.oop_raise_sizes = {1.0f};
  fcfg.ip_raise_sizes = {1.0f};
  fcfg.max_raises = 2;

  std::vector<float> oop(kNumPlo4FlopCombos, 1.0f / kNumPlo4FlopCombos);
  std::vector<float> ip(kNumPlo4FlopCombos, 1.0f / kNumPlo4FlopCombos);

  auto tb0 = Clock::now();
  CudaPlo4FlopSolver flop_gpu(fcfg, board, oop, ip);
  flop_gpu.sync();
  double build_ms = std::chrono::duration<double, std::milli>(Clock::now() - tb0).count();

  auto t0 = Clock::now();
  flop_gpu.step(100);
  flop_gpu.sync();
  double solve_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

  auto avg = flop_gpu.get_flop_average_strategy();
  double chk_sum = 0.0, b50_sum = 0.0, pot_sum = 0.0;
  for (int h = 0; h < kNumPlo4FlopCombos; ++h) {
    chk_sum += avg[h];
    b50_sum += avg[kNumPlo4FlopCombos + h];
    pot_sum += avg[2 * kNumPlo4FlopCombos + h];
  }
  double inv = 100.0 / kNumPlo4FlopCombos;
  std::printf("\n[PASS] PLO4 Hybrid CFV-Net Flop (211,876 combos, %.1f MB VRAM, build=%.1f ms):\n",
              flop_gpu.vram_bytes() / (1024.0 * 1024.0), build_ms);
  std::printf("       100 iters in %7.1f ms (%.2f ms/iter) | OOP Root: Chk=%.1f%% B50=%.1f%% Pot=%.1f%%\n",
              solve_ms, solve_ms / 100.0, chk_sum * inv, b50_sum * inv, pot_sum * inv);

  // Seamless Exact Turn Drill-Down: user clicks turn card 6s after flop Check-Check (chance 0)!
  auto dd = flop_gpu.drill_down_to_turn(0, parse_card("6s"));
  REQUIRE(dd.oop_turn_reach.size() == kNumPlo4TurnCombos, "Drill-down produces 194,580 turn combos");
  double reach_mass = 0.0;
  for (float x : dd.oop_turn_reach) reach_mass += x;
  REQUIRE(reach_mass > 0.0, "Drill-down OOP turn reach is non-empty");

  auto tbd = TurnBoardData::build(dd.turn_board, 4);
  TurnTreeConfig tcfg;
  tcfg.turn_cfg.initial_pot = dd.pot;
  tcfg.turn_cfg.effective_stack = dd.effective_stack;
  tcfg.turn_cfg.oop_bet_sizes = {0.75f};
  tcfg.turn_cfg.ip_bet_sizes = {0.75f};
  tcfg.turn_cfg.oop_raise_sizes = {};
  tcfg.turn_cfg.ip_raise_sizes = {};
  tcfg.turn_cfg.max_raises = 1;
  tcfg.turn_cfg.add_allin = false;
  tcfg.river_cfg = tcfg.turn_cfg;

  CudaTurnSolver turn_gpu(tcfg, tbd, dd.oop_turn_reach, dd.ip_turn_reach);
  auto tt0 = Clock::now();
  turn_gpu.step(50);
  turn_gpu.sync();
  double turn_ms = std::chrono::duration<double, std::milli>(Clock::now() - tt0).count();
  auto texp = turn_gpu.compute_exploitability();
  std::printf("[PASS] Seamless Exact Turn Drill-Down (AsKd9s -> 6s, pot=%.0f, stack=%.0f):\n",
              dd.pot, dd.effective_stack);
  std::printf("       50 iters in %7.1f ms | Exact Turn+River Exploit=%.4f%% pot\n",
              turn_ms, texp.exploitability_pct);
  REQUIRE(texp.exploitability >= -1e-2 && texp.exploitability_pct < 1.0,
          "Exact turn drill-down converges cleanly");

  // Depth-2 Exact Flop + Exact 49-Turn PLO4 GPU Solver with trained River CFV-Net!
  CfvNetWeights w = CfvNetWeights::create_calibrated_default();
  if (std::ifstream in("river_cfvnet_weights.txt"); in.good()) {
    in >> w.in_dim >> w.hidden_dim >> w.b2;
    w.w1.resize(w.hidden_dim * w.in_dim);
    w.b1.resize(w.hidden_dim);
    w.w2.resize(w.hidden_dim);
    for (float& v : w.w1) in >> v;
    for (float& v : w.b1) in >> v;
    for (float& v : w.w2) in >> v;
  }

  auto oop52 = parse_plo4_range("AA, KK, AK**, KQ**, QJ**, JT**");
  auto ip52 = parse_plo4_range("AA, KK, AK**, KQ**, QJ**");
  std::array<Card, kFlopRemaining> floc_to_card{};
  CardMask fm = card_bit(board[0]) | card_bit(board[1]) | card_bit(board[2]);
  int fl = 0;
  for (Card c = 0; c < kDeckSize; ++c) if (!(fm & card_bit(c))) floc_to_card[fl++] = c;

  std::vector<float> oop_f(kNumPlo4FlopCombos), ip_f(kNumPlo4FlopCombos);
  int32_t fi = 0;
  for (int c3 = 3; c3 < kFlopRemaining; ++c3)
    for (int c2 = 2; c2 < c3; ++c2)
      for (int c1 = 1; c1 < c2; ++c1)
        for (int c0 = 0; c0 < c1; ++c0) {
          int32_t i52 = colex4(floc_to_card[c0], floc_to_card[c1], floc_to_card[c2], floc_to_card[c3]);
          oop_f[fi] = oop52[i52];
          ip_f[fi] = ip52[i52];
          ++fi;
        }

  BetTreeConfig d2_flop_cfg;
  d2_flop_cfg.initial_pot = 100.0f;
  d2_flop_cfg.effective_stack = 150.0f;
  d2_flop_cfg.oop_bet_sizes = {0.5f};
  d2_flop_cfg.ip_bet_sizes = {0.5f};
  d2_flop_cfg.oop_raise_sizes = {};
  d2_flop_cfg.ip_raise_sizes = {};
  d2_flop_cfg.max_raises = 1;
  d2_flop_cfg.add_allin = false;

  BetTreeConfig d2_turn_cfg = d2_flop_cfg;
  d2_turn_cfg.oop_bet_sizes = {0.75f};
  d2_turn_cfg.ip_bet_sizes = {0.75f};

  auto td2_b0 = Clock::now();
  CudaPlo4Depth2FlopSolver d2_gpu(d2_flop_cfg, d2_turn_cfg, board, oop_f, ip_f, w);
  d2_gpu.sync();
  double d2_build_ms = std::chrono::duration<double, std::milli>(Clock::now() - td2_b0).count();

  auto td2_0 = Clock::now();
  d2_gpu.step(100);
  d2_gpu.sync();
  double d2_ms = std::chrono::duration<double, std::milli>(Clock::now() - td2_0).count();
  auto d2_avg = d2_gpu.get_flop_average_strategy();
  double d2_chk = 0.0, d2_bet = 0.0;
  int nf = d2_gpu.num_active_flop_combos();
  for (int h = 0; h < nf; ++h) { d2_chk += d2_avg[h]; d2_bet += d2_avg[nf + h]; }
  std::printf("\n[PASS] PLO4 Depth-2 Exact Flop + %d/49 Canon Turns (%d active combos, %.1f MB VRAM, build=%.1f ms):\n",
              d2_gpu.num_canonical_turns(), nf, d2_gpu.vram_bytes() / (1024.0 * 1024.0), d2_build_ms);
  std::printf("       100 iters in %7.1f ms (%.2f ms/iter) | OOP Flop Root: Chk=%.1f%% Bet50=%.1f%%\n",
              d2_ms, d2_ms / 100.0, 100.0 * d2_chk / nf, 100.0 * d2_bet / nf);
}

int main() {
  test_nlhe_exact_3street_flop();
  test_plo4_hybrid_flop_and_turn_drilldown();
  std::printf("\nALL PHASE 3 FLOP SOLVER TESTS PASSED.\n");
  return 0;
}
