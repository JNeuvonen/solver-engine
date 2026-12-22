#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "solver_engine/cards.hpp"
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

static void test_nlhe_turn_solve() {
  std::array<Card, 4> board = {parse_card("As"), parse_card("Kd"), parse_card("9s"),
                               parse_card("6s")};
  auto t_b0 = Clock::now();
  auto bd = TurnBoardData::build(board, 2);
  double build_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_b0).count();

  TurnTreeConfig cfg;
  cfg.turn_cfg.initial_pot = 100.0f;
  cfg.turn_cfg.effective_stack = 150.0f;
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
  cfg.river_cfg.add_allin = true;

  std::vector<float> oop(bd.num_turn_combos, 1.0f / bd.num_turn_combos);
  std::vector<float> ip(bd.num_turn_combos, 1.0f / bd.num_turn_combos);

  CudaTurnSolver gpu(cfg, bd, oop, ip);
  gpu.sync();
  auto t0 = Clock::now();
  gpu.step(200);
  gpu.sync();
  double solve_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  auto exp = gpu.compute_exploitability();

  std::printf("[PASS] NLHE Turn (%d/48 canon rivers, %.1f MB VRAM, build=%.1f ms):\n",
              gpu.num_canonical_rivers(), gpu.vram_bytes() / (1024.0 * 1024.0), build_ms);
  std::printf("       200 iters in %7.1f ms (%.2f ms/iter) | OOP_BR=%.3f IP_BR=%.3f | Exploit=%.4f%% pot\n",
              solve_ms, solve_ms / 200.0, exp.oop_br_ev, exp.ip_br_ev, exp.exploitability_pct);
  REQUIRE(exp.exploitability >= -1e-3, "NLHE Turn exploitability must be non-negative");
  REQUIRE(exp.exploitability_pct < 0.25, "NLHE Turn should converge < 0.25% pot in 200 iters");
}

static void test_plo4_turn_solve() {
  std::array<Card, 4> board = {parse_card("As"), parse_card("Kd"), parse_card("9s"),
                               parse_card("6s")};
  auto t_b0 = Clock::now();
  auto bd = TurnBoardData::build(board, 4);
  double build_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_b0).count();

  TurnTreeConfig cfg;
  cfg.turn_cfg.initial_pot = 100.0f;
  cfg.turn_cfg.effective_stack = 150.0f;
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

  std::vector<float> oop(bd.num_turn_combos, 1.0f / bd.num_turn_combos);
  std::vector<float> ip(bd.num_turn_combos, 1.0f / bd.num_turn_combos);

  CudaTurnSolver gpu(cfg, bd, oop, ip);
  gpu.sync();
  auto t0 = Clock::now();
  gpu.step(100);
  gpu.sync();
  double solve_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  auto exp = gpu.compute_exploitability();

  std::printf("\n[PASS] PLO4 Turn (194,580 turn x %d/48 canon rivers, %.1f MB VRAM, build=%.1f ms):\n",
              gpu.num_canonical_rivers(), gpu.vram_bytes() / (1024.0 * 1024.0), build_ms);
  std::printf("       100 iters in %7.1f ms (%.2f ms/iter) | OOP_BR=%.3f IP_BR=%.3f | Exploit=%.4f%% pot\n",
              solve_ms, solve_ms / 100.0, exp.oop_br_ev, exp.ip_br_ev, exp.exploitability_pct);
  REQUIRE(exp.exploitability >= -1e-3, "PLO4 Turn exploitability must be non-negative");
  REQUIRE(exp.exploitability_pct < 0.50, "PLO4 Turn should converge < 0.50% pot in 100 iters");

  // Realistic compacted PLO4 Turn spot (~25% range: AA, KK, AK**, KQ**, QJ**, JT**).
  auto oop52 = parse_plo4_range("AA, KK, AK**, KQ**, QJ**, JT**");
  auto ip52 = parse_plo4_range("AA, KK, AK**, KQ**, QJ**");
  auto oop_t_full = project_range_to_turn(oop52, board, 4, bd.local_to_card);
  auto ip_t_full = project_range_to_turn(ip52, board, 4, bd.local_to_card);
  std::vector<float> oop_cmp, ip_cmp;
  auto cmp_bd = TurnBoardData::build_compacted(board, 4, oop_t_full, ip_t_full, oop_cmp, ip_cmp);

  CudaTurnSolver cmp_gpu(cfg, cmp_bd, oop_cmp, ip_cmp);
  cmp_gpu.sync();
  auto tc0 = Clock::now();
  cmp_gpu.step(100);
  cmp_gpu.sync();
  double cmp_ms = std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
  auto cmp_exp = cmp_gpu.compute_exploitability();
  std::printf("\n[PASS] PLO4 Compacted Turn (%d active turn x %d/48 canon rivers, %.1f MB VRAM):\n",
              cmp_bd.num_turn_combos, cmp_gpu.num_canonical_rivers(),
              cmp_gpu.vram_bytes() / (1024.0 * 1024.0));
  std::printf("       100 iters in %7.1f ms (%.2f ms/iter) | OOP_BR=%.3f IP_BR=%.3f | Exploit=%.4f%% pot\n",
              cmp_ms, cmp_ms / 100.0, cmp_exp.oop_br_ev, cmp_exp.ip_br_ev, cmp_exp.exploitability_pct);
  REQUIRE(cmp_exp.exploitability >= -1e-3 && cmp_exp.exploitability_pct < 0.50,
          "Compacted PLO4 Turn converges < 0.50% pot");
}

int main() {
  test_nlhe_turn_solve();
  test_plo4_turn_solve();
  std::printf("\nALL PHASE 1 TURN SOLVER TESTS PASSED.\n");
  return 0;
}
