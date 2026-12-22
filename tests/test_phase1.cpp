#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "solver_engine/cards.hpp"
#include "solver_engine/game_tree.hpp"
#include "solver_engine/hand_eval.hpp"
#include "solver_engine/river_solver.hpp"

using namespace solver;
using Clock = std::chrono::high_resolution_clock;

#define REQUIRE(cond, msg)                                                                \
  do {                                                                                    \
    if (!(cond)) {                                                                        \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);                \
      std::exit(1);                                                                       \
    }                                                                                     \
  } while (0)

static void test_nlhe_river_solve() {
  auto board = parse_river_board("AsKd9s6s2h");
  auto table = RiverBoardTable::build(board);
  auto hands = build_nlhe_river_hands(table);

  BetTreeConfig cfg;
  cfg.initial_pot = 100.0f;
  cfg.effective_stack = 100.0f;
  cfg.oop_bet_sizes = {0.5f, 1.0f};
  cfg.ip_bet_sizes = {0.5f, 1.0f};
  cfg.oop_raise_sizes = {1.0f};
  cfg.ip_raise_sizes = {1.0f};
  cfg.max_raises = 2;
  auto tree = GameTree::build_river(cfg);

  std::printf("NLHE River Tree: %zu nodes (%zu action, %zu showdown, %zu fold, %d edges)\n",
              tree.nodes.size(), tree.action_nodes.size(), tree.showdown_nodes.size(),
              tree.fold_nodes.size(), tree.total_action_edges);

  std::vector<float> oop(hands.num_combos, 1.0f);
  std::vector<float> ip(hands.num_combos, 1.0f);

  CpuRiverSolver cpu(tree, hands, oop, ip);
  auto t0 = Clock::now();
  cpu.step(200);
  double cpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  auto cpu_exp = cpu.compute_exploitability();

  std::printf("[PASS] NLHE CPU  200 iters in %7.2f ms | OOP_BR=%.3f IP_BR=%.3f | Exploit=%.4f%% pot\n",
              cpu_ms, cpu_exp.oop_br_ev, cpu_exp.ip_br_ev, cpu_exp.exploitability_pct);
  REQUIRE(cpu_exp.exploitability >= -1e-4, "Exploitability must be non-negative");
  REQUIRE(cpu_exp.exploitability_pct < 0.10, "NLHE CPU river should converge < 0.10% pot in 200 iters");

#ifdef SOLVER_HAS_CUDA
  CudaRiverSolver gpu(tree, hands, oop, ip);
  gpu.sync();
  auto tg0 = Clock::now();
  gpu.step(200);
  gpu.sync();
  double gpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - tg0).count();
  auto gpu_exp = gpu.compute_exploitability();

  std::printf("[PASS] NLHE CUDA 200 iters in %7.2f ms | OOP_BR=%.3f IP_BR=%.3f | Exploit=%.4f%% pot\n",
              gpu_ms, gpu_exp.oop_br_ev, gpu_exp.ip_br_ev, gpu_exp.exploitability_pct);
  REQUIRE(gpu_exp.exploitability >= -1e-4, "CUDA exploitability must be non-negative");
  REQUIRE(gpu_exp.exploitability_pct < 0.10, "NLHE CUDA river should converge < 0.10% pot in 200 iters");
  REQUIRE(std::abs(cpu_exp.oop_br_ev - gpu_exp.oop_br_ev) < 0.05, "CPU and CUDA OOP EV agree");
#endif

  // Test node-locking: lock OOP root to 100% check -> IP BR should gain EV vs GTO!
  CpuRiverSolver locked(tree, hands, oop, ip);
  NodeLock lock;
  lock.action_node_id = 0;
  lock.is_locked.assign(hands.num_combos, 1);
  const int root_a = tree.nodes[0].num_actions;
  lock.fixed_strat.assign(static_cast<size_t>(root_a) * hands.num_combos, 0.0f);
  // Action 0 at root is Check.
  for (int h = 0; h < hands.num_combos; ++h) lock.fixed_strat[h] = 1.0f;
  locked.set_node_lock(lock);
  locked.step(200);
  auto lock_exp = locked.compute_exploitability();
  std::printf("[PASS] NLHE Node-Lock (OOP 100%% check): IP_BR=%.3f vs GTO IP_BR=%.3f (IP gains +%.3f chips)\n",
              lock_exp.ip_br_ev, cpu_exp.ip_br_ev, lock_exp.ip_br_ev - cpu_exp.ip_br_ev);
  REQUIRE(lock_exp.ip_br_ev > cpu_exp.ip_br_ev + 0.01, "Locking OOP to 100% check must give IP strictly higher EV");

#ifdef SOLVER_HAS_CUDA
  CudaRiverSolver gpu_locked(tree, hands, oop, ip);
  gpu_locked.set_node_lock(lock);
  gpu_locked.step(200);
  gpu_locked.sync();
  auto glock_exp = gpu_locked.compute_exploitability();
  std::printf("[PASS] NLHE CUDA Node-Lock (OOP 100%% check): IP_BR=%.3f (matches CPU %.3f)\n",
              glock_exp.ip_br_ev, lock_exp.ip_br_ev);
  REQUIRE(std::abs(glock_exp.ip_br_ev - lock_exp.ip_br_ev) < 0.05, "CUDA node-lock matches CPU node-lock");
#endif
}

static void test_plo4_river_solve() {
  auto board = parse_river_board("AsKd9s6s2h");
  auto table = RiverBoardTable::build(board);
  auto hands = build_plo4_river_hands(table);

  BetTreeConfig cfg;
  cfg.initial_pot = 100.0f;
  cfg.effective_stack = 100.0f;
  cfg.oop_bet_sizes = {0.5f, 1.0f};
  cfg.ip_bet_sizes = {0.5f, 1.0f};
  cfg.oop_raise_sizes = {1.0f};
  cfg.ip_raise_sizes = {1.0f};
  cfg.max_raises = 2;
  auto tree = GameTree::build_river(cfg);

  std::printf("\nPLO4 River Tree (178,365 combos): %zu nodes (%zu action, %zu showdown, %zu fold, %d edges)\n",
              tree.nodes.size(), tree.action_nodes.size(), tree.showdown_nodes.size(),
              tree.fold_nodes.size(), tree.total_action_edges);

  // Full 100% range vs 100% range (worst-case 178,365 x 178,365 PLO4 river!).
  std::vector<float> oop(hands.num_combos, 1.0f / hands.num_combos);
  std::vector<float> ip(hands.num_combos, 1.0f / hands.num_combos);

  // Run 20 CPU iterations for speed comparison & reference check.
  CpuRiverSolver cpu(tree, hands, oop, ip);
  auto tc0 = Clock::now();
  cpu.step(20);
  double cpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
  auto cpu_exp = cpu.compute_exploitability();
  std::printf("[PASS] PLO4 CPU   20 iters in %7.1f ms (%.1f ms/iter) | Exploit=%.4f%% pot\n",
              cpu_ms, cpu_ms / 20.0, cpu_exp.exploitability_pct);

#ifdef SOLVER_HAS_CUDA
  CudaRiverSolver gpu(tree, hands, oop, ip);
  gpu.sync();

  // Warmup + measure 100 iterations on RTX 5070 Ti!
  auto tg0 = Clock::now();
  gpu.step(100);
  gpu.sync();
  double gpu_ms_100 = std::chrono::duration<double, std::milli>(Clock::now() - tg0).count();
  auto gpu_exp_100 = gpu.compute_exploitability();
  std::printf("[PASS] PLO4 CUDA 100 iters in %7.1f ms (%.2f ms/iter) | OOP_BR=%.3f IP_BR=%.3f | Exploit=%.4f%% pot\n",
              gpu_ms_100, gpu_ms_100 / 100.0, gpu_exp_100.oop_br_ev, gpu_exp_100.ip_br_ev,
              gpu_exp_100.exploitability_pct);

  auto tg1 = Clock::now();
  gpu.step(100);
  gpu.sync();
  double gpu_ms_200 = gpu_ms_100 + std::chrono::duration<double, std::milli>(Clock::now() - tg1).count();
  auto gpu_exp_200 = gpu.compute_exploitability();
  std::printf("[PASS] PLO4 CUDA 200 iters in %7.1f ms (%.2f ms/iter) | OOP_BR=%.3f IP_BR=%.3f | Exploit=%.4f%% pot\n",
              gpu_ms_200, gpu_ms_200 / 200.0, gpu_exp_200.oop_br_ev, gpu_exp_200.ip_br_ev,
              gpu_exp_200.exploitability_pct);

  std::printf("==> PLO4 River GPU speedup vs 1-core CPU: %.1fx\n",
              (cpu_ms / 20.0) / (gpu_ms_200 / 200.0));

  REQUIRE(gpu_exp_200.exploitability >= -1e-4, "PLO4 CUDA exploitability must be non-negative");
  REQUIRE(gpu_exp_200.exploitability_pct < 0.10, "PLO4 CUDA river should converge < 0.10% pot in 200 iters");

  // Realistic 25% postflop range compaction benchmark (~44,591 active combos).
  std::vector<float> oop25(hands.num_combos, 0.0f), ip25(hands.num_combos, 0.0f);
  for (int i = 0; i < hands.num_combos; i += 4) {
    oop25[i] = 1.0f;
    ip25[i] = 1.0f;
  }
  auto compacted = compact_river_hands(hands, oop25, ip25);
  CudaRiverSolver gpu_cmp(tree, compacted.hands, compacted.oop_compact, compacted.ip_compact);
  gpu_cmp.sync();
  auto tcmp0 = Clock::now();
  gpu_cmp.step(200);
  gpu_cmp.sync();
  double cmp_ms = std::chrono::duration<double, std::milli>(Clock::now() - tcmp0).count();
  auto cmp_exp = gpu_cmp.compute_exploitability();
  std::printf("[PASS] PLO4 Compacted 25%% Range (%d combos, %.1f MB VRAM): 200 iters in %6.1f ms (%.2f ms/iter) | Exploit=%.4f%% pot\n",
              compacted.hands.num_combos, gpu_cmp.vram_bytes() / (1024.0 * 1024.0),
              cmp_ms, cmp_ms / 200.0, cmp_exp.exploitability_pct);
  REQUIRE(cmp_exp.exploitability_pct < 0.10, "Compacted PLO4 river converges < 0.10% pot");
#endif
}

int main() {
  test_nlhe_river_solve();
  test_plo4_river_solve();
  std::printf("\nALL PHASE 1 RIVER SOLVER TESTS PASSED.\n");
  return 0;
}
