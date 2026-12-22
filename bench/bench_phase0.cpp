#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

#include "solver_engine/cards.hpp"
#include "solver_engine/hand_eval.hpp"
#include "solver_engine/showdown.hpp"

using namespace solver;
using Clock = std::chrono::high_resolution_clock;

template <typename Fn>
double measure_ms(int warmup, int iters, Fn&& fn) {
  for (int i = 0; i < warmup; ++i) fn();
  auto t0 = Clock::now();
  for (int i = 0; i < iters; ++i) fn();
  auto t1 = Clock::now();
  return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
}

int main() {
  auto board = parse_river_board("AsKd9s6s2h");

  double table_ms = measure_ms(5, 50, [&] {
    volatile auto t = RiverBoardTable::build(board);
    (void)t.board_mask;
  });
  auto table = RiverBoardTable::build(board);

  double plo_eval_ms = measure_ms(2, 20, [&] {
    auto h = build_plo4_river_hands(table);
    volatile int n = h.num_ranks;
    (void)n;
  });

  auto plo_hands = build_plo4_river_hands(table);
  auto nlhe_hands = build_nlhe_river_hands(table);

  std::mt19937 rng(7);
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);

  std::vector<float> plo_opp(plo_hands.num_combos);
  double s = 0.0;
  for (float& x : plo_opp) { x = dist(rng); s += x; }
  for (float& x : plo_opp) x = static_cast<float>(x / s);
  std::vector<float> plo_ev(plo_hands.num_combos);

  double plo_cpu_ms = measure_ms(2, 20, [&] {
    showdown_cpu(plo_hands, plo_opp, plo_ev);
  });

  std::vector<float> nlhe_opp(nlhe_hands.num_combos, 1.0f / nlhe_hands.num_combos);
  std::vector<float> nlhe_ev(nlhe_hands.num_combos);
  double nlhe_cpu_ms = measure_ms(10, 500, [&] {
    showdown_cpu(nlhe_hands, nlhe_opp, nlhe_ev);
  });

  std::printf("=== Phase 0 Benchmarks (Board: AsKd9s6s2h, PLO4 ranks=%d, NLHE ranks=%d) ===\n",
              plo_hands.num_ranks, nlhe_hands.num_ranks);
  std::printf("RiverBoardTable build (1,081 pairs):      %8.3f ms\n", table_ms);
  std::printf("PLO4 eval + rank-sort (178,365 combos):   %8.3f ms\n", plo_eval_ms);
  std::printf("NLHE CPU showdown (1,081 combos):         %8.4f ms\n", nlhe_cpu_ms);
  std::printf("PLO4 CPU showdown (178,365 combos):       %8.3f ms\n", plo_cpu_ms);

#ifdef SOLVER_HAS_CUDA
  for (int B : {1, 47, 128}) {
    std::vector<float> batch_opp(B * plo_hands.num_combos);
    for (int b = 0; b < B; ++b) {
      std::copy(plo_opp.begin(), plo_opp.end(), batch_opp.begin() + b * plo_hands.num_combos);
    }
    CudaShowdownRunner gpu(plo_hands, B);
    gpu.upload_opp_reach(batch_opp);
    gpu.sync();
    double ms = measure_ms(5, 50, [&] {
      gpu.run_kernel();
      gpu.sync();
    });
    std::printf("PLO4 CUDA showdown (B=%3d boards):        %8.3f ms total  (%7.4f ms / board)\n",
                B, ms, ms / B);
  }

  for (int B : {47, 512, 2256}) {
    std::vector<float> batch_opp(B * nlhe_hands.num_combos, 1.0f / nlhe_hands.num_combos);
    CudaShowdownRunner gpu(nlhe_hands, B);
    gpu.upload_opp_reach(batch_opp);
    gpu.sync();
    double ms = measure_ms(10, 100, [&] {
      gpu.run_kernel();
      gpu.sync();
    });
    std::printf("NLHE CUDA showdown (B=%4d boards):       %8.3f ms total  (%7.5f ms / board)\n",
                B, ms, ms / B);
  }
#endif
  return 0;
}
