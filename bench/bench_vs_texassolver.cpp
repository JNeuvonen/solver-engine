#include <chrono>
#include <cstdio>
#include <vector>

#include "solver_engine/cards.hpp"
#include "solver_engine/flop_solver.hpp"
#include "solver_engine/game_tree.hpp"
#include "solver_engine/hand_eval.hpp"
#include "solver_engine/range_parser.hpp"
#include "solver_engine/river_solver.hpp"
#include "solver_engine/turn_solver.hpp"

using namespace solver;
using Clock = std::chrono::high_resolution_clock;

int main() {
  const char* oop_str = "22+,AK,AQ,AJ,ATs,KQs,KJs,QJs,JTs,T9s,98s,87s,76s";
  const char* ip_str = "22+,AK,AQ,AJ,AT,KQs,KJs,KTs,QJs,QTs,JTs,T9s,98s,87s,76s,65s";

  auto oop52 = parse_nlhe_range(oop_str);
  auto ip52 = parse_nlhe_range(ip_str);

  // 1. NLHE River: AsKd9s6s2h, pot=100, stack=100, bets=50/100, raise=100, allin, target <= 0.10%
  {
    auto board = parse_river_board("AsKd9s6s2h");
    auto table = RiverBoardTable::build(board);
    auto hands = build_nlhe_river_hands(table);
    auto oop_r = project_range_to_river(oop52, board, 2, hands.sorted_to_combo, table.local_to_card);
    auto ip_r = project_range_to_river(ip52, board, 2, hands.sorted_to_combo, table.local_to_card);
    auto cmp = compact_river_hands(hands, oop_r, ip_r);

    BetTreeConfig cfg;
    cfg.initial_pot = 100.0f;
    cfg.effective_stack = 100.0f;
    cfg.oop_bet_sizes = {0.5f, 1.0f};
    cfg.ip_bet_sizes = {0.5f, 1.0f};
    cfg.oop_raise_sizes = {1.0f};
    cfg.ip_raise_sizes = {1.0f};
    cfg.max_raises = 2;
    cfg.add_allin = true;
    auto tree = GameTree::build_river(cfg);

    CpuRiverSolver cpu(tree, cmp.hands, cmp.oop_compact, cmp.ip_compact);
    auto ts0 = Clock::now();
    cpu.step(60);
    double solve_ms = std::chrono::duration<double, std::milli>(Clock::now() - ts0).count();
    auto exp = cpu.compute_exploitability();
    std::printf("[solver-engine CPU ] NLHE River: %7.2f ms solve ( 60 iters, %d active) | OOP_EV=%.3f IP_EV=%.3f | Exploit=%.4f%% pot\n",
                solve_ms, cmp.hands.num_combos, exp.oop_br_ev, exp.ip_br_ev, exp.exploitability_pct);
  }

  // 2. NLHE Turn: AsKd9s6s, pot=100, stack=150, turn=75%, river=75%, target <= 0.10%
  {
    std::array<Card, 4> board = {parse_card("As"), parse_card("Kd"), parse_card("9s"), parse_card("6s")};
    auto bd_full = TurnBoardData::build(board, 2);
    auto oop_t_full = project_range_to_turn(oop52, board, 2, bd_full.local_to_card);
    auto ip_t_full = project_range_to_turn(ip52, board, 2, bd_full.local_to_card);
    std::vector<float> oop_t, ip_t;
    auto bd = TurnBoardData::build_compacted(board, 2, oop_t_full, ip_t_full, oop_t, ip_t);

    TurnTreeConfig cfg;
    cfg.turn_cfg.initial_pot = 100.0f;
    cfg.turn_cfg.effective_stack = 150.0f;
    cfg.turn_cfg.oop_bet_sizes = {0.75f};
    cfg.turn_cfg.ip_bet_sizes = {0.75f};
    cfg.turn_cfg.oop_raise_sizes = {};
    cfg.turn_cfg.ip_raise_sizes = {};
    cfg.turn_cfg.max_raises = 1;
    cfg.turn_cfg.add_allin = false;
    cfg.river_cfg = cfg.turn_cfg;

    CudaTurnSolver gpu(cfg, bd, oop_t, ip_t);
    gpu.sync();
    auto ts0 = Clock::now();
    gpu.step(80);
    gpu.sync();
    double solve_ms = std::chrono::duration<double, std::milli>(Clock::now() - ts0).count();
    auto exp = gpu.compute_exploitability();
    std::printf("[solver-engine CUDA] NLHE Turn : %7.2f ms solve ( 80 iters, %d active) | OOP_EV=%.3f IP_EV=%.3f | Exploit=%.4f%% pot\n",
                solve_ms, bd.num_turn_combos, exp.oop_br_ev, exp.ip_br_ev, exp.exploitability_pct);
  }

  // 3. NLHE 3-Street Flop: AsKd9s, pot=100, stack=150, flop=50%, turn=75%, river=75%, target <= 0.30%
  {
    auto t0 = Clock::now();
    std::array<Card, 3> board = {parse_card("As"), parse_card("Kd"), parse_card("9s")};
    std::array<Card, kFlopRemaining> floc_to_card{};
    CardMask fm = card_bit(board[0]) | card_bit(board[1]) | card_bit(board[2]);
    int fl = 0;
    for (Card c = 0; c < kDeckSize; ++c) if (!(fm & card_bit(c))) floc_to_card[fl++] = c;

    std::vector<float> oop_f(kNumNlheFlopCombos), ip_f(kNumNlheFlopCombos);
    int idx = 0;
    for (int c1 = 1; c1 < kFlopRemaining; ++c1)
      for (int c0 = 0; c0 < c1; ++c0) {
        int32_t i52 = colex2(floc_to_card[c0], floc_to_card[c1]);
        oop_f[idx] = oop52[i52];
        ip_f[idx] = ip52[i52];
        ++idx;
      }

    FlopTreeConfig cfg;
    cfg.flop_cfg.initial_pot = 100.0f;
    cfg.flop_cfg.effective_stack = 150.0f;
    cfg.flop_cfg.oop_bet_sizes = {0.5f};
    cfg.flop_cfg.ip_bet_sizes = {0.5f};
    cfg.flop_cfg.oop_raise_sizes = {};
    cfg.flop_cfg.ip_raise_sizes = {};
    cfg.flop_cfg.max_raises = 1;
    cfg.flop_cfg.add_allin = false;

    cfg.turn_cfg = cfg.flop_cfg;
    cfg.turn_cfg.oop_bet_sizes = {0.75f};
    cfg.turn_cfg.ip_bet_sizes = {0.75f};

    cfg.river_cfg = cfg.turn_cfg;

    CudaNlheFlopSolver gpu(cfg, board, oop_f, ip_f);
    gpu.sync();
    auto t_solve0 = Clock::now();
    gpu.step(60);
    gpu.sync();
    double solve_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_solve0).count();
    double total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    auto exp = gpu.compute_exploitability();
    std::printf("[solver-engine CUDA] NLHE Flop : %7.1f ms solve (%7.1f ms total,  60 iters, %d active, %d/49 canon turns, %.1f MB VRAM) | OOP_EV=%.3f IP_EV=%.3f | Exploit=%.4f%% pot\n",
                solve_ms, total_ms, gpu.num_active_flop_combos(), gpu.num_canonical_turns(),
                gpu.vram_bytes() / (1024.0 * 1024.0), exp.oop_br_ev, exp.ip_br_ev, exp.exploitability_pct);
  }
  return 0;
}
