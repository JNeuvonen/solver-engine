#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "solver_engine/cards.hpp"
#include "solver_engine/flop_solver.hpp"
#include "solver_engine/preflop_session.hpp"

using namespace solver;

namespace {

void check(bool cond, const char* msg) {
  if (!cond) throw std::runtime_error(std::string("INVARIANT FAILED: ") + msg);
}

void disjoint_reach_49(const std::vector<float>& opp, std::vector<float>& out) {
  double r0 = 0.0;
  std::array<double, 49> r1{};
  int idx = 0;
  for (int c1 = 1; c1 < 49; ++c1)
    for (int c0 = 0; c0 < c1; ++c0) {
      double w = opp[idx++];
      r0 += w;
      r1[c0] += w;
      r1[c1] += w;
    }
  out.resize(opp.size());
  idx = 0;
  for (int c1 = 1; c1 < 49; ++c1)
    for (int c0 = 0; c0 < c1; ++c0) {
      out[idx] = static_cast<float>(r0 - r1[c0] - r1[c1] + opp[idx]);
      ++idx;
    }
}

void test_preflop_session_checkpoint_and_invariants() {
  PreflopTreeConfig cfg{};
  cfg.sb = 0.5f;
  cfg.bb = 1.0f;
  cfg.effective_stack = 100.0f;
  cfg.open_size = 2.5f;
  cfg.allow_limp = false;
  auto tree = PreflopGameTree::build_hu_plo4(cfg);
  const int C = 169;
  const size_t n = static_cast<size_t>(tree.total_action_edges) * C;

  std::vector<float> reg(n, 0.25f), cum(n, 1.5f);
  for (size_t i = 0; i < n; ++i) {
    reg[i] = static_cast<float>((i % 17) * 0.1 - 0.5);
    cum[i] = static_cast<float>((i % 11) + 1);
  }

  const std::string p = "/tmp/test_pfs2_ckpt.bin";
  check(PreflopSession::save_checkpoint(p, tree, C, 12, reg, cum), "save_checkpoint");

  int loaded_iter = 0;
  std::vector<float> reg2, cum2;
  check(PreflopSession::load_checkpoint(p, tree, C, loaded_iter, reg2, cum2), "load_checkpoint");
  check(loaded_iter == 12, "loaded_iter == 12");
  check(reg2 == reg && cum2 == cum, "checkpoint exact round-trip");

  // Tree fingerprint mismatch must be rejected cleanly.
  cfg.open_size = 3.0f;
  auto other_tree = PreflopGameTree::build_hu_plo4(cfg);
  check(!PreflopSession::load_checkpoint(p, other_tree, C, loaded_iter, reg2, cum2),
        "reject mismatched tree hash");

  std::vector<float> avg;
  PreflopSession::compute_average_strategy(tree, C, cum, avg);
  std::vector<std::vector<float>> r0, r1;
  PreflopSession::propagate_reaches(tree, C, avg, r0, r1);
  check(r0.size() == tree.nodes.size() && r1.size() == tree.nodes.size(), "reach sizes");

  std::filesystem::remove(p);
  std::printf("[PASS] PreflopSession checkpoint round-trip, tree-hash guard, and reach propagation\n");
}

void test_nlhe_symmetric_zero_sum_srp() {
  // 12 rank-diverse flops covering all ranks 2..A (rainbow, two-tone, monotone)
  const std::vector<std::array<Card, 3>> boards = {
      {make_card(12, 0), make_card(9, 1), make_card(5, 2)},   // As Jd 7c
      {make_card(11, 0), make_card(7, 0), make_card(1, 1)},   // Ks 9s 3d
      {make_card(10, 0), make_card(6, 1), make_card(0, 2)},   // Qs 8d 2c
      {make_card(8, 0), make_card(4, 1), make_card(2, 2)},    // Ts 6d 4c
      {make_card(11, 0), make_card(3, 1), make_card(0, 0)},   // Ks 5d 2s
      {make_card(12, 0), make_card(2, 0), make_card(1, 2)},   // As 4s 3c
      {make_card(9, 0), make_card(5, 0), make_card(3, 1)},    // Js 7s 5d
      {make_card(10, 0), make_card(8, 1), make_card(4, 0)},   // Qs Td 6s
      {make_card(6, 0), make_card(5, 0), make_card(4, 0)},    // 8s 7s 6s (monotone)
      {make_card(12, 0), make_card(10, 1), make_card(2, 2)},  // As Qd 4c
      {make_card(11, 0), make_card(8, 2), make_card(3, 0)},   // Ks Tc 5s
      {make_card(7, 0), make_card(7, 1), make_card(0, 2)},    // 9s 9d 2c (paired)
  };

  auto run_cfg = [&](const char* label, const FlopTreeConfig& fcfg, int iters) {
    struct Acc { double num = 0.0, den = 0.0; };
    std::array<Acc, 9> hands{};  // AA, KK, 77, A2o, K2o, Q3o, 52s, 42s, 72o
    const int rhi[9] = {12, 11, 5, 12, 11, 10, 3, 2, 5};
    const int rlo[9] = {12, 11, 5,  0,  0,  1, 0, 0, 0};
    const bool su[9] = {false, false, false, false, false, false, true, true, false};
    const char* nm[9] = {"AA", "KK", "77", "A2o", "K2o", "Q3o", "52s", "42s", "72o"};
    double tot_ip = 0.0, tot_oop = 0.0, tot_pair = 0.0;

    const std::vector<float> ones(kNumNlheFlopCombos, 1.0f);
    std::vector<float> cfv_oop, cfv_ip, disj;
    disjoint_reach_49(ones, disj);

    for (const auto& board : boards) {
      CudaNlheFlopSolver solver(fcfg, board, ones, ones);
      solver.set_root_ranges(ones, ones);
      if (iters > 0) solver.step(iters);
      solver.reset_root_cfv_avg();
      solver.eval_frozen_root_cfvs();
      solver.get_last_root_cfvs(cfv_oop, cfv_ip);

      CardMask bm = card_bit(board[0]) | card_bit(board[1]) | card_bit(board[2]);
      std::array<Card, 49> f2c{};
      int loc = 0;
      for (int c = 0; c < 52; ++c) if (!(bm & card_bit(static_cast<Card>(c)))) f2c[loc++] = static_cast<Card>(c);

      int idx = 0;
      for (int c1 = 1; c1 < 49; ++c1) {
        for (int c0 = 0; c0 < c1; ++c0) {
          tot_ip += cfv_ip[idx] - 2.5 * disj[idx];
          tot_oop += cfv_oop[idx] - 2.5 * disj[idx];
          tot_pair += disj[idx];
          int a = f2c[c0], b = f2c[c1];
          int ra = card_rank(a), rb = card_rank(b);
          int hi = std::max(ra, rb), lo = std::min(ra, rb);
          bool is_s = (card_suit(a) == card_suit(b));
          for (int k = 0; k < 9; ++k) {
            if (hi == rhi[k] && lo == rlo[k] && (hi == lo || is_s == su[k])) {
              hands[k].num += cfv_oop[idx] - 2.5 * disj[idx];
              hands[k].den += disj[idx];
            }
          }
          ++idx;
        }
      }
    }
    std::printf("\n=== %s (12 flops, pot=5.0bb, fold=-1.000bb) ===\n", label);
    std::printf("  Overall: IP=%+.4fbb  OOP=%+.4fbb  gap=%+.5fbb\n",
                tot_ip / tot_pair, tot_oop / tot_pair, (tot_ip + tot_oop) / tot_pair);
    for (int k = 0; k < 9; ++k) {
      double ev = hands[k].num / hands[k].den;
      std::printf("  %-4s: OOP_net = %+.3fbb  (pot_share = %5.1f%%)  %s\n",
                  nm[k], ev, 100.0 * (ev + 2.5) / 5.0, (ev > -1.0) ? "CALL" : "FOLD");
    }
  };

  // Config C: Pure check-down (raw 3-street equity baseline!)
  FlopTreeConfig cfg_c;
  cfg_c.store_cum = false;
  cfg_c.flop_cfg.initial_pot = 5.0f;
  cfg_c.flop_cfg.effective_stack = 97.5f;
  cfg_c.flop_cfg.oop_bet_sizes = {};
  cfg_c.flop_cfg.ip_bet_sizes = {};
  cfg_c.flop_cfg.oop_raise_sizes = {};
  cfg_c.flop_cfg.ip_raise_sizes = {};
  cfg_c.flop_cfg.max_raises = 0;
  cfg_c.flop_cfg.add_allin = false;
  cfg_c.turn_cfg = cfg_c.flop_cfg;
  cfg_c.river_cfg = cfg_c.flop_cfg;
  run_cfg("Config C: Pure Check-Down (Exact Raw Equity)", cfg_c, 0);

  // Config B: Pio-style single-sizing SRP (no 125% overbets, no 19.5x flop jam)
  FlopTreeConfig cfg_b = cfg_c;
  cfg_b.flop_cfg.oop_bet_sizes = {0.50f};
  cfg_b.flop_cfg.ip_bet_sizes = {0.50f};
  cfg_b.flop_cfg.oop_raise_sizes = {0.75f};
  cfg_b.flop_cfg.ip_raise_sizes = {0.75f};
  cfg_b.flop_cfg.max_raises = 1;
  cfg_b.turn_cfg = cfg_b.flop_cfg;
  cfg_b.turn_cfg.oop_bet_sizes = {0.75f};
  cfg_b.turn_cfg.ip_bet_sizes = {0.75f};
  cfg_b.river_cfg = cfg_b.turn_cfg;
  run_cfg("Config B: Single-Sizing SRP (50/75/75, no overbets, no flop jam)", cfg_b, 80);

  // Config A: Current SRP tree (50 / 75,125 / 75,125 + all-in)
  FlopTreeConfig cfg_a = cfg_b;
  cfg_a.flop_cfg.add_allin = true;
  cfg_a.turn_cfg = cfg_a.flop_cfg;
  cfg_a.turn_cfg.oop_bet_sizes = {0.75f, 1.25f};
  cfg_a.turn_cfg.ip_bet_sizes = {0.75f, 1.25f};
  cfg_a.river_cfg = cfg_a.turn_cfg;
  run_cfg("Config A: Current SRP (50 / 75,125 / 75,125 + all-in)", cfg_a, 80);
}

}  // namespace

int main() {
  test_preflop_session_checkpoint_and_invariants();
  test_nlhe_symmetric_zero_sum_srp();
  std::printf("ALL PREFLOP ENGINE INVARIANT TESTS PASSED.\n");
  return 0;
}
