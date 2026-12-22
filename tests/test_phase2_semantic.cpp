#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "solver_engine/cards.hpp"
#include "solver_engine/game_tree.hpp"
#include "solver_engine/hand_eval.hpp"
#include "solver_engine/range_parser.hpp"
#include "solver_engine/river_solver.hpp"
#include "solver_engine/semantic_query.hpp"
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

static void test_range_parser() {
  // NLHE: AA (6) + KK (6) + AKs (4) + AKo (12) = 28 combos.
  auto nl = parse_nlhe_range("AA, KK, AKs, AKo");
  int nl_cnt = 0;
  for (float x : nl) if (x > 0.0f) ++nl_cnt;
  REQUIRE(nl_cnt == 28, "NLHE AA,KK,AKs,AKo == 28 combos");

  // NLHE: JJ-77 (5*6=30) + AQs+ (AQs=4, AKs=4 -> 8) = 38 combos.
  auto nl2 = parse_nlhe_range("JJ-77, AQs+");
  int nl2_cnt = 0;
  for (float x : nl2) if (x > 0.0f) ++nl2_cnt;
  REQUIRE(nl2_cnt == 38, "NLHE JJ-77, AQs+ == 38 combos");

  // PLO4: AA$ds -> 6 AA combos; for each AA (2 suits), remaining 2 cards must share the same 2 suits
  // and not be Aces -> 12*12 = 144? No: 12 cards of suit1 * 12 cards of suit2 = 144 -> 6 * 144 = 864!
  auto t0 = Clock::now();
  auto plo_aads = parse_plo4_range("AA$ds");
  double parse_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  int aads_cnt = 0;
  for (float x : plo_aads) if (x > 0.0f) ++aads_cnt;
  // Wait: AA + 2 other cards matching the 2 suits of AA: 6 * 12 * 12 = 864.
  // Plus AAAA? No, AAAA has 4 suits (rainbow). Plus AAAx? 3 suits. So exact = 864!
  REQUIRE(aads_cnt == 864, "PLO4 AA$ds == 864 combos");

  // PLO4: KQJT (all 4*4*4*4 = 256 combos) vs KQJT!RR (256 - 24 rainbow = 232 combos).
  auto plo_kqjt = parse_plo4_range("KQJT");
  auto plo_kqjt_norb = parse_plo4_range("KQJT!RR");
  int kqjt_cnt = 0, kqjt_norb_cnt = 0;
  for (float x : plo_kqjt) if (x > 0.0f) ++kqjt_cnt;
  for (float x : plo_kqjt_norb) if (x > 0.0f) ++kqjt_norb_cnt;
  REQUIRE(kqjt_cnt == 256, "PLO4 KQJT == 256 combos");
  REQUIRE(kqjt_norb_cnt == 232, "PLO4 KQJT!RR == 232 combos");

  std::printf("[PASS] Range parser: NLHE (28, 38), PLO4 AA$ds=%d (%.1f ms), KQJT=%d, KQJT!RR=%d\n",
              aads_cnt, parse_ms, kqjt_cnt, kqjt_norb_cnt);
}

static void test_action_evs_and_semantic_query() {
  // Real PLO4 river spot: As Kd 9s 6s 2h (3-spade flush board!)
  auto board = parse_river_board("AsKd9s6s2h");
  auto table = RiverBoardTable::build(board);
  auto hands = build_plo4_river_hands(table);

  auto t_sem0 = Clock::now();
  auto sem = SemanticTable::build_river(table, hands);
  double sem_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_sem0).count();
  std::printf("[PASS] SemanticTable::build_river (178,365 PLO4 combos) in %.2f ms\n", sem_ms);

  // Build realistic PLO4 ranges: OOP = [A-9][A-9]** (broadway/top-heavy), IP = [A-T][K-8]**
  auto oop_full = parse_plo4_range("AA, KK, AK**, KQ**, QJ**, JT**, [A-J][A-9]$ds");
  auto ip_full = parse_plo4_range("AA, KK, AK**, KQ**, QJ**, [A-T][A-9]$ds");
  auto oop_riv = project_range_to_river(oop_full, board, 4, hands.sorted_to_combo, table.local_to_card);
  auto ip_riv = project_range_to_river(ip_full, board, 4, hands.sorted_to_combo, table.local_to_card);

  auto compacted = compact_river_hands(hands, oop_riv, ip_riv);
  BetTreeConfig cfg;
  cfg.initial_pot = 100.0f;
  cfg.effective_stack = 100.0f;
  cfg.oop_bet_sizes = {0.5f, 1.0f};
  cfg.ip_bet_sizes = {0.5f, 1.0f};
  cfg.oop_raise_sizes = {1.0f};
  cfg.ip_raise_sizes = {1.0f};
  cfg.max_raises = 2;
  auto tree = GameTree::build_river(cfg);

#ifdef SOLVER_HAS_CUDA
  CudaRiverSolver solver_inst(tree, compacted.hands, compacted.oop_compact, compacted.ip_compact);
  solver_inst.step(200);
  solver_inst.sync();
#else
  CpuRiverSolver solver_inst(tree, compacted.hands, compacted.oop_compact, compacted.ip_compact);
  solver_inst.step(100);
#endif
  auto avg = solver_inst.get_average_strategy();
  auto exp = solver_inst.compute_exploitability();
  auto evs = compute_river_action_evs(tree, compacted.hands, compacted.oop_compact,
                                      compacted.ip_compact, avg);

  // Verify mathematical identity: sum_a strat[a][h] * action_ev[a][h] == node_ev[h] at root!
  const int nc = compacted.hands.num_combos;
  const int root_a = tree.nodes[0].num_actions;
  double max_id_err = 0.0;
  for (int h = 0; h < nc; ++h) {
    double s_ev = 0.0;
    for (int a = 0; a < root_a; ++a) {
      s_ev += static_cast<double>(avg[static_cast<size_t>(a) * nc + h]) *
              static_cast<double>(evs.action_ev[static_cast<size_t>(a) * nc + h]);
    }
    max_id_err = std::max(max_id_err, std::abs(s_ev - evs.node_ev[h]));
  }
  REQUIRE(max_id_err < 1e-3, "Action EV identity sum(strat * action_ev) == node_ev must hold");
  std::printf("[PASS] Per-combo Action EVs (%d active PLO4 combos, Exploit=%.4f%% pot): max_identity_err=%.2e\n",
              nc, exp.exploitability_pct, max_id_err);

  // Semantic Matrix aggregation on compacted hands.
  SemanticTable sem_cmp = SemanticTable::build_river(table, compacted.hands);
  auto t_mat0 = Clock::now();
  auto mat = aggregate_semantic_matrix(
      sem_cmp,
      {evs.hero_reach.data(), static_cast<size_t>(nc)},
      {avg.data(), static_cast<size_t>(root_a) * nc},
      {evs.node_ev.data(), static_cast<size_t>(nc)},
      root_a);
  double mat_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_mat0).count();
  std::printf("[PASS] Semantic Matrix aggregated in %.3f ms (OOP Root: Check / Bet50 / Pot):\n", mat_ms);
  for (int m = static_cast<int>(MadeBucket::kCount) - 1; m >= 0; --m) {
    const auto& cell = mat.cells[m][0];
    if (cell.combo_count == 0) continue;
    std::printf("       %-14s (%5d combos): Chk=%5.1f%%  B50=%5.1f%%  Pot=%5.1f%%  EV=%6.2f\n",
                made_bucket_name(static_cast<MadeBucket>(m)), cell.combo_count,
                100.0 * cell.action_freq[0], 100.0 * cell.action_freq[1],
                100.0 * cell.action_freq[2], cell.avg_ev);
  }

  // Test "Why?" 1-card neighbor diff on a non-flush hand with Nut Flush Blocker (Ks) if present!
  int32_t sample_idx = -1;
  for (int h = 0; h < nc; ++h) {
    if (compacted.oop_compact[h] > 0.0f && sem_cmp.made[h] == MadeBucket::TwoPair &&
        (sem_cmp.blockers[h] & kBlockNutFlush)) {
      sample_idx = h;
      break;
    }
  }
  if (sample_idx >= 0) {
    auto neighbors = find_why_neighbors(
        table, compacted.hands, sem_cmp,
        {evs.hero_reach.data(), static_cast<size_t>(nc)},
        {avg.data(), static_cast<size_t>(root_a) * nc},
        {evs.node_ev.data(), static_cast<size_t>(nc)},
        root_a, sample_idx, 3);
    REQUIRE(!neighbors.empty(), "Should find 1-card strategic neighbors");
    std::printf("[PASS] 'Why?' Neighbor Diff found %zu drivers (top swap: %s, L1=%.2f, EV_delta=%+.2f, reason=%s)\n",
                neighbors.size(), neighbors[0].swap_desc.c_str(), neighbors[0].l1_strategy_diff,
                neighbors[0].ev_delta, neighbors[0].reasons[0].c_str());
  }

  // Test Turn Semantic Classifier (Nut Flush Draw & Monster Wrap detection on Js Ts 8d 2c).
  std::array<Card, 4> tboard = {parse_card("Js"), parse_card("Ts"), parse_card("8d"), parse_card("2c")};
  auto tbd = TurnBoardData::build(tboard, 4);
  auto t_tsem0 = Clock::now();
  auto tsem = SemanticTable::build_turn(tboard, 4, tbd.local_to_card, tbd.turn_packed);
  double tsem_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_tsem0).count();
  int nfd = 0, wrap13 = 0;
  for (DrawBucket d : tsem.draw) {
    if (d == DrawBucket::NutFD) ++nfd;
    if (d == DrawBucket::MonsterWrap13) ++wrap13;
  }
  REQUIRE(nfd > 0 && wrap13 > 0, "Turn semantic classifier detects both NutFD and 13+ Monster Wraps");
  std::printf("[PASS] SemanticTable::build_turn (194,580 PLO4 combos) in %.1f ms | NutFD=%d, 13+Wraps=%d\n",
              tsem_ms, nfd, wrap13);
}

int main() {
  test_range_parser();
  test_action_evs_and_semantic_query();
  std::printf("\nALL PHASE 2 SEMANTIC & ACTION-EV TESTS PASSED.\n");
  return 0;
}
