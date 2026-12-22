#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "solver_engine/cards.hpp"
#include "solver_engine/hand_eval.hpp"
#include "solver_engine/isomorphism.hpp"
#include "solver_engine/showdown.hpp"

using namespace solver;

#define REQUIRE(cond, msg)                                                                \
  do {                                                                                    \
    if (!(cond)) {                                                                        \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);                \
      std::exit(1);                                                                       \
    }                                                                                     \
  } while (0)

static void test_5card_evaluator() {
  // Check exact category ordering and known hands.
  uint32_t royal = eval_5cards(parse_card("As"), parse_card("Ks"), parse_card("Qs"),
                               parse_card("Js"), parse_card("Ts"));
  uint32_t wheel_sf = eval_5cards(parse_card("5h"), parse_card("4h"), parse_card("3h"),
                                  parse_card("2h"), parse_card("Ah"));
  uint32_t quads = eval_5cards(parse_card("Ac"), parse_card("Ad"), parse_card("Ah"),
                               parse_card("As"), parse_card("2c"));
  uint32_t fh = eval_5cards(parse_card("Kc"), parse_card("Kd"), parse_card("Kh"),
                            parse_card("As"), parse_card("Ah"));
  uint32_t flush = eval_5cards(parse_card("As"), parse_card("Qs"), parse_card("9s"),
                               parse_card("4s"), parse_card("2s"));
  uint32_t straight = eval_5cards(parse_card("9c"), parse_card("8d"), parse_card("7h"),
                                  parse_card("6s"), parse_card("5c"));
  uint32_t wheel = eval_5cards(parse_card("5c"), parse_card("4d"), parse_card("3h"),
                               parse_card("2s"), parse_card("Ac"));
  uint32_t trips = eval_5cards(parse_card("Ac"), parse_card("Ad"), parse_card("Ah"),
                               parse_card("Ks"), parse_card("Qc"));
  uint32_t two_pair = eval_5cards(parse_card("Ac"), parse_card("Ad"), parse_card("Kh"),
                                  parse_card("Ks"), parse_card("Qc"));
  uint32_t one_pair = eval_5cards(parse_card("Ac"), parse_card("Ad"), parse_card("Kh"),
                                  parse_card("Qs"), parse_card("Jc"));
  uint32_t high_card = eval_5cards(parse_card("Ac"), parse_card("Kd"), parse_card("Qh"),
                                   parse_card("Js"), parse_card("9c"));

  REQUIRE(royal > wheel_sf, "royal > wheel_sf");
  REQUIRE(wheel_sf > quads, "wheel_sf > quads");
  REQUIRE(quads > fh, "quads > fh");
  REQUIRE(fh > flush, "fh > flush");
  REQUIRE(flush > straight, "flush > straight");
  REQUIRE(straight > wheel, "straight > wheel");
  REQUIRE(wheel > trips, "wheel > trips");
  REQUIRE(trips > two_pair, "trips > two_pair");
  REQUIRE(two_pair > one_pair, "two_pair > one_pair");
  REQUIRE(one_pair > high_card, "one_pair > high_card");

  // Count distinct 5-card equivalence classes over all C(52, 5) = 2,598,960 hands.
  // Standard poker has exactly 7,462 distinct equivalence classes.
  std::vector<uint32_t> all_scores;
  all_scores.reserve(2598960);
  for (int c0 = 0; c0 < 48; ++c0)
    for (int c1 = c0 + 1; c1 < 49; ++c1)
      for (int c2 = c1 + 1; c2 < 50; ++c2)
        for (int c3 = c2 + 1; c3 < 51; ++c3)
          for (int c4 = c3 + 1; c4 < 52; ++c4)
            all_scores.push_back(eval_5cards(c0, c1, c2, c3, c4));

  std::sort(all_scores.begin(), all_scores.end());
  all_scores.erase(std::unique(all_scores.begin(), all_scores.end()), all_scores.end());
  REQUIRE(all_scores.size() == 7462, "Exactly 7462 distinct 5-card poker hand ranks");
  std::printf("[PASS] 5-card evaluator: all 2,598,960 hands -> %zu distinct ranks\n",
              all_scores.size());
}

static void test_plo4_eval_rules() {
  // Board has 4 spades, hero holds 1 spade (As Kh Qd Jc) -> MUST NOT make a flush in PLO!
  auto board = parse_river_board("KsQsJs2s7d");
  auto table = RiverBoardTable::build(board);
  auto hands = build_plo4_river_hands(table);

  auto local_of = [&](const char* s) { return table.card_to_local[parse_card(s)]; };
  auto rank_of_plo = [&](const char* s0, const char* s1, const char* s2, const char* s3) {
    int a[4] = {local_of(s0), local_of(s1), local_of(s2), local_of(s3)};
    std::sort(a, a + 4);
    return hands.combo_dense_rank[colex4(a[0], a[1], a[2], a[3])];
  };

  // As Kh Qd Jc has only 1 spade -> best hand is straight (AKQJT? No, A-K-Q-J + no T -> two pair or pair).
  // Compare against 4s 3s 9h 8c which HAS 2 spades -> makes a K-high flush!
  uint16_t one_spade = rank_of_plo("As", "Kh", "Qd", "Jc");
  uint16_t two_spades = rank_of_plo("4s", "3s", "9h", "8c");
  REQUIRE(two_spades > one_spade, "PLO must require exact 2 hole cards (flush beats non-flush)");
  std::printf("[PASS] PLO4 exact-2-hole-card rule verified\n");
}

static void test_isomorphism() {
  // Monotone flop As Ks Qs -> 3 off-board suits interchangeable -> symmetry order 6.
  std::array<Card, 3> mono_flop = {parse_card("As"), parse_card("Ks"), parse_card("Qs")};
  auto sym_mono = BoardSymmetry::from_board(mono_flop);
  REQUIRE(sym_mono.order() == 6, "Monotone flop symmetry order == 6");

  auto runouts = build_canonical_runouts(mono_flop);
  int total_w = 0;
  for (int w : runouts.weights) total_w += w;
  REQUIRE(total_w == 49, "Canonical runout weights sum to 49");
  REQUIRE(runouts.canonical_cards.size() == 23, "Monotone flop has 10 spade + 13 offsuit = 23 canonical turns");

  // Paired river As Ad Kh Kd 2c -> symmetry order 4 (swap s/d, swap h/c? Wait: c is on 2c, d is on Ad & Kd -> order 1!).
  // Instead test As Ad Ks Kd 2c -> s and d have identical ranks {A,K} -> order 2!
  auto paired_river = parse_river_board("AsAdKsKd2c");
  auto sym_paired = BoardSymmetry::from_board(paired_river);
  REQUIRE(sym_paired.order() == 2, "AsAdKsKd2c symmetry order == 2");

  auto table = RiverBoardTable::build(paired_river);
  auto iso_plo = build_river_hand_isomorphism(table, 4);
  int sum_w = 0;
  for (uint8_t w : iso_plo.iso_weight) sum_w += w;
  REQUIRE(sum_w == kNumPlo4RiverCombos, "PLO4 iso weights sum to 178,365");
  // Exact Burnside count for order-2 swap (s <-> d) on AsAdKsKd2c:
  // Fixed hands = C(25,4) + 11*C(25,2) + C(11,2) = 12650 + 3300 + 55 = 16005
  // Orbits = (178365 + 16005) / 2 = 97185
  REQUIRE(iso_plo.num_iso == 97185, "Exact Burnside orbit count (97,185) for order-2 PLO4 river");

  // Verify every combo in the same orbit has the EXACT same hand rank!
  auto plo_hands = build_plo4_river_hands(table);
  for (int c = 0; c < kNumPlo4RiverCombos; ++c) {
    int rep = iso_plo.iso_to_rep[iso_plo.combo_to_iso[c]];
    REQUIRE(plo_hands.combo_dense_rank[c] == plo_hands.combo_dense_rank[rep],
            "Isomorphic PLO4 hands must have identical rank");
  }
  std::printf("[PASS] Lossless suit isomorphism: monotone flop (49->%zu turns), PLO4 river (178365->%d iso)\n",
              runouts.canonical_cards.size(), iso_plo.num_iso);
}

static void test_showdown_nlhe() {
  auto board = parse_river_board("AsKdQhJc2s");
  auto table = RiverBoardTable::build(board);
  auto hands = build_nlhe_river_hands(table);

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> opp(hands.num_combos);
  for (float& x : opp) x = dist(rng);

  std::vector<double> ref_ev(hands.num_combos), ref_disj(hands.num_combos);
  showdown_brute_force_oracle(hands, opp, ref_ev, ref_disj);

  std::vector<float> cpu_ev(hands.num_combos), cpu_disj(hands.num_combos);
  showdown_cpu(hands, opp, cpu_ev, cpu_disj);

  double max_ev_err = 0.0, max_disj_err = 0.0;
  for (int i = 0; i < hands.num_combos; ++i) {
    max_ev_err = std::max(max_ev_err, std::abs(ref_ev[i] - cpu_ev[i]));
    max_disj_err = std::max(max_disj_err, std::abs(ref_disj[i] - cpu_disj[i]));
  }
  REQUIRE(max_ev_err < 1e-3 && max_disj_err < 1e-3, "NLHE CPU showdown matches brute-force oracle");
  std::printf("[PASS] NLHE CPU showdown vs oracle: max_ev_err=%.2e, max_disj_err=%.2e\n",
              max_ev_err, max_disj_err);

#ifdef SOLVER_HAS_CUDA
  constexpr int B = 16;
  std::vector<float> opp_batch(B * hands.num_combos);
  for (int b = 0; b < B; ++b) {
    std::copy(opp.begin(), opp.end(), opp_batch.begin() + b * hands.num_combos);
  }
  CudaShowdownRunner gpu(hands, B);
  gpu.upload_opp_reach(opp_batch);
  gpu.run_kernel();
  std::vector<float> gpu_ev(B * hands.num_combos), gpu_disj(B * hands.num_combos);
  gpu.download_results(gpu_ev, gpu_disj);

  double gpu_ev_err = 0.0, gpu_disj_err = 0.0;
  for (int b = 0; b < B; ++b) {
    for (int i = 0; i < hands.num_combos; ++i) {
      gpu_ev_err = std::max(gpu_ev_err, std::abs(ref_ev[i] - gpu_ev[b * hands.num_combos + i]));
      gpu_disj_err = std::max(gpu_disj_err, std::abs(ref_disj[i] - gpu_disj[b * hands.num_combos + i]));
    }
  }
  REQUIRE(gpu_ev_err < 5e-3 && gpu_disj_err < 5e-3, "NLHE CUDA showdown matches brute-force oracle");
  std::printf("[PASS] NLHE CUDA showdown (B=%d) vs oracle: max_ev_err=%.2e, max_disj_err=%.2e\n",
              B, gpu_ev_err, gpu_disj_err);
#endif
}

static void test_showdown_plo4() {
  auto board = parse_river_board("AsKd9s6s2h");
  auto table = RiverBoardTable::build(board);
  auto hands = build_plo4_river_hands(table);

  // Sparse range (2,000 random active combos) so brute-force O(N * 2000) finishes in ~0.3s,
  // testing all 178,365 hero hands against exact 4-card card removal!
  std::mt19937 rng(12345);
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);
  std::uniform_int_distribution<int> pick(0, hands.num_combos - 1);
  std::vector<float> opp(hands.num_combos, 0.0f);
  for (int i = 0; i < 2000; ++i) opp[pick(rng)] = dist(rng);

  std::vector<double> ref_ev(hands.num_combos), ref_disj(hands.num_combos);
  showdown_brute_force_oracle(hands, opp, ref_ev, ref_disj);

  std::vector<float> cpu_ev(hands.num_combos), cpu_disj(hands.num_combos);
  showdown_cpu(hands, opp, cpu_ev, cpu_disj);

  double max_ev_err = 0.0, max_disj_err = 0.0;
  for (int i = 0; i < hands.num_combos; ++i) {
    max_ev_err = std::max(max_ev_err, std::abs(ref_ev[i] - cpu_ev[i]));
    max_disj_err = std::max(max_disj_err, std::abs(ref_disj[i] - cpu_disj[i]));
  }
  REQUIRE(max_ev_err < 1e-3 && max_disj_err < 1e-3, "PLO4 CPU showdown matches brute-force oracle");
  std::printf("[PASS] PLO4 CPU showdown (178,365 combos) vs oracle: max_ev_err=%.2e, max_disj_err=%.2e\n",
              max_ev_err, max_disj_err);

#ifdef SOLVER_HAS_CUDA
  // Also test dense normalized range (all 178,365 combos non-zero, sum=1.0) CPU vs CUDA!
  std::vector<float> opp_dense(hands.num_combos);
  double sum = 0.0;
  for (float& x : opp_dense) {
    x = dist(rng);
    sum += x;
  }
  for (float& x : opp_dense) x = static_cast<float>(x / sum);

  std::vector<float> cpu_dense_ev(hands.num_combos), cpu_dense_disj(hands.num_combos);
  showdown_cpu(hands, opp_dense, cpu_dense_ev, cpu_dense_disj);

  constexpr int B = 4;
  std::vector<float> opp_batch(B * hands.num_combos);
  for (int b = 0; b < B; ++b) {
    std::copy(opp_dense.begin(), opp_dense.end(), opp_batch.begin() + b * hands.num_combos);
  }
  CudaShowdownRunner gpu(hands, B);
  gpu.upload_opp_reach(opp_batch);
  gpu.run_kernel();
  std::vector<float> gpu_ev(B * hands.num_combos), gpu_disj(B * hands.num_combos);
  gpu.download_results(gpu_ev, gpu_disj);

  double dense_ev_err = 0.0, dense_disj_err = 0.0;
  for (int b = 0; b < B; ++b) {
    for (int i = 0; i < hands.num_combos; ++i) {
      dense_ev_err = std::max(dense_ev_err, std::abs(double(cpu_dense_ev[i]) - double(gpu_ev[b * hands.num_combos + i])));
      dense_disj_err = std::max(dense_disj_err, std::abs(double(cpu_dense_disj[i]) - double(gpu_disj[b * hands.num_combos + i])));
    }
  }
  REQUIRE(dense_ev_err < 1e-4 && dense_disj_err < 1e-4, "PLO4 CUDA dense showdown matches CPU double oracle");
  std::printf("[PASS] PLO4 CUDA dense showdown (B=%d, 178,365 combos) vs CPU double: max_ev_err=%.2e, max_disj_err=%.2e\n",
              B, dense_ev_err, dense_disj_err);
#endif
}

static void test_showdown_plo5() {
  auto board = parse_river_board("AsKd9s6s2h");
  auto table = RiverBoardTable::build(board);
  auto hands = build_plo5_river_hands(table);
  REQUIRE(hands.num_combos == kNumPlo5RiverCombos, "PLO5 has 1,533,939 river combos");

  // Sparse range (400 active combos) so brute-force O(1.53M * 400) finishes in ~0.4s
  // while testing all 1,533,939 hero combos against exact 5-card inclusion-exclusion!
  std::mt19937 rng(999);
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);
  std::uniform_int_distribution<int> pick(0, hands.num_combos - 1);
  std::vector<float> opp(hands.num_combos, 0.0f);
  for (int i = 0; i < 400; ++i) opp[pick(rng)] = dist(rng);

  std::vector<double> ref_ev(hands.num_combos), ref_disj(hands.num_combos);
  showdown_brute_force_oracle(hands, opp, ref_ev, ref_disj);

  std::vector<float> cpu_ev(hands.num_combos), cpu_disj(hands.num_combos);
  showdown_cpu(hands, opp, cpu_ev, cpu_disj);

  double max_ev_err = 0.0, max_disj_err = 0.0;
  for (int i = 0; i < hands.num_combos; ++i) {
    max_ev_err = std::max(max_ev_err, std::abs(ref_ev[i] - cpu_ev[i]));
    max_disj_err = std::max(max_disj_err, std::abs(ref_disj[i] - cpu_disj[i]));
  }
  REQUIRE(max_ev_err < 1e-3 && max_disj_err < 1e-3, "PLO5 CPU O(N) showdown matches brute-force oracle");
  std::printf("[PASS] PLO5 CPU showdown (1,533,939 combos) vs oracle: max_ev_err=%.2e, max_disj_err=%.2e\n",
              max_ev_err, max_disj_err);
}

int main() {
  test_5card_evaluator();
  test_plo4_eval_rules();
  test_isomorphism();
  test_showdown_nlhe();
  test_showdown_plo4();
  test_showdown_plo5();
  std::printf("\nALL PHASE 0 TESTS PASSED.\n");
  return 0;
}
