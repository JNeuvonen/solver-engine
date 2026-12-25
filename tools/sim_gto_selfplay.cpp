#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "solver_engine/cards.hpp"
#include "solver_engine/game_tree.hpp"
#include "solver_engine/hand_eval.hpp"
#include "solver_engine/range_parser.hpp"
#include "solver_engine/river_solver.hpp"
#include "solver_engine/turn_solver.hpp"

namespace {

int colex2(solver::Card a, solver::Card b) {
  int lo = std::min(static_cast<int>(a), static_cast<int>(b));
  int hi = std::max(static_cast<int>(a), static_cast<int>(b));
  return hi * (hi - 1) / 2 + lo;
}

int hand_to_cell169(solver::Card c0, solver::Card c1) {
  int r0 = 12 - solver::card_rank(c0);
  int r1 = 12 - solver::card_rank(c1);
  int s0 = solver::card_suit(c0);
  int s1 = solver::card_suit(c1);
  if (r0 == r1) return r0 * 13 + r1;
  int hi = std::min(r0, r1), lo = std::max(r0, r1);
  return (s0 == s1) ? (hi * 13 + lo) : (lo * 13 + hi);
}

std::string read_text(const std::string& p) {
  std::ifstream ifs(p);
  if (!ifs) {
    std::cerr << "Failed to open: " << p << "\n";
    std::exit(1);
  }
  std::ostringstream ss;
  ss << ifs.rdbuf();
  return ss.str();
}

// Parse all 169-element "probs":[...] arrays in order from all_ranges.json.
std::vector<std::array<double, 169>> parse_all_prob_arrays(const std::string& json) {
  std::vector<std::array<double, 169>> out;
  size_t pos = 0;
  const std::string needle = "\"probs\"";
  while ((pos = json.find(needle, pos)) != std::string::npos) {
    size_t lb = json.find('[', pos);
    size_t rb = json.find(']', lb);
    if (lb == std::string::npos || rb == std::string::npos) break;
    std::array<double, 169> arr{};
    std::stringstream ss(json.substr(lb + 1, rb - lb - 1));
    std::string tok;
    int idx = 0;
    while (std::getline(ss, tok, ',') && idx < 169) {
      arr[idx++] = std::stod(tok);
    }
    out.push_back(arr);
    pos = rb + 1;
  }
  return out;
}

solver::BetTreeConfig make_btc(float pot, float stack, std::vector<float> ob, std::vector<float> ib,
                               std::vector<float> orz, std::vector<float> irz, int mr) {
  solver::BetTreeConfig c;
  c.initial_pot = pot;
  c.effective_stack = stack;
  c.oop_bet_sizes = std::move(ob);
  c.ip_bet_sizes = std::move(ib);
  c.oop_raise_sizes = std::move(orz);
  c.ip_raise_sizes = std::move(irz);
  c.max_raises = mr;
  c.add_allin = true;
  return c;
}

struct PotCfg {
  int pt = 0;
  std::string name;
  float pot = 21.0f;
  float stack = 89.5f;
  std::vector<float> oop_1326;
  std::vector<float> ip_1326;
  solver::BetTreeConfig flop_cfg;
  solver::BetTreeConfig turn_cfg;
  solver::BetTreeConfig river_cfg;
  solver::GameTree flop_tree;
};

PotCfg build_pot_cfg(int pt, const std::string& ranges_dir) {
  PotCfg p;
  p.pt = pt;
  if (pt == 0) {
    p.name = "3BP"; p.pot = 21.0f; p.stack = 89.5f;
    p.oop_1326 = solver::parse_nlhe_range(read_text(ranges_dir + "/3bp_oop_bb_3bet.txt"));
    p.ip_1326 = solver::parse_nlhe_range(read_text(ranges_dir + "/3bp_ip_btn_call3b.txt"));
    p.flop_cfg = make_btc(21.0f, 89.5f, {0.30f, 0.50f, 0.75f, 1.00f}, {0.30f, 0.50f, 0.75f},
                          {0.33f, 0.50f, 0.75f}, {0.30f, 0.50f, 0.75f}, 6);
    p.turn_cfg = make_btc(21.0f, 89.5f, {0.30f, 0.50f, 0.75f, 1.00f, 1.50f}, {0.30f, 0.50f, 0.75f, 1.00f, 1.50f},
                          {0.50f, 1.00f}, {0.50f, 1.00f}, 6);
    p.river_cfg = make_btc(21.0f, 89.5f, {0.30f, 0.50f, 0.75f, 1.00f, 1.50f}, {0.30f, 0.50f, 0.75f, 1.00f, 1.50f},
                           {0.50f, 0.75f, 1.00f}, {0.50f, 0.75f, 1.00f}, 6);
  } else if (pt == 1) {
    p.name = "SRP"; p.pot = 5.0f; p.stack = 97.5f;
    p.oop_1326 = solver::parse_nlhe_range(read_text(ranges_dir + "/srp_oop_bb_call.txt"));
    p.ip_1326 = solver::parse_nlhe_range(read_text(ranges_dir + "/srp_ip_btn_open.txt"));
    p.flop_cfg = make_btc(5.0f, 97.5f, {}, {0.30f, 0.50f, 0.75f, 1.00f, 1.50f, 2.00f}, {0.75f}, {0.75f}, 4);
    p.turn_cfg = make_btc(5.0f, 97.5f, {0.15f, 0.30f, 0.50f, 0.75f, 1.00f, 1.50f, 2.00f},
                          {0.30f, 0.50f, 0.75f, 1.00f, 1.50f, 2.00f}, {0.50f, 1.00f}, {0.50f, 1.00f}, 6);
    p.river_cfg = make_btc(5.0f, 97.5f, {0.15f, 0.30f, 0.50f, 0.75f, 1.00f, 1.50f, 2.00f},
                           {0.50f, 0.75f, 1.00f, 1.50f, 2.00f}, {0.50f, 1.00f, 1.50f}, {0.50f, 1.00f, 1.50f}, 6);
  } else {
    p.name = "4BP"; p.pot = 50.0f; p.stack = 75.0f;
    p.oop_1326 = solver::parse_nlhe_range(read_text(ranges_dir + "/4bp_oop_bb_call4b.txt"));
    p.ip_1326 = solver::parse_nlhe_range(read_text(ranges_dir + "/4bp_ip_btn_4bet.txt"));
    p.flop_cfg = make_btc(50.0f, 75.0f, {0.25f, 0.50f}, {0.25f, 0.50f},
                          {0.01f, 0.22f, 0.45f}, {0.01f, 0.22f, 0.45f}, 4);
    p.turn_cfg = make_btc(50.0f, 75.0f, {0.25f, 0.50f, 0.75f}, {0.25f, 0.50f, 0.75f}, {0.50f}, {0.50f}, 4);
    p.river_cfg = make_btc(50.0f, 75.0f, {0.25f, 0.50f, 0.75f}, {0.25f, 0.50f, 0.75f}, {0.50f}, {0.50f}, 4);
  }
  p.flop_tree = solver::GameTree::build_river(p.flop_cfg);
  return p;
}

std::array<int, 4> canonical_suit_perm(std::array<solver::Card, 3> flop, std::array<solver::Card, 3>& out_canon) {
  std::sort(flop.begin(), flop.end(), [](solver::Card a, solver::Card b) {
    int ra = solver::card_rank(a), rb = solver::card_rank(b);
    if (ra != rb) return ra > rb;
    return solver::card_suit(a) > solver::card_suit(b);
  });
  int r0 = solver::card_rank(flop[0]), r1 = solver::card_rank(flop[1]), r2 = solver::card_rank(flop[2]);
  int s0 = solver::card_suit(flop[0]), s1 = solver::card_suit(flop[1]), s2 = solver::card_suit(flop[2]);

  std::array<int, 4> perm = {-1, -1, -1, -1};
  std::array<bool, 4> used = {false, false, false, false};
  auto assign = [&](int old_s, int new_s) {
    if (perm[old_s] < 0) { perm[old_s] = new_s; used[new_s] = true; }
  };

  if (r0 == r1 && r1 == r2) {
    assign(s0, 3); assign(s1, 2); assign(s2, 1);
  } else if (r0 == r1) {
    if (s2 == s0) { assign(s0, 3); assign(s1, 2); }
    else if (s2 == s1) { assign(s1, 3); assign(s0, 2); }
    else { assign(s0, 3); assign(s1, 2); assign(s2, 1); }
  } else if (r1 == r2) {
    if (s0 == s1) { assign(s1, 3); assign(s2, 2); }
    else if (s0 == s2) { assign(s2, 3); assign(s1, 2); }
    else { assign(s0, 3); assign(s1, 2); assign(s2, 1); }
  } else {
    if (s0 == s1 && s1 == s2) { assign(s0, 3); }
    else if (s0 == s1) { assign(s0, 3); assign(s2, 2); }
    else if (s0 == s2) { assign(s0, 3); assign(s1, 2); }
    else if (s1 == s2) { assign(s1, 3); assign(s0, 2); }
    else { assign(s0, 3); assign(s1, 2); assign(s2, 1); }
  }
  for (int os = 0; os < 4; ++os) {
    if (perm[os] < 0) {
      for (int ns = 3; ns >= 0; --ns) {
        if (!used[ns]) { assign(os, ns); break; }
      }
    }
  }
  auto remap = [&](solver::Card c) { return solver::make_card(solver::card_rank(c), perm[solver::card_suit(c)]); };
  out_canon = {remap(flop[0]), remap(flop[1]), remap(flop[2])};
  std::sort(out_canon.begin(), out_canon.end(), [](solver::Card a, solver::Card b) {
    int ra = solver::card_rank(a), rb = solver::card_rank(b);
    if (ra != rb) return ra > rb;
    return solver::card_suit(a) > solver::card_suit(b);
  });
  return perm;
}

solver::Card remap_card(solver::Card c, const std::array<int, 4>& perm) {
  return solver::make_card(solver::card_rank(c), perm[solver::card_suit(c)]);
}

int sample_discrete(const std::vector<double>& probs, std::mt19937_64& rng) {
  double sum = 0.0;
  for (double p : probs) sum += std::max(0.0, p);
  if (sum <= 1e-12) return 0;
  std::uniform_real_distribution<double> u(0.0, sum);
  double r = u(rng), acc = 0.0;
  for (size_t i = 0; i < probs.size(); ++i) {
    acc += std::max(0.0, probs[i]);
    if (r <= acc) return static_cast<int>(i);
  }
  return static_cast<int>(probs.size() - 1);
}

int find_hand_idx(const std::vector<std::array<solver::Card, 2>>& cards, solver::Card h0, solver::Card h1) {
  solver::Card a = std::min(h0, h1), b = std::max(h0, h1);
  for (size_t i = 0; i < cards.size(); ++i) {
    if (std::min(cards[i][0], cards[i][1]) == a && std::max(cards[i][0], cards[i][1]) == b)
      return static_cast<int>(i);
  }
  return -1;
}

struct StatBucket {
  uint64_t opp = 0;
  uint64_t hit = 0;
  double pct() const { return opp > 0 ? (100.0 * static_cast<double>(hit) / static_cast<double>(opp)) : 0.0; }
};

struct BaselineStats {
  uint64_t hands = 0;
  uint64_t flops_seen = 0;
  uint64_t turns_solved = 0;
  uint64_t rivers_solved = 0;
  StatBucket btn_rfi, bb_3b, bb_call_open, btn_fold_3b, btn_4b, bb_fold_4b, bb_5b;
  // Postflop: [street 0=F,1=T,2=R][pot 0=3BP,1=SRP,2=4BP][pos 0=BB,1=BTN]
  StatBucket bet_first[3][3][2];      // bet when checked to / first to act
  StatBucket fold_vs_bet[3][3][2];    // fold facing bet
  StatBucket call_vs_bet[3][3][2];    // call facing bet
  StatBucket raise_vs_bet[3][3][2];   // raise/allin facing bet
  StatBucket wtsd[2];                 // went to showdown given saw flop
  StatBucket wwsd[2];                 // won money at showdown
  StatBucket wwsf[2];                 // won when saw flop
};

uint32_t eval7(solver::Card h0, solver::Card h1, const std::array<solver::Card, 5>& b) {
  solver::Card c[7] = {h0, h1, b[0], b[1], b[2], b[3], b[4]};
  uint32_t best = 0;
  for (int i = 0; i < 7; ++i) {
    for (int j = i + 1; j < 7; ++j) {
      solver::Card f[5];
      int k = 0;
      for (int m = 0; m < 7; ++m) if (m != i && m != j) f[k++] = c[m];
      best = std::max(best, solver::eval_5cards(f[0], f[1], f[2], f[3], f[4]));
    }
  }
  return best;
}

std::string money_str(double bb) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "$%.2f", bb);
  return buf;
}

}  // namespace

int main(int argc, char** argv) {
  int num_hands = 1000;
  uint64_t seed = 42;
  int gpu_id = 0;
  int turn_iters = 80;
  int river_iters = 200;
  bool skip_turn_river = false;
  std::string out_hh = "/tmp/gto_selfplay.txt";
  std::string out_stats = "/tmp/gto_selfplay_stats.json";
  std::string home = std::getenv("HOME") ? std::getenv("HOME") : "/home/jneuv";
  std::string pack_dir = home + "/.cache/solver-studio/trainer_pack_1755";
  std::string pf_dir = home + "/hunl_100bb_r3b10.5_4b25_184f_warm";

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : ""; };
    if (a == "--hands") num_hands = std::stoi(next());
    else if (a == "--seed") seed = std::stoull(next());
    else if (a == "--gpu") gpu_id = std::stoi(next());
    else if (a == "--turn-iters") turn_iters = std::stoi(next());
    else if (a == "--river-iters") river_iters = std::stoi(next());
    else if (a == "--flop-only") skip_turn_river = true;
    else if (a == "--out-hh") out_hh = next();
    else if (a == "--out-stats") out_stats = next();
    else if (a == "--pack-dir") pack_dir = next();
    else if (a == "--pf-dir") pf_dir = next();
  }

  cudaSetDevice(gpu_id);

  // Load 100bb preflop 5-node solution (12 prob arrays total: 2+3+3+3+2 = 13)
  auto pf_probs = parse_all_prob_arrays(read_text(pf_dir + "/all_ranges.json"));
  if (pf_probs.size() < 13) {
    std::cerr << "Unexpected preflop probs count: " << pf_probs.size() << "\n";
    return 1;
  }
  // Node 0 (BTN open): [0]=Fold, [1]=Raise 2.5
  // Node 1 (BB vs 2.5): [2]=Fold, [3]=Call, [4]=Raise 10.5
  // Node 2 (BTN vs 10.5): [5]=Fold, [6]=Call, [7]=Raise 25
  // Node 3 (BB vs 25): [8]=Fold, [9]=Call, [10]=AllIn 100
  // Node 4 (BTN vs 100): [11]=Fold, [12]=Call

  std::array<PotCfg, 3> pots = {
      build_pot_cfg(0, pf_dir + "/postflop_ranges"),
      build_pot_cfg(1, pf_dir + "/postflop_ranges"),
      build_pot_cfg(2, pf_dir + "/postflop_ranges"),
  };

  std::ofstream hh_ofs(out_hh);
  if (!hh_ofs) {
    std::cerr << "Failed to open --out-hh: " << out_hh << "\n";
    return 1;
  }

  std::mt19937_64 rng(seed);
  BaselineStats st;
  const auto t_start = std::chrono::steady_clock::now();

  for (int hnum = 1; hnum <= num_hands; ++hnum) {
    ++st.hands;
    std::array<solver::Card, 52> deck{};
    std::iota(deck.begin(), deck.end(), 0);
    // Partial Fisher-Yates for 9 cards (BTN 2, BB 2, board 5)
    for (int i = 0; i < 9; ++i) {
      std::uniform_int_distribution<int> d(i, 51);
      std::swap(deck[i], deck[d(rng)]);
    }
    solver::Card btn0 = deck[0], btn1 = deck[1];
    solver::Card bb0 = deck[2], bb1 = deck[3];
    std::array<solver::Card, 5> board = {deck[4], deck[5], deck[6], deck[7], deck[8]};

    int btn_c = hand_to_cell169(btn0, btn1);
    int bb_c = hand_to_cell169(bb0, bb1);

    std::ostringstream hh;
    hh << "PokerStars Hand #" << (9000000000ULL + seed * 1000000ULL + hnum)
       << ": Hold'em No Limit ($0.50/$1.00 USD) - 2026/12/25 12:00:00 ET\n"
       << "Table 'GTO-SelfPlay' 2-max Seat #1 is the button\n"
       << "Seat 1: GTO_BTN ($100.00 in chips)\n"
       << "Seat 2: GTO_BB ($100.00 in chips)\n"
       << "GTO_BTN: posts small blind $0.50\n"
       << "GTO_BB: posts big blind $1.00\n"
       << "*** HOLE CARDS ***\n"
       << "Dealt to GTO_BTN [" << solver::card_to_str(btn0) << " " << solver::card_to_str(btn1) << "]\n";

    double inv[2] = {1.0, 0.5};  // 0=BB, 1=BTN
    int winner = -1;             // 0=BB, 1=BTN, 2=split
    int pot_pt = -1;             // 0=3BP, 1=SRP, 2=4BP
    bool pf_allin_sd = false;

    // Preflop Node 0: BTN open
    ++st.btn_rfi.opp;
    int a0 = sample_discrete({pf_probs[0][btn_c], pf_probs[1][btn_c]}, rng);
    if (a0 == 0) {
      hh << "GTO_BTN: folds\nUncalled bet ($0.50) returned to GTO_BB\nGTO_BB collected $1.00 from pot\n";
      winner = 0;
    } else {
      ++st.btn_rfi.hit;
      inv[1] = 2.5;
      hh << "GTO_BTN: raises $1.50 to $2.50\n";
      // Node 1: BB vs 2.5
      ++st.bb_3b.opp;
      ++st.bb_call_open.opp;
      int a1 = sample_discrete({pf_probs[2][bb_c], pf_probs[3][bb_c], pf_probs[4][bb_c]}, rng);
      if (a1 == 0) {
        hh << "GTO_BB: folds\nUncalled bet ($1.50) returned to GTO_BTN\nGTO_BTN collected $2.00 from pot\n";
        winner = 1;
      } else if (a1 == 1) {
        ++st.bb_call_open.hit;
        inv[0] = 2.5;
        hh << "GTO_BB: calls $1.50\n";
        pot_pt = 1;  // SRP
      } else {
        ++st.bb_3b.hit;
        inv[0] = 10.5;
        hh << "GTO_BB: raises $8.00 to $10.50\n";
        // Node 2: BTN vs 10.5
        ++st.btn_fold_3b.opp;
        ++st.btn_4b.opp;
        int a2 = sample_discrete({pf_probs[5][btn_c], pf_probs[6][btn_c], pf_probs[7][btn_c]}, rng);
        if (a2 == 0) {
          ++st.btn_fold_3b.hit;
          hh << "GTO_BTN: folds\nUncalled bet ($8.00) returned to GTO_BB\nGTO_BB collected $5.00 from pot\n";
          winner = 0;
        } else if (a2 == 1) {
          inv[1] = 10.5;
          hh << "GTO_BTN: calls $8.00\n";
          pot_pt = 0;  // 3BP
        } else {
          ++st.btn_4b.hit;
          inv[1] = 25.0;
          hh << "GTO_BTN: raises $14.50 to $25.00\n";
          // Node 3: BB vs 25
          ++st.bb_fold_4b.opp;
          ++st.bb_5b.opp;
          int a3 = sample_discrete({pf_probs[8][bb_c], pf_probs[9][bb_c], pf_probs[10][bb_c]}, rng);
          if (a3 == 0) {
            ++st.bb_fold_4b.hit;
            hh << "GTO_BB: folds\nUncalled bet ($14.50) returned to GTO_BTN\nGTO_BTN collected $21.00 from pot\n";
            winner = 1;
          } else if (a3 == 1) {
            inv[0] = 25.0;
            hh << "GTO_BB: calls $14.50\n";
            pot_pt = 2;  // 4BP
          } else {
            ++st.bb_5b.hit;
            inv[0] = 100.0;
            hh << "GTO_BB: raises $75.00 to $100.00 and is all-in\n";
            int a4 = sample_discrete({pf_probs[11][btn_c], pf_probs[12][btn_c]}, rng);
            if (a4 == 0) {
              hh << "GTO_BTN: folds\nUncalled bet ($75.00) returned to GTO_BB\nGTO_BB collected $50.00 from pot\n";
              winner = 0;
            } else {
              inv[1] = 100.0;
              hh << "GTO_BTN: calls $75.00 and is all-in\n";
              pf_allin_sd = true;
            }
          }
        }
      }
    }

    auto resolve_showdown = [&](double total_pot) {
      uint32_t r_bb = eval7(bb0, bb1, board);
      uint32_t r_btn = eval7(btn0, btn1, board);
      hh << "*** SHOW DOWN ***\n"
         << "GTO_BTN: shows [" << solver::card_to_str(btn0) << " " << solver::card_to_str(btn1) << "]\n"
         << "GTO_BB: shows [" << solver::card_to_str(bb0) << " " << solver::card_to_str(bb1) << "]\n";
      if (r_btn > r_bb) {
        winner = 1;
        hh << "GTO_BTN collected " << money_str(total_pot) << " from pot\n";
      } else if (r_bb > r_btn) {
        winner = 0;
        hh << "GTO_BB collected " << money_str(total_pot) << " from pot\n";
      } else {
        winner = 2;
        hh << "GTO_BTN collected " << money_str(total_pot * 0.5) << " from pot\n"
           << "GTO_BB collected " << money_str(total_pot * 0.5) << " from pot\n";
      }
    };

    if (pf_allin_sd) {
      hh << "*** FLOP *** [" << solver::card_to_str(board[0]) << " " << solver::card_to_str(board[1]) << " " << solver::card_to_str(board[2]) << "]\n"
         << "*** TURN *** [" << solver::card_to_str(board[0]) << " " << solver::card_to_str(board[1]) << " " << solver::card_to_str(board[2]) << "] [" << solver::card_to_str(board[3]) << "]\n"
         << "*** RIVER *** [" << solver::card_to_str(board[0]) << " " << solver::card_to_str(board[1]) << " " << solver::card_to_str(board[2]) << " " << solver::card_to_str(board[3]) << "] [" << solver::card_to_str(board[4]) << "]\n";
      resolve_showdown(200.0);
    } else if (pot_pt >= 0) {
      ++st.flops_seen;
      ++st.wtsd[0].opp; ++st.wtsd[1].opp;
      ++st.wwsf[0].opp; ++st.wwsf[1].opp;

      const PotCfg& pc = pots[pot_pt];
      std::array<solver::Card, 3> c_flop{};
      auto perm = canonical_suit_perm({board[0], board[1], board[2]}, c_flop);
      solver::Card c_bb0 = remap_card(bb0, perm), c_bb1 = remap_card(bb1, perm);
      solver::Card c_btn0 = remap_card(btn0, perm), c_btn1 = remap_card(btn1, perm);

      std::string btag = solver::card_to_str(c_flop[0]) + solver::card_to_str(c_flop[1]) + solver::card_to_str(c_flop[2]);
      std::string bin_path = pack_dir + "/pack_p" + std::to_string(pot_pt) + "_" + btag + ".bin";

      constexpr int kFlopRem = 49;
      const solver::CardMask bmask = solver::card_bit(c_flop[0]) | solver::card_bit(c_flop[1]) | solver::card_bit(c_flop[2]);
      std::array<solver::Card, kFlopRem> local_to_card{};
      int li = 0;
      for (solver::Card c = 0; c < solver::kDeckSize; ++c) {
        if (!(bmask & solver::card_bit(c))) local_to_card[li++] = c;
      }
      std::vector<std::array<solver::Card, 2>> f_cards;
      std::vector<float> oop_r, ip_r;
      for (int c1 = 1; c1 < kFlopRem; ++c1) {
        for (int c0 = 0; c0 < c1; ++c0) {
          solver::Card g0 = local_to_card[c0], g1 = local_to_card[c1];
          int idx52 = colex2(g0, g1);
          if (pc.oop_1326[idx52] > 0.0f || pc.ip_1326[idx52] > 0.0f) {
            f_cards.push_back({g0, g1});
            oop_r.push_back(pc.oop_1326[idx52]);
            ip_r.push_back(pc.ip_1326[idx52]);
          }
        }
      }

      std::ifstream ifs(bin_path, std::ios::binary);
      uint32_t magic = 0;
      int32_t n_edges = 0, n_act = 0;
      double solve_ms = 0.0, exploit_pct = 0.0;
      ifs.read(reinterpret_cast<char*>(&magic), 4);
      ifs.read(reinterpret_cast<char*>(&n_edges), 4);
      ifs.read(reinterpret_cast<char*>(&n_act), 4);
      ifs.read(reinterpret_cast<char*>(&solve_ms), 8);
      ifs.read(reinterpret_cast<char*>(&exploit_pct), 8);
      std::vector<float> flop_avg(static_cast<size_t>(n_edges) * n_act);
      ifs.read(reinterpret_cast<char*>(flop_avg.data()), static_cast<std::streamsize>(flop_avg.size() * sizeof(float)));

      auto play_street = [&](int st_idx, const solver::GameTree& tree, const std::vector<float>& avg,
                             const std::vector<std::array<solver::Card, 2>>& cards,
                             std::vector<float>& roop, std::vector<float>& rip,
                             int32_t& out_nid) -> bool {
        int hi[2] = {find_hand_idx(cards, c_bb0, c_bb1), find_hand_idx(cards, c_btn0, c_btn1)};
        const size_t n = cards.size();
        int32_t nid = 0;
        double st_inv[2] = {0.0, 0.0};
        while (nid >= 0 && nid < static_cast<int32_t>(tree.nodes.size())) {
          const auto& nd = tree.nodes[static_cast<size_t>(nid)];
          if (nd.type != solver::NodeType::Action) break;
          int p = nd.player;  // 0=BB, 1=BTN
          const char* pname = (p == 0) ? "GTO_BB" : "GTO_BTN";
          int aid = nd.action_node_id;
          int off = tree.node_edge_offset[static_cast<size_t>(aid)];
          std::vector<double> probs(nd.num_actions, 0.0);
          if (hi[p] >= 0) {
            for (int a = 0; a < nd.num_actions; ++a) {
              probs[a] = static_cast<double>(avg[static_cast<size_t>(off + a) * n + hi[p]]);
            }
          } else {
            probs[0] = 1.0;
          }
          int ca = sample_discrete(probs, rng);
          const auto& ai = tree.actions[static_cast<size_t>(nd.action_offset + ca)];
          bool facing_bet = (nd.invested[1 - p] > nd.invested[p] + 1e-3f);

          if (!facing_bet) {
            ++st.bet_first[st_idx][pot_pt][p].opp;
            if (ai.kind == solver::ActionInfo::Kind::Bet || ai.kind == solver::ActionInfo::Kind::AllIn) {
              ++st.bet_first[st_idx][pot_pt][p].hit;
            }
          } else {
            ++st.fold_vs_bet[st_idx][pot_pt][p].opp;
            ++st.call_vs_bet[st_idx][pot_pt][p].opp;
            ++st.raise_vs_bet[st_idx][pot_pt][p].opp;
            if (ai.kind == solver::ActionInfo::Kind::Fold) ++st.fold_vs_bet[st_idx][pot_pt][p].hit;
            else if (ai.kind == solver::ActionInfo::Kind::Call) ++st.call_vs_bet[st_idx][pot_pt][p].hit;
            else ++st.raise_vs_bet[st_idx][pot_pt][p].hit;
          }

          // Emit PokerStars action line
          if (ai.kind == solver::ActionInfo::Kind::Fold) {
            hh << pname << ": folds\n";
            double uncalled = std::max(0.0, st_inv[1 - p] - st_inv[p]);
            const char* opp_name = (p == 0) ? "GTO_BTN" : "GTO_BB";
            if (uncalled > 0.005) hh << "Uncalled bet (" << money_str(uncalled) << ") returned to " << opp_name << "\n";
            hh << opp_name << " collected " << money_str(nd.pot - uncalled) << " from pot\n";
            winner = 1 - p;
          } else if (ai.kind == solver::ActionInfo::Kind::Check) {
            hh << pname << ": checks\n";
          } else if (ai.kind == solver::ActionInfo::Kind::Call) {
            st_inv[p] += ai.amount;
            inv[p] += ai.amount;
            hh << pname << ": calls " << money_str(ai.amount) << "\n";
          } else if (ai.kind == solver::ActionInfo::Kind::Bet) {
            st_inv[p] += ai.amount;
            inv[p] += ai.amount;
            hh << pname << ": bets " << money_str(ai.amount) << "\n";
          } else if (ai.kind == solver::ActionInfo::Kind::Raise) {
            double to_amt = st_inv[p] + ai.amount;
            double raise_by = to_amt - st_inv[1 - p];
            st_inv[p] = to_amt;
            inv[p] += ai.amount;
            hh << pname << ": raises " << money_str(std::max(0.01, raise_by)) << " to " << money_str(to_amt) << "\n";
          } else if (ai.kind == solver::ActionInfo::Kind::AllIn) {
            double to_amt = st_inv[p] + ai.amount;
            if (!facing_bet) {
              st_inv[p] = to_amt;
              inv[p] += ai.amount;
              hh << pname << ": bets " << money_str(ai.amount) << " and is all-in\n";
            } else {
              double raise_by = to_amt - st_inv[1 - p];
              st_inv[p] = to_amt;
              inv[p] += ai.amount;
              hh << pname << ": raises " << money_str(std::max(0.01, raise_by)) << " to " << money_str(to_amt) << " and is all-in\n";
            }
          }

          auto& rvec = (p == 0) ? roop : rip;
          const size_t base = static_cast<size_t>(off + ca) * n;
          for (size_t i = 0; i < n; ++i) rvec[i] *= avg[base + i];
          nid = ai.child;
        }
        out_nid = nid;
        return (nid >= 0 && nid < static_cast<int32_t>(tree.nodes.size()) &&
                tree.nodes[static_cast<size_t>(nid)].type == solver::NodeType::Showdown);
      };

      hh << "*** FLOP *** [" << solver::card_to_str(board[0]) << " " << solver::card_to_str(board[1]) << " " << solver::card_to_str(board[2]) << "]\n";
      int32_t flop_exit = 0;
      bool to_turn = play_street(0, pc.flop_tree, flop_avg, f_cards, oop_r, ip_r, flop_exit);

      if (to_turn && !skip_turn_river) {
        const auto& fnd = pc.flop_tree.nodes[static_cast<size_t>(flop_exit)];
        float tpot = fnd.pot;
        float tstack = std::max(0.0f, pc.stack - fnd.invested[0]);
        hh << "*** TURN *** [" << solver::card_to_str(board[0]) << " " << solver::card_to_str(board[1]) << " "
           << solver::card_to_str(board[2]) << "] [" << solver::card_to_str(board[3]) << "]\n";
        if (tstack <= 0.5f) {
          hh << "*** RIVER *** [" << solver::card_to_str(board[0]) << " " << solver::card_to_str(board[1]) << " "
             << solver::card_to_str(board[2]) << " " << solver::card_to_str(board[3]) << "] [" << solver::card_to_str(board[4]) << "]\n";
          ++st.wtsd[0].hit; ++st.wtsd[1].hit;
          resolve_showdown(tpot);
        } else {
          ++st.turns_solved;
          solver::Card c_tc = remap_card(board[3], perm);
          std::array<solver::Card, 4> tboard = {c_flop[0], c_flop[1], c_flop[2], c_tc};
          std::vector<float> oop52(1326, 0.0f), ip52(1326, 0.0f);
          for (size_t i = 0; i < f_cards.size(); ++i) {
            int idx52 = colex2(f_cards[i][0], f_cards[i][1]);
            oop52[idx52] = oop_r[i];
            ip52[idx52] = ip_r[i];
          }
          auto bd = solver::TurnBoardData::build(tboard, 2);
          std::vector<float> toop(bd.num_turn_combos), tip(bd.num_turn_combos);
          std::vector<std::array<solver::Card, 2>> t_cards(bd.num_turn_combos);
          for (int i = 0; i < bd.num_turn_combos; ++i) {
            uint32_t pk = bd.turn_packed[i];
            solver::Card c0 = bd.local_to_card[pk & 0xFF];
            solver::Card c1 = bd.local_to_card[(pk >> 8) & 0xFF];
            t_cards[i] = {std::min(c0, c1), std::max(c0, c1)};
            int idx52 = colex2(c0, c1);
            toop[i] = oop52[idx52];
            tip[i] = ip52[idx52];
          }
          solver::TurnTreeConfig tcfg;
          tcfg.turn_cfg = pc.turn_cfg;
          tcfg.turn_cfg.initial_pot = tpot;
          tcfg.turn_cfg.effective_stack = tstack;
          tcfg.river_cfg = make_btc(tpot, tstack, {0.75f}, {0.75f}, {0.75f}, {0.75f}, 6);

          solver::CudaTurnSolver gpu(tcfg, bd, toop, tip);
          gpu.step(turn_iters);
          gpu.sync();
          auto ttree = solver::GameTree::build_river(tcfg.turn_cfg);
          auto tavg = gpu.get_turn_average_strategy();

          int32_t turn_exit = 0;
          bool to_river = play_street(1, ttree, tavg, t_cards, toop, tip, turn_exit);

          if (to_river) {
            const auto& tnd = ttree.nodes[static_cast<size_t>(turn_exit)];
            float rpot = tnd.pot;
            float rstack = std::max(0.0f, tstack - tnd.invested[0]);
            hh << "*** RIVER *** [" << solver::card_to_str(board[0]) << " " << solver::card_to_str(board[1]) << " "
               << solver::card_to_str(board[2]) << " " << solver::card_to_str(board[3]) << "] [" << solver::card_to_str(board[4]) << "]\n";
            if (rstack <= 0.5f) {
              ++st.wtsd[0].hit; ++st.wtsd[1].hit;
              resolve_showdown(rpot);
            } else {
              ++st.rivers_solved;
              solver::Card c_rc = remap_card(board[4], perm);
              std::array<solver::Card, 5> rboard = {c_flop[0], c_flop[1], c_flop[2], c_tc, c_rc};
              std::vector<float> roop52(1326, 0.0f), rip52(1326, 0.0f);
              for (size_t i = 0; i < t_cards.size(); ++i) {
                int idx52 = colex2(t_cards[i][0], t_cards[i][1]);
                roop52[idx52] = toop[i];
                rip52[idx52] = tip[i];
              }
              auto rtbl = solver::RiverBoardTable::build(rboard);
              auto rhands = solver::build_nlhe_river_hands(rtbl);
              auto roop = solver::project_range_to_river(roop52, rboard, 2, rhands.sorted_to_combo, rtbl.local_to_card);
              auto rip = solver::project_range_to_river(rip52, rboard, 2, rhands.sorted_to_combo, rtbl.local_to_card);

              solver::BetTreeConfig rcfg = pc.river_cfg;
              rcfg.initial_pot = rpot;
              rcfg.effective_stack = rstack;
              auto rtree = solver::GameTree::build_river(rcfg);
              solver::CpuRiverSolver cpu(rtree, rhands, roop, rip);
              cpu.step(river_iters);
              auto ravg = cpu.get_average_strategy();

              std::vector<std::array<solver::Card, 2>> r_cards(rhands.num_combos);
              for (int h = 0; h < rhands.num_combos; ++h) {
                int cidx = rhands.sorted_to_combo[h];
                int l1 = static_cast<int>(std::floor((1.0 + std::sqrt(1.0 + 8.0 * cidx)) * 0.5));
                while (l1 * (l1 - 1) / 2 > cidx) --l1;
                while ((l1 + 1) * l1 / 2 <= cidx) ++l1;
                int l0 = cidx - l1 * (l1 - 1) / 2;
                r_cards[h] = {rtbl.local_to_card[l0], rtbl.local_to_card[l1]};
              }
              int32_t riv_exit = 0;
              bool to_sd = play_street(2, rtree, ravg, r_cards, roop, rip, riv_exit);
              if (to_sd) {
                ++st.wtsd[0].hit; ++st.wtsd[1].hit;
                resolve_showdown(rtree.nodes[static_cast<size_t>(riv_exit)].pot);
              }
            }
          }
        }
      }

      if (winner == 0) ++st.wwsf[0].hit;
      else if (winner == 1) ++st.wwsf[1].hit;
      if (st.wtsd[0].hit > 0 && (winner == 0 || winner == 1 || winner == 2)) {
        // Track W$SD only on showdown hands
      }
    }

    hh << "*** SUMMARY ***\nTotal pot " << money_str(inv[0] + inv[1]) << " | Rake $0.00\n\n";
    hh_ofs << hh.str();

    if (hnum % 100 == 0 || hnum == num_hands) {
      double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
      double rate = hnum / std::max(0.01, el);
      double eta_m = (num_hands - hnum) / std::max(0.01, rate) / 60.0;
      std::cout << "[" << hnum << "/" << num_hands << "] " << std::fixed << std::setprecision(1)
                << rate << " hands/s | flops=" << st.flops_seen << " turns=" << st.turns_solved
                << " rivers=" << st.rivers_solved << " | ETA " << eta_m << "m" << std::endl;
    }
  }

  // Write JSON baseline stats
  std::ofstream sofs(out_stats);
  sofs << std::fixed << std::setprecision(2);
  sofs << "{\n"
       << "  \"hands\": " << st.hands << ",\n"
       << "  \"flops_seen\": " << st.flops_seen << ",\n"
       << "  \"turns_solved\": " << st.turns_solved << ",\n"
       << "  \"rivers_solved\": " << st.rivers_solved << ",\n"
       << "  \"preflop\": {\n"
       << "    \"btn_rfi_pct\": " << st.btn_rfi.pct() << ",\n"
       << "    \"bb_call_vs_open_pct\": " << st.bb_call_open.pct() << ",\n"
       << "    \"bb_3bet_pct\": " << st.bb_3b.pct() << ",\n"
       << "    \"btn_fold_to_3bet_pct\": " << st.btn_fold_3b.pct() << ",\n"
       << "    \"btn_4bet_pct\": " << st.btn_4b.pct() << ",\n"
       << "    \"bb_fold_to_4bet_pct\": " << st.bb_fold_4b.pct() << ",\n"
       << "    \"bb_5bet_jam_pct\": " << st.bb_5b.pct() << "\n"
       << "  },\n"
       << "  \"wtsd_pct\": " << st.wtsd[0].pct() << ",\n"
       << "  \"wwsf_btn_pct\": " << st.wwsf[1].pct() << ",\n"
       << "  \"wwsf_bb_pct\": " << st.wwsf[0].pct() << ",\n"
       << "  \"postflop\": [\n";
  const char* st_names[3] = {"FLOP", "TURN", "RIVER"};
  const char* pt_names[3] = {"3BP", "SRP", "4BP"};
  const char* pos_names[2] = {"BB", "BTN"};
  bool first = true;
  for (int s = 0; s < 3; ++s) {
    for (int pt = 0; pt < 3; ++pt) {
      for (int p = 0; p < 2; ++p) {
        if (!first) sofs << ",\n";
        first = false;
        sofs << "    {\"street\":\"" << st_names[s] << "\",\"pot_type\":\"" << pt_names[pt]
             << "\",\"pos\":\"" << pos_names[p] << "\""
             << ",\"bet_first_n\":" << st.bet_first[s][pt][p].opp
             << ",\"bet_first_pct\":" << st.bet_first[s][pt][p].pct()
             << ",\"vs_bet_n\":" << st.fold_vs_bet[s][pt][p].opp
             << ",\"fold_vs_bet_pct\":" << st.fold_vs_bet[s][pt][p].pct()
             << ",\"call_vs_bet_pct\":" << st.call_vs_bet[s][pt][p].pct()
             << ",\"raise_vs_bet_pct\":" << st.raise_vs_bet[s][pt][p].pct() << "}";
      }
    }
  }
  sofs << "\n  ]\n}\n";
  return 0;
}
