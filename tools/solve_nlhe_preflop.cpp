extern "C" {
int cudaGetDeviceCount(int* count);
int cudaSetDevice(int device);
}

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "solver_engine/cards.hpp"
#include "solver_engine/flop_solver.hpp"
#include "solver_engine/game_tree.hpp"
#include "solver_engine/hand_eval.hpp"
#include "solver_engine/preflop_session.hpp"
#include "solver_engine/preflop_solver.hpp"
#include "solver_engine/showdown.hpp"

namespace {

using namespace solver;

constexpr int kNumNlhePreflopCombos = 1326;  // C(52, 2)
constexpr int kNumNlheCanonHands = 169;      // 13x13 grid
constexpr uint8_t kS4[24][4] = {
    {0, 1, 2, 3}, {0, 1, 3, 2}, {0, 2, 1, 3}, {0, 2, 3, 1}, {0, 3, 1, 2}, {0, 3, 2, 1},
    {1, 0, 2, 3}, {1, 0, 3, 2}, {1, 2, 0, 3}, {1, 2, 3, 0}, {1, 3, 0, 2}, {1, 3, 2, 0},
    {2, 0, 1, 3}, {2, 0, 3, 1}, {2, 1, 0, 3}, {2, 1, 3, 0}, {2, 3, 0, 1}, {2, 3, 1, 0},
    {3, 0, 1, 2}, {3, 0, 2, 1}, {3, 1, 0, 2}, {3, 1, 2, 0}, {3, 2, 0, 1}, {3, 2, 1, 0},
};
constexpr char kRankChar[14] = "23456789TJQKA";

// Canonical 13x13 grid index: row = 12 - hi_rank (0=A .. 12=2), col = 12 - lo_rank.
// Suited -> upper-right (row < col), Offsuit -> lower-left (row > col), Pair -> diagonal (row == col).
struct NlheIsoMap {
  std::array<uint8_t, kNumNlhePreflopCombos> combo_to_canon{};
  std::array<uint8_t, kNumNlheCanonHands> canon_mult{};
  std::array<std::string, kNumNlheCanonHands> canon_name{};

  static NlheIsoMap build() {
    NlheIsoMap m;
    for (int r = 0; r < 13; ++r) {
      for (int c = 0; c < 13; ++c) {
        int id = r * 13 + c;
        int r_hi = 12 - std::min(r, c);
        int r_lo = 12 - std::max(r, c);
        if (r == c) {
          m.canon_mult[id] = 6;
          m.canon_name[id] = std::string(1, kRankChar[r_hi]) + kRankChar[r_lo];
        } else if (r < c) {
          m.canon_mult[id] = 4;
          m.canon_name[id] = std::string(1, kRankChar[r_hi]) + kRankChar[r_lo] + "s";
        } else {
          m.canon_mult[id] = 12;
          m.canon_name[id] = std::string(1, kRankChar[r_hi]) + kRankChar[r_lo] + "o";
        }
      }
    }
    int idx = 0;
    for (int c1 = 1; c1 < 52; ++c1) {
      int r1 = card_rank(static_cast<Card>(c1)), s1 = card_suit(static_cast<Card>(c1));
      for (int c0 = 0; c0 < c1; ++c0) {
        int r0 = card_rank(static_cast<Card>(c0)), s0 = card_suit(static_cast<Card>(c0));
        int hi = std::max(r0, r1), lo = std::min(r0, r1);
        int row = 12 - hi, col = 12 - lo;
        int id = (hi == lo) ? (row * 13 + row) : ((s0 == s1) ? (row * 13 + col) : (col * 13 + row));
        m.combo_to_canon[idx++] = static_cast<uint8_t>(id);
      }
    }
    return m;
  }
};

struct WeightedFlop {
  std::array<Card, 3> board{};
  int multiplicity = 0;
  double weight = 0.0;
  int suit_cat = 0;
  int rank_cat = 0;
};

std::vector<WeightedFlop> build_stratified_flop_subset(int target_n) {
  std::map<uint32_t, WeightedFlop> canon_map;
  for (int c2 = 2; c2 < 52; ++c2) {
    for (int c1 = 1; c1 < c2; ++c1) {
      for (int c0 = 0; c0 < c1; ++c0) {
        int r0 = c0 >> 2, s0 = c0 & 3;
        int r1 = c1 >> 2, s1 = c1 & 3;
        int r2 = c2 >> 2, s2 = c2 & 3;
        uint32_t best_key = 0xFFFFFFFFu;
        std::array<Card, 3> best_b{};
        for (int p = 0; p < 24; ++p) {
          int m0 = (r0 << 2) | kS4[p][s0];
          int m1 = (r1 << 2) | kS4[p][s1];
          int m2 = (r2 << 2) | kS4[p][s2];
          if (m0 > m1) std::swap(m0, m1);
          if (m1 > m2) std::swap(m1, m2);
          if (m0 > m1) std::swap(m0, m1);
          uint32_t key = static_cast<uint32_t>(m0) | (static_cast<uint32_t>(m1) << 8) |
                         (static_cast<uint32_t>(m2) << 16);
          if (key < best_key) {
            best_key = key;
            best_b = {static_cast<Card>(m0), static_cast<Card>(m1), static_cast<Card>(m2)};
          }
        }
        auto it = canon_map.find(best_key);
        if (it == canon_map.end()) {
          WeightedFlop wf;
          wf.board = best_b;
          wf.multiplicity = 1;
          int rs[3] = {card_rank(best_b[0]), card_rank(best_b[1]), card_rank(best_b[2])};
          std::sort(rs, rs + 3);
          int ss[3] = {card_suit(best_b[0]), card_suit(best_b[1]), card_suit(best_b[2])};
          std::sort(ss, ss + 3);
          wf.suit_cat = (ss[0] == ss[2]) ? 0 : ((ss[0] == ss[1] || ss[1] == ss[2]) ? 1 : 2);
          if (rs[0] == rs[2]) wf.rank_cat = 0;
          else if (rs[0] == rs[1] || rs[1] == rs[2]) wf.rank_cat = 1;
          else if (rs[2] - rs[0] <= 4) wf.rank_cat = 2;
          else if (rs[2] >= 10) wf.rank_cat = 3;
          else if (rs[2] >= 6) wf.rank_cat = 4;
          else wf.rank_cat = 5;
          canon_map.emplace(best_key, wf);
        } else {
          it->second.multiplicity += 1;
        }
      }
    }
  }

  if (target_n >= 1755) {
    std::vector<WeightedFlop> all;
    for (const auto& kv : canon_map) {
      WeightedFlop wf = kv.second;
      wf.weight = static_cast<double>(wf.multiplicity) / 22100.0;
      all.push_back(wf);
    }
    return all;
  }

  struct Stratum { std::vector<WeightedFlop> flops; int mult_sum = 0; int picks = 0; double rem = 0.0; };
  std::vector<Stratum> strata(18);
  for (const auto& kv : canon_map) {
    int sid = kv.second.suit_cat * 6 + kv.second.rank_cat;
    strata[sid].flops.push_back(kv.second);
    strata[sid].mult_sum += kv.second.multiplicity;
  }
  for (auto& st : strata) {
    std::sort(st.flops.begin(), st.flops.end(), [](const WeightedFlop& a, const WeightedFlop& b) {
      int sa = card_rank(a.board[0]) + card_rank(a.board[1]) + card_rank(a.board[2]);
      int sb = card_rank(b.board[0]) + card_rank(b.board[1]) + card_rank(b.board[2]);
      return (sa != sb) ? (sa < sb) : (a.board < b.board);
    });
  }
  int assigned = 0;
  for (auto& st : strata) {
    if (st.mult_sum == 0) continue;
    double exact = static_cast<double>(target_n) * st.mult_sum / 22100.0;
    st.picks = std::min<int>(static_cast<int>(st.flops.size()), static_cast<int>(std::floor(exact)));
    st.rem = exact - st.picks;
    assigned += st.picks;
  }
  while (assigned < target_n) {
    int best_s = -1; double best_r = -1.0;
    for (int s = 0; s < 18; ++s) {
      if (strata[s].mult_sum > 0 && strata[s].picks < static_cast<int>(strata[s].flops.size()) && strata[s].rem > best_r) {
        best_r = strata[s].rem; best_s = s;
      }
    }
    if (best_s < 0) break;
    strata[best_s].picks++; strata[best_s].rem = -1.0; assigned++;
  }

  std::vector<WeightedFlop> selected;
  std::array<double, 13> rank_counts{};
  for (const auto& st : strata) {
    if (st.picks <= 0) continue;
    double pw = (static_cast<double>(st.mult_sum) / 22100.0) / st.picks;
    const size_t n = st.flops.size();
    std::vector<bool> used(n, false);
    for (int k = 0; k < st.picks; ++k) {
      size_t target_idx = static_cast<size_t>((k + 0.5) * n / st.picks);
      size_t win = std::max<size_t>(4, n / std::max(1, st.picks));
      size_t lo = (target_idx > win) ? (target_idx - win) : 0;
      size_t hi = std::min(n - 1, target_idx + win);
      size_t best_idx = std::min(target_idx, n - 1);
      double best_sc = 1e30;
      for (size_t idx = lo; idx <= hi; ++idx) {
        if (used[idx]) continue;
        double rp = 0.0;
        for (int j = 0; j < 3; ++j) {
          double c = rank_counts[card_rank(st.flops[idx].board[j])];
          rp += (c + 1.0) * (c + 1.0) - c * c;
        }
        double qp = 0.02 * std::abs(static_cast<double>(idx) - static_cast<double>(target_idx)) / std::max(1.0, static_cast<double>(win));
        if (rp + qp < best_sc) { best_sc = rp + qp; best_idx = idx; }
      }
      used[best_idx] = true;
      WeightedFlop wf = st.flops[best_idx];
      wf.weight = pw;
      for (int j = 0; j < 3; ++j) rank_counts[card_rank(wf.board[j])] += 1.0;
      selected.push_back(wf);
    }
  }
  double w_sum = 0.0;
  for (const auto& wf : selected) w_sum += wf.weight;
  for (auto& wf : selected) wf.weight /= w_sum;

  if (selected.size() >= 16) {
    constexpr int kF = 22;
    std::array<double, kF> target{};
    for (int r = 0; r < 13; ++r) target[r] = 3.0 / 13.0;
    for (const auto& kv : canon_map) {
      double p = static_cast<double>(kv.second.multiplicity) / 22100.0;
      target[13 + kv.second.suit_cat] += p;
      target[16 + kv.second.rank_cat] += p;
    }
    const size_t M = selected.size();
    std::vector<std::array<double, kF>> feat(M);
    for (size_t i = 0; i < M; ++i) {
      feat[i].fill(0.0);
      for (int j = 0; j < 3; ++j) feat[i][card_rank(selected[i].board[j])] += 1.0;
      feat[i][13 + selected[i].suit_cat] = 1.0;
      feat[i][16 + selected[i].rank_cat] = 1.0;
    }
    std::vector<double> w(M);
    for (size_t i = 0; i < M; ++i) w[i] = selected[i].weight;
    for (int it = 0; it < 600; ++it) {
      std::array<double, kF> cur{};
      for (size_t i = 0; i < M; ++i)
        for (int f = 0; f < kF; ++f) cur[f] += w[i] * feat[i][f];
      double z = 0.0;
      for (size_t i = 0; i < M; ++i) {
        double g = 0.0;
        for (int f = 0; f < kF; ++f) g += (cur[f] - target[f]) * feat[i][f];
        w[i] *= std::exp(-0.25 * g);
        z += w[i];
      }
      for (size_t i = 0; i < M; ++i) w[i] /= z;
    }
    for (size_t i = 0; i < M; ++i) selected[i].weight = w[i];
  }
  return selected;
}

template <int N>
void disjoint_reach_2card(const std::vector<float>& opp, std::vector<float>& out) {
  double r0 = 0.0;
  std::array<double, N> r1{};
  int idx = 0;
  for (int c1 = 1; c1 < N; ++c1)
    for (int c0 = 0; c0 < c1; ++c0) {
      double w = opp[idx++];
      r0 += w; r1[c0] += w; r1[c1] += w;
    }
  out.resize(opp.size());
  idx = 0;
  for (int c1 = 1; c1 < N; ++c1)
    for (int c0 = 0; c0 < c1; ++c0) {
      out[idx] = static_cast<float>(r0 - r1[c0] - r1[c1] + opp[idx]);
      ++idx;
    }
}

std::vector<int32_t> build_nlhe_flop_to_pf(const std::array<Card, 3>& flop) {
  CardMask fmask = card_bit(flop[0]) | card_bit(flop[1]) | card_bit(flop[2]);
  std::array<int, 49> f2c{};
  int loc = 0;
  for (int c = 0; c < 52; ++c) if (!(fmask & card_bit(static_cast<Card>(c)))) f2c[loc++] = c;
  std::vector<int32_t> out(kNumNlheFlopCombos);
  int idx = 0;
  for (int c1 = 1; c1 < 49; ++c1)
    for (int c0 = 0; c0 < c1; ++c0)
      out[idx++] = colex2(f2c[c0], f2c[c1]);
  return out;
}

// Build HUNL preflop tree (BTN [Limp /] Open -> BB 3B [/ Jam] -> BTN 4B [/ Jam] -> optional BB 5B -> Jam)
PreflopGameTree build_hunl_tree(float stack, float open_size, float r3b, float r4b, float r5b,
                                float ante, float rake_rate, float rake_cap,
                                bool allow_limp = false, float iso_size = 4.0f,
                                float limp3b_size = 12.0f, bool multi_allin = false) {
  PreflopTreeConfig cfg;
  cfg.sb = 0.5f; cfg.bb = 1.0f; cfg.effective_stack = stack;
  cfg.open_size = open_size; cfg.allow_limp = allow_limp;
  cfg.rake_rate = rake_rate; cfg.rake_cap = rake_cap;

  PreflopGameTree t;
  t.config = cfg;
  auto add_node = [&](PreflopNodeType type, uint8_t pl, float i0, float i1, const std::string& lbl) -> int32_t {
    int32_t id = static_cast<int32_t>(t.nodes.size());
    PreflopNode n{};
    n.type = type; n.player = pl; n.invested[0] = i0; n.invested[1] = i1; n.pot = i0 + i1; n.label = lbl;
    if (type == PreflopNodeType::Action) {
      n.action_node_id = static_cast<int32_t>(t.action_nodes.size());
      t.action_nodes.push_back(id);
    } else if (type == PreflopNodeType::Fold) {
      n.terminal_id = static_cast<int32_t>(t.fold_nodes.size());
      t.fold_nodes.push_back(id);
    } else {
      n.terminal_id = static_cast<int32_t>(t.showdown_nodes.size());
      t.showdown_nodes.push_back(id);
    }
    t.nodes.push_back(n);
    return id;
  };

  const float allin = stack;
  const float sb_i = 0.5f + ante;
  const float bb_i = 1.0f + ante;
  const float open_i = std::min(allin, open_size + ante);
  const float r3b_i = std::min(allin, r3b + ante);
  const float r4b_i = std::min(allin, r4b + ante);
  const float iso_i = std::min(allin, iso_size + ante);
  const float l3b_i = std::min(allin, limp3b_size + ante);
  const bool has_5b = (r5b > r4b + 1.0f && r5b + ante < allin - 1.0f);
  const float r5b_i = has_5b ? (r5b + ante) : allin;

  // Create Action nodes in strict order and wire actions in the exact same order so node_edge_offset[aid] aligns!
  auto set_acts = [&](int32_t nid, std::vector<PreflopAction> acts) {
    const int32_t aid = t.nodes[nid].action_node_id;
    if (static_cast<int32_t>(t.node_edge_offset.size()) <= aid) {
      t.node_edge_offset.resize(static_cast<size_t>(aid + 1), 0);
    }
    t.nodes[nid].action_offset = static_cast<int32_t>(t.actions.size());
    t.nodes[nid].num_actions = static_cast<uint8_t>(acts.size());
    t.node_edge_offset[static_cast<size_t>(aid)] = t.total_action_edges;
    t.total_action_edges += static_cast<int32_t>(acts.size());
    for (auto a : acts) t.actions.push_back(a);
  };

  // Core Open branch nodes (aid 0=BTN_Root, 1=BB_vs_Open, 2=BTN_vs_3Bet, 3=BB_vs_4Bet)
  int32_t n_root = add_node(PreflopNodeType::Action, 0, sb_i, bb_i, "BTN_Root");
  int32_t n_f0 = add_node(PreflopNodeType::Fold, 1, sb_i, bb_i, "Fold_BTN");
  int32_t n_bb_open = add_node(PreflopNodeType::Action, 1, open_i, bb_i, "BB_vs_Open");
  int32_t n_f1 = add_node(PreflopNodeType::Fold, 0, open_i, bb_i, "Fold_BB");
  int32_t n_srp = add_node(PreflopNodeType::PostflopEntry, 0, open_i, open_i, "SRP");
  int32_t n_btn_3b = add_node(PreflopNodeType::Action, 0, open_i, r3b_i, "BTN_vs_3Bet");
  int32_t n_f2 = add_node(PreflopNodeType::Fold, 1, open_i, r3b_i, "Fold_BTN_3B");
  int32_t n_3bp = add_node(PreflopNodeType::PostflopEntry, 0, r3b_i, r3b_i, "3BP");
  int32_t n_bb_4b = add_node(PreflopNodeType::Action, 1, r4b_i, r3b_i, "BB_vs_4Bet");
  int32_t n_f3 = add_node(PreflopNodeType::Fold, 0, r4b_i, r3b_i, "Fold_BB_4B");
  int32_t n_4bp = add_node(PreflopNodeType::PostflopEntry, 0, r4b_i, r4b_i, "4BP");

  // Optional Limp branch nodes
  int32_t n_bb_limp = -1;
  int32_t n_lmp = -1, n_btn_iso = -1, n_f_iso = -1, n_iso = -1;
  int32_t n_bb_l3b = -1, n_f_l3b = -1, n_l3bp = -1;
  if (allow_limp) {
    n_bb_limp = add_node(PreflopNodeType::Action, 1, bb_i, bb_i, "BB_vs_Limp");
    n_lmp = add_node(PreflopNodeType::PostflopEntry, 0, bb_i, bb_i, "LMP");
    n_btn_iso = add_node(PreflopNodeType::Action, 0, bb_i, iso_i, "BTN_vs_Iso");
    n_f_iso = add_node(PreflopNodeType::Fold, 1, bb_i, iso_i, "Fold_BTN_Iso");
    n_iso = add_node(PreflopNodeType::PostflopEntry, 0, iso_i, iso_i, "ISO");
    n_bb_l3b = add_node(PreflopNodeType::Action, 1, l3b_i, iso_i, "BB_vs_Limp3B");
    n_f_l3b = add_node(PreflopNodeType::Fold, 0, l3b_i, iso_i, "Fold_BB_L3B");
    n_l3bp = add_node(PreflopNodeType::PostflopEntry, 0, l3b_i, l3b_i, "L3BP");
  }

  // Helper to attach a Fold / Call-AllIn response node when someone shoves AllIn
  auto make_vs_jam = [&](uint8_t responder, float i0, float i1, const std::string& lbl) -> int32_t {
    int32_t nv = add_node(PreflopNodeType::Action, responder, i0, i1, lbl);
    int32_t nf = add_node(PreflopNodeType::Fold, static_cast<uint8_t>(1 - responder), i0, i1, "Fold_" + lbl);
    int32_t nai = add_node(PreflopNodeType::AllInShowdown, 0, allin, allin, "AllIn_" + lbl);
    set_acts(nv, {{PreflopAction::Kind::Fold, responder == 0 ? i0 : i1, nf},
                  {PreflopAction::Kind::Call, allin, nai}});
    return nv;
  };

  // Wire BTN_Root
  if (allow_limp) {
    set_acts(n_root, {{PreflopAction::Kind::Fold, 0.5f, n_f0},
                      {PreflopAction::Kind::Call, 1.0f, n_bb_limp},
                      {PreflopAction::Kind::Raise, open_size, n_bb_open}});
  } else {
    set_acts(n_root, {{PreflopAction::Kind::Fold, 0.5f, n_f0},
                      {PreflopAction::Kind::Raise, open_size, n_bb_open}});
  }

  // Wire BB_vs_Open
  {
    std::vector<PreflopAction> acts = {
        {PreflopAction::Kind::Fold, 1.0f, n_f1},
        {PreflopAction::Kind::Call, open_size, n_srp},
        {PreflopAction::Kind::Raise, r3b, n_btn_3b},
    };
    if (multi_allin && r3b_i < allin - 1.0f) {
      int32_t nv = make_vs_jam(0, open_i, allin, "BTN_vs_3BJam");
      acts.push_back({PreflopAction::Kind::AllIn, allin, nv});
    }
    set_acts(n_bb_open, std::move(acts));
  }

  // Wire BTN_vs_3Bet
  {
    std::vector<PreflopAction> acts = {
        {PreflopAction::Kind::Fold, open_size, n_f2},
        {PreflopAction::Kind::Call, r3b, n_3bp},
        {PreflopAction::Kind::Raise, r4b, n_bb_4b},
    };
    if (multi_allin && r4b_i < allin - 1.0f) {
      int32_t nv = make_vs_jam(1, allin, r3b_i, "BB_vs_4BJam");
      acts.push_back({PreflopAction::Kind::AllIn, allin, nv});
    }
    set_acts(n_btn_3b, std::move(acts));
  }

  // Wire BB_vs_4Bet (+ optional 5B -> 6B)
  if (!has_5b) {
    int32_t n_btn_5b = make_vs_jam(0, r4b_i, allin, "BTN_vs_5Bet");
    set_acts(n_bb_4b, {{PreflopAction::Kind::Fold, r3b, n_f3},
                       {PreflopAction::Kind::Call, r4b, n_4bp},
                       {PreflopAction::Kind::AllIn, allin, n_btn_5b}});
  } else {
    int32_t n_btn_5b = add_node(PreflopNodeType::Action, 0, r4b_i, r5b_i, "BTN_vs_5Bet");
    int32_t n_f4 = add_node(PreflopNodeType::Fold, 1, r4b_i, r5b_i, "Fold_BTN_5B");
    int32_t n_5bp = add_node(PreflopNodeType::PostflopEntry, 0, r5b_i, r5b_i, "5BP");
    int32_t n_bb_6b = make_vs_jam(1, allin, r5b_i, "BB_vs_6Bet");
    set_acts(n_bb_4b, {{PreflopAction::Kind::Fold, r3b, n_f3},
                       {PreflopAction::Kind::Call, r4b, n_4bp},
                       {PreflopAction::Kind::Raise, r5b, n_btn_5b}});
    set_acts(n_btn_5b, {{PreflopAction::Kind::Fold, r4b, n_f4},
                        {PreflopAction::Kind::Call, r5b, n_5bp},
                        {PreflopAction::Kind::AllIn, allin, n_bb_6b}});
  }

  // Wire Limp branch
  if (allow_limp) {
    {
      std::vector<PreflopAction> acts = {
          {PreflopAction::Kind::Call, 1.0f, n_lmp},
          {PreflopAction::Kind::Raise, iso_size, n_btn_iso},
      };
      if (multi_allin && iso_i < allin - 1.0f) {
        int32_t nv = make_vs_jam(0, bb_i, allin, "BTN_vs_LimpJam");
        acts.push_back({PreflopAction::Kind::AllIn, allin, nv});
      }
      set_acts(n_bb_limp, std::move(acts));
    }
    {
      std::vector<PreflopAction> acts = {
          {PreflopAction::Kind::Fold, 1.0f, n_f_iso},
          {PreflopAction::Kind::Call, iso_size, n_iso},
          {PreflopAction::Kind::Raise, limp3b_size, n_bb_l3b},
      };
      if (multi_allin && l3b_i < allin - 1.0f) {
        int32_t nv = make_vs_jam(1, allin, iso_i, "BB_vs_IsoJam");
        acts.push_back({PreflopAction::Kind::AllIn, allin, nv});
      }
      set_acts(n_btn_iso, std::move(acts));
    }
    {
      int32_t nv = make_vs_jam(0, l3b_i, allin, "BTN_vs_L3BJam");
      set_acts(n_bb_l3b, {{PreflopAction::Kind::Fold, iso_size, n_f_l3b},
                          {PreflopAction::Kind::Call, limp3b_size, n_l3bp},
                          {PreflopAction::Kind::AllIn, allin, nv}});
    }
  }
  return t;
}

void save_pio_range_txt(const std::string& path, const NlheIsoMap& iso, const std::vector<float>& reach169) {
  std::ofstream ofs(path);
  bool first = true;
  for (int i = 0; i < kNumNlheCanonHands; ++i) {
    if (reach169[i] < 0.005f) continue;
    if (!first) ofs << ",";
    first = false;
    if (reach169[i] >= 0.995f) ofs << iso.canon_name[i];
    else ofs << iso.canon_name[i] << ":" << std::fixed << std::setprecision(2) << reach169[i];
  }
  ofs << "\n";
}

void print_13x13_matrix(const std::string& title, const std::vector<float>& prob169) {
  std::printf("\n--- %s (13x13 %% matrix) ---\n    ", title.c_str());
  for (int c = 0; c < 13; ++c) std::printf("  %c ", kRankChar[12 - c]);
  std::printf("\n");
  for (int r = 0; r < 13; ++r) {
    std::printf(" %c  ", kRankChar[12 - r]);
    for (int c = 0; c < 13; ++c) {
      int pct = static_cast<int>(std::round(100.0f * prob169[r * 13 + c]));
      if (pct >= 100) std::printf(" 100");
      else if (pct == 0) std::printf("   .");
      else std::printf(" %3d", pct);
    }
    std::printf("\n");
  }
}

struct CompressedWarmRegrets {
  static constexpr size_t kBlock = 128;
  size_t n = 0;
  std::vector<float> scales;
  std::vector<int8_t> q;

  bool empty() const noexcept { return n == 0; }

  static inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
  }

  static inline uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
  }

  void compress_from(const std::vector<uint16_t>& src) {
    n = src.size();
    const size_t nb = (n + kBlock - 1) / kBlock;
    scales.resize(nb);
    q.resize(n);
    for (size_t b = 0; b < nb; ++b) {
      const size_t beg = b * kBlock;
      const size_t end = std::min(beg + kBlock, n);
      float mx = 0.0f;
      for (size_t i = beg; i < end; ++i) {
        float v = std::fabs(bf16_to_f32(src[i]));
        if (v > mx) mx = v;
      }
      const float sc = (mx > 1e-20f) ? (mx / 127.0f) : 0.0f;
      scales[b] = sc;
      if (sc > 0.0f) {
        const float inv = 127.0f / mx;
        for (size_t i = beg; i < end; ++i) {
          float v = bf16_to_f32(src[i]) * inv;
          int iv = static_cast<int>(std::lrint(v));
          q[i] = static_cast<int8_t>(std::clamp(iv, -127, 127));
        }
      } else {
        std::memset(q.data() + beg, 0, end - beg);
      }
    }
  }

  void decompress_to(std::vector<uint16_t>& dst) const {
    dst.resize(n);
    const size_t nb = scales.size();
    for (size_t b = 0; b < nb; ++b) {
      const size_t beg = b * kBlock;
      const size_t end = std::min(beg + kBlock, n);
      const float sc = scales[b];
      if (sc > 0.0f) {
        for (size_t i = beg; i < end; ++i) {
          dst[i] = f32_to_bf16(static_cast<float>(q[i]) * sc);
        }
      } else {
        std::memset(dst.data() + beg, 0, (end - beg) * sizeof(uint16_t));
      }
    }
  }
};

}  // namespace

int main(int argc, char** argv) {
  int num_flops = 25;
  int batch_flops = 0;    // 0 = full pass (warm-started in RAM); >0 = stratified stateless mini-batch over all flops
  int outer_iters = 200;
  int inner_iters = 24;   // Initial cold-start iters on Outer 1 (or every pass when batching)
  int warm_iters = 4;     // Warm-started inner iters per flop on Outer 2+
  float stack = 100.0f;
  float open_size = 2.5f;
  float r3b = 10.0f;
  float r4b = 23.0f;
  float r5b = 0.0f;
  float ante = 0.0f;
  float rake_rate = 0.0f;
  float rake_cap = 0.0f;
  bool resume = false;
  bool pio_sym = false;
  bool deep_tree = false;
  bool compress_warm = false;
  bool allow_limp = false;
  bool multi_allin = false;
  float iso_size = 4.0f;
  float limp3b_size = 12.0f;
  int gpu_workers = 4;
  int ram_flops = -1;     // -1 = keep all flops in RAM; >=0 = keep fi < ram_flops in RAM, spill rest to disk
  int avg_reset = 0;      // optional extra cum_strat reset iteration (e.g. 80) to clear early ghost weights
  std::string spill_dir;
  std::string out_dir = "/home/jneuv/code/solver-engine/preflop_ranges/hunl_100bb_exact_49f";

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto nxt = [&]() -> std::string { return argv[++i]; };
    if (a == "--flops") num_flops = std::stoi(nxt());
    else if (a == "--batch-flops") batch_flops = std::stoi(nxt());
    else if (a == "--outer-iters") outer_iters = std::stoi(nxt());
    else if (a == "--inner-iters") inner_iters = std::stoi(nxt());
    else if (a == "--warm-iters") warm_iters = std::stoi(nxt());
    else if (a == "--stack") stack = std::stof(nxt());
    else if (a == "--open-size") open_size = std::stof(nxt());
    else if (a == "--r3b") r3b = std::stof(nxt());
    else if (a == "--r4b") r4b = std::stof(nxt());
    else if (a == "--r5b") r5b = std::stof(nxt());
    else if (a == "--ante") ante = std::stof(nxt());
    else if (a == "--rake-rate") rake_rate = std::stof(nxt());
    else if (a == "--rake-cap") rake_cap = std::stof(nxt());
    else if (a == "--out-dir") out_dir = nxt();
    else if (a == "--resume") resume = true;
    else if (a == "--pio-sym") pio_sym = true;
    else if (a == "--deep-tree") deep_tree = true;
    else if (a == "--compress-warm") compress_warm = true;
    else if (a == "--limp") allow_limp = true;
    else if (a == "--multi-allin") multi_allin = true;
    else if (a == "--iso-size") iso_size = std::stof(nxt());
    else if (a == "--limp3b-size") limp3b_size = std::stof(nxt());
    else if (a == "--gpu-workers") gpu_workers = std::max(1, std::stoi(nxt()));
    else if (a == "--ram-flops") ram_flops = std::max(0, std::stoi(nxt()));
    else if (a == "--spill-dir") spill_dir = nxt();
    else if (a == "--avg-reset") avg_reset = std::max(0, std::stoi(nxt()));
  }

  std::filesystem::create_directories(out_dir);
  const bool use_spill = (batch_flops <= 0 && ram_flops >= 0 && ram_flops < num_flops);
  if (use_spill) {
    if (spill_dir.empty()) spill_dir = out_dir + "/spill";
    std::filesystem::create_directories(spill_dir);
  }
  const auto iso = NlheIsoMap::build();
  const auto tree = build_hunl_tree(stack, open_size, r3b, r4b, r5b, ante, rake_rate, rake_cap,
                                    allow_limp, iso_size, limp3b_size, multi_allin);
  const auto flops = build_stratified_flop_subset(num_flops);

  std::vector<std::vector<int32_t>> flop_to_pf(flops.size());
  for (size_t fi = 0; fi < flops.size(); ++fi) flop_to_pf[fi] = build_nlhe_flop_to_pf(flops[fi].board);

  // Precompute 8,192 5-card AllInShowdown boards in parallel for exact preflop all-in equity (<0.2% std err).
  struct AllInB { SortedRiverHands hands; std::vector<int32_t> s2pf; };
  constexpr int kNumAllInBoards = 8192;
  std::vector<AllInB> allin_boards(kNumAllInBoards);
  {
    const int nthreads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    std::vector<std::thread> workers;
    for (int tid = 0; tid < nthreads; ++tid) {
      workers.emplace_back([&, tid]() {
        std::mt19937_64 rng(1337ULL + static_cast<uint64_t>(tid) * 999983ULL);
        std::array<Card, 52> deck{};
        std::iota(deck.begin(), deck.end(), 0);
        for (int b = tid; b < kNumAllInBoards; b += nthreads) {
          std::shuffle(deck.begin(), deck.end(), rng);
          std::array<Card, 5> bd = {deck[0], deck[1], deck[2], deck[3], deck[4]};
          auto tbl = RiverBoardTable::build(bd);
          AllInB ab;
          ab.hands = build_nlhe_river_hands(tbl);
          ab.s2pf.resize(ab.hands.num_combos);
          for (int s = 0; s < ab.hands.num_combos; ++s) {
            uint32_t pk = ab.hands.sorted_packed[s];
            ab.s2pf[s] = colex2(tbl.local_to_card[pk & 0xFF], tbl.local_to_card[(pk >> 8) & 0xFF]);
          }
          allin_boards[b] = std::move(ab);
        }
      });
    }
    for (auto& w : workers) w.join();
  }

  std::vector<int32_t> postflop_nodes;
  for (int32_t snid : tree.showdown_nodes)
    if (tree.nodes[snid].type == PreflopNodeType::PostflopEntry) postflop_nodes.push_back(snid);

  const bool use_batching = (batch_flops > 0 && batch_flops < static_cast<int>(flops.size()));
  const int num_batches = use_batching ? ((static_cast<int>(flops.size()) + batch_flops - 1) / batch_flops) : 1;

  std::printf("=== 100%% Exact 3-Street GPU HU NLHE %.0fbb Preflop Solver ===\n", stack);
  if (use_batching) {
    std::printf("Flops: %zu exact canonical | Stratified mini-batch %d/pass (%d batches/epoch, stateless 0-TBW)\n",
                flops.size(), batch_flops, num_batches);
  } else {
    std::printf("Flops: %zu marginal-matched | All 49 Turns x All 48 Rivers = 2,352 exact rivers/flop!\n", flops.size());
  }
  if (r5b > r4b + 1.0f && r5b + ante < stack - 1.0f) {
    std::printf("Tree: BTN %.1fbb -> BB %.1fbb -> BTN %.1fbb -> BB %.1fbb -> BTN %.0fbb (ante=%.2fbb/p, pot0=%.2fbb) | outer=%d, inner=%d, rake=%.1f%%\n\n",
                open_size, r3b, r4b, r5b, stack, ante, 1.5f + 2.0f * ante, outer_iters, inner_iters, 100.0 * rake_rate);
  } else {
    std::printf("Tree: BTN %.1fbb -> BB %.1fbb -> BTN %.1fbb -> BB %.0fbb (ante=%.2fbb/p, pot0=%.2fbb) | outer=%d, inner=%d, rake=%.1f%%\n\n",
                open_size, r3b, r4b, stack, ante, 1.5f + 2.0f * ante, outer_iters, inner_iters, 100.0 * rake_rate);
  }

  const int C = kNumNlheCanonHands;
  const int N_nodes = static_cast<int>(tree.nodes.size());
  const int E = tree.total_action_edges;
  std::vector<float> regrets(E * C, 0.0f), cum_strat(E * C, 0.0f), cur_strat(E * C, 0.0f);

  PreflopSession::install_signal_handlers();
  int start_iter = 1;
  const std::string ckpt_path = out_dir + "/preflop_state.bin";
  if (resume) {
    int saved_iter = 0;
    if (PreflopSession::load_checkpoint(ckpt_path, tree, C, saved_iter, regrets, cum_strat)) {
      start_iter = saved_iter + 1;
      std::printf("[RESUME] Loaded checkpoint at outer iter %d from %s\n\n", saved_iter, ckpt_path.c_str());
    }
  }

  auto export_snapshot = [&](int completed_iter) {
    PreflopSession::save_checkpoint(ckpt_path, tree, C, completed_iter, regrets, cum_strat);
    std::vector<float> avg;
    PreflopSession::compute_average_strategy(tree, C, cum_strat, avg);
    const int open_a = allow_limp ? 2 : 1;
    std::vector<float> bo(C), b3(C), b4(C), bl(C);
    for (int c = 0; c < C; ++c) {
      bo[c] = avg[open_a * C + c];
      if (allow_limp) bl[c] = avg[1 * C + c];
      b3[c] = avg[(tree.node_edge_offset[1] + 2) * C + c];
      b4[c] = avg[(tree.node_edge_offset[2] + 2) * C + c];
    }
    save_pio_range_txt(out_dir + "/btn_open.txt", iso, bo);
    if (allow_limp) save_pio_range_txt(out_dir + "/btn_limp.txt", iso, bl);
    save_pio_range_txt(out_dir + "/bb_3bet.txt", iso, b3);
    save_pio_range_txt(out_dir + "/btn_4bet.txt", iso, b4);
    PreflopSession::export_ranges_json(out_dir + "/all_ranges.json", tree, C, completed_iter, outer_iters, avg);
  };

  const std::vector<float> all_ones(kNumNlheFlopCombos, 1.0f);
  constexpr double kFlopScale = 1225.0 / 1081.0;  // C(50,2) / C(47,2)
  constexpr double kRivScale = 1225.0 / 990.0;    // C(50,2) / C(45,2)

  std::vector<std::vector<float>> cr0(N_nodes, std::vector<float>(C, 0.0f));
  std::vector<std::vector<float>> cr1(N_nodes, std::vector<float>(C, 0.0f));
  std::vector<std::vector<float>> cfv0(N_nodes, std::vector<float>(C, 0.0f));
  std::vector<std::vector<float>> cfv1(N_nodes, std::vector<float>(C, 0.0f));
  std::vector<float> r1326_0(kNumNlhePreflopCombos), r1326_1(kNumNlhePreflopCombos);
  std::vector<float> d52_0(kNumNlhePreflopCombos), d52_1(kNumNlhePreflopCombos);
  std::vector<float> oop_f(kNumNlheFlopCombos), ip_f(kNumNlheFlopCombos);
  std::vector<float> d_oop_f(kNumNlheFlopCombos), d_ip_f(kNumNlheFlopCombos);
  std::vector<float> cfv_oop_f(kNumNlheFlopCombos), cfv_ip_f(kNumNlheFlopCombos);

  // Host-RAM postflop regret pool for warm-starting across outer passes (skipped in stateless mini-batch mode).
  std::vector<std::vector<std::vector<uint16_t>>> warm_regs;
  std::vector<std::vector<CompressedWarmRegrets>> warm_regs_q8;
  std::vector<std::vector<int>> warm_iters_done;
  if (!use_batching) {
    if (compress_warm) {
      warm_regs_q8.assign(postflop_nodes.size(), std::vector<CompressedWarmRegrets>(flops.size()));
    } else {
      warm_regs.assign(postflop_nodes.size(), std::vector<std::vector<uint16_t>>(flops.size()));
    }
    warm_iters_done.assign(postflop_nodes.size(), std::vector<int>(flops.size(), 0));
  }

  // Deterministic stratified epoch partitioner for mini-batching over all 1,755 flops.
  int cached_epoch = -1;
  std::vector<std::vector<size_t>> epoch_batches;
  auto get_active_flops = [&](int iter_1based) -> const std::vector<size_t>& {
    int ep = (iter_1based - 1) / num_batches;
    if (ep != cached_epoch) {
      cached_epoch = ep;
      epoch_batches.assign(num_batches, {});
      if (!use_batching) {
        epoch_batches[0].resize(flops.size());
        std::iota(epoch_batches[0].begin(), epoch_batches[0].end(), 0);
      } else {
        std::array<std::vector<size_t>, 18> by_stratum;
        for (size_t fi = 0; fi < flops.size(); ++fi) {
          int sid = flops[fi].suit_cat * 6 + flops[fi].rank_cat;
          by_stratum[sid].push_back(fi);
        }
        size_t pos = 0;
        for (int sid = 0; sid < 18; ++sid) {
          auto& v = by_stratum[sid];
          std::mt19937_64 rng(0x9E3779B97F4A7C15ULL + static_cast<uint64_t>(ep) * 1000003ULL + static_cast<uint64_t>(sid));
          std::shuffle(v.begin(), v.end(), rng);
          for (size_t fi : v) {
            epoch_batches[pos % num_batches].push_back(fi);
            ++pos;
          }
        }
        std::mt19937_64 brng(0xBF58476D1CE4E5B9ULL + static_cast<uint64_t>(ep) * 1000033ULL);
        std::shuffle(epoch_batches.begin(), epoch_batches.end(), brng);
      }
    }
    return epoch_batches[(iter_1based - 1) % num_batches];
  };

  size_t peak_vram = 0;

  for (int iter = start_iter; iter <= outer_iters; ++iter) {
    auto t0 = std::chrono::steady_clock::now();

    for (size_t aid = 0; aid < tree.action_nodes.size(); ++aid) {
      int na = tree.nodes[tree.action_nodes[aid]].num_actions;
      int off = tree.node_edge_offset[aid];
      for (int c = 0; c < C; ++c) {
        float sum = 0.0f;
        for (int a = 0; a < na; ++a) if (regrets[(off + a) * C + c] > 0.0f) sum += regrets[(off + a) * C + c];
        for (int a = 0; a < na; ++a)
          cur_strat[(off + a) * C + c] = (sum > 1e-20f) ? (std::max(0.0f, regrets[(off + a) * C + c]) / sum) : (1.0f / na);
      }
    }

    std::fill(cr0[0].begin(), cr0[0].end(), 1.0f);
    std::fill(cr1[0].begin(), cr1[0].end(), 1.0f);
    for (size_t aid = 0; aid < tree.action_nodes.size(); ++aid) {
      int32_t nid = tree.action_nodes[aid];
      const auto& node = tree.nodes[nid];
      int off = tree.node_edge_offset[aid];
      for (int a = 0; a < node.num_actions; ++a) {
        int32_t ch = tree.actions[node.action_offset + a].child;
        const float* sp = &cur_strat[(off + a) * C];
        for (int c = 0; c < C; ++c) {
          cr0[ch][c] = cr0[nid][c] * ((node.player == 0) ? sp[c] : 1.0f);
          cr1[ch][c] = cr1[nid][c] * ((node.player == 1) ? sp[c] : 1.0f);
        }
      }
    }

    // Folds (exact 52-card IE)
    for (int32_t fnid : tree.fold_nodes) {
      const auto& node = tree.nodes[fnid];
      for (int h = 0; h < kNumNlhePreflopCombos; ++h) {
        uint8_t c = iso.combo_to_canon[h];
        r1326_0[h] = cr0[fnid][c]; r1326_1[h] = cr1[fnid][c];
      }
      disjoint_reach_2card<52>(r1326_1, d52_0);
      disjoint_reach_2card<52>(r1326_0, d52_1);
      float pay0 = (node.player == 0) ? node.invested[1] : -node.invested[0];
      float pay1 = (node.player == 1) ? node.invested[0] : -node.invested[1];
      std::array<double, C> a0{}, a1{};
      for (int h = 0; h < kNumNlhePreflopCombos; ++h) {
        uint8_t c = iso.combo_to_canon[h];
        a0[c] += d52_0[h] * pay0; a1[c] += d52_1[h] * pay1;
      }
      for (int c = 0; c < C; ++c) {
        cfv0[fnid][c] = static_cast<float>(a0[c] / iso.canon_mult[c]);
        cfv1[fnid][c] = static_cast<float>(a1[c] / iso.canon_mult[c]);
      }
    }

    // All-In Showdown (parallel across 8,192 5-card boards)
    for (int32_t snid : tree.showdown_nodes) {
      const auto& node = tree.nodes[snid];
      if (node.type != PreflopNodeType::AllInShowdown) continue;
      for (int h = 0; h < kNumNlhePreflopCombos; ++h) {
        uint8_t c = iso.combo_to_canon[h];
        r1326_0[h] = cr0[snid][c]; r1326_1[h] = cr1[snid][c];
      }
      float rake = std::min(rake_cap, node.pot * rake_rate);
      float hn = 0.5f * (node.pot - rake);
      float b0 = hn - node.invested[0], b1 = hn - node.invested[1];
      const int nthreads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
      std::vector<std::array<double, C>> t_a0(nthreads), t_a1(nthreads), t_wu(nthreads);
      std::vector<std::thread> workers;
      for (int tid = 0; tid < nthreads; ++tid) {
        workers.emplace_back([&, tid]() {
          auto& la0 = t_a0[tid]; auto& la1 = t_a1[tid]; auto& lwu = t_wu[tid];
          la0.fill(0.0); la1.fill(0.0); lwu.fill(0.0);
          std::vector<float> rr0, rr1, wl0, dj0, wl1, dj1;
          for (int b = tid; b < kNumAllInBoards; b += nthreads) {
            const auto& ab = allin_boards[b];
            int nr = ab.hands.num_combos;
            rr0.resize(nr); rr1.resize(nr); wl0.resize(nr); dj0.resize(nr); wl1.resize(nr); dj1.resize(nr);
            for (int s = 0; s < nr; ++s) { rr0[s] = r1326_0[ab.s2pf[s]]; rr1[s] = r1326_1[ab.s2pf[s]]; }
            showdown_cpu(ab.hands, rr1, wl0, dj0);
            showdown_cpu(ab.hands, rr0, wl1, dj1);
            for (int s = 0; s < nr; ++s) {
              uint8_t c = iso.combo_to_canon[ab.s2pf[s]];
              la0[c] += b0 * dj0[s] + hn * wl0[s];
              la1[c] += b1 * dj1[s] + hn * wl1[s];
              lwu[c] += 1.0;
            }
          }
        });
      }
      for (auto& w : workers) w.join();
      for (int c = 0; c < C; ++c) {
        double a0 = 0.0, a1 = 0.0, wu = 0.0;
        for (int tid = 0; tid < nthreads; ++tid) { a0 += t_a0[tid][c]; a1 += t_a1[tid][c]; wu += t_wu[tid][c]; }
        double sc = (wu > 0.0) ? (kRivScale / wu) : 0.0;
        cfv0[snid][c] = static_cast<float>(a0 * sc);
        cfv1[snid][c] = static_cast<float>(a1 * sc);
      }
    }

    // 100% Exact 3-Street Postflop (Flop + all 49 Turns + all 48 Rivers via CudaNlheFlopSolver, warm-started in host RAM!)
    for (size_t pni = 0; pni < postflop_nodes.size(); ++pni) {
      int32_t snid = postflop_nodes[pni];
      const auto& node = tree.nodes[snid];
      for (int h = 0; h < kNumNlhePreflopCombos; ++h) {
        uint8_t c = iso.combo_to_canon[h];
        r1326_0[h] = cr0[snid][c]; r1326_1[h] = cr1[snid][c];
      }

      FlopTreeConfig fcfg;
      fcfg.store_cum = false;
      fcfg.flop_cfg.initial_pot = node.pot;
      fcfg.flop_cfg.effective_stack = std::max(0.0f, stack - node.invested[0]);
      fcfg.flop_cfg.oop_raise_sizes = {0.75f};
      fcfg.flop_cfg.ip_raise_sizes = {0.75f};
      fcfg.flop_cfg.max_raises = 1;
      fcfg.flop_cfg.add_allin = true;
      fcfg.flop_cfg.rake_rate = rake_rate;
      fcfg.flop_cfg.rake_cap = rake_cap;

      if (deep_tree) {
        // Deep-stack multi-sizing 3-street tree (Turn/River overbets, no OOP SRP flop donk)
        if (node.pot <= 10.0f) {
          // SRP: IP 33%/75% flop (no OOP donk), 75%/150% turn & river + All-In
          fcfg.flop_cfg.oop_bet_sizes = {};
          fcfg.flop_cfg.ip_bet_sizes = {0.33f, 0.75f};
          fcfg.flop_cfg.add_allin = false;
          fcfg.turn_cfg = fcfg.flop_cfg;
          fcfg.turn_cfg.oop_bet_sizes = {0.75f, 1.50f};
          fcfg.turn_cfg.ip_bet_sizes = {0.75f, 1.50f};
          fcfg.turn_cfg.add_allin = true;
          fcfg.river_cfg = fcfg.turn_cfg;
        } else if (node.pot <= 35.0f) {
          // 3BP: 33%/75% flop, 75%/125% turn & river + All-In
          fcfg.flop_cfg.oop_bet_sizes = {0.33f, 0.75f};
          fcfg.flop_cfg.ip_bet_sizes = {0.33f, 0.75f};
          fcfg.flop_cfg.add_allin = false;
          fcfg.turn_cfg = fcfg.flop_cfg;
          fcfg.turn_cfg.oop_bet_sizes = {0.75f, 1.25f};
          fcfg.turn_cfg.ip_bet_sizes = {0.75f, 1.25f};
          fcfg.turn_cfg.add_allin = true;
          fcfg.river_cfg = fcfg.turn_cfg;
        } else {
          // 4BP & 5BP: 33% flop, 66% turn, 75% river + All-In
          fcfg.flop_cfg.oop_bet_sizes = {0.33f};
          fcfg.flop_cfg.ip_bet_sizes = {0.33f};
          fcfg.flop_cfg.add_allin = (node.pot >= 80.0f);
          fcfg.turn_cfg = fcfg.flop_cfg;
          fcfg.turn_cfg.oop_bet_sizes = {0.66f};
          fcfg.turn_cfg.ip_bet_sizes = {0.66f};
          fcfg.turn_cfg.add_allin = true;
          fcfg.river_cfg = fcfg.turn_cfg;
          fcfg.river_cfg.oop_bet_sizes = {0.75f};
          fcfg.river_cfg.ip_bet_sizes = {0.75f};
        }
      } else if (pio_sym) {
        // Symmetric single-sizing 3-street tree across SRP/3BP/4BP (Pio preflop style: 50/75/75, max_raises=1)
        fcfg.flop_cfg.oop_bet_sizes = {0.50f};
        fcfg.flop_cfg.ip_bet_sizes = {0.50f};
        fcfg.flop_cfg.add_allin = false;
        fcfg.turn_cfg = fcfg.flop_cfg;
        fcfg.turn_cfg.oop_bet_sizes = {0.75f};
        fcfg.turn_cfg.ip_bet_sizes = {0.75f};
        fcfg.turn_cfg.add_allin = true;
        fcfg.river_cfg = fcfg.turn_cfg;
      } else if (node.pot <= 10.0f) {
        // SRP (SPR 19.5): 50% flop, 75%/125% turn & river, max_raises=1 on all 3 streets
        fcfg.flop_cfg.oop_bet_sizes = {0.50f};
        fcfg.flop_cfg.ip_bet_sizes = {0.50f};
        fcfg.turn_cfg = fcfg.flop_cfg;
        fcfg.turn_cfg.oop_bet_sizes = {0.75f, 1.25f};
        fcfg.turn_cfg.ip_bet_sizes = {0.75f, 1.25f};
        fcfg.river_cfg = fcfg.turn_cfg;
      } else if (node.pot <= 30.0f) {
        // 3BP (SPR 4.5): 33%/75% flop, 75% turn & river, max_raises=1 on all 3 streets
        fcfg.flop_cfg.oop_bet_sizes = {0.33f, 0.75f};
        fcfg.flop_cfg.ip_bet_sizes = {0.33f, 0.75f};
        fcfg.turn_cfg = fcfg.flop_cfg;
        fcfg.turn_cfg.oop_bet_sizes = {0.75f};
        fcfg.turn_cfg.ip_bet_sizes = {0.75f};
        fcfg.river_cfg = fcfg.turn_cfg;
      } else {
        // 4BP (SPR 1.6): 33% flop, 50% turn, 75% river, max_raises=1 on all 3 streets
        fcfg.flop_cfg.oop_bet_sizes = {0.33f};
        fcfg.flop_cfg.ip_bet_sizes = {0.33f};
        fcfg.turn_cfg = fcfg.flop_cfg;
        fcfg.turn_cfg.oop_bet_sizes = {0.50f};
        fcfg.turn_cfg.ip_bet_sizes = {0.50f};
        fcfg.river_cfg = fcfg.turn_cfg;
        fcfg.river_cfg.oop_bet_sizes = {0.75f};
        fcfg.river_cfg.ip_bet_sizes = {0.75f};
      }

      const auto& active_flops = get_active_flops(iter);
      const int n_workers = std::min<int>(gpu_workers, static_cast<int>(active_flops.size()));
      std::vector<std::array<double, C>> w_acc_btn(n_workers), w_acc_bb(n_workers), w_wu(n_workers);
      std::vector<size_t> w_peak_vram(n_workers, 0);
      for (int w = 0; w < n_workers; ++w) {
        w_acc_btn[w].fill(0.0);
        w_acc_bb[w].fill(0.0);
        w_wu[w].fill(0.0);
      }

      auto spill_path_for = [&](size_t p, size_t fi) -> std::string {
        return spill_dir + "/reg_p" + std::to_string(p) + "_f" + std::to_string(fi) + ".bin";
      };

      int num_gpus = 1;
      cudaGetDeviceCount(&num_gpus);
      if (num_gpus < 1) num_gpus = 1;
      std::atomic<size_t> next_bidx{0};
      auto run_worker = [&](int wid) {
        cudaSetDevice(wid % num_gpus);
        std::vector<float> l_oop_f(kNumNlheFlopCombos), l_ip_f(kNumNlheFlopCombos);
        std::vector<float> l_d_oop_f(kNumNlheFlopCombos), l_d_ip_f(kNumNlheFlopCombos);
        std::vector<float> l_cfv_oop_f(kNumNlheFlopCombos), l_cfv_ip_f(kNumNlheFlopCombos);
        std::vector<uint16_t> spill_buf;
        auto& la_btn = w_acc_btn[wid];
        auto& la_bb = w_acc_bb[wid];
        auto& lwu = w_wu[wid];
        size_t l_peak = 0;

        while (true) {
          size_t bidx = next_bidx.fetch_add(1, std::memory_order_relaxed);
          if (bidx >= active_flops.size()) break;
          const size_t fi = active_flops[bidx];
          const auto& wf = flops[fi];
          const auto& f2p = flop_to_pf[fi];
          for (int i = 0; i < kNumNlheFlopCombos; ++i) {
            l_oop_f[i] = r1326_1[f2p[i]];
            l_ip_f[i] = r1326_0[f2p[i]];
          }
          CudaNlheFlopSolver nl(fcfg, wf.board, all_ones, all_ones);
          l_peak = std::max(l_peak, nl.vram_bytes());
          nl.set_root_ranges(l_oop_f, l_ip_f);
          const bool is_spilled = (use_spill && static_cast<int>(fi) >= ram_flops);
          if (use_batching) {
            nl.step(inner_iters);
          } else if (is_spilled) {
            const std::string spath = spill_path_for(pni, fi);
            if (warm_iters_done[pni][fi] == 0) {
              nl.step(inner_iters);
              warm_iters_done[pni][fi] = inner_iters;
            } else {
              std::ifstream ifs(spath, std::ios::binary | std::ios::ate);
              if (!ifs) throw std::runtime_error("Failed to open spill file: " + spath);
              const size_t bytes = static_cast<size_t>(ifs.tellg());
              ifs.seekg(0);
              spill_buf.resize(bytes / sizeof(uint16_t));
              ifs.read(reinterpret_cast<char*>(spill_buf.data()), static_cast<std::streamsize>(bytes));
              nl.load_regrets_from_host(spill_buf, std::min(warm_iters_done[pni][fi], 60));
              nl.step(warm_iters);
              warm_iters_done[pni][fi] += warm_iters;
            }
          } else if (compress_warm) {
            auto& qbuf = warm_regs_q8[pni][fi];
            if (qbuf.empty()) {
              nl.step(inner_iters);
              warm_iters_done[pni][fi] = inner_iters;
            } else {
              qbuf.decompress_to(spill_buf);
              nl.load_regrets_from_host(spill_buf, std::min(warm_iters_done[pni][fi], 60));
              nl.step(warm_iters);
              warm_iters_done[pni][fi] += warm_iters;
            }
          } else {
            auto& wbuf = warm_regs[pni][fi];
            if (wbuf.empty()) {
              nl.step(inner_iters);
              warm_iters_done[pni][fi] = inner_iters;
            } else {
              nl.load_regrets_from_host(wbuf, std::min(warm_iters_done[pni][fi], 60));
              nl.step(warm_iters);
              warm_iters_done[pni][fi] += warm_iters;
            }
          }
          nl.reset_root_cfv_avg();
          nl.eval_frozen_root_cfvs();
          nl.get_last_root_cfvs(l_cfv_oop_f, l_cfv_ip_f);
          if (!use_batching) {
            if (is_spilled) {
              nl.save_regrets_to_host(spill_buf);
              const std::string spath = spill_path_for(pni, fi);
              std::ofstream ofs(spath, std::ios::binary);
              if (!ofs) throw std::runtime_error("Failed to write spill file: " + spath);
              ofs.write(reinterpret_cast<const char*>(spill_buf.data()),
                        static_cast<std::streamsize>(spill_buf.size() * sizeof(uint16_t)));
            } else if (compress_warm) {
              nl.save_regrets_to_host(spill_buf);
              warm_regs_q8[pni][fi].compress_from(spill_buf);
            } else {
              nl.save_regrets_to_host(warm_regs[pni][fi]);
            }
          }

          disjoint_reach_2card<49>(l_ip_f, l_d_oop_f);
          disjoint_reach_2card<49>(l_oop_f, l_d_ip_f);
          if (iter == 1 && bidx == 0) {
            double s_ip = 0.0, s_oop = 0.0, s_pair = 0.0;
            for (int i = 0; i < kNumNlheFlopCombos; ++i) {
              s_ip += l_ip_f[i] * (l_cfv_ip_f[i] - node.invested[0] * l_d_ip_f[i]);
              s_oop += l_oop_f[i] * (l_cfv_oop_f[i] - node.invested[1] * l_d_oop_f[i]);
              s_pair += l_ip_f[i] * l_d_ip_f[i];
            }
            std::printf("    [flop0 %s raw] ip=%+.4f oop=%+.4f sum=%+.4f (pot=%.1f)\n",
                        node.label.c_str(), s_ip / s_pair, s_oop / s_pair, (s_ip + s_oop) / s_pair, node.pot);
            std::fflush(stdout);
          }
          for (int i = 0; i < kNumNlheFlopCombos; ++i) {
            uint8_t c = iso.combo_to_canon[f2p[i]];
            la_btn[c] += wf.weight * (l_cfv_ip_f[i] - node.invested[0] * l_d_ip_f[i]);
            la_bb[c] += wf.weight * (l_cfv_oop_f[i] - node.invested[1] * l_d_oop_f[i]);
            lwu[c] += wf.weight;
          }
        }
        w_peak_vram[wid] = l_peak;
      };

      if (n_workers == 1) {
        run_worker(0);
      } else {
        std::vector<std::thread> gpu_threads;
        gpu_threads.reserve(n_workers);
        for (int w = 0; w < n_workers; ++w) gpu_threads.emplace_back(run_worker, w);
        for (auto& t : gpu_threads) t.join();
      }

      std::array<double, C> acc_btn{}, acc_bb{}, wu{};
      for (int w = 0; w < n_workers; ++w) {
        peak_vram = std::max(peak_vram, w_peak_vram[w]);
        for (int c = 0; c < C; ++c) {
          acc_btn[c] += w_acc_btn[w][c];
          acc_bb[c] += w_acc_bb[w][c];
          wu[c] += w_wu[w][c];
        }
      }
      for (int c = 0; c < C; ++c) {
        double sc = (wu[c] > 0.0) ? (kFlopScale / wu[c]) : 0.0;
        cfv0[snid][c] = static_cast<float>(acc_btn[c] * sc);
        cfv1[snid][c] = static_cast<float>(acc_bb[c] * sc);
      }
      if (iter <= 2) {
        double dt_n = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double nev0 = 0.0, nev1 = 0.0;
        for (int c = 0; c < C; ++c) {
          nev0 += iso.canon_mult[c] * cr0[snid][c] * cfv0[snid][c];
          nev1 += iso.canon_mult[c] * cr1[snid][c] * cfv1[snid][c];
        }
        nev0 /= (1326.0 * 1225.0); nev1 /= (1326.0 * 1225.0);
        std::printf("  [iter %d | %s done at %.1fs | ev0=%+.4f ev1=%+.4f sum=%+.4f]\n",
                    iter, node.label.c_str(), dt_n, nev0, nev1, nev0 + nev1);
        std::fflush(stdout);
      }
    }

    // Exact Alternating Outer DCFR (odd iters update BTN, even iters update BB -> eliminates simultaneous ping-pong!)
    if (use_batching) {
      if (iter == num_batches || iter == 2 * num_batches) {
        std::fill(cum_strat.begin(), cum_strat.end(), 0.0f);
      }
    } else if (iter == 16 || iter == 40 || (avg_reset > 0 && iter == avg_reset)) {
      std::fill(cum_strat.begin(), cum_strat.end(), 0.0f);
    }
    const int upd_p = (iter - 1) & 1;
    const float t_p = static_cast<float>((iter + 1) / 2);
    const float ta = std::pow(t_p, 1.5f);
    const float pos_d = ta / (ta + 1.0f);
    const float sw = t_p * t_p;

    for (int aid = static_cast<int>(tree.action_nodes.size()) - 1; aid >= 0; --aid) {
      int32_t nid = tree.action_nodes[aid];
      const auto& node = tree.nodes[nid];
      int off = tree.node_edge_offset[aid];
      for (int c = 0; c < C; ++c) {
        if (node.player == 0) {
          float nv = 0.0f, s1 = 0.0f;
          for (int a = 0; a < node.num_actions; ++a) {
            int32_t ch = tree.actions[node.action_offset + a].child;
            nv += cur_strat[(off + a) * C + c] * cfv0[ch][c];
            s1 += cfv1[ch][c];
          }
          cfv0[nid][c] = nv; cfv1[nid][c] = s1;
          if (upd_p == 0) {
            for (int a = 0; a < node.num_actions; ++a) {
              int32_t ch = tree.actions[node.action_offset + a].child;
              int idx = (off + a) * C + c;
              float r = regrets[idx];
              regrets[idx] = r * ((r >= 0.0f) ? pos_d : 0.0f) + (cfv0[ch][c] - nv);
              cum_strat[idx] += sw * cur_strat[idx];
            }
          }
        } else {
          float s0 = 0.0f, nv = 0.0f;
          for (int a = 0; a < node.num_actions; ++a) {
            int32_t ch = tree.actions[node.action_offset + a].child;
            s0 += cfv0[ch][c];
            nv += cur_strat[(off + a) * C + c] * cfv1[ch][c];
          }
          cfv0[nid][c] = s0; cfv1[nid][c] = nv;
          if (upd_p == 1) {
            for (int a = 0; a < node.num_actions; ++a) {
              int32_t ch = tree.actions[node.action_offset + a].child;
              int idx = (off + a) * C + c;
              float r = regrets[idx];
              regrets[idx] = r * ((r >= 0.0f) ? pos_d : 0.0f) + (cfv1[ch][c] - nv);
              cum_strat[idx] += sw * cur_strat[idx];
            }
          }
        }
      }
    }

    std::vector<uint16_t> mult16(iso.canon_mult.begin(), iso.canon_mult.end());
    const auto inv = PreflopSession::compute_invariants(
        tree, C, mult16, 1326.0 * 1225.0, cfv0, cfv1);
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    export_snapshot(iter);
    if (use_batching || iter <= 6 || (iter <= 20 && iter % 2 == 0) || iter % 5 == 0 || iter == outer_iters || PreflopSession::stop_requested()) {
      double btn_l = 0.0, btn_r = 0.0, bb_3b_r = 0.0, btn_4b_r = 0.0, tot_m = 0.0;
      const int na0 = tree.nodes[tree.action_nodes[0]].num_actions;
      const int na1 = tree.nodes[tree.action_nodes[1]].num_actions;
      const int na2 = tree.nodes[tree.action_nodes[2]].num_actions;
      const int o0 = tree.node_edge_offset[0];
      const int o1 = tree.node_edge_offset[1];
      const int o2 = tree.node_edge_offset[2];
      const int open_a = allow_limp ? 2 : 1;
      for (int c = 0; c < C; ++c) {
        float s0 = 0.0f; for (int a = 0; a < na0; ++a) s0 += cum_strat[(o0 + a) * C + c];
        if (allow_limp) btn_l += iso.canon_mult[c] * ((s0 > 1e-20f) ? (cum_strat[(o0 + 1) * C + c] / s0) : (1.0f / na0));
        btn_r += iso.canon_mult[c] * ((s0 > 1e-20f) ? (cum_strat[(o0 + open_a) * C + c] / s0) : (1.0f / na0));
        float s1 = 0.0f; for (int a = 0; a < na1; ++a) s1 += cum_strat[(o1 + a) * C + c];
        bb_3b_r += iso.canon_mult[c] * ((s1 > 1e-20f) ? (cum_strat[(o1 + 2) * C + c] / s1) : (1.0f / na1));
        float s2 = 0.0f; for (int a = 0; a < na2; ++a) s2 += cum_strat[(o2 + a) * C + c];
        btn_4b_r += iso.canon_mult[c] * ((s2 > 1e-20f) ? (cum_strat[(o2 + 2) * C + c] / s2) : (1.0f / na2));
        tot_m += iso.canon_mult[c];
      }
      if (allow_limp) {
        std::printf("[Outer %3d/%3d | %5.1fs | VRAM %.0fMB] EV(BTN=%+.3f BB=%+.3f gap=%+.4f) | PF_BR=%.1f bb/100 | Limp %.1f%% | Open %.1f%% | 3B %.1f%% | 4B %.1f%%\n",
                    iter, outer_iters, dt, static_cast<double>(peak_vram) / (1024.0 * 1024.0),
                    inv.ev0_bb, inv.ev1_bb, inv.zero_sum_gap_bb, inv.preflop_exploit_bb100,
                    100.0 * btn_l / tot_m, 100.0 * btn_r / tot_m, 100.0 * bb_3b_r / tot_m, 100.0 * btn_4b_r / tot_m);
      } else {
        std::printf("[Outer %3d/%3d | %5.1fs | VRAM %.0fMB] EV(BTN=%+.3f BB=%+.3f gap=%+.4f) | PF_BR=%.1f bb/100 | Open %.1f%% | 3B %.1f%% | 4B %.1f%%\n",
                    iter, outer_iters, dt, static_cast<double>(peak_vram) / (1024.0 * 1024.0),
                    inv.ev0_bb, inv.ev1_bb, inv.zero_sum_gap_bb, inv.preflop_exploit_bb100,
                    100.0 * btn_r / tot_m, 100.0 * bb_3b_r / tot_m, 100.0 * btn_4b_r / tot_m);
      }
      std::fflush(stdout);
    }
    if (iter == outer_iters) {
      std::printf("\n--- BB_vs_Open Per-Hand EV Breakdown (bb/hand, Fold vs Call(SRP) vs 3-Bet) ---\n");
      int32_t nid_bb = tree.action_nodes[1];
      const auto& nb = tree.nodes[nid_bb];
      int32_t c_fold = tree.actions[nb.action_offset + 0].child;
      int32_t c_call = tree.actions[nb.action_offset + 1].child;
      int32_t c_3b   = tree.actions[nb.action_offset + 2].child;
      // Normalize by BTN's reaching opponent combos at BB_vs_Open!
      double btn_reach_sum = 0.0;
      for (int c = 0; c < C; ++c) btn_reach_sum += iso.canon_mult[c] * cr0[nid_bb][c];
      double norm = btn_reach_sum * (1225.0 / 1326.0);
      for (const char* hname : {"AA", "88", "77", "55", "T9s", "76s", "A2o", "K2o", "Q3o", "52s", "42s", "32s", "72o"}) {
        for (int c = 0; c < C; ++c) {
          if (iso.canon_name[c] == hname) {
            std::printf("  %-4s: Fold=%+.3fbb  Call(SRP)=%+.3fbb  3-Bet=%+.3fbb\n",
                        hname, cfv1[c_fold][c] / norm, cfv1[c_call][c] / norm, cfv1[c_3b][c] / norm);
          }
        }
      }
    }
    if (PreflopSession::stop_requested()) {
      std::printf("[STOP] Graceful pause requested after outer iter %d — checkpoint saved to %s\n",
                  iter, ckpt_path.c_str());
      break;
    }
  }

  // Compute final average strategy, print full node summary + 13x13 matrices + export PioSOLVER ranges!
  std::vector<float> avg(E * C, 0.0f);
  for (size_t aid = 0; aid < tree.action_nodes.size(); ++aid) {
    int na = tree.nodes[tree.action_nodes[aid]].num_actions;
    int off = tree.node_edge_offset[aid];
    for (int c = 0; c < C; ++c) {
      float sum = 0.0f;
      for (int a = 0; a < na; ++a) sum += cum_strat[(off + a) * C + c];
      for (int a = 0; a < na; ++a) avg[(off + a) * C + c] = (sum > 1e-20f) ? (cum_strat[(off + a) * C + c] / sum) : (1.0f / na);
    }
  }

  std::printf("\n--- Final Exact 3-Street HU NLHE 100bb Preflop Frequencies ---\n");
  for (size_t aid = 0; aid < tree.action_nodes.size(); ++aid) {
    const auto& node = tree.nodes[tree.action_nodes[aid]];
    int off = tree.node_edge_offset[aid];
    std::printf("  %-14s (%s):", node.label.c_str(), node.player == 0 ? "BTN" : "BB ");
    for (int a = 0; a < node.num_actions; ++a) {
      double num = 0.0, den = 0.0;
      for (int c = 0; c < C; ++c) { num += iso.canon_mult[c] * avg[(off + a) * C + c]; den += iso.canon_mult[c]; }
      std::printf("  %-13s %5.1f%%", tree.action_label(tree.actions[node.action_offset + a]).c_str(), 100.0 * num / den);
    }
    std::printf("\n");
  }

  const int open_a = allow_limp ? 2 : 1;
  std::vector<float> btn_open(C), bb_3b(C), btn_4b(C);
  for (int c = 0; c < C; ++c) {
    btn_open[c] = avg[open_a * C + c];
    bb_3b[c] = avg[(tree.node_edge_offset[1] + 2) * C + c];
    btn_4b[c] = avg[(tree.node_edge_offset[2] + 2) * C + c];
  }
  print_13x13_matrix("BTN Open 2.5bb", btn_open);
  print_13x13_matrix("BB 3-Bet 10bb vs BTN Open", bb_3b);
  print_13x13_matrix("BTN 4-Bet 23bb vs BB 3-Bet", btn_4b);
  std::printf("\nExported PioSOLVER ranges + all_ranges.json + preflop_state.bin to %s/\n", out_dir.c_str());
  return 0;
}
