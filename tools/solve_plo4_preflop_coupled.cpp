#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include "solver_engine/cards.hpp"
#include "solver_engine/flop_solver.hpp"
#include "solver_engine/game_tree.hpp"
#include "solver_engine/hand_eval.hpp"
#include "solver_engine/preflop_solver.hpp"
#include "solver_engine/river_solver.hpp"
#include "solver_engine/showdown.hpp"

namespace {

using namespace solver;

constexpr uint8_t kS4[24][4] = {
    {0, 1, 2, 3}, {0, 1, 3, 2}, {0, 2, 1, 3}, {0, 2, 3, 1}, {0, 3, 1, 2}, {0, 3, 2, 1},
    {1, 0, 2, 3}, {1, 0, 3, 2}, {1, 2, 0, 3}, {1, 2, 3, 0}, {1, 3, 0, 2}, {1, 3, 2, 0},
    {2, 0, 1, 3}, {2, 0, 3, 1}, {2, 1, 0, 3}, {2, 1, 3, 0}, {2, 3, 0, 1}, {2, 3, 1, 0},
    {3, 0, 1, 2}, {3, 0, 2, 1}, {3, 1, 0, 2}, {3, 1, 2, 0}, {3, 2, 0, 1}, {3, 2, 1, 0},
};

struct WeightedFlop {
  std::array<Card, 3> board{};
  int multiplicity = 0;
  double weight = 0.0;
  int suit_cat = 0;  // 0=monotone, 1=two-tone, 2=rainbow
  int rank_cat = 0;  // 0=trips, 1=paired, 2=connected, 3=high, 4=mid, 5=low
};

std::string flop_to_str(const std::array<Card, 3>& b) {
  std::array<Card, 3> s = b;
  std::sort(s.begin(), s.end(), [](Card a, Card c) {
    if (card_rank(a) != card_rank(c)) return card_rank(a) > card_rank(c);
    return card_suit(a) > card_suit(c);
  });
  return card_to_str(s[0]) + card_to_str(s[1]) + card_to_str(s[2]);
}

// Enumerates all 1,755 exact S_4 canonical flops (sum of multiplicities = 22,100),
// stratifies by suit texture x rank structure, and selects target_n weighted flops
// whose weights sum to 1.0 exactly.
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
          if (ss[0] == ss[2]) {
            wf.suit_cat = 0;  // monotone
          } else if (ss[0] == ss[1] || ss[1] == ss[2]) {
            wf.suit_cat = 1;  // two-tone
          } else {
            wf.suit_cat = 2;  // rainbow
          }
          if (rs[0] == rs[2]) {
            wf.rank_cat = 0;  // trips
          } else if (rs[0] == rs[1] || rs[1] == rs[2]) {
            wf.rank_cat = 1;  // paired
          } else if (rs[2] - rs[0] <= 4) {
            wf.rank_cat = 2;  // connected
          } else if (rs[2] >= 10) {
            wf.rank_cat = 3;  // high (Q/K/A high)
          } else if (rs[2] >= 6) {
            wf.rank_cat = 4;  // mid (8..J high)
          } else {
            wf.rank_cat = 5;  // low (<=7 high)
          }
          canon_map.emplace(best_key, wf);
        } else {
          it->second.multiplicity += 1;
        }
      }
    }
  }

  int total_mult = 0;
  for (const auto& kv : canon_map) total_mult += kv.second.multiplicity;
  if (canon_map.size() != 1755 || total_mult != 22100) {
    throw std::runtime_error("Canonical flop enumeration mismatch (expected 1755 / 22100)");
  }

  if (target_n >= 1755) {
    std::vector<WeightedFlop> all;
    all.reserve(1755);
    for (const auto& kv : canon_map) {
      WeightedFlop wf = kv.second;
      wf.weight = static_cast<double>(wf.multiplicity) / 22100.0;
      all.push_back(wf);
    }
    return all;
  }

  // Group into 18 strata (3 suit textures x 6 rank structures).
  struct Stratum {
    std::vector<WeightedFlop> flops;
    int mult_sum = 0;
    int picks = 0;
    double rem = 0.0;
  };
  std::vector<Stratum> strata(18);
  for (const auto& kv : canon_map) {
    int sid = kv.second.suit_cat * 6 + kv.second.rank_cat;
    strata[static_cast<size_t>(sid)].flops.push_back(kv.second);
    strata[static_cast<size_t>(sid)].mult_sum += kv.second.multiplicity;
  }

  // Sort each stratum by rank sum so evenly-spaced picks cover low->high ranks cleanly.
  for (auto& st : strata) {
    std::sort(st.flops.begin(), st.flops.end(), [](const WeightedFlop& a, const WeightedFlop& b) {
      int sa = card_rank(a.board[0]) + card_rank(a.board[1]) + card_rank(a.board[2]);
      int sb = card_rank(b.board[0]) + card_rank(b.board[1]) + card_rank(b.board[2]);
      if (sa != sb) return sa < sb;
      return a.board < b.board;
    });
  }

  // Hamilton largest-remainder apportionment of target_n across non-empty strata.
  int assigned = 0;
  for (auto& st : strata) {
    if (st.mult_sum == 0) continue;
    double exact = static_cast<double>(target_n) * static_cast<double>(st.mult_sum) / 22100.0;
    st.picks = std::min<int>(static_cast<int>(st.flops.size()), static_cast<int>(std::floor(exact)));
    st.rem = exact - static_cast<double>(st.picks);
    assigned += st.picks;
  }
  while (assigned < target_n) {
    int best_s = -1;
    double best_r = -1.0;
    for (int s = 0; s < 18; ++s) {
      if (strata[static_cast<size_t>(s)].mult_sum == 0) continue;
      if (strata[static_cast<size_t>(s)].picks >=
          static_cast<int>(strata[static_cast<size_t>(s)].flops.size())) {
        continue;
      }
      if (strata[static_cast<size_t>(s)].rem > best_r) {
        best_r = strata[static_cast<size_t>(s)].rem;
        best_s = s;
      }
    }
    if (best_s < 0) break;
    strata[static_cast<size_t>(best_s)].picks += 1;
    strata[static_cast<size_t>(best_s)].rem = -1.0;
    ++assigned;
  }

  std::vector<WeightedFlop> selected;
  selected.reserve(static_cast<size_t>(target_n));
  std::array<double, 13> rank_counts{};
  rank_counts.fill(0.0);

  // Greedy rank-balanced selection within each stratum: picks flops that keep all 13 ranks
  // as evenly represented as possible while still spanning low->high rank sums.
  for (const auto& st : strata) {
    if (st.picks <= 0) continue;
    double stratum_prob = static_cast<double>(st.mult_sum) / 22100.0;
    double per_pick_w = stratum_prob / static_cast<double>(st.picks);
    const size_t n = st.flops.size();
    std::vector<bool> used(n, false);
    for (int k = 0; k < st.picks; ++k) {
      size_t target_idx = static_cast<size_t>(
          std::floor((static_cast<double>(k) + 0.5) * static_cast<double>(n) /
                     static_cast<double>(st.picks)));
      // Search a window around target_idx for the flop that best balances global rank counts.
      size_t win = std::max<size_t>(4, n / static_cast<size_t>(std::max(1, st.picks)));
      size_t lo = (target_idx > win) ? (target_idx - win) : 0;
      size_t hi = std::min(n - 1, target_idx + win);
      size_t best_idx = std::min(target_idx, n - 1);
      double best_score = 1e30;
      for (size_t idx = lo; idx <= hi; ++idx) {
        if (used[idx]) continue;
        const auto& f = st.flops[idx];
        double r_pen = 0.0;
        for (int j = 0; j < 3; ++j) {
          double c = rank_counts[static_cast<size_t>(card_rank(f.board[j]))];
          r_pen += (c + 1.0) * (c + 1.0) - c * c;
        }
        double q_pen = 0.02 * std::abs(static_cast<double>(idx) - static_cast<double>(target_idx)) /
                       std::max(1.0, static_cast<double>(win));
        if (r_pen + q_pen < best_score) {
          best_score = r_pen + q_pen;
          best_idx = idx;
        }
      }
      used[best_idx] = true;
      WeightedFlop wf = st.flops[best_idx];
      wf.weight = per_pick_w;
      for (int j = 0; j < 3; ++j) rank_counts[static_cast<size_t>(card_rank(wf.board[j]))] += 1.0;
      selected.push_back(wf);
    }
  }

  // Normalize initial weights.
  double w_sum = 0.0;
  for (const auto& wf : selected) w_sum += wf.weight;
  for (auto& wf : selected) wf.weight /= w_sum;

  // Exponentiated-gradient (KL-projection) marginal matching over all 22 exact 22,100-flop
  // marginals: 13 rank frequencies (exact 3/13 each) + 3 suit textures + 6 rank structures!
  if (selected.size() >= 16) {
    constexpr int kF = 22;
    std::array<double, kF> target{};
    target.fill(0.0);
    for (int r = 0; r < 13; ++r) target[static_cast<size_t>(r)] = 3.0 / 13.0;
    for (const auto& kv : canon_map) {
      double p = static_cast<double>(kv.second.multiplicity) / 22100.0;
      target[static_cast<size_t>(13 + kv.second.suit_cat)] += p;
      target[static_cast<size_t>(16 + kv.second.rank_cat)] += p;
    }

    const size_t M = selected.size();
    std::vector<std::array<double, kF>> feat(M);
    for (size_t i = 0; i < M; ++i) {
      feat[i].fill(0.0);
      for (int j = 0; j < 3; ++j) feat[i][static_cast<size_t>(card_rank(selected[i].board[j]))] += 1.0;
      feat[i][static_cast<size_t>(13 + selected[i].suit_cat)] = 1.0;
      feat[i][static_cast<size_t>(16 + selected[i].rank_cat)] = 1.0;
    }

    std::vector<double> w(M);
    for (size_t i = 0; i < M; ++i) w[i] = selected[i].weight;

    for (int it = 0; it < 600; ++it) {
      std::array<double, kF> cur{};
      cur.fill(0.0);
      for (size_t i = 0; i < M; ++i) {
        for (int f = 0; f < kF; ++f) cur[static_cast<size_t>(f)] += w[i] * feat[i][static_cast<size_t>(f)];
      }
      double step = 0.25;
      double z = 0.0;
      for (size_t i = 0; i < M; ++i) {
        double g = 0.0;
        for (int f = 0; f < kF; ++f) {
          g += (cur[static_cast<size_t>(f)] - target[static_cast<size_t>(f)]) *
               feat[i][static_cast<size_t>(f)];
        }
        w[i] *= std::exp(-step * g);
        z += w[i];
      }
      for (size_t i = 0; i < M; ++i) w[i] /= z;
    }
    for (size_t i = 0; i < M; ++i) selected[i].weight = w[i];
  }
  return selected;
}

// Exact 4-card Inclusion-Exclusion over N cards (N=52 for preflop, N=49 for flop).
// Computes out_disj[h] = sum_{o disjoint from h} opp_reach[o] in O(C(N,4)).
template <int N>
void compute_disjoint_reach_ie(const std::vector<float>& opp_reach, std::vector<float>& out_disj) {
  constexpr int kR2 = N * (N - 1) / 2;
  constexpr int kR3 = N * (N - 1) * (N - 2) / 6;
  double r0 = 0.0;
  std::array<double, N> r1{};
  std::vector<double> r2(kR2, 0.0);
  std::vector<double> r3(kR3, 0.0);

  int idx = 0;
  for (int c3 = 3; c3 < N; ++c3) {
    int b3 = (c3 * (c3 - 1) * (c3 - 2)) / 6;
    int p3 = (c3 * (c3 - 1)) / 2;
    for (int c2 = 2; c2 < c3; ++c2) {
      int b2 = (c2 * (c2 - 1) * (c2 - 2)) / 6;
      int p2 = (c2 * (c2 - 1)) / 2;
      int p23 = c2 + p3;
      for (int c1 = 1; c1 < c2; ++c1) {
        int p1 = (c1 * (c1 - 1)) / 2;
        int p12 = c1 + p2;
        int p13 = c1 + p3;
        int b123 = c1 + p2 + b3;
        for (int c0 = 0; c0 < c1; ++c0) {
          double w = opp_reach[static_cast<size_t>(idx++)];
          if (w != 0.0) {
            r0 += w;
            r1[c0] += w;
            r1[c1] += w;
            r1[c2] += w;
            r1[c3] += w;
            r2[c0 + p1] += w;
            r2[c0 + p2] += w;
            r2[c0 + p3] += w;
            r2[p12] += w;
            r2[p13] += w;
            r2[p23] += w;
            r3[c0 + p1 + b2] += w;
            r3[c0 + p1 + b3] += w;
            r3[c0 + p2 + b3] += w;
            r3[b123] += w;
          }
        }
      }
    }
  }

  out_disj.resize(opp_reach.size());
  idx = 0;
  for (int c3 = 3; c3 < N; ++c3) {
    int b3 = (c3 * (c3 - 1) * (c3 - 2)) / 6;
    int p3 = (c3 * (c3 - 1)) / 2;
    for (int c2 = 2; c2 < c3; ++c2) {
      int b2 = (c2 * (c2 - 1) * (c2 - 2)) / 6;
      int p2 = (c2 * (c2 - 1)) / 2;
      int p23 = c2 + p3;
      for (int c1 = 1; c1 < c2; ++c1) {
        int p1 = (c1 * (c1 - 1)) / 2;
        int p12 = c1 + p2;
        int p13 = c1 + p3;
        int b123 = c1 + p2 + b3;
        for (int c0 = 0; c0 < c1; ++c0) {
          double s1 = r1[c0] + r1[c1] + r1[c2] + r1[c3];
          double s2 = r2[c0 + p1] + r2[c0 + p2] + r2[c0 + p3] + r2[p12] + r2[p13] + r2[p23];
          double s3 = r3[c0 + p1 + b2] + r3[c0 + p1 + b3] + r3[c0 + p2 + b3] + r3[b123];
          double d = r0 - s1 + s2 - s3 + opp_reach[static_cast<size_t>(idx)];
          out_disj[static_cast<size_t>(idx)] = static_cast<float>(d);
          ++idx;
        }
      }
    }
  }
}

std::vector<int32_t> build_flop_to_pf_map(const std::array<Card, 3>& flop_board) {
  CardMask fmask = card_bit(flop_board[0]) | card_bit(flop_board[1]) | card_bit(flop_board[2]);
  std::array<int, kFlopRemaining> floc_to_card{};
  int loc = 0;
  for (int c = 0; c < kDeckSize; ++c) {
    if (!(fmask & card_bit(static_cast<Card>(c)))) {
      floc_to_card[loc++] = c;
    }
  }
  std::vector<int32_t> f2p(kNumPlo4FlopCombos);
  int fidx = 0;
  for (int c3 = 3; c3 < kFlopRemaining; ++c3) {
    int g3 = floc_to_card[c3];
    for (int c2 = 2; c2 < c3; ++c2) {
      int g2 = floc_to_card[c2];
      for (int c1 = 1; c1 < c2; ++c1) {
        int g1 = floc_to_card[c1];
        for (int c0 = 0; c0 < c1; ++c0) {
          f2p[static_cast<size_t>(fidx++)] = colex4(floc_to_card[c0], g1, g2, g3);
        }
      }
    }
  }
  return f2p;
}

struct AllInBoardData {
  SortedRiverHands hands;
  std::vector<int32_t> sorted_to_pf;
};

std::vector<AllInBoardData> build_allin_boards(int num_boards, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::vector<AllInBoardData> out;
  out.reserve(static_cast<size_t>(num_boards));
  std::array<Card, 52> deck{};
  std::iota(deck.begin(), deck.end(), 0);
  for (int b = 0; b < num_boards; ++b) {
    std::shuffle(deck.begin(), deck.end(), rng);
    std::array<Card, 5> board = {deck[0], deck[1], deck[2], deck[3], deck[4]};
    auto tbl = RiverBoardTable::build(board);
    AllInBoardData abd;
    abd.hands = build_plo4_river_hands(tbl);
    abd.sorted_to_pf.resize(static_cast<size_t>(abd.hands.num_combos));
    // Map sorted river hand index -> 52-card colex4 preflop index.
    for (int s = 0; s < abd.hands.num_combos; ++s) {
      uint32_t pk = abd.hands.sorted_packed[static_cast<size_t>(s)];
      int g0 = tbl.local_to_card[pk & 0xFF];
      int g1 = tbl.local_to_card[(pk >> 8) & 0xFF];
      int g2 = tbl.local_to_card[(pk >> 16) & 0xFF];
      int g3 = tbl.local_to_card[(pk >> 24) & 0xFF];
      abd.sorted_to_pf[static_cast<size_t>(s)] = colex4(g0, g1, g2, g3);
    }
    out.push_back(std::move(abd));
  }
  return out;
}

CfvNetWeights load_cfvnet_if_exists(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs) return CfvNetWeights::create_calibrated_default();
  CfvNetWeights w;
  if (!(ifs >> w.in_dim >> w.hidden_dim >> w.b2)) return CfvNetWeights::create_calibrated_default();
  w.w1.resize(static_cast<size_t>(w.hidden_dim * w.in_dim));
  w.b1.resize(static_cast<size_t>(w.hidden_dim));
  w.w2.resize(static_cast<size_t>(w.hidden_dim));
  for (float& v : w.w1) ifs >> v;
  for (float& v : w.b1) ifs >> v;
  for (float& v : w.w2) ifs >> v;
  if (!ifs) return CfvNetWeights::create_calibrated_default();
  return w;
}

void save_range_bin(const std::string& path, const std::vector<float>& r270k) {
  std::ofstream ofs(path, std::ios::binary);
  uint32_t magic = 0x504C4F34;
  uint32_t count = static_cast<uint32_t>(r270k.size());
  ofs.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
  ofs.write(reinterpret_cast<const char*>(&count), sizeof(count));
  ofs.write(reinterpret_cast<const char*>(r270k.data()),
            static_cast<std::streamsize>(r270k.size() * sizeof(float)));
}

double range_pct(const std::vector<float>& r270k) {
  double sum = 0.0;
  for (float w : r270k) sum += w;
  return (sum / static_cast<double>(r270k.size())) * 100.0;
}

bool save_preflop_state(const std::string& path, int iter, int total_edges,
                        const std::vector<float>& regrets, const std::vector<float>& cum_strat) {
  std::ofstream ofs(path, std::ios::binary);
  if (!ofs) return false;
  uint32_t magic = 0x5046434B;  // "PFCK"
  int32_t it = iter;
  int32_t te = total_edges;
  ofs.write(reinterpret_cast<const char*>(&magic), 4);
  ofs.write(reinterpret_cast<const char*>(&it), 4);
  ofs.write(reinterpret_cast<const char*>(&te), 4);
  ofs.write(reinterpret_cast<const char*>(regrets.data()),
            static_cast<std::streamsize>(regrets.size() * sizeof(float)));
  ofs.write(reinterpret_cast<const char*>(cum_strat.data()),
            static_cast<std::streamsize>(cum_strat.size() * sizeof(float)));
  return ofs.good();
}

bool load_preflop_state(const std::string& path, int expected_edges, int& out_iter,
                        std::vector<float>& regrets, std::vector<float>& cum_strat) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) return false;
  uint32_t magic = 0;
  int32_t it = 0, te = 0;
  ifs.read(reinterpret_cast<char*>(&magic), 4);
  ifs.read(reinterpret_cast<char*>(&it), 4);
  ifs.read(reinterpret_cast<char*>(&te), 4);
  if (!ifs || magic != 0x5046434B || te != expected_edges) return false;
  ifs.read(reinterpret_cast<char*>(regrets.data()),
           static_cast<std::streamsize>(regrets.size() * sizeof(float)));
  ifs.read(reinterpret_cast<char*>(cum_strat.data()),
           static_cast<std::streamsize>(cum_strat.size() * sizeof(float)));
  if (!ifs) return false;
  out_iter = it;
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  int num_flops = 49;
  int outer_iters = 40;
  int inner_iters = 12;
  int flop_raises = 0;
  int turn_raises = 0;
  int river_raises = 0;
  int postflop_depth = 3;
  int max_total_rivers = 200;
  int num_gpus = 0;  // 0 = auto-detect all available CUDA GPUs
  int allin_samples = 256;
  float rake_rate = 0.05f;
  float rake_cap = 3.0f;
  bool allow_limp = true;
  bool resume = false;
  bool use_flop_ckpt = true;
  bool use_ram_ckpt = false;
  std::string ckpt_dir = "/tmp/plo4_preflop_ckpt";
  std::string out_dir = "/home/jneuv/code/solver-engine/preflop_ranges/hu_plo4_100bb_coupled";
  std::string cfvnet_path = "";

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next_str = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
      return argv[++i];
    };
    if (a == "--flops") num_flops = std::stoi(next_str());
    else if (a == "--outer-iters") outer_iters = std::stoi(next_str());
    else if (a == "--inner-iters") inner_iters = std::stoi(next_str());
    else if (a == "--flop-raises") flop_raises = std::stoi(next_str());
    else if (a == "--turn-raises") turn_raises = std::stoi(next_str());
    else if (a == "--river-raises") river_raises = std::stoi(next_str());
    else if (a == "--depth") postflop_depth = std::stoi(next_str());
    else if (a == "--max-rivers") max_total_rivers = std::stoi(next_str());
    else if (a == "--gpus") num_gpus = std::stoi(next_str());
    else if (a == "--allin-samples") allin_samples = std::stoi(next_str());
    else if (a == "--rake-rate") rake_rate = std::stof(next_str());
    else if (a == "--rake-cap") rake_cap = std::stof(next_str());
    else if (a == "--no-limp") allow_limp = false;
    else if (a == "--resume") resume = true;
    else if (a == "--no-flop-ckpt") use_flop_ckpt = false;
    else if (a == "--ram-ckpt") { use_ram_ckpt = true; use_flop_ckpt = false; }
    else if (a == "--checkpoint-dir") ckpt_dir = next_str();
    else if (a == "--out-dir") out_dir = next_str();
    else if (a == "--cfvnet") cfvnet_path = next_str();
    else if (a == "--help" || a == "-h") {
      std::printf(
          "Usage: solve_plo4_preflop_coupled [options]\n"
          "  --flops <N>            Stratified canonical flops (default 49, max 1755)\n"
          "  --outer-iters <M>      Total outer coupled preflop DCFR iterations (default 40)\n"
          "  --inner-iters <K>      Inner GPU Depth-2 Flop+Turn PCFR+ iters per pass (default 12)\n"
          "  --flop-raises <0|1>    Max flop raises in postflop abstraction (default 0)\n"
          "  --allin-samples <S>    Stratified 5-card runouts for AllInShowdown (default 16)\n"
          "  --no-limp              Disable BTN limp branch (SRP/3BP/4BP only)\n"
          "  --checkpoint-dir <dir> NVMe checkpoint directory (default /tmp/plo4_preflop_ckpt)\n"
          "  --resume               Resume from existing checkpoints in --checkpoint-dir\n"
          "  --no-flop-ckpt         Zero-disk mode (do not write per-flop .d2ck files)\n"
          "  --out-dir <dir>        Output directory for solved .plorng ranges\n"
          "  --cfvnet <path>        River CFV-Net weights file\n");
      return 0;
    } else {
      std::fprintf(stderr, "Unknown option: %s\n", a.c_str());
      return 1;
    }
  }

  std::filesystem::create_directories(ckpt_dir);
  std::filesystem::create_directories(out_dir);

  auto t_init0 = std::chrono::steady_clock::now();
  PreflopTreeConfig pf_cfg;
  pf_cfg.sb = 0.5f;
  pf_cfg.bb = 1.0f;
  pf_cfg.effective_stack = 100.0f;
  pf_cfg.open_size = 3.0f;
  pf_cfg.allow_limp = allow_limp;
  pf_cfg.rake_rate = rake_rate;
  pf_cfg.rake_cap = rake_cap;

  const Plo4PreflopIsoMap iso = Plo4PreflopIsoMap::build();
  const PreflopGameTree tree = PreflopGameTree::build_hu_plo4(pf_cfg);
  const auto flops = build_stratified_flop_subset(num_flops);
  const CfvNetWeights cfv_weights = load_cfvnet_if_exists(cfvnet_path);
  const auto allin_boards = build_allin_boards(allin_samples, 1337);

  // Precompute flop_to_pf maps for all selected flops.
  std::vector<std::vector<int32_t>> flop_to_pf(flops.size());
  for (size_t fi = 0; fi < flops.size(); ++fi) {
    flop_to_pf[fi] = build_flop_to_pf_map(flops[fi].board);
  }

  std::vector<int32_t> postflop_nodes;
  for (int32_t snid : tree.showdown_nodes) {
    if (tree.nodes[static_cast<size_t>(snid)].type == PreflopNodeType::PostflopEntry) {
      postflop_nodes.push_back(snid);
    }
  }

  double init_ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t_init0)
                       .count();

  std::printf("=== Out-of-Core Coupled Multi-Flop GPU HU PLO4 100bb Preflop Solver ===\n");
  std::printf("Canonical preflop hands : %d (exact S4 Burnside = 16432 over 270,725 combos)\n",
              iso.num_canonical);
  std::printf("Stratified canonical flops: %zu (from 1,755 canonical / 22,100 total)\n",
              flops.size());
  std::printf("Postflop entry nodes    : %zu (", postflop_nodes.size());
  for (size_t i = 0; i < postflop_nodes.size(); ++i) {
    std::printf("%s%s", i ? ", " : "", tree.nodes[static_cast<size_t>(postflop_nodes[i])].label.c_str());
  }
  std::printf(")\n");
  std::printf("River CFV-Net           : %s\n",
              (!cfvnet_path.empty() && std::filesystem::exists(cfvnet_path))
                  ? cfvnet_path.c_str()
                  : "exact zero-sum calibrated leaf (default)");
  int dev_cnt = 1;
  cudaGetDeviceCount(&dev_cnt);
  if (num_gpus <= 0 || num_gpus > dev_cnt) num_gpus = std::max(1, dev_cnt);

  std::printf("Config                  : depth=%d, gpus=%d/%d, outer=%d, inner=%d, raises=(%d,%d,%d), max_riv=%d, rake=%.1f%%/%.1fbb, flop_ckpt=%s, init=%.0f ms\n",
              postflop_depth, num_gpus, dev_cnt, outer_iters, inner_iters, flop_raises, turn_raises, river_raises,
              max_total_rivers, 100.0 * rake_rate, rake_cap,
              use_ram_ckpt ? "ON (RAM)" : (use_flop_ckpt ? "ON (NVMe)" : "OFF (streaming)"), init_ms);

  // Print selected flop subset breakdown + exact rank marginal error vs true 22,100-flop distribution.
  double mono_w = 0.0, tt_w = 0.0, rb_w = 0.0;
  std::array<double, 13> rank_w{};
  rank_w.fill(0.0);
  for (const auto& wf : flops) {
    if (wf.suit_cat == 0) mono_w += wf.weight;
    else if (wf.suit_cat == 1) tt_w += wf.weight;
    else rb_w += wf.weight;
    for (int j = 0; j < 3; ++j) rank_w[static_cast<size_t>(card_rank(wf.board[j]))] += wf.weight;
  }
  double max_rank_err = 0.0;
  for (int r = 0; r < 13; ++r) {
    max_rank_err = std::max(max_rank_err, std::abs(rank_w[static_cast<size_t>(r)] - (3.0 / 13.0)));
  }
  std::printf("Flop texture weights    : Monotone %.2f%% | Two-Tone %.2f%% | Rainbow %.2f%% | Max rank err: %.4f%%\n",
              100.0 * mono_w, 100.0 * tt_w, 100.0 * rb_w, 100.0 * max_rank_err);
  std::printf("Sample selected flops   :");
  for (size_t i = 0; i < std::min<size_t>(flops.size(), 8); ++i) {
    std::printf(" %s(%.1f%%)", flop_to_str(flops[i].board).c_str(), 100.0 * flops[i].weight);
  }
  if (flops.size() > 8) std::printf(" ... (%zu total)", flops.size());
  std::printf("\n\n");

  const int C = kNumPlo4CanonicalHands;
  const int N_nodes = static_cast<int>(tree.nodes.size());
  const int E = tree.total_action_edges;

  std::vector<float> regrets(static_cast<size_t>(E) * C, 0.0f);
  std::vector<float> cum_strat(static_cast<size_t>(E) * C, 0.0f);
  std::vector<float> cur_strat(static_cast<size_t>(E) * C, 0.0f);

  int start_iter = 0;
  const std::string pf_ckpt_path = ckpt_dir + "/preflop_state.bin";
  if (resume && load_preflop_state(pf_ckpt_path, E, start_iter, regrets, cum_strat)) {
    std::printf("[RESUME] Loaded preflop state at outer iter %d from %s\n\n",
                start_iter, pf_ckpt_path.c_str());
  } else if (resume) {
    std::printf("[RESUME] No prior %s found; starting fresh at outer iter 0.\n\n",
                pf_ckpt_path.c_str());
  }

  // Constant all-ones vector so CudaPlo4Depth2FlopSolver keeps all 211,876 flop combos active
  // (ensuring invariant tensor shapes for NVMe checkpoint load/save across outer iterations).
  const std::vector<float> all_ones_flop(kNumPlo4FlopCombos, 1.0f);
  std::vector<std::vector<CudaPlo4Depth3FlopSolver::RamCheckpoint>> ram_ckpts;
  if (use_ram_ckpt && postflop_depth >= 3) {
    ram_ckpts.resize(postflop_nodes.size());
    for (auto& v : ram_ckpts) v.resize(flops.size());
  }

  // Exact combinatoric Horvitz-Thompson factors:
  //   - For 3-card flop conditioned on hero unblocked: C(48,4)/C(45,4) = C(48,3)/C(44,3) = 17296/13244.
  //   - For 5-card AllInShowdown board conditioned on hero unblocked: C(48,4)/C(43,4) = C(48,5)/C(44,5).
  constexpr double kFlopUnblockedScale = 17296.0 / 13244.0;
  constexpr double kRiverUnblockedScale =
      (48.0 * 47.0 * 46.0 * 45.0) / (43.0 * 42.0 * 41.0 * 40.0);

  // Working buffers for outer preflop traversal.
  std::vector<std::vector<float>> canon_reach_0(static_cast<size_t>(N_nodes), std::vector<float>(C, 0.0f));
  std::vector<std::vector<float>> canon_reach_1(static_cast<size_t>(N_nodes), std::vector<float>(C, 0.0f));
  std::vector<std::vector<float>> canon_cfv_0(static_cast<size_t>(N_nodes), std::vector<float>(C, 0.0f));
  std::vector<std::vector<float>> canon_cfv_1(static_cast<size_t>(N_nodes), std::vector<float>(C, 0.0f));

  std::vector<float> r270_0(kNumPlo4PreflopCombos);
  std::vector<float> r270_1(kNumPlo4PreflopCombos);
  std::vector<float> disj52_0(kNumPlo4PreflopCombos);
  std::vector<float> disj52_1(kNumPlo4PreflopCombos);

  size_t peak_vram = 0;

  for (int iter = start_iter + 1; iter <= outer_iters; ++iter) {
    auto t_pass0 = std::chrono::steady_clock::now();

    // 1. Regret matching on all canonical preflop action nodes.
    for (size_t aid = 0; aid < tree.action_nodes.size(); ++aid) {
      int32_t nid = tree.action_nodes[aid];
      int na = tree.nodes[static_cast<size_t>(nid)].num_actions;
      int off = tree.node_edge_offset[aid];
      float inv_a = 1.0f / static_cast<float>(na);
      for (int c = 0; c < C; ++c) {
        float sum = 0.0f;
        for (int a = 0; a < na; ++a) {
          float r = regrets[static_cast<size_t>(off + a) * C + c];
          if (r > 0.0f) sum += r;
        }
        if (sum > 1e-20f) {
          float inv = 1.0f / sum;
          for (int a = 0; a < na; ++a) {
            float r = regrets[static_cast<size_t>(off + a) * C + c];
            cur_strat[static_cast<size_t>(off + a) * C + c] = (r > 0.0f) ? (r * inv) : 0.0f;
          }
        } else {
          for (int a = 0; a < na; ++a) {
            cur_strat[static_cast<size_t>(off + a) * C + c] = inv_a;
          }
        }
      }
    }

    // 2. Forward canonical reach propagation from root.
    std::fill(canon_reach_0[0].begin(), canon_reach_0[0].end(), 1.0f);
    std::fill(canon_reach_1[0].begin(), canon_reach_1[0].end(), 1.0f);
    for (size_t aid = 0; aid < tree.action_nodes.size(); ++aid) {
      int32_t nid = tree.action_nodes[aid];
      const auto& node = tree.nodes[static_cast<size_t>(nid)];
      int off = tree.node_edge_offset[aid];
      for (int a = 0; a < node.num_actions; ++a) {
        int32_t child = tree.actions[static_cast<size_t>(node.action_offset + a)].child;
        const float* s_ptr = &cur_strat[static_cast<size_t>(off + a) * C];
        if (node.player == 0) {
          for (int c = 0; c < C; ++c) {
            canon_reach_0[static_cast<size_t>(child)][c] =
                canon_reach_0[static_cast<size_t>(nid)][c] * s_ptr[c];
            canon_reach_1[static_cast<size_t>(child)][c] =
                canon_reach_1[static_cast<size_t>(nid)][c];
          }
        } else {
          for (int c = 0; c < C; ++c) {
            canon_reach_0[static_cast<size_t>(child)][c] =
                canon_reach_0[static_cast<size_t>(nid)][c];
            canon_reach_1[static_cast<size_t>(child)][c] =
                canon_reach_1[static_cast<size_t>(nid)][c] * s_ptr[c];
          }
        }
      }
    }

    // 3. Evaluate all Fold terminals with exact 52-card inclusion-exclusion.
    for (int32_t fnid : tree.fold_nodes) {
      const auto& node = tree.nodes[static_cast<size_t>(fnid)];
      for (int h = 0; h < kNumPlo4PreflopCombos; ++h) {
        uint16_t c = iso.combo_to_canon[static_cast<size_t>(h)];
        r270_0[static_cast<size_t>(h)] = canon_reach_0[static_cast<size_t>(fnid)][c];
        r270_1[static_cast<size_t>(h)] = canon_reach_1[static_cast<size_t>(fnid)][c];
      }
      compute_disjoint_reach_ie<52>(r270_1, disj52_0);  // opp=1 for player 0
      compute_disjoint_reach_ie<52>(r270_0, disj52_1);  // opp=0 for player 1

      float pay0 = (node.player == 0) ? node.invested[1] : -node.invested[0];
      float pay1 = (node.player == 1) ? node.invested[0] : -node.invested[1];

      std::vector<double> acc0(C, 0.0), acc1(C, 0.0);
      for (int h = 0; h < kNumPlo4PreflopCombos; ++h) {
        uint16_t c = iso.combo_to_canon[static_cast<size_t>(h)];
        acc0[c] += static_cast<double>(disj52_0[static_cast<size_t>(h)]) * pay0;
        acc1[c] += static_cast<double>(disj52_1[static_cast<size_t>(h)]) * pay1;
      }
      for (int c = 0; c < C; ++c) {
        double inv_m = 1.0 / static_cast<double>(iso.canon_mult[static_cast<size_t>(c)]);
        canon_cfv_0[static_cast<size_t>(fnid)][c] = static_cast<float>(acc0[c] * inv_m);
        canon_cfv_1[static_cast<size_t>(fnid)][c] = static_cast<float>(acc1[c] * inv_m);
      }
    }

    // 4. Evaluate AllInShowdown terminals over stratified 5-card runouts.
    for (int32_t snid : tree.showdown_nodes) {
      const auto& node = tree.nodes[static_cast<size_t>(snid)];
      if (node.type != PreflopNodeType::AllInShowdown) continue;

      for (int h = 0; h < kNumPlo4PreflopCombos; ++h) {
        uint16_t c = iso.combo_to_canon[static_cast<size_t>(h)];
        r270_0[static_cast<size_t>(h)] = canon_reach_0[static_cast<size_t>(snid)][c];
        r270_1[static_cast<size_t>(h)] = canon_reach_1[static_cast<size_t>(snid)][c];
      }
      float rake = std::min(pf_cfg.rake_cap, node.pot * pf_cfg.rake_rate);
      float half_net = 0.5f * (node.pot - rake);
      float base0 = half_net - node.invested[0];
      float base1 = half_net - node.invested[1];

      std::vector<double> acc0(C, 0.0), acc1(C, 0.0), w_unb(C, 0.0);
      std::vector<float> riv_r0, riv_r1, wl0, disj0, wl1, disj1;
      for (const auto& abd : allin_boards) {
        int nr = abd.hands.num_combos;
        riv_r0.resize(static_cast<size_t>(nr));
        riv_r1.resize(static_cast<size_t>(nr));
        wl0.resize(static_cast<size_t>(nr));
        disj0.resize(static_cast<size_t>(nr));
        wl1.resize(static_cast<size_t>(nr));
        disj1.resize(static_cast<size_t>(nr));
        for (int s = 0; s < nr; ++s) {
          int32_t pf = abd.sorted_to_pf[static_cast<size_t>(s)];
          riv_r0[static_cast<size_t>(s)] = r270_0[static_cast<size_t>(pf)];
          riv_r1[static_cast<size_t>(s)] = r270_1[static_cast<size_t>(pf)];
        }
        showdown_cpu(abd.hands, riv_r1, wl0, disj0);
        showdown_cpu(abd.hands, riv_r0, wl1, disj1);
        for (int s = 0; s < nr; ++s) {
          uint16_t c = iso.combo_to_canon[static_cast<size_t>(abd.sorted_to_pf[static_cast<size_t>(s)])];
          acc0[c] += static_cast<double>(base0 * disj0[static_cast<size_t>(s)] +
                                         half_net * wl0[static_cast<size_t>(s)]);
          acc1[c] += static_cast<double>(base1 * disj1[static_cast<size_t>(s)] +
                                         half_net * wl1[static_cast<size_t>(s)]);
          w_unb[c] += 1.0;
        }
      }
      for (int c = 0; c < C; ++c) {
        if (w_unb[c] > 0.0) {
          double sc = kRiverUnblockedScale / w_unb[c];
          canon_cfv_0[static_cast<size_t>(snid)][c] = static_cast<float>(acc0[c] * sc);
          canon_cfv_1[static_cast<size_t>(snid)][c] = static_cast<float>(acc1[c] * sc);
        } else {
          canon_cfv_0[static_cast<size_t>(snid)][c] = 0.0f;
          canon_cfv_1[static_cast<size_t>(snid)][c] = 0.0f;
        }
      }
    }

    // 5. Evaluate every PostflopEntry node across all stratified canonical flops using
    //    CudaPlo4Depth2FlopSolver (Real Flop + 49-Turn GPU Betting Tree + River CFV-Net)
    //    with NVMe disk checkpointing & resume!
    double postflop_gpu_ms = 0.0;
    double postflop_io_ms = 0.0;
    size_t ckpt_total_bytes = 0;

    for (size_t pni = 0; pni < postflop_nodes.size(); ++pni) {
      int32_t snid = postflop_nodes[pni];
      const auto& node = tree.nodes[static_cast<size_t>(snid)];
      for (int h = 0; h < kNumPlo4PreflopCombos; ++h) {
        uint16_t c = iso.combo_to_canon[static_cast<size_t>(h)];
        r270_0[static_cast<size_t>(h)] = canon_reach_0[static_cast<size_t>(snid)][c];  // BTN = IP
        r270_1[static_cast<size_t>(h)] = canon_reach_1[static_cast<size_t>(snid)][c];  // BB  = OOP
      }

      BetTreeConfig flop_cfg;
      flop_cfg.initial_pot = node.pot;
      flop_cfg.effective_stack = std::max(0.0f, pf_cfg.effective_stack - node.invested[0]);
      const bool is_srp = (node.pot <= 10.0f);
      flop_cfg.oop_bet_sizes = is_srp ? std::vector<float>{} : std::vector<float>{0.50f};
      flop_cfg.ip_bet_sizes = is_srp ? std::vector<float>{0.66f} : std::vector<float>{0.50f};
      flop_cfg.oop_raise_sizes = (flop_raises > 0) ? std::vector<float>{1.00f} : std::vector<float>{};
      flop_cfg.ip_raise_sizes = (flop_raises > 0) ? std::vector<float>{1.00f} : std::vector<float>{};
      flop_cfg.max_raises = (flop_raises > 0) ? std::max(2, flop_raises) : 0;
      flop_cfg.add_allin = false;
      flop_cfg.rake_rate = pf_cfg.rake_rate;
      flop_cfg.rake_cap = pf_cfg.rake_cap;

      BetTreeConfig turn_cfg = flop_cfg;
      turn_cfg.oop_bet_sizes = is_srp ? std::vector<float>{1.00f} : std::vector<float>{0.75f};
      turn_cfg.ip_bet_sizes = is_srp ? std::vector<float>{1.00f} : std::vector<float>{0.75f};
      turn_cfg.oop_raise_sizes = (turn_raises > 0) ? std::vector<float>{1.00f} : std::vector<float>{};
      turn_cfg.ip_raise_sizes = (turn_raises > 0) ? std::vector<float>{1.00f} : std::vector<float>{};
      turn_cfg.max_raises = (turn_raises > 0) ? std::max(2, turn_raises) : 0;
      turn_cfg.add_allin = false;

      BetTreeConfig river_cfg = turn_cfg;
      river_cfg.oop_bet_sizes = is_srp ? std::vector<float>{1.00f} : std::vector<float>{0.75f};
      river_cfg.ip_bet_sizes = is_srp ? std::vector<float>{1.00f} : std::vector<float>{0.75f};
      river_cfg.oop_raise_sizes = (river_raises > 0) ? std::vector<float>{1.00f} : std::vector<float>{};
      river_cfg.ip_raise_sizes = (river_raises > 0) ? std::vector<float>{1.00f} : std::vector<float>{};
      river_cfg.max_raises = (river_raises > 0) ? std::max(2, river_raises) : 0;

      std::vector<double> acc_btn(C, 0.0), acc_bb(C, 0.0), w_unb(C, 0.0);
      std::atomic<size_t> next_flop{0};
      std::mutex red_mtx;
      std::exception_ptr worker_exc = nullptr;

      auto run_gpu_worker = [&](int gpu_id) {
        try {
          if (cudaSetDevice(gpu_id) != cudaSuccess) {
            throw std::runtime_error("cudaSetDevice failed for GPU " + std::to_string(gpu_id));
          }
          std::vector<float> loc_oop_flop(kNumPlo4FlopCombos);
          std::vector<float> loc_ip_flop(kNumPlo4FlopCombos);
          std::vector<float> loc_disj_oop(kNumPlo4FlopCombos);
          std::vector<float> loc_disj_ip(kNumPlo4FlopCombos);
          std::vector<float> loc_cfv_oop(kNumPlo4FlopCombos);
          std::vector<float> loc_cfv_ip(kNumPlo4FlopCombos);
          std::vector<double> loc_acc_btn(C, 0.0), loc_acc_bb(C, 0.0), loc_w_unb(C, 0.0);
          size_t loc_peak_vram = 0;
          double loc_gpu_ms = 0.0;
          double loc_io_ms = 0.0;
          size_t loc_ckpt_bytes = 0;

          while (true) {
            size_t fi = next_flop.fetch_add(1);
            if (fi >= flops.size()) break;
            const auto& wf = flops[fi];
            const auto& f2p = flop_to_pf[fi];

            for (int fidx = 0; fidx < kNumPlo4FlopCombos; ++fidx) {
              int32_t pf = f2p[static_cast<size_t>(fidx)];
              loc_oop_flop[static_cast<size_t>(fidx)] = r270_1[static_cast<size_t>(pf)];
              loc_ip_flop[static_cast<size_t>(fidx)] = r270_0[static_cast<size_t>(pf)];
            }

            auto tg0 = std::chrono::steady_clock::now();
            if (postflop_depth >= 3) {
              CudaPlo4Depth3FlopSolver d3(flop_cfg, turn_cfg, river_cfg, wf.board, all_ones_flop,
                                          all_ones_flop, max_total_rivers);
              loc_peak_vram = std::max(loc_peak_vram, d3.vram_bytes());
              if (use_ram_ckpt && !ram_ckpts[pni][fi].f_reg.empty()) {
                auto tio0 = std::chrono::steady_clock::now();
                d3.load_ram_checkpoint(ram_ckpts[pni][fi]);
                loc_io_ms += std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - tio0)
                                 .count();
              }
              d3.set_root_ranges(loc_oop_flop, loc_ip_flop);
              const int burn_it = std::max(1, inner_iters / 2);
              const int rem_it = std::max(1, inner_iters - burn_it);
              d3.step(burn_it);
              d3.reset_root_cfv_avg();
              const int chunks = std::min(3, rem_it);
              const int chunk = std::max(1, rem_it / chunks);
              for (int k = 0; k < chunks; ++k) {
                int st = (k + 1 == chunks) ? (rem_it - k * chunk) : chunk;
                if (st > 0) d3.step(st);
                d3.eval_frozen_root_cfvs();
              }
              d3.get_last_root_cfvs(loc_cfv_oop, loc_cfv_ip);
              loc_gpu_ms += std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - tg0)
                                .count();
              if (use_ram_ckpt) {
                auto tio0 = std::chrono::steady_clock::now();
                d3.save_ram_checkpoint(ram_ckpts[pni][fi]);
                loc_io_ms += std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - tio0)
                                 .count();
                loc_ckpt_bytes += ram_ckpts[pni][fi].bytes();
              }
            } else {
              CudaPlo4Depth2FlopSolver d2(flop_cfg, turn_cfg, wf.board, all_ones_flop, all_ones_flop,
                                          cfv_weights);
              loc_peak_vram = std::max(loc_peak_vram, d2.vram_bytes());

              std::string ck_file = ckpt_dir + "/" + node.label + "_flop_" + std::to_string(fi) + ".d2ck";
              if (use_flop_ckpt && std::filesystem::exists(ck_file)) {
                auto tio0 = std::chrono::steady_clock::now();
                d2.load_checkpoint(ck_file);
                loc_io_ms += std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - tio0)
                                 .count();
              }

              d2.set_root_ranges(loc_oop_flop, loc_ip_flop);
              d2.step(inner_iters);
              d2.get_last_root_cfvs(loc_cfv_oop, loc_cfv_ip);
              loc_gpu_ms += std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - tg0)
                                .count();

              if (use_flop_ckpt) {
                auto tio0 = std::chrono::steady_clock::now();
                d2.save_checkpoint(ck_file, /*include_cum=*/false);
                loc_io_ms += std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - tio0)
                                 .count();
                if (std::filesystem::exists(ck_file)) {
                  loc_ckpt_bytes += std::filesystem::file_size(ck_file);
                }
              }
            }

            compute_disjoint_reach_ie<49>(loc_ip_flop, loc_disj_oop);
            compute_disjoint_reach_ie<49>(loc_oop_flop, loc_disj_ip);

            const double w = wf.weight;
            const float inv_btn = node.invested[0];
            const float inv_bb = node.invested[1];
            for (int fidx = 0; fidx < kNumPlo4FlopCombos; ++fidx) {
              uint16_t c = iso.combo_to_canon[static_cast<size_t>(f2p[static_cast<size_t>(fidx)])];
              double net_btn = static_cast<double>(loc_cfv_ip[static_cast<size_t>(fidx)]) -
                               static_cast<double>(inv_btn) * loc_disj_ip[static_cast<size_t>(fidx)];
              double net_bb = static_cast<double>(loc_cfv_oop[static_cast<size_t>(fidx)]) -
                              static_cast<double>(inv_bb) * loc_disj_oop[static_cast<size_t>(fidx)];
              loc_acc_btn[c] += w * net_btn;
              loc_acc_bb[c] += w * net_bb;
              loc_w_unb[c] += w;
            }
          }

          std::lock_guard<std::mutex> lk(red_mtx);
          for (int c = 0; c < C; ++c) {
            acc_btn[c] += loc_acc_btn[c];
            acc_bb[c] += loc_acc_bb[c];
            w_unb[c] += loc_w_unb[c];
          }
          peak_vram = std::max(peak_vram, loc_peak_vram);
          postflop_gpu_ms += loc_gpu_ms;
          postflop_io_ms += loc_io_ms;
          ckpt_total_bytes += loc_ckpt_bytes;
        } catch (...) {
          std::lock_guard<std::mutex> lk(red_mtx);
          if (!worker_exc) worker_exc = std::current_exception();
        }
      };

      if (num_gpus == 1) {
        run_gpu_worker(0);
      } else {
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(num_gpus));
        for (int g = 0; g < num_gpus; ++g) workers.emplace_back(run_gpu_worker, g);
        for (auto& th : workers) th.join();
      }
      if (worker_exc) std::rethrow_exception(worker_exc);

      for (int c = 0; c < C; ++c) {
        if (w_unb[c] > 0.0) {
          double sc = kFlopUnblockedScale / w_unb[c];
          canon_cfv_0[static_cast<size_t>(snid)][c] = static_cast<float>(acc_btn[c] * sc);
          canon_cfv_1[static_cast<size_t>(snid)][c] = static_cast<float>(acc_bb[c] * sc);
        } else {
          canon_cfv_0[static_cast<size_t>(snid)][c] = 0.0f;
          canon_cfv_1[static_cast<size_t>(snid)][c] = 0.0f;
        }
      }
    }

    // 6. Backward pass + DCFR regret & cumulative strategy updates for both players.
    const float t_f = static_cast<float>(iter);
    const float ta = std::pow(t_f, 1.5f);
    const float pos_disc = ta / (ta + 1.0f);
    const float neg_disc = 0.0f;
    const float strat_w = std::pow(t_f / (t_f + 1.0f), 2.0f) * t_f;

    for (int aid = static_cast<int>(tree.action_nodes.size()) - 1; aid >= 0; --aid) {
      int32_t nid = tree.action_nodes[static_cast<size_t>(aid)];
      const auto& node = tree.nodes[static_cast<size_t>(nid)];
      int off = tree.node_edge_offset[static_cast<size_t>(aid)];

      for (int c = 0; c < C; ++c) {
        if (node.player == 0) {
          float nv0 = 0.0f;
          float sum1 = 0.0f;
          for (int a = 0; a < node.num_actions; ++a) {
            int32_t ch = tree.actions[static_cast<size_t>(node.action_offset + a)].child;
            float p = cur_strat[static_cast<size_t>(off + a) * C + c];
            nv0 += p * canon_cfv_0[static_cast<size_t>(ch)][c];
            sum1 += canon_cfv_1[static_cast<size_t>(ch)][c];
          }
          canon_cfv_0[static_cast<size_t>(nid)][c] = nv0;
          canon_cfv_1[static_cast<size_t>(nid)][c] = sum1;

          for (int a = 0; a < node.num_actions; ++a) {
            int32_t ch = tree.actions[static_cast<size_t>(node.action_offset + a)].child;
            size_t idx = static_cast<size_t>(off + a) * C + c;
            float inst_r = canon_cfv_0[static_cast<size_t>(ch)][c] - nv0;
            float old_r = regrets[idx];
            regrets[idx] = old_r * ((old_r >= 0.0f) ? pos_disc : neg_disc) + inst_r;
            cum_strat[idx] += strat_w * cur_strat[idx];
          }
        } else {
          float sum0 = 0.0f;
          float nv1 = 0.0f;
          for (int a = 0; a < node.num_actions; ++a) {
            int32_t ch = tree.actions[static_cast<size_t>(node.action_offset + a)].child;
            float p = cur_strat[static_cast<size_t>(off + a) * C + c];
            sum0 += canon_cfv_0[static_cast<size_t>(ch)][c];
            nv1 += p * canon_cfv_1[static_cast<size_t>(ch)][c];
          }
          canon_cfv_0[static_cast<size_t>(nid)][c] = sum0;
          canon_cfv_1[static_cast<size_t>(nid)][c] = nv1;

          for (int a = 0; a < node.num_actions; ++a) {
            int32_t ch = tree.actions[static_cast<size_t>(node.action_offset + a)].child;
            size_t idx = static_cast<size_t>(off + a) * C + c;
            float inst_r = canon_cfv_1[static_cast<size_t>(ch)][c] - nv1;
            float old_r = regrets[idx];
            regrets[idx] = old_r * ((old_r >= 0.0f) ? pos_disc : neg_disc) + inst_r;
            cum_strat[idx] += strat_w * cur_strat[idx];
          }
        }
      }
    }

    // 7. Save preflop checkpoint after every outer pass.
    save_preflop_state(pf_ckpt_path, iter, E, regrets, cum_strat);

    // Compute normalized average strategy & BTN/BB root EVs for logging.
    std::vector<float> avg(static_cast<size_t>(E) * C, 0.0f);
    for (size_t aid = 0; aid < tree.action_nodes.size(); ++aid) {
      int32_t nid = tree.action_nodes[aid];
      int na = tree.nodes[static_cast<size_t>(nid)].num_actions;
      int off = tree.node_edge_offset[aid];
      float inv_a = 1.0f / static_cast<float>(na);
      for (int c = 0; c < C; ++c) {
        float sum = 0.0f;
        for (int a = 0; a < na; ++a) sum += cum_strat[static_cast<size_t>(off + a) * C + c];
        if (sum > 1e-20f) {
          for (int a = 0; a < na; ++a)
            avg[static_cast<size_t>(off + a) * C + c] =
                cum_strat[static_cast<size_t>(off + a) * C + c] / sum;
        } else {
          for (int a = 0; a < na; ++a) avg[static_cast<size_t>(off + a) * C + c] = inv_a;
        }
      }
    }

    // Root EV per deal = sum_c mult[c] * cfv_root[c] / (270725 * 194580).
    double ev0_sum = 0.0, ev1_sum = 0.0;
    for (int c = 0; c < C; ++c) {
      double m = iso.canon_mult[static_cast<size_t>(c)];
      ev0_sum += m * canon_cfv_0[0][c];
      ev1_sum += m * canon_cfv_1[0][c];
    }
    const double total_deals = 270725.0 * 194580.0;
    double btn_ev = ev0_sum / total_deals;
    double bb_ev = ev1_sum / total_deals;

    double pass_s = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - t_pass0)
                        .count();

    std::printf("[Outer %2d/%2d | %6.1fs | GPU %.1fs | IO %.1fs | VRAM %.2fGB | Ckpt %.1fGB] "
                "EV(BTN=%+.3fbb, BB=%+.3fbb) | BTN Root:",
                iter, outer_iters, pass_s, postflop_gpu_ms / 1000.0, postflop_io_ms / 1000.0,
                static_cast<double>(peak_vram) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(ckpt_total_bytes) / (1024.0 * 1024.0 * 1024.0),
                btn_ev, bb_ev);
    const auto& root = tree.nodes[0];
    for (int a = 0; a < root.num_actions; ++a) {
      double num = 0.0, den = 0.0;
      for (int c = 0; c < C; ++c) {
        double m = iso.canon_mult[static_cast<size_t>(c)];
        num += m * avg[static_cast<size_t>(a) * C + c];
        den += m;
      }
      const auto& act = tree.actions[static_cast<size_t>(root.action_offset + a)];
      std::printf("  %s %.1f%%", tree.action_label(act).c_str(), 100.0 * num / den);
    }
    std::printf("\n");
    if (iter % 5 == 0 && iter < outer_iters) {
      for (size_t aid = 1; aid < tree.action_nodes.size(); ++aid) {
        int32_t nid = tree.action_nodes[aid];
        const auto& node = tree.nodes[static_cast<size_t>(nid)];
        int off = tree.node_edge_offset[aid];
        std::printf("    %-14s (%s):", node.label.c_str(), node.player == 0 ? "BTN" : "BB ");
        for (int a = 0; a < node.num_actions; ++a) {
          double num = 0.0, den = 0.0;
          for (int c = 0; c < C; ++c) {
            double m = iso.canon_mult[static_cast<size_t>(c)];
            num += m * avg[static_cast<size_t>(off + a) * C + c];
            den += m;
          }
          const auto& act = tree.actions[static_cast<size_t>(node.action_offset + a)];
          std::printf("  %-13s %5.1f%%", tree.action_label(act).c_str(), 100.0 * num / den);
        }
        std::printf("\n");
      }
    }
    std::fflush(stdout);

    // Export updated 270k .plorng files on the final outer pass.
    if (iter == outer_iters) {
      std::printf("\n--- Final Coupled HU PLO4 100bb Preflop Frequencies ---\n");
      for (size_t aid = 0; aid < tree.action_nodes.size(); ++aid) {
        int32_t nid = tree.action_nodes[aid];
        const auto& node = tree.nodes[static_cast<size_t>(nid)];
        int off = tree.node_edge_offset[aid];
        std::printf("  %-14s (%s):", node.label.c_str(), node.player == 0 ? "BTN" : "BB ");
        for (int a = 0; a < node.num_actions; ++a) {
          double num = 0.0, den = 0.0;
          for (int c = 0; c < C; ++c) {
            double m = iso.canon_mult[static_cast<size_t>(c)];
            num += m * avg[static_cast<size_t>(off + a) * C + c];
            den += m;
          }
          const auto& act = tree.actions[static_cast<size_t>(node.action_offset + a)];
          std::printf("  %-13s %5.1f%%", tree.action_label(act).c_str(), 100.0 * num / den);
        }
        std::printf("\n");
      }

      // Compute average-strategy reaches at every PostflopEntry node & export .plorng!
      std::vector<std::vector<float>> avg_r0(static_cast<size_t>(N_nodes), std::vector<float>(C, 0.0f));
      std::vector<std::vector<float>> avg_r1(static_cast<size_t>(N_nodes), std::vector<float>(C, 0.0f));
      std::fill(avg_r0[0].begin(), avg_r0[0].end(), 1.0f);
      std::fill(avg_r1[0].begin(), avg_r1[0].end(), 1.0f);
      for (size_t aid = 0; aid < tree.action_nodes.size(); ++aid) {
        int32_t nid = tree.action_nodes[aid];
        const auto& node = tree.nodes[static_cast<size_t>(nid)];
        int off = tree.node_edge_offset[aid];
        for (int a = 0; a < node.num_actions; ++a) {
          int32_t ch = tree.actions[static_cast<size_t>(node.action_offset + a)].child;
          const float* s_ptr = &avg[static_cast<size_t>(off + a) * C];
          for (int c = 0; c < C; ++c) {
            avg_r0[static_cast<size_t>(ch)][c] =
                avg_r0[static_cast<size_t>(nid)][c] * ((node.player == 0) ? s_ptr[c] : 1.0f);
            avg_r1[static_cast<size_t>(ch)][c] =
                avg_r1[static_cast<size_t>(nid)][c] * ((node.player == 1) ? s_ptr[c] : 1.0f);
          }
        }
      }

      std::printf("\n--- Exporting Coupled Postflop Entry Ranges (%s) ---\n", out_dir.c_str());
      for (int32_t snid : postflop_nodes) {
        const auto& node = tree.nodes[static_cast<size_t>(snid)];
        std::vector<float> oop_bb(kNumPlo4PreflopCombos), ip_btn(kNumPlo4PreflopCombos);
        for (int h = 0; h < kNumPlo4PreflopCombos; ++h) {
          uint16_t c = iso.combo_to_canon[static_cast<size_t>(h)];
          oop_bb[static_cast<size_t>(h)] = avg_r1[static_cast<size_t>(snid)][c];
          ip_btn[static_cast<size_t>(h)] = avg_r0[static_cast<size_t>(snid)][c];
        }
        save_range_bin(out_dir + "/" + node.label + "_oop_bb.plorng", oop_bb);
        save_range_bin(out_dir + "/" + node.label + "_ip_btn.plorng", ip_btn);
        std::printf("  %-12s (Pot %4.1fbb): OOP(BB) = %5.1f%% | IP(BTN) = %5.1f%% -> saved .plorng\n",
                    node.label.c_str(), node.pot, range_pct(oop_bb), range_pct(ip_btn));
      }
    }
  }

  return 0;
}
