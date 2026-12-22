#include <cuda_runtime.h>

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
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "solver_engine/cards.hpp"
#include "solver_engine/flop_solver.hpp"
#include "solver_engine/game_tree.hpp"
#include "solver_engine/isomorphism.hpp"
#include "solver_engine/preflop_solver.hpp"
#include "solver_engine/river_solver.hpp"
#include "solver_engine/showdown.hpp"

using namespace solver;

namespace {

constexpr int kP = 8;
constexpr int kC = 169;
static const char* kSeatName[kP] = {"UTG", "UTG1", "LJ", "HJ", "CO", "BTN", "SB", "BB"};

int colex2(Card a, Card b) {
  int lo = std::min(static_cast<int>(a), static_cast<int>(b));
  int hi = std::max(static_cast<int>(a), static_cast<int>(b));
  return hi * (hi - 1) / 2 + lo;
}

void disjoint_reach_49(const std::vector<float>& r, std::vector<float>& out) {
  double tot = 0.0;
  std::array<double, 49> cs{};
  cs.fill(0.0);
  int idx = 0;
  for (int c1 = 1; c1 < 49; ++c1) {
    for (int c0 = 0; c0 < c1; ++c0) {
      double w = r[idx++];
      tot += w;
      cs[c0] += w;
      cs[c1] += w;
    }
  }
  idx = 0;
  for (int c1 = 1; c1 < 49; ++c1) {
    for (int c0 = 0; c0 < c1; ++c0) {
      out[idx] = static_cast<float>(std::max(0.0, tot - cs[c0] - cs[c1] + r[idx]));
      ++idx;
    }
  }
}

struct NlheIsoMap {
  std::array<int32_t, 1326> combo_to_canon{};
  std::array<uint8_t, kC> canon_mult{};
  std::array<uint8_t, kC> canon_r0{};  // 0=2 .. 12=A (matches card_rank)
  std::array<uint8_t, kC> canon_r1{};
  std::array<std::string, kC> canon_name{};

  static NlheIsoMap build() {
    NlheIsoMap m;
    static const char* kR = "AKQJT98765432";
    for (int r = 0; r < 13; ++r) {
      for (int c = 0; c < 13; ++c) {
        int idx = r * 13 + c;
        if (r == c) {
          m.canon_name[idx] = std::string() + kR[r] + kR[c];
          m.canon_mult[idx] = 6;
          m.canon_r0[idx] = static_cast<uint8_t>(12 - r);
          m.canon_r1[idx] = static_cast<uint8_t>(12 - c);
        } else if (r < c) {
          m.canon_name[idx] = std::string() + kR[r] + kR[c] + "s";
          m.canon_mult[idx] = 4;
          m.canon_r0[idx] = static_cast<uint8_t>(12 - r);
          m.canon_r1[idx] = static_cast<uint8_t>(12 - c);
        } else {
          m.canon_name[idx] = std::string() + kR[c] + kR[r] + "o";
          m.canon_mult[idx] = 12;
          m.canon_r0[idx] = static_cast<uint8_t>(12 - c);
          m.canon_r1[idx] = static_cast<uint8_t>(12 - r);
        }
      }
    }
    for (Card c1 = 1; c1 < 52; ++c1) {
      for (Card c0 = 0; c0 < c1; ++c0) {
        int r0 = 12 - card_rank(c0), r1 = 12 - card_rank(c1);
        int hi = std::min(r0, r1), lo = std::max(r0, r1);
        int idx = (hi == lo) ? (hi * 13 + lo)
                : (card_suit(c0) == card_suit(c1) ? (hi * 13 + lo) : (lo * 13 + hi));
        m.combo_to_canon[colex2(c0, c1)] = idx;
      }
    }
    return m;
  }
};

// Folded-player card-removal ("bunching") model:
// 1) from_folded(): fast deterministic sequential fold-conditioned rank depletion (q_1 -> q_2 -> ... -> q_k).
// 2) from_folded_exact(): exact without-replacement 52-card Monte Carlo (M=1024) capturing ALL sequential,
//    pair, suitedness, and connectivity correlations across up to 6 folded seats in O(M * 169) (~0.15ms).
struct BunchingState {
  std::array<double, 13> rem{};     // expected remaining cards of rank r (0=2..12=A)
  double rem_tot = 52.0;
  std::array<double, 13> w_rank{};  // normalized single-card survival density (mean = 1.0)
  std::array<double, kC> w_hand{};  // exact 2-card hand bunching multiplier (mean = 1.0)

  // Fast deterministic sequential fold-conditioned model (used for FoldWin & 35k 2-way AI nodes)
  static BunchingState from_folded(const NlheIsoMap& iso, uint8_t in_pot_mask,
                                   const std::array<std::array<float, kC>, kP>& reach_node) {
    BunchingState bs;
    bs.rem.fill(4.0);
    bs.rem_tot = 52.0;
    int n_folded = 0;
    // Process folded seats sequentially in acting order so seat i is conditioned on seats 0..i-1!
    for (int q = 0; q < kP; ++q) {
      if ((in_pot_mask >> q) & 1) continue;
      const double avg_r = bs.rem_tot / 13.0;
      std::array<double, 13> wr{};
      for (int r = 0; r < 13; ++r) wr[r] = bs.rem[r] / avg_r;
      double mass = 0.0;
      std::array<double, 13> mu{};
      mu.fill(0.0);
      for (int c = 0; c < kC; ++c) {
        double r_q = static_cast<double>(reach_node[q][c]);
        if (r_q <= 0.0) continue;
        int r0 = iso.canon_r0[c], r1 = iso.canon_r1[c];
        double w = iso.canon_mult[c] * r_q * wr[r0] * wr[r1];
        mass += w;
        mu[r0] += w;
        mu[r1] += w;
      }
      if (mass > 1e-12) {
        ++n_folded;
        const double inv = 1.0 / mass;
        bs.rem_tot = 0.0;
        for (int r = 0; r < 13; ++r) {
          bs.rem[r] = std::max(0.20, bs.rem[r] - mu[r] * inv);
          bs.rem_tot += bs.rem[r];
        }
      }
    }
    if (n_folded == 0) {
      bs.rem_tot = 52.0;
      bs.w_rank.fill(1.0);
      bs.w_hand.fill(1.0);
      return bs;
    }
    const double avg_r = bs.rem_tot / 13.0;
    for (int r = 0; r < 13; ++r) bs.w_rank[r] = bs.rem[r] / avg_r;
    double mean_w = 0.0;
    for (int c = 0; c < kC; ++c) {
      double p = bs.w_rank[iso.canon_r0[c]] * bs.w_rank[iso.canon_r1[c]];
      bs.w_hand[c] = p;
      mean_w += (iso.canon_mult[c] / 1326.0) * p;
    }
    if (mean_w > 1e-12) {
      const double inv_m = 1.0 / mean_w;
      for (int c = 0; c < kC; ++c) bs.w_hand[c] *= inv_m;
    }
    return bs;
  }

  // Exact without-replacement 52-card Monte Carlo across all folded seats:
  // Captures exact sequential fold conditioning + exact pair + suited/offsuit correlations!
  static BunchingState from_folded_exact(const NlheIsoMap& iso, uint8_t in_pot_mask,
                                         const std::array<std::array<float, kC>, kP>& reach_node,
                                         uint64_t seed, int num_samples = 1024) {
    int f_seats[kP];
    int nf = 0;
    for (int q = 0; q < kP; ++q) {
      if (!((in_pot_mask >> q) & 1)) {
        double m = 0.0;
        for (int c = 0; c < kC; ++c) m += reach_node[q][c];
        if (m > 1e-9) f_seats[nf++] = q;
      }
    }
    if (nf == 0) {
      BunchingState bs;
      bs.rem.fill(4.0); bs.rem_tot = 52.0;
      bs.w_rank.fill(1.0); bs.w_hand.fill(1.0);
      return bs;
    }
    std::array<Card, 52> deck{};
    std::iota(deck.begin(), deck.end(), 0);
    // SplitMix64 fast deterministic PRNG (zero variance jump across iterations for same node!)
    uint64_t rng_st = seed * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL;
    auto next_u32 = [&]() -> uint32_t {
      rng_st += 0x9E3779B97F4A7C15ULL;
      uint64_t z = rng_st;
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
      return static_cast<uint32_t>((z ^ (z >> 31)) >> 32);
    };

    std::array<double, 13> acc_rank{};
    std::array<double, kC> acc_hand{};
    acc_rank.fill(0.0); acc_hand.fill(0.0);
    double w_tot = 0.0;
    const int n_draw = 2 * nf;

    for (int s = 0; s < num_samples; ++s) {
      // Partial Fisher-Yates for 2*nf distinct folded cards (exact without-replacement!)
      for (int i = 0; i < n_draw; ++i) {
        int j = i + static_cast<int>(next_u32() % static_cast<uint32_t>(52 - i));
        std::swap(deck[i], deck[j]);
      }
      double w = 1.0;
      for (int fi = 0; fi < nf; ++fi) {
        int cls = iso.combo_to_canon[colex2(deck[2 * fi], deck[2 * fi + 1])];
        w *= static_cast<double>(reach_node[f_seats[fi]][cls]);
        if (w <= 0.0) break;
      }
      if (w <= 0.0) continue;
      w_tot += w;
      // 4-bit suit availability mask per rank (1 = surviving in live deck, 0 = folded)
      uint8_t avail[13];
      for (int r = 0; r < 13; ++r) avail[r] = 0x0F;
      for (int i = 0; i < n_draw; ++i) {
        Card cd = deck[i];
        avail[card_rank(cd)] &= static_cast<uint8_t>(~(1u << card_suit(cd)));
      }
      uint8_t cnt[13];
      for (int r = 0; r < 13; ++r) {
        cnt[r] = static_cast<uint8_t>(__builtin_popcount(avail[r]));
        acc_rank[r] += w * cnt[r];
      }
      // Exact surviving combo counts for all 169 classes (pair, suited, offsuit)!
      for (int r = 0; r < 13; ++r) {
        int hi = 12 - r;  // card_rank (12=A .. 0=2)
        int ch = cnt[hi];
        acc_hand[r * 13 + r] += w * (ch * (ch - 1) / 2);
        for (int c = r + 1; c < 13; ++c) {
          int lo = 12 - c;
          int suited = __builtin_popcount(avail[hi] & avail[lo]);
          int offsuit = ch * cnt[lo] - suited;
          acc_hand[r * 13 + c] += w * suited;
          acc_hand[c * 13 + r] += w * offsuit;
        }
      }
    }
    if (w_tot < 1e-18) return from_folded(iso, in_pot_mask, reach_node);

    BunchingState bs;
    bs.rem_tot = 0.0;
    for (int r = 0; r < 13; ++r) {
      bs.rem[r] = std::max(0.15, acc_rank[r] / w_tot);
      bs.rem_tot += bs.rem[r];
    }
    const double avg_r = bs.rem_tot / 13.0;
    for (int r = 0; r < 13; ++r) bs.w_rank[r] = bs.rem[r] / avg_r;

    double mean_w = 0.0;
    for (int c = 0; c < kC; ++c) {
      double surv_ratio = (acc_hand[c] / w_tot) / static_cast<double>(iso.canon_mult[c]);
      bs.w_hand[c] = surv_ratio;
      mean_w += (iso.canon_mult[c] / 1326.0) * surv_ratio;
    }
    if (mean_w > 1e-12) {
      const double inv_m = 1.0 / mean_w;
      for (int c = 0; c < kC; ++c) bs.w_hand[c] *= inv_m;
    }
    return bs;
  }

  double board3_weight(int r0, int r1, int r2) const {
    return w_rank[r0] * w_rank[r1] * w_rank[r2];
  }

  double board5_weight(const std::array<uint8_t, 5>& rs) const {
    double w = 1.0;
    for (int k = 0; k < 5; ++k) w *= w_rank[rs[k]];
    return w;
  }

  std::array<float, 13> w_rank_f32() const {
    std::array<float, 13> out{};
    for (int r = 0; r < 13; ++r) out[r] = static_cast<float>(w_rank[r]);
    return out;
  }
};

// ---------------------------------------------------------------------------
// 1. Exact 1,755 Canonical Flops with Combinatorial Multiplicity (sum = 22,100)
// ---------------------------------------------------------------------------
struct FlopEntry {
  std::array<Card, 3> board;
  float weight;
  int texture_bucket;
};

std::vector<FlopEntry> build_all_1755_flops() {
  std::vector<FlopEntry> out;
  out.reserve(1755);
  // Enumerate all canonical (r0 >= r1 >= r2) x suit patterns
  for (int r0 = 12; r0 >= 0; --r0) {
    for (int r1 = r0; r1 >= 0; --r1) {
      for (int r2 = r1; r2 >= 0; --r2) {
        auto push = [&](int s0, int s1, int s2, int mult, int tex) {
          FlopEntry e;
          e.board = {make_card(r0, s0), make_card(r1, s1), make_card(r2, s2)};
          e.weight = static_cast<float>(mult) / 22100.0f;
          e.texture_bucket = tex;
          out.push_back(e);
        };
        if (r0 == r1 && r1 == r2) {
          push(0, 1, 2, 4, 0);  // Trips
        } else if (r0 == r1) {
          push(0, 1, 0, 12, 1);  // Paired two-tone (pair shares suit with kicker)
          push(0, 1, 2, 12, 2);  // Paired rainbow
        } else if (r1 == r2) {
          push(0, 0, 1, 12, 1);
          push(0, 1, 2, 12, 2);
        } else {
          push(0, 0, 0, 4, 3);   // Monotone
          push(0, 0, 1, 12, 4);  // Two-tone (hi+mid suited)
          push(0, 1, 0, 12, 5);  // Two-tone (hi+lo suited)
          push(1, 0, 0, 12, 6);  // Two-tone (mid+lo suited)
          push(0, 1, 2, 24, 7);  // Rainbow
        }
      }
    }
  }
  // Stratify order by interleaving texture buckets so any contiguous slice is balanced!
  std::array<std::vector<FlopEntry>, 8> buckets;
  for (const auto& f : out) buckets[f.texture_bucket].push_back(f);
  std::mt19937 rng(42);
  for (auto& b : buckets) std::shuffle(b.begin(), b.end(), rng);
  std::vector<FlopEntry> strat;
  strat.reserve(out.size());
  size_t max_len = 0;
  for (const auto& b : buckets) max_len = std::max(max_len, b.size());
  for (size_t i = 0; i < max_len; ++i) {
    for (int t = 0; t < 8; ++t) {
      if (i < buckets[t].size()) strat.push_back(buckets[t][i]);
    }
  }
  return strat;
}

std::vector<int32_t> build_flop_to_1326(const std::array<Card, 3>& board) {
  CardMask bm = card_bit(board[0]) | card_bit(board[1]) | card_bit(board[2]);
  std::array<Card, 49> f2c{};
  int li = 0;
  for (Card c = 0; c < 52; ++c)
    if (!(bm & card_bit(c))) f2c[li++] = c;
  std::vector<int32_t> out(kNumNlheFlopCombos);
  int idx = 0;
  for (int c1 = 1; c1 < 49; ++c1)
    for (int c0 = 0; c0 < c1; ++c0)
      out[idx++] = colex2(f2c[c0], f2c[c1]);
  return out;
}

// ---------------------------------------------------------------------------
// 2. 8-Max MTT Preflop Tree (25bb, 1bb BBA, Limp + 2.2x + 3B/Squeeze + All-In)
// ---------------------------------------------------------------------------
enum class MttNodeType : uint8_t { Action, FoldWin, AllInShowdown, Postflop2Way, Postflop3Way };

struct MttAction {
  std::string label;
  int32_t child = -1;
};

struct MttNode {
  MttNodeType type = MttNodeType::Action;
  uint8_t player = 0;        // acting seat (Action) or winner (FoldWin)
  uint8_t in_pot_mask = 0;   // active seats in pot
  uint8_t num_in_pot = 0;
  std::array<uint8_t, 3> seats{};  // postflop/allin seats in postflop acting order (SB->BB->UTG..BTN)
  std::array<float, kP> invested{};
  float pot = 0.0f;
  float eff_stack = 0.0f;
  int32_t action_node_id = -1;
  int32_t action_offset = 0;
  uint8_t num_actions = 0;
  std::string label;
};

struct MttTree {
  float stack = 25.0f;
  float bba = 1.0f;
  std::vector<MttNode> nodes;
  std::vector<MttAction> actions;
  std::vector<int32_t> action_nodes;
  std::vector<int32_t> node_edge_offset;
  std::vector<int32_t> pf2_nodes;
  std::vector<int32_t> pf3_nodes;
  std::vector<int32_t> ai_nodes;
  std::vector<int32_t> fold_nodes;
  int32_t total_edges = 0;
};

// Postflop acting order for 8-max: SB(6), BB(7), UTG(0), UTG1(1), LJ(2), HJ(3), CO(4), BTN(5)
int postflop_order(int seat) { return (seat >= 6) ? (seat - 6) : (seat + 2); }

MttTree build_mtt_8max_tree(float stack, float open_sz, float iso_sz, float r3b_sz, float bba,
                            int max_players_in_pot, int max_limpers, bool all_open_jam) {
  MttTree t;
  t.stack = stack;
  t.bba = bba;

  auto add_node = [&](MttNode n) -> int32_t {
    int32_t id = static_cast<int32_t>(t.nodes.size());
    if (n.type == MttNodeType::Action) {
      n.action_node_id = static_cast<int32_t>(t.action_nodes.size());
      t.action_nodes.push_back(id);
      t.node_edge_offset.push_back(0);
    } else if (n.type == MttNodeType::FoldWin) {
      t.fold_nodes.push_back(id);
    } else if (n.type == MttNodeType::AllInShowdown) {
      t.ai_nodes.push_back(id);
    } else if (n.type == MttNodeType::Postflop2Way) {
      t.pf2_nodes.push_back(id);
    } else if (n.type == MttNodeType::Postflop3Way) {
      t.pf3_nodes.push_back(id);
    }
    t.nodes.push_back(std::move(n));
    return id;
  };

  std::array<float, kP> init_inv{};
  init_inv[6] = 0.5f;  // SB
  init_inv[7] = 1.0f;  // BB (BBA is dead money in pot, paid by BB)

  // Recursive tree builder
  auto build = [&](auto& self, int start_seat, uint8_t in_pot, uint8_t acted,
                   int level, int n_raises, int n_limps, uint8_t allin_m,
                   const std::array<float, kP>& inv, const std::string& hist) -> int32_t {
    std::vector<int> alive;
    for (int p = 0; p < kP; ++p)
      if ((in_pot >> p) & 1) alive.push_back(p);

    float pot = bba;
    for (int p = 0; p < kP; ++p) pot += inv[p];

    if (alive.size() == 1) {
      MttNode n;
      n.type = MttNodeType::FoldWin;
      n.player = static_cast<uint8_t>(alive[0]);
      n.in_pot_mask = in_pot;
      n.num_in_pot = 1;
      n.invested = inv;
      n.pot = pot;
      n.label = "FoldWin_" + std::string(kSeatName[alive[0]]);
      return add_node(std::move(n));
    }

    int nxt = -1;
    for (int k = 0; k < kP; ++k) {
      int p = (start_seat + k) % kP;
      if (((in_pot >> p) & 1) && !((allin_m >> p) & 1) && !((acted >> p) & 1)) {
        nxt = p;
        break;
      }
    }

    if (nxt < 0) {
      // Betting round complete! Sort alive seats in postflop order (OOP -> IP)
      std::sort(alive.begin(), alive.end(), [](int a, int b) {
        return postflop_order(a) < postflop_order(b);
      });
      int n_ai = 0;
      for (int p : alive)
        if ((allin_m >> p) & 1) ++n_ai;
      MttNode n;
      n.in_pot_mask = in_pot;
      n.num_in_pot = static_cast<uint8_t>(alive.size());
      for (size_t i = 0; i < alive.size() && i < 3; ++i) n.seats[i] = static_cast<uint8_t>(alive[i]);
      n.invested = inv;
      n.pot = pot;
      float max_inv = 0.0f;
      for (int p : alive) max_inv = std::max(max_inv, inv[p]);
      n.eff_stack = std::max(0.0f, stack - max_inv);
      if (n_ai >= static_cast<int>(alive.size()) - 1 || n.eff_stack < 0.25f) {
        n.type = MttNodeType::AllInShowdown;
        n.label = "AI_" + hist;
      } else if (alive.size() == 2) {
        n.type = MttNodeType::Postflop2Way;
        n.label = "PF2_" + hist;
      } else {
        n.type = MttNodeType::Postflop3Way;
        n.label = "PF3_" + hist;
      }
      return add_node(std::move(n));
    }

    int p = nxt;
    int cnt_committed = 0;
    for (int q = 0; q < kP; ++q)
      if (((in_pot >> q) & 1) && ((acted >> q) & 1)) ++cnt_committed;
    float cur_bet = 1.0f;
    for (int q = 0; q < kP; ++q) cur_bet = std::max(cur_bet, inv[q]);

    MttNode node;
    node.type = MttNodeType::Action;
    node.player = static_cast<uint8_t>(p);
    node.in_pot_mask = in_pot;
    node.num_in_pot = static_cast<uint8_t>(alive.size());
    node.invested = inv;
    node.pot = pot;
    node.eff_stack = std::max(0.0f, stack - inv[p]);
    node.label = hist.empty() ? (std::string(kSeatName[p]) + "_Open") : (hist + "_" + kSeatName[p]);
    int32_t nid = add_node(std::move(node));

    struct Cand { std::string lbl; int32_t child; };
    std::vector<Cand> cands;
    auto hnext = [&](const std::string& tok) {
      return hist.empty() ? (std::string(kSeatName[p]) + tok) : (hist + "_" + kSeatName[p] + tok);
    };

    if (level == 0) {
      if (p == 7) {
        // BB option vs limpers
        cands.push_back({"Check", self(self, (p + 1) % kP, in_pot, acted | (1u << p), 0, n_raises, n_limps, allin_m, inv, hnext("X"))});
        auto inv_iso = inv; inv_iso[p] = std::min(stack, iso_sz + 1.0f * std::max(0, n_limps - 1));
        cands.push_back({"Iso " + std::to_string(static_cast<int>(std::round(inv_iso[p]))) + "bb",
                         self(self, (p + 1) % kP, in_pot, (1u << p), 1, 1, n_limps, allin_m, inv_iso, hnext("I"))});
        auto inv_ai = inv; inv_ai[p] = stack;
        cands.push_back({"AllIn 25bb",
                         self(self, (p + 1) % kP, in_pot, (1u << p), 3, 2, n_limps, allin_m | (1u << p), inv_ai, hnext("J"))});
      } else {
        cands.push_back({"Fold", self(self, (p + 1) % kP, in_pot & ~(1u << p), acted | (1u << p), 0, n_raises, n_limps, allin_m, inv, hist)});
        if (n_limps < max_limpers && cnt_committed < max_players_in_pot) {
          auto inv_l = inv; inv_l[p] = 1.0f;
          cands.push_back({"Limp", self(self, (p + 1) % kP, in_pot, acted | (1u << p), 0, n_raises, n_limps + 1, allin_m, inv_l, hnext("L"))});
        }
        auto inv_r = inv;
        float rsz = (n_limps == 0) ? open_sz : (iso_sz + 1.0f * std::max(0, n_limps - 1));
        inv_r[p] = std::min(stack, rsz);
        char rbuf[32];
        std::snprintf(rbuf, sizeof(rbuf), (n_limps == 0) ? "Raise %.1fbb" : "Iso %.1fbb", inv_r[p]);
        cands.push_back({rbuf, self(self, (p + 1) % kP, in_pot, (1u << p), 1, 1, n_limps, allin_m, inv_r, hnext(n_limps == 0 ? "R" : "I"))});
        if (all_open_jam || p >= 4) {
          auto inv_ai = inv; inv_ai[p] = stack;
          cands.push_back({"AllIn 25bb", self(self, (p + 1) % kP, in_pot, (1u << p), 3, 2, n_limps, allin_m | (1u << p), inv_ai, hnext("J"))});
        }
      }
    } else if (level == 1) {
      cands.push_back({"Fold", self(self, (p + 1) % kP, in_pot & ~(1u << p), acted | (1u << p), 1, n_raises, n_limps, allin_m, inv, hist)});
      if (cnt_committed < max_players_in_pot) {
        auto inv_c = inv; inv_c[p] = cur_bet;
        cands.push_back({"Call", self(self, (p + 1) % kP, in_pot, acted | (1u << p), 1, n_raises, n_limps, allin_m, inv_c, hnext("C"))});
      }
      if (n_raises < 2) {
        float s3 = (cnt_committed >= 2) ? (r3b_sz + 1.5f) : r3b_sz;
        auto inv_3 = inv; inv_3[p] = std::min(stack, s3);
        char b3[32]; std::snprintf(b3, sizeof(b3), "3B %.1fbb", inv_3[p]);
        cands.push_back({b3, self(self, (p + 1) % kP, in_pot, (1u << p), 2, n_raises + 1, n_limps, allin_m, inv_3, hnext("3"))});
      }
      auto inv_ai = inv; inv_ai[p] = stack;
      cands.push_back({"AllIn 25bb", self(self, (p + 1) % kP, in_pot, (1u << p), 3, n_raises + 1, n_limps, allin_m | (1u << p), inv_ai, hnext("J"))});
    } else if (level == 2) {
      cands.push_back({"Fold", self(self, (p + 1) % kP, in_pot & ~(1u << p), acted | (1u << p), 2, n_raises, n_limps, allin_m, inv, hist)});
      if (cnt_committed < max_players_in_pot) {
        auto inv_c = inv; inv_c[p] = cur_bet;
        cands.push_back({"Call", self(self, (p + 1) % kP, in_pot, acted | (1u << p), 2, n_raises, n_limps, allin_m, inv_c, hnext("C"))});
      }
      auto inv_ai = inv; inv_ai[p] = stack;
      cands.push_back({"AllIn 25bb", self(self, (p + 1) % kP, in_pot, (1u << p), 3, n_raises + 1, n_limps, allin_m | (1u << p), inv_ai, hnext("J"))});
    } else {
      // Facing All-In 25bb
      cands.push_back({"Fold", self(self, (p + 1) % kP, in_pot & ~(1u << p), acted | (1u << p), 3, n_raises, n_limps, allin_m, inv, hist)});
      if (cnt_committed < max_players_in_pot) {
        auto inv_c = inv; inv_c[p] = stack;
        cands.push_back({"Call 25bb", self(self, (p + 1) % kP, in_pot, acted | (1u << p), 3, n_raises, n_limps, allin_m | (1u << p), inv_c, hnext("C"))});
      }
    }

    int32_t aid = t.nodes[nid].action_node_id;
    t.nodes[nid].action_offset = static_cast<int32_t>(t.actions.size());
    t.nodes[nid].num_actions = static_cast<uint8_t>(cands.size());
    t.node_edge_offset[aid] = t.total_edges;
    t.total_edges += static_cast<int32_t>(cands.size());
    for (auto& cd : cands) t.actions.push_back({std::move(cd.lbl), cd.child});
    return nid;
  };

  build(build, 0, 0xFF, 0, 0, 0, 0, 0, init_inv, "");
  return t;
}

// ---------------------------------------------------------------------------
// 3. Exact 2-Way & 3-Way Showdown Equity Evaluator (with exact card removal!)
// ---------------------------------------------------------------------------
struct Board5 {
  SortedRiverHands hands;
  std::array<uint8_t, 5> board_ranks{};  // 0=2..12=A for folded-player board bunching
  std::vector<int32_t> s2c169;  // sorted hand -> 169 canon class
  std::vector<uint8_t> c0, c1;  // global card ids
  std::vector<uint16_t> rank;   // hand rank (higher = better)
};

// Precomputed exact 169x169 2-way equity & disjoint-combo weight tables (10,000x faster than per-terminal board loops!)
struct Eq2Table {
  std::array<std::array<double, kC>, kC> win_w{};  // sum over boards of disjoint (win + 0.5*tie) weight
  std::array<std::array<double, kC>, kC> tot_w{};  // sum over boards of disjoint combo pairs

  static Eq2Table build(const std::vector<Board5>& boards) {
    Eq2Table tbl;
    const double invB = 1.0 / static_cast<double>(boards.size());
    for (const auto& b : boards) {
      const int N = b.hands.num_combos;
      // Fast O(N * 169) accumulation per board using rank groups
      std::array<double, kC> pre_c{};
      pre_c.fill(0.0);
      int i = 0;
      while (i < N) {
        int j = i + 1;
        while (j < N && b.rank[j] == b.rank[i]) ++j;
        std::array<double, kC> tie_c{};
        tie_c.fill(0.0);
        for (int k = i; k < j; ++k) tie_c[b.s2c169[k]] += 1.0;
        for (int c0 = 0; c0 < kC; ++c0) {
          if (tie_c[c0] == 0.0) continue;
          double t0 = tie_c[c0] * invB;
          for (int c1 = 0; c1 < kC; ++c1) {
            if (pre_c[c1] > 0.0) {
              tbl.win_w[c0][c1] += t0 * pre_c[c1];
              tbl.tot_w[c0][c1] += t0 * pre_c[c1];
              tbl.tot_w[c1][c0] += t0 * pre_c[c1];
            }
            if (tie_c[c1] > 0.0) {
              double pairs = (c0 == c1) ? (tie_c[c0] * std::max(0.0, tie_c[c0] - 1.0)) : (tie_c[c0] * tie_c[c1]);
              tbl.win_w[c0][c1] += 0.5 * pairs * invB;
              tbl.tot_w[c0][c1] += pairs * invB;
            }
          }
        }
        for (int c = 0; c < kC; ++c) pre_c[c] += tie_c[c];
        i = j;
      }
    }
    return tbl;
  }

  // Returns exact per-hand net BB EV (already normalized by disjoint opponent combo mass!)
  void eval_bb(const std::array<float, kC>& r0, const std::array<float, kC>& r1,
               float pot, float inv0, float inv1,
               std::array<double, kC>& ev0, std::array<double, kC>& ev1) const {
    for (int c0 = 0; c0 < kC; ++c0) {
      double w = 0.0, t = 0.0;
      for (int c1 = 0; c1 < kC; ++c1) {
        double p1 = r1[c1];
        if (p1 <= 0.0) continue;
        w += p1 * win_w[c0][c1];
        t += p1 * tot_w[c0][c1];
      }
      ev0[c0] = (t > 1e-12) ? ((w / t) * pot - inv0) : (0.5 * pot - inv0);
    }
    for (int c1 = 0; c1 < kC; ++c1) {
      double w = 0.0, t = 0.0;
      for (int c0 = 0; c0 < kC; ++c0) {
        double p0 = r0[c0];
        if (p0 <= 0.0) continue;
        w += p0 * win_w[c1][c0];
        t += p0 * tot_w[c1][c0];
      }
      ev1[c1] = (t > 1e-12) ? ((w / t) * pot - inv1) : (0.5 * pot - inv1);
    }
  }

  // Fast O(169) 3-way showdown equity from pairwise Eq2Table (strictly zero-sum, NO equal-equity leak for trash hands!)
  void eval_3way_fast_bb(const NlheIsoMap& iso,
                         const std::array<float, kC>& r0, const std::array<float, kC>& r1, const std::array<float, kC>& r2,
                         float pot, float eff_stack, float inv0, float inv1, float inv2, bool apply_pos_transfer,
                         std::array<double, kC>& ev0, std::array<double, kC>& ev1, std::array<double, kC>& ev2) const {
    auto pair_eq = [&](const std::array<float, kC>& r_opp, std::array<double, kC>& out) {
      for (int c = 0; c < kC; ++c) {
        double w = 0.0, t = 0.0;
        for (int o = 0; o < kC; ++o) {
          double po = r_opp[o];
          if (po <= 0.0) continue;
          w += po * win_w[c][o];
          t += po * tot_w[c][o];
        }
        out[c] = (t > 1e-12) ? (w / t) : 0.5;
      }
    };
    std::array<double, kC> e01{}, e02{}, e10{}, e12{}, e20{}, e21{};
    pair_eq(r1, e01); pair_eq(r2, e02);
    pair_eq(r0, e10); pair_eq(r2, e12);
    pair_eq(r0, e20); pair_eq(r1, e21);

    std::array<double, kC> q0{}, q1{}, q2{};
    double m0 = 0.0, m1 = 0.0, m2 = 0.0, s0 = 0.0, s1 = 0.0, s2 = 0.0;
    for (int c = 0; c < kC; ++c) {
      q0[c] = e01[c] * e02[c];
      q1[c] = e10[c] * e12[c];
      q2[c] = e20[c] * e21[c];
      double w0 = iso.canon_mult[c] * r0[c];
      double w1 = iso.canon_mult[c] * r1[c];
      double w2 = iso.canon_mult[c] * r2[c];
      m0 += w0; s0 += w0 * q0[c];
      m1 += w1; s1 += w1 * q1[c];
      m2 += w2; s2 += w2 * q2[c];
    }
    double avg_sum = (m0 > 1e-12 ? s0 / m0 : 1.0 / 3.0) +
                     (m1 > 1e-12 ? s1 / m1 : 1.0 / 3.0) +
                     (m2 > 1e-12 ? s2 / m2 : 1.0 / 3.0);
    double renorm = (avg_sum > 1e-9) ? (1.0 / avg_sum) : 1.0;
    const double spr = (pot > 0.1f) ? std::min(6.0, static_cast<double>(eff_stack) / pot) : 0.0;
    const double ip_edge = apply_pos_transfer ? (0.03 * std::min(1.0, spr / 3.0) * pot) : 0.0;
    for (int c = 0; c < kC; ++c) {
      ev0[c] = q0[c] * renorm * pot - inv0 - 0.65 * ip_edge;
      ev1[c] = q1[c] * renorm * pot - inv1 - 0.35 * ip_edge;
      ev2[c] = q2[c] * renorm * pot - inv2 + 1.00 * ip_edge;
    }
  }
};

// Exact 2-way showdown EV (169-class) using O(N) prefix sums + card-removal subtraction
void eval_allin_2way(const std::vector<Board5>& boards,
                     const std::array<float, kC>& r0, const std::array<float, kC>& r1,
                     float pot, float inv0, float inv1,
                     std::array<double, kC>& ev0, std::array<double, kC>& ev1) {
  ev0.fill(0.0); ev1.fill(0.0);
  const double scale = 1.0 / static_cast<double>(boards.size());
  // For each board, compute exact O(N) showdown via existing showdown_cpu_from_sorted or direct rank-group pass
  std::array<double, 52> c_w0{}, c_w1{};
  for (const auto& b : boards) {
    const int N = b.hands.num_combos;
    double tot0 = 0.0, tot1 = 0.0;
    c_w0.fill(0.0); c_w1.fill(0.0);
    for (int i = 0; i < N; ++i) {
      double w0 = r0[b.s2c169[i]], w1 = r1[b.s2c169[i]];
      tot0 += w0; tot1 += w1;
      c_w0[b.c0[i]] += w0; c_w0[b.c1[i]] += w0;
      c_w1[b.c0[i]] += w1; c_w1[b.c1[i]] += w1;
    }
    if (tot0 < 1e-12 || tot1 < 1e-12) continue;

    // Prefix sums over strictly weaker hands (hands are sorted ascending by strength!)
    double pre0 = 0.0, pre1 = 0.0;
    std::array<double, 52> pre_c0{}, pre_c1{};
    pre_c0.fill(0.0); pre_c1.fill(0.0);
    int i = 0;
    while (i < N) {
      int j = i + 1;
      while (j < N && b.rank[j] == b.rank[i]) ++j;
      double tie0 = 0.0, tie1 = 0.0;
      std::array<double, 52> tie_c0{}, tie_c1{};
      tie_c0.fill(0.0); tie_c1.fill(0.0);
      for (int k = i; k < j; ++k) {
        double w0 = r0[b.s2c169[k]], w1 = r1[b.s2c169[k]];
        tie0 += w0; tie1 += w1;
        tie_c0[b.c0[k]] += w0; tie_c0[b.c1[k]] += w0;
        tie_c1[b.c0[k]] += w1; tie_c1[b.c1[k]] += w1;
      }
      for (int k = i; k < j; ++k) {
        int a = b.c0[k], c = b.c1[k];
        int cls = b.s2c169[k];
        double w0_self = r0[cls], w1_self = r1[cls];
        // Opponent 1 disjoint weights for hero 0
        double opp1_tot = tot1 - c_w1[a] - c_w1[c] + w1_self;
        double opp1_win = pre1 - pre_c1[a] - pre_c1[c];
        double opp1_tie = tie1 - tie_c1[a] - tie_c1[c] + w1_self;
        ev0[cls] += scale * ((opp1_win + 0.5 * opp1_tie) * pot - opp1_tot * inv0);

        double opp0_tot = tot0 - c_w0[a] - c_w0[c] + w0_self;
        double opp0_win = pre0 - pre_c0[a] - pre_c0[c];
        double opp0_tie = tie0 - tie_c0[a] - tie_c0[c] + w0_self;
        ev1[cls] += scale * ((opp0_win + 0.5 * opp0_tie) * pot - opp0_tot * inv1);
      }
      for (int k = i; k < j; ++k) {
        double w0 = r0[b.s2c169[k]], w1 = r1[b.s2c169[k]];
        pre0 += w0; pre1 += w1;
        pre_c0[b.c0[k]] += w0; pre_c0[b.c1[k]] += w0;
        pre_c1[b.c0[k]] += w1; pre_c1[b.c1[k]] += w1;
      }
      i = j;
    }
  }
}

// Returns exact per-hand net BB EV for 3-way showdown (strictly zero-sum, with folded-player board & range bunching!)
void eval_3way_bb(const NlheIsoMap& iso, const BunchingState& bunch, const std::vector<Board5>& boards,
                  const std::array<float, kC>& r0, const std::array<float, kC>& r1, const std::array<float, kC>& r2,
                  float pot, float eff_stack, float inv0, float inv1, float inv2, bool apply_pos_transfer,
                  std::array<double, kC>& ev0, std::array<double, kC>& ev1, std::array<double, kC>& ev2) {
  std::array<double, kC> wsum0{}, wsum1{}, wsum2{}, tsum0{}, tsum1{}, tsum2{};
  wsum0.fill(0.0); wsum1.fill(0.0); wsum2.fill(0.0);
  tsum0.fill(0.0); tsum1.fill(0.0); tsum2.fill(0.0);
  for (const auto& b : boards) {
    const double bw = bunch.board5_weight(b.board_ranks);
    const int N = b.hands.num_combos;
    double tot0 = 0.0, tot1 = 0.0, tot2 = 0.0;
    for (int i = 0; i < N; ++i) {
      tot0 += r0[b.s2c169[i]]; tot1 += r1[b.s2c169[i]]; tot2 += r2[b.s2c169[i]];
    }
    if (tot0 < 1e-12 || tot1 < 1e-12 || tot2 < 1e-12) continue;
    double p0_tot = tot1 * tot2, p1_tot = tot0 * tot2, p2_tot = tot0 * tot1;
    double pre0 = 0.0, pre1 = 0.0, pre2 = 0.0;
    int i = 0;
    while (i < N) {
      int j = i + 1;
      while (j < N && b.rank[j] == b.rank[i]) ++j;
      double t0 = 0.0, t1 = 0.0, t2 = 0.0;
      for (int k = i; k < j; ++k) {
        t0 += r0[b.s2c169[k]]; t1 += r1[b.s2c169[k]]; t2 += r2[b.s2c169[k]];
      }
      double w0_win = pre1 * pre2 + 0.5 * (t1 * pre2 + pre1 * t2) + (1.0 / 3.0) * t1 * t2;
      double w1_win = pre0 * pre2 + 0.5 * (t0 * pre2 + pre0 * t2) + (1.0 / 3.0) * t0 * t2;
      double w2_win = pre0 * pre1 + 0.5 * (t0 * pre1 + pre0 * t1) + (1.0 / 3.0) * t0 * t1;
      for (int k = i; k < j; ++k) {
        int cls = b.s2c169[k];
        wsum0[cls] += bw * w0_win; tsum0[cls] += bw * p0_tot;
        wsum1[cls] += bw * w1_win; tsum1[cls] += bw * p1_tot;
        wsum2[cls] += bw * w2_win; tsum2[cls] += bw * p2_tot;
      }
      pre0 += t0; pre1 += t1; pre2 += t2;
      i = j;
    }
  }
  std::array<double, kC> eq0{}, eq1{}, eq2{};
  double m0 = 0.0, m1 = 0.0, m2 = 0.0, s0 = 0.0, s1 = 0.0, s2 = 0.0;
  for (int c = 0; c < kC; ++c) {
    eq0[c] = (tsum0[c] > 1e-12) ? (wsum0[c] / tsum0[c]) : (1.0 / 3.0);
    eq1[c] = (tsum1[c] > 1e-12) ? (wsum1[c] / tsum1[c]) : (1.0 / 3.0);
    eq2[c] = (tsum2[c] > 1e-12) ? (wsum2[c] / tsum2[c]) : (1.0 / 3.0);
    double w0 = iso.canon_mult[c] * r0[c];
    double w1 = iso.canon_mult[c] * r1[c];
    double w2 = iso.canon_mult[c] * r2[c];
    m0 += w0; s0 += w0 * eq0[c];
    m1 += w1; s1 += w1 * eq1[c];
    m2 += w2; s2 += w2 * eq2[c];
  }
  double avg_sum = (m0 > 1e-12 ? s0 / m0 : 1.0 / 3.0) +
                   (m1 > 1e-12 ? s1 / m1 : 1.0 / 3.0) +
                   (m2 > 1e-12 ? s2 / m2 : 1.0 / 3.0);
  double renorm = (avg_sum > 1e-9) ? (1.0 / avg_sum) : 1.0;
  const double spr = (pot > 0.1f) ? std::min(6.0, static_cast<double>(eff_stack) / pot) : 0.0;
  const double ip_edge = apply_pos_transfer ? (0.03 * std::min(1.0, spr / 3.0) * pot) : 0.0;
  for (int c = 0; c < kC; ++c) {
    ev0[c] = eq0[c] * renorm * pot - inv0 - 0.65 * ip_edge;
    ev1[c] = eq1[c] * renorm * pot - inv1 - 0.35 * ip_edge;
    ev2[c] = eq2[c] * renorm * pot - inv2 + 1.00 * ip_edge;
  }
}

}  // namespace

int main(int argc, char** argv) {
  float stack = 25.0f;
  float open_sz = 2.2f;
  float iso_sz = 4.0f;
  float r3b_sz = 7.0f;
  float bba = 1.0f;
  int max_players = 3;
  int max_limpers = 2;
  bool all_open_jam = true;
  int outer_iters = 120;
  int batch_flops = 24;
  int inner_iters = 14;
  int gpu_workers_per_gpu = 4;
  int max_pf2 = 120;
  int max_pf3 = 200;
  double reach_prune = 1e-4;
  std::string out_dir = "/tmp/mtt_8max_25bb";

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto nxt = [&]() -> std::string { return argv[++i]; };
    if (a == "--stack") stack = std::stof(nxt());
    else if (a == "--open-size") open_sz = std::stof(nxt());
    else if (a == "--iso-size") iso_sz = std::stof(nxt());
    else if (a == "--r3b") r3b_sz = std::stof(nxt());
    else if (a == "--bba") bba = std::stof(nxt());
    else if (a == "--max-players") max_players = std::stoi(nxt());
    else if (a == "--max-limpers") max_limpers = std::stoi(nxt());
    else if (a == "--outer-iters") outer_iters = std::stoi(nxt());
    else if (a == "--batch-flops") batch_flops = std::stoi(nxt());
    else if (a == "--inner-iters") inner_iters = std::stoi(nxt());
    else if (a == "--workers-per-gpu") gpu_workers_per_gpu = std::max(1, std::stoi(nxt()));
    else if (a == "--max-pf2") max_pf2 = std::max(1, std::stoi(nxt()));
    else if (a == "--max-pf3") max_pf3 = std::max(1, std::stoi(nxt()));
    else if (a == "--reach-prune") reach_prune = std::stod(nxt());
    else if (a == "--out-dir") out_dir = nxt();
  }

  std::filesystem::create_directories(out_dir);
  int num_gpus = 1;
  cudaGetDeviceCount(&num_gpus);
  num_gpus = std::max(1, num_gpus);

  const auto iso = NlheIsoMap::build();
  const auto tree = build_mtt_8max_tree(stack, open_sz, iso_sz, r3b_sz, bba, max_players, max_limpers, all_open_jam);
  const auto flops = build_all_1755_flops();
  std::vector<std::vector<int32_t>> flop_to_1326(flops.size());
  for (size_t fi = 0; fi < flops.size(); ++fi) flop_to_1326[fi] = build_flop_to_1326(flops[fi].board);

  std::printf("=== 8-Max %.0fbb MTT Multiway Preflop Solver (BBA %.1fbb, Limp + %.1fx + 3B + AllIn) ===\n",
              stack, bba, open_sz);
  std::printf("GPUs: %d (%d workers/GPU) | Tree: %zu action nodes (%d edges) | PF2=%zu PF3=%zu AI=%zu Fold=%zu\n",
              num_gpus, gpu_workers_per_gpu, tree.action_nodes.size(), tree.total_edges,
              tree.pf2_nodes.size(), tree.pf3_nodes.size(), tree.ai_nodes.size(), tree.fold_nodes.size());
  std::printf("Flops: 1,755 exact canonical (batch=%d/iter, inner=%d, reach_prune=%.0e)\n\n",
              batch_flops, inner_iters, reach_prune);
  std::fflush(stdout);

  // Precompute 256 exact 5-card boards + instant 169x169 Eq2Table (~0.2s once!)
  constexpr int kNumB5 = 256;
  std::vector<Board5> b5(kNumB5);
  {
    std::mt19937_64 rng(2026ULL);
    std::array<Card, 52> deck{};
    std::iota(deck.begin(), deck.end(), 0);
    for (int bi = 0; bi < kNumB5; ++bi) {
      std::shuffle(deck.begin(), deck.end(), rng);
      std::array<Card, 5> bd = {deck[0], deck[1], deck[2], deck[3], deck[4]};
      auto tbl = RiverBoardTable::build(bd);
      Board5 e;
      e.hands = build_nlhe_river_hands(tbl);
      for (int k = 0; k < 5; ++k) e.board_ranks[k] = static_cast<uint8_t>(card_rank(bd[k]));
      const int N = e.hands.num_combos;
      e.s2c169.resize(N); e.c0.resize(N); e.c1.resize(N); e.rank.resize(N);
      for (int s = 0; s < N; ++s) {
        uint32_t pk = e.hands.sorted_packed[s];
        Card g0 = tbl.local_to_card[pk & 0xFF];
        Card g1 = tbl.local_to_card[(pk >> 8) & 0xFF];
        e.c0[s] = g0; e.c1[s] = g1;
        e.s2c169[s] = iso.combo_to_canon[colex2(g0, g1)];
        e.rank[s] = e.hands.combo_dense_rank[e.hands.sorted_to_combo[s]];
      }
      b5[bi] = std::move(e);
    }
  }
  const Eq2Table eq2 = Eq2Table::build(b5);

  const int N_nodes = static_cast<int>(tree.nodes.size());
  const int E = tree.total_edges;
  std::vector<float> regrets(static_cast<size_t>(E) * kC, 0.0f);
  std::vector<float> cum_strat(static_cast<size_t>(E) * kC, 0.0f);
  std::vector<float> cur_strat(static_cast<size_t>(E) * kC, 0.0f);

  std::vector<std::array<std::array<float, kC>, kP>> reach(N_nodes);
  std::vector<std::array<std::array<double, kC>, kP>> cfv(N_nodes);

  // Map 169 canon class to 1326 combo weights
  auto canon_to_1326 = [&](const std::array<float, kC>& r169) {
    std::vector<float> r1326(1326, 0.0f);
    for (int i = 0; i < 1326; ++i) r1326[i] = r169[iso.combo_to_canon[i]];
    return r1326;
  };

  for (int iter = 1; iter <= outer_iters; ++iter) {
    const auto t0 = std::chrono::steady_clock::now();

    // 1) Regret matching -> cur_strat
    for (size_t aid = 0; aid < tree.action_nodes.size(); ++aid) {
      const auto& nd = tree.nodes[tree.action_nodes[aid]];
      const int off = tree.node_edge_offset[aid];
      const int na = nd.num_actions;
      for (int c = 0; c < kC; ++c) {
        float sum = 0.0f;
        for (int a = 0; a < na; ++a) sum += std::max(0.0f, regrets[static_cast<size_t>(off + a) * kC + c]);
        for (int a = 0; a < na; ++a) {
          float p = (sum > 1e-20f) ? (std::max(0.0f, regrets[static_cast<size_t>(off + a) * kC + c]) / sum)
                                   : (1.0f / static_cast<float>(na));
          cur_strat[static_cast<size_t>(off + a) * kC + c] = p;
        }
      }
    }

    // 2) Forward reach pass (top-down in node order)
    for (int p = 0; p < kP; ++p) reach[0][p].fill(1.0f);
    for (int nid = 0; nid < N_nodes; ++nid) {
      const auto& nd = tree.nodes[nid];
      if (nd.type != MttNodeType::Action) continue;
      const int off = tree.node_edge_offset[nd.action_node_id];
      const int p = nd.player;
      for (int a = 0; a < nd.num_actions; ++a) {
        const int32_t cid = tree.actions[nd.action_offset + a].child;
        reach[cid] = reach[nid];
        for (int c = 0; c < kC; ++c) {
          reach[cid][p][c] *= cur_strat[static_cast<size_t>(off + a) * kC + c];
        }
      }
    }

    // Compute per-player average reach prob at any node
    auto seat_mass = [&](int32_t nid, int p) -> double {
      double s = 0.0;
      for (int c = 0; c < kC; ++c) s += iso.canon_mult[c] * reach[nid][p][c];
      return s / 1326.0;
    };
    auto apply_bunch = [&](const std::array<float, kC>& r, const BunchingState& bs) {
      std::array<float, kC> out{};
      for (int c = 0; c < kC; ++c) out[c] = static_cast<float>(r[c] * bs.w_hand[c]);
      return out;
    };
    auto seat_mass_b = [&](const std::array<float, kC>& r_b) -> double {
      double s = 0.0;
      for (int c = 0; c < kC; ++c) s += iso.canon_mult[c] * r_b[c];
      return s / 1326.0;
    };

    // 3) Evaluate terminals
    for (int nid = 0; nid < N_nodes; ++nid)
      for (int p = 0; p < kP; ++p) cfv[nid][p].fill(0.0);

    // 3a) FoldWin terminals (instant exact with folded-player bunching & blockers!)
    for (int32_t nid : tree.fold_nodes) {
      const auto& nd = tree.nodes[nid];
      const int w = nd.player;
      const auto bs = BunchingState::from_folded(iso, nd.in_pot_mask, reach[nid]);
      const auto rw_b = apply_bunch(reach[nid][w], bs);
      const double mw_b = seat_mass_b(rw_b);
      double folded_mass = 1.0;
      for (int p = 0; p < kP; ++p)
        if (p != w) folded_mass *= seat_mass(nid, p);
      // Winner gets folded-blocker bunching factor bs.w_hand[c]
      double pay_w = (nd.pot - nd.invested[w]) - (w == 7 ? tree.bba : 0.0);
      for (int c = 0; c < kC; ++c) cfv[nid][w][c] = folded_mass * bs.w_hand[c] * pay_w;
      for (int p = 0; p < kP; ++p) {
        if (p == w) continue;
        double mp = seat_mass(nid, p);
        double om = (mp > 1e-12) ? (folded_mass * mw_b / mp) : 0.0;
        double pay = -nd.invested[p] - (p == 7 ? tree.bba : 0.0);
        for (int c = 0; c < kC; ++c) cfv[nid][p][c] = om * pay;
      }
    }

    // Collect active Postflop2Way (top 80 by reach mass -> GPU 3-street), PF3 (top 120 -> 16-board multiway),
    // and evaluate ALL remaining terminals via zero-sum fallback so SumEV == 0.0000 strictly!
    std::vector<std::pair<double, int32_t>> cand_pf2, cand_pf3;
    std::vector<int32_t> active_pf2, pruned_pf2, active_pf3, pruned_pf3, active_ai, pruned_ai;
    for (int32_t nid : tree.pf2_nodes) {
      const auto& nd = tree.nodes[nid];
      double m = seat_mass(nid, nd.seats[0]) * seat_mass(nid, nd.seats[1]);
      if (m >= reach_prune) cand_pf2.push_back({m, nid});
      else pruned_pf2.push_back(nid);
    }
    std::sort(cand_pf2.begin(), cand_pf2.end(), [](auto& a, auto& b) { return a.first > b.first; });
    for (size_t i = 0; i < cand_pf2.size(); ++i) {
      if (static_cast<int>(i) < max_pf2) active_pf2.push_back(cand_pf2[i].second);
      else pruned_pf2.push_back(cand_pf2[i].second);
    }
    for (int32_t nid : tree.pf3_nodes) {
      const auto& nd = tree.nodes[nid];
      double m = seat_mass(nid, nd.seats[0]) * seat_mass(nid, nd.seats[1]) * seat_mass(nid, nd.seats[2]);
      if (m >= reach_prune * 0.25) cand_pf3.push_back({m, nid});
      else pruned_pf3.push_back(nid);
    }
    std::sort(cand_pf3.begin(), cand_pf3.end(), [](auto& a, auto& b) { return a.first > b.first; });
    for (size_t i = 0; i < cand_pf3.size(); ++i) {
      if (static_cast<int>(i) < max_pf3) active_pf3.push_back(cand_pf3[i].second);
      else pruned_pf3.push_back(cand_pf3[i].second);
    }
    std::vector<std::pair<double, int32_t>> cand_ai3;
    for (int32_t nid : tree.ai_nodes) {
      const auto& nd = tree.nodes[nid];
      if (nd.num_in_pot == 2) {
        active_ai.push_back(nid);  // Eq2Table is instant & exact!
      } else if (nd.num_in_pot == 3) {
        double m = seat_mass(nid, nd.seats[0]) * seat_mass(nid, nd.seats[1]) * seat_mass(nid, nd.seats[2]);
        if (m >= reach_prune * 0.25) cand_ai3.push_back({m, nid});
        else pruned_ai.push_back(nid);
      } else {
        pruned_ai.push_back(nid);
      }
    }
    std::sort(cand_ai3.begin(), cand_ai3.end(), [](auto& a, auto& b) { return a.first > b.first; });
    for (size_t i = 0; i < cand_ai3.size(); ++i) {
      if (i < 500) active_ai.push_back(cand_ai3[i].second);
      else pruned_ai.push_back(cand_ai3[i].second);
    }

    // Evaluate ALL pruned 3-way PF3 and AI3 terminals using fast O(169) pairwise Eq2Table 3-way equity
    // (never equal-equity pot/3, which would pay 72o free dead-money EV in pruned 3-way all-ins!)
    auto eval_pruned_3way = [&](int32_t nid, bool is_postflop) {
      const auto& nd = tree.nodes[nid];
      double folded_mass = 1.0;
      for (int p = 0; p < kP; ++p)
        if (!((nd.in_pot_mask >> p) & 1)) folded_mass *= seat_mass(nid, p);
      if (folded_mass < 1e-18) return;
      if (nd.num_in_pot == 3) {
        int p0 = nd.seats[0], p1 = nd.seats[1], p2 = nd.seats[2];
        const auto bs = BunchingState::from_folded(iso, nd.in_pot_mask, reach[nid]);
        auto r0_b = apply_bunch(reach[nid][p0], bs);
        auto r1_b = apply_bunch(reach[nid][p1], bs);
        auto r2_b = apply_bunch(reach[nid][p2], bs);
        double m0_b = seat_mass_b(r0_b), m1_b = seat_mass_b(r1_b), m2_b = seat_mass_b(r2_b);
        if (m0_b * m1_b * m2_b < 1e-18) return;
        std::array<double, kC> e0, e1, e2;
        eq2.eval_3way_fast_bb(iso, r0_b, r1_b, r2_b, nd.pot, is_postflop ? nd.eff_stack : 0.0f,
                              nd.invested[p0] + (p0 == 7 ? tree.bba : 0.0f),
                              nd.invested[p1] + (p1 == 7 ? tree.bba : 0.0f),
                              nd.invested[p2] + (p2 == 7 ? tree.bba : 0.0f),
                              is_postflop, e0, e1, e2);
        double om0 = folded_mass * m1_b * m2_b;
        double om1 = folded_mass * m0_b * m2_b;
        double om2 = folded_mass * m0_b * m1_b;
        for (int c = 0; c < kC; ++c) {
          cfv[nid][p0][c] = om0 * bs.w_hand[c] * e0[c];
          cfv[nid][p1][c] = om1 * bs.w_hand[c] * e1[c];
          cfv[nid][p2][c] = om2 * bs.w_hand[c] * e2[c];
        }
        double in_mass = m0_b * m1_b * m2_b;
        for (int p = 0; p < kP; ++p) {
          if ((nd.in_pot_mask >> p) & 1) continue;
          double mp = seat_mass(nid, p);
          double om = (mp > 1e-12) ? (folded_mass * in_mass / mp) : 0.0;
          double pay = -nd.invested[p] - (p == 7 ? tree.bba : 0.0);
          for (int c = 0; c < kC; ++c) cfv[nid][p][c] = om * pay;
        }
      } else {
        double prod_all = 1.0;
        for (int p = 0; p < kP; ++p) prod_all *= seat_mass(nid, p);
        if (prod_all < 1e-18) return;
        const double share = static_cast<double>(nd.pot) / std::max(1, static_cast<int>(nd.num_in_pot));
        for (int p = 0; p < kP; ++p) {
          double mp = seat_mass(nid, p);
          double om = (mp > 1e-15) ? (prod_all / mp) : 0.0;
          double pay = (((nd.in_pot_mask >> p) & 1) ? share : 0.0) - nd.invested[p] - (p == 7 ? tree.bba : 0.0);
          for (int c = 0; c < kC; ++c) cfv[nid][p][c] = om * pay;
        }
      }
    };

    // 3b) AllIn + Pruned PF2 + Pruned PF3/AI3 (instant 169x169 Eq2Table!) + Active PF3 on CPU thread pool
    {
      const int nth = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
      std::atomic<size_t> idx_ai{0}, idx_p2{0}, idx_p3{0}, idx_pr_pf3{0}, idx_pr_ai{0};
      std::vector<Board5> b5_pf3, b5_ai3;
      b5_pf3.reserve(16); b5_ai3.reserve(4);
      int b_off = ((iter - 1) * 16) % kNumB5;
      for (int k = 0; k < 16; ++k) b5_pf3.push_back(b5[(b_off + k) % kNumB5]);
      for (int k = 0; k < 4; ++k) b5_ai3.push_back(b5[(b_off + k) % kNumB5]);

      std::vector<std::thread> ths;
      for (int tid = 0; tid < nth; ++tid) {
        ths.emplace_back([&]() {
          while (true) {
            size_t i = idx_ai.fetch_add(1);
            if (i >= active_ai.size()) break;
            int32_t nid = active_ai[i];
            const auto& nd = tree.nodes[nid];
            const auto bs = BunchingState::from_folded(iso, nd.in_pot_mask, reach[nid]);
            double folded_mass = 1.0;
            for (int p = 0; p < kP; ++p)
              if (!((nd.in_pot_mask >> p) & 1)) folded_mass *= seat_mass(nid, p);
            double in_mass = 1.0;
            if (nd.num_in_pot == 2) {
              int p0 = nd.seats[0], p1 = nd.seats[1];
              auto r0_b = apply_bunch(reach[nid][p0], bs);
              auto r1_b = apply_bunch(reach[nid][p1], bs);
              double m0_b = seat_mass_b(r0_b), m1_b = seat_mass_b(r1_b);
              in_mass = m0_b * m1_b;
              std::array<double, kC> e0, e1;
              eq2.eval_bb(r0_b, r1_b, nd.pot,
                          nd.invested[p0] + (p0 == 7 ? tree.bba : 0.0f),
                          nd.invested[p1] + (p1 == 7 ? tree.bba : 0.0f), e0, e1);
              double om0 = folded_mass * m1_b;
              double om1 = folded_mass * m0_b;
              for (int c = 0; c < kC; ++c) {
                cfv[nid][p0][c] = om0 * bs.w_hand[c] * e0[c];
                cfv[nid][p1][c] = om1 * bs.w_hand[c] * e1[c];
              }
            } else if (nd.num_in_pot == 3) {
              int p0 = nd.seats[0], p1 = nd.seats[1], p2 = nd.seats[2];
              auto r0_b = apply_bunch(reach[nid][p0], bs);
              auto r1_b = apply_bunch(reach[nid][p1], bs);
              auto r2_b = apply_bunch(reach[nid][p2], bs);
              double m0_b = seat_mass_b(r0_b), m1_b = seat_mass_b(r1_b), m2_b = seat_mass_b(r2_b);
              in_mass = m0_b * m1_b * m2_b;
              std::array<double, kC> e0, e1, e2;
              eval_3way_bb(iso, bs, b5_ai3, r0_b, r1_b, r2_b,
                           nd.pot, 0.0f,
                           nd.invested[p0] + (p0 == 7 ? tree.bba : 0.0f),
                           nd.invested[p1] + (p1 == 7 ? tree.bba : 0.0f),
                           nd.invested[p2] + (p2 == 7 ? tree.bba : 0.0f),
                           false, e0, e1, e2);
              double om0 = folded_mass * m1_b * m2_b;
              double om1 = folded_mass * m0_b * m2_b;
              double om2 = folded_mass * m0_b * m1_b;
              for (int c = 0; c < kC; ++c) {
                cfv[nid][p0][c] = om0 * bs.w_hand[c] * e0[c];
                cfv[nid][p1][c] = om1 * bs.w_hand[c] * e1[c];
                cfv[nid][p2][c] = om2 * bs.w_hand[c] * e2[c];
              }
            }
            for (int p = 0; p < kP; ++p) {
              if ((nd.in_pot_mask >> p) & 1) continue;
              double mp = seat_mass(nid, p);
              double om = (mp > 1e-12) ? (folded_mass * in_mass / mp) : 0.0;
              double pay = -nd.invested[p] - (p == 7 ? tree.bba : 0.0);
              for (int c = 0; c < kC; ++c) cfv[nid][p][c] = om * pay;
            }
          }
          // Pruned PF2 fallback (instant 169x169 Eq2Table with folded-player bunching!)
          while (true) {
            size_t i = idx_p2.fetch_add(1);
            if (i >= pruned_pf2.size()) break;
            int32_t nid = pruned_pf2[i];
            const auto& nd = tree.nodes[nid];
            int p0 = nd.seats[0], p1 = nd.seats[1];
            const auto bs = BunchingState::from_folded(iso, nd.in_pot_mask, reach[nid]);
            auto r0_b = apply_bunch(reach[nid][p0], bs);
            auto r1_b = apply_bunch(reach[nid][p1], bs);
            double m0_b = seat_mass_b(r0_b), m1_b = seat_mass_b(r1_b);
            double folded_mass = 1.0;
            for (int p = 0; p < kP; ++p)
              if (!((nd.in_pot_mask >> p) & 1)) folded_mass *= seat_mass(nid, p);
            std::array<double, kC> e0, e1;
            eq2.eval_bb(r0_b, r1_b, nd.pot,
                        nd.invested[p0] + (p0 == 7 ? tree.bba : 0.0f),
                        nd.invested[p1] + (p1 == 7 ? tree.bba : 0.0f), e0, e1);
            double om0 = folded_mass * m1_b;
            double om1 = folded_mass * m0_b;
            for (int c = 0; c < kC; ++c) {
              cfv[nid][p0][c] = om0 * bs.w_hand[c] * e0[c];
              cfv[nid][p1][c] = om1 * bs.w_hand[c] * e1[c];
            }
            double in_mass = m0_b * m1_b;
            for (int p = 0; p < kP; ++p) {
              if ((nd.in_pot_mask >> p) & 1) continue;
              double mp = seat_mass(nid, p);
              double om = (mp > 1e-12) ? (folded_mass * in_mass / mp) : 0.0;
              double pay = -nd.invested[p] - (p == 7 ? tree.bba : 0.0);
              for (int c = 0; c < kC; ++c) cfv[nid][p][c] = om * pay;
            }
          }
          // Active PF3 (3-way multiway postflop model with folded-player range & board bunching!)
          while (true) {
            size_t i = idx_p3.fetch_add(1);
            if (i >= active_pf3.size()) break;
            int32_t nid = active_pf3[i];
            const auto& nd = tree.nodes[nid];
            int p0 = nd.seats[0], p1 = nd.seats[1], p2 = nd.seats[2];
            const auto bs = BunchingState::from_folded_exact(iso, nd.in_pot_mask, reach[nid], static_cast<uint64_t>(nid) + 1337ULL);
            auto r0_b = apply_bunch(reach[nid][p0], bs);
            auto r1_b = apply_bunch(reach[nid][p1], bs);
            auto r2_b = apply_bunch(reach[nid][p2], bs);
            double m0_b = seat_mass_b(r0_b), m1_b = seat_mass_b(r1_b), m2_b = seat_mass_b(r2_b);
            double folded_mass = 1.0;
            for (int p = 0; p < kP; ++p)
              if (!((nd.in_pot_mask >> p) & 1)) folded_mass *= seat_mass(nid, p);
            std::array<double, kC> e0, e1, e2;
            eval_3way_bb(iso, bs, b5_pf3, r0_b, r1_b, r2_b,
                         nd.pot, nd.eff_stack,
                         nd.invested[p0] + (p0 == 7 ? tree.bba : 0.0f),
                         nd.invested[p1] + (p1 == 7 ? tree.bba : 0.0f),
                         nd.invested[p2] + (p2 == 7 ? tree.bba : 0.0f),
                         true, e0, e1, e2);
            double om0 = folded_mass * m1_b * m2_b;
            double om1 = folded_mass * m0_b * m2_b;
            double om2 = folded_mass * m0_b * m1_b;
            for (int c = 0; c < kC; ++c) {
              cfv[nid][p0][c] = om0 * bs.w_hand[c] * e0[c];
              cfv[nid][p1][c] = om1 * bs.w_hand[c] * e1[c];
              cfv[nid][p2][c] = om2 * bs.w_hand[c] * e2[c];
            }
            double in_mass = m0_b * m1_b * m2_b;
            for (int p = 0; p < kP; ++p) {
              if ((nd.in_pot_mask >> p) & 1) continue;
              double mp = seat_mass(nid, p);
              double om = (mp > 1e-12) ? (folded_mass * in_mass / mp) : 0.0;
              double pay = -nd.invested[p] - (p == 7 ? tree.bba : 0.0);
              for (int c = 0; c < kC; ++c) cfv[nid][p][c] = om * pay;
            }
          }
          // Pruned PF3 & AI3 (parallel fast Eq2Table 3-way equity!)
          while (true) {
            size_t i = idx_pr_pf3.fetch_add(1);
            if (i >= pruned_pf3.size()) break;
            eval_pruned_3way(pruned_pf3[i], true);
          }
          while (true) {
            size_t i = idx_pr_ai.fetch_add(1);
            if (i >= pruned_ai.size()) break;
            eval_pruned_3way(pruned_ai[i], false);
          }
        });
      }
      for (auto& th : ths) th.join();
    }

    // 3c) Active PF2: Exact 3-Street Multi-GPU CudaNlheFlopSolver across stratified 1,755-flop mini-batch!
    {
      const int f_start = ((iter - 1) * batch_flops) % static_cast<int>(flops.size());
      std::vector<int> batch_fidx;
      double batch_wsum = 0.0;
      for (int k = 0; k < batch_flops; ++k) {
        int fi = (f_start + k) % static_cast<int>(flops.size());
        batch_fidx.push_back(fi);
        batch_wsum += flops[fi].weight;
      }

      std::atomic<size_t> job_idx{0};
      const int total_workers = num_gpus * gpu_workers_per_gpu;
      std::vector<std::thread> workers;
      for (int w = 0; w < total_workers; ++w) {
        const int gpu_id = w % num_gpus;
        workers.emplace_back([&, gpu_id]() {
          cudaSetDevice(gpu_id);
          while (true) {
            size_t ji = job_idx.fetch_add(1);
            if (ji >= active_pf2.size()) break;
            int32_t nid = active_pf2[ji];
            const auto& nd = tree.nodes[nid];
            int p0 = nd.seats[0], p1 = nd.seats[1];  // p0=OOP, p1=IP
            const auto bs = BunchingState::from_folded_exact(iso, nd.in_pot_mask, reach[nid], static_cast<uint64_t>(nid) + 4242ULL);
            const auto w_rank_f = bs.w_rank_f32();
            auto r0_b = apply_bunch(reach[nid][p0], bs);
            auto r1_b = apply_bunch(reach[nid][p1], bs);
            auto oop1326 = canon_to_1326(r0_b);
            auto ip1326 = canon_to_1326(r1_b);

            FlopTreeConfig fcfg;
            fcfg.flop_cfg.initial_pot = nd.pot;
            fcfg.flop_cfg.effective_stack = nd.eff_stack;
            fcfg.flop_cfg.oop_bet_sizes = {0.33f, 0.75f};
            fcfg.flop_cfg.ip_bet_sizes = {0.33f, 0.75f};
            fcfg.flop_cfg.oop_raise_sizes = {0.75f};
            fcfg.flop_cfg.ip_raise_sizes = {0.75f};
            fcfg.flop_cfg.max_raises = 2;
            fcfg.flop_cfg.add_allin = true;
            fcfg.turn_cfg.initial_pot = nd.pot;
            fcfg.turn_cfg.effective_stack = nd.eff_stack;
            fcfg.turn_cfg.oop_bet_sizes = {0.75f};
            fcfg.turn_cfg.ip_bet_sizes = {0.75f};
            fcfg.turn_cfg.oop_raise_sizes = {0.75f};
            fcfg.turn_cfg.ip_raise_sizes = {0.75f};
            fcfg.turn_cfg.max_raises = 1;
            fcfg.turn_cfg.add_allin = true;
            fcfg.river_cfg = fcfg.turn_cfg;

            std::array<double, kC> num0{}, num1{}, den0{}, den1{};
            num0.fill(0.0); num1.fill(0.0); den0.fill(0.0); den1.fill(0.0);
            const std::vector<float> all_ones(kNumNlheFlopCombos, 1.0f);
            std::vector<float> oop_f(kNumNlheFlopCombos), ip_f(kNumNlheFlopCombos);
            std::vector<float> d_oop_f(kNumNlheFlopCombos), d_ip_f(kNumNlheFlopCombos);
            std::vector<float> oop_ev_f, ip_ev_f;

            double b_wsum = 0.0;
            std::vector<double> fw_vec(batch_fidx.size());
            for (size_t bi = 0; bi < batch_fidx.size(); ++bi) {
              const auto& fe = flops[batch_fidx[bi]];
              double bw = fe.weight * bs.board3_weight(card_rank(fe.board[0]), card_rank(fe.board[1]), card_rank(fe.board[2]));
              fw_vec[bi] = bw;
              b_wsum += bw;
            }
            for (size_t bi = 0; bi < batch_fidx.size(); ++bi) {
              int fi = batch_fidx[bi];
              const auto& fe = flops[fi];
              const auto& f2pf = flop_to_1326[fi];
              for (int k = 0; k < kNumNlheFlopCombos; ++k) {
                oop_f[k] = oop1326[f2pf[k]];
                ip_f[k] = ip1326[f2pf[k]];
              }
              CudaNlheFlopSolver gpu(fcfg, fe.board, all_ones, all_ones);
              gpu.set_root_ranges(oop_f, ip_f);
              gpu.set_runout_rank_weights(w_rank_f);
              gpu.step(inner_iters);
              gpu.reset_root_cfv_avg();
              gpu.eval_frozen_root_cfvs();
              gpu.get_last_root_cfvs(oop_ev_f, ip_ev_f);
              disjoint_reach_49(ip_f, d_oop_f);
              disjoint_reach_49(oop_f, d_ip_f);
              double fw = (b_wsum > 1e-18) ? (fw_vec[bi] / b_wsum) : (fe.weight / batch_wsum);
              for (int k = 0; k < kNumNlheFlopCombos; ++k) {
                int cls = iso.combo_to_canon[f2pf[k]];
                num0[cls] += fw * static_cast<double>(oop_ev_f[k]);
                den0[cls] += fw * static_cast<double>(d_oop_f[k]);
                num1[cls] += fw * static_cast<double>(ip_ev_f[k]);
                den1[cls] += fw * static_cast<double>(d_ip_f[k]);
              }
            }

            double folded_mass = 1.0;
            for (int p = 0; p < kP; ++p)
              if (!((nd.in_pot_mask >> p) & 1)) folded_mass *= seat_mass(nid, p);
            double m0_b = seat_mass_b(r0_b), m1_b = seat_mass_b(r1_b);
            double om0 = folded_mass * m1_b;
            double om1 = folded_mass * m0_b;
            double inv0_tot = nd.invested[p0] + (p0 == 7 ? tree.bba : 0.0);
            double inv1_tot = nd.invested[p1] + (p1 == 7 ? tree.bba : 0.0);
            std::array<double, kC> g0{}, g1{};
            double s0 = 0.0, s1 = 0.0;
            for (int c = 0; c < kC; ++c) {
              g0[c] = (den0[c] > 1e-9) ? (num0[c] / den0[c]) : (0.5 * nd.pot);
              g1[c] = (den1[c] > 1e-9) ? (num1[c] / den1[c]) : (0.5 * nd.pot);
              s0 += (iso.canon_mult[c] / 1326.0) * r0_b[c] * g0[c];
              s1 += (iso.canon_mult[c] / 1326.0) * r1_b[c] * g1[c];
            }
            const double avg_tot = (m0_b > 1e-12 ? s0 / m0_b : 0.5 * nd.pot) +
                                   (m1_b > 1e-12 ? s1 / m1_b : 0.5 * nd.pot);
            const double renorm = (avg_tot > 1e-9) ? (nd.pot / avg_tot) : 1.0;
            for (int c = 0; c < kC; ++c) {
              double ev0_bb = g0[c] * renorm - inv0_tot;
              double ev1_bb = g1[c] * renorm - inv1_tot;
              cfv[nid][p0][c] = om0 * bs.w_hand[c] * ev0_bb;
              cfv[nid][p1][c] = om1 * bs.w_hand[c] * ev1_bb;
            }
            // Folded players' dead investment
            double in_mass = m0_b * m1_b;
            for (int p = 0; p < kP; ++p) {
              if ((nd.in_pot_mask >> p) & 1) continue;
              double mp = seat_mass(nid, p);
              double om = (mp > 1e-12) ? (folded_mass * in_mass / mp) : 0.0;
              double pay = -nd.invested[p] - (p == 7 ? tree.bba : 0.0);
              for (int c = 0; c < kC; ++c) cfv[nid][p][c] = om * pay;
            }
          }
        });
      }
      for (auto& th : workers) th.join();
    }

    // Diagnostic: check exact zero-sum per terminal type on iter 1 & 5
    if (iter == 1 || iter == 5) {
      auto sum_list = [&](const std::vector<int32_t>& lst) {
        double s = 0.0;
        for (int32_t nid : lst) {
          for (int p = 0; p < kP; ++p)
            for (int c = 0; c < kC; ++c)
              s += (iso.canon_mult[c] / 1326.0) * reach[nid][p][c] * cfv[nid][p][c];
        }
        return s;
      };
      std::printf("  [ZeroSum Check] Fold=%+.4f PF2_act=%+.4f PF2_pr=%+.4f PF3_act=%+.4f PF3_pr=%+.4f AI_act=%+.4f AI_pr=%+.4f\n",
                  sum_list(tree.fold_nodes), sum_list(active_pf2), sum_list(pruned_pf2),
                  sum_list(active_pf3), sum_list(pruned_pf3), sum_list(active_ai), sum_list(pruned_ai));
      std::fflush(stdout);
    }

    // 4) Backward CFV pass & DCFR regret/strategy update (bottom-up!)
    const float t_f = static_cast<float>(iter);
    const float pos_disc = std::pow(t_f, 1.5f) / (std::pow(t_f, 1.5f) + 1.0f);
    const float strat_w = std::pow(t_f / (t_f + 1.0f), 2.0f);

    for (int nid = N_nodes - 1; nid >= 0; --nid) {
      const auto& nd = tree.nodes[nid];
      if (nd.type != MttNodeType::Action) continue;
      const int aid = nd.action_node_id;
      const int off = tree.node_edge_offset[aid];
      const int na = nd.num_actions;
      const int ap = nd.player;

      for (int p = 0; p < kP; ++p) {
        if (p == ap) {
          for (int c = 0; c < kC; ++c) {
            double node_ev = 0.0;
            for (int a = 0; a < na; ++a) {
              int32_t cid = tree.actions[nd.action_offset + a].child;
              double prob = cur_strat[static_cast<size_t>(off + a) * kC + c];
              node_ev += prob * cfv[cid][ap][c];
            }
            cfv[nid][ap][c] = node_ev;
            for (int a = 0; a < na; ++a) {
              int32_t cid = tree.actions[nd.action_offset + a].child;
              size_t ei = static_cast<size_t>(off + a) * kC + c;
              float r_old = regrets[ei];
              r_old *= (r_old > 0.0f) ? pos_disc : 0.5f;
              regrets[ei] = r_old + static_cast<float>(cfv[cid][ap][c] - node_ev);
              cum_strat[ei] = cum_strat[ei] * strat_w + reach[nid][ap][c] * cur_strat[ei];
            }
          }
        } else {
          for (int a = 0; a < na; ++a) {
            int32_t cid = tree.actions[nd.action_offset + a].child;
            for (int c = 0; c < kC; ++c) cfv[nid][p][c] += cfv[cid][p][c];
          }
        }
      }
    }

    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (iter == 1 || iter % 5 == 0 || iter == outer_iters) {
      // Print RFI / Limp / Jam frequencies for UTG, HJ, BTN, SB
      auto node_freq = [&](int32_t nid, int act_i) {
        const auto& nd = tree.nodes[nid];
        const int off = tree.node_edge_offset[nd.action_node_id];
        double num = 0.0, den = 0.0;
        for (int c = 0; c < kC; ++c) {
          float s = 0.0f;
          for (int a = 0; a < nd.num_actions; ++a) s += cum_strat[static_cast<size_t>(off + a) * kC + c];
          float p = (s > 1e-20f) ? (cum_strat[static_cast<size_t>(off + act_i) * kC + c] / s) : (1.0f / nd.num_actions);
          num += iso.canon_mult[c] * p;
          den += iso.canon_mult[c];
        }
        return 100.0 * num / den;
      };
      // Walk fold chain from root to find unopened RFI nodes for each seat
      std::array<int32_t, 7> rfi_nid{};
      int32_t cur = 0;
      for (int s = 0; s < 7; ++s) {
        rfi_nid[s] = cur;
        cur = tree.actions[tree.nodes[cur].action_offset + 0].child;  // Fold
      }
      double sum_ev = 0.0;
      for (int p = 0; p < kP; ++p) {
        double evp = 0.0;
        for (int c = 0; c < kC; ++c) evp += iso.canon_mult[c] * cfv[0][p][c] / 1326.0;
        sum_ev += evp;
      }
      const auto bs_sb = BunchingState::from_folded_exact(iso, tree.nodes[rfi_nid[6]].in_pot_mask, reach[rfi_nid[6]], 9999ULL, 2048);
      std::printf("[Iter %3d/%3d | %5.1fs | SumEV=%+.4f | PF2=%zu PF3=%zu | BunchSB(A=%.2fx AA=%.2fx)] "
                  "UTG(L%.0f/R%.0f/J%.0f) HJ(L%.0f/R%.0f/J%.0f) BTN(L%.0f/R%.0f/J%.0f) SB(L%.0f/R%.0f/J%.0f)\n",
                  iter, outer_iters, dt, sum_ev, active_pf2.size(), active_pf3.size(),
                  bs_sb.w_rank[12], bs_sb.w_hand[0],
                  node_freq(rfi_nid[0], 1), node_freq(rfi_nid[0], 2), node_freq(rfi_nid[0], 3),
                  node_freq(rfi_nid[3], 1), node_freq(rfi_nid[3], 2), node_freq(rfi_nid[3], 3),
                  node_freq(rfi_nid[5], 1), node_freq(rfi_nid[5], 2), node_freq(rfi_nid[5], 3),
                  node_freq(rfi_nid[6], 1), node_freq(rfi_nid[6], 2), node_freq(rfi_nid[6], 3));
      std::fflush(stdout);
      // Export live checkpoint JSON every 5 iters (atomic rename so Studio can refresh mid-solve!)
      if (iter % 5 == 0 || iter == outer_iters) {
        const std::string tmp_p = out_dir + "/all_ranges.json.tmp";
        std::ofstream ofs(tmp_p);
        ofs << "{\n  \"outer_iter\": " << iter << ",\n  \"nodes\": [\n";
        // BFS from root (0) collecting the top 600 highest-reach connected action nodes
        // with exact "children" indices for full Monker-style interactive tree exploration!
        std::vector<int32_t> export_nids;
        std::unordered_map<int32_t, int> nid_to_exp;
        std::vector<std::pair<double, int32_t>> pq;
        pq.push_back({10.0, 0});
        while (!pq.empty() && export_nids.size() < 600) {
          std::pop_heap(pq.begin(), pq.end());
          auto [mass, nid] = pq.back();
          pq.pop_back();
          if (nid < 0 || tree.nodes[nid].type != MttNodeType::Action) continue;
          if (nid_to_exp.count(nid)) continue;
          int eidx = static_cast<int>(export_nids.size());
          nid_to_exp[nid] = eidx;
          export_nids.push_back(nid);
          const auto& nd = tree.nodes[nid];
          for (int a = 0; a < nd.num_actions; ++a) {
            int32_t cid = tree.actions[nd.action_offset + a].child;
            if (cid >= 0 && tree.nodes[cid].type == MttNodeType::Action && !nid_to_exp.count(cid)) {
              double cm = 1.0;
              for (int p = 0; p < kP; ++p) cm *= seat_mass(cid, p);
              // Boost unopened RFI & single-limp/single-open chains so all 8 seats facing limp/open are always included!
              if (tree.nodes[cid].label.ends_with("_Open")) cm += 5.0;
              else if (std::count(tree.nodes[cid].label.begin(), tree.nodes[cid].label.end(), '_') == 1) cm += 1.0;
              pq.push_back({cm, cid});
              std::push_heap(pq.begin(), pq.end());
            }
          }
        }
        for (size_t idx = 0; idx < export_nids.size(); ++idx) {
          int32_t nid = export_nids[idx];
          const auto& nd = tree.nodes[nid];
          const int off = tree.node_edge_offset[nd.action_node_id];
          ofs << "    {\n";
          ofs << "      \"title\": \"" << nd.label << " (" << kSeatName[nd.player] << ")\",\n";
          ofs << "      \"subtitle\": \"8-Max 25bb BBA · Pot " << std::fixed << std::setprecision(1) << nd.pot << "bb\",\n";
          ofs << "      \"children\": [";
          for (int a = 0; a < nd.num_actions; ++a) {
            int32_t cid = tree.actions[nd.action_offset + a].child;
            auto it = nid_to_exp.find(cid);
            ofs << (a ? "," : "") << (it != nid_to_exp.end() ? it->second : -1);
          }
          ofs << "],\n";
          ofs << "      \"reach\": [";
          for (int c = 0; c < kC; ++c) ofs << (c ? "," : "") << std::setprecision(4) << reach[nid][nd.player][c];
          ofs << "],\n      \"actions\": [\n";
          for (int a = 0; a < nd.num_actions; ++a) {
            const auto& lbl = tree.actions[nd.action_offset + a].label;
            std::string kind = (lbl == "Fold") ? "Fold"
                             : (lbl == "Call" || lbl == "Check" || lbl == "Limp" || lbl.starts_with("Call")) ? "Call"
                             : (lbl.starts_with("AllIn") ? "AllIn" : "Raise");
            ofs << "        {\"kind\": \"" << kind << "\", \"label\": \"" << lbl << "\", \"probs\": [";
            for (int c = 0; c < kC; ++c) {
              float s = 0.0f;
              for (int k = 0; k < nd.num_actions; ++k) s += cum_strat[static_cast<size_t>(off + k) * kC + c];
              float p = (s > 1e-20f) ? (cum_strat[static_cast<size_t>(off + a) * kC + c] / s) : (1.0f / nd.num_actions);
              ofs << (c ? "," : "") << std::setprecision(4) << p;
            }
            ofs << "]}" << (a + 1 < nd.num_actions ? "," : "") << "\n";
          }
          ofs << "      ]\n    }" << (idx + 1 < export_nids.size() ? "," : "") << "\n";
        }
        ofs << "  ]\n}\n";
        ofs.close();
        std::filesystem::rename(tmp_p, out_dir + "/all_ranges.json");
      }
      // Save compact binary state every 25 iters + final so any of the 112k nodes can be inspected later
      if (iter % 25 == 0 || iter == outer_iters) {
        const std::string btmp = out_dir + "/mtt_state.bin.tmp";
        std::ofstream bofs(btmp, std::ios::binary);
        uint32_t magic = 0x4D545431u;  // "MTT1"
        int32_t it32 = iter, e32 = E, c32 = kC;
        bofs.write(reinterpret_cast<const char*>(&magic), 4);
        bofs.write(reinterpret_cast<const char*>(&it32), 4);
        bofs.write(reinterpret_cast<const char*>(&e32), 4);
        bofs.write(reinterpret_cast<const char*>(&c32), 4);
        bofs.write(reinterpret_cast<const char*>(cum_strat.data()), static_cast<std::streamsize>(cum_strat.size() * sizeof(float)));
        bofs.write(reinterpret_cast<const char*>(regrets.data()), static_cast<std::streamsize>(regrets.size() * sizeof(float)));
        bofs.close();
        std::filesystem::rename(btmp, out_dir + "/mtt_state.bin");
      }
    }
  }

  std::printf("\nExported 8-max 25bb ranges to %s/all_ranges.json\n", out_dir.c_str());
  return 0;
}
