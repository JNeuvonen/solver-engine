#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "solver_engine/cards.hpp"
#include "solver_engine/game_tree.hpp"
#include "solver_engine/range_parser.hpp"
#include "solver_engine/river_solver.hpp"
#include "solver_engine/turn_solver.hpp"

namespace {

int colex2(solver::Card a, solver::Card b) {
  int lo = std::min(static_cast<int>(a), static_cast<int>(b));
  int hi = std::max(static_cast<int>(a), static_cast<int>(b));
  return hi * (hi - 1) / 2 + lo;
}

std::string read_text(const std::string& p) {
  std::ifstream ifs(p);
  if (!ifs) return {};
  std::ostringstream ss;
  ss << ifs.rdbuf();
  return ss.str();
}

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 4);
  for (char c : s) {
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else out += c;
  }
  return out;
}

struct PotCfg {
  int pt = 0;
  float pot = 21.0f;
  float stack = 89.5f;
  std::string oop_file;
  std::string ip_file;
  solver::BetTreeConfig flop_cfg;
  solver::BetTreeConfig turn_cfg;
  solver::BetTreeConfig river_cfg;
};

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

PotCfg get_pot_cfg(const std::string& pot_type, const std::string& ranges_dir) {
  PotCfg p;
  if (pot_type == "3BP") {
    p.pt = 0; p.pot = 21.0f; p.stack = 89.5f;
    p.oop_file = ranges_dir + "/3bp_oop_bb_3bet.txt";
    p.ip_file = ranges_dir + "/3bp_ip_btn_call3b.txt";
    p.flop_cfg = make_btc(21.0f, 89.5f, {0.30f, 0.50f, 0.75f, 1.00f}, {0.30f, 0.50f, 0.75f},
                          {0.33f, 0.50f, 0.75f}, {0.30f, 0.50f, 0.75f}, 6);
    p.turn_cfg = make_btc(21.0f, 89.5f, {0.30f, 0.50f, 0.75f, 1.00f, 1.50f}, {0.30f, 0.50f, 0.75f, 1.00f, 1.50f},
                          {0.50f, 1.00f}, {0.50f, 1.00f}, 6);
    p.river_cfg = make_btc(21.0f, 89.5f, {0.30f, 0.50f, 0.75f, 1.00f, 1.50f}, {0.30f, 0.50f, 0.75f, 1.00f, 1.50f},
                           {0.50f, 0.75f, 1.00f}, {0.50f, 0.75f, 1.00f}, 6);
  } else if (pot_type == "SRP") {
    p.pt = 1; p.pot = 5.0f; p.stack = 97.5f;
    p.oop_file = ranges_dir + "/srp_oop_bb_call.txt";
    p.ip_file = ranges_dir + "/srp_ip_btn_open.txt";
    p.flop_cfg = make_btc(5.0f, 97.5f, {}, {0.30f, 0.50f, 0.75f, 1.00f, 1.50f, 2.00f}, {0.75f}, {0.75f}, 4);
    p.turn_cfg = make_btc(5.0f, 97.5f, {0.15f, 0.30f, 0.50f, 0.75f, 1.00f, 1.50f, 2.00f},
                          {0.30f, 0.50f, 0.75f, 1.00f, 1.50f, 2.00f}, {0.50f, 1.00f}, {0.50f, 1.00f}, 6);
    p.river_cfg = make_btc(5.0f, 97.5f, {0.15f, 0.30f, 0.50f, 0.75f, 1.00f, 1.50f, 2.00f},
                           {0.50f, 0.75f, 1.00f, 1.50f, 2.00f}, {0.50f, 1.00f, 1.50f}, {0.50f, 1.00f, 1.50f}, 6);
  } else {
    p.pt = 2; p.pot = 50.0f; p.stack = 75.0f;
    p.oop_file = ranges_dir + "/4bp_oop_bb_call4b.txt";
    p.ip_file = ranges_dir + "/4bp_ip_btn_4bet.txt";
    p.flop_cfg = make_btc(50.0f, 75.0f, {0.25f, 0.50f}, {0.25f, 0.50f},
                          {0.01f, 0.22f, 0.45f}, {0.01f, 0.22f, 0.45f}, 4);
    p.turn_cfg = make_btc(50.0f, 75.0f, {0.25f, 0.50f, 0.75f}, {0.25f, 0.50f, 0.75f}, {0.50f}, {0.50f}, 4);
    p.river_cfg = make_btc(50.0f, 75.0f, {0.25f, 0.50f, 0.75f}, {0.25f, 0.50f, 0.75f}, {0.50f}, {0.50f}, 4);
  }
  return p;
}

// Compute suit permutation map[old_suit] = new_suit mapping flop to canonical 1755 suit assignment.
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
    if (perm[old_s] < 0) {
      perm[old_s] = new_s;
      used[new_s] = true;
    }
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
  // Re-sort paired ranks by canonical suit descending (matches generate_1755_canonical_flops)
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

struct PlayedAct {
  std::string kind;  // fold | check | call | bet | raise
  float frac_pot = 0.0f;
  bool is_allin = false;
};

std::vector<PlayedAct> parse_action_list(const std::string& s) {
  std::vector<PlayedAct> out;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    if (tok.empty()) continue;
    PlayedAct pa;
    auto c1 = tok.find(':');
    if (c1 == std::string::npos) {
      pa.kind = tok;
    } else {
      pa.kind = tok.substr(0, c1);
      std::string rest = tok.substr(c1 + 1);
      auto c2 = rest.find(':');
      if (c2 == std::string::npos) {
        pa.frac_pot = std::stof(rest);
      } else {
        pa.frac_pot = std::stof(rest.substr(0, c2));
        pa.is_allin = (rest.substr(c2 + 1) == "allin");
      }
    }
    out.push_back(pa);
  }
  return out;
}

std::string fmt_action(const solver::ActionInfo& a, float pot) {
  char buf[48];
  switch (a.kind) {
    case solver::ActionInfo::Kind::Fold: return "Fold";
    case solver::ActionInfo::Kind::Check: return "Check";
    case solver::ActionInfo::Kind::Call: return "Call";
    case solver::ActionInfo::Kind::AllIn: return "All-In";
    case solver::ActionInfo::Kind::Bet: {
      int pct = static_cast<int>(std::lround(100.0 * a.amount / std::max(0.1f, pot)));
      std::snprintf(buf, sizeof(buf), "Bet %d%%", pct);
      return buf;
    }
    case solver::ActionInfo::Kind::Raise: {
      int pct = static_cast<int>(std::lround(100.0 * a.amount / std::max(0.1f, pot)));
      std::snprintf(buf, sizeof(buf), "Raise %d%%", pct);
      return buf;
    }
  }
  return "Act";
}

int match_tree_action(const solver::GameTree& tree, int32_t nid, const PlayedAct& pa) {
  const auto& nd = tree.nodes[static_cast<size_t>(nid)];
  int best_a = -1;
  double best_dist = 1e9;
  for (int a = 0; a < nd.num_actions; ++a) {
    const auto& ai = tree.actions[static_cast<size_t>(nd.action_offset + a)];
    if (pa.kind == "fold" && ai.kind == solver::ActionInfo::Kind::Fold) return a;
    if (pa.kind == "check" && ai.kind == solver::ActionInfo::Kind::Check) return a;
    if (pa.kind == "call" && ai.kind == solver::ActionInfo::Kind::Call) return a;
    if (pa.kind == "bet" || pa.kind == "raise") {
      if (pa.is_allin && ai.kind == solver::ActionInfo::Kind::AllIn) return a;
      if (ai.kind == solver::ActionInfo::Kind::Bet || ai.kind == solver::ActionInfo::Kind::Raise ||
          ai.kind == solver::ActionInfo::Kind::AllIn) {
        double af = static_cast<double>(ai.amount) / std::max(0.1, static_cast<double>(nd.pot));
        double d = std::abs(af - static_cast<double>(pa.frac_pot));
        if (d < best_dist) { best_dist = d; best_a = a; }
      }
    }
  }
  return best_a;
}

std::string grade_label(double ev_loss, double hero_freq_pct) {
  if (ev_loss < 0.05 && hero_freq_pct >= 5.0) return "Best";
  if (ev_loss < 0.15) return "Good";
  if (ev_loss < 0.40) return "Inaccuracy";
  if (ev_loss < 1.00) return "Mistake";
  return "Blunder";
}

struct DecisionGrade {
  int idx = 0;
  std::string street;
  std::string pot_type;
  std::string hero_pos;
  std::string board;
  double pot_bb = 0.0;
  double stack_bb = 0.0;
  std::string hero_action;
  std::string best_action;
  double hero_freq_pct = 0.0;
  double best_freq_pct = 0.0;
  double ev_loss_bb = 0.0;
  std::string grade;
  std::string node_label;
  std::vector<std::tuple<std::string, double, double>> breakdown;
};

int find_hand_idx(const std::vector<std::array<solver::Card, 2>>& cards, solver::Card h0, solver::Card h1) {
  solver::Card a = std::min(h0, h1), b = std::max(h0, h1);
  for (size_t i = 0; i < cards.size(); ++i) {
    if (std::min(cards[i][0], cards[i][1]) == a && std::max(cards[i][0], cards[i][1]) == b)
      return static_cast<int>(i);
  }
  return -1;
}

}  // namespace

int main(int argc, char** argv) {
  std::string pack_dir = std::string(std::getenv("HOME") ? std::getenv("HOME") : "/home/jneuv") +
                         "/.cache/solver-studio/trainer_pack_1755";
  std::string ranges_dir = std::string(std::getenv("HOME") ? std::getenv("HOME") : "/home/jneuv") +
                           "/hunl_100bb_r3b10.5_4b25_184f_warm/postflop_ranges";
  std::string pot_type = "3BP";
  std::string hero_pos = "BTN";
  std::string hero_cards_s, flop_s, turn_s, river_s;
  std::string flop_acts_s, turn_acts_s, river_acts_s;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : ""; };
    if (a == "--pack-dir") pack_dir = next();
    else if (a == "--ranges-dir") ranges_dir = next();
    else if (a == "--pot-type") pot_type = next();
    else if (a == "--hero-pos") hero_pos = next();
    else if (a == "--hero-cards") hero_cards_s = next();
    else if (a == "--flop") flop_s = next();
    else if (a == "--turn") turn_s = next();
    else if (a == "--river") river_s = next();
    else if (a == "--flop-actions") flop_acts_s = next();
    else if (a == "--turn-actions") turn_acts_s = next();
    else if (a == "--river-actions") river_acts_s = next();
  }

  auto parse_cards_ws = [](const std::string& s) {
    std::vector<solver::Card> out;
    std::stringstream ss(s);
    std::string t;
    while (ss >> t) {
      if (t.size() == 2) out.push_back(solver::parse_card(t));
    }
    return out;
  };

  auto hcards = parse_cards_ws(hero_cards_s);
  auto fcards = parse_cards_ws(flop_s);
  if (hcards.size() != 2 || fcards.size() != 3) {
    std::cout << "{\"ok\":true,\"grades\":[]}\n";
    return 0;
  }

  std::array<solver::Card, 3> raw_flop = {fcards[0], fcards[1], fcards[2]};
  std::array<solver::Card, 3> c_flop{};
  auto perm = canonical_suit_perm(raw_flop, c_flop);
  solver::Card h0 = remap_card(hcards[0], perm);
  solver::Card h1 = remap_card(hcards[1], perm);

  PotCfg pc = get_pot_cfg(pot_type, ranges_dir);
  std::string board_tag = solver::card_to_str(c_flop[0]) + solver::card_to_str(c_flop[1]) + solver::card_to_str(c_flop[2]);
  std::string bin_path = pack_dir + "/pack_p" + std::to_string(pc.pt) + "_" + board_tag + ".bin";

  auto oop_1326 = solver::parse_nlhe_range(read_text(pc.oop_file));
  auto ip_1326 = solver::parse_nlhe_range(read_text(pc.ip_file));
  const solver::CardMask bmask = solver::card_bit(c_flop[0]) | solver::card_bit(c_flop[1]) | solver::card_bit(c_flop[2]);
  constexpr int kFlopRem = 49;
  std::array<solver::Card, kFlopRem> local_to_card{};
  int li = 0;
  for (solver::Card c = 0; c < solver::kDeckSize; ++c) {
    if (!(bmask & solver::card_bit(c))) local_to_card[li++] = c;
  }
  std::vector<std::array<solver::Card, 2>> active_cards;
  std::vector<float> oop_r, ip_r;
  for (int c1 = 1; c1 < kFlopRem; ++c1) {
    for (int c0 = 0; c0 < c1; ++c0) {
      solver::Card g0 = local_to_card[c0], g1 = local_to_card[c1];
      int idx52 = colex2(g0, g1);
      if (oop_1326[idx52] > 0.0f || ip_1326[idx52] > 0.0f) {
        active_cards.push_back({g0, g1});
        oop_r.push_back(oop_1326[idx52]);
        ip_r.push_back(ip_1326[idx52]);
      }
    }
  }

  auto ftree = solver::GameTree::build_river(pc.flop_cfg);
  std::ifstream ifs(bin_path, std::ios::binary);
  uint32_t magic = 0;
  int32_t n_edges = 0, n_act = 0;
  double solve_ms = 0.0, exploit_pct = 0.0;
  ifs.read(reinterpret_cast<char*>(&magic), 4);
  ifs.read(reinterpret_cast<char*>(&n_edges), 4);
  ifs.read(reinterpret_cast<char*>(&n_act), 4);
  ifs.read(reinterpret_cast<char*>(&solve_ms), 8);
  ifs.read(reinterpret_cast<char*>(&exploit_pct), 8);
  if (!ifs || (magic != 0x54524631u && magic != 0x54524632u) || n_edges != ftree.total_action_edges ||
      n_act != static_cast<int32_t>(active_cards.size())) {
    std::cerr << "Failed to load flop pack: " << bin_path << "\n";
    return 2;
  }
  std::vector<float> flop_avg(static_cast<size_t>(n_edges) * n_act);
  std::vector<float> flop_evs;
  ifs.read(reinterpret_cast<char*>(flop_avg.data()), static_cast<std::streamsize>(flop_avg.size() * sizeof(float)));
  if (magic == 0x54524632u) {
    flop_evs.resize(flop_avg.size());
    ifs.read(reinterpret_cast<char*>(flop_evs.data()), static_cast<std::streamsize>(flop_evs.size() * sizeof(float)));
  }

  const int hero_player = (hero_pos == "BB") ? 0 : 1;
  std::vector<DecisionGrade> out_grades;
  int dec_idx = 0;

  auto walk_street = [&](const std::string& st_name, const std::string& board_disp,
                         const solver::GameTree& tree, const std::vector<float>& avg,
                         const std::vector<float>& evs,
                         const std::vector<std::array<solver::Card, 2>>& cards,
                         std::vector<float>& oop_reach, std::vector<float>& ip_reach,
                         float street_stack, const std::vector<PlayedAct>& pacts,
                         int32_t& out_exit_nid) {
    int hi = find_hand_idx(cards, h0, h1);
    int32_t nid = 0;
    const size_t n = cards.size();
    for (const auto& pa : pacts) {
      if (nid < 0 || nid >= static_cast<int32_t>(tree.nodes.size())) break;
      const auto& nd = tree.nodes[static_cast<size_t>(nid)];
      if (nd.type != solver::NodeType::Action) break;
      int ma = match_tree_action(tree, nid, pa);
      if (ma < 0) break;

      const int aid = nd.action_node_id;
      const int off = tree.node_edge_offset[static_cast<size_t>(aid)];

      if (static_cast<int>(nd.player) == hero_player && hi >= 0) {
        DecisionGrade dg;
        dg.idx = dec_idx++;
        dg.street = st_name;
        dg.pot_type = pot_type;
        dg.hero_pos = hero_pos;
        dg.board = board_disp;
        dg.pot_bb = nd.pot;
        dg.stack_bb = std::max(0.0, static_cast<double>(street_stack - nd.invested[nd.player]));
        const auto& chosen_ai = tree.actions[static_cast<size_t>(nd.action_offset + ma)];
        dg.hero_action = fmt_action(chosen_ai, nd.pot);
        bool facing_bet = (nd.invested[1 - nd.player] > nd.invested[nd.player] + 1e-3f);
        dg.node_label = pot_type + " " + hero_pos + (facing_bet ? " vs Bet" : " First/vs X");

        double best_ev = -1e9, hero_ev = 0.0, best_p = -1.0;
        int best_a = 0;
        const bool has_ev = (evs.size() == avg.size());
        for (int a = 0; a < nd.num_actions; ++a) {
          const auto& ai = tree.actions[static_cast<size_t>(nd.action_offset + a)];
          double p = 100.0 * static_cast<double>(avg[static_cast<size_t>(off + a) * n + hi]);
          double ev = has_ev ? static_cast<double>(evs[static_cast<size_t>(off + a) * n + hi]) : 0.0;
          dg.breakdown.emplace_back(fmt_action(ai, nd.pot), p, ev);
          if (a == ma) { dg.hero_freq_pct = p; hero_ev = ev; }
          if (has_ev) {
            if (ev > best_ev + 1e-5 || (std::abs(ev - best_ev) <= 1e-5 && p > best_p)) {
              best_ev = ev; best_p = p; best_a = a;
            }
          } else if (p > best_p) {
            best_p = p; best_a = a;
          }
        }
        dg.best_action = fmt_action(tree.actions[static_cast<size_t>(nd.action_offset + best_a)], nd.pot);
        dg.best_freq_pct = best_p;
        dg.ev_loss_bb = has_ev ? std::max(0.0, best_ev - hero_ev) : 0.0;
        dg.grade = grade_label(dg.ev_loss_bb, dg.hero_freq_pct);
        out_grades.push_back(std::move(dg));
      }

      auto& rvec = (nd.player == 0) ? oop_reach : ip_reach;
      const size_t base = static_cast<size_t>(off + ma) * n;
      for (size_t i = 0; i < n; ++i) rvec[i] *= avg[base + i];
      nid = tree.actions[static_cast<size_t>(nd.action_offset + ma)].child;
    }
    out_exit_nid = nid;
  };

  int32_t flop_exit = 0;
  walk_street("FLOP", flop_s, ftree, flop_avg, flop_evs, active_cards, oop_r, ip_r, pc.stack,
              parse_action_list(flop_acts_s), flop_exit);

  // Turn grading on GPU if hand reached the turn
  auto tcards = parse_cards_ws(turn_s);
  if (tcards.size() == 1 && flop_exit >= 0 && flop_exit < static_cast<int32_t>(ftree.nodes.size()) &&
      ftree.nodes[static_cast<size_t>(flop_exit)].type == solver::NodeType::Showdown && !turn_acts_s.empty()) {
    const auto& fnd = ftree.nodes[static_cast<size_t>(flop_exit)];
    float tpot = fnd.pot;
    float tstack = std::max(0.0f, pc.stack - fnd.invested[0]);
    if (tstack > 0.5f) {
      solver::Card tc = remap_card(tcards[0], perm);
      std::array<solver::Card, 4> tboard = {c_flop[0], c_flop[1], c_flop[2], tc};
      std::vector<float> oop52(1326, 0.0f), ip52(1326, 0.0f);
      for (size_t i = 0; i < active_cards.size(); ++i) {
        int idx52 = colex2(active_cards[i][0], active_cards[i][1]);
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
      gpu.step(100);
      gpu.sync();
      auto ttree = solver::GameTree::build_river(tcfg.turn_cfg);
      auto tavg = gpu.get_turn_average_strategy();
      auto tevs = gpu.compute_turn_action_evs();

      int32_t turn_exit = 0;
      walk_street("TURN", flop_s + " " + turn_s, ttree, tavg, tevs, t_cards, toop, tip, tstack,
                  parse_action_list(turn_acts_s), turn_exit);

      // River grading on CPU if hand reached the river
      auto rcards = parse_cards_ws(river_s);
      if (rcards.size() == 1 && turn_exit >= 0 && turn_exit < static_cast<int32_t>(ttree.nodes.size()) &&
          ttree.nodes[static_cast<size_t>(turn_exit)].type == solver::NodeType::Showdown && !river_acts_s.empty()) {
        const auto& tnd = ttree.nodes[static_cast<size_t>(turn_exit)];
        float rpot = tnd.pot;
        float rstack = std::max(0.0f, tstack - tnd.invested[0]);
        if (rstack > 0.5f) {
          solver::Card rc = remap_card(rcards[0], perm);
          std::array<solver::Card, 5> rboard = {c_flop[0], c_flop[1], c_flop[2], tc, rc};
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
          cpu.step(250);
          auto ravg = cpu.get_average_strategy();
          auto revs = solver::compute_river_action_evs(rtree, rhands, roop, rip, ravg);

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
          walk_street("RIVER", flop_s + " " + turn_s + " " + river_s, rtree, ravg, revs.action_ev, r_cards, roop, rip,
                      rstack, parse_action_list(river_acts_s), riv_exit);
        }
      }
    }
  }

  // Emit JSON
  std::cout << std::fixed << std::setprecision(4);
  std::cout << "{\"ok\":true,\"grades\":[";
  for (size_t i = 0; i < out_grades.size(); ++i) {
    const auto& g = out_grades[i];
    if (i > 0) std::cout << ",";
    std::cout << "{\"decision_idx\":" << g.idx
              << ",\"street\":\"" << g.street << "\""
              << ",\"pot_type\":\"" << g.pot_type << "\""
              << ",\"hero_pos\":\"" << g.hero_pos << "\""
              << ",\"board\":\"" << json_escape(g.board) << "\""
              << ",\"pot_bb\":" << g.pot_bb
              << ",\"stack_bb\":" << g.stack_bb
              << ",\"hero_action\":\"" << json_escape(g.hero_action) << "\""
              << ",\"best_action\":\"" << json_escape(g.best_action) << "\""
              << ",\"hero_freq_pct\":" << g.hero_freq_pct
              << ",\"best_freq_pct\":" << g.best_freq_pct
              << ",\"ev_loss_bb\":" << g.ev_loss_bb
              << ",\"grade\":\"" << g.grade << "\""
              << ",\"node_label\":\"" << json_escape(g.node_label) << "\""
              << ",\"breakdown\":[";
    for (size_t j = 0; j < g.breakdown.size(); ++j) {
      if (j > 0) std::cout << ",";
      std::cout << "{\"label\":\"" << json_escape(std::get<0>(g.breakdown[j])) << "\""
                << ",\"pct\":" << std::get<1>(g.breakdown[j])
                << ",\"ev\":" << std::get<2>(g.breakdown[j]) << "}";
    }
    std::cout << "]}";
  }
  std::cout << "]}\n";
  return 0;
}
