#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "solver_engine/cards.hpp"
#include "solver_engine/game_tree.hpp"
#include "solver_engine/plo4_cache_io.hpp"
#include "solver_engine/river_solver.hpp"
#include "solver_engine/turn_solver.hpp"

using namespace solver;
namespace fs = std::filesystem;

namespace {

constexpr int kNumPlo4PreflopCombos = 270725;
constexpr int kNumPlo4FlopCombos = 211876;
constexpr uint32_t kPlstMagic = 0x504C5354u;  // "PLST"
constexpr uint32_t kPtrnMagic = 0x5054524Eu;  // "PTRN"
constexpr uint32_t kPrivMagic = 0x50524956u;  // "PRIV"

struct PotPreset {
  int pot_type = 5;
  float pot = 18.0f;
  float stack = 91.0f;
  std::string flop_dir;
  std::string oop_rng;
  std::string ip_rng;
  std::string heuristics_tsv;
  BetTreeConfig flop_cfg;
  BetTreeConfig turn_cfg;
  BetTreeConfig river_cfg;
};

PotPreset make_preset(int pt) {
  PotPreset p;
  p.pot_type = pt;
  if (pt == 6) {
    p.pot = 6.0f;
    p.stack = 97.0f;
    p.flop_dir = "/home/jneuv/monker_5k_plo4_srp/solved";
    p.oop_rng = "/home/jneuv/monker_5k_plo4_ranges/SRP_oop_bb.plorng";
    p.ip_rng = "/home/jneuv/monker_5k_plo4_ranges/SRP_ip_btn.plorng";
    p.heuristics_tsv = "/home/jneuv/monker_5k_plo4_ranges/srp_heuristics.tsv";
    p.flop_cfg.initial_pot = p.pot;
    p.flop_cfg.effective_stack = p.stack;
    p.flop_cfg.oop_bet_sizes = {0.33f, 1.00f};
    p.flop_cfg.ip_bet_sizes = {0.75f};
    p.flop_cfg.oop_raise_sizes = {0.75f};
    p.flop_cfg.ip_raise_sizes = {1.00f};
    p.flop_cfg.max_raises = 4;
    p.flop_cfg.add_allin = false;
    p.flop_cfg.allin_threshold = 0.67f;
    p.turn_cfg = p.flop_cfg;
    p.turn_cfg.oop_bet_sizes = {0.30f, 0.50f, 1.00f};
    p.turn_cfg.ip_bet_sizes = {0.30f, 0.50f, 1.00f};
    p.turn_cfg.oop_raise_sizes = {1.00f};
    p.turn_cfg.ip_raise_sizes = {1.00f};
    p.river_cfg = p.turn_cfg;
  } else if (pt == 7) {
    p.pot = 54.0f;
    p.stack = 73.0f;
    p.flop_dir = "/home/jneuv/monker_5k_plo4_4bp/solved";
    p.oop_rng = "/home/jneuv/monker_5k_plo4_ranges/4BP_oop_bb.plorng";
    p.ip_rng = "/home/jneuv/monker_5k_plo4_ranges/4BP_ip_btn.plorng";
    p.flop_cfg.initial_pot = p.pot;
    p.flop_cfg.effective_stack = p.stack;
    p.flop_cfg.oop_bet_sizes = {0.25f, 0.50f, 1.00f};
    p.flop_cfg.ip_bet_sizes = {0.25f, 0.50f, 1.00f};
    p.flop_cfg.oop_raise_sizes = {1.00f};
    p.flop_cfg.ip_raise_sizes = {1.00f};
    p.flop_cfg.max_raises = 4;
    p.flop_cfg.add_allin = false;
    p.flop_cfg.allin_threshold = 0.67f;
    p.turn_cfg = p.flop_cfg;
    p.river_cfg = p.flop_cfg;
  } else {
    p.pot_type = 5;
    p.pot = 18.0f;
    p.stack = 91.0f;
    p.flop_dir = "/home/jneuv/monker_5k_plo4_3bp/solved";
    p.oop_rng = "/home/jneuv/monker_5k_plo4_ranges/3BP_oop_bb.plorng";
    p.ip_rng = "/home/jneuv/monker_5k_plo4_ranges/3BP_ip_btn.plorng";
    p.flop_cfg.initial_pot = p.pot;
    p.flop_cfg.effective_stack = p.stack;
    p.flop_cfg.oop_bet_sizes = {0.33f, 0.50f, 1.00f};
    p.flop_cfg.ip_bet_sizes = {0.33f, 0.50f, 1.00f};
    p.flop_cfg.oop_raise_sizes = {0.41f, 1.00f};
    p.flop_cfg.ip_raise_sizes = {0.41f, 1.00f};
    p.flop_cfg.max_raises = 3;
    p.flop_cfg.add_allin = false;
    p.flop_cfg.allin_threshold = 0.67f;
    p.turn_cfg = p.flop_cfg;
    p.turn_cfg.max_raises = 4;
    p.river_cfg = p.flop_cfg;
    p.river_cfg.ip_bet_sizes = {0.50f, 1.00f};
    p.river_cfg.oop_raise_sizes = {1.00f};
    p.river_cfg.ip_raise_sizes = {1.00f};
    p.river_cfg.max_raises = 4;
  }
  return p;
}

std::string classify_tex8(const std::array<Card, 3>& b) {
  int r[3] = {card_rank(b[0]), card_rank(b[1]), card_rank(b[2])};
  int s[3] = {card_suit(b[0]), card_suit(b[1]), card_suit(b[2])};
  std::sort(r, r + 3);
  bool mono = (s[0] == s[1] && s[1] == s[2]);
  bool rb = (s[0] != s[1] && s[1] != s[2] && s[0] != s[2]);
  bool paired = (r[0] == r[1] || r[1] == r[2]);
  bool str8 = (!paired && (r[2] - r[0] <= 4));
  int bw = (r[0] >= 8) + (r[1] >= 8) + (r[2] >= 8);
  if (mono) return "monotone";
  if (paired) return "paired";
  if (str8) return rb ? "straight_rb" : "straight_tt";
  if (bw >= 2) return "broadway";
  if (r[2] == 12) return "ace_high_dry";
  return rb ? "mid_low_rb" : "mid_low_tt";
}

std::vector<float> parse_pct_csv(const std::string& s) {
  std::vector<float> out;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    if (tok.empty()) continue;
    float v = std::stof(tok);
    if (v > 2.5f) v *= 0.01f;
    if (v > 0.0f) out.push_back(v);
  }
  return out;
}

void apply_heuristics(const std::string& tsv_path, const std::array<Card, 3>& board,
                      BetTreeConfig& fcfg, BetTreeConfig& tcfg, BetTreeConfig& rcfg) {
  if (tsv_path.empty()) return;
  const std::string tex = classify_tex8(board);
  std::ifstream ifs(tsv_path);
  if (!ifs) return;
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::vector<std::string> cols;
    std::stringstream ss(line);
    std::string tok;
    while (std::getline(ss, tok, '\t')) cols.push_back(tok);
    if (cols.size() < 8 || cols[0] != tex) continue;
    BetTreeConfig* dst = (cols[1] == "flop") ? &fcfg : (cols[1] == "turn" ? &tcfg : &rcfg);
    bool nd = (cols[2] == "1");
    dst->max_raises = std::stoi(cols[3]);
    dst->oop_bet_sizes = parse_pct_csv(cols[4]);
    dst->ip_bet_sizes = parse_pct_csv(cols[5]);
    dst->oop_raise_sizes = parse_pct_csv(cols[6]);
    dst->ip_raise_sizes = parse_pct_csv(cols[7]);
    if (cols[1] == "flop") {
      if (nd) dst->oop_bet_sizes.clear();
    } else {
      dst->no_donk = nd;
    }
  }
}

std::vector<float> load_plorng(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) throw std::runtime_error("Cannot open " + path);
  uint32_t magic = 0, cnt = 0;
  ifs.read(reinterpret_cast<char*>(&magic), 4);
  ifs.read(reinterpret_cast<char*>(&cnt), 4);
  if (!ifs || magic != 0x504C4F34u || cnt != kNumPlo4PreflopCombos) {
    throw std::runtime_error("Bad .plorng: " + path);
  }
  std::vector<float> out(cnt);
  ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(cnt * 4));
  return out;
}

std::string parse_board_from_json(const std::string& jp) {
  std::ifstream ifs(jp);
  if (!ifs) return "";
  std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  auto pos = txt.find("\"board\"");
  if (pos == std::string::npos) return "";
  pos = txt.find(':', pos);
  if (pos == std::string::npos) return "";
  auto q1 = txt.find('"', pos);
  if (q1 == std::string::npos) return "";
  auto q2 = txt.find('"', q1 + 1);
  if (q2 == std::string::npos) return "";
  return txt.substr(q1 + 1, q2 - q1 - 1);
}

struct LoadedFlop {
  int fi = 0;
  std::array<Card, 3> board{};
  GameTree tree;
  BetTreeConfig turn_cfg;
  BetTreeConfig river_cfg;
  std::vector<int32_t> act_idx;
  std::vector<float> avg;
  std::vector<std::array<Card, 4>> act_combos;
  std::vector<float> oop_w;
  std::vector<float> ip_w;
};

std::unique_ptr<LoadedFlop> load_flop(const PotPreset& preset, int fi,
                                      const std::vector<float>& oop_270k,
                                      const std::vector<float>& ip_270k) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "flop_%02d", fi);
  std::string bp = preset.flop_dir + "/" + buf + ".plostr";
  std::string jp = preset.flop_dir + "/" + buf + ".json";
  if (!fs::exists(bp) || !fs::exists(jp)) return nullptr;

  std::string bstr = parse_board_from_json(jp);
  if (bstr.size() != 6) return nullptr;

  std::ifstream ifs(bp, std::ios::binary);
  uint32_t magic = 0, edges = 0, na = 0;
  ifs.read(reinterpret_cast<char*>(&magic), 4);
  ifs.read(reinterpret_cast<char*>(&edges), 4);
  ifs.read(reinterpret_cast<char*>(&na), 4);
  if (!ifs || magic != kPlstMagic || na == 0) return nullptr;

  auto fl = std::make_unique<LoadedFlop>();
  fl->fi = fi;
  fl->board = {
      parse_card(std::string_view(bstr.data(), 2)),
      parse_card(std::string_view(bstr.data() + 2, 2)),
      parse_card(std::string_view(bstr.data() + 4, 2)),
  };
  BetTreeConfig fcfg = preset.flop_cfg;
  fl->turn_cfg = preset.turn_cfg;
  fl->river_cfg = preset.river_cfg;
  apply_heuristics(preset.heuristics_tsv, fl->board, fcfg, fl->turn_cfg, fl->river_cfg);
  fl->tree = GameTree::build_river(fcfg);
  if (static_cast<uint32_t>(fl->tree.total_action_edges) != edges) return nullptr;

  fl->act_idx.resize(na);
  fl->avg.resize(static_cast<size_t>(edges) * na);
  ifs.read(reinterpret_cast<char*>(fl->act_idx.data()), static_cast<std::streamsize>(na * 4));
  ifs.read(reinterpret_cast<char*>(fl->avg.data()), static_cast<std::streamsize>(fl->avg.size() * 4));
  if (!ifs) return nullptr;

  std::array<Card, 49> loc{};
  int li = 0;
  for (int c = 0; c < 52; ++c) {
    if (c == fl->board[0] || c == fl->board[1] || c == fl->board[2]) continue;
    loc[static_cast<size_t>(li++)] = static_cast<Card>(c);
  }
  std::vector<std::array<Card, 4>> all_211k(kNumPlo4FlopCombos);
  std::vector<float> oop_211k(kNumPlo4FlopCombos), ip_211k(kNumPlo4FlopCombos);
  int f = 0;
  for (int c3 = 3; c3 < 49; ++c3) {
    int g3 = loc[c3], b3 = choose(g3, 4);
    for (int c2 = 2; c2 < c3; ++c2) {
      int g2 = loc[c2], b2 = b3 + choose(g2, 3);
      for (int c1 = 1; c1 < c2; ++c1) {
        int g1 = loc[c1], b1 = b2 + choose(g1, 2);
        for (int c0 = 0; c0 < c1; ++c0) {
          int g0 = loc[c0];
          size_t gidx = static_cast<size_t>(b1 + g0);
          all_211k[f] = {static_cast<Card>(g0), static_cast<Card>(g1),
                         static_cast<Card>(g2), static_cast<Card>(g3)};
          oop_211k[f] = oop_270k[gidx];
          ip_211k[f] = ip_270k[gidx];
          ++f;
        }
      }
    }
  }
  fl->act_combos.resize(na);
  fl->oop_w.resize(na);
  fl->ip_w.resize(na);
  for (uint32_t k = 0; k < na; ++k) {
    int32_t idx = fl->act_idx[k];
    fl->act_combos[k] = all_211k[static_cast<size_t>(idx)];
    fl->oop_w[k] = oop_211k[static_cast<size_t>(idx)];
    fl->ip_w[k] = ip_211k[static_cast<size_t>(idx)];
  }
  return fl;
}

struct ExitPoint {
  int32_t nid = 0;
  float pot = 0.0f;
  float stack = 0.0f;
  bool ip_was_aggressor = false;
  std::vector<float> oop_r;
  std::vector<float> ip_r;
};

std::vector<ExitPoint> collect_primary_exits(const GameTree& tree, float start_stack,
                                             const std::vector<float>& avg, size_t n,
                                             const std::vector<float>& oop0,
                                             const std::vector<float>& ip0) {
  std::vector<ExitPoint> out;
  std::function<void(int32_t, int, bool, const std::vector<float>&, const std::vector<float>&)> walk =
      [&](int32_t nid, int depth, bool ip_agg, const std::vector<float>& oop_r, const std::vector<float>& ip_r) {
        const auto& nd = tree.nodes[static_cast<size_t>(nid)];
        if (nd.type == NodeType::Showdown) {
          float rem = std::max(0.0f, start_stack - nd.invested[0]);
          if (rem > 0.05f) out.push_back({nid, nd.pot, rem, ip_agg, oop_r, ip_r});
          return;
        }
        if (nd.type != NodeType::Action || depth >= 3) return;
        int off = tree.node_edge_offset[static_cast<size_t>(nd.action_node_id)];
        for (int a = 0; a < nd.num_actions; ++a) {
          const auto& act = tree.actions[static_cast<size_t>(nd.action_offset + a)];
          if (act.kind == ActionInfo::Kind::Fold || act.kind == ActionInfo::Kind::Raise ||
              act.kind == ActionInfo::Kind::AllIn) continue;
          bool next_ip_agg = ip_agg;
          if (act.kind == ActionInfo::Kind::Bet) next_ip_agg = (nd.player == 1);
          std::vector<float> next_oop = oop_r, next_ip = ip_r;
          auto& mod = (nd.player == 0) ? next_oop : next_ip;
          for (size_t i = 0; i < n; ++i) mod[i] *= avg[static_cast<size_t>(off + a) * n + i];
          walk(act.child, depth + 1, next_ip_agg, next_oop, next_ip);
        }
      };
  walk(0, 0, false, oop0, ip0);
  return out;
}

struct SeenSet {
  std::set<std::tuple<int, int, int, int>> turns;
  std::set<std::tuple<int, int, int, int, int, int>> rivers;
};

SeenSet load_seen(const std::string& path) {
  SeenSet s;
  std::ifstream ifs(path);
  if (!ifs) return s;
  std::string line;
  while (std::getline(ifs, line)) {
    std::istringstream iss(line);
    char kind = 0;
    if (!(iss >> kind)) continue;
    if (kind == 'T') {
      int pt, fi, en, tc;
      if (iss >> pt >> fi >> en >> tc) s.turns.insert({pt, fi, en, tc});
    } else if (kind == 'R') {
      int pt, fi, en, tc, tn, rc;
      if (iss >> pt >> fi >> en >> tc >> tn >> rc) s.rivers.insert({pt, fi, en, tc, tn, rc});
    }
  }
  return s;
}

struct SolvedTurnData {
  std::array<Card, 4> board{};
  GameTree tree;
  std::vector<std::array<Card, 4>> act_combos;
  std::vector<float> oop_reach;
  std::vector<float> ip_reach;
  std::vector<float> avg;
  std::vector<float> evs;
  float pot = 0.0f;
  float stack = 0.0f;
};

std::string turn_path(const std::string& dir, int pt, int fi, int exit_nid, int tc) {
  char buf[128];
  std::snprintf(buf, sizeof(buf), "pt%d_f%02d_n%d_t%02d.pturn", pt, fi, exit_nid, tc);
  return dir + "/" + buf;
}

std::string river_path(const std::string& dir, int pt, int fi, int exit_nid, int tc, int tn, int rc) {
  char buf[128];
  std::snprintf(buf, sizeof(buf), "pt%d_f%02d_n%d_t%02d_tn%d_r%02d.priver", pt, fi, exit_nid, tc, tn, rc);
  return dir + "/" + buf;
}

bool save_turn(const std::string& fp, int exit_nid, const SolvedTurnData& sol) {
  return solver::write_pturn_v2(fp, exit_nid, sol.pot, sol.stack, sol.board,
                                sol.act_combos, sol.oop_reach, sol.ip_reach, sol.avg, sol.evs);
}

bool load_turn(const std::string& fp, const BetTreeConfig& base_tcfg, SolvedTurnData& sol) {
  std::ifstream ifs(fp, std::ios::binary);
  if (!ifs) return false;
  uint32_t magic = 0, n_comb = 0, n_edges = 0;
  int32_t exit_nid = 0;
  uint8_t brd[4] = {};
  ifs.read(reinterpret_cast<char*>(&magic), 4);
  ifs.read(reinterpret_cast<char*>(&exit_nid), 4);
  ifs.read(reinterpret_cast<char*>(&sol.pot), 4);
  ifs.read(reinterpret_cast<char*>(&sol.stack), 4);
  ifs.read(reinterpret_cast<char*>(brd), 4);
  ifs.read(reinterpret_cast<char*>(&n_comb), 4);
  ifs.read(reinterpret_cast<char*>(&n_edges), 4);
  if (!ifs || (magic != solver::kMagicPtrnV1 && magic != solver::kMagicPtrnV2) || n_comb == 0 || n_edges == 0) {
    return false;
  }
  BetTreeConfig tcfg = base_tcfg;
  tcfg.initial_pot = sol.pot;
  tcfg.effective_stack = sol.stack;
  sol.tree = GameTree::build_river(tcfg);
  if (static_cast<uint32_t>(sol.tree.total_action_edges) != n_edges) return false;
  sol.board = {brd[0], brd[1], brd[2], brd[3]};
  return solver::read_pturn_payload(ifs, magic, n_comb, n_edges,
                                    sol.act_combos, sol.oop_reach, sol.ip_reach, sol.avg, sol.evs);
}

SolvedTurnData solve_turn(const BetTreeConfig& base_tcfg, const BetTreeConfig& base_rcfg,
                          bool ip_was_aggressor,
                          const std::array<Card, 4>& tboard, float pot, float stack,
                          const std::vector<std::array<Card, 4>>& act_combos,
                          const std::vector<float>& oop_r, const std::vector<float>& ip_r,
                          int iters) {
  std::array<int8_t, 52> c2l{};
  c2l.fill(-1);
  int li = 0;
  for (int c = 0; c < 52; ++c) {
    if (c == tboard[0] || c == tboard[1] || c == tboard[2] || c == tboard[3]) continue;
    c2l[c] = static_cast<int8_t>(li++);
  }
  std::vector<float> oop_full(kNumPlo4TurnCombos, 0.0f);
  std::vector<float> ip_full(kNumPlo4TurnCombos, 0.0f);
  for (size_t i = 0; i < act_combos.size(); ++i) {
    int l[4] = {c2l[act_combos[i][0]], c2l[act_combos[i][1]], c2l[act_combos[i][2]], c2l[act_combos[i][3]]};
    if (l[0] < 0 || l[1] < 0 || l[2] < 0 || l[3] < 0) continue;
    std::sort(l, l + 4);
    int32_t tidx = colex4(l[0], l[1], l[2], l[3]);
    oop_full[static_cast<size_t>(tidx)] = oop_r[i];
    ip_full[static_cast<size_t>(tidx)] = ip_r[i];
  }
  std::vector<float> oop_c, ip_c;
  auto tdata = TurnBoardData::build_compacted(tboard, 4, oop_full, ip_full, oop_c, ip_c);

  TurnTreeConfig tcfg;
  tcfg.turn_cfg = base_tcfg;
  tcfg.turn_cfg.initial_pot = pot;
  tcfg.turn_cfg.effective_stack = stack;
  tcfg.turn_cfg.max_raises = 4;
  if (tcfg.turn_cfg.no_donk && ip_was_aggressor) tcfg.turn_cfg.oop_bet_sizes.clear();
  tcfg.river_cfg = base_rcfg;
  tcfg.river_cfg.initial_pot = pot;
  tcfg.river_cfg.effective_stack = stack;

  std::unique_ptr<CudaTurnSolver> gpu;
  auto try_alloc = [&]() {
    try {
      gpu = std::make_unique<CudaTurnSolver>(tcfg, tdata, oop_c, ip_c);
      return true;
    } catch (...) {
      gpu.reset();
      return false;
    }
  };
  if (!try_alloc()) {
    // Keep Turn max_raises = 4 always; only simplify River lookahead if VRAM tight
    tcfg.river_cfg.oop_bet_sizes = {0.50f, 1.00f};
    tcfg.river_cfg.ip_bet_sizes = {0.50f, 1.00f};
    tcfg.river_cfg.max_raises = 2;
    if (!try_alloc()) {
      tcfg.river_cfg.oop_bet_sizes = {1.00f};
      tcfg.river_cfg.ip_bet_sizes = {1.00f};
      tcfg.river_cfg.max_raises = 1;
      gpu = std::make_unique<CudaTurnSolver>(tcfg, tdata, oop_c, ip_c);
    }
  }
  gpu->step(iters);
  gpu->sync();

  SolvedTurnData sol;
  sol.board = tboard;
  sol.pot = pot;
  sol.stack = stack;
  sol.tree = GameTree::build_river(tcfg.turn_cfg);
  sol.avg = gpu->get_turn_average_strategy();
  sol.evs = gpu->compute_turn_action_evs();
  sol.oop_reach = std::move(oop_c);
  sol.ip_reach = std::move(ip_c);
  sol.act_combos.resize(static_cast<size_t>(tdata.num_turn_combos));
  for (int i = 0; i < tdata.num_turn_combos; ++i) {
    uint32_t pk = tdata.turn_packed[static_cast<size_t>(i)];
    sol.act_combos[static_cast<size_t>(i)] = {
        tdata.local_to_card[pk & 0xFF],
        tdata.local_to_card[(pk >> 8) & 0xFF],
        tdata.local_to_card[(pk >> 16) & 0xFF],
        tdata.local_to_card[(pk >> 24) & 0xFF],
    };
  }
  return sol;
}

bool solve_and_save_river(const std::string& fp, const BetTreeConfig& base_rcfg,
                          bool ip_was_aggressor,
                          int flop_exit_nid, int turn_exit_nid,
                          const std::array<Card, 5>& rboard, float pot, float stack,
                          const std::vector<std::array<Card, 4>>& act_combos,
                          const std::vector<float>& oop_r, const std::vector<float>& ip_r) {
  auto rtbl = RiverBoardTable::build(rboard);
  auto full_hands = build_plo4_river_hands(rtbl);
  std::vector<float> oop_sorted(static_cast<size_t>(full_hands.num_combos), 0.0f);
  std::vector<float> ip_sorted(static_cast<size_t>(full_hands.num_combos), 0.0f);
  for (size_t i = 0; i < act_combos.size(); ++i) {
    int l[4] = {rtbl.card_to_local[act_combos[i][0]], rtbl.card_to_local[act_combos[i][1]],
                rtbl.card_to_local[act_combos[i][2]], rtbl.card_to_local[act_combos[i][3]]};
    if (l[0] < 0 || l[1] < 0 || l[2] < 0 || l[3] < 0) continue;
    std::sort(l, l + 4);
    int32_t si = full_hands.combo_to_sorted[static_cast<size_t>(colex4(l[0], l[1], l[2], l[3]))];
    oop_sorted[static_cast<size_t>(si)] = oop_r[i];
    ip_sorted[static_cast<size_t>(si)] = ip_r[i];
  }
  auto comp = compact_river_hands(full_hands, oop_sorted, ip_sorted);
  if (comp.hands.num_combos == 0) return false;

  BetTreeConfig rcfg = base_rcfg;
  rcfg.initial_pot = pot;
  rcfg.effective_stack = stack;
  if (rcfg.no_donk && ip_was_aggressor) rcfg.oop_bet_sizes.clear();
  auto rtree = GameTree::build_river(rcfg);

  std::vector<float> avg;
  try {
    CudaRiverSolver gpu(rtree, comp.hands, comp.oop_compact, comp.ip_compact);
    gpu.step(100);
    gpu.sync();
    avg = gpu.get_average_strategy();
  } catch (...) {
    CpuRiverSolver cpu(rtree, comp.hands, comp.oop_compact, comp.ip_compact);
    cpu.step(70);
    avg = cpu.get_average_strategy();
  }
  auto rev = compute_river_action_evs(rtree, comp.hands, comp.oop_compact, comp.ip_compact, avg);

  std::vector<std::array<Card, 4>> r_combos(static_cast<size_t>(comp.hands.num_combos));
  for (int i = 0; i < comp.hands.num_combos; ++i) {
    uint32_t pk = comp.hands.sorted_packed[static_cast<size_t>(i)];
    r_combos[static_cast<size_t>(i)] = {
        rtbl.local_to_card[pk & 0xFF],
        rtbl.local_to_card[(pk >> 8) & 0xFF],
        rtbl.local_to_card[(pk >> 16) & 0xFF],
        rtbl.local_to_card[(pk >> 24) & 0xFF],
    };
  }

  return solver::write_priver_v2(fp, flop_exit_nid, turn_exit_nid, pot, stack, rboard,
                                 r_combos, comp.oop_compact, comp.ip_compact, avg, rev.action_ev);
}

void ensure_rivers_for_turn(int gpu_id, std::mutex& log_mu, const std::string& cache_dir,
                            int pot_type, const BetTreeConfig& base_rcfg,
                            int fi, int flop_exit_nid, const SolvedTurnData& tsol,
                            const SeenSet& seen, int target_rivers, std::mt19937& rng) {
  auto texits = collect_primary_exits(tsol.tree, tsol.stack, tsol.avg, tsol.act_combos.size(),
                                      tsol.oop_reach, tsol.ip_reach);
  int tc = tsol.board[3];
  for (const auto& te : texits) {
    std::set<int> existing;
    int unseen = 0;
    for (int rc = 0; rc < 52; ++rc) {
      if (rc == tsol.board[0] || rc == tsol.board[1] || rc == tsol.board[2] || rc == tc) continue;
      std::string rp = river_path(cache_dir, pot_type, fi, flop_exit_nid, tc, te.nid, rc);
      if (fs::exists(rp)) {
        existing.insert(rc);
        if (!seen.rivers.count({pot_type, fi, flop_exit_nid, tc, te.nid, rc})) ++unseen;
      }
    }
    while (unseen < target_rivers) {
      std::vector<int> cands;
      for (int rc = 0; rc < 52; ++rc) {
        if (rc == tsol.board[0] || rc == tsol.board[1] || rc == tsol.board[2] || rc == tc) continue;
        if (existing.count(rc)) continue;
        cands.push_back(rc);
      }
      if (cands.empty()) break;
      int rc = cands[std::uniform_int_distribution<size_t>(0, cands.size() - 1)(rng)];
      existing.insert(rc);
      std::array<Card, 5> rb = {tsol.board[0], tsol.board[1], tsol.board[2], static_cast<Card>(tc), static_cast<Card>(rc)};
      std::string rp = river_path(cache_dir, pot_type, fi, flop_exit_nid, tc, te.nid, rc);
      auto t0 = std::chrono::steady_clock::now();
      if (solve_and_save_river(rp, base_rcfg, te.ip_was_aggressor, flop_exit_nid, te.nid, rb, te.pot, te.stack,
                               tsol.act_combos, te.oop_r, te.ip_r)) {
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        {
          std::lock_guard<std::mutex> lk(log_mu);
          std::printf("[GPU %d] river pt%d f%02d n%d t%02d tn%d r%02d (%s) in %.2fs\n",
                      gpu_id, pot_type, fi, flop_exit_nid, tc, te.nid, rc,
                      card_to_str(static_cast<Card>(rc)).c_str(), dt);
          std::fflush(stdout);
        }
        ++unseen;
      } else {
        break;
      }
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  int pot_type = 5;
  int target_turns = 2;
  int target_rivers = 2;
  int turn_iters = 35;
  int max_flops = 50;
  int num_gpus = 1;
  bool oneshot = false;
  std::string flop_dir_ov, oop_ov, ip_ov, heur_ov, out_dir_ov;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--pot" && i + 1 < argc) pot_type = std::stoi(argv[++i]);
    else if (a == "--turns" && i + 1 < argc) target_turns = std::stoi(argv[++i]);
    else if (a == "--rivers" && i + 1 < argc) target_rivers = std::stoi(argv[++i]);
    else if (a == "--iters" && i + 1 < argc) turn_iters = std::stoi(argv[++i]);
    else if (a == "--max-flops" && i + 1 < argc) max_flops = std::stoi(argv[++i]);
    else if (a == "--gpus" && i + 1 < argc) num_gpus = std::stoi(argv[++i]);
    else if (a == "--oneshot") oneshot = true;
    else if (a == "--flop-dir" && i + 1 < argc) flop_dir_ov = argv[++i];
    else if (a == "--oop" && i + 1 < argc) oop_ov = argv[++i];
    else if (a == "--ip" && i + 1 < argc) ip_ov = argv[++i];
    else if (a == "--heuristics-tsv" && i + 1 < argc) heur_ov = argv[++i];
    else if (a == "--out-dir" && i + 1 < argc) out_dir_ov = argv[++i];
  }

  const char* home = std::getenv("HOME");
  std::string root_dir = out_dir_ov.empty()
                             ? (std::string(home ? home : "/tmp") + "/.cache/solver-studio/plo4_turn_cache")
                             : out_dir_ov;
  std::string seen_path = root_dir + "/seen.txt";
  fs::create_directories(root_dir);

  PotPreset preset = make_preset(pot_type);
  if (!flop_dir_ov.empty()) preset.flop_dir = flop_dir_ov;
  if (!oop_ov.empty()) preset.oop_rng = oop_ov;
  if (!ip_ov.empty()) preset.ip_rng = ip_ov;
  if (!heur_ov.empty()) preset.heuristics_tsv = heur_ov;

  auto oop_270k = load_plorng(preset.oop_rng);
  auto ip_270k = load_plorng(preset.ip_rng);

  int dev_cnt = 1;
  cudaGetDeviceCount(&dev_cnt);
  if (num_gpus <= 0 || num_gpus > dev_cnt) num_gpus = std::max(1, dev_cnt);

  std::printf("=== PLO4 Cache Daemon | pt=%d target=%d turns, %d rivers, iters=%d, flops=%d, gpus=%d/%d, oneshot=%d | out=%s ===\n",
              preset.pot_type, target_turns, target_rivers, turn_iters, max_flops, num_gpus, dev_cnt,
              oneshot ? 1 : 0, root_dir.c_str());
  std::fflush(stdout);

  std::mutex log_mu;
  while (true) {
    std::atomic<int> next_fi{0};
    std::atomic<bool> did_work{false};

    auto worker = [&](int gpu_id) {
      cudaSetDevice(gpu_id);
      std::mt19937 rng(std::random_device{}() ^ static_cast<uint32_t>(gpu_id * 2654435761u));
      while (true) {
        int fi = next_fi.fetch_add(1);
        if (fi >= max_flops) break;
        auto fl = load_flop(preset, fi, oop_270k, ip_270k);
        if (!fl) continue;
        auto exits = collect_primary_exits(fl->tree, preset.stack, fl->avg, fl->act_combos.size(), fl->oop_w, fl->ip_w);

        for (int wave = 1; wave <= target_turns; ++wave) {
          for (const auto& ex : exits) {
            auto seen = load_seen(seen_path);
            std::vector<int> unseen_tcs;
            std::set<int> existing;
            for (int tc = 0; tc < 52; ++tc) {
              if (tc == fl->board[0] || tc == fl->board[1] || tc == fl->board[2]) continue;
              std::string tp = turn_path(root_dir, preset.pot_type, fi, ex.nid, tc);
              if (fs::exists(tp)) {
                existing.insert(tc);
                if (!seen.turns.count({preset.pot_type, fi, ex.nid, tc})) unseen_tcs.push_back(tc);
              }
            }
            for (int tc : unseen_tcs) {
              SolvedTurnData tsol;
              BetTreeConfig tc_cfg = fl->turn_cfg;
              tc_cfg.max_raises = 4;
              if (tc_cfg.no_donk && ex.ip_was_aggressor) tc_cfg.oop_bet_sizes.clear();
              if (load_turn(turn_path(root_dir, preset.pot_type, fi, ex.nid, tc), tc_cfg, tsol)) {
                ensure_rivers_for_turn(gpu_id, log_mu, root_dir, preset.pot_type, fl->river_cfg,
                                       fi, ex.nid, tsol, seen, target_rivers, rng);
              }
            }
            if (static_cast<int>(unseen_tcs.size()) >= wave) continue;

            std::vector<int> cands;
            for (int tc = 0; tc < 52; ++tc) {
              if (tc == fl->board[0] || tc == fl->board[1] || tc == fl->board[2]) continue;
              if (existing.count(tc)) continue;
              cands.push_back(tc);
            }
            if (cands.empty()) continue;

            int tc = cands[std::uniform_int_distribution<size_t>(0, cands.size() - 1)(rng)];
            std::array<Card, 4> tb = {fl->board[0], fl->board[1], fl->board[2], static_cast<Card>(tc)};
            auto t0 = std::chrono::steady_clock::now();
            try {
              auto tsol = solve_turn(fl->turn_cfg, fl->river_cfg, ex.ip_was_aggressor, tb, ex.pot, ex.stack,
                                     fl->act_combos, ex.oop_r, ex.ip_r, turn_iters);
              std::string tp = turn_path(root_dir, preset.pot_type, fi, ex.nid, tc);
              if (save_turn(tp, ex.nid, tsol)) {
                double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                {
                  std::lock_guard<std::mutex> lk(log_mu);
                  std::printf("[GPU %d] TURN pt%d f%02d (%s%s%s) n%d t%02d (%s) in %.2fs | active=%zu\n",
                              gpu_id, preset.pot_type, fi,
                              card_to_str(fl->board[0]).c_str(),
                              card_to_str(fl->board[1]).c_str(),
                              card_to_str(fl->board[2]).c_str(),
                              ex.nid, tc, card_to_str(static_cast<Card>(tc)).c_str(), dt,
                              tsol.act_combos.size());
                  std::fflush(stdout);
                }
                did_work.store(true);
                ensure_rivers_for_turn(gpu_id, log_mu, root_dir, preset.pot_type, fl->river_cfg,
                                       fi, ex.nid, tsol, seen, target_rivers, rng);
              }
            } catch (const std::exception& e) {
              std::lock_guard<std::mutex> lk(log_mu);
              std::fprintf(stderr, "[GPU %d] ERROR pt%d f%02d n%d t%02d: %s\n",
                           gpu_id, preset.pot_type, fi, ex.nid, tc, e.what());
            }
          }
        }
      }
    };

    std::vector<std::thread> ths;
    for (int g = 0; g < num_gpus; ++g) ths.emplace_back(worker, g);
    for (auto& t : ths) t.join();

    if (oneshot) {
      std::printf("=== ONESHOT COMPLETE (pt=%d) ===\n", preset.pot_type);
      break;
    }
    if (!did_work.load()) {
      std::this_thread::sleep_for(std::chrono::seconds(5));
    }
  }
  return 0;
}
