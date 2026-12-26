#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "solver_engine/cards.hpp"
#include "solver_engine/flop_solver.hpp"
#include "solver_engine/game_tree.hpp"

using namespace solver;

namespace {

constexpr int kNumPlo4PreflopCombos = 270725;

const std::vector<std::string> kFlopPool50 = {
    "AsKd7c", "AsKhQs", "AsJs5d", "As9c4h", "As6d2s", "AsAh8c", "As7s3s", "AsTc4c",
    "KsQd8h", "KsJc6c", "Ks9d4s", "Ks7h2d", "KsKd5c", "KsTs3h", "Ks8s4s", "Ks5d3c",
    "QsJh9c", "QsTd5s", "Qs8h3d", "Qs6d2d", "QsQh7c", "Qs9s4s", "Qs7c2h", "Qs5s4d",
    "JsTd8h", "Js9s7c", "Js8d5s", "Js6h2c", "JsJd4h", "Js7s3d", "Ts9h7d", "Ts8s6h",
    "Ts7d4c", "Ts5h2s", "TsTc3d", "Ts6s2c", "9s8h6d", "9s7s5c", "9s6d4h", "9s5h2s",
    "9s9d3c", "8s7h5d", "8s6s4c", "8s5d2h", "8s8c3h", "7s6h4d", "7s5s3c", "7s4d2s",
    "6s5h3d", "5s4d2c",
};

Card parse_card2(const std::string& s) {
  static constexpr char kRanks[] = "23456789TJQKA";
  static constexpr char kSuits[] = "cdhs";
  int r = -1, su = -1;
  for (int i = 0; i < 13; ++i) if (kRanks[i] == s[0]) r = i;
  for (int i = 0; i < 4; ++i) if (kSuits[i] == s[1]) su = i;
  if (r < 0 || su < 0) throw std::runtime_error("Bad card: " + s);
  return make_card(r, su);
}

std::string card_to_str2(Card c) {
  static constexpr char kRanks[] = "23456789TJQKA";
  static constexpr char kSuits[] = "cdhs";
  std::string s(2, ' ');
  s[0] = kRanks[card_rank(c)];
  s[1] = kSuits[card_suit(c)];
  return s;
}

std::vector<std::string> generate_1755_canonical_flop_strings() {
  std::vector<std::string> out;
  out.reserve(1755);
  auto push3 = [&](Card c0, Card c1, Card c2) {
    out.push_back(card_to_str2(c0) + card_to_str2(c1) + card_to_str2(c2));
  };
  for (int r0 = 12; r0 >= 0; --r0) {
    for (int r1 = r0; r1 >= 0; --r1) {
      for (int r2 = r1; r2 >= 0; --r2) {
        if (r0 == r1 && r1 == r2) {
          push3(make_card(r0, 3), make_card(r1, 2), make_card(r2, 1));
        } else if (r0 == r1) {
          push3(make_card(r0, 3), make_card(r1, 2), make_card(r2, 3));
          push3(make_card(r0, 3), make_card(r1, 2), make_card(r2, 1));
        } else if (r1 == r2) {
          push3(make_card(r0, 3), make_card(r1, 3), make_card(r2, 2));
          push3(make_card(r0, 3), make_card(r1, 2), make_card(r2, 1));
        } else {
          push3(make_card(r0, 3), make_card(r1, 3), make_card(r2, 3));
          push3(make_card(r0, 3), make_card(r1, 3), make_card(r2, 2));
          push3(make_card(r0, 3), make_card(r1, 2), make_card(r2, 3));
          push3(make_card(r0, 2), make_card(r1, 3), make_card(r2, 3));
          push3(make_card(r0, 3), make_card(r1, 2), make_card(r2, 1));
        }
      }
    }
  }
  return out;
}

std::vector<float> load_plorng(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) throw std::runtime_error("Failed to open .plorng: " + path);
  uint32_t magic = 0, count = 0;
  ifs.read(reinterpret_cast<char*>(&magic), 4);
  ifs.read(reinterpret_cast<char*>(&count), 4);
  if (magic != 0x504C4F34 || count != kNumPlo4PreflopCombos) {
    throw std::runtime_error("Invalid .plorng header in " + path);
  }
  std::vector<float> out(count);
  ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(count * sizeof(float)));
  if (!ifs) throw std::runtime_error("Truncated .plorng: " + path);
  return out;
}

void project_270k_to_211k(const std::array<Card, 3>& board,
                          const std::vector<float>& r270k,
                          std::vector<float>& out211k) {
  out211k.assign(kNumPlo4FlopCombos, 0.0f);
  std::array<Card, 49> loc_to_card{};
  int idx = 0;
  for (int c = 0; c < 52; ++c) {
    if (c == board[0] || c == board[1] || c == board[2]) continue;
    loc_to_card[idx++] = static_cast<Card>(c);
  }
  int f = 0;
  for (int c3 = 3; c3 < 49; ++c3) {
    int g3 = loc_to_card[c3];
    int b3 = choose(g3, 4);
    for (int c2 = 2; c2 < c3; ++c2) {
      int g2 = loc_to_card[c2];
      int b2 = b3 + choose(g2, 3);
      for (int c1 = 1; c1 < c2; ++c1) {
        int g1 = loc_to_card[c1];
        int b1 = b2 + choose(g1, 2);
        for (int c0 = 0; c0 < c1; ++c0) {
          out211k[f++] = r270k[static_cast<size_t>(b1 + loc_to_card[c0])];
        }
      }
    }
  }
}

std::vector<float> parse_pct_list(const std::string& s) {
  std::vector<float> out;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    if (tok.empty()) continue;
    float v = std::stof(tok);
    if (v > 2.5f) v *= 0.01f;  // accept both "33,50,100" and "0.33,0.50,1.00"
    if (v > 0.0f) out.push_back(v);
  }
  return out;
}

std::string action_name(const ActionInfo& a, float pot) {
  switch (a.kind) {
    case ActionInfo::Kind::Fold: return "Fold";
    case ActionInfo::Kind::Check: return "Check";
    case ActionInfo::Kind::Call: return "Call";
    case ActionInfo::Kind::AllIn: return "AllIn";
    case ActionInfo::Kind::Bet: {
      int pct = static_cast<int>(std::round(100.0f * a.amount / std::max(1e-3f, pot)));
      return "Bet_" + std::to_string(pct) + "%";
    }
    case ActionInfo::Kind::Raise: {
      int pct = static_cast<int>(std::round(100.0f * a.amount / std::max(1e-3f, pot)));
      return "Raise_" + std::to_string(pct) + "%";
    }
  }
  return "?";
}

std::string classify_flop_texture8(const std::array<Card, 3>& b) {
  int r[3] = {card_rank(b[0]), card_rank(b[1]), card_rank(b[2])};
  int s[3] = {card_suit(b[0]), card_suit(b[1]), card_suit(b[2])};
  std::sort(r, r + 3);
  bool monotone = (s[0] == s[1] && s[1] == s[2]);
  bool rainbow = (s[0] != s[1] && s[1] != s[2] && s[0] != s[2]);
  bool paired = (r[0] == r[1] || r[1] == r[2]);
  bool straight_poss = (!paired && (r[2] - r[0] <= 4));
  int broadways = (r[0] >= 8) + (r[1] >= 8) + (r[2] >= 8);  // T=8, J=9, Q=10, K=11, A=12
  if (monotone) return "monotone";
  if (paired) return "paired";
  if (straight_poss) return rainbow ? "straight_rb" : "straight_tt";
  if (broadways >= 2) return "broadway";
  if (r[2] == 12) return "ace_high_dry";
  return rainbow ? "mid_low_rb" : "mid_low_tt";
}

struct HeuristicStreetBundle {
  BetTreeConfig flop, turn, river;
};

std::unordered_map<std::string, HeuristicStreetBundle> load_heuristics_tsv(
    const std::string& path, const BetTreeConfig& base_template) {
  std::unordered_map<std::string, HeuristicStreetBundle> out;
  std::ifstream ifs(path);
  if (!ifs) throw std::runtime_error("Failed to open heuristics TSV: " + path);
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.empty() || line[0] == '#') continue;
    // Format: tex\tstreet\tno_donk\tmax_raises\toop_bets\tip_bets\toop_raises\tip_raises
    std::vector<std::string> cols;
    std::stringstream ss(line);
    std::string tok;
    while (std::getline(ss, tok, '\t')) cols.push_back(tok);
    while (cols.size() < 8) cols.push_back("");
    const std::string& tex = cols[0];
    const std::string& st = cols[1];
    auto& bundle = out[tex];
    BetTreeConfig* dst = (st == "flop") ? &bundle.flop : (st == "turn" ? &bundle.turn : &bundle.river);
    *dst = base_template;
    dst->no_donk = (std::stoi(cols[2]) != 0);
    dst->max_raises = std::stoi(cols[3]);
    dst->oop_bet_sizes = parse_pct_list(cols[4]);
    dst->ip_bet_sizes = parse_pct_list(cols[5]);
    dst->oop_raise_sizes = parse_pct_list(cols[6]);
    dst->ip_raise_sizes = parse_pct_list(cols[7]);
    if (st == "flop" && dst->no_donk) dst->oop_bet_sizes.clear();
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::string oop_path, ip_path, heuristics_tsv, out_dir = "/tmp/plo4_postflop_pack";
  float pot_bb = 18.0f, stack_bb = 91.0f;
  float rake_rate = 0.0f, rake_cap = 0.0f, allin_thresh = 0.67f;
  bool add_allin = false;
  bool use_texture_heuristics = false;
  bool no_donk_flop = false;
  bool ev_only = false;
  bool all_1755 = false;
  int num_flops = 50, start_idx = 0, end_idx = -1, max_rivers = 150, iters = 150, num_gpus = 0;

  BetTreeConfig flop_cfg{}, turn_cfg{}, river_cfg{};
  flop_cfg.oop_bet_sizes = {0.33f, 0.50f, 1.00f};
  flop_cfg.ip_bet_sizes = {0.33f, 0.50f, 1.00f};
  flop_cfg.oop_raise_sizes = {0.41f, 1.00f};
  flop_cfg.ip_raise_sizes = {0.41f, 1.00f};
  flop_cfg.max_raises = 3;

  turn_cfg = flop_cfg;
  river_cfg = flop_cfg;
  river_cfg.ip_bet_sizes = {0.50f, 1.00f};
  river_cfg.oop_raise_sizes = {1.00f};
  river_cfg.ip_raise_sizes = {1.00f};

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
      return argv[++i];
    };
    if (a == "--oop") oop_path = next();
    else if (a == "--ip") ip_path = next();
    else if (a == "--out-dir") out_dir = next();
    else if (a == "--pot") pot_bb = std::stof(next());
    else if (a == "--stack") stack_bb = std::stof(next());
    else if (a == "--rake-rate") rake_rate = std::stof(next());
    else if (a == "--rake-cap") rake_cap = std::stof(next());
    else if (a == "--allin-threshold") allin_thresh = std::stof(next());
    else if (a == "--add-allin") add_allin = (std::stoi(next()) != 0);
    else if (a == "--flops") num_flops = std::stoi(next());
    else if (a == "--all-1755") all_1755 = true;
    else if (a == "--start") start_idx = std::stoi(next());
    else if (a == "--end") end_idx = std::stoi(next());
    else if (a == "--max-rivers") max_rivers = std::stoi(next());
    else if (a == "--iters") iters = std::stoi(next());
    else if (a == "--gpus") num_gpus = std::stoi(next());
    else if (a == "--flop-oop-bets") flop_cfg.oop_bet_sizes = parse_pct_list(next());
    else if (a == "--flop-ip-bets") flop_cfg.ip_bet_sizes = parse_pct_list(next());
    else if (a == "--flop-oop-raises") flop_cfg.oop_raise_sizes = parse_pct_list(next());
    else if (a == "--flop-ip-raises") flop_cfg.ip_raise_sizes = parse_pct_list(next());
    else if (a == "--flop-max-raises") flop_cfg.max_raises = std::stoi(next());
    else if (a == "--turn-oop-bets") turn_cfg.oop_bet_sizes = parse_pct_list(next());
    else if (a == "--turn-ip-bets") turn_cfg.ip_bet_sizes = parse_pct_list(next());
    else if (a == "--turn-oop-raises") turn_cfg.oop_raise_sizes = parse_pct_list(next());
    else if (a == "--turn-ip-raises") turn_cfg.ip_raise_sizes = parse_pct_list(next());
    else if (a == "--turn-max-raises") turn_cfg.max_raises = std::stoi(next());
    else if (a == "--river-oop-bets") river_cfg.oop_bet_sizes = parse_pct_list(next());
    else if (a == "--river-ip-bets") river_cfg.ip_bet_sizes = parse_pct_list(next());
    else if (a == "--river-oop-raises") river_cfg.oop_raise_sizes = parse_pct_list(next());
    else if (a == "--river-ip-raises") river_cfg.ip_raise_sizes = parse_pct_list(next());
    else if (a == "--river-max-raises") river_cfg.max_raises = std::stoi(next());
    else if (a == "--no-donk-flop") no_donk_flop = true;
    else if (a == "--no-donk-turn") turn_cfg.no_donk = true;
    else if (a == "--no-donk-river") river_cfg.no_donk = true;
    else if (a == "--texture-heuristics") use_texture_heuristics = true;
    else if (a == "--heuristics-tsv") heuristics_tsv = next();
    else if (a == "--ev-only") ev_only = true;
  }
  if (no_donk_flop) flop_cfg.oop_bet_sizes.clear();

  for (auto* cfg : {&flop_cfg, &turn_cfg, &river_cfg}) {
    cfg->initial_pot = pot_bb;
    cfg->effective_stack = stack_bb;
    cfg->rake_rate = rake_rate;
    cfg->rake_cap = rake_cap;
    cfg->allin_threshold = allin_thresh;
    cfg->add_allin = add_allin;
  }

  std::unordered_map<std::string, HeuristicStreetBundle> heur_map;
  if (!heuristics_tsv.empty()) {
    heur_map = load_heuristics_tsv(heuristics_tsv, flop_cfg);
    use_texture_heuristics = true;
  }

  std::filesystem::create_directories(out_dir);
  auto oop_270k = load_plorng(oop_path);
  auto ip_270k = load_plorng(ip_path);
  GameTree flop_tree = GameTree::build_river(flop_cfg);

  int dev_cnt = 1;
  cudaGetDeviceCount(&dev_cnt);
  if (num_gpus <= 0 || num_gpus > dev_cnt) num_gpus = std::max(1, dev_cnt);

  std::vector<std::string> flop_pool = all_1755 ? generate_1755_canonical_flop_strings() : kFlopPool50;
  int pool_sz = static_cast<int>(flop_pool.size());
  if (end_idx < 0) end_idx = all_1755 ? pool_sz : std::min(num_flops, pool_sz);
  start_idx = std::clamp(start_idx, 0, pool_sz);
  end_idx = std::clamp(end_idx, start_idx, pool_sz);
  num_flops = end_idx - start_idx;

  std::printf("=== PLO4 3-Street Postflop Pack Solver ===\n"
              "Pot=%.1fbb Stack=%.1fbb (SPR %.2f) | Range=[%d,%d) (%d flops, %s) | MaxRiv=%d | Iters=%d | GPUs=%d/%d\n"
              "Flop tree: nodes=%zu action_nodes=%zu edges=%d chance=%zu\n",
              pot_bb, stack_bb, stack_bb / std::max(1e-3f, pot_bb),
              start_idx, end_idx, num_flops, all_1755 ? "1755" : "50",
              max_rivers, iters, num_gpus, dev_cnt,
              flop_tree.nodes.size(), flop_tree.action_nodes.size(),
              flop_tree.total_action_edges, flop_tree.showdown_nodes.size());
  std::fflush(stdout);

  std::atomic<int> next_fi{start_idx};
  std::mutex log_mu;
  std::exception_ptr worker_exc = nullptr;

  auto worker = [&](int gpu_id) {
    try {
      cudaSetDevice(gpu_id);
      std::vector<float> oop_211k, ip_211k, oop_cfv, ip_cfv;
      while (true) {
        int fi = next_fi.fetch_add(1);
        if (fi >= end_idx) break;

        char fname[64];
        if (all_1755) std::snprintf(fname, sizeof(fname), "flop_%04d", fi);
        else std::snprintf(fname, sizeof(fname), "flop_%02d", fi);
        std::string json_path = out_dir + "/" + fname + ".json";
        std::string bin_path = out_dir + "/" + fname + ".plostr";
        std::string ev_path = out_dir + "/" + fname + ".ploev";
        if (ev_only) {
          if (!std::filesystem::exists(bin_path) || std::filesystem::exists(ev_path)) {
            std::lock_guard<std::mutex> lk(log_mu);
            std::printf("[GPU %d] Flop %04d (%s): %s, skipping.\n", gpu_id, fi, flop_pool[fi].c_str(),
                        std::filesystem::exists(ev_path) ? "ploev cached" : "missing plostr");
            std::fflush(stdout);
            continue;
          }
        } else if (std::filesystem::exists(json_path) && std::filesystem::exists(bin_path) && std::filesystem::exists(ev_path)) {
          std::lock_guard<std::mutex> lk(log_mu);
          std::printf("[GPU %d] Flop %04d (%s): already cached, skipping.\n", gpu_id, fi, flop_pool[fi].c_str());
          std::fflush(stdout);
          continue;
        }

        const std::string& bstr = flop_pool[fi];
        std::array<Card, 3> board = {
            parse_card2(bstr.substr(0, 2)),
            parse_card2(bstr.substr(2, 2)),
            parse_card2(bstr.substr(4, 2)),
        };
        project_270k_to_211k(board, oop_270k, oop_211k);
        project_270k_to_211k(board, ip_270k, ip_211k);

        BetTreeConfig loc_flop = flop_cfg, loc_turn = turn_cfg, loc_river = river_cfg;
        std::string tex = "fixed";
        if (use_texture_heuristics) {
          tex = classify_flop_texture8(board);
          auto it = heur_map.find(tex);
          if (it != heur_map.end()) {
            loc_flop = it->second.flop;
            loc_turn = it->second.turn;
            loc_river = it->second.river;
          }
        }
        GameTree loc_flop_tree = GameTree::build_river(loc_flop);

        auto t0 = std::chrono::steady_clock::now();
        CudaPlo4Depth3FlopSolver d3(loc_flop, loc_turn, loc_river, board, oop_211k, ip_211k, max_rivers);
        const size_t vram_b = d3.vram_bytes();
        const int n_act = d3.num_active_flop_combos();

        {
          std::lock_guard<std::mutex> lk(log_mu);
          std::printf("[GPU %d] Solving Flop %02d (%s, %s) | active=%d turns=%d sr/t=%d VRAM=%.2f GB\n",
                      gpu_id, fi, bstr.c_str(), tex.c_str(), n_act, d3.num_canonical_turns(),
                      d3.num_stratified_rivers_per_turn(), static_cast<double>(vram_b) / (1024.0 * 1024.0 * 1024.0));
          std::fflush(stdout);
        }

        if (ev_only) {
          std::ifstream ifs(bin_path, std::ios::binary);
          uint32_t magic = 0, edges = 0, na = 0;
          ifs.read(reinterpret_cast<char*>(&magic), 4);
          ifs.read(reinterpret_cast<char*>(&edges), 4);
          ifs.read(reinterpret_cast<char*>(&na), 4);
          if (!ifs || magic != 0x504C5354u || edges != static_cast<uint32_t>(loc_flop_tree.total_action_edges) ||
              na != static_cast<uint32_t>(n_act)) {
            throw std::runtime_error("plostr header mismatch on " + bin_path);
          }
          ifs.seekg(static_cast<std::streamoff>(na) * 4, std::ios::cur);
          std::vector<float> loaded_avg(static_cast<size_t>(edges) * na);
          ifs.read(reinterpret_cast<char*>(loaded_avg.data()), static_cast<std::streamsize>(loaded_avg.size() * 4));
          d3.set_frozen_flop_strategy(loaded_avg);
          d3.step(iters);
          d3.sync();
          auto action_evs = d3.compute_flop_action_evs();
          std::string tmp_ev = ev_path + ".tmp";
          std::ofstream efs(tmp_ev, std::ios::binary);
          uint32_t emagic = 0x504C4556u;  // "PLEV"
          efs.write(reinterpret_cast<const char*>(&emagic), 4);
          efs.write(reinterpret_cast<const char*>(&edges), 4);
          efs.write(reinterpret_cast<const char*>(&na), 4);
          efs.write(reinterpret_cast<const char*>(action_evs.data()), static_cast<std::streamsize>(action_evs.size() * 4));
          efs.close();
          std::filesystem::rename(tmp_ev, ev_path);
          double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
          std::lock_guard<std::mutex> lk(log_mu);
          std::printf("[GPU %d] DONE EV Flop %02d (%s) in %.1fs | VRAM %.2f GB\n",
                      gpu_id, fi, bstr.c_str(), sec, static_cast<double>(vram_b) / (1024.0 * 1024.0 * 1024.0));
          std::fflush(stdout);
          continue;
        }

        int burn = std::max(1, iters - 10);
        d3.step(burn);
        d3.reset_root_cfv_avg();
        for (int k = 0; k < 5; ++k) {
          d3.step(std::max(1, (iters - burn) / 5));
          d3.eval_frozen_root_cfvs();
        }
        d3.sync();

        auto avg = d3.get_flop_average_strategy();
        auto action_evs = d3.compute_flop_action_evs();
        d3.get_last_root_cfvs(oop_cfv, ip_cfv);
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        // Collect active combo indices + weights for exact range-weighted summaries
        std::vector<int32_t> act_idx;
        act_idx.reserve(n_act);
        double oop_wsum = 0.0, ip_wsum = 0.0;
        double oop_ev_num = 0.0, ip_ev_num = 0.0;
        for (int i = 0; i < kNumPlo4FlopCombos; ++i) {
          if (oop_211k[i] > 0.0f || ip_211k[i] > 0.0f) act_idx.push_back(i);
          oop_wsum += oop_211k[i];
          ip_wsum += ip_211k[i];
          oop_ev_num += static_cast<double>(oop_211k[i]) * oop_cfv[i];
          ip_ev_num += static_cast<double>(ip_211k[i]) * ip_cfv[i];
        }
        // Normalize CFVs by total opponent combos (exact deal-weighted EV in bb)
        // Note: d3 root CFVs are already deal-summed against opponent range; divide by (oop_w * ip_w_avg)
        double oop_ev_raw = (oop_wsum > 0.0 && ip_wsum > 0.0) ? (oop_ev_num / (oop_wsum * ip_wsum / 211876.0)) : 0.0;
        double ip_ev_raw = (oop_wsum > 0.0 && ip_wsum > 0.0) ? (ip_ev_num / (oop_wsum * ip_wsum / 211876.0)) : 0.0;

        // Compute aggregate action frequencies for Root (node 0) and IP-vs-Check (child of Check at node 0)
        auto summarize_node = [&](int32_t nid, const std::vector<float>& reach_211k) {
          const auto& nd = loc_flop_tree.nodes[static_cast<size_t>(nid)];
          int off = loc_flop_tree.node_edge_offset[static_cast<size_t>(nd.action_node_id)];
          std::vector<std::pair<std::string, double>> res;
          double tot = 0.0;
          std::vector<double> sums(nd.num_actions, 0.0);
          for (int k = 0; k < n_act; ++k) {
            double w = reach_211k[static_cast<size_t>(act_idx[k])];
            if (w <= 0.0) continue;
            tot += w;
            for (int a = 0; a < nd.num_actions; ++a) {
              sums[a] += w * avg[static_cast<size_t>(off + a) * n_act + k];
            }
          }
          for (int a = 0; a < nd.num_actions; ++a) {
            const auto& ai = loc_flop_tree.actions[static_cast<size_t>(nd.action_offset + a)];
            double pct = (tot > 0.0) ? (100.0 * sums[a] / tot) : 0.0;
            res.push_back({action_name(ai, nd.pot), pct});
          }
          return res;
        };

        auto root_freqs = summarize_node(0, oop_211k);
        int32_t ip_vs_chk_nid = loc_flop_tree.actions[static_cast<size_t>(loc_flop_tree.nodes[0].action_offset)].child;
        auto ip_vs_chk_freqs = summarize_node(ip_vs_chk_nid, ip_211k);

        // Save binary strategy atomically
        {
          std::string tmp_bin = bin_path + ".tmp";
          std::ofstream ofs(tmp_bin, std::ios::binary);
          uint32_t magic = 0x504C5354;  // "PLST"
          uint32_t edges = static_cast<uint32_t>(loc_flop_tree.total_action_edges);
          uint32_t na = static_cast<uint32_t>(n_act);
          ofs.write(reinterpret_cast<const char*>(&magic), 4);
          ofs.write(reinterpret_cast<const char*>(&edges), 4);
          ofs.write(reinterpret_cast<const char*>(&na), 4);
          ofs.write(reinterpret_cast<const char*>(act_idx.data()), static_cast<std::streamsize>(na * 4));
          ofs.write(reinterpret_cast<const char*>(avg.data()), static_cast<std::streamsize>(avg.size() * 4));
          ofs.close();
          std::filesystem::rename(tmp_bin, bin_path);
        }

        // Save exact flop action EVs atomically
        {
          std::string tmp_ev = ev_path + ".tmp";
          std::ofstream efs(tmp_ev, std::ios::binary);
          uint32_t emagic = 0x504C4556u;  // "PLEV"
          uint32_t edges = static_cast<uint32_t>(loc_flop_tree.total_action_edges);
          uint32_t na = static_cast<uint32_t>(n_act);
          efs.write(reinterpret_cast<const char*>(&emagic), 4);
          efs.write(reinterpret_cast<const char*>(&edges), 4);
          efs.write(reinterpret_cast<const char*>(&na), 4);
          efs.write(reinterpret_cast<const char*>(action_evs.data()), static_cast<std::streamsize>(action_evs.size() * 4));
          efs.close();
          std::filesystem::rename(tmp_ev, ev_path);
        }

        // Save JSON summary atomically
        {
          std::string tmp_json = json_path + ".tmp";
          std::ofstream jf(tmp_json);
          jf << std::fixed << std::setprecision(3);
          jf << "{\n"
             << "  \"flop_idx\": " << fi << ",\n"
             << "  \"board\": \"" << bstr << "\",\n"
             << "  \"texture\": \"" << tex << "\",\n"
             << "  \"active_combos\": " << n_act << ",\n"
             << "  \"vram_gb\": " << (static_cast<double>(vram_b) / (1024.0 * 1024.0 * 1024.0)) << ",\n"
             << "  \"elapsed_s\": " << sec << ",\n"
             << "  \"iters\": " << iters << ",\n"
             << "  \"oop_ev_raw\": " << oop_ev_raw << ",\n"
             << "  \"ip_ev_raw\": " << ip_ev_raw << ",\n"
             << "  \"oop_root\": {";
          for (size_t a = 0; a < root_freqs.size(); ++a) {
            jf << (a ? ", " : "") << "\"" << root_freqs[a].first << "\": " << root_freqs[a].second;
          }
          jf << "},\n  \"ip_vs_check\": {";
          for (size_t a = 0; a < ip_vs_chk_freqs.size(); ++a) {
            jf << (a ? ", " : "") << "\"" << ip_vs_chk_freqs[a].first << "\": " << ip_vs_chk_freqs[a].second;
          }
          jf << "}\n}\n";
          jf.close();
          std::filesystem::rename(tmp_json, json_path);
        }

        {
          std::lock_guard<std::mutex> lk(log_mu);
          std::printf("[GPU %d] DONE Flop %02d (%s) in %.1fs | VRAM %.2f GB | OOP Root:",
                      gpu_id, fi, bstr.c_str(), sec,
                      static_cast<double>(vram_b) / (1024.0 * 1024.0 * 1024.0));
          for (const auto& kv : root_freqs) std::printf(" %s=%.1f%%", kv.first.c_str(), kv.second);
          std::printf("\n");
          std::fflush(stdout);
        }
      }
    } catch (...) {
      std::lock_guard<std::mutex> lk(log_mu);
      if (!worker_exc) worker_exc = std::current_exception();
    }
  };

  std::vector<std::thread> ths;
  for (int g = 0; g < num_gpus; ++g) ths.emplace_back(worker, g);
  for (auto& t : ths) t.join();
  if (worker_exc) std::rethrow_exception(worker_exc);

  std::printf("=== ALL %d FLOPS COMPLETED ===\n", num_flops);
  return 0;
}
