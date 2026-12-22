#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "solver_engine/c_api.h"
#include "solver_engine/semantic_query.hpp"

using Clock = std::chrono::high_resolution_clock;

namespace {

// Minimal, dependency-free JSON field extractors for NDJSON daemon commands.
std::string json_get_string(const std::string& line, const std::string& key,
                            const std::string& def = "") {
  std::string pat = "\"" + key + "\"";
  size_t pos = line.find(pat);
  if (pos == std::string::npos) return def;
  pos = line.find(':', pos + pat.size());
  if (pos == std::string::npos) return def;
  pos = line.find('"', pos + 1);
  if (pos == std::string::npos) return def;
  size_t end = line.find('"', pos + 1);
  if (end == std::string::npos) return def;
  return line.substr(pos + 1, end - pos - 1);
}

double json_get_number(const std::string& line, const std::string& key, double def = 0.0) {
  std::string pat = "\"" + key + "\"";
  size_t pos = line.find(pat);
  if (pos == std::string::npos) return def;
  pos = line.find(':', pos + pat.size());
  if (pos == std::string::npos) return def;
  ++pos;
  while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
  char* end = nullptr;
  double v = std::strtod(line.c_str() + pos, &end);
  return (end != line.c_str() + pos) ? v : def;
}

std::vector<float> json_get_float_array(const std::string& line, const std::string& key) {
  std::vector<float> out;
  std::string pat = "\"" + key + "\"";
  size_t pos = line.find(pat);
  if (pos == std::string::npos) return out;
  pos = line.find('[', pos + pat.size());
  if (pos == std::string::npos) return out;
  size_t end = line.find(']', pos);
  if (end == std::string::npos) return out;
  std::string body = line.substr(pos + 1, end - pos - 1);
  const char* p = body.c_str();
  while (*p) {
    char* nxt = nullptr;
    float v = std::strtof(p, &nxt);
    if (nxt == p) { ++p; continue; }
    out.push_back(v);
    p = nxt;
  }
  return out;
}

void print_semantic_matrix_json(const SeRiverSolver* s, int32_t node_id, uint8_t blockers) {
  SeSemanticCell cells[84];
  int32_t n = se_river_query_semantic_matrix(s, node_id, blockers, cells, 84);
  int32_t na = se_river_node_num_actions(s, node_id);
  std::printf("[");
  for (int32_t i = 0; i < n; ++i) {
    if (i > 0) std::printf(",");
    std::printf("{\"made\":\"%s\",\"combos\":%d,\"ev\":%.2f,\"freqs\":[",
                solver::made_bucket_name(static_cast<solver::MadeBucket>(cells[i].made_bucket)),
                cells[i].combo_count, cells[i].avg_ev);
    for (int32_t a = 0; a < na; ++a) {
      if (a > 0) std::printf(",");
      std::printf("%.4f", cells[i].action_freq[a]);
    }
    std::printf("]}");
  }
  std::printf("]");
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);

  SeRiverSolver* active_river = nullptr;
  SeTurnSolver* active_turn = nullptr;

  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    std::string cmd = json_get_string(line, "cmd");

    if (cmd == "quit" || cmd == "exit") {
      std::printf("{\"ok\":true,\"event\":\"bye\"}\n");
      break;
    }

    if (cmd == "ping") {
      std::printf("{\"ok\":true,\"engine\":\"solver-engine\",\"version\":\"%s\",\"cuda\":%s}\n",
                  se_version(), se_has_cuda() ? "true" : "false");
      continue;
    }

    if (cmd == "solve_river") {
      if (active_river) { se_river_destroy(active_river); active_river = nullptr; }

      std::string vstr = json_get_string(line, "variant", "plo4");
      SeVariant var = (vstr == "nlhe") ? SE_VARIANT_NLHE : SE_VARIANT_PLO4;
      std::string board = json_get_string(line, "board", "AsKd9s6s2h");
      std::string oop = json_get_string(line, "oop", "100%");
      std::string ip = json_get_string(line, "ip", "100%");
      auto bets = json_get_float_array(line, "bets");
      if (bets.empty()) bets = {0.5f, 1.0f};
      std::vector<float> raises = {1.0f};

      SeBetTreeConfig cfg{};
      cfg.initial_pot = static_cast<float>(json_get_number(line, "pot", 100.0));
      cfg.effective_stack = static_cast<float>(json_get_number(line, "stack", 100.0));
      cfg.oop_bet_sizes = bets.data();
      cfg.num_oop_bets = static_cast<int32_t>(bets.size());
      cfg.ip_bet_sizes = bets.data();
      cfg.num_ip_bets = static_cast<int32_t>(bets.size());
      cfg.oop_raise_sizes = raises.data();
      cfg.num_oop_raises = static_cast<int32_t>(raises.size());
      cfg.ip_raise_sizes = raises.data();
      cfg.num_ip_raises = static_cast<int32_t>(raises.size());
      cfg.allin_threshold = 0.67f;
      cfg.add_allin = 1;
      cfg.max_raises = 2;

      int32_t total_iters = static_cast<int32_t>(json_get_number(line, "iters", 150));
      int32_t stream_every = static_cast<int32_t>(json_get_number(line, "stream_every", 50));
      int32_t use_gpu = static_cast<int32_t>(json_get_number(line, "gpu", se_has_cuda()));

      auto t0 = Clock::now();
      active_river = se_river_create(var, board.c_str(), &cfg, oop.c_str(), ip.c_str(), use_gpu);
      if (!active_river) {
        std::printf("{\"ok\":false,\"error\":\"Failed to create river solver\"}\n");
        continue;
      }

      int32_t done = 0;
      SeExploitability exp{};
      while (done < total_iters) {
        int32_t chunk = std::min(stream_every, total_iters - done);
        done = se_river_step(active_river, chunk);
        se_river_exploitability(active_river, &exp);
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        std::printf("{\"event\":\"progress\",\"iter\":%d,\"elapsed_ms\":%.1f,\"exploit_pct\":%.4f}\n",
                    done, ms, exp.exploitability_pct);
      }

      double total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      std::printf("{\"ok\":true,\"event\":\"done\",\"active_combos\":%d,\"action_nodes\":%d,"
                  "\"elapsed_ms\":%.1f,\"oop_br\":%.3f,\"ip_br\":%.3f,\"exploit_pct\":%.4f,"
                  "\"matrix\":",
                  se_river_num_active_combos(active_river),
                  se_river_num_action_nodes(active_river),
                  total_ms, exp.oop_br_ev, exp.ip_br_ev, exp.exploitability_pct);
      print_semantic_matrix_json(active_river, 0, 0);
      std::printf("}\n");
      continue;
    }

    if (cmd == "query_matrix") {
      if (!active_river) {
        std::printf("{\"ok\":false,\"error\":\"No active river solver\"}\n");
        continue;
      }
      int32_t nid = static_cast<int32_t>(json_get_number(line, "node_id", 0));
      uint8_t blk = static_cast<uint8_t>(json_get_number(line, "blockers", 0));
      std::printf("{\"ok\":true,\"node_id\":%d,\"matrix\":", nid);
      print_semantic_matrix_json(active_river, nid, blk);
      std::printf("}\n");
      continue;
    }

    if (cmd == "query_why") {
      if (!active_river) {
        std::printf("{\"ok\":false,\"error\":\"No active river solver\"}\n");
        continue;
      }
      int32_t nid = static_cast<int32_t>(json_get_number(line, "node_id", 0));
      std::string hand = json_get_string(line, "hand");
      int32_t max_n = static_cast<int32_t>(json_get_number(line, "max", 5));
      std::vector<SeWhyNeighbor> out(max_n);
      int32_t cnt = se_river_query_why_diff(active_river, nid, hand.c_str(), out.data(), max_n);
      if (cnt < 0) {
        std::printf("{\"ok\":false,\"error\":\"Invalid hand or node_id\"}\n");
        continue;
      }
      std::printf("{\"ok\":true,\"hand\":\"%s\",\"neighbors\":[", hand.c_str());
      for (int32_t i = 0; i < cnt; ++i) {
        if (i > 0) std::printf(",");
        std::printf("{\"hand\":\"%s\",\"swap\":\"%s\",\"l1\":%.3f,\"ev_delta\":%.2f,\"reason\":\"%s\"}",
                    out[i].hand_str, out[i].swap_desc, out[i].l1_strategy_diff,
                    out[i].ev_delta, out[i].primary_reason);
      }
      std::printf("]}\n");
      continue;
    }

    if (cmd == "node_lock") {
      if (!active_river) {
        std::printf("{\"ok\":false,\"error\":\"No active river solver\"}\n");
        continue;
      }
      int32_t nid = static_cast<int32_t>(json_get_number(line, "node_id", 0));
      std::string rng = json_get_string(line, "range", "100%");
      auto freqs = json_get_float_array(line, "freqs");
      int32_t re_iters = static_cast<int32_t>(json_get_number(line, "iters", 100));
      int32_t locked = se_river_lock_range(active_river, nid, rng.c_str(), freqs.data(),
                                           static_cast<int32_t>(freqs.size()));
      if (locked < 0) {
        std::printf("{\"ok\":false,\"error\":\"Invalid node_lock parameters\"}\n");
        continue;
      }
      se_river_step(active_river, re_iters);
      SeExploitability exp{};
      se_river_exploitability(active_river, &exp);
      std::printf("{\"ok\":true,\"locked_combos\":%d,\"oop_br\":%.3f,\"ip_br\":%.3f,\"exploit_pct\":%.4f}\n",
                  locked, exp.oop_br_ev, exp.ip_br_ev, exp.exploitability_pct);
      continue;
    }

    if (cmd == "solve_turn") {
      if (active_turn) { se_turn_destroy(active_turn); active_turn = nullptr; }
      std::string vstr = json_get_string(line, "variant", "plo4");
      SeVariant var = (vstr == "nlhe") ? SE_VARIANT_NLHE : SE_VARIANT_PLO4;
      std::string board = json_get_string(line, "board", "AsKd9s6s");
      std::string oop = json_get_string(line, "oop", "100%");
      std::string ip = json_get_string(line, "ip", "100%");
      float bet = static_cast<float>(json_get_number(line, "bet", 0.75));
      SeBetTreeConfig cfg{};
      cfg.initial_pot = static_cast<float>(json_get_number(line, "pot", 100.0));
      cfg.effective_stack = static_cast<float>(json_get_number(line, "stack", 150.0));
      cfg.oop_bet_sizes = &bet; cfg.num_oop_bets = 1;
      cfg.ip_bet_sizes = &bet; cfg.num_ip_bets = 1;
      cfg.max_raises = 1; cfg.add_allin = 0;

      int32_t iters = static_cast<int32_t>(json_get_number(line, "iters", 100));
      auto t0 = Clock::now();
      active_turn = se_turn_create(var, board.c_str(), &cfg, &cfg, oop.c_str(), ip.c_str());
      if (!active_turn) {
        std::printf("{\"ok\":false,\"error\":\"Failed to create turn solver\"}\n");
        continue;
      }
      se_turn_step(active_turn, iters);
      SeExploitability exp{};
      se_turn_exploitability(active_turn, &exp);
      double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      std::printf("{\"ok\":true,\"event\":\"done\",\"canon_rivers\":%d,\"elapsed_ms\":%.1f,"
                  "\"oop_br\":%.3f,\"ip_br\":%.3f,\"exploit_pct\":%.4f}\n",
                  se_turn_canonical_rivers(active_turn), ms,
                  exp.oop_br_ev, exp.ip_br_ev, exp.exploitability_pct);
      continue;
    }

    std::printf("{\"ok\":false,\"error\":\"Unknown cmd: %s\"}\n", cmd.c_str());
  }

  if (active_river) se_river_destroy(active_river);
  if (active_turn) se_turn_destroy(active_turn);
  return 0;
}
