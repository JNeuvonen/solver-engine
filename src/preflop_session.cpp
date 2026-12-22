#include "solver_engine/preflop_session.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>

namespace solver {
namespace {

std::atomic<bool> g_stop_requested{false};

void handle_stop_signal(int) { g_stop_requested.store(true, std::memory_order_relaxed); }

constexpr uint32_t kCkptMagic = 0x50465332u;  // "PFS2"
constexpr uint32_t kCkptVersion = 1;

uint64_t fnv1a_u64(uint64_t h, uint64_t v) noexcept {
  for (int i = 0; i < 8; ++i) {
    h ^= (v >> (i * 8)) & 0xFFu;
    h *= 1099511628211ULL;
  }
  return h;
}

}  // namespace

void PreflopSession::install_signal_handlers() {
  g_stop_requested.store(false, std::memory_order_relaxed);
  std::signal(SIGINT, handle_stop_signal);
  std::signal(SIGTERM, handle_stop_signal);
}

bool PreflopSession::stop_requested() noexcept {
  return g_stop_requested.load(std::memory_order_relaxed);
}

void PreflopSession::clear_stop_request() noexcept {
  g_stop_requested.store(false, std::memory_order_relaxed);
}

uint64_t PreflopSession::compute_tree_hash(const PreflopGameTree& tree, int num_canon_hands) noexcept {
  uint64_t h = 14695981039346656037ULL;
  h = fnv1a_u64(h, static_cast<uint64_t>(num_canon_hands));
  h = fnv1a_u64(h, static_cast<uint64_t>(tree.nodes.size()));
  h = fnv1a_u64(h, static_cast<uint64_t>(tree.total_action_edges));
  for (const auto& n : tree.nodes) {
    h = fnv1a_u64(h, static_cast<uint64_t>(n.type));
    h = fnv1a_u64(h, static_cast<uint64_t>(n.player));
    h = fnv1a_u64(h, static_cast<uint64_t>(std::llround(n.pot * 100.0f)));
    h = fnv1a_u64(h, static_cast<uint64_t>(n.num_actions));
  }
  for (const auto& a : tree.actions) {
    h = fnv1a_u64(h, static_cast<uint64_t>(a.kind));
    h = fnv1a_u64(h, static_cast<uint64_t>(std::llround(a.raise_to * 100.0f)));
    h = fnv1a_u64(h, static_cast<uint64_t>(a.child));
  }
  return h;
}

bool PreflopSession::save_checkpoint(const std::string& path,
                                     const PreflopGameTree& tree,
                                     int num_canon_hands,
                                     int completed_iter,
                                     std::span<const float> regrets,
                                     std::span<const float> cum_strat) {
  const size_t expected = static_cast<size_t>(tree.total_action_edges) * num_canon_hands;
  if (regrets.size() != expected || cum_strat.size() != expected) return false;

  const std::string tmp = path + ".tmp";
  {
    std::ofstream ofs(tmp, std::ios::binary);
    if (!ofs) return false;
    const uint64_t thash = compute_tree_hash(tree, num_canon_hands);
    const int32_t s_iter = completed_iter;
    const int32_t s_e = tree.total_action_edges;
    const int32_t s_c = num_canon_hands;
    ofs.write(reinterpret_cast<const char*>(&kCkptMagic), 4);
    ofs.write(reinterpret_cast<const char*>(&kCkptVersion), 4);
    ofs.write(reinterpret_cast<const char*>(&thash), 8);
    ofs.write(reinterpret_cast<const char*>(&s_iter), 4);
    ofs.write(reinterpret_cast<const char*>(&s_e), 4);
    ofs.write(reinterpret_cast<const char*>(&s_c), 4);
    ofs.write(reinterpret_cast<const char*>(regrets.data()), static_cast<std::streamsize>(expected * 4));
    ofs.write(reinterpret_cast<const char*>(cum_strat.data()), static_cast<std::streamsize>(expected * 4));
    if (!ofs) return false;
  }
  std::filesystem::rename(tmp, path);
  return true;
}

bool PreflopSession::load_checkpoint(const std::string& path,
                                     const PreflopGameTree& tree,
                                     int num_canon_hands,
                                     int& out_completed_iter,
                                     std::vector<float>& regrets,
                                     std::vector<float>& cum_strat) {
  if (!std::filesystem::exists(path)) return false;
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) return false;

  uint32_t magic = 0, ver = 0;
  uint64_t thash = 0;
  int32_t s_iter = 0, s_e = 0, s_c = 0;
  ifs.read(reinterpret_cast<char*>(&magic), 4);
  ifs.read(reinterpret_cast<char*>(&ver), 4);
  ifs.read(reinterpret_cast<char*>(&thash), 8);
  ifs.read(reinterpret_cast<char*>(&s_iter), 4);
  ifs.read(reinterpret_cast<char*>(&s_e), 4);
  ifs.read(reinterpret_cast<char*>(&s_c), 4);
  if (!ifs || magic != kCkptMagic || ver != kCkptVersion) return false;
  if (thash != compute_tree_hash(tree, num_canon_hands)) return false;
  if (s_e != tree.total_action_edges || s_c != num_canon_hands) return false;

  const size_t expected = static_cast<size_t>(s_e) * s_c;
  regrets.resize(expected);
  cum_strat.resize(expected);
  ifs.read(reinterpret_cast<char*>(regrets.data()), static_cast<std::streamsize>(expected * 4));
  ifs.read(reinterpret_cast<char*>(cum_strat.data()), static_cast<std::streamsize>(expected * 4));
  if (!ifs) return false;

  out_completed_iter = s_iter;
  return true;
}

void PreflopSession::compute_average_strategy(const PreflopGameTree& tree,
                                              int num_canon_hands,
                                              std::span<const float> cum_strat,
                                              std::vector<float>& out_avg) {
  out_avg.assign(static_cast<size_t>(tree.total_action_edges) * num_canon_hands, 0.0f);
  for (size_t aid = 0; aid < tree.action_nodes.size(); ++aid) {
    const int na = tree.nodes[tree.action_nodes[aid]].num_actions;
    const int off = tree.node_edge_offset[aid];
    for (int c = 0; c < num_canon_hands; ++c) {
      float sum = 0.0f;
      for (int a = 0; a < na; ++a) sum += cum_strat[static_cast<size_t>(off + a) * num_canon_hands + c];
      for (int a = 0; a < na; ++a) {
        const size_t idx = static_cast<size_t>(off + a) * num_canon_hands + c;
        out_avg[idx] = (sum > 1e-20f) ? (cum_strat[idx] / sum) : (1.0f / static_cast<float>(na));
      }
    }
  }
}

void PreflopSession::propagate_reaches(const PreflopGameTree& tree,
                                       int num_canon_hands,
                                       std::span<const float> strat,
                                       std::vector<std::vector<float>>& out_r0,
                                       std::vector<std::vector<float>>& out_r1) {
  const size_t n_nodes = tree.nodes.size();
  out_r0.assign(n_nodes, std::vector<float>(num_canon_hands, 0.0f));
  out_r1.assign(n_nodes, std::vector<float>(num_canon_hands, 0.0f));
  if (n_nodes == 0) return;
  std::fill(out_r0[0].begin(), out_r0[0].end(), 1.0f);
  std::fill(out_r1[0].begin(), out_r1[0].end(), 1.0f);
  for (size_t aid = 0; aid < tree.action_nodes.size(); ++aid) {
    const int32_t nid = tree.action_nodes[aid];
    const auto& node = tree.nodes[nid];
    const int off = tree.node_edge_offset[aid];
    for (int a = 0; a < node.num_actions; ++a) {
      const int32_t ch = tree.actions[node.action_offset + a].child;
      const float* sp = &strat[static_cast<size_t>(off + a) * num_canon_hands];
      for (int c = 0; c < num_canon_hands; ++c) {
        out_r0[ch][c] = out_r0[nid][c] * ((node.player == 0) ? sp[c] : 1.0f);
        out_r1[ch][c] = out_r1[nid][c] * ((node.player == 1) ? sp[c] : 1.0f);
      }
    }
  }
}

bool PreflopSession::export_ranges_json(const std::string& path,
                                        const PreflopGameTree& tree,
                                        int num_canon_hands,
                                        int completed_iter,
                                        int total_outer_iters,
                                        std::span<const float> avg_strat) {
  std::vector<std::vector<float>> ar0, ar1;
  propagate_reaches(tree, num_canon_hands, avg_strat, ar0, ar1);

  const std::string tmp = path + ".tmp";
  {
    std::ofstream jf(tmp);
    if (!jf) return false;
    jf << "{\n  \"outer_iter\": " << completed_iter << ",\n  \"nodes\": [\n";
    for (size_t aid = 0; aid < tree.action_nodes.size(); ++aid) {
      const int32_t nid = tree.action_nodes[aid];
      const auto& node = tree.nodes[nid];
      const int off = tree.node_edge_offset[aid];
      const auto& hero_reach = (node.player == 0) ? ar0[nid] : ar1[nid];
      jf << "    {\n      \"title\": \"" << node.label << " (" << (node.player == 0 ? "BTN" : "BB") << ")\",\n";
      jf << "      \"subtitle\": \"Outer " << completed_iter << "/" << total_outer_iters << " · Pot "
         << std::fixed << std::setprecision(1) << node.pot << "bb\",\n";
      jf << "      \"reach\": [";
      for (int c = 0; c < num_canon_hands; ++c) {
        if (c > 0) jf << ",";
        jf << std::fixed << std::setprecision(4) << hero_reach[c];
      }
      jf << "],\n      \"actions\": [\n";
      for (int a = 0; a < node.num_actions; ++a) {
        const auto& act = tree.actions[node.action_offset + a];
        const char* kind = (act.kind == PreflopAction::Kind::Fold) ? "Fold" :
                           (act.kind == PreflopAction::Kind::Call) ? "Call" :
                           (act.kind == PreflopAction::Kind::AllIn) ? "AllIn" : "Raise";
        jf << "        {\"kind\": \"" << kind << "\", \"label\": \"" << tree.action_label(act) << "\", \"probs\": [";
        for (int c = 0; c < num_canon_hands; ++c) {
          if (c > 0) jf << ",";
          jf << std::fixed << std::setprecision(4) << avg_strat[static_cast<size_t>(off + a) * num_canon_hands + c];
        }
        jf << "]}" << (a + 1 < node.num_actions ? "," : "") << "\n";
      }
      jf << "      ]\n    }" << (aid + 1 < tree.action_nodes.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    if (!jf) return false;
  }
  std::filesystem::rename(tmp, path);
  return true;
}

PreflopInvariantMetrics PreflopSession::compute_invariants(
    const PreflopGameTree& tree,
    int num_canon_hands,
    std::span<const uint16_t> canon_mult,
    double total_pair_norm,
    const std::vector<std::vector<float>>& cfv0,
    const std::vector<std::vector<float>>& cfv1) {
  PreflopInvariantMetrics m{};
  const size_t n_nodes = tree.nodes.size();
  std::vector<std::vector<float>> br0 = cfv0;
  std::vector<std::vector<float>> br1 = cfv1;

  for (int aid = static_cast<int>(tree.action_nodes.size()) - 1; aid >= 0; --aid) {
    const int32_t nid = tree.action_nodes[aid];
    const auto& node = tree.nodes[nid];
    for (int c = 0; c < num_canon_hands; ++c) {
      if (node.player == 0) {
        float best0 = -std::numeric_limits<float>::infinity();
        float sum1 = 0.0f;
        for (int a = 0; a < node.num_actions; ++a) {
          const int32_t ch = tree.actions[node.action_offset + a].child;
          best0 = std::max(best0, br0[ch][c]);
          sum1 += br1[ch][c];
        }
        br0[nid][c] = best0;
        br1[nid][c] = sum1;
      } else {
        float sum0 = 0.0f;
        float best1 = -std::numeric_limits<float>::infinity();
        for (int a = 0; a < node.num_actions; ++a) {
          const int32_t ch = tree.actions[node.action_offset + a].child;
          sum0 += br0[ch][c];
          best1 = std::max(best1, br1[ch][c]);
        }
        br0[nid][c] = sum0;
        br1[nid][c] = best1;
      }
    }
  }

  if (n_nodes == 0 || total_pair_norm <= 0.0) return m;
  double ev0 = 0.0, ev1 = 0.0, bv0 = 0.0, bv1 = 0.0;
  for (int c = 0; c < num_canon_hands; ++c) {
    const double mult = static_cast<double>(canon_mult[c]);
    ev0 += mult * cfv0[0][c];
    ev1 += mult * cfv1[0][c];
    bv0 += mult * br0[0][c];
    bv1 += mult * br1[0][c];
  }
  m.ev0_bb = ev0 / total_pair_norm;
  m.ev1_bb = ev1 / total_pair_norm;
  m.zero_sum_gap_bb = m.ev0_bb + m.ev1_bb;
  m.br0_bb = bv0 / total_pair_norm;
  m.br1_bb = bv1 / total_pair_norm;
  m.preflop_exploit_bb100 = 50.0 * ((m.br0_bb - m.ev0_bb) + (m.br1_bb - m.ev1_bb));
  return m;
}

}  // namespace solver
