#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "solver_engine/preflop_solver.hpp"

namespace {

void save_range_bin(const std::string& path, const std::vector<float>& r270k) {
  std::ofstream ofs(path, std::ios::binary);
  uint32_t magic = 0x504C4F34;  // "PLO4"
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

}  // namespace

int main() {
  using namespace solver;

  PreflopTreeConfig cfg;
  cfg.sb = 0.5f;
  cfg.bb = 1.0f;
  cfg.effective_stack = 100.0f;
  cfg.open_size = 3.0f;
  cfg.allow_limp = true;
  cfg.rake_rate = 0.05f;
  cfg.rake_cap = 3.0f;
  cfg.num_board_samples = 64;
  cfg.ip_realization_bonus = 0.045f;

  std::printf("=== HU PLO4 100bb GPU Preflop Solver (RTX 5070 Ti) ===\n");
  auto t0 = std::chrono::steady_clock::now();
  CudaPlo4PreflopSolver solver(cfg);
  double build_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();

  const auto& iso = solver.iso_map();
  const auto& tree = solver.tree();
  std::printf("Canonical preflop hands: %d (exact S4 Burnside = 16432)\n", iso.num_canonical);
  std::printf("Preflop tree: %zu action nodes, %zu fold, %zu postflop/allin | VRAM: %.1f MB | Build: %.0f ms\n\n",
              tree.action_nodes.size(), tree.fold_nodes.size(), tree.showdown_nodes.size(),
              static_cast<double>(solver.vram_bytes()) / (1024.0 * 1024.0), build_ms);

  auto ts = std::chrono::steady_clock::now();
  const int total_iters = 160;
  for (int step = 40; step <= total_iters; step += 40) {
    solver.step(40);
    solver.sync();
    double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - ts)
                    .count();
    auto avg = solver.get_canonical_average_strategy();
    const auto& root = tree.nodes[0];
    std::printf("[Iter %3d | %6.0f ms] BTN Root:", step, ms);
    for (int a = 0; a < root.num_actions; ++a) {
      double num = 0.0, den = 0.0;
      for (int c = 0; c < kNumPlo4CanonicalHands; ++c) {
        double m = iso.canon_mult[static_cast<size_t>(c)];
        num += m * avg[static_cast<size_t>(a) * kNumPlo4CanonicalHands + c];
        den += m;
      }
      const auto& act = tree.actions[static_cast<size_t>(root.action_offset + a)];
      std::printf("  %s %.1f%%", tree.action_label(act).c_str(), 100.0 * num / den);
    }
    std::printf("\n");
  }

  // Print full node-by-node strategy breakdown
  std::printf("\n--- Solved HU PLO4 100bb Preflop Frequencies ---\n");
  auto avg = solver.get_canonical_average_strategy();
  for (size_t aid = 0; aid < tree.action_nodes.size(); ++aid) {
    int32_t nid = tree.action_nodes[aid];
    const auto& node = tree.nodes[static_cast<size_t>(nid)];
    std::printf("  %-14s (%s):", node.label.c_str(), node.player == 0 ? "BTN" : "BB ");
    for (int a = 0; a < node.num_actions; ++a) {
      auto r270 = solver.extract_node_action_range_270k(static_cast<int32_t>(aid), a);
      const auto& act = tree.actions[static_cast<size_t>(node.action_offset + a)];
      std::printf("  %-13s %5.1f%%", tree.action_label(act).c_str(), range_pct(r270));
    }
    std::printf("\n");
  }

  // Export solved SRP, 3BP, 4BP 270,725-combo ranges to disk!
  std::filesystem::create_directories("/home/jneuv/code/solver-engine/preflop_ranges/hu_plo4_100bb");
  std::printf("\n--- Exporting Solved Postflop Entry Ranges (270,725 combos) ---\n");
  for (int32_t snid : tree.showdown_nodes) {
    const auto& node = tree.nodes[static_cast<size_t>(snid)];
    if (node.type != PreflopNodeType::PostflopEntry) continue;
    std::vector<float> oop_bb, ip_btn;
    solver.extract_postflop_ranges_270k(snid, oop_bb, ip_btn);
    std::string dir = "/home/jneuv/code/solver-engine/preflop_ranges/hu_plo4_100bb/";
    save_range_bin(dir + node.label + "_oop_bb.plorng", oop_bb);
    save_range_bin(dir + node.label + "_ip_btn.plorng", ip_btn);
    std::printf("  %-12s (Pot %4.1fbb): OOP(BB) = %5.1f%% | IP(BTN) = %5.1f%% -> saved .plorng\n",
                node.label.c_str(), node.pot, range_pct(oop_bb), range_pct(ip_btn));
  }
  return 0;
}
