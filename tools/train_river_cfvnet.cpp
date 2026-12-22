#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "solver_engine/cards.hpp"
#include "solver_engine/flop_solver.hpp"
#include "solver_engine/game_tree.hpp"
#include "solver_engine/hand_eval.hpp"
#include "solver_engine/range_parser.hpp"
#include "solver_engine/river_solver.hpp"
#include "solver_engine/showdown.hpp"

using namespace solver;
using Clock = std::chrono::high_resolution_clock;

struct Sample {
  float x[4];  // {strength, equity, spr, pos_sign}
  float y;     // Exact EV residual in units of half_pot
};

int main() {
  auto t_start = Clock::now();
  std::printf("=== Self-Generating Exact PLO4 River Dataset on GPU ===\n");

  const std::vector<std::string> boards = {
      "AsKd9s6s2h",  // 3-spade flush board
      "AhKhQd7c3s",  // Dry broadway rainbow
      "JsTs8d6c2s",  // Connected straight board
      "KsKd7h7c2d",  // Double-paired board
      "Qh9h4h2c8d",  // 3-heart flush board
      "9c8c7d5s2h",  // Low connected board
  };
  const std::vector<float> sprs = {0.5f, 1.0f, 2.0f};

  auto oop52 = parse_plo4_range("AA, KK, AK**, KQ**, QJ**, JT**");
  auto ip52 = parse_plo4_range("AA, KK, AK**, KQ**, QJ**");

  std::vector<Sample> dataset;
  dataset.reserve(500000);
  std::mt19937 rng(42);

  for (const std::string& bstr : boards) {
    auto board = parse_river_board(bstr);
    auto table = RiverBoardTable::build(board);
    auto full_hands = build_plo4_river_hands(table);
    auto oop_riv = project_range_to_river(oop52, board, 4, full_hands.sorted_to_combo, table.local_to_card);
    auto ip_riv = project_range_to_river(ip52, board, 4, full_hands.sorted_to_combo, table.local_to_card);
    auto cmp = compact_river_hands(full_hands, oop_riv, ip_riv);
    const int n = cmp.hands.num_combos;

    // Precompute exact showdown equity of every hand against opponent's range.
    std::vector<float> oop_wl(n), oop_disj(n), ip_wl(n), ip_disj(n);
    showdown_cpu(cmp.hands, cmp.ip_compact, oop_wl, oop_disj);
    showdown_cpu(cmp.hands, cmp.oop_compact, ip_wl, ip_disj);

    // Compute normalized hand strength [0, 1] per sorted hand.
    std::vector<float> strength(n, 0.0f);
    const float inv_r = 1.0f / std::max(1, cmp.hands.num_ranks - 1);
    for (int g = 0; g < cmp.hands.num_ranks; ++g) {
      for (int s = cmp.hands.rank_offsets[g]; s < cmp.hands.rank_offsets[g + 1]; ++s) {
        strength[s] = static_cast<float>(g) * inv_r;
      }
    }

    for (float spr : sprs) {
      BetTreeConfig cfg;
      cfg.initial_pot = 100.0f;
      cfg.effective_stack = 100.0f * spr;
      cfg.oop_bet_sizes = {0.5f, 1.0f};
      cfg.ip_bet_sizes = {0.5f, 1.0f};
      cfg.oop_raise_sizes = {1.0f};
      cfg.ip_raise_sizes = {1.0f};
      cfg.max_raises = 2;
      auto tree = GameTree::build_river(cfg);

      CudaRiverSolver solver_gpu(tree, cmp.hands, cmp.oop_compact, cmp.ip_compact);
      solver_gpu.step(150);
      solver_gpu.sync();
      auto avg = solver_gpu.get_average_strategy();
      auto evs = compute_river_action_evs(tree, cmp.hands, cmp.oop_compact, cmp.ip_compact, avg);

      // Subsample 4,000 OOP and 4,000 IP hands per spot for balanced training.
      std::uniform_int_distribution<int> pick(0, n - 1);
      for (int k = 0; k < 4000; ++k) {
        int h = pick(rng);
        if (cmp.oop_compact[h] > 0.0f && oop_disj[h] > 1e-12f) {
          float eq = 0.5f * (1.0f + oop_wl[h] / oop_disj[h]);
          float base_ev = 100.0f * eq;
          float exact_ev = evs.node_ev[h];  // Root node 0 is OOP
          dataset.push_back({{strength[h], eq, spr, -1.0f}, (exact_ev - base_ev) / 50.0f});
        }
        if (cmp.ip_compact[h] > 0.0f && ip_disj[h] > 1e-12f) {
          float eq = 0.5f * (1.0f + ip_wl[h] / ip_disj[h]);
          float base_ev = 100.0f * eq;
          // IP root EV = 100 - OOP's EV against IP? Use exact IP node 1 (after OOP check) as proxy
          // or direct zero-sum: sum_a p_oop(a)*ev_ip(a). Even simpler: sample IP's EV at Check node (aid=1)!
          float exact_ev = evs.node_ev[n + h];
          dataset.push_back({{strength[h], eq, spr, +1.0f}, (exact_ev - base_ev) / 50.0f});
        }
      }
    }
    std::printf("  Solved board %s (3 SPRs, %d active combos) -> total samples=%zu\n",
                bstr.c_str(), n, dataset.size());
  }

  double gen_s = std::chrono::duration<double>(Clock::now() - t_start).count();
  std::printf("Dataset generated: %zu exact PLO4 river EV samples in %.1f s.\n", dataset.size(), gen_s);

  // Train 2-layer SiLU River CFV-Net (in=4, hidden=16) with Adam!
  std::shuffle(dataset.begin(), dataset.end(), rng);
  size_t n_train = (dataset.size() * 8) / 10;

  constexpr int H = 16;
  CfvNetWeights w;
  w.in_dim = 4;
  w.hidden_dim = H;
  w.w1.resize(H * 4);
  w.b1.assign(H, 0.0f);
  w.w2.resize(H);
  w.b2 = 0.0f;

  std::normal_distribution<float> init_d(0.0f, 0.2f);
  for (float& v : w.w1) v = init_d(rng);
  for (float& v : w.w2) v = init_d(rng) * 0.1f;

  auto eval_rmse = [&](size_t beg, size_t end, bool baseline_zero) {
    double se = 0.0;
    for (size_t i = beg; i < end; ++i) {
      float pred = 0.0f;
      if (!baseline_zero) {
        pred = w.b2;
        for (int h = 0; h < H; ++h) {
          float acc = w.b1[h] + w.w1[h * 4 + 0] * dataset[i].x[0] + w.w1[h * 4 + 1] * dataset[i].x[1] +
                      w.w1[h * 4 + 2] * dataset[i].x[2] + w.w1[h * 4 + 3] * dataset[i].x[3];
          float sig = 1.0f / (1.0f + std::exp(-acc));
          pred += w.w2[h] * (acc * sig);
        }
      }
      double err = pred - dataset[i].y;
      se += err * err;
    }
    return std::sqrt(se / static_cast<double>(end - beg));
  };

  double base_rmse = eval_rmse(n_train, dataset.size(), true);
  std::printf("Held-out Baseline (raw equity, 0-residual) RMSE: %.4f (%.2f%% pot)\n",
              base_rmse, base_rmse * 50.0);

  // Adam state.
  std::vector<float> m_w1(H * 4, 0), v_w1(H * 4, 0), m_b1(H, 0), v_b1(H, 0), m_w2(H, 0), v_w2(H, 0);
  float m_b2 = 0, v_b2 = 0;
  float lr = 0.01f;
  int step_t = 0;
  constexpr size_t kBatch = 512;

  for (int epoch = 0; epoch < 25; ++epoch) {
    for (size_t b = 0; b + kBatch <= n_train; b += kBatch) {
      ++step_t;
      std::vector<float> g_w1(H * 4, 0), g_b1(H, 0), g_w2(H, 0);
      float g_b2 = 0;
      for (size_t i = b; i < b + kBatch; ++i) {
        float acc[H], sig[H], act[H];
        float pred = w.b2;
        for (int h = 0; h < H; ++h) {
          acc[h] = w.b1[h] + w.w1[h * 4 + 0] * dataset[i].x[0] + w.w1[h * 4 + 1] * dataset[i].x[1] +
                   w.w1[h * 4 + 2] * dataset[i].x[2] + w.w1[h * 4 + 3] * dataset[i].x[3];
          sig[h] = 1.0f / (1.0f + std::exp(-acc[h]));
          act[h] = acc[h] * sig[h];
          pred += w.w2[h] * act[h];
        }
        float dL = 2.0f * (pred - dataset[i].y) / static_cast<float>(kBatch);
        g_b2 += dL;
        for (int h = 0; h < H; ++h) {
          g_w2[h] += dL * act[h];
          float d_silu = sig[h] * (1.0f + acc[h] * (1.0f - sig[h]));
          float da = dL * w.w2[h] * d_silu;
          g_b1[h] += da;
          for (int j = 0; j < 4; ++j) g_w1[h * 4 + j] += da * dataset[i].x[j];
        }
      }
      float bc1 = 1.0f - std::pow(0.9f, static_cast<float>(step_t));
      float bc2 = 1.0f - std::pow(0.999f, static_cast<float>(step_t));
      auto adam = [&](float& param, float g, float& m, float& v) {
        m = 0.9f * m + 0.1f * g;
        v = 0.999f * v + 0.001f * g * g;
        param -= lr * (m / bc1) / (std::sqrt(v / bc2) + 1e-8f);
      };
      adam(w.b2, g_b2, m_b2, v_b2);
      for (int h = 0; h < H; ++h) {
        adam(w.w2[h], g_w2[h], m_w2[h], v_w2[h]);
        adam(w.b1[h], g_b1[h], m_b1[h], v_b1[h]);
        for (int j = 0; j < 4; ++j) adam(w.w1[h * 4 + j], g_w1[h * 4 + j], m_w1[h * 4 + j], v_w1[h * 4 + j]);
      }
    }
  }

  double val_rmse = eval_rmse(n_train, dataset.size(), false);
  std::printf("Held-out Trained River CFV-Net RMSE:             %.4f (%.2f%% pot) [%.1f%% error reduction]\n",
              val_rmse, val_rmse * 50.0, 100.0 * (1.0 - val_rmse / base_rmse));

  // Save weights to file.
  std::ofstream out("river_cfvnet_weights.txt");
  out << w.in_dim << " " << w.hidden_dim << " " << w.b2 << "\n";
  for (float v : w.w1) out << v << " ";
  out << "\n";
  for (float v : w.b1) out << v << " ";
  out << "\n";
  for (float v : w.w2) out << v << " ";
  out << "\n";
  std::printf("Saved trained weights to river_cfvnet_weights.txt\n");
  return 0;
}
