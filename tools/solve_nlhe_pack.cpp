#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "solver_engine/cards.hpp"
#include "solver_engine/flop_solver.hpp"
#include "solver_engine/game_tree.hpp"
#include "solver_engine/range_parser.hpp"

namespace {

int colex2(solver::Card a, solver::Card b) {
  int lo = std::min(static_cast<int>(a), static_cast<int>(b));
  int hi = std::max(static_cast<int>(a), static_cast<int>(b));
  return hi * (hi - 1) / 2 + lo;
}

static const char* kFlops[50] = {
    "AsKd7c", "AsKh9s", "AsQd4h", "AsJc6s", "AsTd3d",
    "As9h5c", "As8s4s", "As7d2h", "As5c4d", "AsAh8d",
    "KsQd9c", "KsJh7s", "KsTh4d", "Ks9s6s", "Ks8c3h",
    "Ks7d5d", "Ks6h2c", "KsKc9d", "QsJh8c", "QsTd6s",
    "Qs9h4d", "Qs8s3s", "Qs7c5h", "Qs6d2d", "QsQh7c",
    "JsTd8h", "Js9s7c", "Js8d5s", "Js7h3d", "Js6c2h",
    "JsJd4c", "Ts9h7d", "Ts8s6c", "Ts7d4s", "Ts6h3h",
    "Ts5c2d", "TsTh8s", "9s8h6d", "9s7s5c", "9s6d4h",
    "9s5h2s", "9s9d3c", "8s7h5d", "8s6s4c", "8s5d3h",
    "7s6h4d", "7s5s3c", "6s5h3d", "6s4d2s", "5s4h2c",
};

std::string read_text_file(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs) {
    std::cerr << "Failed to open range file: " << path << "\n";
    std::exit(1);
  }
  std::ostringstream ss;
  ss << ifs.rdbuf();
  return ss.str();
}

std::vector<std::array<solver::Card, 3>> generate_1755_canonical_flops() {
  // Suits: 3=s, 2=h, 1=d, 0=c. Order high->low rank (A..2).
  std::vector<std::array<solver::Card, 3>> out;
  out.reserve(1755);
  for (int r0 = 12; r0 >= 0; --r0) {
    for (int r1 = r0; r1 >= 0; --r1) {
      for (int r2 = r1; r2 >= 0; --r2) {
        if (r0 == r1 && r1 == r2) {
          out.push_back({solver::make_card(r0, 3), solver::make_card(r1, 2), solver::make_card(r2, 1)});
        } else if (r0 == r1) {
          out.push_back({solver::make_card(r0, 3), solver::make_card(r1, 2), solver::make_card(r2, 3)});
          out.push_back({solver::make_card(r0, 3), solver::make_card(r1, 2), solver::make_card(r2, 1)});
        } else if (r1 == r2) {
          out.push_back({solver::make_card(r0, 3), solver::make_card(r1, 3), solver::make_card(r2, 2)});
          out.push_back({solver::make_card(r0, 3), solver::make_card(r1, 2), solver::make_card(r2, 1)});
        } else {
          out.push_back({solver::make_card(r0, 3), solver::make_card(r1, 3), solver::make_card(r2, 3)});
          out.push_back({solver::make_card(r0, 3), solver::make_card(r1, 3), solver::make_card(r2, 2)});
          out.push_back({solver::make_card(r0, 3), solver::make_card(r1, 2), solver::make_card(r2, 3)});
          out.push_back({solver::make_card(r0, 2), solver::make_card(r1, 3), solver::make_card(r2, 3)});
          out.push_back({solver::make_card(r0, 3), solver::make_card(r1, 2), solver::make_card(r2, 1)});
        }
      }
    }
  }
  return out;
}

solver::FlopTreeConfig make_config(const std::string& spot, int& out_pt) {
  solver::FlopTreeConfig fcfg;
  if (spot == "3bp100") {
    out_pt = 0;
    fcfg.flop_cfg.initial_pot = 21.0f;
    fcfg.flop_cfg.effective_stack = 89.5f;
    fcfg.flop_cfg.oop_bet_sizes = {0.30f, 0.50f, 0.75f, 1.00f};
    fcfg.flop_cfg.ip_bet_sizes = {0.30f, 0.50f, 0.75f};
    fcfg.flop_cfg.oop_raise_sizes = {0.33f, 0.50f, 0.75f};
    fcfg.flop_cfg.ip_raise_sizes = {0.30f, 0.50f, 0.75f};
    fcfg.flop_cfg.max_raises = 6;
    fcfg.flop_cfg.add_allin = true;
  } else if (spot == "srp100") {
    out_pt = 1;
    fcfg.flop_cfg.initial_pot = 5.0f;
    fcfg.flop_cfg.effective_stack = 97.5f;
    fcfg.flop_cfg.oop_bet_sizes = {};
    fcfg.flop_cfg.ip_bet_sizes = {0.30f, 0.50f, 0.75f, 1.00f, 1.50f, 2.00f};
    fcfg.flop_cfg.oop_raise_sizes = {0.75f};
    fcfg.flop_cfg.ip_raise_sizes = {0.75f};
    fcfg.flop_cfg.max_raises = 4;
    fcfg.flop_cfg.add_allin = true;
  } else if (spot == "4bp100") {
    out_pt = 2;
    fcfg.flop_cfg.initial_pot = 50.0f;
    fcfg.flop_cfg.effective_stack = 75.0f;
    fcfg.flop_cfg.oop_bet_sizes = {0.25f, 0.50f};
    fcfg.flop_cfg.ip_bet_sizes = {0.25f, 0.50f};
    fcfg.flop_cfg.oop_raise_sizes = {0.01f, 0.22f, 0.45f};
    fcfg.flop_cfg.ip_raise_sizes = {0.01f, 0.22f, 0.45f};
    fcfg.flop_cfg.max_raises = 4;
    fcfg.flop_cfg.add_allin = true;
  } else if (spot == "limp50") {
    out_pt = 20;
    fcfg.flop_cfg.initial_pot = 2.0f;
    fcfg.flop_cfg.effective_stack = 49.0f;
    fcfg.flop_cfg.oop_bet_sizes = {0.33f, 0.75f, 1.25f};
    fcfg.flop_cfg.ip_bet_sizes = {0.33f, 0.75f, 1.25f};
    fcfg.flop_cfg.oop_raise_sizes = {0.75f};
    fcfg.flop_cfg.ip_raise_sizes = {0.75f};
    fcfg.flop_cfg.max_raises = 4;
    fcfg.flop_cfg.add_allin = true;
  } else if (spot == "iso50") {
    out_pt = 21;
    fcfg.flop_cfg.initial_pot = 8.0f;
    fcfg.flop_cfg.effective_stack = 46.0f;
    fcfg.flop_cfg.oop_bet_sizes = {0.30f, 0.50f, 0.75f, 1.25f};
    fcfg.flop_cfg.ip_bet_sizes = {0.30f, 0.50f, 0.75f};
    fcfg.flop_cfg.oop_raise_sizes = {0.50f, 0.75f};
    fcfg.flop_cfg.ip_raise_sizes = {0.50f, 0.75f};
    fcfg.flop_cfg.max_raises = 4;
    fcfg.flop_cfg.add_allin = true;
  } else if (spot == "srp50") {
    out_pt = 22;
    fcfg.flop_cfg.initial_pot = 5.0f;
    fcfg.flop_cfg.effective_stack = 47.5f;
    fcfg.flop_cfg.oop_bet_sizes = {};
    fcfg.flop_cfg.ip_bet_sizes = {0.30f, 0.50f, 0.75f, 1.00f, 1.50f};
    fcfg.flop_cfg.oop_raise_sizes = {0.75f};
    fcfg.flop_cfg.ip_raise_sizes = {0.75f};
    fcfg.flop_cfg.max_raises = 4;
    fcfg.flop_cfg.add_allin = true;
  } else if (spot == "3bp50") {
    out_pt = 23;
    fcfg.flop_cfg.initial_pot = 18.0f;
    fcfg.flop_cfg.effective_stack = 41.0f;
    fcfg.flop_cfg.oop_bet_sizes = {0.25f, 0.50f, 0.75f};
    fcfg.flop_cfg.ip_bet_sizes = {0.25f, 0.50f, 0.75f};
    fcfg.flop_cfg.oop_raise_sizes = {0.33f, 0.75f};
    fcfg.flop_cfg.ip_raise_sizes = {0.33f, 0.75f};
    fcfg.flop_cfg.max_raises = 4;
    fcfg.flop_cfg.add_allin = true;
  } else if (spot == "l3b50") {
    out_pt = 24;
    fcfg.flop_cfg.initial_pot = 24.0f;
    fcfg.flop_cfg.effective_stack = 38.0f;
    fcfg.flop_cfg.oop_bet_sizes = {};
    fcfg.flop_cfg.ip_bet_sizes = {0.25f, 0.50f, 0.75f};
    fcfg.flop_cfg.oop_raise_sizes = {0.33f, 0.75f};
    fcfg.flop_cfg.ip_raise_sizes = {0.33f, 0.75f};
    fcfg.flop_cfg.max_raises = 4;
    fcfg.flop_cfg.add_allin = true;
  } else if (spot == "4bp50") {
    out_pt = 25;
    fcfg.flop_cfg.initial_pot = 40.0f;
    fcfg.flop_cfg.effective_stack = 30.0f;
    fcfg.flop_cfg.oop_bet_sizes = {0.25f, 0.50f};
    fcfg.flop_cfg.ip_bet_sizes = {0.25f, 0.50f};
    fcfg.flop_cfg.oop_raise_sizes = {0.25f, 0.50f};
    fcfg.flop_cfg.ip_raise_sizes = {0.25f, 0.50f};
    fcfg.flop_cfg.max_raises = 4;
    fcfg.flop_cfg.add_allin = true;
  } else if (spot == "limp100") {
    out_pt = 30;
    fcfg.flop_cfg.initial_pot = 2.0f;
    fcfg.flop_cfg.effective_stack = 99.0f;
    fcfg.flop_cfg.oop_bet_sizes = {0.33f, 0.75f, 1.25f};
    fcfg.flop_cfg.ip_bet_sizes = {0.33f, 0.75f, 1.25f};
    fcfg.flop_cfg.oop_raise_sizes = {0.75f};
    fcfg.flop_cfg.ip_raise_sizes = {0.75f};
    fcfg.flop_cfg.max_raises = 4;
    fcfg.flop_cfg.add_allin = true;
    fcfg.flop_cfg.rake_rate = 0.0225f;
    fcfg.flop_cfg.rake_cap = 0.075f;
  } else if (spot == "iso100") {
    out_pt = 31;
    fcfg.flop_cfg.initial_pot = 8.0f;
    fcfg.flop_cfg.effective_stack = 96.0f;
    fcfg.flop_cfg.oop_bet_sizes = {0.30f, 0.50f, 0.75f, 1.25f};
    fcfg.flop_cfg.ip_bet_sizes = {0.30f, 0.50f, 0.75f};
    fcfg.flop_cfg.oop_raise_sizes = {0.50f, 0.75f};
    fcfg.flop_cfg.ip_raise_sizes = {0.50f, 0.75f};
    fcfg.flop_cfg.max_raises = 4;
    fcfg.flop_cfg.add_allin = true;
    fcfg.flop_cfg.rake_rate = 0.0225f;
    fcfg.flop_cfg.rake_cap = 0.075f;
  } else if (spot == "srp100l") {
    out_pt = 32;
    fcfg.flop_cfg.initial_pot = 5.0f;
    fcfg.flop_cfg.effective_stack = 97.5f;
    fcfg.flop_cfg.oop_bet_sizes = {};
    fcfg.flop_cfg.ip_bet_sizes = {0.30f, 0.50f, 0.75f, 1.00f, 1.50f};
    fcfg.flop_cfg.oop_raise_sizes = {0.75f};
    fcfg.flop_cfg.ip_raise_sizes = {0.75f};
    fcfg.flop_cfg.max_raises = 4;
    fcfg.flop_cfg.add_allin = true;
    fcfg.flop_cfg.rake_rate = 0.0225f;
    fcfg.flop_cfg.rake_cap = 0.075f;
  } else if (spot == "3bp100l") {
    out_pt = 33;
    fcfg.flop_cfg.initial_pot = 21.0f;
    fcfg.flop_cfg.effective_stack = 89.5f;
    fcfg.flop_cfg.oop_bet_sizes = {0.30f, 0.50f, 0.75f, 1.00f};
    fcfg.flop_cfg.ip_bet_sizes = {0.30f, 0.50f, 0.75f};
    fcfg.flop_cfg.oop_raise_sizes = {0.33f, 0.75f};
    fcfg.flop_cfg.ip_raise_sizes = {0.33f, 0.75f};
    fcfg.flop_cfg.max_raises = 4;
    fcfg.flop_cfg.add_allin = true;
    fcfg.flop_cfg.rake_rate = 0.0225f;
    fcfg.flop_cfg.rake_cap = 0.075f;
  } else if (spot == "l3b100") {
    out_pt = 34;
    fcfg.flop_cfg.initial_pot = 24.0f;
    fcfg.flop_cfg.effective_stack = 88.0f;
    fcfg.flop_cfg.oop_bet_sizes = {};
    fcfg.flop_cfg.ip_bet_sizes = {0.25f, 0.50f, 0.75f};
    fcfg.flop_cfg.oop_raise_sizes = {0.33f, 0.75f};
    fcfg.flop_cfg.ip_raise_sizes = {0.33f, 0.75f};
    fcfg.flop_cfg.max_raises = 4;
    fcfg.flop_cfg.add_allin = true;
    fcfg.flop_cfg.rake_rate = 0.0225f;
    fcfg.flop_cfg.rake_cap = 0.075f;
  } else if (spot == "4bp100l") {
    out_pt = 35;
    fcfg.flop_cfg.initial_pot = 50.0f;
    fcfg.flop_cfg.effective_stack = 75.0f;
    fcfg.flop_cfg.oop_bet_sizes = {0.25f, 0.50f};
    fcfg.flop_cfg.ip_bet_sizes = {0.25f, 0.50f};
    fcfg.flop_cfg.oop_raise_sizes = {0.25f, 0.50f};
    fcfg.flop_cfg.ip_raise_sizes = {0.25f, 0.50f};
    fcfg.flop_cfg.max_raises = 4;
    fcfg.flop_cfg.add_allin = true;
    fcfg.flop_cfg.rake_rate = 0.0225f;
    fcfg.flop_cfg.rake_cap = 0.075f;
  } else if (spot == "srp200") {
    out_pt = 9;
    fcfg.flop_cfg.initial_pot = 5.0f;
    fcfg.flop_cfg.effective_stack = 197.5f;
    fcfg.flop_cfg.oop_bet_sizes = {};
    fcfg.flop_cfg.ip_bet_sizes = {0.30f, 0.50f, 0.75f, 1.00f, 1.50f, 2.00f};
    fcfg.flop_cfg.oop_raise_sizes = {0.75f};
    fcfg.flop_cfg.ip_raise_sizes = {0.75f};
    fcfg.flop_cfg.max_raises = 4;
    fcfg.flop_cfg.add_allin = true;
  } else if (spot == "4bp200") {
    out_pt = 10;
    fcfg.flop_cfg.initial_pot = 52.0f;
    fcfg.flop_cfg.effective_stack = 174.0f;
    fcfg.flop_cfg.oop_bet_sizes = {0.25f, 0.50f, 0.75f};
    fcfg.flop_cfg.ip_bet_sizes = {0.25f, 0.50f, 0.75f, 1.00f};
    fcfg.flop_cfg.oop_raise_sizes = {0.33f, 0.75f};
    fcfg.flop_cfg.ip_raise_sizes = {0.33f, 0.75f};
    fcfg.flop_cfg.max_raises = 4;
    fcfg.flop_cfg.add_allin = true;
  } else if (spot == "3bp200") {
    out_pt = 4;
    fcfg.flop_cfg.initial_pot = 21.0f;
    fcfg.flop_cfg.effective_stack = 189.5f;
    fcfg.flop_cfg.oop_bet_sizes = {0.30f, 0.50f, 0.75f, 1.00f, 1.50f, 2.00f};
    fcfg.flop_cfg.ip_bet_sizes = {0.30f, 0.50f, 0.75f, 1.00f, 1.50f, 2.00f};
    fcfg.flop_cfg.oop_raise_sizes = {0.33f, 0.75f};
    fcfg.flop_cfg.ip_raise_sizes = {0.30f, 0.75f};
    fcfg.flop_cfg.max_raises = 4;
    fcfg.flop_cfg.add_allin = true;
  } else {
    std::cerr << "Unknown --spot: " << spot << " (expected 3bp100, srp100, 4bp100, srp200, 4bp200, 3bp200)\n";
    std::exit(1);
  }
  fcfg.turn_cfg.initial_pot = fcfg.flop_cfg.initial_pot;
  fcfg.turn_cfg.effective_stack = fcfg.flop_cfg.effective_stack;
  fcfg.turn_cfg.rake_rate = fcfg.flop_cfg.rake_rate;
  fcfg.turn_cfg.rake_cap = fcfg.flop_cfg.rake_cap;
  fcfg.turn_cfg.oop_bet_sizes = {0.75f};
  fcfg.turn_cfg.ip_bet_sizes = {0.75f};
  fcfg.turn_cfg.oop_raise_sizes = {0.75f};
  fcfg.turn_cfg.ip_raise_sizes = {0.75f};
  fcfg.turn_cfg.max_raises = 1;
  fcfg.turn_cfg.add_allin = true;
  fcfg.river_cfg = fcfg.turn_cfg;
  return fcfg;
}

}  // namespace

int main(int argc, char** argv) {
  std::string spot;
  std::string oop_path;
  std::string ip_path;
  std::string out_dir;
  int gpu_id = 0;
  int start_idx = 0;
  int end_idx = 50;
  int max_iters = 1200;
  double target_dev = 0.10;
  bool all_1755 = false;
  int turn_max_raises = 1;
  std::vector<int> explicit_flops;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << a << "\n";
        std::exit(1);
      }
      return argv[++i];
    };
    if (a == "--spot") spot = next();
    else if (a == "--oop-range") oop_path = next();
    else if (a == "--ip-range") ip_path = next();
    else if (a == "--out-dir") out_dir = next();
    else if (a == "--gpu") gpu_id = std::stoi(next());
    else if (a == "--start") start_idx = std::stoi(next());
    else if (a == "--end") end_idx = std::stoi(next());
    else if (a == "--max-iters") max_iters = std::stoi(next());
    else if (a == "--target-dev") target_dev = std::stod(next());
    else if (a == "--all-1755") { all_1755 = true; end_idx = 1755; }
    else if (a == "--turn-max-raises") turn_max_raises = std::stoi(next());
    else if (a == "--flops") {
      std::stringstream ss(next());
      std::string tok;
      while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) explicit_flops.push_back(std::stoi(tok));
      }
    }
  }

  if (spot.empty() || oop_path.empty() || ip_path.empty() || out_dir.empty()) {
    std::cerr << "Usage: solve_nlhe_pack --spot 3bp100|srp100|4bp100|srp200|4bp200|3bp200 --oop-range FILE "
                 "--ip-range FILE --out-dir DIR [--all-1755] [--gpu N] [--start 0 --end N]\n";
    return 1;
  }

  cudaSetDevice(gpu_id);
  std::filesystem::create_directories(out_dir);

  int pt = 0;
  solver::FlopTreeConfig fcfg = make_config(spot, pt);
  fcfg.turn_cfg.max_raises = turn_max_raises;
  fcfg.river_cfg.max_raises = turn_max_raises;
  const auto oop_1326 = solver::parse_nlhe_range(read_text_file(oop_path));
  const auto ip_1326 = solver::parse_nlhe_range(read_text_file(ip_path));

  const auto canon_1755 = all_1755 ? generate_1755_canonical_flops() : std::vector<std::array<solver::Card, 3>>{};
  const int max_f = all_1755 ? static_cast<int>(canon_1755.size()) : 50;

  std::vector<int> indices;
  if (!explicit_flops.empty()) {
    indices = explicit_flops;
  } else {
    for (int fi = std::max(0, start_idx); fi < std::min(max_f, end_idx); ++fi) indices.push_back(fi);
  }

  for (int fi : indices) {
    if (fi < 0 || fi >= max_f) continue;
    std::array<solver::Card, 3> board{};
    std::string bstr;
    if (all_1755) {
      board = canon_1755[static_cast<size_t>(fi)];
      bstr = solver::card_to_str(board[0]) + solver::card_to_str(board[1]) + solver::card_to_str(board[2]);
    } else {
      const char* s = kFlops[fi];
      bstr = s;
      board = {
          solver::parse_card(std::string_view(s, 2)),
          solver::parse_card(std::string_view(s + 2, 2)),
          solver::parse_card(std::string_view(s + 4, 2)),
      };
    }

    char fname[64];
    if (all_1755) {
      std::snprintf(fname, sizeof(fname), "pack_p%d_%s.bin", pt, bstr.c_str());
    } else {
      std::snprintf(fname, sizeof(fname), "pack_p%d_f%02d.bin", pt, fi);
    }
    const std::string out_path = out_dir + "/" + fname;
    if (std::filesystem::exists(out_path) && std::filesystem::file_size(out_path) > 1024) {
      continue;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const char* s = bstr.c_str();
    const solver::CardMask bmask =
        solver::card_bit(board[0]) | solver::card_bit(board[1]) | solver::card_bit(board[2]);

    std::array<solver::Card, solver::kFlopRemaining> local_to_card{};
    int li = 0;
    for (solver::Card c = 0; c < solver::kDeckSize; ++c) {
      if (!(bmask & solver::card_bit(c))) local_to_card[li++] = c;
    }

    std::vector<float> oop_full(solver::kNumNlheFlopCombos, 0.0f);
    std::vector<float> ip_full(solver::kNumNlheFlopCombos, 0.0f);
    int n_act = 0;
    int fidx = 0;
    for (int c1 = 1; c1 < solver::kFlopRemaining; ++c1) {
      for (int c0 = 0; c0 < c1; ++c0) {
        int full52 = colex2(local_to_card[c0], local_to_card[c1]);
        float wo = oop_1326[static_cast<size_t>(full52)];
        float wi = ip_1326[static_cast<size_t>(full52)];
        oop_full[static_cast<size_t>(fidx)] = wo;
        ip_full[static_cast<size_t>(fidx)] = wi;
        if (wo > 0.0f || wi > 0.0f) ++n_act;
        ++fidx;
      }
    }

    auto ftree = solver::GameTree::build_river(fcfg.flop_cfg);
    std::cout << "[GPU " << gpu_id << "] Solving " << spot << " (pt=" << pt << ") flop " << fi
              << " (" << s << ") | flop_nodes=" << ftree.nodes.size()
              << " chance=" << ftree.showdown_nodes.size() << " active=" << n_act << std::endl;

    solver::CudaNlheFlopSolver gpu(fcfg, board, oop_full, ip_full);
    constexpr int kChunkIters = 120;
    int done_iters = 0;
    solver::ExploitabilityResult exp{};
    while (done_iters < max_iters) {
      gpu.step(kChunkIters);
      gpu.sync();
      done_iters += kChunkIters;
      exp = gpu.compute_exploitability();
      if (exp.exploitability_pct <= target_dev) break;
    }

    auto flop_avg = gpu.get_flop_average_strategy();
    auto flop_evs = gpu.compute_flop_action_evs();
    const double solve_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    const std::string tmp_path = out_path + ".tmp";
    std::ofstream ofs(tmp_path, std::ios::binary);
    const uint32_t magic = 0x54524632u;  // "TRF2"
    const int32_t n_edges = ftree.total_action_edges;
    const int32_t n_act32 = static_cast<int32_t>(n_act);
    ofs.write(reinterpret_cast<const char*>(&magic), 4);
    ofs.write(reinterpret_cast<const char*>(&n_edges), 4);
    ofs.write(reinterpret_cast<const char*>(&n_act32), 4);
    ofs.write(reinterpret_cast<const char*>(&solve_ms), 8);
    ofs.write(reinterpret_cast<const char*>(&exp.exploitability_pct), 8);
    ofs.write(reinterpret_cast<const char*>(flop_avg.data()),
              static_cast<std::streamsize>(flop_avg.size() * sizeof(float)));
    ofs.write(reinterpret_cast<const char*>(flop_evs.data()),
              static_cast<std::streamsize>(flop_evs.size() * sizeof(float)));
    ofs.close();
    std::rename(tmp_path.c_str(), out_path.c_str());

    std::cout << "[GPU " << gpu_id << "]   -> " << fname << " done in "
              << std::fixed << std::setprecision(1) << (solve_ms / 1000.0) << "s ("
              << done_iters << " iters) | VRAM " << (gpu.vram_bytes() / (1024 * 1024))
              << " MB | dEV " << std::setprecision(4) << exp.exploitability_pct << "% pot"
              << std::endl;
  }

  return 0;
}
