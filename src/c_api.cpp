#include "solver_engine/c_api.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "solver_engine/cards.hpp"
#include "solver_engine/game_tree.hpp"
#include "solver_engine/hand_eval.hpp"
#include "solver_engine/range_parser.hpp"
#include "solver_engine/river_solver.hpp"
#include "solver_engine/semantic_query.hpp"
#include "solver_engine/turn_solver.hpp"

using namespace solver;

namespace {

BetTreeConfig to_cpp_cfg(const SeBetTreeConfig* c) {
  BetTreeConfig cfg;
  if (!c) return cfg;
  cfg.initial_pot = c->initial_pot > 0.0f ? c->initial_pot : 100.0f;
  cfg.effective_stack = c->effective_stack > 0.0f ? c->effective_stack : 100.0f;
  if (c->oop_bet_sizes && c->num_oop_bets > 0) {
    cfg.oop_bet_sizes.assign(c->oop_bet_sizes, c->oop_bet_sizes + c->num_oop_bets);
  }
  if (c->ip_bet_sizes && c->num_ip_bets > 0) {
    cfg.ip_bet_sizes.assign(c->ip_bet_sizes, c->ip_bet_sizes + c->num_ip_bets);
  }
  if (c->oop_raise_sizes && c->num_oop_raises >= 0) {
    cfg.oop_raise_sizes.assign(c->oop_raise_sizes, c->oop_raise_sizes + c->num_oop_raises);
  }
  if (c->ip_raise_sizes && c->num_ip_raises >= 0) {
    cfg.ip_raise_sizes.assign(c->ip_raise_sizes, c->ip_raise_sizes + c->num_ip_raises);
  }
  cfg.allin_threshold = c->allin_threshold > 0.0f ? c->allin_threshold : 0.67f;
  cfg.add_allin = (c->add_allin != 0);
  cfg.max_raises = c->max_raises > 0 ? c->max_raises : 2;
  cfg.rake_rate = c->rake_rate;
  cfg.rake_cap = c->rake_cap;
  return cfg;
}

}  // namespace

struct SeRiverSolver {
  int k = 4;
  RiverBoardTable table;
  CompactedRiverSpot spot;
  SemanticTable sem;
  GameTree tree;
  bool use_gpu = false;
  std::unique_ptr<CpuRiverSolver> cpu;
#ifdef SOLVER_HAS_CUDA
  std::unique_ptr<CudaRiverSolver> gpu;
#endif
};

struct SeTurnSolver {
  int k = 4;
  TurnBoardData bd;
#ifdef SOLVER_HAS_CUDA
  std::unique_ptr<CudaTurnSolver> gpu;
#endif
};

extern "C" {

const char* se_version(void) { return "0.2.0"; }

int32_t se_has_cuda(void) {
#ifdef SOLVER_HAS_CUDA
  return 1;
#else
  return 0;
#endif
}

int32_t se_parse_range(SeVariant variant, const char* expr, float* out_weights, int32_t max_len) {
  if (!expr || !out_weights) return -1;
  try {
    std::vector<float> w =
        (variant == SE_VARIANT_NLHE) ? parse_nlhe_range(expr) : parse_plo4_range(expr);
    if (static_cast<int32_t>(w.size()) > max_len) return -1;
    std::memcpy(out_weights, w.data(), w.size() * sizeof(float));
    int32_t cnt = 0;
    for (float x : w) if (x > 0.0f) ++cnt;
    return cnt;
  } catch (...) {
    return -1;
  }
}

SeRiverSolver* se_river_create(SeVariant variant,
                               const char* board_10char,
                               const SeBetTreeConfig* cfg,
                               const char* oop_range_expr,
                               const char* ip_range_expr,
                               int32_t use_gpu) {
  if (!board_10char || !oop_range_expr || !ip_range_expr) return nullptr;
  try {
    auto handle = std::make_unique<SeRiverSolver>();
    handle->k = static_cast<int>(variant);
    auto board = parse_river_board(board_10char);
    handle->table = RiverBoardTable::build(board);
    auto full_hands = (handle->k == 2) ? build_nlhe_river_hands(handle->table)
                                       : build_plo4_river_hands(handle->table);

    auto oop_52 = (handle->k == 2) ? parse_nlhe_range(oop_range_expr)
                                   : parse_plo4_range(oop_range_expr);
    auto ip_52 = (handle->k == 2) ? parse_nlhe_range(ip_range_expr)
                                  : parse_plo4_range(ip_range_expr);

    auto oop_riv = project_range_to_river(oop_52, board, handle->k, full_hands.sorted_to_combo,
                                          handle->table.local_to_card);
    auto ip_riv = project_range_to_river(ip_52, board, handle->k, full_hands.sorted_to_combo,
                                         handle->table.local_to_card);

    handle->spot = compact_river_hands(full_hands, oop_riv, ip_riv);
    if (handle->spot.hands.num_combos == 0) return nullptr;

    handle->sem = SemanticTable::build_river(handle->table, handle->spot.hands);
    handle->tree = GameTree::build_river(to_cpp_cfg(cfg));

#ifdef SOLVER_HAS_CUDA
    if (use_gpu) {
      handle->use_gpu = true;
      handle->gpu = std::make_unique<CudaRiverSolver>(handle->tree, handle->spot.hands,
                                                      handle->spot.oop_compact,
                                                      handle->spot.ip_compact);
      return handle.release();
    }
#else
    (void)use_gpu;
#endif
    handle->use_gpu = false;
    handle->cpu = std::make_unique<CpuRiverSolver>(handle->tree, handle->spot.hands,
                                                   handle->spot.oop_compact,
                                                   handle->spot.ip_compact);
    return handle.release();
  } catch (...) {
    return nullptr;
  }
}

void se_river_destroy(SeRiverSolver* s) { delete s; }

int32_t se_river_num_active_combos(const SeRiverSolver* s) {
  return s ? s->spot.hands.num_combos : -1;
}

int32_t se_river_num_action_nodes(const SeRiverSolver* s) {
  return s ? static_cast<int32_t>(s->tree.action_nodes.size()) : -1;
}

int32_t se_river_node_num_actions(const SeRiverSolver* s, int32_t aid) {
  if (!s || aid < 0 || aid >= static_cast<int32_t>(s->tree.action_nodes.size())) return -1;
  return s->tree.nodes[s->tree.action_nodes[aid]].num_actions;
}

int32_t se_river_step(SeRiverSolver* s, int32_t num_iterations) {
  if (!s || num_iterations <= 0) return -1;
  try {
#ifdef SOLVER_HAS_CUDA
    if (s->use_gpu) {
      s->gpu->step(num_iterations);
      s->gpu->sync();
      return s->gpu->iteration();
    }
#endif
    s->cpu->step(num_iterations);
    return s->cpu->iteration();
  } catch (...) {
    return -1;
  }
}

int32_t se_river_exploitability(const SeRiverSolver* s, SeExploitability* out_exp) {
  if (!s || !out_exp) return -1;
  try {
    ExploitabilityResult r;
#ifdef SOLVER_HAS_CUDA
    r = s->use_gpu ? s->gpu->compute_exploitability() : s->cpu->compute_exploitability();
#else
    r = s->cpu->compute_exploitability();
#endif
    out_exp->oop_br_ev = r.oop_br_ev;
    out_exp->ip_br_ev = r.ip_br_ev;
    out_exp->exploitability = r.exploitability;
    out_exp->exploitability_pct = r.exploitability_pct;
    return 0;
  } catch (...) {
    return -1;
  }
}

int32_t se_river_lock_range(SeRiverSolver* s,
                            int32_t aid,
                            const char* range_expr,
                            const float* fixed_freqs,
                            int32_t num_actions) {
  if (!s || !range_expr || !fixed_freqs) return -1;
  if (aid < 0 || aid >= static_cast<int32_t>(s->tree.action_nodes.size())) return -1;
  const int na = s->tree.nodes[s->tree.action_nodes[aid]].num_actions;
  if (num_actions != na) return -1;

  try {
    auto r52 = (s->k == 2) ? parse_nlhe_range(range_expr) : parse_plo4_range(range_expr);
    auto r_cmp = project_range_to_river(r52, s->table.board, s->k, s->spot.hands.sorted_to_combo,
                                        s->table.local_to_card);

    const int n = s->spot.hands.num_combos;
    NodeLock lock;
    lock.action_node_id = aid;
    lock.is_locked.assign(n, 0);
    lock.fixed_strat.assign(static_cast<size_t>(na) * n, 0.0f);

    int32_t locked_cnt = 0;
    for (int h = 0; h < n; ++h) {
      if (r_cmp[h] > 0.0f) {
        lock.is_locked[h] = 1;
        for (int a = 0; a < na; ++a) lock.fixed_strat[static_cast<size_t>(a) * n + h] = fixed_freqs[a];
        ++locked_cnt;
      }
    }
#ifdef SOLVER_HAS_CUDA
    if (s->use_gpu) s->gpu->set_node_lock(lock);
    else s->cpu->set_node_lock(lock);
#else
    s->cpu->set_node_lock(lock);
#endif
    return locked_cnt;
  } catch (...) {
    return -1;
  }
}

int32_t se_river_query_semantic_matrix(const SeRiverSolver* s,
                                       int32_t aid,
                                       uint8_t required_blockers,
                                       SeSemanticCell* out_cells,
                                       int32_t max_cells) {
  if (!s || !out_cells || aid < 0 || aid >= static_cast<int32_t>(s->tree.action_nodes.size())) {
    return -1;
  }
  try {
#ifdef SOLVER_HAS_CUDA
    auto avg = s->use_gpu ? s->gpu->get_average_strategy() : s->cpu->get_average_strategy();
#else
    auto avg = s->cpu->get_average_strategy();
#endif
    auto evs = compute_river_action_evs(s->tree, s->spot.hands, s->spot.oop_compact,
                                        s->spot.ip_compact, avg);
    const int n = s->spot.hands.num_combos;
    const int na = s->tree.nodes[s->tree.action_nodes[aid]].num_actions;
    const size_t e_off = static_cast<size_t>(s->tree.node_edge_offset[aid]) * n;

    auto mat = aggregate_semantic_matrix(
        s->sem,
        {evs.hero_reach.data() + static_cast<size_t>(aid) * n, static_cast<size_t>(n)},
        {avg.data() + e_off, static_cast<size_t>(na) * n},
        {evs.node_ev.data() + static_cast<size_t>(aid) * n, static_cast<size_t>(n)},
        na, required_blockers);

    int32_t written = 0;
    for (int m = 0; m < static_cast<int>(MadeBucket::kCount); ++m) {
      for (int d = 0; d < static_cast<int>(DrawBucket::kCount); ++d) {
        const auto& cell = mat.cells[m][d];
        if (cell.combo_count == 0) continue;
        if (written >= max_cells) return written;
        SeSemanticCell& out = out_cells[written++];
        out.made_bucket = m;
        out.draw_bucket = d;
        out.combo_count = cell.combo_count;
        out.reach_sum = cell.reach_sum;
        out.avg_ev = cell.avg_ev;
        for (int a = 0; a < 8; ++a) out.action_freq[a] = cell.action_freq[a];
      }
    }
    return written;
  } catch (...) {
    return -1;
  }
}

int32_t se_river_query_why_diff(const SeRiverSolver* s,
                                int32_t aid,
                                const char* hand_str,
                                SeWhyNeighbor* out_neighbors,
                                int32_t max_neighbors) {
  if (!s || !hand_str || !out_neighbors || max_neighbors <= 0) return -1;
  if (aid < 0 || aid >= static_cast<int32_t>(s->tree.action_nodes.size())) return -1;
  try {
    std::string hs(hand_str);
    if (static_cast<int>(hs.size()) != s->k * 2) return -1;
    int lc[4]{};
    for (int i = 0; i < s->k; ++i) {
      Card c = parse_card(std::string_view(hs).substr(i * 2, 2));
      int8_t loc = s->table.card_to_local[c];
      if (loc < 0) return -1;
      lc[i] = loc;
    }
    if (s->k == 2) {
      if (lc[0] > lc[1]) std::swap(lc[0], lc[1]);
    } else {
      if (lc[0] > lc[1]) std::swap(lc[0], lc[1]);
      if (lc[2] > lc[3]) std::swap(lc[2], lc[3]);
      if (lc[0] > lc[2]) std::swap(lc[0], lc[2]);
      if (lc[1] > lc[3]) std::swap(lc[1], lc[3]);
      if (lc[1] > lc[2]) std::swap(lc[1], lc[2]);
    }
    int32_t colex = (s->k == 2) ? colex2(lc[0], lc[1]) : colex4(lc[0], lc[1], lc[2], lc[3]);
    int32_t target_s = s->spot.hands.combo_to_sorted[colex];
    if (target_s < 0) return 0;

#ifdef SOLVER_HAS_CUDA
    auto avg = s->use_gpu ? s->gpu->get_average_strategy() : s->cpu->get_average_strategy();
#else
    auto avg = s->cpu->get_average_strategy();
#endif
    auto evs = compute_river_action_evs(s->tree, s->spot.hands, s->spot.oop_compact,
                                        s->spot.ip_compact, avg);
    const int n = s->spot.hands.num_combos;
    const int na = s->tree.nodes[s->tree.action_nodes[aid]].num_actions;
    const size_t e_off = static_cast<size_t>(s->tree.node_edge_offset[aid]) * n;

    auto res = find_why_neighbors(
        s->table, s->spot.hands, s->sem,
        {evs.hero_reach.data() + static_cast<size_t>(aid) * n, static_cast<size_t>(n)},
        {avg.data() + e_off, static_cast<size_t>(na) * n},
        {evs.node_ev.data() + static_cast<size_t>(aid) * n, static_cast<size_t>(n)},
        na, target_s, max_neighbors);

    int32_t written = static_cast<int32_t>(res.size());
    for (int32_t i = 0; i < written; ++i) {
      SeWhyNeighbor& o = out_neighbors[i];
      std::memset(&o, 0, sizeof(o));
      std::strncpy(o.hand_str, res[i].hand_str.c_str(), sizeof(o.hand_str) - 1);
      std::strncpy(o.swap_desc, res[i].swap_desc.c_str(), sizeof(o.swap_desc) - 1);
      if (!res[i].reasons.empty()) {
        std::strncpy(o.primary_reason, res[i].reasons[0].c_str(), sizeof(o.primary_reason) - 1);
      }
      o.l1_strategy_diff = res[i].l1_strategy_diff;
      o.ev_delta = res[i].ev_delta;
      for (int a = 0; a < 8; ++a) o.freqs[a] = res[i].freqs[a];
    }
    return written;
  } catch (...) {
    return -1;
  }
}

SeTurnSolver* se_turn_create(SeVariant variant,
                             const char* board_8char,
                             const SeBetTreeConfig* turn_cfg,
                             const SeBetTreeConfig* river_cfg,
                             const char* oop_range_expr,
                             const char* ip_range_expr) {
#ifndef SOLVER_HAS_CUDA
  (void)variant; (void)board_8char; (void)turn_cfg; (void)river_cfg;
  (void)oop_range_expr; (void)ip_range_expr;
  return nullptr;
#else
  if (!board_8char || std::strlen(board_8char) != 8 || !oop_range_expr || !ip_range_expr) {
    return nullptr;
  }
  try {
    auto handle = std::make_unique<SeTurnSolver>();
    handle->k = static_cast<int>(variant);
    std::array<Card, 4> board{};
    for (int i = 0; i < 4; ++i) {
      board[i] = parse_card(std::string_view(board_8char).substr(i * 2, 2));
    }
    handle->bd = TurnBoardData::build(board, handle->k);
    auto oop_52 = (handle->k == 2) ? parse_nlhe_range(oop_range_expr)
                                   : parse_plo4_range(oop_range_expr);
    auto ip_52 = (handle->k == 2) ? parse_nlhe_range(ip_range_expr)
                                  : parse_plo4_range(ip_range_expr);
    auto oop_t = project_range_to_turn(oop_52, board, handle->k, handle->bd.local_to_card);
    auto ip_t = project_range_to_turn(ip_52, board, handle->k, handle->bd.local_to_card);

    TurnTreeConfig cfg;
    cfg.turn_cfg = to_cpp_cfg(turn_cfg);
    cfg.river_cfg = to_cpp_cfg(river_cfg);
    handle->gpu = std::make_unique<CudaTurnSolver>(cfg, handle->bd, oop_t, ip_t);
    return handle.release();
  } catch (...) {
    return nullptr;
  }
#endif
}

void se_turn_destroy(SeTurnSolver* s) { delete s; }

int32_t se_turn_step(SeTurnSolver* s, int32_t num_iterations) {
#ifndef SOLVER_HAS_CUDA
  (void)s; (void)num_iterations;
  return -1;
#else
  if (!s || num_iterations <= 0) return -1;
  s->gpu->step(num_iterations);
  s->gpu->sync();
  return s->gpu->iteration();
#endif
}

int32_t se_turn_exploitability(const SeTurnSolver* s, SeExploitability* out_exp) {
#ifndef SOLVER_HAS_CUDA
  (void)s; (void)out_exp;
  return -1;
#else
  if (!s || !out_exp) return -1;
  auto r = s->gpu->compute_exploitability();
  out_exp->oop_br_ev = r.oop_br_ev;
  out_exp->ip_br_ev = r.ip_br_ev;
  out_exp->exploitability = r.exploitability;
  out_exp->exploitability_pct = r.exploitability_pct;
  return 0;
#endif
}

int32_t se_turn_canonical_rivers(const SeTurnSolver* s) {
#ifndef SOLVER_HAS_CUDA
  (void)s;
  return -1;
#else
  return s ? s->gpu->num_canonical_rivers() : -1;
#endif
}

}  // extern "C"
