#include "solver_engine/game_tree.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace solver {
namespace {

float compute_rake(const BetTreeConfig& cfg, float total_pot) noexcept {
  if (cfg.rake_rate <= 0.0f) return 0.0f;
  float r = total_pot * cfg.rake_rate;
  if (cfg.rake_cap > 0.0f) r = std::min(r, cfg.rake_cap);
  return r;
}

void add_unique_size(std::vector<float>& targets, float target_invested, float min_legal,
                     float max_legal, float allin_threshold, float current_invested) {
  float clamped = std::clamp(target_invested, min_legal, max_legal);
  float rem = max_legal - current_invested;
  if (rem > 0.0f && (clamped - current_invested) >= allin_threshold * rem) {
    clamped = max_legal;
  }
  for (float existing : targets) {
    if (std::abs(existing - clamped) < 1e-3f) return;
  }
  targets.push_back(clamped);
}

void build_recursive(GameTree& tree, int32_t node_id, int raises_done, bool opp_checked) {
  const BetTreeConfig& cfg = tree.config;
  const float max_invested = cfg.effective_stack;

  // Copy fields we need before growing tree.nodes (which may reallocate).
  const uint8_t p = tree.nodes[node_id].player;
  const uint8_t opp = 1 - p;
  const float inv_p = tree.nodes[node_id].invested[p];
  const float inv_opp = tree.nodes[node_id].invested[opp];
  const float pot = tree.nodes[node_id].pot;
  const float to_call = inv_opp - inv_p;

  std::vector<ActionInfo> local_actions;

  if (to_call > 1e-4f) {
    // Facing a bet/raise: Fold, Call, and optional Raises.
    {
      int32_t fold_child = static_cast<int32_t>(tree.nodes.size());
      TreeNode fn{};
      fn.type = NodeType::Fold;
      fn.player = opp;  // Winner is the opponent who bet
      fn.parent = node_id;
      fn.pot = pot;
      fn.invested[0] = tree.nodes[node_id].invested[0];
      fn.invested[1] = tree.nodes[node_id].invested[1];
      fn.fold_id = static_cast<int32_t>(tree.fold_nodes.size());
      tree.fold_nodes.push_back(fold_child);
      tree.nodes.push_back(fn);
      local_actions.push_back({ActionInfo::Kind::Fold, 0.0f, fold_child});
    }

    // Call -> Showdown on river.
    {
      int32_t sd_child = static_cast<int32_t>(tree.nodes.size());
      TreeNode sn{};
      sn.type = NodeType::Showdown;
      sn.parent = node_id;
      sn.invested[0] = tree.nodes[node_id].invested[0];
      sn.invested[1] = tree.nodes[node_id].invested[1];
      sn.invested[p] = inv_opp;
      sn.pot = cfg.initial_pot + sn.invested[0] + sn.invested[1];
      sn.rake = compute_rake(cfg, sn.pot);
      sn.showdown_id = static_cast<int32_t>(tree.showdown_nodes.size());
      tree.showdown_nodes.push_back(sd_child);
      tree.nodes.push_back(sn);
      local_actions.push_back({ActionInfo::Kind::Call, to_call, sd_child});
    }

    // Raises if stack remains and max_raises not reached.
    if (raises_done < cfg.max_raises && inv_opp < max_invested - 1e-4f) {
      const auto& sizes = (p == 0) ? cfg.oop_raise_sizes : cfg.ip_raise_sizes;
      const float pot_after_call = pot + to_call;
      const float min_raise_to = std::min(max_invested, inv_opp + to_call);

      std::vector<float> raise_targets;
      for (float frac : sizes) {
        float target = inv_opp + frac * pot_after_call;
        add_unique_size(raise_targets, target, min_raise_to, max_invested,
                        cfg.allin_threshold, inv_p);
      }
      if (cfg.add_allin) {
        add_unique_size(raise_targets, max_invested, min_raise_to, max_invested,
                        cfg.allin_threshold, inv_p);
      }
      std::sort(raise_targets.begin(), raise_targets.end());

      for (float target : raise_targets) {
        int32_t child = static_cast<int32_t>(tree.nodes.size());
        TreeNode cn{};
        cn.type = NodeType::Action;
        cn.player = opp;
        cn.parent = node_id;
        cn.invested[0] = tree.nodes[node_id].invested[0];
        cn.invested[1] = tree.nodes[node_id].invested[1];
        cn.invested[p] = target;
        cn.pot = cfg.initial_pot + cn.invested[0] + cn.invested[1];
        cn.action_node_id = static_cast<int32_t>(tree.action_nodes.size());
        tree.action_nodes.push_back(child);
        tree.nodes.push_back(cn);

        bool is_allin = std::abs(target - max_invested) < 1e-3f;
        local_actions.push_back(
            {is_allin ? ActionInfo::Kind::AllIn : ActionInfo::Kind::Raise, target - inv_p, child});
      }
    }
  } else {
    // Not facing a bet: Check, and optional Bets.
    if (opp_checked) {
      // Check-check -> Showdown on river.
      int32_t sd_child = static_cast<int32_t>(tree.nodes.size());
      TreeNode sn{};
      sn.type = NodeType::Showdown;
      sn.parent = node_id;
      sn.invested[0] = tree.nodes[node_id].invested[0];
      sn.invested[1] = tree.nodes[node_id].invested[1];
      sn.pot = pot;
      sn.rake = compute_rake(cfg, sn.pot);
      sn.showdown_id = static_cast<int32_t>(tree.showdown_nodes.size());
      tree.showdown_nodes.push_back(sd_child);
      tree.nodes.push_back(sn);
      local_actions.push_back({ActionInfo::Kind::Check, 0.0f, sd_child});
    } else {
      // OOP checks -> IP to act.
      int32_t chk_child = static_cast<int32_t>(tree.nodes.size());
      TreeNode cn{};
      cn.type = NodeType::Action;
      cn.player = opp;
      cn.parent = node_id;
      cn.invested[0] = tree.nodes[node_id].invested[0];
      cn.invested[1] = tree.nodes[node_id].invested[1];
      cn.pot = pot;
      cn.action_node_id = static_cast<int32_t>(tree.action_nodes.size());
      tree.action_nodes.push_back(chk_child);
      tree.nodes.push_back(cn);
      local_actions.push_back({ActionInfo::Kind::Check, 0.0f, chk_child});
    }

    if (inv_p < max_invested - 1e-4f) {
      const auto& sizes = (p == 0) ? cfg.oop_bet_sizes : cfg.ip_bet_sizes;
      std::vector<float> bet_targets;
      for (float frac : sizes) {
        float target = inv_p + frac * pot;
        add_unique_size(bet_targets, target, inv_p + 1.0f, max_invested,
                        cfg.allin_threshold, inv_p);
      }
      if (cfg.add_allin && !sizes.empty()) {
        add_unique_size(bet_targets, max_invested, inv_p + 1.0f, max_invested,
                        cfg.allin_threshold, inv_p);
      }
      std::sort(bet_targets.begin(), bet_targets.end());

      for (float target : bet_targets) {
        int32_t child = static_cast<int32_t>(tree.nodes.size());
        TreeNode cn{};
        cn.type = NodeType::Action;
        cn.player = opp;
        cn.parent = node_id;
        cn.invested[0] = tree.nodes[node_id].invested[0];
        cn.invested[1] = tree.nodes[node_id].invested[1];
        cn.invested[p] = target;
        cn.pot = cfg.initial_pot + cn.invested[0] + cn.invested[1];
        cn.action_node_id = static_cast<int32_t>(tree.action_nodes.size());
        tree.action_nodes.push_back(child);
        tree.nodes.push_back(cn);

        bool is_allin = std::abs(target - max_invested) < 1e-3f;
        local_actions.push_back(
            {is_allin ? ActionInfo::Kind::AllIn : ActionInfo::Kind::Bet, target - inv_p, child});
      }
    }
  }

  tree.nodes[node_id].action_offset = static_cast<int32_t>(tree.actions.size());
  tree.nodes[node_id].num_actions = static_cast<uint8_t>(local_actions.size());
  for (const auto& a : local_actions) tree.actions.push_back(a);

  // Recurse into action children.
  for (const auto& a : local_actions) {
    if (tree.nodes[a.child].type == NodeType::Action) {
      bool is_check = (a.kind == ActionInfo::Kind::Check);
      int next_raises = is_check ? raises_done : (raises_done + 1);
      build_recursive(tree, a.child, next_raises, is_check);
    }
  }
}

}  // namespace

GameTree GameTree::build_river(const BetTreeConfig& cfg) {
  GameTree tree;
  tree.config = cfg;

  TreeNode root{};
  root.type = NodeType::Action;
  root.player = 0;  // OOP acts first
  root.parent = -1;
  root.pot = cfg.initial_pot;
  root.action_node_id = 0;
  tree.action_nodes.push_back(0);
  tree.nodes.push_back(root);

  build_recursive(tree, 0, 0, false);

  tree.node_edge_offset.resize(tree.action_nodes.size());
  int32_t offset = 0;
  for (size_t i = 0; i < tree.action_nodes.size(); ++i) {
    tree.node_edge_offset[i] = offset;
    offset += tree.nodes[tree.action_nodes[i]].num_actions;
  }
  tree.total_action_edges = offset;
  return tree;
}

std::string GameTree::action_label(const ActionInfo& a) const {
  char buf[32];
  switch (a.kind) {
    case ActionInfo::Kind::Fold: return "Fold";
    case ActionInfo::Kind::Check: return "Check";
    case ActionInfo::Kind::Call:
      std::snprintf(buf, sizeof(buf), "Call %.1f", a.amount);
      return buf;
    case ActionInfo::Kind::Bet:
      std::snprintf(buf, sizeof(buf), "Bet %.1f", a.amount);
      return buf;
    case ActionInfo::Kind::Raise:
      std::snprintf(buf, sizeof(buf), "Raise %.1f", a.amount);
      return buf;
    case ActionInfo::Kind::AllIn:
      std::snprintf(buf, sizeof(buf), "AllIn %.1f", a.amount);
      return buf;
  }
  return "?";
}

}  // namespace solver
