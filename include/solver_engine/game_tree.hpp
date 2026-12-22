#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace solver {

enum class NodeType : uint8_t {
  Action = 0,
  Fold = 1,
  Showdown = 2,
};

struct BetTreeConfig {
  float initial_pot = 100.0f;
  float effective_stack = 100.0f;  // Remaining stack per player at street start

  // Bet/raise sizes as fractions of current pot (e.g. {0.33f, 0.75f, 1.5f}).
  std::vector<float> oop_bet_sizes = {0.5f, 1.0f};
  std::vector<float> ip_bet_sizes = {0.5f, 1.0f};
  std::vector<float> oop_raise_sizes = {0.75f};
  std::vector<float> ip_raise_sizes = {0.75f};

  float allin_threshold = 0.67f;  // Snap bet to all-in if it commits >= threshold of remaining stack
  bool add_allin = true;
  bool no_donk = false;           // Disables OOP leading when IP was previous street's aggressor
  int max_raises = 3;
  float rake_rate = 0.0f;         // e.g. 0.05f for 5%
  float rake_cap = 0.0f;          // Max rake in chips
};

struct ActionInfo {
  enum class Kind : uint8_t { Fold, Check, Call, Bet, Raise, AllIn };
  Kind kind = Kind::Check;
  float amount = 0.0f;  // Additional chips put in on this action (or total street bet)
  int32_t child = -1;
};

struct TreeNode {
  NodeType type = NodeType::Action;
  uint8_t player = 0;         // Acting player (Action) or Winner (Fold); unused for Showdown
  uint8_t num_actions = 0;
  int32_t action_offset = 0;  // Start index into GameTree::actions
  int32_t parent = -1;

  // Compact IDs for flat SoA solver buffers (-1 if not applicable).
  int32_t action_node_id = -1;
  int32_t showdown_id = -1;
  int32_t fold_id = -1;

  float pot = 0.0f;           // Total pot = initial_pot + invested[0] + invested[1]
  float invested[2] = {0.0f, 0.0f};
  float rake = 0.0f;          // Rake deducted at terminal showdown
};

struct GameTree {
  BetTreeConfig config;
  std::vector<TreeNode> nodes;
  std::vector<ActionInfo> actions;

  // Convenience indices grouped by node type.
  std::vector<int32_t> action_nodes;
  std::vector<int32_t> showdown_nodes;
  std::vector<int32_t> fold_nodes;

  // Total sum of num_actions across all Action nodes (for flat regret/strategy buffers).
  int32_t total_action_edges = 0;
  // Offset into flat [total_action_edges * num_combos] buffer for each action_node_id.
  std::vector<int32_t> node_edge_offset;

  static GameTree build_river(const BetTreeConfig& cfg);

  std::string action_label(const ActionInfo& a) const;
};

}  // namespace solver
