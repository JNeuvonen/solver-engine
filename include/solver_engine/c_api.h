#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Game variants supported by solver-engine.
typedef enum SeVariant {
  SE_VARIANT_NLHE = 2,
  SE_VARIANT_PLO4 = 4,
  SE_VARIANT_PLO5 = 5,
} SeVariant;

typedef struct SeBetTreeConfig {
  float initial_pot;
  float effective_stack;
  const float* oop_bet_sizes;
  int32_t num_oop_bets;
  const float* ip_bet_sizes;
  int32_t num_ip_bets;
  const float* oop_raise_sizes;
  int32_t num_oop_raises;
  const float* ip_raise_sizes;
  int32_t num_ip_raises;
  float allin_threshold;
  int32_t add_allin;
  int32_t max_raises;
  float rake_rate;
  float rake_cap;
} SeBetTreeConfig;

typedef struct SeExploitability {
  double oop_br_ev;
  double ip_br_ev;
  double exploitability;
  double exploitability_pct;
} SeExploitability;

typedef struct SeSemanticCell {
  int32_t made_bucket;
  int32_t draw_bucket;
  int32_t combo_count;
  double reach_sum;
  double avg_ev;
  double action_freq[8];
} SeSemanticCell;

typedef struct SeWhyNeighbor {
  char hand_str[16];
  char swap_desc[16];
  char primary_reason[64];
  float l1_strategy_diff;
  float ev_delta;
  float freqs[8];
} SeWhyNeighbor;

typedef struct SeRiverSolver SeRiverSolver;
typedef struct SeTurnSolver SeTurnSolver;

// Engine metadata.
const char* se_version(void);
int32_t se_has_cuda(void);

// Parses NLHE or PLO4 range syntax into a caller-provided float array.
// Returns number of non-zero combos, or -1 on error.
int32_t se_parse_range(SeVariant variant, const char* expr, float* out_weights, int32_t max_len);

// River solver lifecycle & operations (automatically compacts active ranges!).
SeRiverSolver* se_river_create(SeVariant variant,
                               const char* board_10char,
                               const SeBetTreeConfig* cfg,
                               const char* oop_range_expr,
                               const char* ip_range_expr,
                               int32_t use_gpu);

void se_river_destroy(SeRiverSolver* solver);
int32_t se_river_num_active_combos(const SeRiverSolver* solver);
int32_t se_river_num_action_nodes(const SeRiverSolver* solver);
int32_t se_river_node_num_actions(const SeRiverSolver* solver, int32_t action_node_id);

int32_t se_river_step(SeRiverSolver* solver, int32_t num_iterations);
int32_t se_river_exploitability(const SeRiverSolver* solver, SeExploitability* out_exp);

// Lock a subset of hands (specified by range syntax) at action_node_id to fixed_freqs[num_actions].
int32_t se_river_lock_range(SeRiverSolver* solver,
                            int32_t action_node_id,
                            const char* range_expr,
                            const float* fixed_freqs,
                            int32_t num_actions);

// Aggregates a node's strategy + EV into non-empty SemanticMatrix cells (max 84 cells = 12x7).
// Returns number of non-empty cells written, or -1 on error.
int32_t se_river_query_semantic_matrix(const SeRiverSolver* solver,
                                       int32_t action_node_id,
                                       uint8_t required_blockers,
                                       SeSemanticCell* out_cells,
                                       int32_t max_cells);

// Finds top strategic 1-card neighbors explaining why a hand takes its action.
// Returns number of neighbors written, or -1 on error.
int32_t se_river_query_why_diff(const SeRiverSolver* solver,
                                int32_t action_node_id,
                                const char* hand_str,
                                SeWhyNeighbor* out_neighbors,
                                int32_t max_neighbors);

// Turn solver lifecycle & operations (GPU-accelerated with automatic canonical river isomorphism).
SeTurnSolver* se_turn_create(SeVariant variant,
                             const char* board_8char,
                             const SeBetTreeConfig* turn_cfg,
                             const SeBetTreeConfig* river_cfg,
                             const char* oop_range_expr,
                             const char* ip_range_expr);

void se_turn_destroy(SeTurnSolver* solver);
int32_t se_turn_step(SeTurnSolver* solver, int32_t num_iterations);
int32_t se_turn_exploitability(const SeTurnSolver* solver, SeExploitability* out_exp);
int32_t se_turn_canonical_rivers(const SeTurnSolver* solver);

#ifdef __cplusplus
}
#endif
