#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "solver_engine/c_api.h"

#define REQUIRE(cond, msg)                                                                \
  do {                                                                                    \
    if (!(cond)) {                                                                        \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);                \
      std::exit(1);                                                                       \
    }                                                                                     \
  } while (0)

int main() {
  std::printf("Testing C ABI v%s (CUDA=%d)\n", se_version(), se_has_cuda());

  // 1. Parse PLO4 range via C ABI.
  std::vector<float> w(270725);
  int32_t cnt = se_parse_range(SE_VARIANT_PLO4, "AA$ds", w.data(), static_cast<int32_t>(w.size()));
  REQUIRE(cnt == 864, "C ABI se_parse_range(AA$ds) == 864");

  // 2. Create, step, query semantic matrix, node-lock, and query "Why?" via C ABI.
  float bets[2] = {0.5f, 1.0f};
  float raises[1] = {1.0f};
  SeBetTreeConfig cfg{};
  cfg.initial_pot = 100.0f;
  cfg.effective_stack = 100.0f;
  cfg.oop_bet_sizes = bets; cfg.num_oop_bets = 2;
  cfg.ip_bet_sizes = bets; cfg.num_ip_bets = 2;
  cfg.oop_raise_sizes = raises; cfg.num_oop_raises = 1;
  cfg.ip_raise_sizes = raises; cfg.num_ip_raises = 1;
  cfg.allin_threshold = 0.67f;
  cfg.add_allin = 1;
  cfg.max_raises = 2;

  SeRiverSolver* s = se_river_create(SE_VARIANT_PLO4, "AsKd9s6s2h", &cfg,
                                     "AA, KK, AK**, KQ**, QJ**",
                                     "AA, KK, AK**, KQ**", se_has_cuda());
  REQUIRE(s != nullptr, "se_river_create succeeded");
  int32_t active = se_river_num_active_combos(s);
  REQUIRE(active > 1000, "Active combos compacted > 1000");

  int32_t it = se_river_step(s, 150);
  REQUIRE(it == 150, "Stepped 150 iters");

  SeExploitability exp{};
  REQUIRE(se_river_exploitability(s, &exp) == 0, "Exploitability computed");
  REQUIRE(exp.exploitability_pct < 0.15, "C ABI PLO4 river converged < 0.15% pot");
  std::printf("[PASS] C ABI PLO4 River (%d active combos): Exploit=%.4f%% pot\n",
              active, exp.exploitability_pct);

  SeSemanticCell cells[84];
  int32_t ncells = se_river_query_semantic_matrix(s, 0, 0, cells, 84);
  REQUIRE(ncells >= 5, "Semantic matrix returned >= 5 non-empty made-hand buckets");
  std::printf("[PASS] C ABI Semantic Matrix: %d non-empty buckets\n", ncells);

  // Node-lock AA at root to 100% check via C ABI!
  float lock_f[3] = {1.0f, 0.0f, 0.0f};
  int32_t locked = se_river_lock_range(s, 0, "AA", lock_f, 3);
  REQUIRE(locked > 0, "Locked AA combos at root");
  se_river_step(s, 50);
  std::printf("[PASS] C ABI Node-Lock: locked %d AA combos\n", locked);

  se_river_destroy(s);

  // 3. Turn solver via C ABI (NLHE fast smoke test).
  if (se_has_cuda()) {
    float tbet = 0.75f;
    SeBetTreeConfig tcfg{};
    tcfg.initial_pot = 100.0f;
    tcfg.effective_stack = 150.0f;
    tcfg.oop_bet_sizes = &tbet; tcfg.num_oop_bets = 1;
    tcfg.ip_bet_sizes = &tbet; tcfg.num_ip_bets = 1;
    tcfg.max_raises = 1; tcfg.add_allin = 0;

    SeTurnSolver* ts = se_turn_create(SE_VARIANT_NLHE, "AsKd9s6s", &tcfg, &tcfg, "100%", "100%");
    REQUIRE(ts != nullptr, "se_turn_create succeeded");
    REQUIRE(se_turn_canonical_rivers(ts) == 35, "Canonical rivers == 35 on AsKd9s6s");
    se_turn_step(ts, 100);
    SeExploitability texp{};
    REQUIRE(se_turn_exploitability(ts, &texp) == 0, "Turn exploitability computed");
    REQUIRE(texp.exploitability_pct < 0.30, "C ABI NLHE Turn converged < 0.30% pot");
    std::printf("[PASS] C ABI NLHE Turn (%d/48 canon rivers): Exploit=%.4f%% pot\n",
                se_turn_canonical_rivers(ts), texp.exploitability_pct);
    se_turn_destroy(ts);
  }

  std::printf("\nALL C ABI INTERFACE TESTS PASSED.\n");
  return 0;
}
