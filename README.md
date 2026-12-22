# `solver-engine`

High-performance, data-oriented **C++23 + CUDA** poker solver engine supporting **PLO4**, **NLHE**, and **PLO5** — with zero-abstraction GPU PCFR+, exact Best Response exploitability verification, a vectorized semantic query & "Why?" neighbor-diff engine, a stable `extern "C"` shared library ABI, and a live streaming NDJSON daemon.

## Architecture Highlights

- **Parameterized $O(N)$ $k$-card Inclusion-Exclusion Showdown:** Exact card removal in linear time for **NLHE ($k=2$)**, **PLO4 ($k=4$, 178,365 combos)**, and **PLO5 ($k=5$, 1,533,939 combos)** — running in 68 KB GPU dynamic shared memory with warp-reduced accumulators.
- **BF16 Regret/Strategy Compression + FP32 Accumulators:** Zero overflow risk, ~45% VRAM reduction, zero exploitability loss.
- **Lossless $S_4$ Suit Isomorphism:** Automatic board-symmetry detection with exact orbit scatter-add for canonical river runouts on Turn (35/48 on two-tone, 22/48 on monotone).
- **Active-Range Compaction:** Strips dead combos automatically while preserving rank-grouped invariants.
- **Exact + Hybrid Flop Solving:**
  - **NLHE:** 100% exact 3-street GPU Flop solver (all 49 turns × 48 rivers = 2,352 subgames in VRAM) with exact 3-street Best Response verifier and per-rank bunched turn/river runout weighting (`set_runout_rank_weights()`).
  - **PLO4:** Depth-limited 211,876-combo GPU Flop PCFR+ solver with in-VRAM **CFV-Net** leaf evaluator + Depth-2 / Depth-3 exact GPU Flop solvers + seamless `drill_down_to_turn()` into the exact GPU Turn solver.
- **Multi-GPU Coupled Preflop Solvers (`tools/`):**
  - **`solve_nlhe_preflop`:** Full 1,755-canonical-flop stratified mini-batch HU NLHE preflop solver supporting Limp / Open / Iso / Limp-3B / 3B / 4B / 5B and multi-node All-Ins at 50bb / 100bb / 200bb.
  - **`solve_mtt_preflop`:** 8-Max Multiway MTT preflop solver (112k-node tree with BBA, Limp, 2.2x Open, Iso, 3B/Squeeze, All-In, 2-way 3-street GPU postflop + 3-way multiway postflop) featuring **exact without-replacement 52-card folded-player bunching** across Preflop, Flop, Turn, and River, plus 600-node Monker-style BFS tree JSON export.
  - **`solve_nlhe_pack`:** Multi-GPU batch postflop pack solver for instant Trainer & Explorer range libraries.
- **World-Class Engine Interface:**
  - **Semantic Hand Classifier** (`< 1.5 ms` over 178k PLO4 combos: made hands, draws/wraps, nut blockers) + `< 0.15 ms` 12×7 Semantic Matrix aggregator + **"Why?" 1-card neighbor diff**.
  - **PPT / Monker / NLHE Range Parser** (`AA$ds`, `KQJT!RR`, `JJ-77, AQs+`, weights).
  - **Stable `extern "C"` ABI** (`include/solver_engine/c_api.h` → `libsolver_engine_shared.so`) for Rust/Tauri, Python, Go, or Node.
  - **Streaming NDJSON Daemon** (`solver_engine_daemon`) for live progressive solves, mid-solve GPU node-locking, and instant queries.

## Verified Benchmarks (RTX 5070 Ti + Core Ultra 9 285K, Zero Abstraction)

| Benchmark | Combos / Scale | Time | Exploitability (% pot) | VRAM |
|---|---:|---:|---:|---:|
| **PLO4 River** (21-node tree, realistic 25% range) | 44,592 | **0.61 s** (200 iters) | **0.0565%** | 19.7 MB |
| **PLO4 River** (21-node tree, full 100% ranges) | 178,365 | **1.13 s / 2.15 s** (100/200) | **0.1410% / 0.0576%** | ~40 MB |
| **PLO4 Turn** (all 48 rivers, full 100% ranges) | 194,580 × 35/48 canon | **6.03 s** (100 iters) | **0.1390%** | 1.95 GB |
| **PLO4 Hybrid CFV-Net Flop** (21-node tree) | 211,876 | **1.36 s** (100 iters) | *(+ 3.3s exact Turn drill-down)* | 148 MB |
| **NLHE River** (21-node tree, CPU / CUDA) | 1,081 | **26 ms / 53 ms** (200 iters) | **0.0726% / 0.0689%** | ~1 MB |
| **NLHE Turn** (all 48 rivers, CUDA) | 1,128 × 35/48 canon | **0.17 s** (200 iters) | **0.0799%** | 16.9 MB |
| **NLHE Exact 3-Street Flop** (2,352 rivers, CUDA) | 1,176 × 49 × 48 | **2.67 s** (100 iters) | **0.3197%** | 1.11 GB |
| **PLO5 River Showdown** (CPU $O(N)$ oracle check) | 1,533,939 | Verified exact (`3.8e-6`) | — | — |
| **Semantic Matrix Aggregation** (53k PLO4 combos) | 53,287 | **0.12 ms** | — | — |

## Build & Run

```bash
export PATH="/usr/local/cuda/bin:$PATH"
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build

# Run full verification suite
./build/test_phase0
./build/test_phase1
./build/test_phase1_turn
./build/test_phase2_semantic
./build/test_phase3_flop
./build/test_interface
```

## Streaming Daemon Example

```bash
./build/solver_engine_daemon <<'EOF'
{"cmd":"ping"}
{"cmd":"solve_river","variant":"plo4","board":"AsKd9s6s2h","oop":"AA,KK,AK**,KQ**","ip":"AA,KK,AK**","pot":100,"stack":100,"bets":[0.5,1.0],"iters":150,"stream_every":50}
{"cmd":"node_lock","node_id":0,"range":"AA","freqs":[1.0,0.0,0.0],"iters":50}
{"cmd":"quit"}
EOF
```
