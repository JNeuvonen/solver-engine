# Lesson: Fixed Small-Flop-Subset Overfitting in PLO4 Preflop Solves

**Date:** 2026-12-20  
**Affected Tool:** `tools/solve_plo4_preflop_coupled.cpp`  
**Affected Run:** `plo4_100bb_rakeless_74f_d3_r222` (`/home/jneuv/plo4_100bb_nolimp_preflop/`)

---

## What Went Wrong

Running 85 outer DCFR iterations over a **fixed 74-flop subset** (out of 1,755 strategically distinct canonical flops) caused the PLO4 preflop solver to **memorize which specific 4-card rank combinations smash those 74 boards**.

### Empirical Smoking Gun (BB vs BTN Open, 100bb HU PLO4)

| Hand (`:ds`) | Monker 5k (all 1,755 flops) | Our 74-Flop Coupled Sim |
|---|---:|---:|
| `9765:ds` | 100.0% 3-bet | 99.4% 3-bet |
| **`9763:ds`** | **0.0% 3-bet (100% Call)** | **99.6% 3-bet** |
| **`8653:ds`** | **0.0% 3-bet** | **1.9% 3-bet** |
| **`J963:ds`** | **0.0% 3-bet** | **0.6% 3-bet** |
| **`K973:ds`** | **0.0% 3-bet** | **1.1% 3-bet** |
| `7542:ds` | 0.0% 3-bet | 0.0% 3-bet |

In real PLO4, `9763:ds` is virtually identical to `8653:ds` and strictly weaker than `J963:ds` / `K973:ds`. Yet DCFR pushed `9763:ds` to **99.6% 3-bet** (and `9763:ss` to **53.3% 3-bet**) because the fixed 74-flop set happened to over-reward `9-7-6-3` combinations (`9c8c7c`, `Qc6c5c`, `5c4d4c`, `Tc6d6c`, `Qc7d7c`, etc.). Even a tiny `+0.02 bb` artifact from a fixed flop subset gets amplified to a pure `100%` action by DCFR.

### Secondary Contributing Factors
1. **Zero rake (`0%`) vs realistic online rake:** Inflated overall BB 3-bet frequency from ~15% (Monker 5k) to `22.1%`, and turned `9763` rainbow/monotone from 100% folds into ~95% flats.
2. **Asymmetric coarse postflop trees inside the preflop solver:** SRP (`pot <= 10bb`) had zero OOP donk and only a single coarse `66% / 100% / 100%` sizing tree, whereas 3BP gave OOP `50% / 75% / 75%` c-bets.
3. **Excessive BTN fold-to-3B (`27.0%` vs Monker's `~9.4%`) and low BTN 4B (`3.4%` vs `6.3%`)**, under-punishing low double-suited 3-bet bluffs.

---

## Mandatory Rule for All Future PLO4 Preflop Solves

**NEVER run multi-iteration coupled preflop solves on a small fixed flop subset (e.g., 74 flops).**

All future PLO4 preflop solves MUST:
1. **Sample / rotate across all 1,755 strategically distinct canonical flops** (either stratified fresh batches drawn across all 1,755 flops every outer iteration, or full 1,755-flop coverage) so no 4-card rank combination can overfit to a fixed board subset.
2. **Validate symmetry / rank smoothness** as a post-solve sanity gate: compare neighboring hand classes (e.g., `9763:ds` vs `8653:ds` vs `J963:ds` vs `T863:ds`). A >20% discontinuity between adjacent non-premium double-suited hands is an automatic fail indicating flop-subset overfitting.
3. **Match target game rake** (`0%` only when explicitly studying rakeless; otherwise match live/online rake structure).
4. **Keep SRP / 3BP / 4BP postflop sizing abstractions balanced** so neither flatting nor 3-betting gets an artificial tree-abstraction edge.
