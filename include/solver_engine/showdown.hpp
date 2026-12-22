#pragma once

#include <cstdint>
#include <memory>
#include <span>

#include "solver_engine/hand_eval.hpp"

namespace solver {

// Computes exact signed showdown EV in O(N) via k-card inclusion-exclusion on CPU.
// Input opp_sorted is indexed in SortedRiverHands order [0 .. num_combos - 1].
// Output out_ev[s] = win_reach(s) - lose_reach(s), and optional out_disjoint[s] = total_disjoint(s).
void showdown_cpu(const SortedRiverHands& hands,
                  std::span<const float> opp_sorted,
                  std::span<float> out_ev,
                  std::span<float> out_disjoint = {});

// Brute-force O(N^2) double-precision oracle for unit-test verification.
void showdown_brute_force_oracle(const SortedRiverHands& hands,
                                 std::span<const float> opp_sorted,
                                 std::span<double> out_ev,
                                 std::span<double> out_disjoint = {});

#ifdef SOLVER_HAS_CUDA
// Persistent GPU runner for batched (B, N) O(N) inclusion-exclusion showdown.
class CudaShowdownRunner {
 public:
  CudaShowdownRunner(const SortedRiverHands& hands, int batch_size);
  ~CudaShowdownRunner();

  CudaShowdownRunner(const CudaShowdownRunner&) = delete;
  CudaShowdownRunner& operator=(const CudaShowdownRunner&) = delete;

  // Upload batch_size * num_combos floats to device.
  void upload_opp_reach(std::span<const float> host_opp_batch);

  // Execute batched showdown kernel on GPU (async on default stream).
  void run_kernel();

  // Synchronize and copy results back to host.
  void download_results(std::span<float> host_ev_batch,
                        std::span<float> host_disjoint_batch = {});

  // Synchronize GPU stream (for accurate kernel-only benchmarking).
  void sync();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
#endif

}  // namespace solver
