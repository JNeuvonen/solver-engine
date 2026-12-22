#include "solver_engine/showdown.hpp"

#include <array>
#include <cassert>

namespace solver {
namespace {

inline int32_t fast_colex2(int c0, int c1) noexcept {
  return c0 + ((c1 * (c1 - 1)) >> 1);
}

inline int32_t fast_colex3(int c0, int c1, int c2) noexcept {
  return c0 + ((c1 * (c1 - 1)) >> 1) + ((c2 * (c2 - 1) * (c2 - 2)) / 6);
}

inline int32_t fast_colex4(int c0, int c1, int c2, int c3) noexcept {
  return c0 + kComb.ncr[c1][2] + kComb.ncr[c2][3] + kComb.ncr[c3][4];
}

void showdown_cpu_k2(const SortedRiverHands& hands,
                     std::span<const float> opp,
                     std::span<float> out_ev,
                     std::span<float> out_disjoint) {
  const int n = hands.num_combos;
  const int num_ranks = hands.num_ranks;
  const uint32_t* __restrict__ packed = hands.sorted_packed.data();

  float r0 = 0.0f;
  float r1[kRiverRemaining]{};
  float w_plus_wt[kNumNlheRiverCombos];

  for (int g = 0; g < num_ranks; ++g) {
    const int beg = hands.rank_offsets[g];
    const int end = hands.rank_offsets[g + 1];

    for (int s = beg; s < end; ++s) {
      const uint32_t p = packed[s];
      w_plus_wt[s] = r0 - r1[p & 0xFF] - r1[(p >> 8) & 0xFF];
    }

    for (int s = beg; s < end; ++s) {
      const float w = opp[s];
      if (w == 0.0f) continue;
      const uint32_t p = packed[s];
      r0 += w;
      r1[p & 0xFF] += w;
      r1[(p >> 8) & 0xFF] += w;
    }

    for (int s = beg; s < end; ++s) {
      const uint32_t p = packed[s];
      w_plus_wt[s] += (r0 - r1[p & 0xFF] - r1[(p >> 8) & 0xFF] + opp[s]);
    }
  }

  const bool write_disjoint = !out_disjoint.empty();
  for (int s = 0; s < n; ++s) {
    const uint32_t p = packed[s];
    const float d_all = r0 - r1[p & 0xFF] - r1[(p >> 8) & 0xFF] + opp[s];
    out_ev[s] = w_plus_wt[s] - d_all;
    if (write_disjoint) out_disjoint[s] = d_all;
  }
}

void showdown_cpu_k4(const SortedRiverHands& hands,
                     std::span<const float> opp,
                     std::span<float> out_ev,
                     std::span<float> out_disjoint) {
  const int n = hands.num_combos;
  const int num_ranks = hands.num_ranks;
  const uint32_t* __restrict__ packed = hands.sorted_packed.data();

  constexpr int kR2Size = choose(kRiverRemaining, 2);  // 1,081
  constexpr int kR3Size = choose(kRiverRemaining, 3);  // 16,215

  double r0 = 0.0;
  std::array<double, kRiverRemaining> r1{};
  std::vector<double> r2(kR2Size, 0.0);
  std::vector<double> r3(kR3Size, 0.0);
  std::vector<double> w_plus_wt(n);

  auto query_inc_exc = [&](uint32_t p) noexcept -> double {
    const int c0 = p & 0xFF;
    const int c1 = (p >> 8) & 0xFF;
    const int c2 = (p >> 16) & 0xFF;
    const int c3 = (p >> 24) & 0xFF;

    const double s1 = r1[c0] + r1[c1] + r1[c2] + r1[c3];
    const double s2 = r2[fast_colex2(c0, c1)] + r2[fast_colex2(c0, c2)] +
                      r2[fast_colex2(c0, c3)] + r2[fast_colex2(c1, c2)] +
                      r2[fast_colex2(c1, c3)] + r2[fast_colex2(c2, c3)];
    const double s3 = r3[fast_colex3(c0, c1, c2)] + r3[fast_colex3(c0, c1, c3)] +
                      r3[fast_colex3(c0, c2, c3)] + r3[fast_colex3(c1, c2, c3)];
    return r0 - s1 + s2 - s3;
  };

  for (int g = 0; g < num_ranks; ++g) {
    const int beg = hands.rank_offsets[g];
    const int end = hands.rank_offsets[g + 1];

    // Query W(s) before adding group g.
    for (int s = beg; s < end; ++s) {
      w_plus_wt[s] = query_inc_exc(packed[s]);
    }

    // Add group g into R0..R3.
    for (int s = beg; s < end; ++s) {
      const double w = static_cast<double>(opp[s]);
      if (w == 0.0) continue;
      const uint32_t p = packed[s];
      const int c0 = p & 0xFF;
      const int c1 = (p >> 8) & 0xFF;
      const int c2 = (p >> 16) & 0xFF;
      const int c3 = (p >> 24) & 0xFF;

      r0 += w;
      r1[c0] += w;
      r1[c1] += w;
      r1[c2] += w;
      r1[c3] += w;

      r2[fast_colex2(c0, c1)] += w;
      r2[fast_colex2(c0, c2)] += w;
      r2[fast_colex2(c0, c3)] += w;
      r2[fast_colex2(c1, c2)] += w;
      r2[fast_colex2(c1, c3)] += w;
      r2[fast_colex2(c2, c3)] += w;

      r3[fast_colex3(c0, c1, c2)] += w;
      r3[fast_colex3(c0, c1, c3)] += w;
      r3[fast_colex3(c0, c2, c3)] += w;
      r3[fast_colex3(c1, c2, c3)] += w;
    }

    // Add W(s) + T(s) after adding group g.
    for (int s = beg; s < end; ++s) {
      w_plus_wt[s] += query_inc_exc(packed[s]) + static_cast<double>(opp[s]);
    }
  }

  const bool write_disjoint = !out_disjoint.empty();
  for (int s = 0; s < n; ++s) {
    const double d_all = query_inc_exc(packed[s]) + static_cast<double>(opp[s]);
    out_ev[s] = static_cast<float>(w_plus_wt[s] - d_all);
    if (write_disjoint) out_disjoint[s] = static_cast<float>(d_all);
  }
}

void showdown_cpu_k5(const SortedRiverHands& hands,
                     std::span<const float> opp,
                     std::span<float> out_ev,
                     std::span<float> out_disjoint) {
  const int n = hands.num_combos;
  const int num_ranks = hands.num_ranks;
  const uint32_t* __restrict__ packed = hands.sorted_packed.data();

  constexpr int kR2Size = choose(kRiverRemaining, 2);  // 1,081
  constexpr int kR3Size = choose(kRiverRemaining, 3);  // 16,215
  constexpr int kR4Size = choose(kRiverRemaining, 4);  // 178,365

  double r0 = 0.0;
  std::array<double, kRiverRemaining> r1{};
  std::vector<double> r2(kR2Size, 0.0);
  std::vector<double> r3(kR3Size, 0.0);
  std::vector<double> r4(kR4Size, 0.0);
  std::vector<double> w_plus_wt(n);

  auto query_inc_exc = [&](uint32_t p) noexcept -> double {
    const int c0 = p & 0x3F;
    const int c1 = (p >> 6) & 0x3F;
    const int c2 = (p >> 12) & 0x3F;
    const int c3 = (p >> 18) & 0x3F;
    const int c4 = (p >> 24) & 0x3F;

    const double s1 = r1[c0] + r1[c1] + r1[c2] + r1[c3] + r1[c4];
    const double s2 =
        r2[fast_colex2(c0, c1)] + r2[fast_colex2(c0, c2)] + r2[fast_colex2(c0, c3)] +
        r2[fast_colex2(c0, c4)] + r2[fast_colex2(c1, c2)] + r2[fast_colex2(c1, c3)] +
        r2[fast_colex2(c1, c4)] + r2[fast_colex2(c2, c3)] + r2[fast_colex2(c2, c4)] +
        r2[fast_colex2(c3, c4)];
    const double s3 =
        r3[fast_colex3(c0, c1, c2)] + r3[fast_colex3(c0, c1, c3)] + r3[fast_colex3(c0, c1, c4)] +
        r3[fast_colex3(c0, c2, c3)] + r3[fast_colex3(c0, c2, c4)] + r3[fast_colex3(c0, c3, c4)] +
        r3[fast_colex3(c1, c2, c3)] + r3[fast_colex3(c1, c2, c4)] + r3[fast_colex3(c1, c3, c4)] +
        r3[fast_colex3(c2, c3, c4)];
    const double s4 =
        r4[fast_colex4(c0, c1, c2, c3)] + r4[fast_colex4(c0, c1, c2, c4)] +
        r4[fast_colex4(c0, c1, c3, c4)] + r4[fast_colex4(c0, c2, c3, c4)] +
        r4[fast_colex4(c1, c2, c3, c4)];
    return r0 - s1 + s2 - s3 + s4;
  };

  for (int g = 0; g < num_ranks; ++g) {
    const int beg = hands.rank_offsets[g];
    const int end = hands.rank_offsets[g + 1];

    for (int s = beg; s < end; ++s) w_plus_wt[s] = query_inc_exc(packed[s]);

    for (int s = beg; s < end; ++s) {
      const double w = static_cast<double>(opp[s]);
      if (w == 0.0) continue;
      const uint32_t p = packed[s];
      const int c0 = p & 0x3F;
      const int c1 = (p >> 6) & 0x3F;
      const int c2 = (p >> 12) & 0x3F;
      const int c3 = (p >> 18) & 0x3F;
      const int c4 = (p >> 24) & 0x3F;

      r0 += w;
      r1[c0] += w; r1[c1] += w; r1[c2] += w; r1[c3] += w; r1[c4] += w;

      r2[fast_colex2(c0, c1)] += w; r2[fast_colex2(c0, c2)] += w; r2[fast_colex2(c0, c3)] += w;
      r2[fast_colex2(c0, c4)] += w; r2[fast_colex2(c1, c2)] += w; r2[fast_colex2(c1, c3)] += w;
      r2[fast_colex2(c1, c4)] += w; r2[fast_colex2(c2, c3)] += w; r2[fast_colex2(c2, c4)] += w;
      r2[fast_colex2(c3, c4)] += w;

      r3[fast_colex3(c0, c1, c2)] += w; r3[fast_colex3(c0, c1, c3)] += w;
      r3[fast_colex3(c0, c1, c4)] += w; r3[fast_colex3(c0, c2, c3)] += w;
      r3[fast_colex3(c0, c2, c4)] += w; r3[fast_colex3(c0, c3, c4)] += w;
      r3[fast_colex3(c1, c2, c3)] += w; r3[fast_colex3(c1, c2, c4)] += w;
      r3[fast_colex3(c1, c3, c4)] += w; r3[fast_colex3(c2, c3, c4)] += w;

      r4[fast_colex4(c0, c1, c2, c3)] += w; r4[fast_colex4(c0, c1, c2, c4)] += w;
      r4[fast_colex4(c0, c1, c3, c4)] += w; r4[fast_colex4(c0, c2, c3, c4)] += w;
      r4[fast_colex4(c1, c2, c3, c4)] += w;
    }

    // For odd k=5, the self-hand correction term (-1)^5 * opp[s] is MINUS opp[s]!
    for (int s = beg; s < end; ++s) {
      w_plus_wt[s] += query_inc_exc(packed[s]) - static_cast<double>(opp[s]);
    }
  }

  const bool write_disjoint = !out_disjoint.empty();
  for (int s = 0; s < n; ++s) {
    const double d_all = query_inc_exc(packed[s]) - static_cast<double>(opp[s]);
    out_ev[s] = static_cast<float>(w_plus_wt[s] - d_all);
    if (write_disjoint) out_disjoint[s] = static_cast<float>(d_all);
  }
}

}  // namespace

void showdown_cpu(const SortedRiverHands& hands,
                  std::span<const float> opp_sorted,
                  std::span<float> out_ev,
                  std::span<float> out_disjoint) {
  assert(static_cast<int>(opp_sorted.size()) == hands.num_combos);
  assert(static_cast<int>(out_ev.size()) == hands.num_combos);
  if (hands.k == 2) {
    showdown_cpu_k2(hands, opp_sorted, out_ev, out_disjoint);
  } else if (hands.k == 4) {
    showdown_cpu_k4(hands, opp_sorted, out_ev, out_disjoint);
  } else {
    assert(hands.k == 5);
    showdown_cpu_k5(hands, opp_sorted, out_ev, out_disjoint);
  }
}

void showdown_brute_force_oracle(const SortedRiverHands& hands,
                                 std::span<const float> opp_sorted,
                                 std::span<double> out_ev,
                                 std::span<double> out_disjoint) {
  const int n = hands.num_combos;
  const int num_ranks = hands.num_ranks;
  std::vector<uint64_t> masks(n);
  std::vector<int> group_of(n);

  for (int g = 0; g < num_ranks; ++g) {
    for (int s = hands.rank_offsets[g]; s < hands.rank_offsets[g + 1]; ++s) {
      group_of[s] = g;
      const uint32_t p = hands.sorted_packed[s];
      uint64_t m = 0;
      if (hands.k == 5) {
        m = (1ULL << (p & 0x3F)) | (1ULL << ((p >> 6) & 0x3F)) | (1ULL << ((p >> 12) & 0x3F)) |
            (1ULL << ((p >> 18) & 0x3F)) | (1ULL << ((p >> 24) & 0x3F));
      } else {
        m = (1ULL << (p & 0xFF)) | (1ULL << ((p >> 8) & 0xFF));
        if (hands.k == 4) {
          m |= (1ULL << ((p >> 16) & 0xFF)) | (1ULL << ((p >> 24) & 0xFF));
        }
      }
      masks[s] = m;
    }
  }

  // Collect only non-zero opponent hands so brute-force stays fast on sparse test ranges.
  std::vector<int> active;
  active.reserve(n);
  for (int o = 0; o < n; ++o) {
    if (opp_sorted[o] != 0.0f) active.push_back(o);
  }

  const bool write_disjoint = !out_disjoint.empty();
  for (int h = 0; h < n; ++h) {
    const uint64_t mh = masks[h];
    const int gh = group_of[h];
    double win = 0.0, lose = 0.0, tot = 0.0;
    for (int o : active) {
      if (mh & masks[o]) continue;
      const double w = static_cast<double>(opp_sorted[o]);
      tot += w;
      if (group_of[o] < gh) win += w;
      else if (group_of[o] > gh) lose += w;
    }
    out_ev[h] = win - lose;
    if (write_disjoint) out_disjoint[h] = tot;
  }
}

}  // namespace solver
