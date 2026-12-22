#pragma once

#include <zstd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "solver_engine/cards.hpp"

namespace solver {

inline constexpr uint32_t kMagicPtrnV1 = 0x5054524Eu;  // "PTRN" (fp32 raw)
inline constexpr uint32_t kMagicPtrnV2 = 0x50545232u;  // "PTR2" (u16 prob + fp16 EV + zstd)
inline constexpr uint32_t kMagicPrivV1 = 0x50524956u;  // "PRIV" (fp32 raw)
inline constexpr uint32_t kMagicPrivV2 = 0x50525632u;  // "PRV2" (u16 prob + fp16 EV + zstd)

inline uint16_t float_to_fp16(float f) noexcept {
  uint32_t x = 0;
  std::memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x800000u;
    uint32_t shift = static_cast<uint32_t>(14 - exp);
    return static_cast<uint16_t>(sign | (mant >> shift));
  }
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);  // clamp finite max
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

inline float fp16_to_float(uint16_t h) noexcept {
  uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t x = 0;
  if (exp == 0) {
    if (mant == 0) {
      x = sign;
    } else {
      exp = 1;
      while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
      mant &= 0x3FFu;
      x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    x = sign | 0x7F800000u | (mant << 13);
  } else {
    x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &x, 4);
  return f;
}

inline uint16_t prob_to_u16(float p) noexcept {
  float c = std::clamp(p, 0.0f, 1.0f);
  return static_cast<uint16_t>(c * 65535.0f + 0.5f);
}

inline float u16_to_prob(uint16_t q) noexcept {
  return static_cast<float>(q) * (1.0f / 65535.0f);
}

inline bool write_pturn_v2(const std::string& path,
                           int32_t flop_exit_nid, float pot, float stack,
                           const std::array<Card, 4>& board,
                           const std::vector<std::array<Card, 4>>& act_combos,
                           const std::vector<float>& oop_reach,
                           const std::vector<float>& ip_reach,
                           const std::vector<float>& avg,
                           const std::vector<float>& evs,
                           int zstd_level = 3) {
  const uint32_t n_comb = static_cast<uint32_t>(act_combos.size());
  if (n_comb == 0) return false;
  const uint32_t n_edges = static_cast<uint32_t>(avg.size() / n_comb);
  const size_t ne_c = static_cast<size_t>(n_edges) * n_comb;
  const size_t raw_bytes = static_cast<size_t>(n_comb) * 4
                         + static_cast<size_t>(n_comb) * 2 * 2
                         + ne_c * 2 * 2;
  std::vector<uint8_t> raw(raw_bytes);
  uint8_t* p = raw.data();
  std::memcpy(p, act_combos.data(), static_cast<size_t>(n_comb) * 4);
  p += static_cast<size_t>(n_comb) * 4;
  auto* u16 = reinterpret_cast<uint16_t*>(p);
  for (uint32_t i = 0; i < n_comb; ++i) *u16++ = prob_to_u16(oop_reach[i]);
  for (uint32_t i = 0; i < n_comb; ++i) *u16++ = prob_to_u16(ip_reach[i]);
  for (size_t i = 0; i < ne_c; ++i) *u16++ = prob_to_u16(avg[i]);
  for (size_t i = 0; i < ne_c; ++i) *u16++ = float_to_fp16(evs[i]);

  const size_t bound = ZSTD_compressBound(raw_bytes);
  std::vector<uint8_t> comp(bound);
  const size_t csz = ZSTD_compress(comp.data(), bound, raw.data(), raw_bytes, zstd_level);
  if (ZSTD_isError(csz)) return false;

  const std::string tmp = path + ".tmp";
  std::ofstream ofs(tmp, std::ios::binary);
  if (!ofs) return false;
  const uint32_t magic = kMagicPtrnV2;
  const uint8_t brd[4] = {board[0], board[1], board[2], board[3]};
  const uint64_t csz64 = static_cast<uint64_t>(csz);
  ofs.write(reinterpret_cast<const char*>(&magic), 4);
  ofs.write(reinterpret_cast<const char*>(&flop_exit_nid), 4);
  ofs.write(reinterpret_cast<const char*>(&pot), 4);
  ofs.write(reinterpret_cast<const char*>(&stack), 4);
  ofs.write(reinterpret_cast<const char*>(brd), 4);
  ofs.write(reinterpret_cast<const char*>(&n_comb), 4);
  ofs.write(reinterpret_cast<const char*>(&n_edges), 4);
  ofs.write(reinterpret_cast<const char*>(&csz64), 8);
  ofs.write(reinterpret_cast<const char*>(comp.data()), static_cast<std::streamsize>(csz));
  ofs.close();
  if (!ofs) { std::remove(tmp.c_str()); return false; }
  return std::rename(tmp.c_str(), path.c_str()) == 0;
}

inline bool write_priver_v2(const std::string& path,
                            int32_t flop_exit_nid, int32_t turn_exit_nid,
                            float pot, float stack,
                            const std::array<Card, 5>& board,
                            const std::vector<std::array<Card, 4>>& act_combos,
                            const std::vector<float>& oop_reach,
                            const std::vector<float>& ip_reach,
                            const std::vector<float>& avg,
                            const std::vector<float>& evs,
                            int zstd_level = 3) {
  const uint32_t n_comb = static_cast<uint32_t>(act_combos.size());
  if (n_comb == 0) return false;
  const uint32_t n_edges = static_cast<uint32_t>(avg.size() / n_comb);
  const size_t ne_c = static_cast<size_t>(n_edges) * n_comb;
  const size_t raw_bytes = static_cast<size_t>(n_comb) * 4
                         + static_cast<size_t>(n_comb) * 2 * 2
                         + ne_c * 2 * 2;
  std::vector<uint8_t> raw(raw_bytes);
  uint8_t* p = raw.data();
  std::memcpy(p, act_combos.data(), static_cast<size_t>(n_comb) * 4);
  p += static_cast<size_t>(n_comb) * 4;
  auto* u16 = reinterpret_cast<uint16_t*>(p);
  for (uint32_t i = 0; i < n_comb; ++i) *u16++ = prob_to_u16(oop_reach[i]);
  for (uint32_t i = 0; i < n_comb; ++i) *u16++ = prob_to_u16(ip_reach[i]);
  for (size_t i = 0; i < ne_c; ++i) *u16++ = prob_to_u16(avg[i]);
  for (size_t i = 0; i < ne_c; ++i) *u16++ = float_to_fp16(evs[i]);

  const size_t bound = ZSTD_compressBound(raw_bytes);
  std::vector<uint8_t> comp(bound);
  const size_t csz = ZSTD_compress(comp.data(), bound, raw.data(), raw_bytes, zstd_level);
  if (ZSTD_isError(csz)) return false;

  const std::string tmp = path + ".tmp";
  std::ofstream ofs(tmp, std::ios::binary);
  if (!ofs) return false;
  const uint32_t magic = kMagicPrivV2;
  const uint8_t brd[5] = {board[0], board[1], board[2], board[3], board[4]};
  const uint64_t csz64 = static_cast<uint64_t>(csz);
  ofs.write(reinterpret_cast<const char*>(&magic), 4);
  ofs.write(reinterpret_cast<const char*>(&flop_exit_nid), 4);
  ofs.write(reinterpret_cast<const char*>(&turn_exit_nid), 4);
  ofs.write(reinterpret_cast<const char*>(&pot), 4);
  ofs.write(reinterpret_cast<const char*>(&stack), 4);
  ofs.write(reinterpret_cast<const char*>(brd), 5);
  ofs.write(reinterpret_cast<const char*>(&n_comb), 4);
  ofs.write(reinterpret_cast<const char*>(&n_edges), 4);
  ofs.write(reinterpret_cast<const char*>(&csz64), 8);
  ofs.write(reinterpret_cast<const char*>(comp.data()), static_cast<std::streamsize>(csz));
  ofs.close();
  if (!ofs) { std::remove(tmp.c_str()); return false; }
  return std::rename(tmp.c_str(), path.c_str()) == 0;
}

inline bool read_pturn_payload(std::ifstream& ifs, uint32_t magic,
                               uint32_t n_comb, uint32_t n_edges,
                               std::vector<std::array<Card, 4>>& act_combos,
                               std::vector<float>& oop_reach,
                               std::vector<float>& ip_reach,
                               std::vector<float>& avg,
                               std::vector<float>& evs) {
  const size_t ne_c = static_cast<size_t>(n_edges) * n_comb;
  act_combos.resize(n_comb);
  oop_reach.resize(n_comb);
  ip_reach.resize(n_comb);
  avg.resize(ne_c);
  evs.resize(ne_c);
  if (magic == kMagicPtrnV1 || magic == kMagicPrivV1) {
    ifs.read(reinterpret_cast<char*>(act_combos.data()), static_cast<std::streamsize>(n_comb * 4));
    ifs.read(reinterpret_cast<char*>(oop_reach.data()), static_cast<std::streamsize>(n_comb * 4));
    ifs.read(reinterpret_cast<char*>(ip_reach.data()), static_cast<std::streamsize>(n_comb * 4));
    ifs.read(reinterpret_cast<char*>(avg.data()), static_cast<std::streamsize>(ne_c * 4));
    ifs.read(reinterpret_cast<char*>(evs.data()), static_cast<std::streamsize>(ne_c * 4));
    return static_cast<bool>(ifs);
  }
  if (magic == kMagicPtrnV2 || magic == kMagicPrivV2) {
    uint64_t csz64 = 0;
    ifs.read(reinterpret_cast<char*>(&csz64), 8);
    if (!ifs || csz64 == 0 || csz64 > (1ULL << 31)) return false;
    std::vector<uint8_t> comp(static_cast<size_t>(csz64));
    ifs.read(reinterpret_cast<char*>(comp.data()), static_cast<std::streamsize>(csz64));
    if (!ifs) return false;
    const size_t raw_bytes = static_cast<size_t>(n_comb) * 4
                           + static_cast<size_t>(n_comb) * 2 * 2
                           + ne_c * 2 * 2;
    std::vector<uint8_t> raw(raw_bytes);
    const size_t dsz = ZSTD_decompress(raw.data(), raw_bytes, comp.data(), comp.size());
    if (ZSTD_isError(dsz) || dsz != raw_bytes) return false;
    const uint8_t* p = raw.data();
    std::memcpy(act_combos.data(), p, static_cast<size_t>(n_comb) * 4);
    p += static_cast<size_t>(n_comb) * 4;
    const auto* u16 = reinterpret_cast<const uint16_t*>(p);
    for (uint32_t i = 0; i < n_comb; ++i) oop_reach[i] = u16_to_prob(*u16++);
    for (uint32_t i = 0; i < n_comb; ++i) ip_reach[i] = u16_to_prob(*u16++);
    for (size_t i = 0; i < ne_c; ++i) avg[i] = u16_to_prob(*u16++);
    for (size_t i = 0; i < ne_c; ++i) evs[i] = fp16_to_float(*u16++);
    return true;
  }
  return false;
}

}  // namespace solver
