#pragma once

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace solver {

using Card = uint8_t;
using CardMask = uint64_t;

inline constexpr int kNumRanks = 13;
inline constexpr int kNumSuits = 4;
inline constexpr int kDeckSize = 52;
inline constexpr int kRiverRemaining = 47;
inline constexpr int kNumNlheRiverCombos = 1081;      // C(47, 2)
inline constexpr int kNumPlo4RiverCombos = 178365;    // C(47, 4)
inline constexpr int kNumPlo5RiverCombos = 1533939;   // C(47, 5)

constexpr int card_rank(Card c) noexcept { return c >> 2; }
constexpr int card_suit(Card c) noexcept { return c & 3; }
constexpr Card make_card(int rank, int suit) noexcept { return static_cast<Card>((rank << 2) | suit); }
constexpr CardMask card_bit(Card c) noexcept { return CardMask{1} << c; }

struct Combinatorics {
  std::array<std::array<int32_t, 6>, 53> ncr{};

  constexpr Combinatorics() noexcept {
    for (int n = 0; n <= 52; ++n) {
      ncr[n][0] = 1;
      for (int k = 1; k <= 5 && k <= n; ++k) {
        ncr[n][k] = ncr[n - 1][k - 1] + ncr[n - 1][k];
      }
    }
  }
};

inline constexpr Combinatorics kComb{};

constexpr int32_t choose(int n, int k) noexcept { return kComb.ncr[n][k]; }

// Co-lexicographic indexing for sorted local card IDs (c0 < c1 < ...).
// Independent of deck size N, branchless, L1-resident table lookups.
constexpr int32_t colex2(int c0, int c1) noexcept {
  return c0 + kComb.ncr[c1][2];
}

constexpr int32_t colex3(int c0, int c1, int c2) noexcept {
  return c0 + kComb.ncr[c1][2] + kComb.ncr[c2][3];
}

constexpr int32_t colex4(int c0, int c1, int c2, int c3) noexcept {
  return c0 + kComb.ncr[c1][2] + kComb.ncr[c2][3] + kComb.ncr[c3][4];
}

inline Card parse_card(std::string_view s) {
  if (s.size() != 2) throw std::invalid_argument("Invalid card string length");
  int r = -1;
  switch (s[0]) {
    case '2': r = 0; break;
    case '3': r = 1; break;
    case '4': r = 2; break;
    case '5': r = 3; break;
    case '6': r = 4; break;
    case '7': r = 5; break;
    case '8': r = 6; break;
    case '9': r = 7; break;
    case 'T': case 't': r = 8; break;
    case 'J': case 'j': r = 9; break;
    case 'Q': case 'q': r = 10; break;
    case 'K': case 'k': r = 11; break;
    case 'A': case 'a': r = 12; break;
    default: throw std::invalid_argument("Invalid card rank");
  }
  int suit = -1;
  switch (s[1]) {
    case 'c': case 'C': suit = 0; break;
    case 'd': case 'D': suit = 1; break;
    case 'h': case 'H': suit = 2; break;
    case 's': case 'S': suit = 3; break;
    default: throw std::invalid_argument("Invalid card suit");
  }
  return make_card(r, suit);
}

inline std::string card_to_str(Card c) {
  static constexpr char kRanks[] = "23456789TJQKA";
  static constexpr char kSuits[] = "cdhs";
  return {kRanks[card_rank(c)], kSuits[card_suit(c)]};
}

inline std::array<Card, 5> parse_river_board(std::string_view s) {
  if (s.size() != 10) throw std::invalid_argument("River board must be 10 chars (e.g. AsKdQhJc2s)");
  std::array<Card, 5> b{};
  CardMask seen = 0;
  for (int i = 0; i < 5; ++i) {
    b[i] = parse_card(s.substr(i * 2, 2));
    if (seen & card_bit(b[i])) throw std::invalid_argument("Duplicate card in board");
    seen |= card_bit(b[i]);
  }
  return b;
}

}  // namespace solver
