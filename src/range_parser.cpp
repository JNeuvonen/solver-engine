#include "solver_engine/range_parser.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace solver {
namespace {

int parse_rank_char(char ch) noexcept {
  switch (ch) {
    case '2': return 0;
    case '3': return 1;
    case '4': return 2;
    case '5': return 3;
    case '6': return 4;
    case '7': return 5;
    case '8': return 6;
    case '9': return 7;
    case 'T': case 't': return 8;
    case 'J': case 'j': return 9;
    case 'Q': case 'q': return 10;
    case 'K': case 'k': return 11;
    case 'A': case 'a': return 12;
    default: return -1;
  }
}

int parse_suit_char(char ch) noexcept {
  switch (ch) {
    case 'c': case 'C': return 0;
    case 'd': case 'D': return 1;
    case 'h': case 'H': return 2;
    case 's': case 'S': return 3;
    default: return -1;
  }
}

std::string trim(std::string_view sv) {
  size_t b = 0, e = sv.size();
  while (b < e && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
  return std::string(sv.substr(b, e - b));
}

std::vector<std::string> split_char(std::string_view s, char delim) {
  std::vector<std::string> parts;
  size_t start = 0;
  for (size_t i = 0; i <= s.size(); ++i) {
    if (i == s.size() || s[i] == delim) {
      std::string p = trim(s.substr(start, i - start));
      if (!p.empty()) parts.push_back(std::move(p));
      start = i + 1;
    }
  }
  return parts;
}

bool try_parse_float(const std::string& s, float& out) {
  if (s.empty()) return false;
  char* end = nullptr;
  float v = std::strtof(s.c_str(), &end);
  if (end != s.c_str() + s.size()) return false;
  out = v;
  return true;
}

// A single card slot constraint: allowed rank bitmask (13 bits) and suit bitmask (4 bits).
struct CardSlot {
  uint16_t rank_mask = 0x1FFF;
  uint8_t suit_mask = 0x0F;
};

// Backtracking match of 4 slots against 4 cards (c[0..3]).
bool match_4_slots(const std::array<CardSlot, 4>& slots, const int ranks[4], const int suits[4]) {
  static constexpr int kPerms[24][4] = {
      {0, 1, 2, 3}, {0, 1, 3, 2}, {0, 2, 1, 3}, {0, 2, 3, 1}, {0, 3, 1, 2}, {0, 3, 2, 1},
      {1, 0, 2, 3}, {1, 0, 3, 2}, {1, 2, 0, 3}, {1, 2, 3, 0}, {1, 3, 0, 2}, {1, 3, 2, 0},
      {2, 0, 1, 3}, {2, 0, 3, 1}, {2, 1, 0, 3}, {2, 1, 3, 0}, {2, 3, 0, 1}, {2, 3, 1, 0},
      {3, 0, 1, 2}, {3, 0, 2, 1}, {3, 1, 0, 2}, {3, 1, 2, 0}, {3, 2, 0, 1}, {3, 2, 1, 0},
  };
  for (const auto& p : kPerms) {
    if (((slots[0].rank_mask >> ranks[p[0]]) & 1) && ((slots[0].suit_mask >> suits[p[0]]) & 1) &&
        ((slots[1].rank_mask >> ranks[p[1]]) & 1) && ((slots[1].suit_mask >> suits[p[1]]) & 1) &&
        ((slots[2].rank_mask >> ranks[p[2]]) & 1) && ((slots[2].suit_mask >> suits[p[2]]) & 1) &&
        ((slots[3].rank_mask >> ranks[p[3]]) & 1) && ((slots[3].suit_mask >> suits[p[3]]) & 1)) {
      return true;
    }
  }
  return false;
}

enum class PloFilterKind : uint8_t {
  DoubleSuited,
  SingleSuited,
  Rainbow,
  Monotone,
  NoPair,
  OnePair,
  TwoPair,
  TripsOrQuads,
};

struct PloClause {
  bool negate = false;
  bool has_slots = false;
  std::array<CardSlot, 4> slots{};
  bool has_filter = false;
  PloFilterKind filter = PloFilterKind::DoubleSuited;
};

bool eval_plo_filter(PloFilterKind fk, const int ranks[4], const int suits[4]) noexcept {
  int sc[4] = {0, 0, 0, 0};
  ++sc[suits[0]]; ++sc[suits[1]]; ++sc[suits[2]]; ++sc[suits[3]];
  int pairs_suit = 0, max_suit = 0;
  for (int i = 0; i < 4; ++i) {
    if (sc[i] == 2) ++pairs_suit;
    if (sc[i] > max_suit) max_suit = sc[i];
  }

  switch (fk) {
    case PloFilterKind::DoubleSuited: return pairs_suit == 2;
    case PloFilterKind::SingleSuited: return max_suit == 2 && pairs_suit == 1;
    case PloFilterKind::Rainbow: return max_suit == 1;
    case PloFilterKind::Monotone: return max_suit == 4;
    default: break;
  }

  int rc[13]{};
  ++rc[ranks[0]]; ++rc[ranks[1]]; ++rc[ranks[2]]; ++rc[ranks[3]];
  int r_pairs = 0, max_r = 0;
  for (int i = 0; i < 13; ++i) {
    if (rc[i] == 2) ++r_pairs;
    if (rc[i] > max_r) max_r = rc[i];
  }
  switch (fk) {
    case PloFilterKind::NoPair: return max_r == 1;
    case PloFilterKind::OnePair: return max_r == 2 && r_pairs == 1;
    case PloFilterKind::TwoPair: return r_pairs == 2;
    case PloFilterKind::TripsOrQuads: return max_r >= 3;
    default: return true;
  }
}

bool parse_plo_filter_token(std::string_view tok, PloFilterKind& out) {
  if (tok == "ds" || tok == "DS") { out = PloFilterKind::DoubleSuited; return true; }
  if (tok == "ss" || tok == "SS") { out = PloFilterKind::SingleSuited; return true; }
  if (tok == "r" || tok == "R" || tok == "rb" || tok == "RB" || tok == "RR") {
    out = PloFilterKind::Rainbow; return true;
  }
  if (tok == "m" || tok == "M" || tok == "mono") { out = PloFilterKind::Monotone; return true; }
  if (tok == "np" || tok == "NP") { out = PloFilterKind::NoPair; return true; }
  if (tok == "op" || tok == "OP") { out = PloFilterKind::OnePair; return true; }
  if (tok == "2p" || tok == "2P") { out = PloFilterKind::TwoPair; return true; }
  if (tok == "3k" || tok == "trips") { out = PloFilterKind::TripsOrQuads; return true; }
  return false;
}

std::vector<PloClause> parse_plo_term(const std::string& term, float& out_weight) {
  out_weight = 1.0f;
  std::vector<PloClause> clauses;

  // Split by ':' (AND clauses or trailing weight like ":0.5").
  auto colon_parts = split_char(term, ':');
  if (!colon_parts.empty()) {
    float w = 1.0f;
    if (colon_parts.size() >= 2 && try_parse_float(colon_parts.back(), w)) {
      out_weight = std::clamp(w, 0.0f, 1.0f);
      colon_parts.pop_back();
    }
  }

  for (const std::string& raw : colon_parts) {
    // Handle inline $modifiers and !negations inside a token like "AA$ds!RR".
    size_t i = 0;
    while (i < raw.size()) {
      PloClause cl;
      if (raw[i] == '!') {
        cl.negate = true;
        ++i;
      }
      if (i < raw.size() && raw[i] == '$') {
        ++i;
        size_t j = i;
        while (j < raw.size() && raw[j] != '$' && raw[j] != '!') ++j;
        std::string ftok = raw.substr(i, j - i);
        if (!parse_plo_filter_token(ftok, cl.filter)) {
          throw std::invalid_argument("Unknown PLO filter: $" + ftok);
        }
        cl.has_filter = true;
        clauses.push_back(cl);
        i = j;
        continue;
      }
      // Check if remaining token after '!' is a bare filter like "!RR" or "!ds".
      if (cl.negate) {
        size_t j = i;
        while (j < raw.size() && raw[j] != '$' && raw[j] != '!') ++j;
        std::string ftok = raw.substr(i, j - i);
        if (parse_plo_filter_token(ftok, cl.filter)) {
          cl.has_filter = true;
          clauses.push_back(cl);
          i = j;
          continue;
        }
      }

      // Parse up to 4 card slots until '$' or '!' or end.
      cl.has_slots = true;
      int slot_idx = 0;
      while (i < raw.size() && raw[i] != '$' && raw[i] != '!' && slot_idx < 4) {
        CardSlot cs;
        if (raw[i] == '*' || raw[i] == 'x' || raw[i] == 'X') {
          cs.rank_mask = 0x1FFF;
          cs.suit_mask = 0x0F;
          ++i;
        } else if (raw[i] == '[') {
          size_t close = raw.find(']', i);
          if (close == std::string::npos) throw std::invalid_argument("Unclosed '[' in PLO range");
          std::string inside = raw.substr(i + 1, close - i - 1);
          cs.rank_mask = 0;
          if (inside.size() == 3 && inside[1] == '-') {
            int r1 = parse_rank_char(inside[0]);
            int r2 = parse_rank_char(inside[2]);
            if (r1 < 0 || r2 < 0) throw std::invalid_argument("Invalid rank range in [...]");
            if (r1 > r2) std::swap(r1, r2);
            for (int r = r1; r <= r2; ++r) cs.rank_mask |= static_cast<uint16_t>(1u << r);
          } else {
            for (char c : inside) {
              int r = parse_rank_char(c);
              if (r < 0) throw std::invalid_argument("Invalid rank in [...]");
              cs.rank_mask |= static_cast<uint16_t>(1u << r);
            }
          }
          i = close + 1;
          if (i < raw.size() && parse_suit_char(raw[i]) >= 0) {
            cs.suit_mask = static_cast<uint8_t>(1u << parse_suit_char(raw[i]));
            ++i;
          }
        } else {
          int r = parse_rank_char(raw[i]);
          if (r < 0) throw std::invalid_argument("Unexpected char in PLO range: " + raw);
          cs.rank_mask = static_cast<uint16_t>(1u << r);
          ++i;
          if (i < raw.size() && parse_suit_char(raw[i]) >= 0) {
            cs.suit_mask = static_cast<uint8_t>(1u << parse_suit_char(raw[i]));
            ++i;
          }
        }
        cl.slots[slot_idx++] = cs;
      }
      clauses.push_back(cl);
    }
  }
  return clauses;
}

}  // namespace

std::vector<float> parse_nlhe_range(std::string_view expr) {
  constexpr int kTotal = choose(52, 2);  // 1,326
  std::vector<float> w(kTotal, 0.0f);
  std::string trimmed = trim(expr);
  if (trimmed.empty()) return w;
  if (trimmed == "100%" || trimmed == "*" || trimmed == "all") {
    std::fill(w.begin(), w.end(), 1.0f);
    return w;
  }

  auto set_hand = [&](int r1, int r2, int suit_mode, float weight) {
    // suit_mode: 0 = any, 1 = suited, 2 = offsuit
    for (int s1 = 0; s1 < 4; ++s1) {
      for (int s2 = 0; s2 < 4; ++s2) {
        if (r1 == r2 && s1 >= s2) continue;
        if (suit_mode == 1 && s1 != s2) continue;
        if (suit_mode == 2 && s1 == s2) continue;
        int c1 = make_card(r1, s1);
        int c2 = make_card(r2, s2);
        if (c1 > c2) std::swap(c1, c2);
        int idx = colex2(c1, c2);
        w[idx] = std::max(w[idx], weight);
      }
    }
  };

  for (const std::string& raw : split_char(trimmed, ',')) {
    std::string tok = raw;
    float weight = 1.0f;
    size_t colon = tok.find(':');
    if (colon != std::string::npos) {
      if (!try_parse_float(tok.substr(colon + 1), weight)) {
        throw std::invalid_argument("Invalid NLHE weight: " + raw);
      }
      weight = std::clamp(weight, 0.0f, 1.0f);
      tok = tok.substr(0, colon);
    }

    // Specific 4-char combo like "AsKs".
    if (tok.size() == 4 && parse_suit_char(tok[1]) >= 0 && parse_suit_char(tok[3]) >= 0) {
      int c1 = parse_card(tok.substr(0, 2));
      int c2 = parse_card(tok.substr(2, 2));
      if (c1 == c2) throw std::invalid_argument("Duplicate card in combo: " + tok);
      if (c1 > c2) std::swap(c1, c2);
      w[colex2(c1, c2)] = std::max(w[colex2(c1, c2)], weight);
      continue;
    }

    // Range dash like "JJ-77" or "AQs-ATs" or "JTs-87s".
    size_t dash = tok.find('-');
    if (dash != std::string::npos) {
      std::string lo_s = tok.substr(dash + 1);
      std::string hi_s = tok.substr(0, dash);
      int hi1 = parse_rank_char(hi_s[0]), hi2 = parse_rank_char(hi_s[1]);
      int lo1 = parse_rank_char(lo_s[0]), lo2 = parse_rank_char(lo_s[1]);
      int sm = 0;
      if (hi_s.size() == 3) sm = (hi_s[2] == 's' || hi_s[2] == 'S') ? 1 : 2;
      if (hi1 == hi2 && lo1 == lo2) {
        if (lo1 > hi1) std::swap(lo1, hi1);
        for (int r = lo1; r <= hi1; ++r) set_hand(r, r, 0, weight);
      } else if (hi1 == lo1) {
        if (lo2 > hi2) std::swap(lo2, hi2);
        for (int r = lo2; r <= hi2; ++r) set_hand(hi1, r, sm, weight);
      } else if ((hi1 - hi2) == (lo1 - lo2)) {
        int gap = hi1 - hi2;
        if (lo1 > hi1) std::swap(lo1, hi1);
        for (int r = lo1; r <= hi1; ++r) set_hand(r, r - gap, sm, weight);
      } else {
        throw std::invalid_argument("Unsupported NLHE range dash: " + tok);
      }
      continue;
    }

    bool plus = (!tok.empty() && tok.back() == '+');
    if (plus) tok.pop_back();
    if (tok.size() < 2 || tok.size() > 3) throw std::invalid_argument("Invalid NLHE token: " + raw);

    int r1 = parse_rank_char(tok[0]);
    int r2 = parse_rank_char(tok[1]);
    if (r1 < 0 || r2 < 0) throw std::invalid_argument("Invalid NLHE ranks: " + raw);
    if (r1 < r2) std::swap(r1, r2);
    int sm = 0;
    if (tok.size() == 3) sm = (tok[2] == 's' || tok[2] == 'S') ? 1 : 2;

    if (plus) {
      if (r1 == r2) {
        for (int r = r1; r <= 12; ++r) set_hand(r, r, 0, weight);
      } else {
        for (int r = r2; r < r1; ++r) set_hand(r1, r, sm, weight);
      }
    } else {
      set_hand(r1, r2, sm, weight);
    }
  }
  return w;
}

std::vector<float> parse_plo4_range(std::string_view expr) {
  constexpr int kTotal = choose(52, 4);  // 270,725
  std::vector<float> weights(kTotal, 0.0f);
  std::string trimmed = trim(expr);
  if (trimmed.empty()) return weights;
  if (trimmed == "100%" || trimmed == "*" || trimmed == "all") {
    std::fill(weights.begin(), weights.end(), 1.0f);
    return weights;
  }

  struct ParsedTerm {
    std::vector<PloClause> clauses;
    float weight = 1.0f;
  };
  std::vector<ParsedTerm> terms;
  for (const std::string& t : split_char(trimmed, ',')) {
    ParsedTerm pt;
    pt.clauses = parse_plo_term(t, pt.weight);
    terms.push_back(std::move(pt));
  }

  int32_t idx = 0;
  for (int c3 = 3; c3 < 52; ++c3) {
    const int r3 = card_rank(c3), s3 = card_suit(c3);
    for (int c2 = 2; c2 < c3; ++c2) {
      const int r2 = card_rank(c2), s2 = card_suit(c2);
      for (int c1 = 1; c1 < c2; ++c1) {
        const int r1 = card_rank(c1), s1 = card_suit(c1);
        for (int c0 = 0; c0 < c1; ++c0) {
          const int ranks[4] = {card_rank(c0), r1, r2, r3};
          const int suits[4] = {card_suit(c0), s1, s2, s3};
          float best_w = 0.0f;
          for (const auto& pt : terms) {
            bool ok = true;
            for (const auto& cl : pt.clauses) {
              bool matched = cl.has_filter ? eval_plo_filter(cl.filter, ranks, suits)
                                           : match_4_slots(cl.slots, ranks, suits);
              if (cl.negate) matched = !matched;
              if (!matched) { ok = false; break; }
            }
            if (ok && pt.weight > best_w) best_w = pt.weight;
          }
          weights[idx++] = best_w;
        }
      }
    }
  }
  return weights;
}

std::vector<float> project_range_to_river(const std::vector<float>& full_52_range,
                                          const std::array<Card, 5>& board,
                                          int k,
                                          std::span<const int32_t> sorted_to_combo,
                                          const std::array<Card, kRiverRemaining>& local_to_card) {
  (void)board;
  const int n = static_cast<int>(sorted_to_combo.size());
  std::vector<float> out(n, 0.0f);

  // Build reverse lookup: colex index -> local cards.
  if (k == 2) {
    std::vector<int32_t> colex_to_52(kNumNlheRiverCombos);
    int idx = 0;
    for (int c1 = 1; c1 < kRiverRemaining; ++c1) {
      for (int c0 = 0; c0 < c1; ++c0) {
        colex_to_52[idx++] = colex2(local_to_card[c0], local_to_card[c1]);
      }
    }
    for (int s = 0; s < n; ++s) out[s] = full_52_range[colex_to_52[sorted_to_combo[s]]];
  } else {
    std::vector<int32_t> colex_to_52(kNumPlo4RiverCombos);
    int idx = 0;
    for (int c3 = 3; c3 < kRiverRemaining; ++c3) {
      for (int c2 = 2; c2 < c3; ++c2) {
        for (int c1 = 1; c1 < c2; ++c1) {
          for (int c0 = 0; c0 < c1; ++c0) {
            colex_to_52[idx++] = colex4(local_to_card[c0], local_to_card[c1],
                                        local_to_card[c2], local_to_card[c3]);
          }
        }
      }
    }
    for (int s = 0; s < n; ++s) out[s] = full_52_range[colex_to_52[sorted_to_combo[s]]];
  }
  return out;
}

std::vector<float> project_range_to_turn(const std::vector<float>& full_52_range,
                                         const std::array<Card, 4>& board,
                                         int k,
                                         const std::array<Card, 48>& local_to_card) {
  (void)board;
  if (k == 2) {
    std::vector<float> out(choose(48, 2));
    int idx = 0;
    for (int c1 = 1; c1 < 48; ++c1) {
      for (int c0 = 0; c0 < c1; ++c0) {
        out[idx++] = full_52_range[colex2(local_to_card[c0], local_to_card[c1])];
      }
    }
    return out;
  }
  std::vector<float> out(choose(48, 4));
  int idx = 0;
  for (int c3 = 3; c3 < 48; ++c3) {
    for (int c2 = 2; c2 < c3; ++c2) {
      for (int c1 = 1; c1 < c2; ++c1) {
        for (int c0 = 0; c0 < c1; ++c0) {
          out[idx++] = full_52_range[colex4(local_to_card[c0], local_to_card[c1],
                                            local_to_card[c2], local_to_card[c3])];
        }
      }
    }
  }
  return out;
}

}  // namespace solver
