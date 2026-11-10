/**
 * @file correction_text.cpp
 * @brief Pure helpers of the correction suggestions (no engine, no LLM).
 */
#include <algorithm>
#include <cstdio>
#include <vector>

#include "sherpa_embed_asr/correction.hpp"
#include "sherpa_embed_asr/textpost.hpp"
#include "sherpa_embed_asr/turns.hpp"

namespace sherpa_embed_asr {
namespace {
std::string JsonEscape(const std::string& s) {
  std::string o;
  for (char c : s) {
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char b[8];
          std::snprintf(b, sizeof(b), "\\u%04x", c);
          o += b;
        } else {
          o += c;
        }
    }
  }
  return o;
}
}  // namespace

int32_t CharEditDistance(const std::string& a, const std::string& b) {
  const std::u32string x = Utf8ToU32(a), y = Utf8ToU32(b);
  std::vector<int32_t> prev(y.size() + 1), cur(y.size() + 1);
  for (size_t j = 0; j <= y.size(); ++j) prev[j] = static_cast<int32_t>(j);
  for (size_t i = 1; i <= x.size(); ++i) {
    cur[0] = static_cast<int32_t>(i);
    for (size_t j = 1; j <= y.size(); ++j)
      cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x[i - 1] != y[j - 1] ? 1 : 0)});
    std::swap(prev, cur);
  }
  return prev[y.size()];
}

std::u32string TokenChars(const std::vector<AsrToken>& tokens, std::vector<double>* logprobs) {
  std::u32string out;
  if (logprobs) logprobs->clear();
  for (const AsrToken& t : tokens) {
    for (char32_t c : Utf8ToU32(t.text)) {
      if (c == U' ' || c == U'\t' || c == U'\n' || c == U'\r' || c == 0x3000) continue;
      out += c;
      if (logprobs) logprobs->push_back(t.has_logprob ? t.logprob : 0.0);
    }
  }
  return out;
}

std::vector<CharSpan> FlagSpans(const std::vector<double>& logprobs, const std::vector<double>& surprisal,
                                double low_logprob, double lm_surprisal, double lm_min_logprob,
                                size_t max_len) {
  std::vector<CharSpan> out;
  const size_t n = logprobs.size();
  auto flagged = [&](size_t i) {
    const double lp = logprobs[i];
    const double s = i < surprisal.size() ? surprisal[i] : 0.0;
    return lp <= low_logprob || (s >= lm_surprisal && lp <= lm_min_logprob);
  };
  size_t i = 0;
  while (i < n) {
    if (!flagged(i)) {
      ++i;
      continue;
    }
    size_t j = i;
    while (j < n && flagged(j) && j - i < max_len) ++j;
    out.emplace_back(i, j);
    i = j;
  }
  return out;
}

bool ChangesInside(const std::u32string& a, const std::u32string& b, const std::vector<CharSpan>& spans,
                   size_t slack) {
  /* Levenshtein alignment; every non-match must fall inside a span of a */
  const size_t n = a.size(), m = b.size();
  std::vector<int32_t> d((n + 1) * (m + 1));
  auto at = [&](size_t i, size_t j) -> int32_t& { return d[i * (m + 1) + j]; };
  for (size_t i = 0; i <= n; ++i) at(i, 0) = static_cast<int32_t>(i);
  for (size_t j = 0; j <= m; ++j) at(0, j) = static_cast<int32_t>(j);
  for (size_t i = 1; i <= n; ++i)
    for (size_t j = 1; j <= m; ++j)
      at(i, j) = std::min({at(i - 1, j) + 1, at(i, j - 1) + 1, at(i - 1, j - 1) + (a[i - 1] != b[j - 1] ? 1 : 0)});
  auto inside = [&](size_t pos) {  /* pos: index in a (an insertion sits before a[pos]) */
    for (const CharSpan& s : spans)
      if (pos + slack >= s.first && pos < s.second + slack) return true;
    return false;
  };
  size_t i = n, j = m;
  while (i > 0 || j > 0) {
    if (i > 0 && j > 0 && at(i, j) == at(i - 1, j - 1) + (a[i - 1] != b[j - 1] ? 1 : 0)) {
      if (a[i - 1] != b[j - 1] && !inside(i - 1)) return false;
      --i;
      --j;
    } else if (j > 0 && at(i, j) == at(i, j - 1) + 1) {
      if (!inside(i)) return false; /* insertion */
      --j;
    } else {
      if (!inside(i - 1)) return false; /* deletion */
      --i;
    }
  }
  return true;
}

bool AcousticallyBetter(const std::u32string& a, const std::vector<double>& a_lp, const std::u32string& b,
                        const std::vector<double>& b_lp, double low_logprob) {
  auto hira = [](std::u32string s) {
    for (char32_t& c : s)
      if (c >= 0x30a1 && c <= 0x30f6) c -= 0x60;
    return s;
  };
  if (a == b || hira(a) == hira(b)) return false;
  const size_t n = a.size(), m = b.size();
  std::vector<int32_t> d((n + 1) * (m + 1));
  auto at = [&](size_t i, size_t j) -> int32_t& { return d[i * (m + 1) + j]; };
  for (size_t i = 0; i <= n; ++i) at(i, 0) = static_cast<int32_t>(i);
  for (size_t j = 0; j <= m; ++j) at(0, j) = static_cast<int32_t>(j);
  for (size_t i = 1; i <= n; ++i)
    for (size_t j = 1; j <= m; ++j)
      at(i, j) = std::min({at(i - 1, j) + 1, at(i, j - 1) + 1, at(i - 1, j - 1) + (a[i - 1] != b[j - 1] ? 1 : 0)});
  double sa = 0.0, sb = 0.0;
  size_t na = 0, nb = 0;
  auto lp = [](const std::vector<double>& v, size_t i) { return i < v.size() ? v[i] : 0.0; };
  size_t i = n, j = m;
  while (i > 0 || j > 0) {
    if (i > 0 && j > 0 && at(i, j) == at(i - 1, j - 1) + (a[i - 1] != b[j - 1] ? 1 : 0)) {
      if (a[i - 1] != b[j - 1]) {
        sa += lp(a_lp, i - 1), ++na;
        sb += lp(b_lp, j - 1), ++nb;
      }
      --i;
      --j;
    } else if (j > 0 && at(i, j) == at(i, j - 1) + 1) {
      sb += lp(b_lp, j - 1), ++nb;
      --j;
    } else {
      sa += lp(a_lp, i - 1), ++na;
      --i;
    }
  }
  const double ma = na ? sa / static_cast<double>(na) : 0.0;
  if (nb == 0) return na > 0 && ma <= low_logprob; /* pure deletion of doubted chars */
  const double mb = sb / static_cast<double>(nb);
  return mb > low_logprob && (na == 0 || mb > ma);
}

bool ChangesAllowed(const std::u32string& a, const std::u32string& b, const std::vector<CharSpan>& spans,
                    const std::vector<std::u32string>& terms, size_t slack, bool* only_swaps) {
  const size_t n = a.size(), m = b.size();
  std::vector<int32_t> d((n + 1) * (m + 1));
  auto at = [&](size_t i, size_t j) -> int32_t& { return d[i * (m + 1) + j]; };
  for (size_t i = 0; i <= n; ++i) at(i, 0) = static_cast<int32_t>(i);
  for (size_t j = 0; j <= m; ++j) at(0, j) = static_cast<int32_t>(j);
  for (size_t i = 1; i <= n; ++i)
    for (size_t j = 1; j <= m; ++j)
      at(i, j) = std::min({at(i - 1, j) + 1, at(i, j - 1) + 1, at(i - 1, j - 1) + (a[i - 1] != b[j - 1] ? 1 : 0)});
  /* change regions: [ai, aj) of a replaced by [bi, bj) of b */
  struct Region { size_t ai, aj, bi, bj; };
  std::vector<Region> regions;
  bool open = false;
  Region cur{};
  size_t i = n, j = m;
  auto close = [&] {
    if (open) regions.push_back(cur);
    open = false;
  };
  while (i > 0 || j > 0) {
    if (i > 0 && j > 0 && at(i, j) == at(i - 1, j - 1) + (a[i - 1] != b[j - 1] ? 1 : 0)) {
      if (a[i - 1] == b[j - 1]) {
        close();
      } else {
        if (!open) cur = Region{i, i, j, j}, open = true;
        cur.ai = i - 1;
        cur.bi = j - 1;
      }
      --i;
      --j;
    } else if (j > 0 && at(i, j) == at(i, j - 1) + 1) {
      if (!open) cur = Region{i, i, j, j}, open = true;
      cur.bi = j - 1;
      --j;
    } else {
      if (!open) cur = Region{i, i, j, j}, open = true;
      cur.ai = i - 1;
      --i;
    }
  }
  close();
  auto kana = [](char32_t c) { return (c >= 0x3041 && c <= 0x3096) || (c >= 0x30a1 && c <= 0x30fa) || c == U'ー'; };
  bool swaps = true;
  for (const Region& r : regions) {
    bool in_span = false;
    for (const CharSpan& s : spans)
      if (r.ai + slack >= s.first && r.aj <= s.second + slack) in_span = true;
    /* term swap: a's side all kana, b's side inside an occurrence of a term */
    bool swap = r.aj > r.ai && r.bj > r.bi;
    for (size_t k = r.ai; swap && k < r.aj; ++k) swap = kana(a[k]);
    if (swap) {
      bool covered = false;
      for (const std::u32string& t : terms) {
        for (size_t p = b.find(t); !covered && p != std::u32string::npos; p = b.find(t, p + 1))
          covered = p <= r.bi && r.bj <= p + t.size();
        if (covered) break;
      }
      swap = covered;
    }
    if (!in_span && !swap) return false;
    swaps = swaps && swap;
  }
  if (only_swaps) *only_swaps = swaps && !regions.empty();
  return true;
}

std::vector<CharSpan> TermSpans(const std::u32string& text) {
  auto kata = [](char32_t c) { return (c >= 0x30a1 && c <= 0x30fa) || c == U'ー'; };
  auto kanji = [](char32_t c) { return (c >= 0x4e00 && c <= 0x9fff) || (c >= 0x3400 && c <= 0x4dbf) || c == U'々'; };
  std::vector<CharSpan> out;
  size_t i = 0;
  while (i < text.size()) {
    size_t j = i;
    if (kata(text[i])) {
      while (j < text.size() && kata(text[j])) ++j;
      if (j - i >= 3) out.emplace_back(i, j);
    } else if (kanji(text[i])) {
      while (j < text.size() && kanji(text[j])) ++j;
      if (j - i >= 2) out.emplace_back(i, j);
    } else {
      j = i + 1;
    }
    i = j;
  }
  return out;
}

std::string MarkSpans(const std::u32string& text, const std::vector<CharSpan>& spans) {
  std::u32string out;
  size_t k = 0;
  for (size_t i = 0; i < text.size(); ++i) {
    if (k < spans.size() && i == spans[k].first) out += U'【';
    out += text[i];
    if (k < spans.size() && i + 1 == spans[k].second) {
      out += U'】';
      ++k;
    }
  }
  return U32ToUtf8(out);
}

std::string CorrectionOptionsJson(const std::vector<std::pair<std::string, double>>& options) {
  std::string out = "[";
  char buf[32];
  for (size_t i = 0; i < options.size(); ++i) {
    std::snprintf(buf, sizeof(buf), "%.4f", options[i].second);
    if (i) out += ",";
    out += "{\"text\":\"" + JsonEscape(options[i].first) + "\",\"prob\":" + buf + "}";
  }
  return out + "]";
}

std::string MarkLowConfidence(const std::vector<AsrToken>& tokens, double threshold) {
  std::string out;
  bool open = false, any = false;
  for (const AsrToken& t : tokens) {
    const bool low = t.has_logprob && t.logprob < threshold && !TrimAscii(t.text).empty();
    if (low && !open) {
      out += u8"【";
      open = true;
      any = true;
    } else if (!low && open) {
      out += u8"】";
      open = false;
    }
    out += t.text;
  }
  if (open) out += u8"】";
  return any ? out : std::string();
}

}  // namespace sherpa_embed_asr
