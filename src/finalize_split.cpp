/**
 * @file finalize_split.cpp
 * @brief SplitByPieces (moved verbatim from Engine::FinalizeAudio).
 */
#include "finalize_split.hpp"

#include <algorithm>

#include "sherpa_embed_asr/textpost.hpp"
#include "sherpa_embed_asr/turns.hpp"

namespace sherpa_embed_asr {

std::vector<DecodedUtterance> SplitByPieces(const DecodedUtterance& whole,
                                            const std::vector<std::pair<int32_t, int32_t>>& pieces,
                                            double sr, double shift) {
  std::vector<DecodedUtterance> split(pieces.size());
  if (pieces.empty()) return split;
  std::vector<std::u32string> texts(pieces.size());
  size_t k = 0, ti = 0;
  for (char32_t ch : Utf8ToU32(whole.text)) {
    if (IsPunctOrSpace(ch)) {
      texts[k].push_back(ch);
      continue;
    }
    const double t = ti < whole.times.size() ? static_cast<double>(whole.times[ti]) : pieces.back().second / sr;
    ++ti;
    while (k + 1 < pieces.size() && t + shift >= pieces[k].second / sr) ++k;
    texts[k].push_back(ch);
    split[k].times.push_back(static_cast<float>(t - pieces[k].first / sr));
  }
  double total = 0.0;
  for (const auto& p : pieces) total += std::max(1, p.second - p.first);
  for (size_t i = 0; i < pieces.size(); ++i) {
    std::u32string& u = texts[i];
    size_t a = 0, b = u.size();
    while (a < b && (u[a] == ' ' || u[a] == '\t' || u[a] == '\n' || u[a] == '\r' || u[a] == 0x3000)) ++a;
    while (b > a && (u[b - 1] == ' ' || u[b - 1] == '\t' || u[b - 1] == '\n' || u[b - 1] == '\r' ||
                     u[b - 1] == 0x3000))
      --b;
    split[i].text = U32ToUtf8(u.substr(a, b - a));
    split[i].wall = whole.wall * std::max(1, pieces[i].second - pieces[i].first) / total;
  }
  /* tokens follow the characters' start-time rule (python _split_segment) */
  k = 0;
  for (const AsrToken& t : whole.tokens) {
    while (k + 1 < pieces.size() && t.t + shift >= pieces[k].second / sr) ++k;
    AsrToken u = t;
    u.t = t.t - pieces[k].first / sr;
    split[k].tokens.push_back(std::move(u));
  }
  return split;
}

}  // namespace sherpa_embed_asr
