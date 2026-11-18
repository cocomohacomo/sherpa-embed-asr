/**
 * @file term_learner.cpp
 * @brief Session hotwords from the user's edits: morphology + masked n-gram
 *        estimate (docs/SPEAKER_HOTWORD_PLAN.md §5).
 */
#include "sherpa_embed_asr/term_learner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "sherpa_embed_asr/ngram_scorer.hpp"
#include "sherpa_embed_asr/seibunka.hpp"
#include "sherpa_embed_asr/textpost.hpp"

namespace sherpa_embed_asr {
namespace {

constexpr char32_t kNgramBos = 0x02; /* NgramScorer's sentence start (ngram_scorer.cpp kBos) */

bool IsTermChar(char32_t c) {
  return (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3400 && c <= 0x4DBF) || c == 0x3005 /* 々 */ ||
         (c >= 0x30A1 && c <= 0x30FA) || c == 0x30FC /* ー */ || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
         (c >= '0' && c <= '9') || (c >= 0xFF21 && c <= 0xFF3A) || (c >= 0xFF41 && c <= 0xFF5A) ||
         (c >= 0xFF10 && c <= 0xFF19);
}
bool IsHira(char32_t c) { return c >= 0x3041 && c <= 0x3096; }
bool IsKata(char32_t c) { return (c >= 0x30A1 && c <= 0x30F6) || c == 0x30FC; }
bool IsMark(char32_t c) {
  return c == U'、' || c == U'。' || c == U'？' || c == U'！' || c == U'?' || c == U'!' || c == U',' || c == U'.' ||
         c == U' ' || c == U'　' || c == U'「' || c == U'」';
}

std::u32string Plain(const std::string& s) {
  std::u32string out;
  for (char32_t c : Utf8ToU32(s))
    if (!IsMark(c)) out.push_back(c);
  return out;
}

std::u32string KataToHira(const std::u32string& s) {
  std::u32string h;
  for (char32_t c : s) h.push_back(c >= 0x30A1 && c <= 0x30F6 ? c - 0x60 : c);
  return h;
}

}  // namespace

std::vector<LearnedTerm> LearnTermsFromEdit(const std::string& before, const std::string& after,
                                            const KanaKanjiDict* dict, const NgramScorer* lm,
                                            const TermLearnerParams& params) {
  std::vector<LearnedTerm> out;
  const std::u32string a = Plain(before), b = Plain(after);
  if (b.empty() || a.size() > 2000 || b.size() > 2000) return out;
  /* LCS alignment: b[j] matched to a[i] (or new) */
  const size_t n = a.size(), m = b.size();
  std::vector<std::vector<uint16_t>> L(n + 1, std::vector<uint16_t>(m + 1, 0));
  for (size_t i = n; i-- > 0;)
    for (size_t j = m; j-- > 0;)
      L[i][j] = a[i] == b[j] ? static_cast<uint16_t>(L[i + 1][j + 1] + 1) : std::max(L[i + 1][j], L[i][j + 1]);
  std::vector<int64_t> to_a(m, -1);
  for (size_t i = 0, j = 0; i < n && j < m;) {
    if (a[i] == b[j]) {
      to_a[j] = static_cast<int64_t>(i);
      ++i;
      ++j;
    } else if (L[i + 1][j] >= L[i][j + 1]) {
      ++i;
    } else {
      ++j;
    }
  }
  const bool use_lm = lm && lm->Loaded();
  for (size_t j = 0; j < m;) {
    if (to_a[j] >= 0 || !IsTermChar(b[j])) {
      ++j;
      continue;
    }
    size_t s = j, e = j + 1;
    while (s > 0 && IsTermChar(b[s - 1])) --s;
    while (e < m && IsTermChar(b[e])) ++e;
    const size_t run_end = e;
    LearnedTerm t;
    /* morphology: the word the run is the stem of (送りがな: 素晴 -> 素晴らしい).
     * Only for stems of 2+ characters: one kanji plus kana is mostly an
     * inflected verb (聞い, 話せ), not a term worth biasing the decoder to */
    if (dict && dict->Loaded() && e < m && IsHira(b[e]) && e - s >= 2) {
      for (size_t k = std::min<size_t>(4, m - e); k >= 1; --k) {
        bool hira = true;
        for (size_t q = e; q < e + k; ++q) hira = hira && IsHira(b[q]);
        if (hira && dict->ReadingOf(b.substr(s, e + k - s), nullptr)) {
          e += k;
          t.completed = true;
          break;
        }
      }
    }
    const std::u32string term = b.substr(s, e - s);
    j = run_end;
    if (term.size() < 2 || term.size() > 16) continue;
    t.term = U32ToUtf8(term);
    /* the recognizer already wrote it in this final: nothing to teach */
    if (a.find(term) != std::u32string::npos) continue;
    if (std::any_of(out.begin(), out.end(), [&](const LearnedTerm& x) { return x.term == t.term; })) continue;
    /* what the recognizer wrote in the term's place */
    int64_t lo = 0, hi = static_cast<int64_t>(n);
    for (size_t q = s; q-- > 0;)
      if (to_a[q] >= 0) {
        lo = to_a[q] + 1;
        break;
      }
    for (size_t q = e; q < m; ++q)
      if (to_a[q] >= 0) {
        hi = to_a[q];
        break;
      }
    const std::u32string heard = hi > lo ? a.substr(static_cast<size_t>(lo), static_cast<size_t>(hi - lo)) : U"";
    t.heard = U32ToUtf8(heard);
    if (use_lm) {
      /* masked estimate: fill the slot with each candidate, n-gram over the sentence */
      std::vector<std::u32string> cands = {term};
      if (!heard.empty() && heard != term) cands.push_back(heard);
      std::u32string reading;
      bool kata = true;
      for (char32_t c : term) kata = kata && IsKata(c);
      if (kata) reading = KataToHira(term);
      else if (dict && dict->Loaded()) dict->ReadingOf(term, &reading);
      if (!reading.empty() && reading != term && reading != heard) cands.push_back(reading);
      const std::u32string left = b.substr(0, s), right = b.substr(e);
      std::vector<double> ll;
      for (const auto& c : cands) {
        std::u32string u;
        u.push_back(kNgramBos);
        u += left + c + right;
        ll.push_back(lm->LogLikU32(u, 1));
      }
      const double top = *std::max_element(ll.begin(), ll.end());
      double z = 0.0;
      for (double x : ll) z += std::exp(x - top);
      t.p_mask = std::exp(ll[0] - top) / z;
      t.score = params.score_min + (params.score_max - params.score_min) * (1.0 - t.p_mask);
    } else {
      t.score = params.score_max;
    }
    out.push_back(std::move(t));
  }
  return out;
}

}  // namespace sherpa_embed_asr
