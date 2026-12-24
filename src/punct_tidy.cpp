/**
 * @file punct_tidy.cpp
 * @brief Symbols kept around the punctuation model and wrong commas taken
 *        out (docs/POSTPROCESS.md).
 */
#include "sherpa_embed_asr/punct_tidy.hpp"

#include "sherpa_embed_asr/ngram_scorer.hpp"
#include "sherpa_embed_asr/textpost.hpp"
#include "sherpa_embed_asr/turns.hpp"

namespace sherpa_embed_asr {
namespace {

bool CaptionBracket(char32_t c) {
  return c == U'［' || c == U'］' || c == U'〈' || c == U'〉' || c == U'《' || c == U'》' || c == U'【' ||
         c == U'】' || c == U'[' || c == U']';
}
bool Numeral(char32_t c) {
  return (c >= U'0' && c <= U'9') || (c >= U'０' && c <= U'９') || c == U'〇' || c == U'零' || c == U'一' ||
         c == U'二' || c == U'三' || c == U'四' || c == U'五' || c == U'六' || c == U'七' || c == U'八' ||
         c == U'九' || c == U'十' || c == U'百' || c == U'千';
}
bool Mark(char32_t c) { return c == U'、' || c == U'。' || c == U'？' || c == U'！'; }
bool KanjiOrKata(char32_t c) {
  return (c >= 0x4E00 && c <= 0x9FFF) || c == U'々' || (c >= 0x30A1 && c <= 0x30FA) || c == U'ー';
}
bool StartsWith(const std::u32string& s, size_t i, const std::u32string& w) {
  return s.compare(i, w.size(), w) == 0;
}

constexpr char32_t kNgramBos = 0x02; /* NgramScorer's sentence start */

}  // namespace

PunctInput PreparePunctInput(const std::string& raw, const std::vector<float>& times) {
  PunctInput in;
  const std::u32string u = Utf8ToU32(raw);
  const bool timed = !times.empty() && times.size() == PlainChars(raw).size();
  std::u32string text;
  size_t ti = 0, plain = 0;
  for (size_t i = 0; i < u.size(); ++i) {
    const char32_t c = u[i];
    const bool has_time = !IsPunctOrSpace(c);
    const float t = timed && has_time ? times[ti] : 0.f;
    if (has_time) ++ti;
    if (CaptionBracket(c)) continue; /* with its time */
    if (c == U'⁉' || c == U'‼') {    /* the recognizer's own mark (a plain char to the model) */
      in.kept.push_back({plain, c == U'⁉' ? U"？" : U"！"});
      continue;
    }
    if (!has_time) {
      /* stripped by the model: keep the ones that carry meaning */
      const char32_t prev = text.empty() ? 0 : text.back();
      const char32_t next = i + 1 < u.size() ? u[i + 1] : 0;
      if ((c == U'．' || c == U'.') && Numeral(prev) && Numeral(next)) in.kept.push_back({plain, std::u32string(1, c)});
      else if (c == U'・' && prev && next && !IsPunctOrSpace(next)) in.kept.push_back({plain, U"・"});
      else if ((c == U'？' || c == U'?') && prev) in.kept.push_back({plain, U"？"});
      else if ((c == U'！' || c == U'!') && prev) in.kept.push_back({plain, U"！"});
      text.push_back(c);
      continue;
    }
    text.push_back(c);
    if (timed) in.times.push_back(t);
    ++plain;
  }
  in.text = U32ToUtf8(text);
  return in;
}

std::string RestoreKeptMarks(const std::string& punctuated, const std::vector<KeptMark>& kept) {
  if (kept.empty()) return punctuated;
  /* the plain characters, each with what follows it (marks, spaces) */
  const std::u32string u = Utf8ToU32(punctuated);
  std::u32string lead;
  std::vector<char32_t> chars;
  std::vector<std::u32string> after;
  for (char32_t c : u) {
    if (IsPunctOrSpace(c)) {
      (chars.empty() ? lead : after.back()).push_back(c);
      continue;
    }
    chars.push_back(c);
    after.emplace_back();
  }
  std::vector<bool> replaced(chars.size(), false);
  for (const KeptMark& k : kept) {
    if (k.after == 0 || k.after > chars.size()) continue;
    std::u32string& tail = after[k.after - 1];
    if (!replaced[k.after - 1]) { /* the model's marks give way */
      std::u32string keep;
      for (char32_t c : tail)
        if (!Mark(c)) keep.push_back(c);
      tail = keep;
      replaced[k.after - 1] = true;
    }
    tail += k.mark;
  }
  std::u32string out = lead;
  for (size_t i = 0; i < chars.size(); ++i) {
    out.push_back(chars[i]);
    out += after[i];
  }
  return U32ToUtf8(out);
}

std::string TidyMarks(const std::string& text, const NgramScorer* lm, double threshold) {
  std::u32string u = Utf8ToU32(text);
  static const std::u32string kInflection[] = {U"ます", U"まし", U"ませ"};
  const bool use_lm = lm && lm->Loaded() && threshold < 0.0;
  for (size_t i = 1; i + 1 < u.size(); ++i) {
    if (u[i] != U'、') continue;
    bool drop = false;
    for (const auto& w : kInflection) drop = drop || StartsWith(u, i + 1, w); /* 始まり、ます */
    if (!drop && i >= 3 && u.compare(i - 3, 3, U"ような") == 0 && KanjiOrKata(u[i + 1])) drop = true; /* ような、訪問 */
    static const std::u32string kCopula[] = {U"なんだ", U"なんです", U"です", U"でし", U"だっ", U"だろ"};
    if (!drop && KanjiOrKata(u[i - 1]))
      for (const auto& w : kCopula) drop = drop || StartsWith(u, i + 1, w); /* 同僚、なんだろ */
    /* after a sentence-final form the comma stands for a sentence break (嫌だ、ウソ): keep it */
    static const std::u32string kFinal = U"だたよねわか";
    const bool clause_end = kFinal.find(u[i - 1]) != std::u32string::npos ||
                            (i >= 2 && (u.compare(i - 2, 2, U"です") == 0 || u.compare(i - 2, 2, U"ます") == 0));
    if (!drop && use_lm && !clause_end && !Mark(u[i - 1]) && !Mark(u[i + 1])) {
      /* masked estimate: the sentence around the comma with and without it */
      size_t a = i, b = i + 1;
      while (a > 0 && i - a < 8 && u[a - 1] != U'。' && u[a - 1] != U'？' && u[a - 1] != U'！') --a;
      while (b < u.size() && b - i < 8 && u[b] != U'。' && u[b] != U'？' && u[b] != U'！') ++b;
      std::u32string with, without;
      with.push_back(kNgramBos);
      without.push_back(kNgramBos);
      for (size_t q = a; q < b; ++q) {
        with.push_back(u[q]);
        if (q != i) without.push_back(u[q]);
      }
      drop = lm->LogLikU32(with, 1) - lm->LogLikU32(without, 1) < threshold;
    }
    if (drop) {
      u.erase(i, 1);
      --i;
    }
  }
  /* a final that stops on a form that carries on (…ましたが / …して) ends in
   * 「、」, not 「。」: the next final continues the sentence (references:
   * 「、」 in every such case on the JVNV / ReazonSpeech sets) */
  static const std::u32string kGoesOn[] = {U"ですが", U"ますが", U"たが", U"だが", U"けれど", U"けれども", U"して", U"いて"};
  if (u.size() >= 3 && u.back() == U'。') {
    for (const auto& w : kGoesOn)
      if (u.size() > w.size() + 1 && u.compare(u.size() - 1 - w.size(), w.size(), w) == 0) {
        u.back() = U'、';
        break;
      }
  }
  return U32ToUtf8(u);
}

}  // namespace sherpa_embed_asr
