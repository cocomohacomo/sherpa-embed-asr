/**
 * @file textpost.hpp
 * @brief Term dictionary (python textpost.TermDictionary, Phase 13/16).
 *
 * Suite JSON format: [{"term": "...", "reading": "...", "aliases": [...]}].
 *  - aliases → term in one left-to-right pass, longest alias first; ASCII
 *    and katakana aliases never fire inside a longer same-script word;
 *  - fuzzy: a whole katakana run within 1 (4–7 chars) / 2 (8+) edits of
 *    exactly one katakana key (katakana term or reading) → that term;
 *  - Hotwords(): terms the recognizer vocabulary can spell, one per line
 *    (decoder biasing, modified_beam_search).
 * Dependency-free (own minimal JSON reader).
 */
#ifndef SHERPA_EMBED_ASR_TEXTPOST_HPP_
#define SHERPA_EMBED_ASR_TEXTPOST_HPP_

#include <cstdint>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sherpa_embed_asr {

/** Term dictionary (python textpost.TermDictionary): decoder hotwords with
 *  per-term scores, alias replacement, kana-reading → term, katakana fuzzy.
 *  Input: suite JSON (list of {term, reading, aliases, boost} / strings /
 *  {"terms": [...]}) or CSV / TSV rows "term,reading,alias1|alias2,boost". */
/* One replacement the dictionary made (python TermDictionary.apply_traced). */
struct DictEdit {
  std::string from, to, kind; /* kind: alias | reading | fuzzy */
};

class TermDictionaryNative {
 public:
  /** Format from the extension (.json / .csv / .tsv), content otherwise. */
  bool Load(const std::string& path, std::string* error);
  /** fmt: "auto" | "json" | "csv" | "tsv". */
  bool LoadFromString(const std::string& text, std::string* error, const std::string& fmt = "auto");
  bool Loaded() const { return loaded_; }
  /** Replacements in order of passes (alias, reading, fuzzy) go to *edits
   *  when given (python apply_traced). */
  std::string Apply(const std::string& text, std::vector<DictEdit>* edits = nullptr) const;
  /** Hotwords text: one "term :score" line per term whose characters are all
   *  in @p vocab; score = boost, else base * length factor (python
   *  TermDictionary.hotword_score). */
  std::string Hotwords(const std::unordered_set<char32_t>& vocab, double base_score) const;
  /** One sherpa hotword line ("term :score") for a term the vocabulary can
   *  spell (as written, or with Latin letters upper-cased); "" when it cannot.
   *  score <= 0: base_score scaled by the term length (short terms less). */
  static std::string HotwordLine(const std::u32string& term, double score, double base_score,
                                 const std::unordered_set<char32_t>& vocab);
  const std::vector<std::u32string>& Terms() const { return terms_; }

  struct Entry {
    std::u32string term, reading;
    std::vector<std::u32string> aliases;
    bool has_boost = false;
    double boost = 0.0;
  };
  /** Entries in file order (python TermDictionary.entries; llm_session). */
  const std::vector<Entry>& Entries() const { return entries_; }
  /** Suite JSON list (settings pack / host round-trip). */
  std::string ToJson() const;

 private:
  std::vector<Entry> entries_;
  bool Build(const std::vector<Entry>& entries);
  bool loaded_ = false;
  std::vector<std::u32string> terms_;
  std::vector<std::pair<std::u32string, std::u32string>> aliases_;  /* longest first */
  std::vector<std::pair<std::u32string, std::u32string>> fuzzy_;    /* key → term */
  std::vector<std::pair<std::u32string, std::u32string>> readings_; /* kana → term, longest first */
  std::vector<std::pair<std::u32string, double>> boosts_;
  std::vector<std::u32string> targets_;
  std::u32string FuzzyRun(const std::u32string& run) const;
};

/** python textpost.hotword_length_factor. */
double HotwordLengthFactor(size_t n);

/** Single-codepoint symbols of a sherpa tokens.txt. */
std::unordered_set<char32_t> LoadTokenChars(const std::string& tokens_path);
int32_t EditDistance(const std::u32string& a, const std::u32string& b, int32_t limit);
std::u32string Utf8ToU32(const std::string& s);
std::string U32ToUtf8(const std::u32string& u);
/** Words a user's edit of a final introduced (docs/REALTIME_FEEDBACK.md):
 *  the spans of @p after that differ from @p before, widened to the whole
 *  run of kanji / katakana / Latin letters / digits around them ("落雪" ->
 *  "落石" gives 落石, not 石), without kana-only or punctuation edits.
 *  2..16 characters each, in order, without repeats. */
std::vector<std::string> TermsFromEdit(const std::string& before, const std::string& after);
/** Kanji numerals → digits (python textpost.convert_numerals, numerals=digits). */
std::string ConvertNumerals(const std::string& text);

}  // namespace sherpa_embed_asr

#endif  /* SHERPA_EMBED_ASR_TEXTPOST_HPP_ */
