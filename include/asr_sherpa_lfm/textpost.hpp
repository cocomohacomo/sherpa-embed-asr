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
#ifndef ASR_SHERPA_LFM_TEXTPOST_HPP_
#define ASR_SHERPA_LFM_TEXTPOST_HPP_

#include <cstdint>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace asr_sherpa_lfm {

class TermDictionaryNative {
 public:
  bool Load(const std::string& json_path, std::string* error);
  bool LoadFromString(const std::string& json, std::string* error);
  bool Loaded() const { return loaded_; }
  std::string Apply(const std::string& text) const;
  /** Newline-joined terms whose characters are all in @p vocab. */
  std::string Hotwords(const std::unordered_set<char32_t>& vocab) const;
  const std::vector<std::u32string>& Terms() const { return terms_; }

 private:
  bool loaded_ = false;
  std::vector<std::u32string> terms_;
  std::vector<std::pair<std::u32string, std::u32string>> aliases_; /* longest first */
  std::vector<std::pair<std::u32string, std::u32string>> fuzzy_;   /* key → term */
  std::vector<std::u32string> targets_;
  std::u32string FuzzyRun(const std::u32string& run) const;
};

/** Single-codepoint symbols of a sherpa tokens.txt. */
std::unordered_set<char32_t> LoadTokenChars(const std::string& tokens_path);
int32_t EditDistance(const std::u32string& a, const std::u32string& b, int32_t limit);
std::u32string Utf8ToU32(const std::string& s);
std::string U32ToUtf8(const std::u32string& u);
/** Kanji numerals → digits (python textpost.convert_numerals, numerals=digits). */
std::string ConvertNumerals(const std::string& text);

}  // namespace asr_sherpa_lfm

#endif  /* ASR_SHERPA_LFM_TEXTPOST_HPP_ */
