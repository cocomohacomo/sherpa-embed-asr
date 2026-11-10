/**
 * @file seibunka.hpp
 * @brief 正文化 (spoken -> written) of finals, following the ASR
 *        (docs/SEIBUNKA.md §6). Default on when the model and the table exist.
 *
 * Nothing is generated: the text changes only by
 *  1. sentence-initial fillers / interjections (word list; a sentence that is
 *     only one is dropped);
 *  2. kana written with a kanji spelling **of the same reading** from the
 *     Mozc-derived table (models/seibunka/kana_kanji.tsv). LFM2.5 scores the
 *     sentence with a sliding window of the previous normalized finals as
 *     prefix; a spelling must raise the log-likelihood by `margin` (0 when the
 *     window already uses it: 表記ゆれ unification). Meaning first:
 *     - only the dictionary's most common spelling of a reading is applied;
 *       LFM preferring a rarer one (ひきょう -> 秘境) becomes a suggestion;
 *     - two spellings scoring within `ambiguity` nats are left alone;
 *     - grammatical words keep their kana (する / こと / という ...).
 * So no word is added, removed (except listed fillers), reordered or
 * paraphrased.
 */
#ifndef SHERPA_EMBED_ASR_SEIBUNKA_HPP_
#define SHERPA_EMBED_ASR_SEIBUNKA_HPP_

#include <cstdint>
#include <deque>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace sherpa_embed_asr {

class TextScorer;
class SeibunkaRanker;

/** reading (hiragana) -> spellings, most common first (Mozc cost). */
class KanaKanjiDict {
 public:
  struct Entry {
    std::u32string surface;
    int32_t cost = 0;
  };
  /** ``reading \\t surface:cost,...`` lines; false when the file is missing. */
  bool Load(const std::string& path);
  bool Loaded() const { return !map_.empty(); }
  /** Spellings of a reading (filtered: kanji + matching okurigana, within 2500 of the best cost). */
  const std::vector<Entry>* Find(const std::u32string& reading) const;
  /** Drop (reading, spelling) pairs customarily written in kana
   *  (``reading \t spelling`` lines, configs/seibunka_keep.tsv); readings
   *  left without a spelling are removed. Returns the pairs dropped. */
  size_t LoadKeep(const std::string& path);
  /** A common word (3+ kana, commonest spelling within the cost limit): word
   *  boundaries of the 正文化 spans (docs/SEIBUNKA_TINY.md). */
  bool IsWord(const std::u32string& reading) const { return words_.count(reading) != 0; }
  /** Reading of a known spelling (nullptr when unknown). */
  const std::u32string* ReadingOf(const std::u32string& surface) const;
  size_t size() const { return map_.size(); }
  /** One table line into entries (tests). */
  static std::vector<Entry> ParseLine(const std::u32string& reading, const std::string& rest);

 private:
  std::unordered_map<std::u32string, std::vector<Entry>> map_;
  std::unordered_map<std::u32string, std::u32string> reading_of_;
  std::unordered_set<std::u32string> words_;
};

/** Grammatical words kept in kana (する / こと / という ...). */
bool KeepKana(const std::u32string& s);
/** Rule 1: sentence-initial fillers / interjection-only sentences. */
std::string RemoveFillers(const std::string& text);

struct SeibunkaParams {
  int32_t window = 3;       /* previous normalized finals used as context */
  double margin = 1.0;      /* nats a new spelling must gain */
  double ambiguity = 1.0;   /* nats the winner must beat the runner-up by */
  int32_t max_spans = 6;    /* kana spans with candidates tried per final */
  int32_t max_cost = 6000;  /* skip readings whose commonest spelling is rarer (Mozc cost) */
  bool fillers = true;
  /* safety rules of the small scorer (docs/SEIBUNKA_TINY.md): dictionary word
   * boundaries, and a larger margin for a one-kanji spelling of a short reading */
  bool word_bounds = false;
  double single_margin = -1.0; /* < 0: same as margin */
};

struct SeibunkaEdit {
  std::string from, to;
  double gain = 0.0;
};

struct SeibunkaOutput {
  std::string text;                       /* normalized */
  std::vector<SeibunkaEdit> applied;
  std::vector<SeibunkaEdit> suggestions;  /* a rarer spelling the scorer preferred */
};

/** {"applied":[{"from":..,"to":..,"gain":..}],"suggestions":[...]} */
std::string SeibunkaEditsJson(const SeibunkaOutput& o);

class Seibunka {
 public:
  void Init(const SeibunkaParams& p, const KanaKanjiDict* dict) {
    p_ = p;
    dict_ = dict;
  }
  /** Normalize one final (worker thread) and push it into the window. */
  SeibunkaOutput Normalize(const std::string& text, TextScorer* lm);
  void ClearSession() { window_.clear(); }
  /** Mix a candidate ranker into the gains: weight * ranker + (1 - weight) * LM. */
  void SetRanker(const SeibunkaRanker* r, double weight) {
    ranker_ = r;
    ranker_weight_ = weight;
  }

 private:
  SeibunkaParams p_;
  const KanaKanjiDict* dict_ = nullptr;
  std::deque<std::string> window_;
  const SeibunkaRanker* ranker_ = nullptr;
  double ranker_weight_ = 0.5;
};

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_SEIBUNKA_HPP_ */
