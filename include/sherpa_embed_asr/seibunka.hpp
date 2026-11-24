/**
 * @file seibunka.hpp
 * @brief 正文化 (spoken -> written) of finals, following the ASR
 *        (docs/SEIBUNKA.md §6). Default on when the model and the table exist.
 *
 * Nothing is generated: the text changes only by
 *  1. fillers / interjections / laughter (word list, per clause: a clause
 *     that is only one is dropped, docs/COVERAGE.md §12);
 *  2. kana written with a kanji spelling **of the same reading** from the
 *     Mozc-derived table (models/seibunka/kana_kanji.tsv). The character n-gram scores the
 *     sentence with a sliding window of the previous normalized finals as
 *     prefix; a spelling must raise the log-likelihood by `margin` (0 when the
 *     window already uses it: 表記ゆれ unification). Meaning first:
 *     - only the dictionary's most common spelling of a reading is applied;
 *       the n-gram preferring a rarer one (ひきょう -> 秘境) becomes a suggestion;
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
  bool Loaded() const { return live_ > 0; }
  /** Spellings of a reading, commonest first (filtered: kanji + matching
   *  okurigana, within 2500 of the best cost); empty when none. */
  std::vector<Entry> Find(const std::u32string& reading) const;
  /** As Find, with the spellings LoadKeep dropped (homophone choices). */
  std::vector<Entry> FindAll(const std::u32string& reading) const;
  /** Drop (reading, spelling) pairs customarily written in kana
   *  (``reading \t spelling`` lines, configs/seibunka_keep.tsv); readings
   *  left without a spelling are removed. Returns the pairs dropped. */
  size_t LoadKeep(const std::string& path);
  /** A common word (3+ kana, commonest spelling within the cost limit): word
   *  boundaries of the 正文化 spans (docs/SEIBUNKA_TINY.md). */
  bool IsWord(const std::u32string& reading) const;
  /** Reading of a known spelling; false when unknown. */
  bool ReadingOf(const std::u32string& surface, std::u32string* reading) const;
  size_t size() const { return live_; }
  /** One table line into entries (tests). */
  static std::vector<Entry> ParseLine(const std::u32string& reading, const std::string& rest);

 private:
  /* Flat and sorted (hash maps of UTF-32 strings took ~80 MB for the
   * ~250k readings): UTF-8 strings in one buffer, binary search. */
  struct Str {
    uint32_t off = 0, len = 0;
  };
  struct Reading {
    Str key;
    uint32_t first = 0, count = 0; /* entries_[first, first + count) */
    bool word = false;             /* 3+ kana, commonest spelling cost <= 6000 */
  };
  struct Spelling {
    Str text;
    int32_t cost = 0;
    bool dropped = false;          /* LoadKeep */
  };
  struct Surface {
    Str text;
    uint32_t reading = 0;          /* index into readings_ */
  };
  const Reading* FindReading(const std::string& utf8) const;
  std::string blob_;
  std::vector<Reading> readings_;   /* sorted by key, unique */
  std::vector<Spelling> entries_;
  std::vector<Surface> surfaces_;   /* sorted by text */
  size_t live_ = 0;                 /* readings with a spelling left */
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

/** A decision point with same-reading spellings (docs/HOMOPHONE.md): a span
 *  of the normalized text the stage converted, or left in kana because no
 *  spelling won clearly. */
struct SeibunkaChoice {
  size_t at = 0, len = 0;            /* code points in SeibunkaOutput::text */
  std::string reading;               /* kana */
  std::string current;               /* what the text has there now */
  std::vector<std::string> options;  /* the spellings tried (the reading itself is always an option) */
};

struct SeibunkaOutput {
  std::string text;                       /* normalized */
  std::vector<SeibunkaEdit> applied;
  std::vector<SeibunkaEdit> suggestions;  /* a rarer spelling the scorer preferred */
  std::vector<SeibunkaChoice> choices;    /* homophone decision points */
};

/** {"applied":[{"from":..,"to":..,"gain":..}],"suggestions":[...]} */
std::string SeibunkaEditsJson(const SeibunkaOutput& o);

class Seibunka {
 public:
  void Init(const SeibunkaParams& p, const KanaKanjiDict* dict) {
    p_ = p;
    dict_ = dict;
  }
  /** Normalize one final (worker thread) and push it into the window
   * (remember=false: a final normalized again after its correction, already there). */
  SeibunkaOutput Normalize(const std::string& text, TextScorer* lm, bool remember = true);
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
