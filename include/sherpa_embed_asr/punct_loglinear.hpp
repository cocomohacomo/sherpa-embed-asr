/**
 * @file punct_loglinear.hpp
 * @brief Phase 18 conversational punctuation: hashed-feature log-linear model.
 *
 * Replaces the Phase 14 count table for meetings / everyday conversation.
 * Two multinomial logistic models over character features of the
 * punctuation-free ASR text (python reference: punct_model.LogLinearPunct):
 *
 *  - inner (boundary after char i): {none, 、, 。, ？}; features are left
 *    1–4 / right 1–3 character n-grams, left×right pairs, the character-class
 *    pattern and position buckets;
 *  - end (after the last char): {。, ？, continue}; left 1–5 grams + class.
 *
 * Feature strings are hashed with FNV-1a (32 bit) into 2^B buckets; the
 * model file is dense float16 ("PUNCTLL1", little endian: uint32 buckets,
 * inner[buckets][4], end[buckets][3]). Pause length
 * between characters (sherpa token times) adds a per-class log-odds bonus.
 * Dependency-free; the trainer is apps/punct_loglinear_tool.cpp.
 */
#ifndef SHERPA_EMBED_ASR_PUNCT_LOGLINEAR_HPP_
#define SHERPA_EMBED_ASR_PUNCT_LOGLINEAR_HPP_

#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace sherpa_embed_asr {

/** Decision parameters (tuned on dev splits, docs/PHASE18). */
struct LogLinearPunctParams {
  double comma_threshold = -1.5;     /* log P(、)/P(none) + pause bonus > thr */
  double period_threshold = 5.0;     /* log P(。|？)/P(none) + bonus > thr (docs/REAZON_EVAL.md) */
  double pause_weight = 9.0;         /* comma bonus per second beyond floor */
  double pause_floor = 0.15;
  double period_pause_weight = 8.0;  /* sentence-end bonus per second */
  double period_pause_floor = 0.25;
  double question_bias = 1.5;        /* added to ？ vs 。 when both pass */
  double final_question_threshold = 0.5; /* log P(？)/P(。) at the end (or か-tail rule) */
  double final_cont_threshold = 18.0;    /* log P(cont)/P(end) → 「、」 */
  bool final_comma = true;
  int32_t min_gap = 2; /* chars between two marks / from either end */
  double cut_end_threshold = -4.0; /* at a commit cut: end mark only if log P(end)/P(cont) > thr */
  /* sentence end inside a final: model log-odds before the pause bonus must
   * exceed this (-inf = off; the BiGRU ensemble uses -3, docs/PUNCT_NN.md) */
  double period_min_logodds = -std::numeric_limits<double>::infinity();
};

class LogLinearPunct {
 public:
  static constexpr uint32_t kDefaultBuckets = 1u << 18;
  static constexpr int kInner = 4; /* none, 、, 。, ？ */
  static constexpr int kEnd = 3;   /* 。, ？, cont */

  /** "PUNCTLL1" (log-linear) or "PUNCTGR1" (BiGRU, docs/PUNCT_NN.md). */
  bool Load(const std::string& path, std::string* error);
  /** The model file's bytes (PUNCTLL1 / PUNCTGR1) read by the caller; @p name for messages. */
  bool LoadBytes(const std::string& data, const std::string& name, std::string* error);
  /** BiGRU model: its tuned decision parameters (thresholds, pause weights). */
  bool IsGru() const { return gru_.H > 0; }
  void ApplyGruParams(LogLinearPunctParams* p) const;
  bool Save(const std::string& path) const;
  bool Loaded() const { return loaded_; }

  /** Punctuation-free chars + inner labels (0 none 1 、 2 。 3 ？) + final label. */
  static void Boundaries(const std::u32string& text, std::u32string* plain,
                         std::vector<int>* labels);
  void InnerFeatures(const std::u32string& s, size_t i, std::vector<uint32_t>* out) const;
  void EndFeatures(const std::u32string& s, std::vector<uint32_t>* out) const;
  /** FNV-1a 32 of the UTF-8 feature string, masked to buckets (power of 2). */
  static uint32_t Hash(const std::string& feature, uint32_t buckets);

  /** Log-probabilities. */
  void Inner(const std::u32string& s, size_t i, double lp[kInner]) const;
  void End(const std::u32string& s, double lp[kEnd]) const;
  /** Every boundary at once (one BiGRU pass; per-boundary features for the
   *  log-linear model): inner [n * kInner], end of each prefix [n * kEnd]. */
  void Scores(const std::u32string& s, std::vector<double>* inner, std::vector<double>* end) const;

  /** The decision rule on precomputed log-probs (inner [n * kInner], end of
   *  the whole text [kEnd]) — shared by one model and the ensemble. */
  static std::u32string Decide(const std::u32string& plain, const std::vector<float>& times,
                               const LogLinearPunctParams& p, bool final_mark, bool cut,
                               const std::vector<double>& inner, const double* end);
  /** Insert marks into raw ASR text; times = start time per plain char. */
  std::u32string Punctuate(const std::u32string& plain, const std::vector<float>& times,
                           const LogLinearPunctParams& p, bool final_mark,
                           bool cut = false) const;

  /** Training (multinomial LR, Adagrad). texts: punctuated UTF-32 lines. */
  struct TrainOptions {
    int epochs = 3;
    double lr = 0.2;
    double l2 = 1e-7;
    int min_count = 3;
    uint64_t seed = 17;
    uint32_t buckets = kDefaultBuckets;
  };
  void Train(const std::vector<std::u32string>& texts, const TrainOptions& opt);

  /** For sentence_commit: P(sentence end after s). */
  double EndProbability(const std::u32string& s) const;

 private:
  bool loaded_ = false;
  uint32_t buckets_ = kDefaultBuckets;
  std::vector<float> inner_; /* buckets_ * kInner */
  std::vector<float> end_;   /* buckets_ * kEnd */
  /* BiGRU (ONNX GRU layout: gates z, r, h; linear_before_reset). W and R are
   * kept column-major per direction (dense.hpp AddMatVec) */
  struct Gru {
    uint32_t V = 0, E = 0, H = 0;
    std::vector<std::pair<char32_t, int32_t>> stoi; /* sorted code point -> id */
    std::vector<float> emb, W, R, B, iw, ib, ew, eb;
    double params[7] = {0};
  } gru_;
  bool LoadGru(const std::string& path, std::string* error);
  bool LoadGruBytes(const std::string& data, const std::string& path, std::string* error);
  /** fw/bw hidden states [n * H]; bw only when @p backward. */
  void GruRun(const std::u32string& s, std::vector<float>* fw, std::vector<float>* bw, bool backward) const;
};

}  // namespace sherpa_embed_asr

#endif  /* SHERPA_EMBED_ASR_PUNCT_LOGLINEAR_HPP_ */
