/**
 * @file turns.hpp
 * @brief Native port of events.SpeakerTurnMerger + textpost (Phase 12–14).
 */
#ifndef SHERPA_EMBED_ASR_TURNS_HPP_
#define SHERPA_EMBED_ASR_TURNS_HPP_

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "sherpa_embed_asr/config.hpp"
#include "sherpa_embed_asr/punct_loglinear.hpp"

namespace sherpa_embed_asr {

/* Defaults from config_schema.json (python TurnOptions reads the same). */
struct TurnOptionsNative {
  double max_gap_seconds = SchemaDouble("max_gap_seconds");
  double max_turn_seconds = SchemaDouble("max_turn_seconds");
  double backchannel_seconds = SchemaDouble("backchannel_seconds");
  bool merge_unknown = true;
  bool absorb_backchannel = SchemaBool("absorb_backchannel");
};

struct MergedTurnNative {
  double start = 0.0;
  double end = 0.0;
  std::string text;
  std::string speaker; /* empty = unknown */
  bool overlapped = false;
  bool backchannel = false;
};

struct TurnEventNative {
  std::string kind; /* opened | updated | closed */
  int32_t index = 0;
  MergedTurnNative turn;
};

struct SegmentNative {
  double start = 0.0;
  double end = 0.0;
  std::string text;
  std::string speaker;
  bool overlapped = false;
  bool backchannel = false;
};

/** Suite TurnEvent semantics; aizuchi keeps the speaker's turn open. */
class SpeakerTurnMergerNative {
 public:
  explicit SpeakerTurnMergerNative(TurnOptionsNative opt = {}) : opt_(opt) {}
  std::vector<TurnEventNative> Add(const SegmentNative& seg);
  std::vector<TurnEventNative> CloseOpen();
  const TurnOptionsNative& Options() const { return opt_; }
  void Clear() {
    turns_.clear();
    open_ = -1;
  }

 private:
  TurnOptionsNative opt_;
  std::vector<MergedTurnNative> turns_;
  int32_t open_ = -1;
  TurnEventNative Snap(const char* kind, int32_t idx) const;
};

/** Pause-aware lexical punctuation (python punct_model.PunctModel, or the
 *  Phase 18 log-linear model when the file starts with "PUNCTLL1"). */
class PunctModelNative {
 public:
  bool Load(const std::string& tsv_path, std::string* error);
  /** BiGRU model mixed with a log-linear one (docs/PUNCT_NN.md): the mean of
   *  their log-probabilities; its file carries the ensemble's thresholds.
   *  Call after Load(); false (ensemble off) when missing or not log-linear. */
  bool LoadNn(const std::string& path, std::string* error);
  bool Loaded() const { return loaded_; }
  bool IsLogLinear() const { return loglinear_.Loaded(); }
  /** "loglinear+gru" / "loglinear" / "gru" / "count" (stats). */
  const char* Kind() const {
    return !loaded_ ? "" : nn_.IsGru() ? "loglinear+gru" : loglinear_.IsGru() ? "gru" : loglinear_.Loaded() ? "loglinear" : "count";
  }
  LogLinearPunctParams loglinear_params;
  /** text: raw ASR output; char_times: start time per non-punct char. */
  /** cut: the text stops at a commit cut — end mark only if the end model
   *  favours a sentence end (python punctuate(cut=True)). */
  std::string Punctuate(const std::string& text, const std::vector<float>& char_times,
                        bool cut = false) const;
  /** Sentence-end probability after @p left (python PunctModel._end_prob). */
  double EndProb(const std::u32string& left, int32_t* evidence = nullptr) const;

  double comma_threshold = -2.0, pause_weight = 3.0, pause_floor = 0.15;
  double period_threshold = 2.0, period_pause_weight = 10.0, period_pause_floor = 0.25;
  double end_prior = 0.05, alpha = 2.0;
  double final_period_threshold = -4.0;
  int32_t final_min_evidence = 30;
  bool final_comma = true;
  int32_t min_count = 2;
  double cut_end_threshold = -4.0;

 private:
  bool loaded_ = false;
  LogLinearPunct loglinear_;
  LogLinearPunct nn_; /* BiGRU of the ensemble (empty = log-linear alone) */
  double nn_weight_ = 0.5; /* weight of the log-linear model */
  double prior_[3] = {0.9, 0.08, 0.02};
  std::unordered_map<std::string, std::array<int32_t, 3>> table_; /* "order\tkey" */
  const std::array<int32_t, 3>* Find(const char* order, const std::string& key) const;
  void Probs(const std::u32string& left, const std::u32string& right, double p[3]) const;
};

/** Per-character start times from sherpa tokens (python char_start_times). */
std::vector<float> CharStartTimes(const std::vector<std::string>& tokens,
                                  const std::vector<float>& timestamps);

/** Characters of @p text without punctuation / whitespace (char_times order). */
std::u32string PlainChars(const std::string& text);
/** Punctuation or whitespace (python: ch in _STRIP or ch.isspace()). */
bool IsPunctOrSpace(char32_t c);

/** Append 。 / ？ to an unpunctuated utterance (python textpost.punctuate_rule). */
std::string PunctuateRule(const std::string& text);
/** python cer.is_pure_backchannel_text (punctuation-insensitive). */
bool IsPureBackchannelText(const std::string& text);
/** UTF-8 codepoint count. */
int32_t Utf8Length(const std::string& s);
std::string TrimAscii(const std::string& s);

}  // namespace sherpa_embed_asr

#endif  /* SHERPA_EMBED_ASR_TURNS_HPP_ */
