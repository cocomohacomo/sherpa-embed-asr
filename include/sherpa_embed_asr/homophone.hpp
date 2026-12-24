/**
 * @file homophone.hpp
 * @brief Dynamic masked estimation for same-reading spellings (docs/HOMOPHONE.md).
 *
 * The 正文化 stage decides a kana span from a few characters of context; a
 * homophone (げんか: 原価 / 喧嘩, ようじ: 幼児 / 楊枝) cannot always be told
 * that way. This session keeps every such decision point of the meeting:
 *
 * 1. Masked estimate: the span is masked and each option — the spellings
 *    and the kana reading — is put in its place; the character n-gram scores
 *    the surrounding text, a softmax gives each option's probability.
 * 2. A homophone (two or more spellings) whose current text is below
 *    `confirm_prob`: the point is pending and shown as [原価/喧嘩/other].
 * 3. The user picks one (or types another): the final's text changes, and
 *    the pick becomes evidence for the reading in this session.
 * 4. Every pending point of the whole transcript is estimated again with the
 *    evidence (and the changed context); the ones now above `confirm_prob`
 *    are decided without asking. Later finals start from the same evidence.
 *
 * No LLM: one n-gram pass over ~20 characters per option.
 */
#ifndef SHERPA_EMBED_ASR_HOMOPHONE_HPP_
#define SHERPA_EMBED_ASR_HOMOPHONE_HPP_

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "sherpa_embed_asr/seibunka.hpp"

namespace sherpa_embed_asr {

class NgramScorer;

struct HomophoneParams {
  double confirm_prob = 0.99; /* not asked: the current text is at least this likely */
  double auto_prob = 0.9;    /* decided without asking: a spelling the user picked before is at least this likely */
  double user_bonus = 3.0;   /* nats a spelling gains per pick of the user for its reading */
  double max_bonus = 9.0;    /* three picks: the context can still outweigh one or two */
  int32_t context = 8;       /* characters of the final on each side of the span */
};

struct HomophoneOption {
  std::string text;
  double prob = 0.0;
};

struct HomophoneChoice {
  int64_t id = 0;
  int64_t final_id = 0;
  size_t at = 0, len = 0; /* code points in the final's text */
  std::string reading, current;
  std::vector<HomophoneOption> options; /* most likely first; current is one of them */
};

struct HomophoneUpdate {
  int64_t final_id = 0;
  std::string before, text;
  std::vector<int64_t> choices; /* the decision points settled in this final */
  bool by_user = false;         /* false: decided by the re-estimate */
};

class HomophoneSession {
 public:
  void Init(const NgramScorer* lm, const HomophoneParams& p) {
    lm_ = lm;
    p_ = p;
  }
  void Clear();
  /* a new meeting: the finals go, the user's picks (evidence) stay */
  void ClearKeepEvidence() { texts_.clear(); items_.clear(); }
  /** Drop the user's picks only (a settings pack replaces them). */
  void ClearEvidence() {
    bonus_.clear();
    for (Item& it : items_) it.stale = true;
  }
  /* the evidence as "reading\tspelling\tnats" lines (to keep across runs) */
  std::string Evidence() const;
  /* adds lines of Evidence() (bonus capped as a pick's); returns how many */
  int32_t AddEvidence(const std::string& lines);
  /** A final after 正文化. Returns its text — changed where the session's
   *  evidence already decides a point — and leaves the unsure points pending. */
  std::string AddFinal(int64_t final_id, const SeibunkaOutput& normalized);
  /** Drop a final's text and choices (it is normalized again after a correction). */
  void Forget(int64_t final_id);
  /** The user's pick for a pending point (an option's text, or any other
   *  text). Returns the finals whose text changed (the picked one first, then
   *  the ones the re-estimate decided); empty + *err for an unknown id. */
  std::vector<HomophoneUpdate> Choose(int64_t choice_id, const std::string& text, std::string* err);
  std::vector<HomophoneChoice> Pending() const;
  std::vector<HomophoneChoice> PendingOf(int64_t final_id) const;
  std::string Text(int64_t final_id) const;
  /** Masked estimate: P(option) for the slot between left and right. */
  std::vector<double> MaskProbs(const std::u32string& left, const std::vector<std::u32string>& options,
                                const std::u32string& right, const std::string& reading = std::string()) const;
  /** [{"id":..,"final":..,"at":..,"len":..,"reading":..,"current":..,"options":[{"text":..,"p":..}]}] */
  static std::string Json(const std::vector<HomophoneChoice>& choices);
  /** The final's text with its pending points as [a/b/other] (console / logs). */
  std::string Marked(int64_t final_id) const;

 private:
  struct Item {
    int64_t id = 0, final_id = 0;
    size_t at = 0, len = 0;
    std::u32string reading, current;
    std::vector<std::u32string> options;
    bool pending = true;
    bool stale = true; /* its text or evidence changed since the last estimate */
  };
  std::vector<double> Probs(const Item& it) const;
  void Apply(Item* it, const std::u32string& text);
  HomophoneChoice View(const Item& it) const;
  /* decide what the evidence decides; returns per final the settled ids */
  void Settle(std::map<int64_t, HomophoneUpdate>* updates);

  const NgramScorer* lm_ = nullptr;
  HomophoneParams p_;
  int64_t next_id_ = 0;
  std::map<int64_t, std::u32string> texts_;
  std::vector<Item> items_;
  std::map<std::u32string, std::map<std::u32string, double>> bonus_; /* reading -> spelling -> nats */
};

}  // namespace sherpa_embed_asr

#endif  /* SHERPA_EMBED_ASR_HOMOPHONE_HPP_ */
