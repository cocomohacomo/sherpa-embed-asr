/**
 * @file term_learner.hpp
 * @brief Session hotwords from the user's edits of finals, without an LLM
 *        (docs/SPEAKER_HOTWORD_PLAN.md §5).
 *
 * 1. Which words the edit introduced: the edited text aligned with the final
 *    (characters the user typed), the run of kanji / katakana / Latin around
 *    them (TermsFromEdit).
 * 2. Morphology: a run cut before its okurigana (素晴 / カビ臭 / ダメ出) grows
 *    to the word the kana-kanji table knows (素晴らしい); stems of 2+
 *    characters only (one kanji + kana is mostly an inflected verb). A word
 *    the final already had is not learned (the recognizer can write it).
 * 3. Masked estimate: the term's slot in the edited sentence is filled with
 *    each candidate — the term, what the recognizer wrote there, the term's
 *    reading in kana — and scored by the character n-gram; the term's share
 *    p says how much the language already expects it.
 * 4. Hotword strength from p: min + (max - min) * (1 - p). The cap keeps
 *    the context biasing from eating the rest of the utterance (a term at
 *    the dictionary's strength 4 dropped a following clause; 1.5 did not).
 *
 * Costs nothing on the decode path: it runs once per user edit.
 */
#ifndef SHERPA_EMBED_ASR_TERM_LEARNER_HPP_
#define SHERPA_EMBED_ASR_TERM_LEARNER_HPP_

#include <string>
#include <vector>

namespace sherpa_embed_asr {

class KanaKanjiDict;
class NgramScorer;

struct LearnedTerm {
  std::string term;
  double score = 0.0;  /* hotword strength (0 = the default) */
  double p_mask = -1.0; /* the term's share in the masked estimate (-1 = no n-gram) */
  std::string heard;   /* what the recognizer wrote in its place */
  bool completed = false; /* grown to a dictionary word */
};

struct TermLearnerParams {
  double score_min = 1.0;
  double score_max = 2.5;
};

/** dict / lm may be null (then no completion / a fixed score_max). Thread
 *  safe as long as both are no longer being loaded (const lookups only). */
std::vector<LearnedTerm> LearnTermsFromEdit(const std::string& before, const std::string& after,
                                            const KanaKanjiDict* dict, const NgramScorer* lm,
                                            const TermLearnerParams& params);

}  // namespace sherpa_embed_asr

#endif  /* SHERPA_EMBED_ASR_TERM_LEARNER_HPP_ */
