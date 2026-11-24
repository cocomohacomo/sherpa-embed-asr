/**
 * @file text_params.hpp
 * @brief Options -> parameters of the text stages (正文化, homophone choices),
 *        one mapping for the engine's text worker and the text core alone
 *        (asr_text_*). Internal; not installed.
 */
#ifndef SHERPA_EMBED_ASR_TEXT_PARAMS_HPP_
#define SHERPA_EMBED_ASR_TEXT_PARAMS_HPP_

#include <algorithm>

#include "engine_options.hpp"
#include "sherpa_embed_asr/homophone.hpp"
#include "sherpa_embed_asr/seibunka.hpp"

namespace sherpa_embed_asr {

/* ngram: the character n-gram scores the spellings — it sees two characters of
 * context, so dictionary word boundaries and a larger margin for one-kanji
 * spellings make up for it (docs/SEIBUNKA_TINY.md) */
inline SeibunkaParams SeibunkaParamsFrom(const EngineOptionsNative& o, bool ngram) {
  SeibunkaParams p;
  p.window = std::max<int32_t>(0, o.seibunka_window);
  p.margin = o.seibunka_margin;
  p.fillers = o.seibunka_fillers;
  if (ngram) {
    p.word_bounds = true;
    p.single_margin = o.seibunka_single_margin;
  }
  return p;
}

inline HomophoneParams HomophoneParamsFrom(const EngineOptionsNative& o) {
  HomophoneParams p;
  p.confirm_prob = o.homophone_confirm_prob;
  p.auto_prob = o.homophone_auto_prob;
  p.user_bonus = o.homophone_user_bonus;
  return p;
}

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_TEXT_PARAMS_HPP_ */
