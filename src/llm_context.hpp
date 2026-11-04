/**
 * @file llm_context.hpp
 * @brief LLM interface records (schema sherpa-embed-asr.llm-context/1,
 *        python sherpa_embed_asr.llm_context; docs/LLM_INTERFACE.md).
 *        Output only. Internal header (not installed).
 */
#ifndef SHERPA_EMBED_ASR_LLM_CONTEXT_HPP_
#define SHERPA_EMBED_ASR_LLM_CONTEXT_HPP_

#include <cstdint>
#include <string>
#include <vector>

#include "sherpa_embed_asr/engine.hpp"
#include "sherpa_embed_asr/textpost.hpp"

namespace sherpa_embed_asr {

/* python session_record */
std::string LlmSessionJson(const std::string& language, const std::string& asr_model,
                           const TermDictionaryNative* dictionary, int32_t sample_rate);

struct LlmFinal {
  int64_t id = 0;
  double t0 = 0, t1 = 0, speech_t0 = 0, speech_t1 = 0;
  const std::string* speaker = nullptr; /* null without diarization */
  bool overlapped = false, backchannel = false, cut_end = false;
  std::string text, raw_text;
  const std::vector<AsrToken>* tokens = nullptr; /* null: dropped / no timestamps */
  double token_t0 = 0;                           /* absolute start of the decoded audio */
  double low_logprob = -1.0;
  std::vector<DictEdit> edits;
  std::string punctuation, numerals;
};

/* python context_record (reading is null: the host adds a kana reading) */
std::string LlmContextJson(const LlmFinal& f);

}  // namespace sherpa_embed_asr

#endif  /* SHERPA_EMBED_ASR_LLM_CONTEXT_HPP_ */
