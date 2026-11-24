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

/* python session_record; `extra` = fields of the C++ engine only, already
 * JSON (",\"key\":value..." or ""), appended inside the object */
std::string LlmSessionJson(const std::string& language, const std::string& asr_model,
                           const TermDictionaryNative* dictionary, int32_t sample_rate,
                           const std::string& extra = std::string());

/* A JSON string literal (quotes, escapes). */
std::string LlmJsonStr(const std::string& s);
/* a JSON number (4 decimals), whatever the host's C locale */
std::string LlmJsonNum(double v);

struct LlmOverlap {
  std::string speaker;
  double t0 = 0, t1 = 0;
};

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
  /* ---- schema /2: the C++ engine's runtime fields (python: absent) ---- */
  bool runtime = false;          /* write the fields below */
  double t0_unix = 0, t1_unix = 0;
  int32_t channel = 0;           /* input channel (0: single-channel input) */
  std::string speaker_name;      /* a name the user gave or a voiceprint's */
  std::string speaker_status, speaker_assignment, speaker_candidates_json; /* voiceprint identity */
  double speaker_confidence = 0;
  std::vector<LlmOverlap> overlaps; /* other voices over this final */
  const std::vector<double>* char_times = nullptr; /* abs. start per raw_text char (no punctuation) */
  bool has_audio = false;
  double audio_speech_dbfs = 0, audio_peak_dbfs = 0; /* of the final's own audio */
  int32_t audio_clipped = 0;
};

/* python context_record (reading is null: the host adds a kana reading) */
std::string LlmContextJson(const LlmFinal& f);

/* schema /2: a later change to the final `id` (kind: normalized | correction
 * | user_edit | speaker); `fields` = ",\"key\":value..." */
std::string LlmUpdateJson(int64_t id, const std::string& kind, const std::string& fields);

}  // namespace sherpa_embed_asr

#endif  /* SHERPA_EMBED_ASR_LLM_CONTEXT_HPP_ */
