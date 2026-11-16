/**
 * @file decoded.hpp
 * @brief ASR decode result types shared by the engine, the finalization
 *        queue and the speaker-piece split. Internal.
 */
#ifndef SHERPA_EMBED_ASR_DECODED_HPP_
#define SHERPA_EMBED_ASR_DECODED_HPP_

#include <string>
#include <vector>

namespace sherpa_embed_asr {

/* One decoder token for the LLM interface: text, start (s, on the decoded
 * audio's clock), log-prob (when the sherpa C API gives ys_log_probs). */
struct AsrToken {
  std::string text;
  double t = 0.0;
  bool has_logprob = false;
  double logprob = 0.0;
};

/* One decode: text, char start times (s, on the decoded audio's clock), the
 * decode wall and, for llm_context, the tokens. */
struct DecodedUtterance {
  std::string text;
  std::vector<float> times;
  double wall = 0.0;
  std::vector<AsrToken> tokens; /* llm_context only (start on this audio's clock) */
  std::string lang;             /* the language that decoded it ("" = the main model's) */
};

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_DECODED_HPP_ */
