/**
 * @file correction.hpp
 * @brief Correction suggestions (docs/CONTEXT_CORRECTION.md): after a final
 *        with low-confidence characters, a small LLM (LFM2.5 GGUF) proposes a
 *        rewrite of the marked spans on the shared LlmWorker. The suggestion
 *        is an ASR_EVENT_CORRECTION for the user to accept or ignore — never
 *        applied automatically (automatic rewrites raised CER in evaluation).
 */
#ifndef SHERPA_EMBED_ASR_CORRECTION_HPP_
#define SHERPA_EMBED_ASR_CORRECTION_HPP_

#include <cstdint>
#include <string>
#include <vector>

#include "sherpa_embed_asr/decoded.hpp"
#include "sherpa_embed_asr/llm_worker.hpp"

namespace sherpa_embed_asr {

class Engine;

/** Raw text with 【】 around the characters of tokens whose log-prob is below
 *  threshold ("" when none is); adjacent marks merge. */
std::string MarkLowConfidence(const std::vector<AsrToken>& tokens, double threshold);

/** Levenshtein distance in code points. */
int32_t CharEditDistance(const std::string& a, const std::string& b);
/** A suggestion is offered only when it changes at most 30 % of the
 *  characters (at least 2): the LLM cannot hear the audio. */
bool AcceptSuggestion(const std::string& original, const std::string& suggestion);

/** The model path: $ASR_CORRECTION_GGUF, else option correction_model. */
std::string CorrectionModelPath(const std::string& option_path);

class CorrectionRuntime {
 public:
  bool Init(Engine* engine, const std::string& model, bool lazy_unload, double idle_unload_sec);
  void Shutdown() { worker_.Shutdown(); }
  bool Available() const { return worker_.Available(); }
  /** Ask for a suggestion for one final (marked = MarkLowConfidence). */
  bool Enqueue(int64_t final_id, const std::string& original, const std::string& marked, double t0_unix,
               double t1_unix);

 private:
  Engine* engine_ = nullptr;
  LlmWorker worker_;
};

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_CORRECTION_HPP_ */
