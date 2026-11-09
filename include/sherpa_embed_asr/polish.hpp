/**
 * @file polish.hpp
 * @brief Async LLM polish (keba / filler / normalize / summarize) — a client
 *        of the shared LlmWorker, off the Zipformer hot path.
 */
#ifndef SHERPA_EMBED_ASR_POLISH_HPP_
#define SHERPA_EMBED_ASR_POLISH_HPP_

#include <string>

#include "sherpa_embed_asr/asr_c_api.h"
#include "sherpa_embed_asr/llm_worker.hpp"

namespace sherpa_embed_asr {

class Engine;

/** True when GGUF + llama-server binary are discoverable. */
bool PolishAssetsAvailable();

/** Per-engine polish: emits ASR_EVENT_POLISHED from the worker thread. */
class PolishRuntime {
 public:
  PolishRuntime() = default;
  ~PolishRuntime() { Shutdown(); }
  PolishRuntime(const PolishRuntime&) = delete;
  PolishRuntime& operator=(const PolishRuntime&) = delete;

  /* lazy_unload: stop the llama-server after idle_unload_sec without a
   * request (python PolishWorker._maybe_unload_idle). */
  bool Init(Engine* engine, bool lazy_unload = true, double idle_unload_sec = 45.0);
  void Shutdown() { worker_.Shutdown(); }
  bool Available() const { return worker_.Available(); }
  bool Enqueue(AsrPolishLevel level, const std::string& text, double t0_sec, double t1_sec);

 private:
  void RunStage(AsrPolishLevel level, size_t stage, std::string text, std::string original, double t0,
                double t1);
  Engine* engine_ = nullptr;
  LlmWorker worker_;
};

const char* PolishStageName(AsrPolishLevel level);
const char* PolishSystemPrompt(AsrPolishLevel level);

}  // namespace sherpa_embed_asr

#endif  /* SHERPA_EMBED_ASR_POLISH_HPP_ */
