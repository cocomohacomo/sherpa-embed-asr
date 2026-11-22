/**
 * @file polish.cpp
 * @brief Async LLM polish through the shared LlmWorker (llama-server).
 *
 * Discovers tools/llama.cpp/llama-server(.exe) + models/polish/polish.gguf
 * ($ASR_LLAMA_SERVER / $ASR_POLISH_GGUF override), and emits
 * ASR_EVENT_POLISHED without blocking Zipformer finals.
 */
#include "sherpa_embed_asr/polish.hpp"

#include <cstdlib>
#include <fstream>
#include <utility>
#include <vector>

#include "path_util.hpp"
#include "sherpa_embed_asr/engine.hpp"

namespace sherpa_embed_asr {
namespace {

std::string DetectGguf(const std::string& root) {
  const char* env = std::getenv("ASR_POLISH_GGUF");
  if (env && *env && std::ifstream(FsPath(env)).good()) return env;
  const std::string def = root + "/models/polish/polish.gguf";
  return std::ifstream(FsPath(def)).good() ? def : std::string();
}

std::vector<AsrPolishLevel> Stages(AsrPolishLevel level) {
  /* Presets run their stages in order (python polish_level chains). */
  if (level == ASR_POLISH_CLEAN) return {ASR_POLISH_KEBA, ASR_POLISH_FILLER};
  if (level == ASR_POLISH_FORMAL) return {ASR_POLISH_KEBA, ASR_POLISH_FILLER, ASR_POLISH_NORMALIZE};
  return {level};
}

}  // namespace

bool PolishAssetsAvailable() {
  /* In-process polish (llama-server) is retired. ASR_EVENT_POLISHED stays
   * reserved; asr_polish_available always returns 0. */
  return false;
}

const char* PolishStageName(AsrPolishLevel level) {
  switch (level) {
    case ASR_POLISH_FILLER:
      return "filler";
    case ASR_POLISH_NORMALIZE:
      return "normalize";
    case ASR_POLISH_SUMMARIZE:
      return "summarize";
    case ASR_POLISH_CLEAN:
      return "clean";
    case ASR_POLISH_FORMAL:
      return "formal";
    case ASR_POLISH_KEBA:
    default:
      return "keba";
  }
}

const char* PolishSystemPrompt(AsrPolishLevel level) {
  /* Single-line UTF-8 literals (MSVC /utf-8). */
  switch (level) {
    case ASR_POLISH_FILLER:
      return u8"あなたは日本語音声認識のフィラー除去担当です。「えー」「あー」「あのー」「まぁ」「そのー」など意味を持たないフィラー・感嘆のみを取り除きます。内容語は残し、フィラー除去後の本文だけを出力し、説明は書かないでください。";
    case ASR_POLISH_NORMALIZE:
      return u8"あなたは日本語音声認識の正文化担当です。話し言葉を読みやすい書き言葉に整え、句読点・漢字仮名遣いを整えます。話者の意図と事実・固有名詞は変えず、正文化後の本文だけを出力し、説明は書かないでください。";
    case ASR_POLISH_SUMMARIZE:
      return u8"あなたは日本語の会議・発話ログの要約担当です。与えられた認識テキストを簡潔に要約し、箇条書きを優先します。推測で事実を足さず、要約本文だけを出力し、説明は書かないでください。";
    case ASR_POLISH_KEBA:
    default:
      return u8"あなたは日本語音声認識のケバ取り担当です。言い直し・言い淀み・重複・途中で止まった断片だけを取り除き、意味のある発話内容は残します。語順・固有名詞・事実は変えず、ケバ取り後の本文だけを出力し、説明は書かないでください。";
  }
}

bool PolishRuntime::Init(Engine* engine, bool lazy_unload, double idle_unload_sec) {
  engine_ = engine;
  const std::string root = LlmInstallRoot();
  LlmWorkerOptions o;
  o.server_bin = FindLlamaServer(root);
  o.model = DetectGguf(root);
  o.lazy_unload = lazy_unload;
  o.idle_unload_sec = idle_unload_sec;
  return worker_.Init(std::move(o));
}

bool PolishRuntime::Enqueue(AsrPolishLevel level, const std::string& text, double t0_sec, double t1_sec) {
  if (!engine_ || text.empty() || level == ASR_POLISH_OFF || !worker_.Available()) return false;
  RunStage(level, 0, text, text, t0_sec, t1_sec);
  return true;
}

void PolishRuntime::RunStage(AsrPolishLevel level, size_t stage, std::string text, std::string original,
                             double t0, double t1) {
  const std::vector<AsrPolishLevel> stages = Stages(level);
  const AsrPolishLevel cur = stages[stage];
  const std::string input = text;
  worker_.Enqueue(PolishSystemPrompt(cur), input, cur == ASR_POLISH_SUMMARIZE ? 512 : 256,
                  [this, level, stage, text = std::move(text), original = std::move(original), t0, t1,
                   n = stages.size(), cur](const std::string& out, const std::string& err) {
                    if (!err.empty() || out.empty()) {
                      const std::string why =
                          err == "empty response" || err.empty()
                              ? std::string("empty polish response (") + PolishStageName(cur) + ")"
                              : err;
                      engine_->EmitPolished(level, text, original, t0, t1, why);
                      return;
                    }
                    if (stage + 1 < n) {
                      RunStage(level, stage + 1, out, original, t0, t1);
                      return;
                    }
                    engine_->EmitPolished(level, out, original, t0, t1, std::string());
                  });
}

}  // namespace sherpa_embed_asr

/* ---- C ABI (available) — request lives in c_api.cpp with AsrEngine ---- */

extern "C" {

ASR_API int asr_polish_available(void) {
  return sherpa_embed_asr::PolishAssetsAvailable() ? 1 : 0;
}

}  /* extern "C" */
