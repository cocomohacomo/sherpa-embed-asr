/**
 * @file correction.cpp
 * @brief CorrectionRuntime and the low-confidence marking.
 */
#include "sherpa_embed_asr/correction.hpp"

#include <algorithm>
#include <cstdlib>
#include <utility>

#include "sherpa_embed_asr/engine.hpp"
#include "sherpa_embed_asr/textpost.hpp"
#include "sherpa_embed_asr/turns.hpp"

namespace sherpa_embed_asr {
namespace {

/* Same instructions as scripts/eval_context_correction.py (span mode). */
const char* kSystem =
    u8"あなたは日本語音声認識の誤り訂正担当です。認識結果には同音異義語・聞き間違い・脱字が含まれます。"
    u8"読み（発音）が同じか近い語への置き換えだけを行い、意味の追加・言い換え・要約・文の省略はしません。"
    u8"誤りが無ければそのまま返します。訂正後の文だけを出力します。"
    u8"【】で囲んだ部分が聞き取りの怪しい箇所です。そこだけを直し、【】は外して出力します。"
    u8"例: 今日は会議で新しい【機格】を説明します → 今日は会議で新しい企画を説明します。"
    u8"例: 来週の天気は回復に向かう【見混み】です → 来週の天気は回復に向かう見込みです。";

std::string StripMarks(std::string s) {
  for (const char* m : {u8"【", u8"】"}) {
    for (size_t p = s.find(m); p != std::string::npos; p = s.find(m)) s.erase(p, std::string(m).size());
  }
  return s;
}

}  // namespace

std::string CorrectionModelPath(const std::string& option_path) {
  const char* env = std::getenv("ASR_CORRECTION_GGUF");
  return env && *env ? std::string(env) : option_path;
}

bool CorrectionRuntime::Init(Engine* engine, const std::string& model, bool lazy_unload, double idle_unload_sec) {
  engine_ = engine;
  LlmWorkerOptions o;
  o.server_bin = FindLlamaServer(LlmInstallRoot());
  o.model = model;
  o.n_threads = 1; /* stays off the ASR cores as much as possible */
  o.lazy_unload = lazy_unload;
  o.idle_unload_sec = idle_unload_sec;
  return worker_.Init(std::move(o));
}

bool CorrectionRuntime::Enqueue(int64_t final_id, const std::string& original, const std::string& marked,
                                double t0_unix, double t1_unix) {
  if (!engine_ || marked.empty() || !worker_.Available()) return false;
  const int max_tokens = static_cast<int>(2 * Utf8Length(original) + 16);
  return worker_.Enqueue(kSystem, marked, max_tokens,
                         [this, final_id, original, t0_unix, t1_unix](const std::string& out, const std::string& err) {
                           std::string line = out.substr(0, out.find('\n'));
                           line = TrimAscii(StripMarks(line));
                           if (!err.empty() || !AcceptSuggestion(original, line)) return;
                           engine_->EmitCorrection(final_id, original, line, t0_unix, t1_unix);
                         });
}

}  // namespace sherpa_embed_asr
