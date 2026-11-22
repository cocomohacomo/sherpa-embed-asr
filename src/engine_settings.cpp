/**
 * @file engine_settings.cpp
 * @brief Engine helpers for SEASET01 settings packs (docs/SETTINGS_PACK.md).
 */
#include "engine_impl.hpp"
#include "settings_pack.hpp"
#include "sherpa_embed_asr/json_lite.hpp"

#include <sstream>

namespace sherpa_embed_asr {

bool Engine::ExportSettingsPack(const std::string& path, int32_t flags) {
  std::string err;
  if (!ExportSettings(this, path, flags, &err)) {
    SetLastError(err.empty() ? "export_settings failed" : err);
    return false;
  }
  return true;
}

bool Engine::ImportSettingsPack(const std::string& path, int32_t flags) {
  std::string err;
  if (!ImportSettings(this, path, flags, &err)) {
    SetLastError(err.empty() ? "import_settings failed" : err);
    return false;
  }
  return true;
}

std::map<std::string, std::string> Engine::OptionsDump() const {
  if (!impl_) return {};
  return DumpOptions(impl_->opt, impl_->config);
}

std::string Engine::DictionaryJson() const {
  if (!impl_ || !impl_->dictionary.Loaded()) return "[]";
  return impl_->dictionary.ToJson();
}

std::string Engine::HotwordsText() const {
#if SHERPA_EMBED_ASR_HAS_SHERPA
  if (!impl_) return {};
  std::lock_guard<std::mutex> lock(impl_->asr_mu);
  std::string o;
  for (const auto& t : impl_->live_terms) {
    const auto it = impl_->learned_scores.find(t);
    char sc[32] = "";
    if (it != impl_->learned_scores.end() && it->second > 0.0)
      std::snprintf(sc, sizeof(sc), ":%.3g", it->second);
    o += (o.empty() ? "" : "\n") + t + sc;
  }
  return o;
#else
  return {};
#endif
}

std::string Engine::ExportVoiceprintBytes(std::string* err) const {
  auto lock = WorkLock();
  if (!diarizer_) {
    if (err) *err = "voiceprint not enabled";
    return {};
  }
  return diarizer_->ExportVoiceprintBytes(err);
}

bool Engine::ImportVoiceprintBytes(const std::string& bytes, std::string* err) {
  auto lock = WorkLock();
  if (!diarizer_) {
    if (err) *err = "voiceprint not enabled";
    return false;
  }
  return diarizer_->ImportVoiceprintBytes(bytes, err);
}

bool Engine::ReplaceDictionary(const std::string& json, std::string* err) {
  if (!impl_) {
    if (err) *err = "engine not ready";
    return false;
  }
  TermDictionaryNative dict;
  if (!dict.LoadFromString(json, err, "json")) return false;
#if SHERPA_EMBED_ASR_HAS_SHERPA
  std::lock_guard<std::mutex> lock(impl_->asr_mu);
  impl_->dictionary = std::move(dict);
  if (impl_->opt.hotwords_score > 0.f) {
    if (impl_->token_chars.empty()) impl_->token_chars = LoadTokenChars(impl_->tokens);
    impl_->dict_hotwords = impl_->dictionary.Hotwords(impl_->token_chars, impl_->opt.hotwords_score);
    impl_->hotwords = impl_->dict_hotwords;
  }
#else
  impl_->dictionary = std::move(dict);
#endif
  return true;
}

bool Engine::ApplySpeakersJson(const std::string& json, std::string* warn) {
  using json::JsonReader;
  using json::JsonValue;
  JsonValue root;
  std::string jerr;
  if (!JsonReader(json).Parse(&root, &jerr) || root.kind != JsonValue::kArray) {
    if (warn) *warn = "speakers.json: " + jerr;
    return false;
  }
  int n = 0;
  for (const auto& item : root.items) {
    if (item.kind != JsonValue::kObject) continue;
    const JsonValue* id = item.Get("id");
    const JsonValue* name = item.Get("name");
    if (!id || id->kind != JsonValue::kString || id->str.empty()) continue;
    const char* nm = (name && name->kind == JsonValue::kString) ? name->str.c_str() : "";
    if (RenameSpeaker(id->str.c_str(), nm) >= 0) ++n;
  }
  if (warn && n == 0) *warn = "speakers.json: no renames applied";
  return true;
}

void Engine::NoteImportedOptions(const std::string& options_json, std::string* warn) {
  /* Full option restore needs a new engine; keep the JSON for the host and
   * apply only runtime-safe keys when encoded as k=v lines is impractical
   * from a dump map. Surface guidance in last_error / *warn. */
  imported_options_json_ = options_json;
  if (warn)
    *warn = "options.json stored; recreate the engine with matching config/"
            "options for full effect (runtime set_options covers partial cadence only)";
}

}  // namespace sherpa_embed_asr
