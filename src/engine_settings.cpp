/**
 * @file engine_settings.cpp
 * @brief Engine helpers for SEASET01 settings packs (docs/SETTINGS_PACK.md).
 */
#include "engine_impl.hpp"
#include "text_format.hpp"
#include "settings_pack.hpp"
#include "sherpa_embed_asr/json_lite.hpp"

#include <cstdio>
#include <sstream>

namespace sherpa_embed_asr {

bool Engine::ExportSettingsPack(const std::string& path, int32_t flags, const std::string& passphrase) {
  std::string err;
  if (!ExportSettings(this, UserPath(path), flags, passphrase, &err)) {
    SetLastError(err.empty() ? "export_settings failed" : err);
    return false;
  }
  SetLastError({});
  return true;
}

bool Engine::ImportSettingsPack(const std::string& path, int32_t flags, const std::string& passphrase) {
  std::string err;
  if (!ImportSettings(this, UserPath(path), flags, passphrase, &err)) {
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
  if (!impl_) return "[]";
  std::shared_ptr<const TermDictionaryNative> dict;
  {
    std::lock_guard<std::mutex> lock(impl_->asr_mu);
    dict = impl_->dictionary;
  }
  return dict->Loaded() ? dict->ToJson() : "[]";
}

std::string Engine::HotwordsText() const {
#if SHERPA_EMBED_ASR_HAS_SHERPA
  if (!impl_) return {};
  std::lock_guard<std::mutex> lock(impl_->asr_mu);
  std::string o;
  for (const auto& t : impl_->live_terms) {
    const auto it = impl_->learned_scores.find(t);
    const bool scored = it != impl_->learned_scores.end() && it->second > 0.0;
    o += (o.empty() ? "" : "\n") + t + (scored ? ":" + FormatGeneral(it->second, 3) : std::string());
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

bool Engine::ProbeVoiceprintBytes(const std::string& bytes, std::string* err) const {
  auto lock = WorkLock();
  if (!diarizer_) {
    if (err) *err = "voiceprint not enabled";
    return false;
  }
  return diarizer_->ProbeVoiceprintBytes(bytes, err);
}

bool Engine::ReplaceDictionary(const std::string& json, std::string* err) {
  if (!impl_) {
    if (err) *err = "engine not ready";
    return false;
  }
  auto dict = std::make_shared<TermDictionaryNative>();
  if (!dict->LoadFromString(json, err, "json")) return false;
#if SHERPA_EMBED_ASR_HAS_SHERPA
  bool need_tokens = false;
  {
    std::lock_guard<std::mutex> lock(impl_->asr_mu);
    need_tokens = impl_->token_chars.empty();
  }
  std::unordered_set<char32_t> loaded_tokens;
  if (need_tokens) loaded_tokens = LoadTokenChars(impl_->asr_files.tokens);
#endif
  std::string corr_hw;
#if SHERPA_EMBED_ASR_HAS_SHERPA
  std::unordered_set<char32_t> vocab;
  {
    std::lock_guard<std::mutex> lock(impl_->asr_mu);
    if (impl_->token_chars.empty()) impl_->token_chars = std::move(loaded_tokens);
    vocab = impl_->token_chars;
  }
  /* the hotword lines off the lock (the finalizer takes asr_mu per final) */
  std::string dict_hw = impl_->opt.hotwords_score > 0.f ? dict->Hotwords(vocab, impl_->opt.hotwords_score) : "";
  corr_hw = dict->Hotwords(vocab, impl_->opt.correction_hotword_score);
  {
    std::lock_guard<std::mutex> lock(impl_->asr_mu);
    impl_->dictionary = std::move(dict);
    impl_->dict_hotwords = std::move(dict_hw);
    impl_->hotwords = impl_->dict_hotwords;
  }
#else
  {
    std::lock_guard<std::mutex> lock(impl_->asr_mu);
    impl_->dictionary = std::move(dict);
  }
#endif
  /* correction mu_ is not taken under asr_mu: the text worker reads these
   * hotwords under mu_ and the live list under asr_mu. */
  if (correction_) correction_->SetDictionaryHotwords(std::move(corr_hw));
  return true;
}

bool Engine::ApplySpeakersJson(const std::string& json, std::string* warn) {
  using json::JsonReader;
  using json::JsonValue;
  JsonValue root;
  std::string jerr;
  if (!JsonReader(json).Parse(&root, &jerr) || root.kind != JsonValue::kArray) {
    if (warn) *warn = "speakers.json: " + (jerr.empty() ? "not a JSON array" : jerr);
    return false;
  }
  int seen = 0;
  std::string failed;
  for (const auto& item : root.items) {
    if (item.kind != JsonValue::kObject) continue;
    const JsonValue* id = item.Get("id");
    const JsonValue* name = item.Get("name");
    if (!id || id->kind != JsonValue::kString || id->str.empty()) continue;
    ++seen;
    const char* nm = (name && name->kind == JsonValue::kString) ? name->str.c_str() : "";
    if (RenameSpeaker(id->str.c_str(), nm) < 0) {
      if (!failed.empty()) failed += ",";
      failed += id->str;
    }
  }
  if (warn) {
    if (seen == 0) *warn = "speakers.json: no speaker ids";
    else if (!failed.empty()) *warn = "speakers.json: rename failed for " + failed;
    else *warn = {};
  }
  return true;
}

bool Engine::NoteImportedOptions(const std::string& options_json, std::string* warn) {
  using json::JsonReader;
  using json::JsonValue;
  JsonValue root;
  std::string jerr;
  if (!JsonReader(options_json).Parse(&root, &jerr) || root.kind != JsonValue::kObject) {
    if (warn) *warn = "options.json: " + (jerr.empty() ? "not a JSON object" : jerr);
    return false;
  }
  std::string runtime;
  std::string deferred;
  int deferred_n = 0;
  for (const auto& member : root.members) {
    const std::string& key_in = member.first;
    const JsonValue& value = member.second;
    if (value.kind != JsonValue::kString || value.str.find_first_of(";\r\n") != std::string::npos) {
      if (deferred_n < 8) deferred += (deferred.empty() ? "" : ", ") + key_in;
      ++deferred_n;
      continue;
    }
    std::string key = key_in;
    const std::string native = NativeOptionName(key);
    if (!native.empty()) key = native;
    if (key == "input_sample_rate") continue; /* the host's device's, not a setting to carry over */
    /* input_mode: not in the middle of a stream */
    if (!IsRuntimeOption(key) || (key == "input_mode" && InputModeError(TrimAscii(value.str)) != ASR_OK)) {
      if (deferred_n < 8) deferred += (deferred.empty() ? "" : ", ") + key_in;
      ++deferred_n;
      continue;
    }
    runtime += key + "=" + value.str + "\n";
  }
  if (!runtime.empty() && !SetRuntimeOptions(runtime.c_str())) {
    if (warn) *warn = std::string(LastError());
    if (warn && warn->empty()) *warn = "options.json: set_options failed";
    return false;
  }
  imported_options_json_ = options_json;
  if (warn) {
    if (deferred_n == 0) {
      *warn = {};
    } else {
      *warn = "options.json: " + std::to_string(deferred_n) +
              " key(s) need a new engine (" + deferred +
              (deferred_n > 8 ? ", ..." : "") + ")";
    }
  }
  return true;
}

}  // namespace sherpa_embed_asr
