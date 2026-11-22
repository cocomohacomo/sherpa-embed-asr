/**
 * @file settings_pack.cpp
 * @brief SEASET01 user-settings archive (docs/SETTINGS_PACK.md).
 */
#include "settings_pack.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

#include "engine_impl.hpp"
#include "llm_context.hpp"
#include "path_util.hpp"
#include "sherpa_embed_asr/asr_c_api.h"
#include "sherpa_embed_asr/engine.hpp"
#include "sherpa_embed_asr/textpost.hpp"

namespace sherpa_embed_asr {
namespace {

constexpr char kMagic[8] = {'S', 'E', 'A', 'S', 'E', 'T', '0', '1'};
constexpr uint32_t kVersion = 1;

void PutU16(std::string* o, uint16_t v) {
  o->push_back(static_cast<char>(v & 0xff));
  o->push_back(static_cast<char>((v >> 8) & 0xff));
}
void PutU32(std::string* o, uint32_t v) {
  for (int i = 0; i < 4; ++i) o->push_back(static_cast<char>((v >> (8 * i)) & 0xff));
}
void PutU64(std::string* o, uint64_t v) {
  for (int i = 0; i < 8; ++i) o->push_back(static_cast<char>((v >> (8 * i)) & 0xff));
}
bool GetU16(const std::string& b, size_t* i, uint16_t* v) {
  if (*i + 2 > b.size()) return false;
  *v = static_cast<uint8_t>(b[*i]) | (static_cast<uint16_t>(static_cast<uint8_t>(b[*i + 1])) << 8);
  *i += 2;
  return true;
}
bool GetU32(const std::string& b, size_t* i, uint32_t* v) {
  if (*i + 4 > b.size()) return false;
  *v = 0;
  for (int k = 0; k < 4; ++k) *v |= static_cast<uint32_t>(static_cast<uint8_t>(b[*i + k])) << (8 * k);
  *i += 4;
  return true;
}
bool GetU64(const std::string& b, size_t* i, uint64_t* v) {
  if (*i + 8 > b.size()) return false;
  *v = 0;
  for (int k = 0; k < 8; ++k) *v |= static_cast<uint64_t>(static_cast<uint8_t>(b[*i + k])) << (8 * k);
  *i += 8;
  return true;
}

bool Fail(std::string* err, const std::string& m) {
  if (err) *err = m;
  return false;
}

bool IsModelPathKey(const std::string& k) {
  if (k.rfind("struct:", 0) == 0) {
    return k != "struct:enable_diarization" && k != "struct:max_speakers" &&
           k != "struct:max_speech_sec" && k != "struct:rtf_warn_threshold" &&
           k != "struct:num_threads_asr" && k != "struct:sample_rate" && k != "struct:debug" &&
           k != "struct:polish_level" && k != "struct:provider";
  }
  return k == "dictionary" || k == "voiceprint_store" || k == "voiceprint_bundle" ||
         k == "seibunka_dict" || k == "seibunka_lm" || k == "seibunka_ranker" || k == "seibunka_keep" ||
         k == "punct_model" || k == "punct_nn_model" || k == "correction_model" ||
         k == "correction_model_path";
}

std::string OptionsJson(const std::map<std::string, std::string>& dump) {
  std::string o = "{";
  bool first = true;
  for (const auto& kv : dump) {
    if (IsModelPathKey(kv.first)) continue;
    if (kv.second.empty() && kv.first.rfind("struct:", 0) == 0) continue;
    if (!first) o += ",";
    first = false;
    o += LlmJsonStr(kv.first) + ":" + LlmJsonStr(kv.second);
  }
  return o + "}";
}

const SettingsEntry* Find(const std::vector<SettingsEntry>& es, const char* name) {
  for (const auto& e : es)
    if (e.name == name) return &e;
  return nullptr;
}

}  // namespace

bool WriteSettingsPack(const std::string& path, const std::vector<SettingsEntry>& entries, std::string* err) {
  std::string body;
  body.append(kMagic, 8);
  PutU32(&body, kVersion);
  PutU32(&body, static_cast<uint32_t>(entries.size()));
  for (const auto& e : entries) {
    if (e.name.size() > 0xffff) return Fail(err, "entry name too long: " + e.name);
    PutU16(&body, static_cast<uint16_t>(e.name.size()));
    body += e.name;
    PutU64(&body, static_cast<uint64_t>(e.data.size()));
    body += e.data;
  }
  std::ofstream f(FsPath(path), std::ios::binary);
  if (!f) return Fail(err, "cannot write " + path);
  f.write(body.data(), static_cast<std::streamsize>(body.size()));
  if (!f) return Fail(err, "write failed: " + path);
  return true;
}

bool ReadSettingsPack(const std::string& path, std::vector<SettingsEntry>* entries, std::string* err) {
  std::ifstream f(FsPath(path), std::ios::binary);
  if (!f) return Fail(err, "cannot read " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  const std::string b = ss.str();
  if (b.size() < 16 || std::memcmp(b.data(), kMagic, 8) != 0) return Fail(err, "not a SEASET01 file");
  size_t i = 8;
  uint32_t ver = 0, n = 0;
  if (!GetU32(b, &i, &ver) || ver != kVersion) return Fail(err, "unsupported SEASET01 version");
  if (!GetU32(b, &i, &n)) return Fail(err, "truncated pack");
  entries->clear();
  entries->reserve(n);
  for (uint32_t k = 0; k < n; ++k) {
    uint16_t nl = 0;
    uint64_t dl = 0;
    if (!GetU16(b, &i, &nl) || i + nl > b.size()) return Fail(err, "truncated pack name");
    SettingsEntry e;
    e.name.assign(b.data() + i, nl);
    i += nl;
    if (!GetU64(b, &i, &dl) || i + dl > b.size()) return Fail(err, "truncated pack data");
    e.data.assign(b.data() + i, static_cast<size_t>(dl));
    i += static_cast<size_t>(dl);
    entries->push_back(std::move(e));
  }
  return true;
}

bool ExportSettings(Engine* engine, const std::string& path, int32_t flags, std::string* err) {
  if (!engine || path.empty()) return Fail(err, "engine/path required");
  if (!engine->Ready()) return Fail(err, "engine not ready");
  if (flags == 0) flags = kSettingsAll;
  std::vector<SettingsEntry> entries;
  std::vector<std::string> comps;
  const auto now = std::chrono::duration_cast<std::chrono::seconds>(
                       std::chrono::system_clock::now().time_since_epoch())
                       .count();

  if (flags & kSettingsOptions) {
    entries.push_back({"options.json", OptionsJson(engine->OptionsDump())});
    comps.push_back("options");
  }
  if ((flags & kSettingsDictionary) && engine->DictionaryJson().size() > 2) {
    entries.push_back({"dictionary.json", engine->DictionaryJson()});
    comps.push_back("dictionary");
  }
  if (flags & kSettingsHotwords) {
    const std::string hw = engine->HotwordsText();
    if (!hw.empty()) {
      entries.push_back({"hotwords.txt", hw});
      comps.push_back("hotwords");
    }
  }
  if (flags & kSettingsHomophone) {
    const std::string ev = engine->HomophoneEvidence();
    if (!ev.empty()) {
      entries.push_back({"homophone_evidence.tsv", ev});
      comps.push_back("homophone");
    }
  }
  if (flags & kSettingsSpeakers) {
    const std::string sp = engine->SpeakersJson();
    if (sp.size() > 2) {
      entries.push_back({"speakers.json", sp});
      comps.push_back("speakers");
    }
  }
  if (flags & kSettingsVoiceprints) {
    std::string verr;
    const std::string bytes = engine->ExportVoiceprintBytes(&verr);
    if (!bytes.empty()) {
      entries.push_back({"voiceprints.oed", bytes});
      comps.push_back("voiceprints");
    } else if (!verr.empty() && verr.find("not enabled") == std::string::npos) {
      return Fail(err, verr);
    }
  }

  std::string comps_json = "[";
  for (size_t i = 0; i < comps.size(); ++i) comps_json += (i ? "," : "") + LlmJsonStr(comps[i]);
  comps_json += "]";
  const std::string manifest =
      "{\"schema\":\"sherpa-embed-asr.settings/1\",\"version\":1,\"library_version\":" +
      LlmJsonStr(asr_version()) + ",\"created_unix\":" + std::to_string(now) +
      ",\"components\":" + comps_json + "}";
  entries.insert(entries.begin(), {"manifest.json", manifest});
  return WriteSettingsPack(path, entries, err);
}

bool ImportSettings(Engine* engine, const std::string& path, int32_t flags, std::string* err) {
  if (!engine || path.empty()) return Fail(err, "engine/path required");
  if (!engine->Ready()) return Fail(err, "engine not ready");
  if (flags == 0) flags = kSettingsAll;
  std::vector<SettingsEntry> entries;
  if (!ReadSettingsPack(path, &entries, err)) return false;
  std::string warn;

  if (flags & kSettingsDictionary) {
    if (const SettingsEntry* e = Find(entries, "dictionary.json")) {
      std::string derr;
      if (!engine->ReplaceDictionary(e->data, &derr)) return Fail(err, "dictionary: " + derr);
    }
  }
  if (flags & kSettingsHotwords) {
    if (const SettingsEntry* e = Find(entries, "hotwords.txt")) {
      if (engine->SetHotwords(e->data.c_str()) < 0) return Fail(err, engine->LastError());
    }
  }
  if (flags & kSettingsHomophone) {
    if (const SettingsEntry* e = Find(entries, "homophone_evidence.tsv")) {
      if (engine->AddHomophoneEvidence(e->data.c_str()) < 0) return Fail(err, engine->LastError());
    }
  }
  if (flags & kSettingsSpeakers) {
    if (const SettingsEntry* e = Find(entries, "speakers.json")) {
      if (!engine->ApplySpeakersJson(e->data, &warn)) {
        /* non-fatal: keep going */
        if (!warn.empty()) warn += "; ";
      }
    }
  }
  if (flags & kSettingsVoiceprints) {
    if (const SettingsEntry* e = Find(entries, "voiceprints.oed")) {
      std::string verr;
      if (!engine->ImportVoiceprintBytes(e->data, &verr)) return Fail(err, "voiceprints: " + verr);
    }
  }
  if (flags & kSettingsOptions) {
    if (const SettingsEntry* e = Find(entries, "options.json")) {
      std::string oerr;
      engine->NoteImportedOptions(e->data, &oerr);
      if (!oerr.empty()) {
        if (!warn.empty()) warn += "; ";
        warn += oerr;
      }
    }
  }
  if (!warn.empty()) engine->SetLastError(warn);
  return true;
}

}  // namespace sherpa_embed_asr
