/**
 * @file settings_pack.cpp
 * @brief SEASET01 snapshot of a live engine (docs/SETTINGS_PACK.md).
 *
 * Import validates every requested entry before it changes the engine, so a
 * bad dictionary or a voiceprint the engine cannot hold does not leave the
 * other components half-applied. The file is the archive of archive.hpp:
 * sealed when it holds voiceprints or a passphrase is given (docs/STORAGE.md).
 */
#include "settings_pack.hpp"

#include <chrono>

#include "sherpa_embed_asr/asr_c_api.h"
#include "sherpa_embed_asr/engine.hpp"
#include "sherpa_embed_asr/json_lite.hpp"
#include "sherpa_embed_asr/textpost.hpp"
#include "llm_context.hpp"
#include "text_format.hpp"
#include "error_code.hpp"
#include "file_io.hpp"
#include "oed/store.hpp"

namespace sherpa_embed_asr {
namespace {

constexpr uint64_t kMaxPack = 512ull << 20; /* text + at most one voiceprint store (oed caps it at 256 MB) */

bool Fail(std::string* err, const std::string& m, int32_t code = ASR_ERR_FAILED) {
  if (err) *err = m;
  NoteErrorCode(code);
  return false;
}

/* a voiceprint call's failure: off in this engine, or the bytes */
int32_t VoiceprintCode(const std::string& why) {
  return why.find("not enabled") != std::string::npos || why.find("no voiceprint store") != std::string::npos
             ? ASR_ERR_UNSUPPORTED
             : ASR_ERR_FORMAT;
}

void AddWarn(std::string* warn, const std::string& m) {
  if (!warn || m.empty()) return;
  if (!warn->empty()) *warn += "; ";
  *warn += m;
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
    o += JsonQuote(kv.first) + ":" + JsonQuote(kv.second);
  }
  return o + "}";
}

bool JsonArray(const std::string& text, std::string* err) {
  using json::JsonReader;
  using json::JsonValue;
  JsonValue root;
  std::string jerr;
  if (!JsonReader(text).Parse(&root, &jerr) || root.kind != JsonValue::kArray) {
    if (err) *err = jerr.empty() ? "not a JSON array" : jerr;
    return false;
  }
  return true;
}

bool JsonObject(const std::string& text, std::string* err) {
  using json::JsonReader;
  using json::JsonValue;
  JsonValue root;
  std::string jerr;
  if (!JsonReader(text).Parse(&root, &jerr) || root.kind != JsonValue::kObject) {
    if (err) *err = jerr.empty() ? "not a JSON object" : jerr;
    return false;
  }
  return true;
}

}  // namespace

std::string JsonStringArray(const std::vector<std::string>& items) {
  std::string o = "[";
  for (size_t i = 0; i < items.size(); ++i) o += (i ? "," : "") + JsonQuote(items[i]);
  return o + "]";
}

bool CollectSettings(Engine* engine, int32_t flags, std::vector<ArchiveEntry>* entries,
                     std::vector<std::string>* comps, std::string* err) {
  if (flags & kSettingsOptions) {
    entries->push_back({"options.json", OptionsJson(engine->OptionsDump())});
    comps->push_back("options");
  }
  if ((flags & kSettingsDictionary) && engine->DictionaryJson().size() > 2) {
    entries->push_back({"dictionary.json", engine->DictionaryJson()});
    comps->push_back("dictionary");
  }
  if (flags & kSettingsHotwords) {
    const std::string hw = engine->HotwordsText();
    if (!hw.empty()) {
      entries->push_back({"hotwords.txt", hw});
      comps->push_back("hotwords");
    }
  }
  if (flags & kSettingsHomophone) {
    const std::string ev = engine->HomophoneEvidence();
    if (!ev.empty()) {
      entries->push_back({"homophone_evidence.tsv", ev});
      comps->push_back("homophone");
    }
  }
  if (flags & kSettingsSpeakers) {
    const std::string sp = engine->SpeakersJson();
    if (sp.size() > 2) {
      entries->push_back({"speakers.json", sp});
      comps->push_back("speakers");
    }
  }
  if (flags & kSettingsVoiceprints) {
    std::string verr;
    const std::string bytes = engine->ExportVoiceprintBytes(&verr);
    if (!bytes.empty()) {
      entries->push_back({"voiceprints.oed", bytes});
      comps->push_back("voiceprints");
    } else if (!verr.empty() && verr.find("not enabled") == std::string::npos &&
               verr.find("no voiceprint store") == std::string::npos) {
      return Fail(err, verr, VoiceprintCode(verr));
    }
  }

  return true;
}

bool ApplySettings(Engine* engine, const std::vector<ArchiveEntry>& entries, int32_t flags, bool apply,
                   std::string* warn, std::string* err) {
  const ArchiveEntry* dict = (flags & kSettingsDictionary) ? FindEntry(entries, "dictionary.json") : nullptr;
  const ArchiveEntry* hot = (flags & kSettingsHotwords) ? FindEntry(entries, "hotwords.txt") : nullptr;
  const ArchiveEntry* homo = (flags & kSettingsHomophone) ? FindEntry(entries, "homophone_evidence.tsv") : nullptr;
  const ArchiveEntry* spk = (flags & kSettingsSpeakers) ? FindEntry(entries, "speakers.json") : nullptr;
  const ArchiveEntry* vp = (flags & kSettingsVoiceprints) ? FindEntry(entries, "voiceprints.oed") : nullptr;
  const ArchiveEntry* opt = (flags & kSettingsOptions) ? FindEntry(entries, "options.json") : nullptr;

  if (dict) {
    TermDictionaryNative tmp;
    std::string derr;
    if (!tmp.LoadFromString(dict->data, &derr, "json")) return Fail(err, "dictionary: " + derr, ASR_ERR_FORMAT);
  }
  if (homo && !engine->TextStagesOn()) return Fail(err, "homophone: the text stages are off", ASR_ERR_UNSUPPORTED);
  if (vp) {
    std::string verr;
    if (!engine->ProbeVoiceprintBytes(vp->data, &verr)) return Fail(err, "voiceprints: " + verr, VoiceprintCode(verr));
  }
  if (spk) {
    std::string serr;
    if (!JsonArray(spk->data, &serr)) return Fail(err, "speakers.json: " + serr, ASR_ERR_FORMAT);
  }
  if (opt) {
    std::string oerr;
    if (!JsonObject(opt->data, &oerr)) return Fail(err, "options.json: " + oerr, ASR_ERR_FORMAT);
  }

  if (!apply) return true;

  /* All or nothing: everything replaced is kept first and put back when a
   * later step fails, voiceprints included (a disk save that fails rolls the
   * store back itself; a failure after it puts the previous store back). */
  struct Undo {
    Engine* e = nullptr;
    bool dict = false, hot = false, homo = false, spk = false, vp = false;
    std::string old_dict, old_hot, old_homo, old_spk, old_vp;
    ~Undo() { WipeString(&old_vp); } /* voiceprints are biometric */
    void Run() {
      const int32_t code = detail::ThreadErrorCode(); /* the failure's code, not the restore's */
      std::string ignore;
      if (vp) e->ImportVoiceprintBytes(old_vp, &ignore);
      if (spk) e->ApplySpeakersJson(old_spk, &ignore);
      if (homo) e->ReplaceHomophoneEvidence(old_homo.c_str());
      if (hot) e->SetHotwords(old_hot.c_str());
      if (dict) e->ReplaceDictionary(old_dict, &ignore);
      NoteErrorCode(code);
    }
  } undo;
  undo.e = engine;
  auto failed = [&](const std::string& m) {
    Fail(err, m);
    undo.Run();
    return false;
  };
  if (dict) {
    undo.old_dict = engine->DictionaryJson();
    std::string derr;
    if (!engine->ReplaceDictionary(dict->data, &derr)) return failed("dictionary: " + derr);
    undo.dict = true;
  }
  if (hot) {
    undo.old_hot = engine->HotwordsText();
    if (engine->SetHotwords(hot->data.c_str()) < 0) return failed(engine->LastError());
    undo.hot = true;
  }
  if (homo) {
    undo.old_homo = engine->HomophoneEvidence();
    if (engine->ReplaceHomophoneEvidence(homo->data.c_str()) < 0) return failed(engine->LastError());
    undo.homo = true;
  }
  if (spk) {
    undo.old_spk = engine->SpeakersJson();
    std::string sw;
    if (!engine->ApplySpeakersJson(spk->data, &sw)) return failed(sw.empty() ? "speakers.json" : sw);
    undo.spk = true;
    AddWarn(warn, sw);
  }
  if (vp) {
    std::string verr;
    undo.old_vp = engine->ExportVoiceprintBytes(&verr);
    if (undo.old_vp.empty()) undo.old_vp = oed::Store().SaveBytes(); /* nothing enrolled: back to empty */
    if (!engine->ImportVoiceprintBytes(vp->data, &verr)) return failed("voiceprints: " + verr);
    undo.vp = true;
  }
  if (opt) {
    std::string oerr;
    if (!engine->NoteImportedOptions(opt->data, &oerr)) return failed(oerr.empty() ? "options.json" : oerr);
    AddWarn(warn, oerr);
  }
  return true;
}

bool ExportSettings(Engine* engine, const std::string& path, int32_t flags, const std::string& passphrase,
                    std::string* err) {
  if (!engine || path.empty()) return Fail(err, "engine/path required", ASR_ERR_INVALID_ARGUMENT);
  if (!engine->Ready()) return Fail(err, "engine not ready", ASR_ERR_NOT_READY);
  const int32_t store = flags & (kStorePlain | kStoreSeal);
  flags &= kSettingsAll;
  if (flags == 0) flags = kSettingsAll;
  std::vector<ArchiveEntry> entries;
  std::vector<std::string> comps;
  if (!CollectSettings(engine, flags, &entries, &comps, err)) return false;
  const auto now = std::chrono::duration_cast<std::chrono::seconds>(
                       std::chrono::system_clock::now().time_since_epoch())
                       .count();
  const std::string manifest =
      "{\"schema\":\"sherpa-embed-asr.settings/1\",\"version\":1,\"library_version\":" +
      JsonQuote(asr_version()) + ",\"created_unix\":" + std::to_string(now) +
      ",\"components\":" + JsonStringArray(comps) + "}";
  entries.insert(entries.begin(), {"manifest.json", manifest});
  /* voiceprints are biometric: sealed unless the host asks for plain */
  const bool has_vp = FindEntry(entries, "voiceprints.oed") != nullptr;
  const bool seal = !passphrase.empty() || (store & kStoreSeal) || (has_vp && !(store & kStorePlain));
  if (!seal) return WriteArchive(path, kSettingsMagic, &entries, nullptr, err);
  const SealKey key = ArchiveKey(engine->UserDir(), passphrase, "settings pack");
  return WriteArchive(path, kSettingsMagic, &entries, &key, err);
}

bool ImportSettings(Engine* engine, const std::string& path, int32_t flags, const std::string& passphrase,
                    std::string* err) {
  if (!engine || path.empty()) return Fail(err, "engine/path required", ASR_ERR_INVALID_ARGUMENT);
  if (!engine->Ready()) return Fail(err, "engine not ready", ASR_ERR_NOT_READY);
  flags &= kSettingsAll;
  if (flags == 0) flags = kSettingsAll;
  std::vector<ArchiveEntry> entries;
  if (!ReadArchive(path, kSettingsMagic, ArchiveKey(engine->UserDir(), passphrase, "settings pack"), kMaxPack, &entries,
                   nullptr, err))
    return false;
  std::string warn;
  if (!ApplySettings(engine, entries, flags, false, &warn, err)) return false;
  if (!ApplySettings(engine, entries, flags, true, &warn, err)) return false;
  engine->SetLastError(warn, ASR_OK); /* imported: what is left are warnings */
  return true;
}

}  // namespace sherpa_embed_asr
