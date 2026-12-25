/**
 * @file settings_apply.cpp
 * @brief All-or-nothing application of a settings pack (settings_apply.hpp).
 */
#include "settings_apply.hpp"

#include "error_code.hpp"
#include "file_io.hpp"
#include "settings_pack.hpp"
#include "sherpa_embed_asr/asr_c_api.h"
#include "sherpa_embed_asr/json_lite.hpp"

namespace sherpa_embed_asr {

namespace {

bool Fail(std::string* err, const std::string& m, int32_t code = ASR_ERR_FAILED) {
  if (err) *err = m;
  NoteErrorCode(code);
  return false;
}

void AddWarn(std::string* warn, const std::string& m) {
  if (!warn || m.empty()) return;
  if (!warn->empty()) *warn += "; ";
  *warn += m;
}

bool JsonKind(const std::string& text, json::JsonValue::Kind kind, const char* what, std::string* err) {
  json::JsonValue root;
  std::string jerr;
  if (!json::JsonReader(text).Parse(&root, &jerr) || root.kind != kind) {
    if (err) *err = jerr.empty() ? std::string("not a JSON ") + what : jerr;
    return false;
  }
  return true;
}

/* what was replaced, put back in reverse order when a later step fails */
struct Undo {
  SettingsTarget* t = nullptr;
  bool dict = false, hot = false, homo = false, spk = false, vp = false;
  std::string old_dict, old_hot, old_homo, old_spk, old_vp;
  ~Undo() { WipeString(&old_vp); } /* voiceprints are biometric */
  /* the components that could not be put back ("" = all were) */
  std::string Run() {
    std::string bad, ignore;
    auto put = [&](bool done, bool ok, const char* name) {
      if (done && !ok) bad += (bad.empty() ? "" : ", ") + std::string(name);
    };
    put(vp, !vp || t->SetVoiceprints(old_vp, &ignore), "voiceprints");
    put(spk, !spk || t->SetSpeakers(old_spk, &ignore), "speakers");
    put(homo, !homo || t->SetHomophone(old_homo, &ignore), "homophone");
    put(hot, !hot || t->SetHotwords(old_hot, &ignore), "hotwords");
    put(dict, !dict || t->SetDictionary(old_dict, &ignore), "dictionary");
    return bad;
  }
};

}  // namespace

int32_t VoiceprintCode(const std::string& why) {
  return why.find("not enabled") != std::string::npos || why.find("no voiceprint store") != std::string::npos ||
                 why.find("another speaker model") != std::string::npos
             ? ASR_ERR_UNSUPPORTED
             : ASR_ERR_FORMAT;
}

bool ApplySettingsTo(SettingsTarget* t, const std::vector<ArchiveEntry>& entries, int32_t flags, bool apply,
                     std::string* warn, std::string* err) {
  if (!t) return Fail(err, "settings: no target", ASR_ERR_INVALID_ARGUMENT);
  const ArchiveEntry* dict = (flags & kSettingsDictionary) ? FindEntry(entries, "dictionary.json") : nullptr;
  const ArchiveEntry* hot = (flags & kSettingsHotwords) ? FindEntry(entries, "hotwords.txt") : nullptr;
  const ArchiveEntry* homo = (flags & kSettingsHomophone) ? FindEntry(entries, "homophone_evidence.tsv") : nullptr;
  const ArchiveEntry* spk = (flags & kSettingsSpeakers) ? FindEntry(entries, "speakers.json") : nullptr;
  const ArchiveEntry* vp = (flags & kSettingsVoiceprints) ? FindEntry(entries, "voiceprints.oed") : nullptr;
  const ArchiveEntry* opt = (flags & kSettingsOptions) ? FindEntry(entries, "options.json") : nullptr;

  /* 1. check everything requested */
  std::string e;
  if (dict && !t->ProbeDictionary(dict->data, &e)) return Fail(err, "dictionary: " + e, ASR_ERR_FORMAT);
  if (homo && !t->TextStagesOn()) return Fail(err, "homophone: the text stages are off", ASR_ERR_UNSUPPORTED);
  if (vp && !t->ProbeVoiceprints(vp->data, &e)) return Fail(err, "voiceprints: " + e, VoiceprintCode(e));
  if (spk && !JsonKind(spk->data, json::JsonValue::kArray, "array", &e))
    return Fail(err, "speakers.json: " + e, ASR_ERR_FORMAT);
  if (opt && !JsonKind(opt->data, json::JsonValue::kObject, "object", &e))
    return Fail(err, "options.json: " + e, ASR_ERR_FORMAT);
  if (!apply) return true;

  /* 2. keep what will be replaced; a component that cannot be read back
   * (so could not be put back) stops the import before any change */
  Undo undo;
  undo.t = t;
  if (dict) undo.old_dict = t->Dictionary();
  if (hot) undo.old_hot = t->Hotwords();
  if (homo) undo.old_homo = t->Homophone();
  if (spk) undo.old_spk = t->Speakers();
  if (vp && !t->Voiceprints(&undo.old_vp, &e))
    return Fail(err, "voiceprints: the current store cannot be read, so not replaced: " + e, VoiceprintCode(e));

  /* 3. change; on a failure put back what was changed */
  auto failed = [&](const std::string& m) {
    const std::string bad = undo.Run();
    Fail(err, bad.empty() ? m : m + "; could not put back: " + bad);
    return false;
  };
  if (dict) {
    if (!t->SetDictionary(dict->data, &e)) return failed("dictionary: " + e);
    undo.dict = true;
  }
  if (hot) {
    if (!t->SetHotwords(hot->data, &e)) return failed(e.empty() ? "hotwords" : e);
    undo.hot = true;
  }
  if (homo) {
    if (!t->SetHomophone(homo->data, &e)) return failed(e.empty() ? "homophone" : e);
    undo.homo = true;
  }
  if (spk) {
    std::string sw;
    if (!t->SetSpeakers(spk->data, &sw)) return failed(sw.empty() ? "speakers.json" : sw);
    undo.spk = true;
    AddWarn(warn, sw);
  }
  if (vp) {
    if (!t->SetVoiceprints(vp->data, &e)) return failed("voiceprints: " + e);
    undo.vp = true;
  }
  if (opt) {
    std::string ow;
    if (!t->SetOptions(opt->data, &ow)) return failed(ow.empty() ? "options.json" : ow);
    AddWarn(warn, ow);
  }
  return true;
}

}  // namespace sherpa_embed_asr
