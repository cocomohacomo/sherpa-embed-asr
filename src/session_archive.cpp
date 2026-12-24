/**
 * @file session_archive.cpp
 * @brief Saved sessions SEASES01 and the engine's storage paths (docs/STORAGE.md).
 *
 * A session archive holds what an unfinished transcription needs to go on
 * later or on another machine: the transcript, the session's speakers with
 * their voice features (diarizer state), the recorded audio (option
 * session_audio) and the text settings (options, dictionary, hotwords,
 * homophone choices). It is always sealed unless the host asks for plain
 * (ASR_STORE_PLAIN): with a passphrase it opens anywhere, else only for this
 * user on this machine. Import checks every entry before it changes the engine.
 */
#include <chrono>

#include "archive.hpp"
#include "error_code.hpp"
#include "file_io.hpp"
#include "engine_impl.hpp"
#include "settings_pack.hpp"
#include "sherpa_embed_asr/asr_c_api.h"
#include "sherpa_embed_asr/json_lite.hpp"
#include "text_format.hpp"
#include "user_dir.hpp"

namespace sherpa_embed_asr {
namespace {

constexpr uint64_t kMaxSession = 4ull << 30;
constexpr const char* kSchema = "sherpa-embed-asr.session/1";
/* the settings a session carries: not the speakers' names (in the speaker
 * state) and not the voiceprint store (its own file; never rolled back) */
constexpr int32_t kSessionSettings = kSettingsOptions | kSettingsDictionary | kSettingsHotwords | kSettingsHomophone;
constexpr int32_t kSessionAll = ASR_SESSION_TRANSCRIPT | ASR_SESSION_SPEAKERS | ASR_SESSION_AUDIO | ASR_SESSION_SETTINGS;

double NowUnix() {
  return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

}  // namespace

std::string Engine::UserDir() const { return sherpa_embed_asr::UserDir(impl_ ? impl_->opt.user_dir : std::string()); }

std::string Engine::UserPath(const std::string& path) const {
  return sherpa_embed_asr::UserPath(impl_ ? impl_->opt.user_dir : std::string(), path);
}

double Engine::SessionAudioSeconds() const { return impl_ ? impl_->session_audio.Seconds() : 0.0; }

bool Engine::SaveSessionAudio(const std::string& path) {
  if (!impl_ || path.empty()) {
    SetLastError("save_session_audio: path required", ASR_ERR_INVALID_ARGUMENT);
    return false;
  }
  if (impl_->session_audio.Empty()) {
    if (impl_->opt.session_audio) SetLastError("no session audio recorded yet", ASR_ERR_NOT_FOUND);
    else SetLastError("session_audio is off", ASR_ERR_UNSUPPORTED);
    return false;
  }
  std::string err;
  if (!impl_->session_audio.WriteWav(UserPath(path), &err)) {
    SetLastError(err);
    return false;
  }
  return true;
}

bool Engine::ExportSession(const std::string& path_in, int32_t flags, const std::string& passphrase) {
  if (!impl_ || !ready_) {
    SetLastError("export_session: engine not ready", ASR_ERR_NOT_READY);
    return false;
  }
  if (path_in.empty()) {
    SetLastError("export_session: path required", ASR_ERR_INVALID_ARGUMENT);
    return false;
  }
  const std::string path = UserPath(path_in);
  const bool plain = (flags & ASR_STORE_PLAIN) && passphrase.empty();
  flags &= kSessionAll;
  if (flags == 0) flags = kSessionAll;
  std::vector<ArchiveEntry> entries;
  WipeEntriesOnExit wipe{&entries}; /* plaintext wiped on every return */
  std::vector<std::string> comps;
  std::string err;
  double end = 0.0;
  size_t segments = 0;
  {
    auto lock = WorkLock(); /* the speakers and the transcript as one moment */
    segments = transcript_.size();
    end = session_end_;
    if (stream_open_) end = std::max(end, time_offset_ + static_cast<double>(impl_->Ch(0).ring.End()) / kSampleRate);
    if (flags & ASR_SESSION_TRANSCRIPT) {
      entries.push_back({"transcript.bin", transcript_.SaveBytes()});
      comps.push_back("transcript");
    }
    if ((flags & ASR_SESSION_SPEAKERS) && diarizer_) {
      entries.push_back({"speakers.bin", diarizer_->SaveState()});
      comps.push_back("speakers");
    }
  }
  const SessionAudio::SaveExtent audio_x = impl_->session_audio.Extent(); /* one snapshot: whether and how much */
  if ((flags & ASR_SESSION_AUDIO) && audio_x.samples > 0) {
    /* written straight into the archive buffer: no SaveBytes copy */
    const auto* audio = &impl_->session_audio;
    const SessionAudio::SaveExtent x = audio_x;
    ArchiveEntry e{"audio.pcm16", {}};
    e.stream_size = x.bytes;
    e.stream = [audio, x](std::string* out) { return audio->AppendSave(x, out); };
    entries.push_back(std::move(e));
    comps.push_back("audio");
  }
  if (flags & ASR_SESSION_SETTINGS) {
    std::vector<std::string> sc;
    if (!CollectSettings(this, kSessionSettings, &entries, &sc, &err)) {
      SetLastError(err);
      return false;
    }
    if (!sc.empty()) comps.push_back("settings");
  }
  const std::string manifest = "{\"schema\":" + JsonQuote(kSchema) + ",\"library_version\":" + JsonQuote(asr_version()) +
                               ",\"created_unix\":" + FormatFixed(NowUnix(), 3) +
                               ",\"session_end_sec\":" + FormatFixed(end, 3) +
                               ",\"audio_sec\":" + FormatFixed(static_cast<double>(audio_x.samples) / kSampleRate, 3) +
                               ",\"segments\":" + std::to_string(segments) +
                               ",\"speaker_model\":" + JsonQuote(diarizer_ ? diarizer_->ModelTag() : std::string()) +
                               ",\"components\":" + JsonStringArray(comps) + "}";
  entries.insert(entries.begin(), {"manifest.json", manifest});
  const SealKey key = ArchiveKey(UserDir(), passphrase, "saved session");
  if (!WriteArchive(path, kSessionMagic, &entries, plain ? nullptr : &key, &err, kMaxSession)) {
    SetLastError(err);
    return false;
  }
  for (auto& e : entries) WipeString(&e.data);
  SetLastError({});
  return true;
}

bool Engine::ImportSession(const std::string& path_in, int32_t flags, const std::string& passphrase) {
  auto fail = [this](const std::string& m, int32_t code = 0) {
    if (code) SetLastError(m, code);
    else SetLastError(m); /* the code the failing layer noted */
    return false;
  };
  if (!impl_ || !ready_) return fail("import_session: engine not ready", ASR_ERR_NOT_READY);
  if (path_in.empty()) return fail("import_session: path required", ASR_ERR_INVALID_ARGUMENT);
  if (stream_open_) return fail("import_session: a stream is open; flush or reset first", ASR_ERR_BUSY);
  flags &= kSessionAll;
  if (flags == 0) flags = kSessionAll;
  std::vector<ArchiveEntry> entries;
  WipeEntriesOnExit wipe{&entries}; /* plaintext wiped on every return */
  std::string err;
  if (!ReadArchive(UserPath(path_in), kSessionMagic, ArchiveKey(UserDir(), passphrase, "saved session"), kMaxSession,
                   &entries, nullptr, &err))
    return fail(err);

  /* ---- check everything first ---- */
  const ArchiveEntry* man = FindEntry(entries, "manifest.json");
  json::JsonValue root;
  if (!man || !json::JsonReader(man->data).Parse(&root, &err) || root.kind != json::JsonValue::kObject)
    return fail("saved session: no manifest", ASR_ERR_FORMAT);
  const json::JsonValue* schema = root.Get("schema");
  if (!schema || schema->str != kSchema) return fail("saved session: unsupported schema", ASR_ERR_FORMAT);
  const json::JsonValue* end_value = root.Get("session_end_sec");
  double end = 0.0;
  if (!end_value || end_value->kind != json::JsonValue::kNumber ||
      !ParseWholeDouble(end_value->str, &end) || !(end >= 0.0) || end > 1e9)
    return fail("saved session: bad session_end_sec", ASR_ERR_FORMAT);

  const ArchiveEntry* tr = (flags & ASR_SESSION_TRANSCRIPT) ? FindEntry(entries, "transcript.bin") : nullptr;
  const ArchiveEntry* spk = (flags & ASR_SESSION_SPEAKERS) ? FindEntry(entries, "speakers.bin") : nullptr;
  const ArchiveEntry* au = (flags & ASR_SESSION_AUDIO) ? FindEntry(entries, "audio.pcm16") : nullptr;
  std::string warn;
  if (tr) {
    TranscriptNative probe;
    if (!probe.LoadBytes(tr->data, &err)) return fail(err, ASR_ERR_FORMAT);
  }
  if (au) {
    SessionAudio probe(kSampleRate);
    if (!probe.LoadBytes(au->data, &err)) return fail(err, ASR_ERR_FORMAT);
  }
  if (spk && !diarizer_) {
    warn = "speakers: diarization is off in this engine; not restored";
    spk = nullptr;
  }
  int32_t settings = kSessionSettings;
  if (!TextStagesOn()) { /* homophone choices need the text stages: the rest still comes */
    settings &= ~kSettingsHomophone;
    if ((flags & ASR_SESSION_SETTINGS) && FindEntry(entries, "homophone_evidence.tsv"))
      warn += std::string(warn.empty() ? "" : "; ") + "homophone: the text stages are off; not restored";
  }
  if ((flags & ASR_SESSION_SETTINGS) && !ApplySettings(this, entries, settings, false, &warn, &err)) return fail(err);

  /* ---- apply ---- */
  Drain();
  auto lock = WorkLock();
  if (spk && !diarizer_->LoadState(spk->data, &err)) return fail(err, ASR_ERR_FORMAT); /* changes nothing on failure */
  impl_->relabel_told.clear(); /* the loaded pieces have not been sent */
  if (!spk && diarizer_ && tr) diarizer_->Reset(); /* the transcript's speakers are not these */
  if (tr) {
    transcript_.LoadBytes(tr->data, &err);
    if (correction_) correction_->ClearSession();
  }
  if (au) impl_->session_audio.LoadBytes(au->data, &err);
  else if (tr) impl_->session_audio.Clear();
  impl_->channel_speakers.Clear();
  impl_->merger.Clear();
  {
    std::lock_guard<std::mutex> lk(llm_mu_);
    llm_refs_.clear();
  }
  /* the time axis: the next stream starts where the saved session ended */
  session_end_ = end;
  time_offset_ = end;
  session_epoch_unix_ = NowUnix() - end;
  restart_axis_ = false;
  if ((flags & ASR_SESSION_SETTINGS) && !ApplySettings(this, entries, settings, true, &warn, &err)) return fail(err);
  for (auto& e : entries) WipeString(&e.data);
  PublishStats();
  SetLastError(warn, ASR_OK); /* imported: what is left are warnings */
  return true;
}

}  // namespace sherpa_embed_asr
