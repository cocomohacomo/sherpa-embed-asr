/**
 * @file voiceprint_db_api.cpp
 * @brief C ABI of the voiceprint store alone (asr_voiceprint_db_*,
 *        docs/VOICEPRINT_DB.md): list, enroll, delete, rename one person at a
 *        time without an engine. Each change is written at once (encrypted)
 *        and another holder's change is read back before it.
 */
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "audio_decode.hpp"
#include "engine_options.hpp"
#include "error_code.hpp"
#include "linear_resampler.hpp"
#include "sherpa_embed_asr/asr_c_api.h"
#include "sherpa_embed_asr/diarization.hpp"
#include "sherpa_embed_asr/install_root.hpp"
#include "speaker_model_id.hpp"
#include "user_dir.hpp"
#include "voiceprint_db.hpp"

using namespace sherpa_embed_asr;  // NOLINT

namespace {
constexpr int32_t kEmbedRate = 16000; /* the speaker models' rate (as the engine) */
constexpr const char* kDefaultStore = "voiceprints.oed";
}  // namespace

struct AsrVoiceprintDb {
  std::mutex mu;
  VoiceprintDb db;
  DiarizationOptions dia; /* the embedding model, for enroll */
  std::unique_ptr<OnlineSpeakerClusterer> embedder;
  bool embed_tried = false;
  std::string embed_error;
  std::string model_id; /* the loaded model: only its voiceprints are added to */
  std::string note; /* why the last call failed (or the open warning) */
};

namespace {

int Out(const std::string& text, char* out, int32_t out_len) {
  if (out && out_len > 0) {
    size_t n = std::min(text.size(), static_cast<size_t>(out_len - 1));
    if (n < text.size())
      while (n > 0 && (static_cast<unsigned char>(text[n]) & 0xC0) == 0x80) --n;
    std::memcpy(out, text.data(), n);
    out[n] = '\0';
  }
  return static_cast<int>(std::min<size_t>(text.size(), static_cast<size_t>(INT32_MAX)));
}

int Fail(AsrVoiceprintDb* d, const std::string& why, int32_t code) {
  d->note = why;
  return code;
}

/* the code a failed write noted (crypto, IO), or one from the text */
int32_t CodeFor(const std::string& why) {
  if (why.find("could not be opened") != std::string::npos || why.find("another speaker model") != std::string::npos) {
    ClearErrorCode();
    return ASR_ERR_ACCESS_DENIED;
  }
  if (why.rfind("busy:", 0) == 0) { /* another program held the store's lock past the wait */
    ClearErrorCode();
    return ASR_ERR_BUSY;
  }
  return TakeErrorCode();
}

/* run body under the handle's lock; an exception never crosses the ABI */
template <class F>
int Run(AsrVoiceprintDb* d, F&& body) noexcept {
  if (!d) return ASR_ERR_INVALID_ARGUMENT;
  ClearErrorCode();
  try {
    std::lock_guard<std::mutex> lock(d->mu);
    d->note.clear();
    return body();
  } catch (const std::exception& exc) {
    d->note = exc.what();
    return ASR_ERR_INTERNAL;
  } catch (...) {
    d->note = "unexpected error";
    return ASR_ERR_INTERNAL;
  }
}

bool Embedder(AsrVoiceprintDb* d) {
  if (!d->embed_tried) {
    d->embed_tried = true;
    auto e = std::make_unique<OnlineSpeakerClusterer>(d->dia);
    std::string warn;
    e->LoadModels(&warn);
    if (e->EmbeddingLoaded()) {
      d->model_id = e->EmbeddingModelId();
      d->embedder = std::move(e);
    } else d->embed_error = "speaker embedding model not loaded: " + (warn.empty() ? d->dia.embedding_model : warn);
  }
  return d->embedder != nullptr;
}

/* one person's change: under the store's file lock, read another holder's
 * change first, then write (VoiceprintDb::Commit) */
int Change(AsrVoiceprintDb* d, const std::function<bool(oed::Store&, std::string*)>& fn) {
  std::string err;
  if (!d->db.Commit(fn, &err, true)) return Fail(d, err.empty() ? "voiceprint store write failed" : err, CodeFor(err));
  return ASR_OK;
}

/* An enrollment is seconds to minutes of one voice; the bounds keep every
 * intermediate copy (resampled, windows) small on an 8 GB machine. */
constexpr int32_t kMinEnrollRate = 8000, kMaxEnrollRate = 192000;
constexpr int64_t kMaxEnrollSec = 30 * 60;

int Enroll(AsrVoiceprintDb* d, const float* samples, int64_t n, int32_t rate, const char* id, const char* name) {
  if (!samples || n <= 0 || !id || !*id) return Fail(d, "enroll requires pcm and speaker_id", ASR_ERR_INVALID_ARGUMENT);
  if (rate < kMinEnrollRate || rate > kMaxEnrollRate)
    return Fail(d, "enroll: sample rate must be 8000..192000 Hz", ASR_ERR_INVALID_ARGUMENT);
  if (n > static_cast<int64_t>(rate) * kMaxEnrollSec) /* before resampling: bounds every copy below */
    return Fail(d, "enroll: at most " + std::to_string(kMaxEnrollSec) + " s of audio per call", ASR_ERR_INVALID_ARGUMENT);
  if (!Embedder(d)) return Fail(d, d->embed_error, ASR_ERR_NOT_READY);
  std::vector<float> pcm = ResampleLinear(samples, n, rate, kEmbedRate);
  if (pcm.size() > static_cast<size_t>(INT32_MAX)) return Fail(d, "audio too long to enroll", ASR_ERR_INVALID_ARGUMENT);
  std::string err;
  const OnlineSpeakerClusterer* e = d->embedder.get();
  const std::vector<EnrollWindow> wins =
      EnrollWindows(pcm.data(), static_cast<int32_t>(pcm.size()), kEmbedRate,
                    [e](const float* p, int32_t k) { return e->Embed(p, k); }, &err);
  if (wins.empty()) return Fail(d, err, ASR_ERR_INVALID_ARGUMENT);
  const std::string sid = id, display = name ? name : "";
  const int rc = Change(d, [&](oed::Store& st, std::string* why) {
    if (!AdmitSpeakerModel(&st, d->model_id, why)) return false;
    for (const auto& w : wins)
      st.AddUserSample(sid, std::vector<double>(w.emb.begin(), w.emb.end()), w.seconds, "enroll", 1.0, "default",
                       display, "app-enroll");
    return true;
  });
  return rc == ASR_OK ? static_cast<int>(wins.size()) : rc;
}

}  // namespace

extern "C" {

ASR_API AsrVoiceprintDb* asr_voiceprint_db_open(const char* options) {
  try {
    EngineOptionsNative o;
    std::string unknown;
    ParseOptions(options, &o, &unknown);
    const std::string root = DiscoverInstallRoot(o.root);
    auto d = std::make_unique<AsrVoiceprintDb>();
    d->dia.sample_rate = kEmbedRate;
    d->dia.embedding_model = ResolveUnder(root, o.embedding_model);
    d->dia.embed_backend = o.dia.embed_backend;
    d->dia.trunk_model = ResolveUnder(root, o.dia.trunk_model);
    d->dia.head_model = ResolveUnder(root, o.dia.head_model);
    d->dia.embed_trunk_share = false;
    /* relative: under the user folder, as the engine's voiceprint_store */
    const std::string store = o.voiceprint_store.empty() ? std::string(kDefaultStore) : o.voiceprint_store;
    SecureStoreOptions so;
    so.encrypt = o.voiceprint_encrypt;
    so.key_file = UserPath(o.user_dir, o.voiceprint_key_file);
    VoiceprintOpenNote note;
    ClearErrorCode();
    d->db.Open(UserPath(o.user_dir, store), so, &note);
    ClearErrorCode();
    d->note = note.warning;
    return d.release();
  } catch (...) {
    return nullptr;
  }
}

ASR_API void asr_voiceprint_db_close(AsrVoiceprintDb* db) { delete db; }

ASR_API const char* asr_voiceprint_db_last_error(const AsrVoiceprintDb* db) {
  return db ? db->note.c_str() : "null handle";
}

/* Re-read the store when another holder changed it. A file that cannot be
 * read now, or a store this holder may not write, is reported: the profiles
 * in memory are never passed off as the current ones. */
static int RefreshOrFail(AsrVoiceprintDb* db, bool fail_locked = false) {
  std::string err;
  db->db.Refresh(&err);
  if (db->db.Locked()) /* a store this holder cannot open: status says so; reads show nothing of it */
    return fail_locked ? Fail(db, db->db.WriteRefusal(), ASR_ERR_ACCESS_DENIED) : ASR_OK;
  if (!err.empty()) return Fail(db, err, ASR_ERR_IO); /* unreadable now: no stale profiles */
  return ASR_OK;
}

ASR_API int asr_voiceprint_db_status(AsrVoiceprintDb* db) {
  return Run(db, [&]() -> int {
    return RefreshOrFail(db, true);
  });
}

ASR_API int asr_voiceprint_db_path(const AsrVoiceprintDb* db, char* out, int32_t out_len) {
  if (!db) return ASR_ERR_INVALID_ARGUMENT;
  return Out(db->db.Path(), out, out_len);
}

ASR_API int asr_voiceprint_db_reload(AsrVoiceprintDb* db) {
  return Run(db, [&]() -> int {
    return RefreshOrFail(db, true);
  });
}

ASR_API int asr_voiceprint_db_list(AsrVoiceprintDb* db, char* out, int32_t out_len) {
  return Run(db, [&]() -> int {
    if (const int rc = RefreshOrFail(db); rc != ASR_OK) return rc;
    return Out(db->db.ProfilesJson(), out, out_len);
  });
}

ASR_API int asr_voiceprint_db_get(AsrVoiceprintDb* db, const char* speaker_id, char* out, int32_t out_len) {
  return Run(db, [&]() -> int {
    if (!speaker_id || !*speaker_id) return Fail(db, "speaker_id required", ASR_ERR_INVALID_ARGUMENT);
    if (const int rc = RefreshOrFail(db); rc != ASR_OK) return rc;
    const std::string js = db->db.ProfileJson(speaker_id);
    if (js.empty()) return Fail(db, std::string("no enrolled speaker ") + speaker_id, ASR_ERR_NOT_FOUND);
    return Out(js, out, out_len);
  });
}

ASR_API int asr_voiceprint_db_enroll(AsrVoiceprintDb* db, const float* samples, int64_t num_samples,
                                     int32_t sample_rate, const char* speaker_id, const char* display_name) {
  return Run(db, [&]() -> int { return Enroll(db, samples, num_samples, sample_rate, speaker_id, display_name); });
}

ASR_API int asr_voiceprint_db_enroll_file(AsrVoiceprintDb* db, const char* path, const char* speaker_id,
                                          const char* display_name) {
  return Run(db, [&]() -> int {
    if (!path || !*path) return Fail(db, "path required", ASR_ERR_INVALID_ARGUMENT);
    /* read block by block: a file over the limit is refused from its stated
     * length, or as soon as the read passes it, never decoded whole first */
    AudioFileReader r;
    std::string err;
    if (!r.Open(path, &err)) return Fail(db, err, TakeErrorCode());
    const int32_t ch = std::max(1, r.channels());
    const int64_t limit = static_cast<int64_t>(r.sample_rate()) * kMaxEnrollSec;
    const std::string too_long = "enroll: at most " + std::to_string(kMaxEnrollSec) + " s of audio per file";
    if (r.frames() > limit) return Fail(db, too_long, ASR_ERR_INVALID_ARGUMENT);
    if (r.sample_rate() < kMinEnrollRate || r.sample_rate() > kMaxEnrollRate)
      return Fail(db, "enroll: sample rate must be 8000..192000 Hz", ASR_ERR_INVALID_ARGUMENT);
    /* mixed to mono and taken to 16 kHz while read: at most 30 min x 16 kHz
     * is held (~115 MB) whatever the file's rate (the same samples as
     * resampling the whole file) */
    std::vector<float> mono;
    StreamLinearResampler rs(r.sample_rate(), kEmbedRate);
    std::vector<float> buf(static_cast<size_t>(8192) * static_cast<size_t>(ch)), mix(8192);
    int64_t read = 0;
    for (;;) {
      const int64_t n = r.Read(buf.data(), 8192, &err);
      if (n < 0) return Fail(db, err, TakeErrorCode());
      if (n == 0) break;
      read += n;
      if (read > limit) return Fail(db, too_long, ASR_ERR_INVALID_ARGUMENT);
      for (int64_t i = 0; i < n; ++i) {
        double acc = 0.0;
        for (int32_t c = 0; c < ch; ++c) acc += buf[static_cast<size_t>(i * ch + c)];
        mix[static_cast<size_t>(i)] = static_cast<float>(acc / ch);
      }
      rs.Push(mix.data(), n, &mono);
    }
    rs.Finish(&mono, 0);
    const int64_t frames = static_cast<int64_t>(mono.size());
    return Enroll(db, mono.data(), frames, kEmbedRate, speaker_id, display_name);
  });
}

ASR_API int asr_voiceprint_db_delete(AsrVoiceprintDb* db, const char* speaker_id) {
  return Run(db, [&]() -> int {
    if (!speaker_id || !*speaker_id) return Fail(db, "speaker_id required", ASR_ERR_INVALID_ARGUMENT);
    const std::string id = speaker_id;
    if (const int rc = RefreshOrFail(db); rc != ASR_OK) return rc;
    if (!db->db.Store().Find(id)) return Fail(db, "no enrolled speaker " + id, ASR_ERR_NOT_FOUND);
    return Change(db, [&](oed::Store& st, std::string*) { return st.Delete(id); });
  });
}

ASR_API int asr_voiceprint_db_remove_sample(AsrVoiceprintDb* db, const char* speaker_id, const char* sample_id) {
  return Run(db, [&]() -> int {
    if (!speaker_id || !*speaker_id || !sample_id || !*sample_id)
      return Fail(db, "speaker_id and sample_id required", ASR_ERR_INVALID_ARGUMENT);
    const std::string id = speaker_id, sid = sample_id;
    if (const int rc = RefreshOrFail(db); rc != ASR_OK) return rc;
    const oed::Profile* p = db->db.Store().Find(id);
    if (!p) return Fail(db, "no enrolled speaker " + id, ASR_ERR_NOT_FOUND);
    bool have = false;
    for (const auto& s : p->samples) have = have || s.id == sid;
    if (!have) return Fail(db, "no sample " + sid + " of " + id, ASR_ERR_NOT_FOUND);
    return Change(db, [&](oed::Store& st, std::string*) {
      st.RemoveSample(id, sid); /* the last sample takes the person with it */
      return true;
    });
  });
}

ASR_API int asr_voiceprint_db_rename(AsrVoiceprintDb* db, const char* speaker_id, const char* display_name) {
  return Run(db, [&]() -> int {
    if (!speaker_id || !*speaker_id || !display_name || !*display_name)
      return Fail(db, "speaker_id and display_name required", ASR_ERR_INVALID_ARGUMENT);
    const std::string id = speaker_id, name = display_name;
    if (const int rc = RefreshOrFail(db); rc != ASR_OK) return rc;
    if (!db->db.Store().Find(id)) return Fail(db, "no enrolled speaker " + id, ASR_ERR_NOT_FOUND);
    return Change(db, [&](oed::Store& st, std::string*) { return st.Rename(id, name); });
  });
}

ASR_API int asr_voiceprint_db_set_active(AsrVoiceprintDb* db, const char* speaker_id, int32_t active) {
  return Run(db, [&]() -> int {
    if (!speaker_id || !*speaker_id) return Fail(db, "speaker_id required", ASR_ERR_INVALID_ARGUMENT);
    const std::string id = speaker_id;
    if (const int rc = RefreshOrFail(db); rc != ASR_OK) return rc;
    if (!db->db.Store().Find(id)) return Fail(db, "no enrolled speaker " + id, ASR_ERR_NOT_FOUND);
    return Change(db, [&](oed::Store& st, std::string*) { return st.SetActive(id, active != 0); });
  });
}

}  // extern "C"
