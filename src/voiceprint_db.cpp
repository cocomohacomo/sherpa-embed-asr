/**
 * @file voiceprint_db.cpp
 * @brief The voiceprint store on disk (voiceprint_db.hpp).
 */
#include "voiceprint_db.hpp"
#include "speaker_model_id.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include "file_io.hpp"
#include "text_format.hpp"

namespace sherpa_embed_asr {
namespace {

constexpr uint64_t kMaxStoreBytes = 512ull << 20; /* far above any real store */

std::string Num(double x) { return FormatGeneral(x, 6); }

const char* StateName(oed::SampleState s) {
  switch (s) {
    case oed::SampleState::kActive: return "active";
    case oed::SampleState::kPending: return "pending";
    case oed::SampleState::kExcluded: return "excluded";
    case oed::SampleState::kNegative: return "negative";
  }
  return "active";
}

void ActiveTotals(const oed::Profile& p, int* samples, double* seconds) {
  *samples = 0;
  *seconds = 0.0;
  for (const auto& s : p.samples) {
    if (s.state != oed::SampleState::kActive) continue;
    ++*samples;
    *seconds += static_cast<double>(s.duration) * static_cast<double>(s.weight);
  }
}

std::string Summary(const oed::Profile& p) {
  int samples = 0;
  double sec = 0.0;
  ActiveTotals(p, &samples, &sec);
  return "\"id\":" + JsonQuote(p.id) + ",\"name\":" + JsonQuote(p.name) + ",\"samples\":" + std::to_string(samples) +
         ",\"seconds\":" + Num(sec) + ",\"status\":\"" + (p.active ? "active" : "inactive") + "\"";
}

}  // namespace

VoiceprintDb::VoiceprintDb(std::string model_key, std::string model_id)
    : store_(model_key, model_id), model_key_(std::move(model_key)), model_id_(std::move(model_id)) {}

const char* const VoiceprintDb::kStampUnreadable = "!unreadable";

std::string VoiceprintDb::Stamp() const {
  if (path_.empty()) return {};
  std::string bytes, err;
  /* "" = no file; a file that cannot be read is never "" (nor equal to any
   * stamp): Refresh then reports it and Commit does not write over it */
  const int r = ReadFileBytes(path_, kMaxStoreBytes, &bytes, &err);
  if (r == 0) return {};
  if (r != 1) return kStampUnreadable;
  /* FNV-1a 64 + length: tells whether the file is the one this holder read
   * or wrote (an encrypted save is new bytes every time) */
  uint64_t h = 1469598103934665603ull;
  for (unsigned char c : bytes) {
    h ^= c;
    h *= 1099511628211ull;
  }
  const size_t size = bytes.size(); /* before the wipe empties it */
  WipeString(&bytes);
  return std::to_string(size) + ":" + std::to_string(h);
}

void VoiceprintDb::Open(const std::string& path, const SecureStoreOptions& opt, VoiceprintOpenNote* note) {
  path_ = path;
  opt_ = opt;
  locked_ = false;
  lock_error_.clear();
  stamp_.clear();
  if (path_.empty()) return;
  std::string err;
  bool stamp_set_under_lock = false;
  bool stamp_valid = true;
  /* the stamp taken BEFORE the read: a write landing between the two then
   * shows as a change at the next Refresh / Commit (one extra re-read), never
   * as an old store paired with the new file's stamp (S-03) */
  const std::string pre_stamp = Stamp();
  oed::Store loaded;
  switch (LoadSecureStore(path_, opt_, &loaded, &err)) {
    case StoreLoad::kMissing:
      break;
    case StoreLoad::kLoaded:
      store_ = std::move(loaded);
      if (note) note->loaded = true;
      break;
    case StoreLoad::kLoadedPlain: /* an older unencrypted store: encrypt it in place */
      store_ = std::move(loaded);
      if (note) note->loaded = true;
      if (opt_.encrypt) {
        std::string serr;
        FileLock lock;
        if (!lock.Acquire(path_, lock_timeout_ms_, &serr)) {
          /* Keep stamp_ empty: the in-memory snapshot may be stale. The next
           * Commit must Refresh rather than treating the current file as read. */
          stamp_valid = false;
          if (note) note->warning = "could not encrypt the existing store: " + serr;
        } else {
          /* Reload under the inter-process lock: another holder may have
           * committed after the initial format probe above. Never migrate
           * that stale snapshot over a newer profile set. */
          oed::Store current;
          std::string reload_err;
          switch (LoadSecureStore(path_, opt_, &current, &reload_err)) {
            case StoreLoad::kLoadedPlain:
              store_ = std::move(current);
              if (!SaveSecureStore(path_, opt_, store_, &serr)) {
                if (note) note->warning = "could not encrypt the existing store: " + serr;
              } else if (note) {
                note->encrypted_plain = true;
              }
              break;
            case StoreLoad::kLoaded:
              store_ = std::move(current); /* a concurrent holder already migrated it */
              break;
            case StoreLoad::kMissing:
              store_ = oed::Store(model_key_, model_id_);
              break;
            case StoreLoad::kFailed:
              locked_ = true;
              lock_error_ = reload_err;
              if (note) note->warning = reload_err + " (left as it is; not overwritten)";
              break;
          }
          /* Capture the stamp before releasing FileLock. A later writer will
           * then be observed by Commit's refresh_first check. */
          stamp_ = Stamp();
          stamp_set_under_lock = true;
        }
      }
      break;
    case StoreLoad::kFailed:
      locked_ = true;
      lock_error_ = err;
      if (note) note->warning = err + " (left as it is; not overwritten)";
      break;
  }
  if (!stamp_set_under_lock && stamp_valid) stamp_ = pre_stamp;
}

std::string VoiceprintDb::WriteRefusal() const {
  if (!locked_) return {};
  return "the voiceprint store could not be opened (" + lock_error_ + "); not overwriting it";
}

std::string VoiceprintDb::UseModel(const std::string& id, std::string* note) {
  model_ = id;
  return locked_ ? std::string() : CheckModel(note);
}

std::string VoiceprintDb::CheckModel(std::string* note) {
  std::string why;
  if (AdmitSpeakerModel(&store_, model_, &why, note)) return {};
  store_ = oed::Store(model_key_, model_);
  if (!path_.empty() && !stamp_.empty()) { /* a file: not ours to write over */
    locked_ = true;
    lock_error_ = why;
  }
  return why;
}

void VoiceprintDb::Replace(oed::Store store) {
  store_ = std::move(store);
  locked_ = false;
  lock_error_.clear();
}

void VoiceprintDb::SetLocked(bool locked, const std::string& why) {
  locked_ = locked;
  lock_error_ = locked ? why : std::string();
}

bool VoiceprintDb::Save(const std::string& dest_in, std::string* err) {
  const std::string dest = dest_in.empty() ? path_ : dest_in;
  FileLock lock;
  if (!dest.empty() && dest == path_ && !lock.Acquire(path_, lock_timeout_ms_, err)) return false;
  return SaveUnlocked(dest, err);
}

bool VoiceprintDb::SaveUnlocked(const std::string& dest_in, std::string* err) {
  const std::string dest = dest_in.empty() ? path_ : dest_in;
  if (dest.empty()) {
    if (err) *err = "no voiceprint store path";
    return false;
  }
  if (locked_ && dest == path_) {
    if (err) *err = WriteRefusal();
    return false;
  }
  if (!SaveSecureStore(dest, opt_, store_, err)) return false;
  if (dest == path_) stamp_ = Stamp();
  return true;
}

bool VoiceprintDb::Refresh(std::string* err) {
  if (path_.empty()) return false;
  const std::string now = Stamp();
  if (now == kStampUnreadable) { /* cannot tell what is on disk: not "unchanged" */
    if (err) *err = "voiceprint store: the file cannot be read now";
    return false;
  }
  if (now == stamp_) return false;
  oed::Store loaded;
  std::string lerr;
  switch (LoadSecureStore(path_, opt_, &loaded, &lerr)) {
    case StoreLoad::kMissing: /* removed by another holder: start empty */
      store_ = oed::Store(model_key_, model_id_);
      locked_ = false;
      lock_error_.clear();
      break;
    case StoreLoad::kLoaded:
    case StoreLoad::kLoadedPlain:
      store_ = std::move(loaded);
      locked_ = false;
      lock_error_.clear();
      break;
    case StoreLoad::kFailed: /* keep what this holder has; never write over it */
      locked_ = true;
      lock_error_ = lerr;
      if (err) *err = lerr;
      stamp_ = now;
      return false;
  }
  stamp_ = now;
  (void)CheckModel(nullptr);
  return true;
}

bool VoiceprintDb::Commit(const std::function<bool(oed::Store&, std::string*)>& change, std::string* err,
                          bool refresh_first, bool* refreshed, bool keep_unsaved, bool* ran) {
  if (refreshed) *refreshed = false;
  if (ran) *ran = false;
  FileLock lock;
  if (!path_.empty()) {
    if (!lock.Acquire(path_, lock_timeout_ms_, err)) return false;
    /* another program's write that landed since this holder last looked:
     * read inside the lock, so it is the base of this change, not lost */
    if (refresh_first) {
      std::string rerr;
      const bool r = Refresh(&rerr);
      if (refreshed) *refreshed = r;
      if (!r && !rerr.empty()) { /* the file could not be read: never write over it */
        if (err) *err = rerr;
        return false;
      }
    }
    if (locked_) {
      if (err) *err = WriteRefusal();
      return false;
    }
  }
  oed::Store before = store_;
  if (ran) *ran = true;
  if (!change(store_, err)) {
    store_ = std::move(before);
    return false;
  }
  if (path_.empty()) return true;
  if (SaveUnlocked("", err)) return true;
  if (!keep_unsaved) store_ = std::move(before);
  return false;
}

std::string VoiceprintDb::ProfilesJson() const {
  std::string js = "[";
  bool first = true;
  for (const auto& p : store_.Profiles()) {
    js += (first ? "{" : ",{") + Summary(p) + "}";
    first = false;
  }
  return js + "]";
}

std::string VoiceprintDb::ProfileJson(const std::string& id) const {
  const oed::Profile* p = store_.Find(id);
  if (!p) return {};
  std::string js = "{" + Summary(*p) + ",\"active\":" + (p->active ? "true" : "false") + ",\"sample_list\":[";
  for (size_t i = 0; i < p->samples.size(); ++i) {
    const oed::Sample& s = p->samples[i];
    js += (i ? ",{" : "{") + std::string("\"id\":") + JsonQuote(s.id) + ",\"source\":" + JsonQuote(s.source) +
          ",\"condition\":" + JsonQuote(s.condition) + ",\"seconds\":" + Num(s.duration) + ",\"weight\":" +
          Num(s.weight) + ",\"state\":\"" + StateName(s.state) + "\"}";
  }
  return js + "]}";
}

std::vector<EnrollWindow> EnrollWindows(const float* samples, int32_t n, int32_t sample_rate,
                                        const std::function<std::vector<float>(const float*, int32_t)>& embed,
                                        std::string* err) {
  std::vector<EnrollWindow> out;
  const int32_t sr = sample_rate > 0 ? sample_rate : 16000;
  const int32_t hop = std::max(1, sr / 100); /* 10 ms */
  const int32_t n_frames = (samples && n > 0) ? n / hop : 0;
  if (n_frames <= 0) {
    if (err) *err = "speech too short to enroll";
    return out;
  }
  std::vector<float> rms(static_cast<size_t>(n_frames));
  float peak = 0.f;
  for (int32_t f = 0; f < n_frames; ++f) {
    double acc = 0.0;
    const float* p = samples + static_cast<int64_t>(f) * hop;
    for (int32_t i = 0; i < hop; ++i) acc += static_cast<double>(p[i]) * p[i];
    const float v = static_cast<float>(std::sqrt(acc / hop));
    rms[static_cast<size_t>(f)] = v;
    if (v > peak) peak = v;
  }
  const float thr = peak * std::pow(10.f, -30.f / 20.f);
  std::vector<float> speech;
  speech.reserve(static_cast<size_t>(n));
  for (int32_t f = 0; f < n_frames; ++f) {
    if (rms[static_cast<size_t>(f)] < thr) continue;
    const float* p = samples + static_cast<int64_t>(f) * hop;
    speech.insert(speech.end(), p, p + hop);
  }
  const int32_t min_win = std::max(sr / 2, 1); /* 0.5 s */
  const int32_t win = sr * 3;                  /* 3 s */
  if (static_cast<int32_t>(speech.size()) < min_win) {
    if (err) *err = "speech too short to enroll";
    return out;
  }
  int32_t off = 0;
  const int32_t total = static_cast<int32_t>(speech.size());
  while (off + min_win <= total) {
    int32_t take = std::min(win, total - off);
    const int32_t rest = total - off - take;
    if (rest > 0 && rest < min_win) take += rest;
    std::vector<float> emb = embed(speech.data() + off, take);
    off += take;
    if (emb.empty() || std::none_of(emb.begin(), emb.end(), [](float x) { return x != 0.f; })) continue;
    out.push_back({std::move(emb), static_cast<double>(take) / static_cast<double>(sr)});
  }
  if (out.empty() && err) *err = "no usable embeddings";
  return out;
}

std::vector<float> ResampleLinear(const float* samples, int64_t n, int32_t src_rate, int32_t dst_rate) {
  if (!samples || n <= 0) return {};
  if (src_rate <= 0 || dst_rate <= 0 || src_rate == dst_rate) return std::vector<float>(samples, samples + n);
  const int64_t m = std::max<int64_t>(1, static_cast<int64_t>(std::llround(static_cast<double>(n) * dst_rate / src_rate)));
  std::vector<float> out(static_cast<size_t>(m));
  const double step = static_cast<double>(src_rate) / static_cast<double>(dst_rate);
  for (int64_t i = 0; i < m; ++i) {
    const double x = static_cast<double>(i) * step;
    const int64_t a = std::min<int64_t>(static_cast<int64_t>(x), n - 1);
    const int64_t b = std::min<int64_t>(a + 1, n - 1);
    const double t = x - static_cast<double>(a);
    out[static_cast<size_t>(i)] = static_cast<float>(samples[a] * (1.0 - t) + samples[b] * t);
  }
  return out;
}

}  // namespace sherpa_embed_asr
