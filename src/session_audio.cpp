/**
 * @file session_audio.cpp
 * @brief Session audio recording (session_audio.hpp).
 */
#include "session_audio.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "byte_io.hpp"
#include "file_io.hpp"

namespace sherpa_embed_asr {

void SessionAudio::Clear(bool keep_position) {
  std::lock_guard<std::mutex> lock(mu_);
  const int64_t end = spans_.empty() ? 0 : spans_.back().start + static_cast<int64_t>(spans_.back().pcm.size());
  spans_.clear();
  if (!keep_position) dropped_ = 0;
  if (keep_position && end > 0) spans_.push_back({end, {}});
}

void SessionAudio::Begin(double t) {
  std::lock_guard<std::mutex> lock(mu_);
  int64_t start = static_cast<int64_t>(std::llround(std::max(0.0, t) * sr_));
  if (!spans_.empty()) {
    const Span& last = spans_.back();
    const int64_t end = last.start + static_cast<int64_t>(last.pcm.size());
    if (start <= end + sr_ / 100) return; /* goes on where the last ended (10 ms rounding) */
  }
  spans_.push_back({start, {}});
}

void SessionAudio::Put(float v, Span* s) {
  const float c = std::isfinite(v) ? std::max(-1.f, std::min(1.f, v)) : 0.f;
  s->pcm.push_back(static_cast<int16_t>(std::lrint(c * 32767.f)));
}

namespace {
/* the longest session one WAV holds (~37 h at 16 kHz): WriteWav refuses
 * more, so audio past it is not kept (bounds memory at ~4.3 GB) */
constexpr int64_t kMaxSessionSamples = (0xffffffffll - 64) / 2;
int32_t Room(int64_t start, size_t held, int32_t n) {
  const int64_t room = kMaxSessionSamples - start - static_cast<int64_t>(held);
  return room <= 0 ? 0 : static_cast<int32_t>(std::min<int64_t>(n, room));
}
}  // namespace

void SessionAudio::Append(const float* x, int32_t n) {
  if (!x || n <= 0) return;
  std::lock_guard<std::mutex> lock(mu_);
  if (spans_.empty()) spans_.push_back({0, {}});
  Span& s = spans_.back();
  const int32_t kept = Room(s.start, s.pcm.size(), n);
  dropped_ += n - kept;
  n = kept;
  /* no reserve(size + n): an exact reserve per push reallocates (and copies the
   * whole session) on every call; push_back grows geometrically */
  for (int32_t i = 0; i < n; ++i) Put(x[i], &s);
}

void SessionAudio::AppendMean(const float* const* ch, int32_t n_ch, int32_t n) {
  if (!ch || n_ch <= 0 || n <= 0) return;
  std::lock_guard<std::mutex> lock(mu_);
  if (spans_.empty()) spans_.push_back({0, {}});
  Span& s = spans_.back();
  const int32_t kept = Room(s.start, s.pcm.size(), n);
  dropped_ += n - kept;
  n = kept;
  const float w = 1.f / static_cast<float>(n_ch);
  for (int32_t i = 0; i < n; ++i) {
    float v = 0.f;
    for (int32_t k = 0; k < n_ch; ++k) v += ch[k][i] * w;
    Put(v, &s);
  }
}

int64_t SessionAudio::Dropped() const {
  std::lock_guard<std::mutex> lock(mu_);
  return dropped_;
}

double SessionAudio::Seconds() const {
  std::lock_guard<std::mutex> lock(mu_);
  size_t n = 0;
  for (const auto& s : spans_) n += s.pcm.size();
  return static_cast<double>(n) / sr_;
}

bool SessionAudio::Empty() const {
  std::lock_guard<std::mutex> lock(mu_);
  for (const auto& s : spans_)
    if (!s.pcm.empty()) return false;
  return true;
}

std::string SessionAudio::SaveBytes() const {
  std::lock_guard<std::mutex> lock(mu_);
  ByteWriter w;
  w.U32(1);
  w.U32(static_cast<uint32_t>(sr_));
  w.U64(spans_.size());
  for (const auto& s : spans_) {
    w.I64(s.start);
    w.U64(s.pcm.size());
    for (int16_t v : s.pcm) w.U16(static_cast<uint16_t>(v));
  }
  return std::move(w.bytes());
}

bool SessionAudio::LoadBytes(const std::string& bytes, std::string* err) {
  ByteReader r(bytes);
  const uint32_t ver = r.U32();
  const uint32_t sr = r.U32();
  if (!r.ok() || ver != 1 || static_cast<int32_t>(sr) != sr_) {
    if (err) *err = "audio: unsupported format";
    return false;
  }
  std::vector<Span> spans(static_cast<size_t>(r.Count(16)));
  int64_t prev_end = 0;
  for (auto& s : spans) {
    s.start = r.I64();
    const uint64_t n = r.Count(2);
    s.pcm.resize(static_cast<size_t>(n));
    for (auto& v : s.pcm) v = static_cast<int16_t>(r.U16());
    const uint64_t sample_count = static_cast<uint64_t>(s.pcm.size());
    if (s.start < 0 || s.start < prev_end ||
        sample_count > static_cast<uint64_t>(std::numeric_limits<int64_t>::max() - s.start)) {
      r.Fail(); /* negative, overlapping, or overflowing sample range */
    } else {
      prev_end = s.start + static_cast<int64_t>(sample_count);
    }
  }
  if (!r.done()) {
    if (err) *err = "audio: damaged";
    return false;
  }
  std::lock_guard<std::mutex> lock(mu_);
  spans_ = std::move(spans);
  dropped_ = 0; /* counts what the held audio lacks: new audio, new count */
  return true;
}

bool SessionAudio::WriteWav(const std::string& path, std::string* err) const {
  /* header, then the PCM written straight into the file image: one copy of
   * the session besides the spans (was two: a PCM string, then the image) */
  ByteWriter w;
  {
    std::lock_guard<std::mutex> lock(mu_);
    int64_t total = 0;
    for (const auto& s : spans_) total = std::max(total, s.start + static_cast<int64_t>(s.pcm.size()));
    if (total > (0xffffffffll - 64) / 2) { /* no multiply: no overflow */
      if (err) *err = "audio: too long for one WAV file";
      return false;
    }
    const uint32_t data_bytes = static_cast<uint32_t>(total * 2);
    w.Raw("RIFF", 4);
    w.U32(36 + data_bytes);
    w.Raw("WAVEfmt ", 8);
    w.U32(16);
    w.U16(1); /* PCM */
    w.U16(1); /* mono */
    w.U32(static_cast<uint32_t>(sr_));
    w.U32(static_cast<uint32_t>(sr_ * 2));
    w.U16(2);
    w.U16(16);
    w.Raw("data", 4);
    w.U32(data_bytes);
    const size_t head = w.bytes().size();
    w.bytes().resize(head + data_bytes, '\0'); /* gaps stay silence */
    char* data = &w.bytes()[head];
    for (const auto& s : spans_)
      for (size_t i = 0; i < s.pcm.size(); ++i) {
        const uint16_t v = static_cast<uint16_t>(s.pcm[i]);
        const size_t at = static_cast<size_t>(s.start + static_cast<int64_t>(i)) * 2;
        data[at] = static_cast<char>(v & 0xff);
        data[at + 1] = static_cast<char>(v >> 8);
      }
  }
  const bool ok = WritePrivateFileAtomic(path, w.bytes(), err);
  WipeString(&w.bytes());
  return ok;
}

}  // namespace sherpa_embed_asr
