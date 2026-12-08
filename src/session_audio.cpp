/**
 * @file session_audio.cpp
 * @brief Session audio recording (session_audio.hpp).
 */
#include "session_audio.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include "byte_io.hpp"
#include "file_io.hpp"

namespace sherpa_embed_asr {

void SessionAudio::Clear(bool keep_position) {
  std::lock_guard<std::mutex> lock(mu_);
  const int64_t end = spans_.empty() ? 0 : spans_.back().start + static_cast<int64_t>(spans_.back().pcm.size());
  spans_.clear();
  ++gen_;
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
/* the longest session a saved session (4 GB archive, 256 MB left for the
 * transcript / speakers / settings) holds: ~35 h at 16 kHz, also within one
 * WAV. Audio past it is not kept (bounds memory at ~3.75 GB) */
constexpr int64_t kMaxSessionSamples = ((4ll << 30) - (256ll << 20)) / 2;
int32_t Room(int64_t limit, int64_t start, size_t held, int32_t n) {
  const int64_t room = std::min(limit, kMaxSessionSamples) - start - static_cast<int64_t>(held);
  return room <= 0 ? 0 : static_cast<int32_t>(std::min<int64_t>(n, room));
}
}  // namespace

void SessionAudio::SetMaxSeconds(double sec) {
  std::lock_guard<std::mutex> lock(mu_);
  limit_ = sec > 0.0 && sec * sr_ < static_cast<double>(kMaxSessionSamples) ? static_cast<int64_t>(sec * sr_)
                                                                          : kMaxSessionSamples;
}

void SessionAudio::Append(const float* x, int32_t n) {
  if (!x || n <= 0) return;
  std::lock_guard<std::mutex> lock(mu_);
  if (spans_.empty()) spans_.push_back({0, {}});
  Span& s = spans_.back();
  const int32_t kept = Room(limit_, s.start, s.pcm.size(), n);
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
  const int32_t kept = Room(limit_, s.start, s.pcm.size(), n);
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

SessionAudio::SaveExtent SessionAudio::Extent() const {
  std::lock_guard<std::mutex> lock(mu_);
  SaveExtent x;
  x.gen = gen_;
  x.spans = spans_.size();
  x.last_n = spans_.empty() ? 0 : spans_.back().pcm.size();
  x.bytes = 16;
  for (const auto& s : spans_) {
    x.samples += s.pcm.size();
    x.bytes += 16 + 2 * static_cast<uint64_t>(s.pcm.size());
  }
  return x;
}

bool SessionAudio::AppendSave(const SaveExtent& x, std::string* out) const {
  if (!out) return false;
  /* spans only grow at the back (Append / Begin) until gen_ changes, so the
   * prefix in x stays the same; the lock is held per block, not for the
   * whole session (a long save does not stall the audio callback) */
  const size_t at = out->size();
  ByteWriter w;
  w.bytes().swap(*out); /* write in place: no copy of the caller's buffer */
  struct SwapBack { /* also on an exception: the bytes go back to the caller to wipe */
    ByteWriter* w;
    std::string* out;
    ~SwapBack() { w->bytes().swap(*out); }
  };
  bool ok = true;
  {
    SwapBack back{&w, out};
    ok = Encode(x, &w);
  }
  if (!ok && out->size() > at) { /* drop the partial audio, wiped */
    WipeBytes(&(*out)[at], out->size() - at);
    out->resize(at);
  }
  return ok;
}

bool SessionAudio::Encode(const SaveExtent& x, ByteWriter* wp) const {
  constexpr size_t kBlock = size_t{1} << 16;
  ByteWriter& w = *wp;
  std::vector<int16_t> tmp(kBlock);
  struct WipeTmp { /* the copy holds voice: wiped also on an exception */
    std::vector<int16_t>* v;
    ~WipeTmp() { WipeBytes(v->data(), v->size() * sizeof(int16_t)); }
  } wipe_tmp{&tmp};
  bool ok = true;
  {
    std::lock_guard<std::mutex> lock(mu_);
    ok = gen_ == x.gen && spans_.size() >= x.spans &&
         (x.spans == 0 || spans_[x.spans - 1].pcm.size() >= x.last_n);
  }
  if (ok) {
    w.U32(1);
    w.U32(static_cast<uint32_t>(sr_));
    w.U64(x.spans);
  }
  for (size_t i = 0; ok && i < x.spans; ++i) {
    size_t n = 0;
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (gen_ != x.gen) {
        ok = false;
        break;
      }
      n = i + 1 == x.spans ? x.last_n : spans_[i].pcm.size();
      w.I64(spans_[i].start);
      w.U64(n);
    }
    for (size_t k = 0; k < n; k += kBlock) {
      const size_t m = std::min(n - k, kBlock);
      {
        /* only a memcpy under the lock: the encoding (and the page faults of
         * the archive buffer) run outside it, so Append is not starved */
        std::lock_guard<std::mutex> lock(mu_);
        if (gen_ != x.gen) { /* replaced while writing (Clear, LoadBytes) */
          ok = false;
          break;
        }
        std::memcpy(tmp.data(), spans_[i].pcm.data() + k, m * sizeof(int16_t));
      }
      for (size_t q = 0; q < m; ++q) w.U16(static_cast<uint16_t>(tmp[q]));
    }
  }
  return ok;
}

std::string SessionAudio::SaveBytes() const {
  /* as one moment: replaced in between (Clear, LoadBytes), take it again */
  for (;;) {
    const SaveExtent x = Extent();
    std::string out;
    out.reserve(static_cast<size_t>(x.bytes)); /* one allocation, not growth copies of gigabytes */
    if (AppendSave(x, &out)) return out;
  }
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
  ++gen_;
  dropped_ = 0; /* counts what the held audio lacks: new audio, new count */
  return true;
}

bool SessionAudio::WriteWav(const std::string& path, std::string* err) const {
  /* streamed to the file in blocks: no copy of the session in memory, and
   * the lock is held only while a block is copied (the audio path appends
   * meanwhile; what comes after the length taken here is not in this file) */
  int64_t total = 0;
  uint64_t gen = 0;
  {
    std::lock_guard<std::mutex> lock(mu_);
    for (const auto& s : spans_) total = std::max(total, s.start + static_cast<int64_t>(s.pcm.size()));
    gen = gen_;
  }
  if (total > (0xffffffffll - 64) / 2) { /* no multiply: no overflow */
    if (err) *err = "audio: too long for one WAV file";
    return false;
  }
  const uint32_t data_bytes = static_cast<uint32_t>(total * 2);
  ByteWriter w;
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
  bool replaced = false;
  const bool ok = WritePrivateFileAtomicStream(path, [&](const ByteSink& sink) {
    if (!sink(w.bytes().data(), w.bytes().size())) return false;
    constexpr int64_t kBlock = 1 << 16; /* samples per block (128 KB) */
    std::string buf;
    size_t first = 0; /* spans are in time order: skip those already written */
    for (int64_t pos = 0; pos < total; pos += kBlock) {
      const int64_t end = std::min(total, pos + kBlock);
      buf.assign(static_cast<size_t>(end - pos) * 2, '\0'); /* gaps stay silence */
      {
        std::lock_guard<std::mutex> lock(mu_);
        if (gen_ != gen) { /* cleared or replaced while writing */
          replaced = true;
          return false;
        }
        while (first < spans_.size() &&
               spans_[first].start + static_cast<int64_t>(spans_[first].pcm.size()) <= pos)
          ++first;
        for (size_t j = first; j < spans_.size() && spans_[j].start < end; ++j) {
          const Span& s = spans_[j];
          const int64_t a = std::max(pos, s.start);
          const int64_t b = std::min(end, s.start + static_cast<int64_t>(s.pcm.size()));
          for (int64_t t = a; t < b; ++t) {
            const uint16_t v = static_cast<uint16_t>(s.pcm[static_cast<size_t>(t - s.start)]);
            const size_t at = static_cast<size_t>(t - pos) * 2;
            buf[at] = static_cast<char>(v & 0xff);
            buf[at + 1] = static_cast<char>(v >> 8);
          }
        }
      }
      if (!sink(buf.data(), buf.size())) return false;
    }
    WipeString(&buf);
    return true;
  }, err);
  if (!ok && replaced && err) *err = "audio: the session audio changed while it was written";
  return ok;
}

}  // namespace sherpa_embed_asr
