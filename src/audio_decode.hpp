/**
 * @file audio_decode.hpp
 * @brief Audio files to float samples (asr_audio_decode_file / _memory). Internal.
 *
 * WAV / W64 / RF64 / AIFF (dr_wav), FLAC (dr_flac), MP3 (dr_mp3), Ogg Vorbis
 * Whole-file PCM is capped at 1 GiB of interleaved float32 samples; use AudioFileReader
 * for longer recordings so decoded PCM is streamed instead of retained whole.
 * (stb_vorbis), CAF linear PCM (here); M4A / MP4 / AAC / WMA through Windows
 * Media Foundation (files only, Windows only). The kind comes from the bytes,
 * not the file name. No LGPL / GPL code (third_party/audio_decoders/README.md).
 */
#ifndef SHERPA_EMBED_ASR_AUDIO_DECODE_HPP_
#define SHERPA_EMBED_ASR_AUDIO_DECODE_HPP_

#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <cstdlib>
#include <memory>
#include <new>
#include <string>
#include <utility>

namespace sherpa_embed_asr {

/* Growable float array in malloc memory, so the C API can hand it to the
 * host as is (asr_buffer_free) instead of copying it: a decoded file is
 * held once, not twice. Move-only. */
class SampleBuffer {
 public:
  SampleBuffer() = default;
  SampleBuffer(const SampleBuffer&) = delete;
  SampleBuffer& operator=(const SampleBuffer&) = delete;
  SampleBuffer(SampleBuffer&& o) noexcept { Swap(o); }
  SampleBuffer& operator=(SampleBuffer&& o) noexcept {
    SampleBuffer t(std::move(o));
    Swap(t);
    return *this;
  }
  ~SampleBuffer() { std::free(p_); }

  size_t size() const { return n_; }
  size_t capacity() const { return cap_; }
  bool empty() const { return n_ == 0; }
  const float* data() const { return p_; }
  float* data() { return p_; }
  float operator[](size_t i) const { return p_[i]; }
  float& operator[](size_t i) { return p_[i]; }

  /* room for n floats in all (no shrink); throws std::bad_alloc */
  void reserve(size_t n) {
    if (n <= cap_) return;
    void* q = std::realloc(p_, n * sizeof(float));
    if (!q) throw std::bad_alloc();
    p_ = static_cast<float*>(q);
    cap_ = n;
  }
  void resize(size_t n) {
    reserve(n);
    for (size_t i = n_; i < n; ++i) p_[i] = 0.f;
    n_ = n;
  }
  void append(const float* x, size_t k) {
    if (n_ + k > cap_) reserve(std::max(n_ + k, cap_ + cap_ / 2 + 4096));
    for (size_t i = 0; i < k; ++i) p_[n_ + i] = x[i];
    n_ += k;
  }
  /* to the caller, who frees it with std::free (nullptr when empty) */
  float* release() {
    if (n_ && cap_ > n_) {
      /* give back the growth slack (a shrinking realloc stays in place or moves once) */
      if (void* q = std::realloc(p_, n_ * sizeof(float))) p_ = static_cast<float*>(q);
    }
    float* r = p_;
    p_ = nullptr;
    n_ = cap_ = 0;
    return r;
  }

 private:
  void Swap(SampleBuffer& o) noexcept {
    std::swap(p_, o.p_);
    std::swap(n_, o.n_);
    std::swap(cap_, o.cap_);
  }
  float* p_ = nullptr;
  size_t n_ = 0, cap_ = 0;
};

struct DecodedAudio {
  SampleBuffer samples; /* interleaved frames, [-1, 1] */
  int32_t channels = 0;
  int32_t sample_rate = 0;
  std::string format; /* WAV W64 RF64 AIFF FLAC MP3 OGG CAF AAC WMA ... */
};

/* false + *err; the AsrErrorCode is noted (NOT_FOUND, IO, FORMAT, UNSUPPORTED) */
bool DecodeAudioFile(const std::string& path, DecodedAudio* out, std::string* err);
bool DecodeAudioMemory(const void* data, size_t n, DecodedAudio* out, std::string* err);

/* A file decoded block by block (asr_audio_reader_*): WAV / FLAC / MP3 / CAF
 * are read in place, Ogg Vorbis from its compressed bytes, M4A / AAC / WMA
 * through the OS decoder; the PCM is never held whole. Read: interleaved
 * frames into buf (at most max_frames), 0 at the end once the end checks
 * passed (a cut-off file fails there), -1 on error (*err, the code noted).
 * The end and a failure are kept: every later read gives 0, or the same
 * error. Not thread-safe: one reader, one thread. */
class AudioFileReader {
 public:
  AudioFileReader();
  ~AudioFileReader();
  AudioFileReader(const AudioFileReader&) = delete;
  AudioFileReader& operator=(const AudioFileReader&) = delete;
  bool Open(const std::string& path, std::string* err);
  int32_t channels() const;
  int32_t sample_rate() const;
  int64_t frames() const; /* the stated length; -1 = not known */
  const std::string& format() const;
  int64_t Read(float* buf, int64_t max_frames, std::string* err);
  enum class State { kReading, kEnded, kFailed }; /* kEnded: the whole file, its end checks passed */
  State state() const;
  uint64_t frames_read() const;
  uint64_t silence_frames() const; /* inserted for gaps the OS decoder reported */

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_AUDIO_DECODE_HPP_ */
