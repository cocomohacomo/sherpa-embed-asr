/**
 * @file session_audio.hpp
 * @brief The session's input audio for saved sessions (option session_audio,
 *        docs/STORAGE.md): 16 kHz mono int16 on the session time axis, kept
 *        as spans (a pause between streams costs nothing). Thread-safe. Internal.
 */
#ifndef SHERPA_EMBED_ASR_SESSION_AUDIO_HPP_
#define SHERPA_EMBED_ASR_SESSION_AUDIO_HPP_

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace sherpa_embed_asr {

class ByteWriter;

class SessionAudio {
 public:
  explicit SessionAudio(int32_t sample_rate = 16000) : sr_(sample_rate) {}
  /* keep_position: what comes next goes on at the same session time */
  void Clear(bool keep_position = false);
  /* audio held at most up to session time sec (memory: 2 bytes a sample);
   * <= 0: what one WAV holds (~37 h). Past it audio is counted in Dropped */
  void SetMaxSeconds(double sec);
  /* a stream starts at session time t (s) */
  void Begin(double t);
  void Append(const float* x, int32_t n);
  /* n_ch channels: their mean */
  void AppendMean(const float* const* ch, int32_t n_ch, int32_t n);
  double Seconds() const; /* recorded (without the gaps) */
  /* samples not kept (past what one WAV holds) since the held audio began:
   * reset with it (Clear without keep_position, LoadBytes). Not saved: a
   * saved session holds no dropped audio, so the format is unchanged. */
  int64_t Dropped() const;
  bool Empty() const;
  std::string SaveBytes() const;
  /* What SaveBytes would write now, without building it: AppendSave then
   * writes exactly that prefix (bytes long) straight into the caller's buffer
   * (a saved session holds no second copy of the audio). Audio appended in
   * between is not included; false if the held audio was replaced. The
   * lock is taken per block, so Append waits at most one block (~64k
   * samples), not the whole session. */
  struct SaveExtent {
    uint64_t gen = 0;
    size_t spans = 0;
    size_t last_n = 0; /* samples of the last span */
    uint64_t samples = 0; /* 0: nothing to save */
    uint64_t bytes = 0;
  };
  SaveExtent Extent() const;
  bool AppendSave(const SaveExtent& x, std::string* out) const;
  bool LoadBytes(const std::string& bytes, std::string* err);
  /* one WAV on the session axis: the gaps are silence */
  bool WriteWav(const std::string& path, std::string* err) const;

 private:
  struct Span {
    int64_t start = 0; /* session sample */
    std::vector<int16_t> pcm;
  };
  void Put(float v, Span* s);
  bool Encode(const SaveExtent& x, ByteWriter* w) const;
  mutable std::mutex mu_;
  int32_t sr_;
  std::vector<Span> spans_;
  int64_t limit_ = INT64_MAX;
  int64_t dropped_ = 0;
  uint64_t gen_ = 0; /* bumped when the held audio is replaced (Clear, LoadBytes) */
};

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_SESSION_AUDIO_HPP_ */
