/**
 * @file engine_impl.hpp
 * @brief Engine internals shared by engine.cpp (init / API), engine_stream.cpp
 *        (VAD, partials, commits) and engine_finalize.cpp (decode, labeling,
 *        events) — REFACTOR A1. Internal; not installed.
 */
#ifndef SHERPA_EMBED_ASR_ENGINE_IMPL_HPP_
#define SHERPA_EMBED_ASR_ENGINE_IMPL_HPP_

#include <deque>
#include <utility>

#include "sherpa_embed_asr/audio_conditioning.hpp"
#include "sherpa_embed_asr/engine.hpp"
#include "path_util.hpp"
#include "sherpa_embed_asr/install_root.hpp"
#include "sherpa_embed_asr/config.hpp"
#include "engine_options.hpp"
#include "finalize_split.hpp"
#include "stream_cuts.hpp"
#include "llm_context.hpp"
#include "sherpa_embed_asr/textpost.hpp"
#include "sherpa_embed_asr/voiceprint.hpp"

#ifndef SHERPA_EMBED_ASR_HAS_SHERPA
#define SHERPA_EMBED_ASR_HAS_SHERPA 0
#endif

#include <algorithm>
#include <mutex>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <fstream>
#include <limits>
#include <map>
#include <unordered_set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>

#if SHERPA_EMBED_ASR_HAS_SHERPA
#include "sherpa-onnx/c-api/c-api.h"
#endif

namespace sherpa_embed_asr {
namespace engine_detail {

constexpr int32_t kSampleRate = 16000;
constexpr int32_t kVadWindow = 512;
constexpr const char* kDefaultProvider = "cpu"; /* OpenVINO is opt-in */

inline std::string JoinPath(const std::string& dir, const std::string& name) {
  if (dir.empty()) {
    return name;
  }
  if (dir.back() == '/' || dir.back() == '\\') {
    return dir + name;
  }
#if defined(_WIN32)
  return dir + "\\" + name;
#else
  return dir + "/" + name;
#endif
}

/* Characters the short-text filter counts: python len(normalize_for_cer(t))
 * = NFKC, then without 、。「」『』・ whitespace , . ! ? ！ ？ … and - ー.
 * PlainChars keeps the long-vowel mark and hyphens, so 「アウェー」 was 4
 * here and 3 in python (dropped there, kept here). */
inline int32_t ShortTextLength(const std::string& text) {
  int32_t n = 0;
  for (char32_t c : PlainChars(text))
    if (c != U'ー' && c != U'ｰ' && c != U'-' && c != U'－') ++n;
  return n;
}

inline bool FileExists(const std::string& path) {
  std::ifstream ifs(FsPath(path));
  return ifs.good();
}

#if SHERPA_EMBED_ASR_HAS_SHERPA
inline std::string ProviderBase(const std::string& provider) {
  const auto pos = provider.find(':');
  if (pos == std::string::npos) {
    return provider;
  }
  return provider.substr(0, pos);
}
#endif


/* Absolute-index PCM ring (python pipeline.PcmRing). */
class PcmRingNative {
 public:
  void SetCapacity(int64_t cap) { cap_ = std::max<int64_t>(1, cap); }
  int64_t Start() const { return start_; }
  int64_t End() const { return start_ + static_cast<int64_t>(buf_.size()); }
  void Clear() {
    buf_.clear();
    start_ = 0;
  }
  void Append(const float* x, int32_t n) {
    buf_.insert(buf_.end(), x, x + n);
    if (static_cast<int64_t>(buf_.size()) > 2 * cap_) {
      const int64_t drop = static_cast<int64_t>(buf_.size()) - cap_;
      buf_.erase(buf_.begin(), buf_.begin() + static_cast<std::ptrdiff_t>(drop));
      start_ += drop;
    }
  }
  std::vector<float> Slice(int64_t a, int64_t b) const {
    const int64_t lo = std::max(a, start_) - start_;
    const int64_t hi = std::min(b, End()) - start_;
    if (hi <= lo) return {};
    return std::vector<float>(buf_.begin() + static_cast<std::ptrdiff_t>(lo),
                              buf_.begin() + static_cast<std::ptrdiff_t>(hi));
  }

 private:
  std::vector<float> buf_;
  int64_t start_ = 0;
  int64_t cap_ = 16000 * 23;
};

}  // namespace engine_detail
using namespace engine_detail;  // NOLINT

/* Per-stream position state: everything Reset() puts back. Kept as one
 * value so a new field cannot be missed by Reset (the hand-written list
 * there had drifted from the fields). */
struct StreamState {
  int64_t buffer_start = 0;
  int64_t vad_fed = 0;
  int64_t committed = 0;
  int64_t last_commit_try = 0;
  int64_t last_turn_try = 0;
  int64_t turn_checked = 0;
  int64_t preroll_from = -1; /* pause start before the last turn cut */
  int64_t last_partial_sample = 0;
  double partial_cost = 0.0; /* wall of the last partial decode */
  /* latest partial decode: origin sample + (char, start sec) */
  int64_t partial_origin = -1;
  std::u32string partial_chars;
  std::vector<float> partial_times;
  bool speech_started = false;
  int64_t last_partial_start = -1; /* python _last_partial_start / _len */
  double last_partial_len = 0.0;
  /* Forced VAD cuts (python _limit_vad_segment / _vad_* fields). */
  int64_t vad_seg_from = -1;
  std::vector<int64_t> vad_cut_ends;
  bool vad_cut_watch = false;
  int64_t vad_cut_ended = -1;
  int64_t vad_last_cut = -1;
  int64_t continue_from = -1;
  int64_t vad_hard_cut = -1;
  int64_t last_span_end = 0; /* pad end of the last finalized VAD segment */
  double partial_t0 = 0.0;
  std::chrono::steady_clock::time_point partial_clock{};
};

struct Engine::Impl : StreamState {
  /* AsrConfig strings read from config=<json> (config points into these) */
  std::map<std::string, std::string> owned_config;
#if SHERPA_EMBED_ASR_HAS_SHERPA
  const SherpaOnnxVoiceActivityDetector* vad = nullptr;
  const SherpaOnnxOfflineRecognizer* recognizer = nullptr;
  /* correction: modified_beam_search with hotwords, 1 thread (its worker) */
  /* the correction's re-decode recognizer: created on first use, on the
   * text worker's side (engine creation does not wait for it) */
  const SherpaOnnxOfflineRecognizer* verify_recognizer = nullptr;
  bool verify_wanted = false;
  std::once_flag verify_once;
  /** verify_recognizer, created on the first call (nullptr when not wanted / failed). */
  const SherpaOnnxOfflineRecognizer* VerifyRecognizer();
#endif
  AsrConfig config{};
  EngineOptionsNative opt;
  std::string root, model_dir, vad_path, encoder, decoder, joiner, tokens, provider, provider_used;
  PcmRingNative ring;
  AudioConditioner conditioner;     /* before the ring (VAD, ASR, diarization) */
  std::vector<float> conditioned;   /* push buffer, reused */
  /* split mode: the VAD hears its own feed (gain, extra high-pass); samples
   * from vad_fed on, not yet given to the VAD */
  bool vad_split = false;
  std::vector<float> vad_feed, vad_pending;
  /* 10 ms energies (block end in ring samples, dBFS after the high-pass) for
   * the VAD energy check; covers the ring */
  std::deque<std::pair<int64_t, float>> energy;
  int64_t energy_dropped = 0;
  mutable std::mutex audio_stats_mu; /* conditioner stats, copied after each push for StatsSnapshot */
  AudioConditioningStats audio_stats;
  float rtf_warn = 1.2f;
  SpeakerTurnMergerNative merger;
  PunctModelNative punct;
  TermDictionaryNative dictionary;
  std::string hotwords;
  std::unordered_set<char32_t> token_chars; /* correction: ASR vocabulary */
};

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_ENGINE_IMPL_HPP_ */
