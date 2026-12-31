/**
 * @file engine_impl.hpp
 * @brief Engine internals shared by engine.cpp (init / API), engine_stream.cpp
 *        (VAD, partials, commits) and engine_finalize.cpp (decode, labeling,
 *        events) — REFACTOR A1. Internal; not installed.
 */
#ifndef SHERPA_EMBED_ASR_ENGINE_IMPL_HPP_
#define SHERPA_EMBED_ASR_ENGINE_IMPL_HPP_

#include "sherpa_embed_asr/audio_conditioning.hpp"
#include "sherpa_embed_asr/engine.hpp"
#include "path_util.hpp"
#include "sherpa_embed_asr/install_root.hpp"
#include "sherpa_embed_asr/config.hpp"
#include "engine_options.hpp"
#include "finalize_split.hpp"
#include "stream_cuts.hpp"
#include "aux_iva.hpp"
#include "crosstalk.hpp"
#include "input_resampler.hpp"
#include "mix_polarity.hpp"
#include "channel_speakers.hpp"
#include "llm_context.hpp"
#include "asr_model.hpp"
#include "sherpa_embed_asr/textpost.hpp"
#include "sherpa_embed_asr/voiceprint.hpp"
#include "session_audio.hpp"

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
#include <memory>
#include <unordered_set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>

#if SHERPA_EMBED_ASR_HAS_SHERPA
#include "sherpa-onnx/c-api/c-api.h"
#endif

namespace sherpa_embed_asr {
/** samples as they are when all are in [-1, 1]; else a repaired copy in *copy (NaN / Inf -> 0, beyond
 * +-1 -> +-1) and *repaired + 1. */
const float* RepairSamples(const float* samples, int32_t n, std::vector<float>* copy, std::atomic<int64_t>* repaired);

namespace engine_detail {

constexpr int32_t kSampleRate = 16000;
constexpr int32_t kVadWindow = 512;
constexpr const char* kDefaultProvider = "cpu"; /* the only provider */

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
  /* at least two VAD windows: PushChannel feeds pieces
   * of up to Capacity() / 2 and the VAD reads whole windows */
  void SetCapacity(int64_t cap) { cap_ = std::max<int64_t>(2 * kVadWindow, cap); }
  int64_t Start() const { return start_; }
  int64_t Capacity() const { return cap_; }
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
  /* the whole of [a, b) is held (a View / Slice of it is not clipped) */
  bool Holds(int64_t a, int64_t b) const { return a >= start_ && b <= End() && a <= b; }
  std::vector<float> Slice(int64_t a, int64_t b) const {
    size_t n = 0;
    const float* p = View(a, b, &n);
    return p ? std::vector<float>(p, p + n) : std::vector<float>();
  }
  /* [a, b) clipped to what the ring holds, as Slice, without a copy: valid
   * until the next Append / Clear (nullptr, *n = 0 when nothing is held) */
  const float* View(int64_t a, int64_t b, size_t* n) const {
    const int64_t lo = std::max(a, start_) - start_;
    const int64_t hi = std::min(b, End()) - start_;
    *n = hi > lo ? static_cast<size_t>(hi - lo) : 0;
    return *n ? buf_.data() + lo : nullptr;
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
  /* FeedVad: muted windows in a row, the last ones not given to the VAD yet,
   * and the samples it never got (added to its segment starts) */
  int32_t vad_muted = 0;
  int64_t vad_skipped = 0;
  std::vector<float> vad_held;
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
  double partial_t0 = 0.0;
  std::chrono::steady_clock::time_point partial_clock{};
};

/* Own-voice gate of one channel (input_mode=separate): 10 ms frames. The
 * channel passes while Impl::gate_det (OwnVoiceDetector, margin
 * channel_gate_db, 300 ms envelope) says it carries its own speaker (+
 * channel_hold_sec, 30 ms ramps); else it is muted before the VAD and the
 * recognizer. */
struct ChannelGate {
  static constexpr int32_t kFrame = 160;   /* 10 ms */
  static constexpr int32_t kEnvFrames = 31; /* 300 ms (+ this frame) */
  std::vector<float> pending;              /* samples short of a frame */
  int64_t frames = 0;                      /* frames processed this stream */
  int32_t hold = 0;
  float gain = 0.f;
  uint32_t dither = 22222u;
  /* per-frame history for the own-voice share of a final (FinalizeSpan) */
  int64_t hist_from = 0;
  std::vector<float> hist_db;
  std::vector<uint8_t> hist_own;
  std::vector<uint8_t> hist_open; /* 1 = something of the input passed */
  /** Whether samples [a, b) are known to be the gate's dither only. */
  bool Muted(int64_t a, int64_t b) const {
    const int64_t f0 = a / kFrame - hist_from, f1 = (b + kFrame - 1) / kFrame - hist_from;
    if (f0 < 0 || f1 > static_cast<int64_t>(hist_open.size())) return false;
    for (int64_t f = f0; f < f1; ++f)
      if (hist_open[static_cast<size_t>(f)]) return false;
    return true;
  }
  void Clear() { *this = ChannelGate{}; }
  /** Own-voice share over frames [a, b) among those above -55 dB; -1 = no such frame. */
  double Share(int64_t a, int64_t b) const {
    int32_t loud = 0, own = 0;
    for (int64_t f = std::max(a, hist_from); f < b && f - hist_from < static_cast<int64_t>(hist_db.size()); ++f) {
      const size_t i = static_cast<size_t>(f - hist_from);
      if (hist_db[i] > -55.f) {
        ++loud;
        own += hist_own[i];
      }
    }
    return loud ? static_cast<double>(own) / loud : -1.0;
  }
};

/* One input channel (docs/MULTICHANNEL_PLAN.md stage 1): its position state,
 * conditioner, ring and VAD. A single microphone is channel 0; the
 * recognizer, queue, diarizer, transcript and hotwords stay shared. */
struct ChannelState : StreamState {
  int64_t covered = 0;   /* end of the last job's audio: what lies between it and the next job is in no final */
  bool rescuing = false; /* a rescue job is being made (no rescue inside it) */
#if SHERPA_EMBED_ASR_HAS_SHERPA
  const SherpaOnnxVoiceActivityDetector* vad = nullptr;
#endif
  PcmRingNative ring;
  AudioConditioner conditioner;     /* before the ring (VAD, ASR, diarization) */
  std::vector<float> conditioned;   /* push buffer, reused */
  std::vector<float> sanitized;     /* a pushed chunk with NaN / Inf / out-of-range samples, repaired */
  /* split mode: the VAD hears its own feed (gain, extra high-pass); samples
   * from vad_fed on, not yet given to the VAD */
  bool vad_split = false;
  std::vector<float> vad_feed, vad_pending;
  AudioConditioningStats audio_stats; /* copied after each push (Impl::audio_stats_mu) */
  /* input_mode=separate (docs/MULTICHANNEL_PLAN.md): the channel's number
   * and speaker id; -1 = the single-channel path (no channel speaker) */
  int32_t index = -1;
  std::string speaker;
  bool fixed_speaker = false; /* the speaker is the channel even with channel_diarization */
  ChannelGate gate;
  ChannelState() = default;
  ChannelState(const ChannelState&) = delete;
  ChannelState& operator=(const ChannelState&) = delete;
  ~ChannelState() {
#if SHERPA_EMBED_ASR_HAS_SHERPA
    if (vad) SherpaOnnxDestroyVoiceActivityDetector(vad);
#endif
  }
};

/* The final being made on this thread (FinalizeAudio): a decode of the
 * whole job (RunAsr) finds the audio before it. */
struct FinalContext {
  const float* audio = nullptr;
  int32_t n = 0;
  const std::vector<float>* before = nullptr;
};
FinalContext& CurrentFinal();
/* RMS of the loudest 20 ms frame (is there sound at all) */
double LoudestFrameRms(const float* audio, int32_t n);

/* seconds without a VAD segment before the gap is looked at (Engine::RescueGap) */
inline constexpr double kFaintScanSec = 8.0;
inline constexpr double kFaintMinSec = 1.5; /* shorter ones are the end of the utterance before, or noise */
/* What the recognizer makes of music and noise alone is one or two characters
 * or a set phrase it is not sure of (mean log-probability -0.86 and lower);
 * speech read through the music is longer and surer (docs/BGM.md). */
inline constexpr size_t kFaintMinChars = 5;
inline constexpr double kFaintMinLogprob = -0.7;
inline constexpr double kFaintPieceSec = 7.0; /* a voice still open there is decoded in pieces */

struct Engine::Impl {
  Impl() { channels.push_back(std::make_unique<ChannelState>()); }
  ~Impl() {
#if SHERPA_EMBED_ASR_HAS_SHERPA
    if (faint_vad) SherpaOnnxDestroyVoiceActivityDetector(faint_vad);
#endif
  }
  std::vector<std::unique_ptr<ChannelState>> channels;
  /* what Init gave channel 0, for the channels input_mode=separate adds */
  bool separate = false;            /* channels set up by the first PushChannels */
  /* what every channel starts with (Init; InitChannel) */
  AudioConditioningParams cond_params;
  bool cond_on = false;
  bool vad_split = false;           /* split mode: the VAD hears its own feed */
  int64_t ring_capacity = 0;
  std::vector<float> mix_buf;       /* input_mode=mix: the channels' mean */
  MixPolarity polarity;             /* ... with the channels in opposite phase turned over */
  /* pushed audio not at 16 kHz (option input_sample_rate): one converter per
   * channel, made at the stream's first push */
  int32_t input_rate = InputResampler::kOutRate;
  std::shared_ptr<const InputResampler::Filter> resample_filter;
  std::vector<InputResampler> resamplers;
  std::vector<std::vector<float>> resampled;
  std::vector<std::vector<float>> gated; /* separate: gated output per channel, reused */
  /* input_mode=auto: the stream's first seconds, held until mix / separate
   * is decided (docs/MULTICHANNEL_PLAN.md stage 3), then replayed */
  std::string auto_mode;            /* "" undecided, "mix", "separate" */
  std::vector<std::vector<float>> auto_buf;
  std::vector<std::vector<float>> sanitized; /* PushChannels: per channel, a repaired chunk */
  size_t auto_checked = 0;          /* buffer length at the last check */
  /* under audio_stats_mu (StatsSnapshot) */
  int32_t input_channels = 1, input_inverted = 0;
  const char* input_mode_used = "";
  double input_level_diff_db = 0.0, input_coherence = 0.0, input_lag_ms = 0.0;
  /* relabel_changed_only: the speaker and name last sent for a piece (WorkLock) */
  std::map<SpeakerBook::Key, std::pair<std::string, std::string>> relabel_told;
  ChannelSpeakerBook channel_speakers; /* input_mode=separate speakers (WorkLock) */
  CrosstalkCanceller xtc;           /* separate + channel_xtc */
  /* input_mode=array: two microphones a few cm apart -> online AuxIVA ->
   * two outputs on the separate path (no xtc), speakers by voice */
  OnlineAuxIva iva;
  bool by_voice = false;            /* the channel streams' speakers come from diarization */
  std::vector<std::vector<float>> iva_out;
  OwnVoiceDetector gate_det;        /* the gate's own-voice decisions (after xtc) */
  std::vector<std::vector<float>> xtc_out;
#if SHERPA_EMBED_ASR_HAS_SHERPA
  std::string vad_model_native; /* NativeModelPath(vad_path): vad_config points into it */
  SherpaOnnxVadModelConfig vad_config{};
  float vad_buffer_sec = 30.f;
  const SherpaOnnxVoiceActivityDetector* faint_vad = nullptr; /* Engine::FaintVoice, on first use */
#endif
  /** A channel's VAD (new), ring and conditioner as Init configured them. */
  bool InitChannel(ChannelState& c);
  ChannelState& Ch(size_t i) { return *channels[i]; }
  const ChannelState& Ch(size_t i) const { return *channels[i]; }
  /* AsrConfig strings read from config=<json> (config points into these) */
  std::map<std::string, std::string> owned_config;
#if SHERPA_EMBED_ASR_HAS_SHERPA
  /* The recognizer finals decode with. Shared so a swap (greedy -> beam search
   * when the host adds hotwords during the session) never frees one a
   * worker is decoding with. Read with Asr(). */
  std::shared_ptr<const AsrRecognizer> asr;
  bool asr_beam = false;          /* asr runs modified_beam_search (hotwords work) */
  bool asr_building = false;      /* a beam-search recognizer is being made */
  std::thread asr_builder;
  std::string asr_provider;       /* what Init used, for a rebuild */
  int32_t asr_threads = 2;
  bool asr_debug = false;
  /* hotwords: dictionary (Init) + live terms (asr_engine_set_hotwords) */
  std::string dict_hotwords;
  std::vector<std::string> live_terms, live_rejected;
  std::map<std::string, double> learned_scores; /* strength of terms learned from edits */
  std::string live_hotwords, live_hotwords_corr; /* sherpa lines (finals / correction re-decode) */
  std::shared_ptr<const AsrRecognizer> Asr(std::string* hotwords) {
    std::lock_guard<std::mutex> lock(asr_mu);
    if (hotwords) {
      *hotwords = asr_beam ? dict_hotwords : std::string();
      if (asr_beam && !live_hotwords.empty()) *hotwords += (hotwords->empty() ? "" : "\n") + live_hotwords;
    }
    return asr;
  }
  std::shared_ptr<const AsrRecognizer> CreateAsr(const std::string& provider_name, bool beam) const;
  /* correction: modified_beam_search with hotwords, 1 thread (its worker) */
  /* the correction's re-decode recognizer: created on first use, on the
   * text worker's side (engine creation does not wait for it) */
  std::shared_ptr<const AsrRecognizer> verify_recognizer;
  bool verify_wanted = false;
  bool verify_made = false; /* (asr_mu) once made, the re-decodes keep it */
  std::once_flag verify_once;
  /** verify_recognizer, created on the first call (nullptr when not wanted / failed). */
  std::shared_ptr<const AsrRecognizer> VerifyRecognizer();
#endif
  AsrConfig config{};
  EngineOptionsNative opt;
  std::string root, model_dir, vad_path, provider, provider_used;
  TransducerFiles asr_files; /* the main model (asr_model.hpp) */
  /* language profiles (docs/MULTILINGUAL.md): another Zipformer and the
   * post-processing set of its language; the main model is `language` */
  struct LangModel {
    std::string lang;
    TransducerFiles files;
    bool sentence_case = false, period = false; /* the post-processing set */
#if SHERPA_EMBED_ASR_HAS_SHERPA
    std::shared_ptr<const AsrRecognizer> rec;
#endif
  };
  std::vector<LangModel> langs;
  LangModel main_lang;
  const LangModel& LangOf(const std::string& l) const {
    for (const auto& x : langs)
      if (x.lang == l) return x;
    return main_lang;
  }
  mutable std::mutex audio_stats_mu; /* channels' conditioner stats, for StatsSnapshot */
  SessionAudio session_audio{kSampleRate}; /* option session_audio (docs/STORAGE.md) */
  float rtf_warn = 1.2f;
  SpeakerTurnMergerNative merger;
  PunctModelNative punct;
  /* read under asr_mu as a snapshot (a settings import swaps it on the host
   * thread); never null */
  std::shared_ptr<const TermDictionaryNative> dictionary = std::make_shared<const TermDictionaryNative>();
  std::string hotwords; /* dictionary hotwords of Init (dict_hotwords keeps them) */
  mutable std::mutex asr_mu;
  std::unordered_set<char32_t> token_chars; /* correction: ASR vocabulary */
};

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_ENGINE_IMPL_HPP_ */
