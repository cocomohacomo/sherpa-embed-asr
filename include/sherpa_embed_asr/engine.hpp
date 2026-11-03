/**
 * @file engine.hpp
 * @brief Internal C++ engine: Silero VAD + JA Zipformer simulate-streaming.
 */
#ifndef SHERPA_EMBED_ASR_ENGINE_HPP_
#define SHERPA_EMBED_ASR_ENGINE_HPP_

#include "sherpa_embed_asr/asr_c_api.h"
#include "sherpa_embed_asr/diarization.hpp"
#include "sherpa_embed_asr/polish.hpp"
#include "sherpa_embed_asr/turns.hpp"
#include "sherpa_embed_asr/transcript.hpp"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace sherpa_embed_asr {

struct TurnEventNative;

/* One decoder token for the LLM interface: text, start (s, on the decoded
 * audio's clock), log-prob (when the sherpa C API gives ys_log_probs). */
struct AsrToken {
  std::string text;
  double t = 0.0;
  bool has_logprob = false;
  double logprob = 0.0;
};

struct EngineStats {
  double audio_sec_total = 0.0;
  double wall_sec_total = 0.0;
  int64_t segment_count = 0;
  double last_rtf = 0.0;
  std::string provider_used;
  bool fell_back_to_cpu = false;
  /* stage wall times (python RtfAccumulator.diarization_wall_sec / ...) */
  double diarization_wall_sec = 0.0;
  double punctuation_wall_sec = 0.0;
};

class Engine {
 public:
  Engine();
  ~Engine();

  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  bool Init(const AsrConfig& config, const char* options = nullptr);
  void SetCallback(AsrEventCallback callback, void* user_data);
  bool PushPcm(const float* samples, int32_t num_samples);
  bool Flush();
  /** Emit ASR_EVENT_RELABEL for the session; returns the event count. */
  int32_t Relabel();
  /** Phase 19 transcript export (json | srt | vtt | txt). */
  bool ExportTranscript(const std::string& fmt, std::string* out) const;
  void ClearTranscript() { transcript_.Clear(); }
  bool Reset();
  /* asr_engine_set_options: run-time partial cadence only. */
  bool SetRuntimeOptions(const char* options);

  void SetDiarizationSoftCap(int32_t max_prototypes);
  int32_t DiarizationSpeakerCount() const;

  bool RequestPolish(AsrPolishLevel level,
                     const char* text,
                     double t0_sec,
                     double t1_sec);
  void EmitPolished(AsrPolishLevel level,
                    const std::string& text,
                    const std::string& original,
                    double t0_sec,
                    double t1_sec,
                    const std::string& error);

  const char* LastError() const { return last_error_.c_str(); }
  /** C ABI guard: record a native exception for asr_engine_last_error(). */
  void SetLastError(std::string message) { last_error_ = std::move(message); }
  const EngineStats& Stats() const { return stats_; }
  double Rtf() const;
  /** llm_session record (JSON; python StreamingAsr.llm_session). */
  std::string LlmSessionJson() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  std::string last_error_;
  EngineStats stats_;
  int64_t llm_final_id_ = 0; /* llm_context ids (python _final_id; not reset) */
  AsrEventCallback callback_ = nullptr;
  void* user_data_ = nullptr;
  std::mutex emit_mu_;
  std::unique_ptr<OnlineSpeakerClusterer> diarizer_;
  std::unique_ptr<PolishRuntime> polish_;
  std::string last_polish_text_;  /* backing store for async event text */

  void Emit(const AsrEvent& event);
  void EmitRelabel(const std::vector<RelabelSegment>& segs, bool final_batch);
  TranscriptNative transcript_;
  void DecodePartial(const std::vector<float>& pcm, double t0, double t1, int64_t origin);
  void MaybeSentenceCommit(int64_t end);
  void MaybeTurnCommit(int64_t end);
  int64_t TakePreroll(int64_t start);
  /* cut_end: the utterance stops at a commit cut (speech continues), not a
   * pause — no forced sentence-end mark (python _finalize_span cut_end). */
  void FinalizeSpan(int64_t core_start, int64_t core_end, int64_t pad_start,
                    int64_t pad_end, const std::vector<float>* fallback,
                    bool cut_end = false);
  void FinalizeAudio(const std::vector<float>& audio, double audio_t0,
                     double speech_t0, double speech_t1, bool cut_end = false);
  struct Decoded {
    std::string text;
    std::vector<float> times;
    double wall = 0.0;
    std::vector<AsrToken> tokens; /* llm_context only (start on this audio's clock) */
  };
  void EmitFinal(const float* audio, int32_t n, double t0, double t1,
                 double speech_t0, double speech_t1, const std::string& spk,
                 const std::vector<OverlapRange>& overlaps, double base_t0,
                 int32_t speaker_count, const Decoded* pre = nullptr,
                 bool cut_end = false);
  /* tokens: decoder tokens for llm_context (empty when the text was
   * dropped or the model gives no timestamps). */
  std::string RunAsr(const float* audio, int32_t n, double* wall_sec,
                     std::vector<float>* char_times = nullptr,
                     std::vector<AsrToken>* tokens = nullptr);
  void MaybeEarlyCommit(int64_t end);
  /* Forced VAD cut at max_speech_sec (python _limit_vad_segment). */
  void LimitVadSegment(bool detected);
  bool ContinuesAcrossVadCut() const;
  void EmitTurns(const std::vector<TurnEventNative>& evs);
};

}  // namespace sherpa_embed_asr

#endif  /* SHERPA_EMBED_ASR_ENGINE_HPP_ */
