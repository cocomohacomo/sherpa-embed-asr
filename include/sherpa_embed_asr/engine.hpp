/**
 * @file engine.hpp
 * @brief Internal C++ engine: Silero VAD + JA Zipformer simulate-streaming.
 */
#ifndef SHERPA_EMBED_ASR_ENGINE_HPP_
#define SHERPA_EMBED_ASR_ENGINE_HPP_

#include "sherpa_embed_asr/asr_c_api.h"
#include "sherpa_embed_asr/diarization.hpp"
#include "sherpa_embed_asr/event_sink.hpp"
#include "sherpa_embed_asr/polish.hpp"
#include "sherpa_embed_asr/turns.hpp"
#include "sherpa_embed_asr/transcript.hpp"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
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

/* One decode: text, char start times (s, on the decoded audio's clock), the
 * decode wall and, for llm_context, the tokens. */
struct DecodedUtterance {
  std::string text;
  std::vector<float> times;
  double wall = 0.0;
  std::vector<AsrToken> tokens; /* llm_context only (start on this audio's clock) */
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
  /* diarization Embed() accounting (session window cache; PHASE21) */
  int64_t embed_calls = 0;
  int64_t embed_cache_hits = 0;
  /* Phase 21 P4: segmentation-3.0 calls vs no-change skips */
  int64_t seg_calls = 0;
  int64_t seg_skips = 0;
  /* ASR pool: threads, and wall the ordered worker spent waiting for a
   * decode after labeling (0 = the pool kept ahead) */
  int32_t pool_workers = 0;
  double pool_wait_sec = 0.0;
};

/*
 * Threads (parallel_workers != 1):
 *  - push thread (push_pcm's caller): VAD, partials, the commit policies
 *    (early / turn / sentence) and Impl's StreamState. The turn-cut search
 *    stays here because a cut moves the stream position at once; it only
 *    reads the diarizer (const) and its EmbedCache (locked).
 *  - ASR pool (pool_size_ threads): RunAsr on queued utterances, nothing else.
 *  - finalization worker: labeling (diarizer state), split / retract,
 *    EmitFinal, transcript, stats_ — under WorkLock, in stream order.
 *  - polish worker: LLM requests; events through EventSink.
 * Host calls that read worker state take WorkLock (or the published copy).
 */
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
  /** Emit ASR_EVENT_RELABEL for the session; returns the event count.
   *  num_speakers > 0: re-cluster to exactly that many speakers. */
  int32_t Relabel(int32_t num_speakers = 0);
  /** Phase 19 transcript export (json | srt | vtt | txt). */
  bool ExportTranscript(const std::string& fmt, std::string* out) const;
  void ClearTranscript();
  /** New meeting: forget the speakers (prototypes, numbering, history),
   *  the transcript and the open turns (python reset_diarization). Waits
   *  for queued finals first. */
  bool ResetDiarization();
  /** Async finalization (parallel_workers != 1): wait until every queued
   *  utterance is emitted; false when one failed (sticky until Reset). */
  bool Drain();
  /** Audio (s) handed to the finalization worker, not yet emitted. */
  double PendingSeconds();
  /** Held while finals are made (worker or caller thread): the C ABI takes
   *  it to read state the worker writes (stats, speaker count). */
  std::unique_lock<std::recursive_mutex> WorkLock() const {
    return std::unique_lock<std::recursive_mutex>(work_mu_);
  }
  bool Reset();
  /* asr_engine_set_options: run-time partial cadence only. */
  bool SetRuntimeOptions(const char* options);

  void SetDiarizationSoftCap(int32_t max_prototypes);
  int32_t DiarizationSpeakerCount() const;
  bool VoiceprintAvailable() const;
  int32_t LabelSpeaker(double t0, double t1, const char* speaker_id,
                       const char* display_name);
  int32_t RejectSpeaker(double t0, double t1, const char* speaker_id);
  int32_t UnlabelSpeaker(double t0, double t1);
  std::string VoiceprintSuggestJson(int32_t k) const;
  bool SaveVoiceprint(const std::string& path);
  std::string VoiceprintProfilesJson() const;
  int32_t EnrollSpeaker(const float* samples, int32_t n,
                        const char* speaker_id, const char* display_name);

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

  /** Thread-safe: a per-thread copy, valid until this thread's next call. */
  const char* LastError() const;
  /** Any thread (C ABI guard, worker failures, API calls). */
  void SetLastError(std::string message);
  /** True on the thread that is inside this engine's event callback. */
  bool InCallback() const;
  /** Init succeeded (models loaded); false keeps last_error. */
  bool Ready() const { return ready_; }
  /** Warnings collected by Init (missing optional models, ...). */
  const std::string& InitWarnings() const { return init_warnings_; }
  const EngineStats& Stats() const { return stats_; }
  double Rtf() const;
  /** Stats for another thread: live when no final is being made (or on
   *  the thread making it), else the copy published after the last
   *  utterance — never waits for the finalization worker. */
  EngineStats StatsSnapshot() const;
  /** llm_session record (JSON; python StreamingAsr.llm_session). */
  std::string LlmSessionJson() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  mutable std::mutex error_mu_;
  std::string last_error_;
  bool ready_ = false;
  std::string init_warnings_;
  EngineStats stats_;
  int64_t llm_final_id_ = 0; /* llm_context ids (python _final_id; not reset) */
  /* Async finalization (python _ParallelFinalizer, parallel_workers != 1):
   * one worker thread makes the finals in stream order; push_pcm only runs
   * the VAD / partials and queues the utterance audio. Events of finals
   * then come from the worker thread. */
  struct PreDecode;
  struct FinalJob {
    std::shared_ptr<const std::vector<float>> audio;
    double audio_t0 = 0, speech_t0 = 0, speech_t1 = 0;
    bool cut_end = false;
    /* whole-utterance decode started by the ASR pool when the job was
     * queued (null: decoded inside FinalizeAudio as before) */
    std::shared_ptr<PreDecode> pre;
  };
  bool async_ = false;
  /* ASR pool (python _ParallelFinalizer stage B): pool_size_ threads decode
   * queued utterances ahead; worker_ labels and emits them in stream order
   * (stages C/E), waiting for an utterance's decode only when it needs it. */
  int32_t pool_size_ = 0;
  std::vector<std::thread> asr_pool_;
  std::deque<std::shared_ptr<PreDecode>> asr_q_;  /* guarded by q_mu_ */
  std::condition_variable asr_cv_;
  void AsrPoolMain();
  std::thread worker_;
  std::mutex q_mu_;
  std::condition_variable q_cv_;
  std::deque<FinalJob> jobs_;
  int32_t inflight_ = 0;      /* queued + running */
  int64_t inflight_samples_ = 0;
  bool stop_ = false;
  std::string worker_error_;  /* first failure (sticky until Reset) */
  mutable std::recursive_mutex work_mu_;
  mutable std::mutex stats_mu_;
  EngineStats published_;      /* stats_ after the last utterance */
  int32_t speakers_pub_ = 0;   /* speaker count after the last utterance */
  void PublishStats();
  void WorkerMain();
  void StopWorker();
  bool WorkerFailed();
  EventSink sink_;
  std::unique_ptr<OnlineSpeakerClusterer> diarizer_;
  std::mutex polish_mu_;           /* polish_ creation (lazy, any thread) */
  std::unique_ptr<PolishRuntime> polish_;
  std::string last_polish_text_;  /* backing store for async event text */
  std::string last_polish_error_;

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
                     double speech_t0, double speech_t1, bool cut_end = false,
                     PreDecode* pre = nullptr);
  using Decoded = DecodedUtterance;
  struct PreDecode {
    std::shared_ptr<const std::vector<float>> audio;
    Decoded whole;
    std::exception_ptr error;
    bool done = false;
    std::mutex mu;
    std::condition_variable cv;
    /* The result (rethrows the decode's exception). */
    const Decoded& Wait();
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
  void FillIdentity(AsrEvent* ev, double t0, double t1, const std::string& spk);
  std::string ev_spk_status_;
  std::string ev_spk_assign_;
  std::string ev_spk_name_;
  std::string ev_spk_cands_;
};

}  // namespace sherpa_embed_asr

#endif  /* SHERPA_EMBED_ASR_ENGINE_HPP_ */
