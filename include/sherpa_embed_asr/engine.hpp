/**
 * @file engine.hpp
 * @brief Internal C++ engine: Silero VAD + JA Zipformer simulate-streaming.
 */
#ifndef SHERPA_EMBED_ASR_ENGINE_HPP_
#define SHERPA_EMBED_ASR_ENGINE_HPP_

#include "sherpa_embed_asr/asr_c_api.h"
#include "sherpa_embed_asr/correction.hpp"
#include "sherpa_embed_asr/decoded.hpp"
#include "sherpa_embed_asr/diarization.hpp"
#include "sherpa_embed_asr/finalize_queue.hpp"
#include "sherpa_embed_asr/event_sink.hpp"
#include "sherpa_embed_asr/textpost.hpp"
#include "sherpa_embed_asr/turns.hpp"
#include "sherpa_embed_asr/transcript.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <map>
#include <memory>
#include <cstdio>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace sherpa_embed_asr {

struct TurnEventNative;
struct ChannelState; /* one input channel (engine_impl.hpp) */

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
  /* context correction (docs/LIGHT_CORRECTION.md) */
  int64_t correction_pending = 0;   /* finals queued or in work */
  int64_t correction_applied = 0;
  int64_t correction_suggested = 0;
  int64_t language_decodes = 0;    /* finals decoded by another language's model too */
  int64_t head_restores = 0;
  int64_t session_audio_dropped = 0; /* session audio samples not kept (past what a saved session holds, ~35 h at 16 kHz) */
  int64_t span_head_lost = 0;
  int64_t mix_cancelled = 0;       /* input_mode=mix samples whose channels cancelled out (opposite phase) */      /* samples of an utterance's core trimmed off a final: the ring no longer held them (should stay 0) */
  double vad_skipped_sec = 0.0;    /* input_mode=separate: muted audio of all channels the VAD was not run on */
  int64_t vad_zero_padded = 0;     /* VAD windows padded with zeros: audio trimmed before the VAD read it (should stay 0) */
  int64_t input_repaired = 0;      /* pushed chunks with NaN / Inf / samples beyond +-1, repaired */       /* dropped heads decoded alone (asr_head_gap_sec) */
  double correction_wall_sec = 0.0; /* worker wall, off the ASR path */
  int64_t seibunka_normalized = 0;  /* finals given their 正文 */
  double correction_cpu_sec = 0.0;  /* worker CPU (its wall includes waiting at idle priority) */
  int32_t seibunka_active = 0;      /* 正文化 runs (kana-kanji table + n-gram found) */
  int32_t session_terms = 0;        /* keywords fed back now (correction_session_terms) */
  int32_t seibunka_ranker = 0;      /* the n-gram is mixed with the BiGRU ranker */
  int32_t correction_active = 0;    /* context correction runs */
  /* input conditioning (docs/AUDIO_CONDITIONING.md): measured on the input */
  int32_t audio_conditioning = 0;
  double audio_gain_db = 0.0;
  double audio_speech_dbfs = -90.0;
  double audio_noise_dbfs = -90.0;
  double audio_hum_hz = 0.0;
  int64_t audio_clipped = 0;
  /* multichannel input (docs/MULTICHANNEL_PLAN.md): channels of the stream,
   * the mode in use ("" until input_mode=auto decided), the measures auto
   * decided on */
  int32_t input_channels = 1;
  int32_t input_inverted = 0;       /* mix: channels turned over (opposite phase to channel 0) */
  int32_t input_sample_rate = 16000; /* of the pushed audio */
  const char* input_mode_used = "";
  double input_level_diff_db = 0.0;
  double input_coherence = 0.0;
  double input_lag_ms = 0.0;        /* median arrival-time difference of the loudest two channels */
  double init_total_sec = 0.0;      /* engine creation (docs/WEAKNESS_FIXES.md §1) */
  double init_asr_sec = 0.0;        /* ... the recognizer + VAD */
  double init_diarization_sec = 0.0; /* ... diarization models (parallel) */
  double init_text_sec = 0.0;       /* ... text worker: 正文化 table, n-gram, ranker (parallel) */
  /* B13: event times on the session axis; where the current stream starts on it */
  int32_t continuous_time = 0;
  double stream_offset_sec = 0.0;
  int64_t text_degraded = 0;        /* finals whose correction was skipped under backlog (正文化 kept) */
  double text_latency_max_sec = 0.0;  /* Final -> NORMALIZED / CORRECTION (text worker) */
  double text_latency_mean_sec = 0.0;
  int32_t diarization_active = 0;
  const char* punct_model = "";     /* "loglinear+gru" / "loglinear" / "gru" / "count" / "rule" / "off" */
  /* Phase 21 P4: segmentation-3.0 calls vs no-change skips */
  int64_t seg_calls = 0;
  int64_t seg_skips = 0;
  /* ASR pool: threads, and wall the ordered worker spent waiting for a
   * decode after labeling (0 = the pool kept ahead) */
  int32_t pool_workers = 0;
  double pool_wait_sec = 0.0;
  /* added last: the members above keep their offsets */
  int32_t pool_asr_threads = 0; /* ORT threads per pooled decode (pool_workers x this = decode threads) */
  /* relabel past its bounds (OnlineSpeakerClusterer::RelabelRecordForced ...) */
  int64_t relabel_record_forced = 0;              /* pieces joined below the micro threshold when recorded (cap reached) */
  int64_t relabel_consensus_candidate_forced = 0; /* the same while building consensus candidate runs (per relabel, not the output) */
  int64_t relabel_consensus_skipped = 0;          /* consensus relabels that kept the base run (too many atoms) */
};

/*
 * Threads (parallel_workers != 1):
 *  - push thread (push_pcm's caller): VAD, partials, the commit policies
 *    (early / turn / sentence) and the channels' state (ChannelState). The turn-cut search
 *    stays here because a cut moves the stream position at once; it only
 *    reads the diarizer (const) and its EmbedCache (locked).
 *  - ASR pool (pool_size_ threads): RunAsr on queued utterances, nothing else.
 *  - finalization worker: labeling (diarizer state), split / retract,
 *    EmitFinal, transcript, stats_ — under WorkLock, in stream order.
 *  - text worker: 正文化 / context correction / llm_context; events through EventSink.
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
  /** Samples at the input rate (option input_sample_rate, else
   *  AsrConfig.sample_rate); other rates than 16 kHz are converted here. */
  bool PushPcm(const float* samples, int32_t num_samples);
  /** n_ch time-aligned channels of n samples each (docs/MULTICHANNEL_PLAN.md).
   *  input_mode=mix (default): their mean goes through PushPcm. separate:
   *  one microphone per speaker; each channel is gated to its own speaker
   *  and transcribed on its own (speaker id = channel). The channel count
   *  is fixed by the first call until Reset; at most kMaxInputChannels. */
  static constexpr int32_t kMaxInputChannels = 64;
  bool PushChannels(const float* const* channels, int32_t n_ch, int32_t n);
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
  /* asr_engine_set_options: the partial cadence; input_mode between streams;
   * channel_xtc and channel_fixed_speakers from the next stream. */
  bool SetRuntimeOptions(const char* options);
  /** ASR_OK when input_mode may become @p mode now, else why not. */
  int32_t InputModeError(const std::string& mode) const;

  void SetDiarizationSoftCap(int32_t max_prototypes);
  int32_t DiarizationSpeakerCount() const;
  bool VoiceprintAvailable() const;
  int32_t LabelSpeaker(double t0, double t1, const char* speaker_id,
                       const char* display_name);
  int32_t RejectSpeaker(double t0, double t1, const char* speaker_id);
  int32_t UnlabelSpeaker(double t0, double t1);
  std::string VoiceprintSuggestJson(int32_t k) const;
  /* user feedback on speakers (docs/REALTIME_FEEDBACK.md); -1 + last error */
  int32_t MergeSpeakers(const char* from, const char* into);
  int32_t MoveSegment(double t0, double t1, const char* speaker_id, std::string* new_id);
  /** diarization_deferred: pieces worth asking about (JSON, see the C API). */
  std::string LabelRequestsJson(int32_t k, double min_sec);
  int32_t RenameSpeaker(const char* speaker_id, const char* display_name);
  std::string SpeakersJson() const;
  /* homophone choices (docs/HOMOPHONE.md) */
  std::string HomophonesJson();
  std::string HomophoneEvidence();
  int32_t AddHomophoneEvidence(const char* lines);
  /** Replace the user's homophone evidence (settings pack). -1 when the text stages are off. */
  int32_t ReplaceHomophoneEvidence(const char* lines);
  bool TextStagesOn() const { return correction_ != nullptr; }
  int32_t ChooseHomophone(int64_t choice_id, const char* text);
  /* live hotwords (docs/REALTIME_FEEDBACK.md): replace the session's list;
   * the number of terms the recognizer can spell, -1 + last error */
  int32_t SetHotwords(const char* terms);
  std::string HotwordsJson() const;
  /* the user's edit of a final: transcript + (learn) the new words as live
   * hotwords. Terms added -> *added; -1 when no final overlaps. */
  int32_t EditFinal(double t0, double t1, const char* text, bool learn, std::vector<std::string>* added);
  bool SaveVoiceprint(const std::string& path);
  bool DeleteVoiceprint(const std::string& speaker_id);
  /** Read voiceprint_store again (changed through asr_voiceprint_db_*). */
  bool ReloadVoiceprint();
  std::string VoiceprintProfilesJson() const;
  int32_t EnrollSpeaker(const float* samples, int32_t n,
                        const char* speaker_id, const char* display_name);
  /* Storage (docs/STORAGE.md). The user data folder (option user_dir, env
   * SHERPA_EMBED_ASR_USER_DIR, else the platform's); a relative user-data
   * path (voiceprint store, settings pack, saved session) is under it. */
  std::string UserDir() const;
  std::string UserPath(const std::string& path) const;
  /* Settings pack SEASET01 (docs/SETTINGS_PACK.md); a passphrase seals it portably. */
  bool ExportSettingsPack(const std::string& path, int32_t flags, const std::string& passphrase = {});
  bool ImportSettingsPack(const std::string& path, int32_t flags, const std::string& passphrase = {});
  /* Saved session SEASES01: the transcript so far, the speakers (with their
   * voice features), the recorded audio (session_audio) and the settings;
   * sealed (passphrase, else the device key). Import needs no open stream:
   * the next stream continues the session. flags: ASR_SESSION_*. */
  bool ExportSession(const std::string& path, int32_t flags, const std::string& passphrase = {});
  bool ImportSession(const std::string& path, int32_t flags, const std::string& passphrase = {});
  /* the recorded session audio as one 16 kHz mono WAV on the session axis */
  bool SaveSessionAudio(const std::string& path);
  double SessionAudioSeconds() const;
  std::map<std::string, std::string> OptionsDump() const;
  std::string DictionaryJson() const;
  std::string HotwordsText() const;
  std::string ExportVoiceprintBytes(std::string* err) const;
  bool ImportVoiceprintBytes(const std::string& bytes, std::string* err);
  /** True when bytes are a voiceprint store this engine can load. Does not change it. */
  bool ProbeVoiceprintBytes(const std::string& bytes, std::string* err) const;
  bool ReplaceDictionary(const std::string& json, std::string* err);
  bool ApplySpeakersJson(const std::string& json, std::string* warn);
  /** Apply runtime keys. False on bad JSON or a set_options failure (*warn).
   *  Keys that need a new engine are listed in *warn; the call still returns true. */
  bool NoteImportedOptions(const std::string& options_json, std::string* warn);

  /** CorrectionRuntime result (its worker thread): ASR_EVENT_CORRECTION;
   *  an applied one also replaces the final in the transcript. */
  void EmitCorrection(const CorrectionResult& r);

  /** Thread-safe: a per-thread copy, valid until this thread's next call. */
  const char* LastError() const;
  /** Any thread (C ABI guard, worker failures, API calls). The code is the
   *  one the failing layer noted on this thread (error_code.hpp), else
   *  ASR_ERR_FAILED; an empty message is success (ASR_OK). */
  void SetLastError(std::string message);
  /** ... with this AsrErrorCode (ASR_OK for a warning after success). */
  void SetLastError(std::string message, int32_t code);
  int32_t LastErrorCode() const;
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
  int32_t last_error_code_ = 0; /* AsrErrorCode of last_error_ */
  bool ready_ = false;
  std::string init_warnings_;
  std::string imported_options_json_; /* last SEASET01 options.json (host recreate) */
  /* engine creation, seconds: total, the recognizer (+ VAD), diarization
   * models, text worker (the last two in parallel with the recognizer) */
  double init_total_sec_ = 0.0, init_asr_sec_ = 0.0, init_dia_sec_ = 0.0, init_text_sec_ = 0.0;
  EngineStats stats_;
  int64_t llm_final_id_ = 0; /* llm_context ids (python _final_id; not reset) */
  /* Async finalization (python _ParallelFinalizer, parallel_workers != 1):
   * one worker thread makes the finals in stream order; push_pcm only runs
   * the VAD / partials and queues the utterance audio. Events of finals
   * then come from the worker thread. */
  bool async_ = false;
  /* Unique time axis (REFACTOR A3). Session time = time_offset_ + stream
   * time; the diarizer, voiceprints and transcript use session time, events
   * add t0_unix = session_epoch_unix_ + session time. */
  double session_epoch_unix_ = 0.0;     /* 0 until the first sample */
  std::atomic<double> time_offset_{0.0}; /* session time of this stream's sample 0 */
  double session_end_ = 0.0;            /* session time where the last stream ended */
  bool stream_open_ = false;
  /* continuous_time: reset_diarization starts a new meeting, whose session
   * axis starts at 0 with the next stream */
  bool restart_axis_ = false;
  /* The utterance the finalization step works on (set under WorkLock by
   * the worker, or by the push thread in sync mode). */
  struct JobContext {
    double offset = 0.0;  /* time_offset_ of its stream: stream time -> session time */
    int32_t channel = -1; /* input_mode=separate: its channel; -1 = single-channel path */
    double lost_head_sec = 0.0; /* FinalJob::lost_head_sec, carried onto the final */
    bool faint = false; /* FinalJob::faint */
  };
  JobContext job_;
  /* the job's speaker is its channel (separate mode without channel_diarization, or
   * a channel of channel_fixed_speakers) */
  bool ChannelSpeakerJob() const;
  void OpenStream(int32_t first_samples);
  /* t0_unix / t1_unix from the event's stream times, then the event's
   * times onto the host axis (continuous_time: + the stream's offset). */
  void StampUnix(AsrEvent* ev, double offset) const;
  /* B13: what to add to stream times for the host (0 = every stream from 0) */
  double HostShift(double stream_offset) const;
  /* a time the host gave (asr_engine_label_speaker …) → session time */
  double ToSession(double host_t) const;
  /* ASR pool + ordered worker (FinalizeQueue); pool_size_ decode threads */
  int32_t pool_size_ = 0;
  int32_t PoolAsrThreads(int32_t asr_threads) const;
  mutable std::recursive_mutex work_mu_;
  mutable std::mutex stats_mu_;
  EngineStats published_;      /* stats_ after the last utterance */
  /* diarizer_ as published (under stats_mu_): made at Init or by SetDiarizationSoftCap, never replaced after */
  const OnlineSpeakerClusterer* diarizer_pub_ = nullptr;
  int32_t speakers_pub_ = 0;   /* speaker count after the last utterance */
  void PublishStats();
  bool WorkerFailed();
  EventSink sink_;
  std::unique_ptr<OnlineSpeakerClusterer> diarizer_;
  std::unique_ptr<CorrectionRuntime> correction_;
  int64_t correction_id_ = 0;
  std::atomic<int64_t> stats_vad_zero_padded_{0};
  std::atomic<int64_t> stats_vad_skipped_{0};
  std::atomic<int64_t> stats_span_head_lost_{0};
  std::atomic<int64_t> stats_mix_cancelled_{0};
  std::atomic<int64_t> stats_input_repaired_{0}; /* pushed chunks with NaN / Inf / beyond +-1 */
  std::atomic<int> last_lang_idx_{-1}; /* the language of the last routed final (-1 = main): partials follow it */
  std::atomic<int64_t> stats_language_decodes_{0}; /* finals decoded by another language too */
  std::atomic<int64_t> stats_head_restores_{0}; /* dropped heads decoded alone */
  std::atomic<int64_t> stats_hole_restores_{0}; /* dropped phrases inside a final decoded alone */
  std::atomic<int64_t> stats_speaker_splits_{0}; /* finals decoded per speaker piece */
  /* audit_log: one JSON object per line, any thread */
  std::FILE* audit_ = nullptr;
  std::mutex audit_mu_;
 public:
  /** Append a decision to the audit log (no-op when off). ``fields``: the
   *  JSON members after "k" (without braces). */
  void Audit(const char* kind, const std::string& fields);
  bool Auditing() const { return audit_ != nullptr; }
 private:
  /* punctuation / dictionary / numerals run on the text worker
   * (final_postprocess=false): their wall time, in punctuation_wall_sec */
  std::atomic<int64_t> stats_text_post_us_{0};
  std::atomic<int64_t> stats_redecodes_{0}; /* low-density finals decoded again */
  bool WantTokens() const;
  /** The steps of Init, in this order (engine_init.cpp). false: last error set. */
  struct Startup;
  bool InitOptions(const AsrConfig& config, const char* options, Startup* s);
  void InitWorkers();
  bool InitFiles(Startup* s);
  void InitText(Startup* s);
  void InitDiarizer(Startup* s);
  bool InitModels(Startup* s);
  bool InitVad(const Startup& s);
  bool InitRecognizer();
  bool InitCorrection(std::string* why);
  void CheckCorrection(bool ok, const std::string& why, Startup* s);

  void Emit(const AsrEvent& event);
  int32_t EmitRelabel(const std::vector<RelabelSegment>& segs, bool final_batch); /* the events sent */
  /* kind: "live" (automatic, during the meeting), "final" (end of meeting),
   * "user" (the user's correction) */
  int32_t EmitRelabel(const std::vector<RelabelSegment>& segs, const char* kind);
  std::string ev_rel_names_; /* speaker_name of relabel events (packed) */
  /* llm_context schema /2: finals by id (session span, unix start, speaker)
   * for the llm_update records that follow them */
  struct LlmRef {
    int64_t id;
    double s0, s1, unix0;
    std::string speaker;
  };
  std::mutex llm_mu_;
  std::deque<LlmRef> llm_refs_;
  void EmitLlmUpdate(const std::string& json);
  void EmitLlmSpeakerUpdates(const std::vector<RelabelSegment>& segs, const char* kind);
  int64_t LlmIdAt(double t0_unix);
  std::vector<int64_t> LlmIdsIn(double s0, double s1);
  TranscriptNative transcript_;
  void DecodePartial(ChannelState& ch, const float* pcm, size_t n, double t0, double t1, int64_t origin);
  void MaybeSentenceCommit(ChannelState& ch, int64_t end);
  void MaybeTurnCommit(ChannelState& ch, int64_t end);
  int64_t TakePreroll(ChannelState& ch, int64_t start);
  /* cut_end: the utterance stops at a commit cut (speech continues), not a
   * pause — no forced sentence-end mark (python _finalize_span cut_end). */
  void FinalizeSpan(ChannelState& ch, int64_t core_start, int64_t core_end, int64_t pad_start,
                    int64_t pad_end, const std::vector<float>* fallback,
                    bool cut_end = false, const char* why = "vad", bool faint = false);
  /* Coverage (docs/COVERAGE.md): audio between the last job and ``upto`` with
   * sound the VAD did not take becomes jobs of its own (vad_rescue_db). */
  void RescueGap(ChannelState& ch, int64_t upto, bool open);
  std::vector<std::pair<int64_t, int64_t>> FaintVoice(ChannelState& ch, int64_t g0, int64_t g1, bool* talking);
  void FinalizeAudio(const std::vector<float>& audio, double audio_t0,
                     double speech_t0, double speech_t1, bool cut_end = false,
                     PreDecode* pre = nullptr, bool cut_start = false,
                     const std::vector<float>* before = nullptr);
  using Decoded = DecodedUtterance;
  /** One final before its text: a piece of a finalized utterance with its speaker. */
  struct FinalPiece {
    const std::string& speaker;
    const std::vector<OverlapRange>& overlaps; /* samples from base_t0 */
    const float* audio = nullptr;
    int32_t n = 0;
    double t0 = 0.0, t1 = 0.0, speech_t0 = 0.0, speech_t1 = 0.0, base_t0 = 0.0;
    int32_t speaker_count = 0;
    const Decoded* decoded = nullptr; /* nullptr: decode it now */
    bool cut_end = false, cut_start = false;
  };
  struct FinalDraft;
  /** The steps, in this order (engine_final.cpp). */
  void EmitFinal(const FinalPiece& in);
  void FinalText(FinalDraft* f);
  void AccountFinal(FinalDraft& f);
  void FinalSpeech(FinalDraft* f) const;
  AsrEvent FinalEvent(FinalDraft* f);
  void KeepFinal(const FinalDraft& f, const AsrEvent& ev);
  std::optional<CorrectionJob> FinalCorrection(const FinalDraft& f, const AsrEvent& ev, int64_t llm_id);
  AsrEvent LlmEvent(FinalDraft* f, const AsrEvent& ev, int64_t id);
  void AddSpeakerEvents(const FinalDraft& f, const AsrEvent& ev, std::vector<AsrEvent>* group) const;
  void EmitMetrics();
  /** The final's text pipeline on a raw ASR text: punctuation, dictionary,
   *  numerals (const; also from the correction worker). */
  std::string PostprocessText(const std::string& raw, const std::vector<float>& times, bool cut_end,
                              std::vector<DictEdit>* edits = nullptr) const;
  /** Decode again with hotwords on the correction recognizer (correction worker). */
  std::vector<AsrToken> Redecode(const std::vector<float>& audio, const std::string& hotwords);
  /* tokens: decoder tokens for llm_context (empty when the text was
   * dropped or the model gives no timestamps). */
  std::string RunAsr(const float* audio, int32_t n, double* wall_sec,
                     std::vector<float>* char_times = nullptr,
                     std::vector<AsrToken>* tokens = nullptr, bool partial = false, std::string* lang = nullptr,
                     bool cut_start = false, const std::vector<float>* before = nullptr, bool faint = false);
  /* One decode with lead_sec / tail_sec of zeros around the audio;
   * *max_gap = longest stretch without a token (s, from the audio start);
   * *first_token = time of the first token in the audio (s). */
  std::string RunAsrOnce(const float* audio, int32_t n, double lead_sec, double tail_sec, double* wall_sec,
                         std::vector<float>* char_times, std::vector<AsrToken>* tokens, double* max_gap,
                         double* first_token = nullptr, double* mean_logprob = nullptr,
                         const void* recognizer = nullptr /* a language's (AsrRecognizer); null = the main */);
  /* Language routing (docs/MULTILINGUAL.md): a final the main model is unsure
   * of is decoded by the other languages' models too; the surest wins. */
  bool LoadLanguages();
  void RouteLanguage(const float* audio, int32_t n, double main_lp, std::string* text, std::vector<float>* char_times,
                     std::vector<AsrToken>* tokens, double* wall_sec, std::string* lang);
  /* the final's text after the post-processing set of its language */
  std::string PostprocessLang(const std::string& raw, const std::string& lang) const;
  /* A head that the decoder dropped (no token for seconds at the start of a
   * segment with speech there): decoded on its own and put in front. */
  /* A stretch with sound and no token inside a final (the decoder dropped a
   * phrase there: quiet next to loud speech, cut edges): decoded alone and
   * put in at its time (asr_hole_sec, docs/COVERAGE.md). */
  void RestoreHoles(const float* audio, int32_t n, std::string* text, std::vector<float>* char_times,
                    std::vector<AsrToken>* tokens, double* wall_sec);
  void RestoreDroppedHead(const float* audio, int32_t n, double first_token, int depth, std::string* text,
                          std::vector<float>* char_times, std::vector<AsrToken>* tokens, double* wall_sec);
  void MaybeEarlyCommit(ChannelState& ch, int64_t end);
  /* Forced VAD cut at max_speech_sec (python _limit_vad_segment). */
  void LimitVadSegment(ChannelState& ch, bool detected);
  void FeedVad(ChannelState& ch, const float* win);
  bool PushChannel(ChannelState& ch, const float* samples, int32_t num_samples);
  void FlushChannel(ChannelState& ch, double sr);
  bool SetupChannels(int32_t n_ch, bool xtc);
  /* mode: 0 mix, 1 separate (a microphone per speaker), 2 array (two
   * microphones a few cm apart: AuxIVA, then separate with speakers by voice) */
  /* the same at 16 kHz (what the host's push becomes) */
  bool PushPcm16k(const float* samples, int32_t num_samples);
  bool PushChannels16k(const float* const* channels, int32_t n_ch, int32_t n);
  /* channels at another rate: converted, then pushed as above */
  bool PushResampled(const float* const* channels, int32_t n_ch, int32_t n);
  bool FlushResampled();
  /* 0 = the rate can be used now, else an AsrErrorCode */
  int32_t InputRateError(int32_t rate) const;
  bool SetInputRate(int32_t rate);
  bool PushChannelsAs(int mode, const float* const* channels, int32_t n_ch, int32_t n);
  bool SpeakersByVoice() const;
  bool DecideAutoInput(bool force);
  void GateFrames();
  bool PushGated();
  void FlushChannelInput();
  bool ContinuesAcrossVadCut() const;
  void EmitTurns(const std::vector<TurnEventNative>& evs);
  void FillIdentity(AsrEvent* ev, double t0, double t1, const std::string& spk);
  std::string SpeakerDisplayName(const std::string& id) const; /* diarization or channel speaker (WorkLock) */
  std::string ev_spk_status_;
  std::string ev_spk_assign_;
  std::string ev_spk_name_;
  std::string ev_spk_cands_;
  /* last: destroyed (threads joined) before the state its steps use */
  FinalizeQueue queue_;
};

}  // namespace sherpa_embed_asr

#endif  /* SHERPA_EMBED_ASR_ENGINE_HPP_ */
