/**
 * @file diarization.hpp
 * @brief Native port of the Python reference diarizer (Phase 11–14).
 *
 * python/sherpa_embed_asr/diarization/ is the reference implementation;
 * this class reproduces it on the sherpa-onnx C API (no extra runtime):
 *
 *  - speaker embeddings via SherpaOnnxSpeakerEmbeddingExtractor (band
 *    fingerprint fallback when no model is configured / available);
 *  - in-segment speaker change detection (1.5 s windows, 0.75 s hop);
 *  - duration-aware online clustering (short pieces → nearest voice,
 *    never open a speaker; sticky only within a gap; soft cap merge);
 *  - edge-silence trimmed speech spans;
 *  - pyannote segmentation-3.0 (plain C++) for overlap ranges with the
 *    partner voice and aizuchi pieces.
 *
 * Unbounded speakers (soft_cap is an RSS guard, never suite N=3).
 */
#ifndef SHERPA_EMBED_ASR_DIARIZATION_HPP_
#define SHERPA_EMBED_ASR_DIARIZATION_HPP_

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "sherpa_embed_asr/config.hpp"
#include "sherpa_embed_asr/segmentation.hpp"
#include "sherpa_embed_asr/speaker_book.hpp"

namespace sherpa_embed_asr {

/* Knobs that are engine settings start at the product default from
 * config_schema.json (same as the engine and python DiarizationConfig);
 * the rest are component internals. */
struct DiarizationOptions {
  /* Calibrated for CAM++ (see docs/PHASE14; ERes2Net used 0.35 / 0.20). */
  float similarity_threshold = SchemaFloat("similarity_threshold");
  float sticky_similarity = SchemaFloat("sticky_similarity");
  int32_t soft_cap = SchemaInt("soft_cap");
  int32_t max_speakers = SchemaInt("max_speakers");
  int32_t speaker_memory = SchemaInt("speaker_memory");
  float speaker_gap_seconds = SchemaFloat("speaker_gap_seconds");
  /* Phase 16: sticky continuation only for pieces shorter than this. */
  float sticky_max_sec = SchemaFloat("sticky_max_sec");
  /* Phase 17 session re-labeling (python relabel_*). */
  float relabel_micro_threshold = SchemaFloat("relabel_micro_threshold");
  /* relabel by consensus of 9 runs (micro and merge thresholds +-0.05;
   * docs/DIAR_SAME_GENDER.md §7) */
  bool relabel_consensus = SchemaBool("relabel_consensus");
  float relabel_threshold = SchemaFloat("relabel_threshold");
  /* python relabel_center: subtract the session mean (long pieces,
   * duration-weighted) before re-clustering; own merge threshold. */
  bool relabel_center = SchemaBool("relabel_center");
  float relabel_center_threshold = SchemaFloat("relabel_center_threshold");
  /* python live_center: live joins need the raw AND the session-centred
   * cosine (centring may only split; docs/DIAR_SAME_GENDER.md). */
  bool live_center = SchemaBool("live_center");
  float live_center_threshold = SchemaFloat("live_center_threshold");
  float live_center_sticky = SchemaFloat("live_center_sticky");
  int32_t live_center_min_pieces = SchemaInt("live_center_min_pieces");
  float relabel_min_sec = 1.0f;
  bool relabel_short_follow = true;
  float relabel_min_cluster_sec = SchemaFloat("relabel_min_cluster_sec");
  /** ... or less, when its voice is unlike (cosine below this) every other cluster's; 0 = off */
  float relabel_new_similarity = SchemaFloat("relabel_new_similarity");
  /** clusters whose voices as recorded are this close are one speaker, whatever the centred cosine; 0 = off */
  float relabel_raw_merge = SchemaFloat("relabel_raw_merge");
  /** live_center: the join threshold until the session mean is known (when above similarity_threshold) */
  float warmup_similarity = SchemaFloat("warmup_similarity");
  /** live_center: the raw cosine from which a piece joins whatever the centred one; 0 = off */
  float live_raw_join = SchemaFloat("live_raw_join");
  /* python relabel_absorb_share: in the final re-labeling, clusters with
   * less than this share of the session's speech go to the nearest larger
   * one (0 = off; not with a speaker count). */
  float relabel_absorb_share = SchemaFloat("relabel_absorb_share");
  /** ... and those below this share whose voice as recorded is like (cosine >= the next) a larger one's */
  float relabel_alike_share = SchemaFloat("relabel_alike_share");
  float relabel_alike_similarity = SchemaFloat("relabel_alike_similarity");
  /* Phase 19: periodic re-clustering fed back into live prototypes. */
  float live_relabel_sec = SchemaFloat("live_relabel_sec");
  int32_t live_relabel_min_pieces = 6;
  int32_t relabel_max_items = 20000;
  int32_t sample_rate = SchemaInt("sample_rate");
  int32_t n_bands = 32;
  /* change detection */
  bool change_detection = SchemaBool("change_detection");
  float change_window_sec = SchemaFloat("change_window_sec");
  float change_hop_sec = SchemaFloat("change_hop_sec");
  float change_threshold = SchemaFloat("change_threshold");
  /* Phase 15: relaxed bar for candidate cuts inside a real pause. */
  float pause_change_threshold = SchemaFloat("pause_change_threshold"); /* off: no gain in PHASE15 sweep */
  float pause_min_sec = 0.25f;
  float pause_db = 30.f;
  float min_piece_sec = SchemaFloat("min_piece_sec");
  /* Where a change cut lands (python DiarizationConfig.change_cut):
   * "quietest" | "pause" | "pause_only" (docs/DIAR_CHANGE_SPLIT.md). */
  std::string change_cut = SchemaDefault("change_cut");
  float change_snap_pause_sec = SchemaFloat("change_snap_pause_sec");
  float change_snap_db = SchemaFloat("change_snap_db");
  /* Session window-embedding cache shared by FindTurnCut and Plan
   * (docs/PHASE21_RTF_EMBED_CACHE.md). Off → every Embed() recomputes. */
  bool embed_cache = SchemaBool("embed_cache");
  int32_t embed_cache_max = SchemaInt("embed_cache_max");
  /* trunk share: embed the first / last window on its own (B2) */
  bool share_edge_windows = SchemaBool("share_edge_windows");
  /* Phase 21 P2: host = sherpa extractor (default); trunk = knf+ORT
   * split CAM++ (opt-in; docs/PHASE21_RTF_EMBED_CACHE.md). */
  std::string embed_backend = SchemaDefault("embed_backend");
  std::string trunk_model = SchemaDefault("trunk_model");
  std::string head_model = SchemaDefault("head_model");
  /* One trunk forward over the utterance inside Plan (RTF). */
  bool embed_trunk_share = SchemaBool("embed_trunk_share");
  float min_new_speaker_sec = SchemaFloat("min_new_speaker_sec");
  /* python unsettled_similarity: a speaker with less than min_new_speaker_sec
   * of speech so far takes a longer piece this close to it (0 = off) */
  float unsettled_similarity = SchemaFloat("unsettled_similarity");
  /* python expected_speakers / extra_speaker_min_sec: a prior, not a cap —
   * past expected_speakers a new speaker needs a piece of at least
   * extra_speaker_min_sec (0 = no prior). */
  int32_t expected_speakers = SchemaInt("expected_speakers");
  float extra_speaker_min_sec = SchemaFloat("extra_speaker_min_sec");
  float min_update_sec = 1.5f;
  float trim_silence_db = SchemaFloat("trim_silence_db");
  /* segmentation-3.0 */
  bool seg_overlap = SchemaBool("seg_overlap");
  float seg_min_overlap_sec = 0.2f;
  bool seg_aizuchi = SchemaBool("seg_aizuchi");
  float seg_min_aizuchi_sec = 0.25f;
  /* Phase 21 P4: skip segmentation-3.0 when Plan found no speaker-change
   * cut (single span). Kill switch: false. DER gate before relying on it. */
  bool seg_skip_no_change = SchemaBool("seg_skip_no_change");
  /* models (empty → fallback / feature off) */
  std::string embedding_model;
  std::string segmentation_model;
  int32_t num_threads = 1;
};

struct OverlapRange {
  int32_t start = 0;
  int32_t end = 0;
  std::string speaker; /* empty = unknown partner */
};

/** Labeled sub-span of a VAD segment (samples relative to the segment). */
/** One labeled piece with its live and re-clustered speaker id. */
struct RelabelSegment {
  double t0 = 0.0;
  double t1 = 0.0;
  std::string from;
  std::string to;
};

struct SpeakerPiece {
  int32_t start = 0;
  int32_t end = 0;
  std::string speaker;
  int32_t speech_start = -1;
  int32_t speech_end = -1;
  std::vector<OverlapRange> overlaps;
};

/** Identification fields for a final (empty = anonymous, same as today). */
struct SpeakerIdentity {
  std::string status;      /* identified | unknown | unidentifiable */
  std::string assignment;  /* user | voiceprint | cluster | promotion | none */
  std::string name;        /* display name */
  double confidence = 0.0;
  std::string candidates_json; /* JSON array; empty = omit */
};

/**
 * Session window-embedding cache keyed by absolute stream sample (Phase 21/22).
 * Thread-safe: the turn-cut search runs on the push thread while the
 * finalization worker labels the previous utterance (parallel_workers != 1).
 * Keys are stream positions, so the cache must be cleared whenever the stream
 * clock restarts (Engine::Reset). Several input channels share the clock but
 * not the audio: At() puts the channel above the position, and Prune drops
 * windows of the pruned channel only.
 */
class EmbedCache {
 public:
  static constexpr int kChannelShift = 48; /* positions: 2^48 samples = 557 years */
  /** The key position of a sample of an input channel (single channel: 0). */
  static int64_t At(int32_t channel, int64_t sample) {
    return static_cast<int64_t>(channel < 0 ? 0 : channel) * (int64_t{1} << kChannelShift) + sample;
  }
  struct Key {
    int64_t abs_start = 0;
    int32_t n = 0;
    bool operator<(const Key& o) const {
      return abs_start < o.abs_start || (abs_start == o.abs_start && n < o.n);
    }
  };
  /** Copy of the cached embedding; counts a call and, on success, a hit. */
  bool Find(const Key& key, std::vector<float>* out) {
    calls_.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(mu_);
    auto it = map_.find(key);
    if (it == map_.end()) return false;
    *out = it->second;
    hits_.fetch_add(1, std::memory_order_relaxed);
    return true;
  }
  /** Count an embed that bypassed Find (shared-trunk batch). */
  void CountCall() { calls_.fetch_add(1, std::memory_order_relaxed); }
  void Put(const Key& key, const std::vector<float>& emb, int32_t cap) {
    std::lock_guard<std::mutex> lk(mu_);
    while (!map_.empty() && static_cast<int32_t>(map_.size()) >= std::max(1, cap)) { /* the oldest of all channels */
      auto old = map_.begin();
      for (auto it = map_.begin(); it != map_.end();) {
        if (Sample(it->first) < Sample(old->first)) old = it;
        it = map_.lower_bound({it->first.abs_start - Sample(it->first) + (int64_t{1} << kChannelShift), 0});
      }
      map_.erase(old);
    }
    map_[key] = emb;
  }
  /** Drop windows of keep_after_abs's channel that end at or before it. */
  void Prune(int64_t keep_after_abs) {
    std::lock_guard<std::mutex> lk(mu_);
    const int64_t channel_from = keep_after_abs - (keep_after_abs & ((int64_t{1} << kChannelShift) - 1));
    for (auto it = map_.lower_bound({channel_from, 0}); it != map_.end() && it->first.abs_start < keep_after_abs;)
      it = it->first.abs_start + it->first.n <= keep_after_abs ? map_.erase(it) : std::next(it);
  }
  void Clear() {
    std::lock_guard<std::mutex> lk(mu_);
    map_.clear();
  }
  void ResetCounters() {
    calls_ = 0;
    hits_ = 0;
  }
  int64_t Size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return static_cast<int64_t>(map_.size());
  }
  int64_t Calls() const { return calls_.load(std::memory_order_relaxed); }
  int64_t Hits() const { return hits_.load(std::memory_order_relaxed); }

 private:
  static int64_t Sample(const Key& k) { return k.abs_start & ((int64_t{1} << kChannelShift) - 1); }
  mutable std::mutex mu_;
  std::map<Key, std::vector<float>> map_;
  std::atomic<int64_t> calls_{0};
  std::atomic<int64_t> hits_{0};
};

class OnlineSpeakerClusterer {
 public:
  explicit OnlineSpeakerClusterer(DiarizationOptions opt = {});
  virtual ~OnlineSpeakerClusterer();
  OnlineSpeakerClusterer(const OnlineSpeakerClusterer&) = delete;
  OnlineSpeakerClusterer& operator=(const OnlineSpeakerClusterer&) = delete;

  /** Load embedding / segmentation models named in the options. */
  bool LoadModels(std::string* warning);
  bool EmbeddingLoaded() const;
  /** Which speaker model answers Embed() (src/speaker_model_id.hpp): its
   * embedding of a fixed sound. One embedding of 3 s per call. */
  std::string EmbeddingModelId() const;
  bool SegmentationLoaded() const { return segmenter_.Loaded(); }
  /** Where the voice turns to another speaker (segmentation-3.0, one
   * speaker before and after), snapped to the quietest 20 ms nearby;
   * pieces at least ``min_piece`` samples. Thread-safe (const). */
  std::vector<int32_t> SpeakerChanges(const float* audio, int32_t n, int32_t min_piece) const;

  virtual void Reset();
  void SetSoftCap(int32_t max_prototypes);
  virtual int32_t SpeakerCount() const {
    return static_cast<int32_t>(prototypes_.size());
  }

  /** Split at speaker changes, label pieces, attach overlaps / aizuchi.
   *  cache_origin: EmbedCache position of samples[0], the same clock as
   *  FindTurnCut's stream_origin (t0 may be on the session's clock, which
   *  runs on across streams); < 0 = t0 in samples. */
  std::vector<SpeakerPiece> LabelSegment(const float* samples,
                                         int32_t num_samples, double t0,
                                         int64_t cache_origin = -1);

  const DiarizationOptions& Options() const { return opt_; }

  /**
   * Turn commit (python find_turn_cut): earliest pause centre c in
   * [lo, hi], c > after, whose Plan-style hop-grid context windows
   * (change_window_sec / change_hop_sec, ≤2 left/right) have cosine
   * < threshold → quietest frame of that pause; else -1. *checked = last
   * pause centre examined (or after); *pause_lo / *pause_hi = the pause.
   * stream_origin = EmbedCache position of audio[0] (channel, ring position) so
   * those hop windows hit LabelSegment/Plan's embed cache (Phase 23).
   */
  int32_t FindTurnCut(const float* audio, int32_t n, int32_t lo, int32_t hi,
                      int32_t win, float threshold, float pause_sec,
                      int32_t after, int64_t stream_origin, int32_t* checked,
                      int32_t* pause_lo, int32_t* pause_hi) const;

  /** Offline re-clustering of every labeled piece (python relabel()).
   *  num_speakers > 0: merge to exactly that many clusters (python
   *  relabel(num_speakers)). */
  virtual std::vector<RelabelSegment> Relabel(int32_t num_speakers = 0,
                                              bool live = false);
  /** python maybe_live_relabel: every live_relabel_sec, relabel and rebuild
   *  the live prototypes from the corrected clusters. */
  virtual bool MaybeLiveRelabel(double t_now, std::vector<RelabelSegment>* out);

  /** Identification overlay (empty when off / anonymous). */
  virtual SpeakerIdentity SpeakerInfo(double /*t0*/, double /*t1*/,
                                      const std::string& /*spk*/) const {
    return {};
  }
  virtual bool VoiceprintEnabled() const { return false; }
  virtual std::vector<RelabelSegment> LabelSpeaker(double /*t0*/, double /*t1*/,
                                                   const std::string& /*id*/,
                                                   const std::string& /*name*/,
                                                   std::string* err) {
    if (err) *err = "voiceprint not enabled";
    return {};
  }
  virtual std::vector<RelabelSegment> RejectSpeaker(double /*t0*/, double /*t1*/,
                                                    const std::string& /*id*/,
                                                    std::string* err) {
    if (err) *err = "voiceprint not enabled";
    return {};
  }
  virtual std::vector<RelabelSegment> UnlabelSpeaker(double /*t0*/, double /*t1*/,
                                                     std::string* err) {
    if (err) *err = "voiceprint not enabled";
    return {};
  }
  virtual std::string SuggestJson(int32_t /*k*/) const { return "[]"; }
  virtual bool SaveVoiceprint(const std::string& /*path*/, std::string* err) {
    if (err) *err = "voiceprint not enabled";
    return false;
  }
  /** Plain OEDSTOR2 bytes for settings packs (docs/SETTINGS_PACK.md). */
  virtual std::string ExportVoiceprintBytes(std::string* err) const {
    if (err) *err = "voiceprint not enabled";
    return {};
  }
  virtual bool ImportVoiceprintBytes(const std::string& /*bytes*/, std::string* err) {
    if (err) *err = "voiceprint not enabled";
    return false;
  }
  /** Parse OEDSTOR2 bytes without replacing the live store. */
  virtual bool ProbeVoiceprintBytes(const std::string& /*bytes*/, std::string* err) const {
    if (err) *err = "voiceprint not enabled";
    return false;
  }
  /** Erase one enrolled speaker from the store (and the file). */
  virtual bool DeleteVoiceprint(const std::string& /*speaker_id*/, std::string* err) {
    if (err) *err = "voiceprint not enabled";
    return false;
  }
  virtual std::string ProfilesJson() const { return "[]"; }
  /** Read the store file again when another holder (asr_voiceprint_db_*,
   *  another engine or process) changed it. */
  virtual bool ReloadVoiceprint(std::string* err) {
    if (err) *err = "voiceprint not enabled";
    return false;
  }
  /** Pre-enroll from PCM (energy-trimmed 2–6 s windows). Returns the
   *  number of store samples, or -1. */
  virtual int32_t EnrollSpeaker(const float* /*samples*/, int32_t /*n*/,
                                const std::string& /*id*/,
                                const std::string& /*name*/,
                                std::string* err) {
    if (err) *err = "voiceprint not enabled";
    return -1;
  }

  /** Record one labeled piece for relabel() without audio (parity tests:
   *  apps/asr_parity_tool "relabel"; python OnlineSpeakerClusterer._record). */
  void RecordPiece(const std::vector<float>& emb, double t0, double t1, const std::string& spk) {
    Record(emb, t0, t1, spk);
  }
  /** Live-label one embedding then record it, as LabelSegment does for a
   *  piece (parity tests: asr_parity_tool "live"). */
  std::string LabelEmbedding(const std::vector<float>& emb, double t0, double t1, bool allow_sticky) {
    const std::string spk = AssignEmbedding(emb, t0, t1, allow_sticky);
    Record(emb, t0, t1, spk);
    return spk;
  }

  /** L2-normalized embedding (model, else band fingerprint). */
  std::vector<float> Embed(const float* samples, int32_t n) const;

  /** Embed with optional session cache keyed by absolute sample start. */
  std::vector<float> EmbedCached(int64_t abs_start, const float* samples,
                                 int32_t n) const;
  /**
   * Phase 22: fill hop-aligned change windows around ``center`` so Plan
   * can reuse FindTurnCut work (pause centres are not on the hop grid).
   * Uses ``change_window_sec`` / ``change_hop_sec``. No-op if cache off.
   */
  void SeedPlanWindows(int64_t stream_origin, const float* audio, int32_t n,
                       int32_t center) const;
  void ClearEmbedCache() const;
  int64_t EmbedCalls() const { return embed_cache_.Calls(); }
  int64_t EmbedCacheHits() const { return embed_cache_.Hits(); }
  int64_t EmbedCacheSize() const { return embed_cache_.Size(); }
  int64_t SegCalls() const { return seg_calls_.load(std::memory_order_relaxed); }
  int64_t SegSkips() const { return seg_skips_.load(std::memory_order_relaxed); }
  /* relabel past its bounds (docs/DECODE_INTEGRITY_DECISIONS.md, PERF-25):
   * long pieces joined to their nearest micro cluster below the micro
   * threshold because the micro cap was reached (speakers may merge) — when
   * recorded (Record), and while building the consensus candidate runs
   * (micro_at: counted per relabel and per stepped threshold, also when the
   * relabel then falls back, so it is not what the output applied) — and
   * consensus relabels that kept the base run (too many atoms) */
  int64_t RelabelRecordForced() const { return record_forced_.load(std::memory_order_relaxed); }
  int64_t RelabelConsensusCandidateForced() const { return consensus_forced_.load(std::memory_order_relaxed); }
  int64_t RelabelConsensusSkipped() const { return consensus_skipped_.load(std::memory_order_relaxed); }

  /** Speakers the last LabelSegment created, with their use counts
   *  (python created_speakers). */
  std::vector<std::pair<std::string, int32_t>> CreatedSpeakers() const;
  /** Undo a speaker only text-less pieces created (python retract):
   *  false and no change unless unused since and never merged/rebuilt.
   *  Newer ids must all be in `movable` (id -> uses, unchanged); they move
   *  down one and `renames` gets old -> new. */
  bool Retract(const std::string& spk_id, int32_t uses,
               const std::vector<std::pair<std::string, int32_t>>& movable,
               std::vector<std::pair<std::string, std::string>>* renames);
  /* ---- user feedback while the meeting runs (docs/REALTIME_FEEDBACK.md).
   * Work with or without voiceprint; the pieces they touch keep the user's
   * speaker through later automatic relabels. Each returns the history as
   * relabel rows (emitted as one "user" batch), empty + err on failure. */
  /** One person split in two: every piece of `from` becomes `into`; `from`
   *  is not used again. */
  std::vector<RelabelSegment> MergeSpeakers(const std::string& from, const std::string& into, std::string* err);
  /** The piece overlapping [t0, t1] (session time) belongs to `id`; an empty
   *  id makes a new speaker (its id in *new_id). */
  std::vector<RelabelSegment> MoveSegment(double t0, double t1, const std::string& id, std::string* err,
                                          std::string* new_id = nullptr);
  /** Display name of a speaker (follows merges and relabels); "" clears it. */
  void RenameSpeaker(const std::string& id, const std::string& name);
  std::string DisplayName(const std::string& id) const;
  /** Speakers of the session by speaking time:
   *  [{"id","name","seconds","pieces","first","last"}]. */
  std::string SpeakersJson() const;
  /** The session's pieces as relabel rows (emitted id -> current id). */
  std::vector<RelabelSegment> HistoryRows() const { return CurrentRows(); }
  /** Current id of a (possibly merged-away) speaker. */
  std::string Resolve(const std::string& id) const;

  /* ---- deferred speakers (docs/SPEAKER_HOTWORD_PLAN.md S2/S3) ----------
   * The shown speaker comes from the user's answers only (pinned pieces:
   * move_segment / answer): a piece goes to the answered person whose
   * centroid (session mean removed) is nearest when it is at least `far`
   * near and `margin` ahead of the next one; else "?" until more answers. */
  void SetDeferred(bool on, double margin, double far, bool cluster = true) {
    deferred_ = on;
    deferred_cluster_ = cluster;
    deferred_margin_ = margin;
    deferred_far_ = far;
  }
  bool Deferred() const { return deferred_; }
  /** Pieces worth asking about (>= min_sec, unanswered): a voice no answered
   *  person explains first, else the least sure "?" piece. JSON
   *  [{"t0","t1","why":"new_voice"|"uncertain","candidates":[{"speaker","score"}]}]. */
  std::string LabelRequestsJson(int32_t k, double min_sec) const;

  /* ---- saved sessions (docs/STORAGE.md) --------------------------------
   * The session's speakers as bytes: prototypes, the labeled pieces with
   * their embeddings, merges / names / pinned pieces, the session mean.
   * LoadState replaces them only when the bytes parse and were made with
   * the same speaker model (ModelTag); otherwise nothing changes. */
  std::string SaveState() const;
  bool LoadState(const std::string& bytes, std::string* err);
  /** The speaker model the embeddings come from (backend + model files). */
  std::string ModelTag() const;

  /** Merge down to the soft cap now (after deferred creations). */
  void EnforceSoftCapNow() { EnforceSoftCap(); }
  /** Engine flow: merge for the soft cap only after retraction. */
  void SetDeferSoftCap(bool on) { defer_soft_cap_ = on; }

 protected:
  /* a subclass's own session state, after the base's (empty = none);
   * LoadExtra is called with apply=false to check, then apply=true */
  virtual std::string SaveExtra() const { return {}; }
  virtual bool LoadExtra(const std::string& /*extra*/, bool /*apply*/, std::string* /*err*/) { return true; }
  struct Prototype {
    std::string spk_id;
    std::vector<float> centroid;
    float weight = 1.f;
    double last_end = 0.0;
    int64_t touch = 0;
    int32_t uses = 1;         /* pieces assigned (python _Prototype.uses) */
    bool retractable = true;  /* false once merged / rebuilt */
  };
  std::vector<std::string> created_; /* speakers the last LabelSegment created */
  /* merged ids, display names, the user's and the voiceprints' pinned pieces */
  SpeakerBook book_;
  static std::pair<int64_t, int64_t> PieceKey(double t0, double t1) { return SpeakerBook::PieceKey(t0, t1); }
  std::vector<RelabelSegment> RelabelAuto(int32_t num_speakers, bool live);
  struct Recluster; /* diarization_recluster.cpp */
  /** Rows of the history as it stands (emitted id -> current id). */
  std::vector<RelabelSegment> CurrentRows() const;
  /** Merges and pinned pieces over an automatic relabel result. */
  void ApplyUserEdits(std::vector<RelabelSegment>* rows) const;
  bool defer_soft_cap_ = false;
  struct Extractor;
  struct HistoryItem {
    double t0, t1;
    std::vector<double> emb;
    std::string spk;     /* emitted (live) id */
    int32_t micro;
    std::string current; /* corrected id after the last live relabel */
    std::string cluster; /* the clustering's id (deferred mode shows another) */
  };
  double last_live_relabel_ = 0.0;
  void ApplyRelabel(const std::vector<RelabelSegment>& segs);
  std::vector<HistoryItem> history_;
  bool deferred_ = false;
  bool deferred_cluster_ = true; /* undecided pieces take their cluster's person */
  double deferred_margin_ = 0.05, deferred_far_ = 0.15;
  struct DeferredModel {
    std::vector<double> mu;
    std::vector<std::pair<std::string, std::vector<double>>> people; /* answered person -> centroid */
    std::map<std::string, std::string> cluster_person; /* cluster id -> the person most of its answered time is */
  };
  DeferredModel BuildDeferred() const;
  const std::string* DeferredLabel(const HistoryItem& h) const;
  /* sims to the answered people, best first */
  std::vector<std::pair<double, std::string>> DeferredSims(const DeferredModel& m, const HistoryItem& h) const;
  std::string DeferredDecide(const DeferredModel& m, const HistoryItem& h, const std::string* cluster = nullptr) const;
  void ApplyDeferred(std::vector<RelabelSegment>* rows) const;
  std::vector<std::vector<double>> micro_;
  std::atomic<int64_t> record_forced_{0};
  std::atomic<int64_t> consensus_forced_{0};
  std::atomic<int64_t> consensus_skipped_{0};
  void Record(const std::vector<float>& emb, double t0, double t1, const std::string& spk);

  DiarizationOptions opt_;
  std::vector<Prototype> prototypes_;
  int32_t next_id_ = 0;
  int64_t touch_ = 0;
  std::string last_spk_;
  double last_end_ = -1e9;
  size_t dim_ = 0;
  /* running duration-weighted sum of long-piece embeddings (session mean) */
  std::vector<double> mu_sum_;
  double mu_w_ = 0.0;
  int32_t mu_n_ = 0;
  /** The voice a piece joins and true, else the nearest one (-1: none yet) and false. */
  std::pair<int, bool> NearestMatch(const std::vector<float>& sims, const std::vector<double>& centred) const;
  /** The last speaker's index when a short pause and a near voice continue it, or -1. */
  int StickyMatch(const std::vector<float>& sims, const std::vector<double>& centred, double t0) const;
  /** python _unsettled_match: index of the nearest barely known speaker, or -1. */
  int UnsettledMatch(const std::vector<float>& sims, const std::vector<double>& centred) const;
  /* cosines to the prototypes after removing the session mean; empty when
   * live_center is off / not warmed up / dimension mismatch */
  std::vector<double> CentredSimilarities(const std::vector<float>& emb) const;
  std::unique_ptr<Extractor> extractor_;
  /* LoadModels is done: a holder of voiceprints checks they are this model's */
  virtual void OnModelsLoaded(std::string* /*warning*/) {}
  struct TrunkEmbedder;
  std::unique_ptr<TrunkEmbedder> trunk_;
  PyannoteSegmenter segmenter_;

  void Plan(const float* audio, int32_t n, int64_t stream_origin,
            std::vector<std::pair<int32_t, int32_t>>* spans,
            std::vector<std::vector<float>>* embs) const;
  bool UseTrunk() const;
  std::vector<int32_t> ChangePoints(const float* audio, int32_t n,
                                    const std::vector<int32_t>& starts,
                                    int32_t win,
                                    const std::vector<std::vector<float>>& w,
                                    int32_t min_piece) const;
  std::vector<SpeakerPiece> ApplySegmentation(
      const float* audio, int32_t n, double t0, int64_t stream_origin,
      std::vector<SpeakerPiece> pieces);
  void PruneEmbedCache(int64_t keep_after_abs) const;
  /* mutable: FindTurnCut / Plan are const but may fill the cache; both the
   * push thread and the finalization worker use it (EmbedCache locks). */
  mutable EmbedCache embed_cache_;
  std::atomic<int64_t> seg_calls_{0};
  std::atomic<int64_t> seg_skips_{0};
  std::vector<float> Similarities(const std::vector<float>& emb) const;
  int IndexOf(const std::string& id) const;
  std::string TouchProto(int index, double t1);
  std::string UpdateProto(int index, const std::vector<float>& emb, double t1,
                          double dur);
  std::string NewSpeaker(const std::vector<float>& emb, double t1, double dur);
  std::string GapOrNew(double t0, double t1);
  virtual void EnforceSoftCap();
  virtual std::string AssignEmbedding(const std::vector<float>& emb, double t0,
                                      double t1, bool allow_sticky);
  virtual std::string Partner(const std::vector<float>& emb,
                              const std::string& primary) const;
  std::vector<float> BandFingerprint(const float* samples, int32_t n) const;
};

/* Exposed for tests / engine. */
void L2Normalize(std::vector<float>* v);
float Dot(const std::vector<float>& a, const std::vector<float>& b);
void TrimPieces(const float* audio, int32_t n, int32_t sr,
                std::vector<SpeakerPiece>* pieces, float rel_db);

}  // namespace sherpa_embed_asr

#endif  /* SHERPA_EMBED_ASR_DIARIZATION_HPP_ */
