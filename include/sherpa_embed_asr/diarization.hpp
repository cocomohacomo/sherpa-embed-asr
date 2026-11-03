/**
 * @file diarization.hpp
 * @brief Native port of the Python reference diarizer (Phase 11–14).
 *
 * python/sherpa_embed_asr/diarization.py is the reference implementation;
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

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "sherpa_embed_asr/segmentation.hpp"

namespace sherpa_embed_asr {

struct DiarizationOptions {
  /* Calibrated for CAM++ (see docs/PHASE14; ERes2Net used 0.35 / 0.20). */
  float similarity_threshold = 0.45f;
  float sticky_similarity = 0.30f;
  int32_t soft_cap = 32;
  int32_t max_speakers = 0;
  int32_t speaker_memory = 50;
  float speaker_gap_seconds = 2.5f;
  /* Phase 16: sticky continuation only for pieces shorter than this. */
  float sticky_max_sec = 2.0f;
  /* Phase 17 session re-labeling (python relabel_*). */
  float relabel_micro_threshold = 0.7f;
  float relabel_threshold = 0.55f;
  /* python relabel_center: subtract the session mean (long pieces,
   * duration-weighted) before re-clustering; own merge threshold. */
  bool relabel_center = false;
  float relabel_center_threshold = 0.2f;
  /* python live_center: live joins need the raw AND the session-centred
   * cosine (centring may only split; docs/DIAR_SAME_GENDER.md). */
  bool live_center = false;
  float live_center_threshold = 0.2f;
  float live_center_sticky = 0.1f;
  int32_t live_center_min_pieces = 6;
  float relabel_min_sec = 1.0f;
  bool relabel_short_follow = true;
  float relabel_min_cluster_sec = 15.0f;
  /* Phase 19: periodic re-clustering fed back into live prototypes. */
  float live_relabel_sec = 30.0f;
  int32_t live_relabel_min_pieces = 6;
  int32_t relabel_max_items = 20000;
  int32_t sample_rate = 16000;
  int32_t n_bands = 32;
  /* change detection */
  bool change_detection = true;
  float change_window_sec = 1.5f;
  float change_hop_sec = 0.75f;
  float change_threshold = 0.35f;
  /* Phase 15: relaxed bar for candidate cuts inside a real pause. */
  float pause_change_threshold = 0.0f; /* off: no gain in PHASE15 sweep */
  float pause_min_sec = 0.25f;
  float pause_db = 30.f;
  float min_piece_sec = 1.0f;
  /* Where a change cut lands (python DiarizationConfig.change_cut):
   * "quietest" | "pause" | "pause_only" (docs/DIAR_CHANGE_SPLIT.md). */
  std::string change_cut = "quietest";
  float change_snap_pause_sec = 0.1f;
  float change_snap_db = 30.f;
  float min_new_speaker_sec = 0.6f;
  float min_update_sec = 0.8f;
  float trim_silence_db = 30.f;
  /* segmentation-3.0 */
  bool seg_overlap = true;
  float seg_min_overlap_sec = 0.2f;
  bool seg_aizuchi = true;
  float seg_min_aizuchi_sec = 0.25f;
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

class OnlineSpeakerClusterer {
 public:
  explicit OnlineSpeakerClusterer(DiarizationOptions opt = {});
  ~OnlineSpeakerClusterer();
  OnlineSpeakerClusterer(const OnlineSpeakerClusterer&) = delete;
  OnlineSpeakerClusterer& operator=(const OnlineSpeakerClusterer&) = delete;

  /** Load embedding / segmentation models named in the options. */
  bool LoadModels(std::string* warning);
  bool EmbeddingLoaded() const;
  bool SegmentationLoaded() const { return segmenter_.Loaded(); }

  void Reset();
  void SetSoftCap(int32_t max_prototypes);
  int32_t SpeakerCount() const {
    return static_cast<int32_t>(prototypes_.size());
  }

  /** Whole-segment label (compat with Phase 2 API). */
  std::string Assign(const float* samples, int32_t num_samples, double t0,
                     double t1);

  /** Split at speaker changes, label pieces, attach overlaps / aizuchi. */
  std::vector<SpeakerPiece> LabelSegment(const float* samples,
                                         int32_t num_samples, double t0);

  const DiarizationOptions& Options() const { return opt_; }

  /**
   * Turn commit (python find_turn_cut): earliest pause centre c in
   * [lo, hi], c > after, whose win-sample neighbours embed with cosine
   * < threshold → quietest frame of that pause; else -1. *checked = last
   * pause centre examined (or after); *pause_lo / *pause_hi = the pause.
   * Stateless; needs the embedding model.
   */
  int32_t FindTurnCut(const float* audio, int32_t n, int32_t lo, int32_t hi,
                      int32_t win, float threshold, float pause_sec,
                      int32_t after, int32_t* checked, int32_t* pause_lo,
                      int32_t* pause_hi) const;

  /** Offline re-clustering of every labeled piece (python relabel()). */
  std::vector<RelabelSegment> Relabel();
  /** python maybe_live_relabel: every live_relabel_sec, relabel and rebuild
   *  the live prototypes from the corrected clusters. */
  bool MaybeLiveRelabel(double t_now, std::vector<RelabelSegment>* out);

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

 private:
  struct Prototype {
    std::string spk_id;
    std::vector<float> centroid;
    float weight = 1.f;
    double last_end = 0.0;
    int64_t touch = 0;
  };
  struct Extractor;
  struct HistoryItem {
    double t0, t1;
    std::vector<double> emb;
    std::string spk;     /* emitted (live) id */
    int32_t micro;
    std::string current; /* corrected id after the last live relabel */
  };
  double last_live_relabel_ = 0.0;
  void ApplyRelabel(const std::vector<RelabelSegment>& segs);
  std::vector<HistoryItem> history_;
  std::vector<std::vector<double>> micro_;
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
  /* cosines to the prototypes after removing the session mean; empty when
   * live_center is off / not warmed up / dimension mismatch */
  std::vector<double> CentredSimilarities(const std::vector<float>& emb) const;
  std::unique_ptr<Extractor> extractor_;
  PyannoteSegmenter segmenter_;

  std::string AssignEmbedding(const std::vector<float>& emb, double t0,
                              double t1, bool allow_sticky);
  void Plan(const float* audio, int32_t n,
            std::vector<std::pair<int32_t, int32_t>>* spans,
            std::vector<std::vector<float>>* embs) const;
  std::vector<int32_t> ChangePoints(const float* audio, int32_t n,
                                    const std::vector<int32_t>& starts,
                                    int32_t win,
                                    const std::vector<std::vector<float>>& w,
                                    int32_t min_piece) const;
  std::vector<SpeakerPiece> ApplySegmentation(
      const float* audio, int32_t n, double t0,
      std::vector<SpeakerPiece> pieces);
  std::string Partner(const std::vector<float>& emb,
                      const std::string& primary) const;
  std::vector<float> Similarities(const std::vector<float>& emb) const;
  int IndexOf(const std::string& id) const;
  std::string TouchProto(int index, double t1);
  std::string UpdateProto(int index, const std::vector<float>& emb, double t1,
                          double dur);
  std::string NewSpeaker(const std::vector<float>& emb, double t1, double dur);
  std::string GapOrNew(double t0, double t1);
  void EnforceSoftCap();
  std::vector<float> BandFingerprint(const float* samples, int32_t n) const;
};

/* Exposed for tests / engine. */
void L2Normalize(std::vector<float>* v);
float Dot(const std::vector<float>& a, const std::vector<float>& b);
void TrimPieces(const float* audio, int32_t n, int32_t sr,
                std::vector<SpeakerPiece>* pieces, float rel_db);

}  // namespace sherpa_embed_asr

#endif  /* SHERPA_EMBED_ASR_DIARIZATION_HPP_ */
