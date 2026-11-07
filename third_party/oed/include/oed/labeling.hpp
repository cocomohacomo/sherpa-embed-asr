/**
 * @file labeling.hpp
 * @brief Interactive labeling session (mirror of python oed.labeling.LabelingSession).
 *
 * User labels become voiceprint samples at once; every segment of the session is re-decided
 * (revisions); samples persist in the Store (OEDSTOR2) so the next session starts better.
 * Embedding-agnostic: the host passes one embedding per finished segment.
 */
#ifndef OED_LABELING_HPP_
#define OED_LABELING_HPP_

#include <map>
#include <optional>
#include <string>
#include <vector>

#include "oed/decision.hpp"
#include "oed/store.hpp"

namespace oed {

struct LabelingConfig {
  std::string policy = "strict";
  double prior_unknown = 0.25;
  size_t top_k = 3;
  bool cluster = true;
  double cluster_llr = 0.0;
  bool negative_penalty = true;
  double consistency_llr = -2.0;
  double min_label_sec = 0.3;
  size_t cluster_name_k = 3;
  double cluster_name_weight = 0.5;
  double min_suggest_sec = 1.0;
  double min_profile_sec = 2.0;
  std::string session_id = "session";
  Calibrator calibrator;
};

struct Segment {
  int seg_id = 0;
  double t0 = 0, t1 = 0, snr = 30.0;
  bool overlap = false;
  std::vector<double> emb;  /* L2-normalized */
  Decision decision;        /* status / speaker / confidence / reasons / candidates */
  std::string assignment = "none";  /* user | voiceprint | cluster | none */
  std::string cluster;              /* "" = none */
  std::string user_label;           /* "" = none */
  std::string user_sample_speaker, user_sample_id;
  std::vector<std::string> rejected, reject_samples;
  int revision = 0;
  bool dismissed = false;
  std::string promoted;      /* Consolidate(): cluster voice identified as this speaker */
  double promoted_conf = 0.0;
  double Dur() const { return t1 > t0 ? t1 - t0 : 0.0; }
  bool Identified() const { return decision.status == "identified"; }
  /** identified speaker, else the anonymous cluster */
  const std::string& Label() const { return Identified() ? decision.speaker : cluster; }
};

struct Revision {
  int seg_id;
  std::string old_status, old_speaker, old_cluster;
};

struct Suggestion {
  int seg_id;
  double score;
  std::string cluster, why;
};

struct ActionResult {
  std::vector<int> revised;  /* seg ids whose (status, speaker, cluster) changed */
  std::string warning;
};

class LabelingSession {
 public:
  LabelingSession(Store* store, LabelingConfig cfg);

  /** Decide one finished segment (stream order). Returns its seg_id. */
  int Observe(const std::vector<float>& emb, double t0, double t1, double snr = 30.0, bool overlap = false);
  /** Decision for a provisional window (not stored). */
  Decision Peek(const std::vector<float>& emb, double dur, double snr = 30.0, bool overlap = false) const;

  ActionResult Label(int seg_id, const std::string& speaker, const std::string& display_name = "",
                     const std::string& consent_ref = "");
  ActionResult Reject(int seg_id, const std::string& speaker);
  ActionResult Unlabel(int seg_id);
  ActionResult NameCluster(const std::string& cluster, const std::string& speaker,
                           const std::string& display_name = "", const std::string& consent_ref = "");
  std::vector<Revision> Rescore();
  std::vector<Suggestion> Suggest(size_t k = 3) const;
  /** Session-level constrained re-clustering (python LabelingSession.consolidate). */
  ActionResult Consolidate(double merge_llr = 2.0, double max_sec = 10.0);
  /** Do not suggest this segment (nor its anonymous voice) again, e.g. an unknown guest. */
  void Dismiss(int seg_id);

  const std::vector<Segment>& Segments() const { return segments_; }
  const Segment& Get(int seg_id) const { return segments_.at(size_t(seg_id)); }
  std::vector<std::string> ClusterIds() const;
  /** Revisions not yet drained (oldest first). */
  std::vector<Revision> DrainRevisions();
  int Labels() const { return n_labels_; }
  const LabelingConfig& Config() const { return cfg_; }

 private:
  struct Model {
    std::string id;
    std::vector<double> centroid;
    double quality;
    std::vector<std::vector<double>> negatives;
  };
  std::vector<Model> Models() const;
  Decision DecideSeg(const Segment& s, const std::vector<Model>& models) const;
  void Apply(Segment& s, const std::vector<Model>& models);
  std::vector<double> ClusterCentroid(const std::string& cid) const;
  void ClusterAssign(Segment& s);
  void Uncluster(Segment& s);
  void DropUserSample(Segment& s);

  Store* store_;
  LabelingConfig cfg_;
  Policy policy_;
  std::vector<Segment> segments_;
  std::vector<std::pair<std::string, std::vector<int>>> clusters_;  /* insertion order */
  int next_cluster_ = 0;
  int n_labels_ = 0;
  std::vector<Revision> pending_;
  std::vector<std::string> dismissed_clusters_;
};

}  // namespace oed

#endif  // OED_LABELING_HPP_
