#include "oed/labeling.hpp"

#include <algorithm>
#include <cmath>
#include <tuple>

namespace oed {
namespace {

constexpr double kNegInfLlr = -50.0;

std::vector<double> L2d(const std::vector<double>& v) {
  double n = 0.0;
  for (double x : v) n += x * x;
  n = std::sqrt(n) + 1e-9;
  std::vector<double> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = v[i] / n;
  return o;
}
double Dot(const std::vector<double>& a, const std::vector<double>& b) {
  double s = 0.0;
  for (size_t i = 0; i < a.size() && i < b.size(); ++i) s += a[i] * b[i];
  return s;
}
bool Contains(const std::vector<std::string>& v, const std::string& x) { return std::find(v.begin(), v.end(), x) != v.end(); }

}  // namespace

LabelingSession::LabelingSession(Store* store, LabelingConfig cfg)
    : store_(store), cfg_(std::move(cfg)), policy_(Policy::Preset(cfg_.policy)) {}

std::vector<LabelingSession::Model> LabelingSession::Models() const {
  std::vector<Model> out;
  for (const Profile& p : store_->Profiles()) {
    if (!p.active || !store_->HasActive(p)) continue;
    Model m;
    m.id = p.id;
    m.centroid = store_->Centroid(p);
    m.quality = store_->ActiveSpeech(p) >= cfg_.min_profile_sec ? 1.0 : 0.0;
    if (cfg_.negative_penalty) m.negatives = store_->Negatives(p);
    out.push_back(std::move(m));
  }
  return out;
}

Decision LabelingSession::DecideSeg(const Segment& s, const std::vector<Model>& models) const {
  std::vector<std::string> ids;
  std::vector<double> llr, q;
  for (const Model& m : models) {
    double c = Dot(m.centroid, s.emb);
    if (!m.negatives.empty()) {
      double n = -1e300;
      for (const auto& neg : m.negatives) n = std::max(n, Dot(neg, s.emb));
      c -= std::max(0.0, n - c);
    }
    ids.push_back(m.id);
    llr.push_back(Contains(s.rejected, m.id) ? kNegInfLlr : cfg_.calibrator.Llr(c, s.Dur()));
    q.push_back(m.quality);
  }
  return Decide(ids, llr, q, cfg_.prior_unknown, s.Dur(), s.snr, policy_, s.overlap, cfg_.top_k);
}

void LabelingSession::Apply(Segment& s, const std::vector<Model>& models) {
  Decision d = DecideSeg(s, models);
  if (!s.user_label.empty()) {
    d.status = "identified"; d.speaker = s.user_label; d.confidence = 1.0; d.reasons.clear();
    s.assignment = "user";
  } else {
    s.assignment = d.status == "identified" ? "voiceprint" : "none";
    if (d.status != "identified" && !s.promoted.empty() && !Contains(s.rejected, s.promoted)) {
      d.status = "identified"; d.speaker = s.promoted; d.confidence = s.promoted_conf; d.reasons.clear();
      s.assignment = "cluster";
    }
  }
  s.decision = std::move(d);
}

std::vector<double> LabelingSession::ClusterCentroid(const std::string& cid) const {
  std::vector<double> acc;
  for (const auto& c : clusters_) {
    if (c.first != cid) continue;
    for (int i : c.second) {
      const Segment& s = segments_[size_t(i)];
      if (acc.empty()) acc.assign(s.emb.size(), 0.0);
      const double w = std::min(s.Dur(), 6.0);
      for (size_t k = 0; k < acc.size(); ++k) acc[k] += s.emb[k] * w;
    }
  }
  return L2d(acc);
}

void LabelingSession::ClusterAssign(Segment& s) {
  if (!cfg_.cluster || s.Identified()) return;
  int best = -1;
  double best_llr = -1e9;
  for (size_t j = 0; j < clusters_.size(); ++j) {
    const double l = cfg_.calibrator.Llr(Dot(ClusterCentroid(clusters_[j].first), s.emb), s.Dur());
    if (l > best_llr) { best = int(j); best_llr = l; }
  }
  if (best >= 0 && best_llr > cfg_.cluster_llr) {
    clusters_[size_t(best)].second.push_back(s.seg_id);
    s.cluster = clusters_[size_t(best)].first;
  } else {
    s.cluster = "unknown-" + std::to_string(++next_cluster_);
    clusters_.push_back({s.cluster, {s.seg_id}});
  }
  if (s.assignment == "none") s.assignment = "cluster";
}

void LabelingSession::Uncluster(Segment& s) {
  for (size_t j = 0; j < clusters_.size(); ++j) {
    if (clusters_[j].first != s.cluster) continue;
    auto& m = clusters_[j].second;
    m.erase(std::remove(m.begin(), m.end(), s.seg_id), m.end());
    if (m.empty()) clusters_.erase(clusters_.begin() + long(j));
    break;
  }
  s.cluster.clear();
}

int LabelingSession::Observe(const std::vector<float>& emb, double t0, double t1, double snr, bool overlap) {
  Segment s;
  s.seg_id = int(segments_.size());
  s.t0 = t0; s.t1 = t1; s.snr = snr; s.overlap = overlap;
  s.emb = L2d(std::vector<double>(emb.begin(), emb.end()));
  segments_.push_back(std::move(s));
  Segment& ref = segments_.back();
  Apply(ref, Models());
  ClusterAssign(ref);
  return ref.seg_id;
}

Decision LabelingSession::Peek(const std::vector<float>& emb, double dur, double snr, bool overlap) const {
  Segment s;
  s.t1 = dur; s.snr = snr; s.overlap = overlap;
  s.emb = L2d(std::vector<double>(emb.begin(), emb.end()));
  return DecideSeg(s, Models());
}

std::vector<Revision> LabelingSession::Rescore() {
  const std::vector<Model> models = Models();
  std::vector<Revision> revs;
  for (Segment& s : segments_) {
    Revision r{s.seg_id, s.decision.status, s.decision.speaker, s.cluster};
    Apply(s, models);
    if (s.Identified()) Uncluster(s);
    else if (s.cluster.empty()) ClusterAssign(s);
    else if (s.assignment == "none") s.assignment = "cluster";
    if (std::tie(s.decision.status, s.decision.speaker, s.cluster) != std::tie(r.old_status, r.old_speaker, r.old_cluster)) {
      ++s.revision;
      revs.push_back(r);
    }
  }
  pending_.insert(pending_.end(), revs.begin(), revs.end());
  return revs;
}

std::vector<Revision> LabelingSession::DrainRevisions() {
  std::vector<Revision> out;
  out.swap(pending_);
  return out;
}

void LabelingSession::DropUserSample(Segment& s) {
  if (!s.user_sample_id.empty() && store_->Find(s.user_sample_speaker)) store_->RemoveSample(s.user_sample_speaker, s.user_sample_id);
  s.user_sample_speaker.clear();
  s.user_sample_id.clear();
}

static ActionResult Ids(const std::vector<Revision>& r, std::string warning = "") {
  ActionResult a;
  for (const Revision& x : r) a.revised.push_back(x.seg_id);
  a.warning = std::move(warning);
  return a;
}

ActionResult LabelingSession::Label(int seg_id, const std::string& speaker, const std::string& display_name,
                                    const std::string& consent_ref) {
  Segment& s = segments_.at(size_t(seg_id));
  if (!s.user_sample_id.empty()) DropUserSample(s);
  auto it = std::find(s.rejected.begin(), s.rejected.end(), speaker);
  if (it != s.rejected.end()) {
    const size_t i = size_t(it - s.rejected.begin());
    store_->RemoveSample(speaker, s.reject_samples[i]);
    s.rejected.erase(s.rejected.begin() + long(i));
    s.reject_samples.erase(s.reject_samples.begin() + long(i));
  }
  std::string warn;
  if (const Profile* p = store_->Find(speaker)) {
    if (store_->HasActive(*p)) {
      const double l = cfg_.calibrator.Llr(Dot(store_->Centroid(*p), s.emb), s.Dur());
      if (l < cfg_.consistency_llr) warn = "label_inconsistent: possible mislabel of " + speaker;
    }
  }
  s.user_label = speaker;
  if (s.Dur() >= cfg_.min_label_sec) {
    s.user_sample_id = store_->AddUserSample(speaker, s.emb, s.Dur(), "user", 1.0, cfg_.session_id, display_name, consent_ref);
    s.user_sample_speaker = speaker;
  }
  Uncluster(s);
  ++n_labels_;
  return Ids(Rescore(), warn);
}

ActionResult LabelingSession::Reject(int seg_id, const std::string& speaker) {
  Segment& s = segments_.at(size_t(seg_id));
  if (s.user_label == speaker) { s.user_label.clear(); DropUserSample(s); }
  if (!Contains(s.rejected, speaker) && store_->Find(speaker)) {
    s.rejected.push_back(speaker);
    s.reject_samples.push_back(store_->AddNegative(speaker, s.emb, s.Dur(), cfg_.session_id));
  }
  ++n_labels_;
  return Ids(Rescore());
}

ActionResult LabelingSession::Unlabel(int seg_id) {
  Segment& s = segments_.at(size_t(seg_id));
  s.user_label.clear();
  DropUserSample(s);
  return Ids(Rescore());
}

ActionResult LabelingSession::NameCluster(const std::string& cluster, const std::string& speaker,
                                          const std::string& display_name, const std::string& consent_ref) {
  std::vector<int> members;
  for (const auto& c : clusters_) if (c.first == cluster) members = c.second;
  if (members.empty()) return Ids({}, "no_such_cluster: " + cluster);
  const std::vector<double> c = ClusterCentroid(cluster);
  std::vector<std::pair<double, int>> ranked;
  for (int i : members) {
    const Segment& s = segments_[size_t(i)];
    if (s.Dur() >= 1.0) ranked.push_back({-Dot(c, s.emb) * std::min(s.Dur(), 6.0), i});
  }
  std::sort(ranked.begin(), ranked.end());
  for (size_t j = 0; j < ranked.size() && j < cfg_.cluster_name_k; ++j) {
    Segment& s = segments_[size_t(ranked[j].second)];
    s.user_sample_id = store_->AddUserSample(speaker, s.emb, s.Dur(), "cluster_named", cfg_.cluster_name_weight,
                                             cfg_.session_id, display_name, consent_ref);
    s.user_sample_speaker = speaker;
  }
  ++n_labels_;
  return Ids(Rescore(), ranked.empty() ? "cluster_has_no_long_segment" : "");
}

std::vector<Suggestion> LabelingSession::Suggest(size_t k) const {
  std::map<std::string, double> mass;
  for (const auto& c : clusters_) {
    double m = 0.0;
    for (int i : c.second) m += segments_[size_t(i)].Dur();
    mass[c.first] = m;
  }
  std::vector<std::tuple<double, int, std::string, std::string>> cands;
  for (const Segment& s : segments_) {
    if (!s.user_label.empty() || !s.user_sample_id.empty() || s.Dur() < cfg_.min_suggest_sec) continue;
    if (s.dismissed || (!s.cluster.empty() && Contains(dismissed_clusters_, s.cluster))) continue;
    double u = 1.0 - s.decision.confidence;
    std::string why;
    if (s.decision.status == "identified") { u *= 0.25; why = "check_identification"; }
    else if (s.decision.status == "unknown") { why = "new_voice"; u = std::max(u, 0.5); }
    else why = s.decision.reasons.empty() ? "unidentifiable" : s.decision.reasons.front();
    const double novelty = s.cluster.empty() ? 1.0 : 1.0 + std::log1p(mass.count(s.cluster) ? mass.at(s.cluster) : 0.0);
    cands.emplace_back(std::min(s.Dur(), 6.0) / 6.0 * u * novelty, s.seg_id, s.cluster, why);
  }
  std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
    return std::get<0>(a) != std::get<0>(b) ? std::get<0>(a) > std::get<0>(b) : std::get<1>(a) < std::get<1>(b);
  });
  std::vector<Suggestion> out;
  std::vector<std::string> seen;
  for (const auto& c : cands) {
    const std::string& cl = std::get<2>(c);
    if (!cl.empty() && Contains(seen, cl)) continue;
    if (!cl.empty()) seen.push_back(cl);
    out.push_back({std::get<1>(c), std::get<0>(c), cl, std::get<3>(c)});
    if (out.size() >= k) break;
  }
  return out;
}

ActionResult LabelingSession::Consolidate(double merge_llr, double max_sec) {
  auto mass = [&](size_t j) { double m = 0; for (int i : clusters_[j].second) m += segments_[size_t(i)].Dur(); return m; };
  while (true) {
    double best = merge_llr;
    int pa = -1, pb = -1;
    for (size_t a = 0; a < clusters_.size(); ++a) {
      const auto ca = ClusterCentroid(clusters_[a].first);
      for (size_t b = a + 1; b < clusters_.size(); ++b) {
        const double d = std::min(std::min(mass(a), mass(b)), max_sec);
        const double l = cfg_.calibrator.Llr(Dot(ca, ClusterCentroid(clusters_[b].first)), d);
        if (l > best) { best = l; pa = int(a); pb = int(b); }
      }
    }
    if (pa < 0) break;
    auto gone = clusters_[size_t(pb)];
    for (int i : gone.second) segments_[size_t(i)].cluster = clusters_[size_t(pa)].first;
    auto& keep = clusters_[size_t(pa)].second;
    keep.insert(keep.end(), gone.second.begin(), gone.second.end());
    std::sort(keep.begin(), keep.end());
    clusters_.erase(clusters_.begin() + pb);
  }
  const auto models = Models();
  for (Segment& s : segments_) { s.promoted.clear(); s.promoted_conf = 0.0; }
  for (size_t j = 0; j < clusters_.size(); ++j) {
    Segment pseudo;
    pseudo.t1 = std::min(mass(j), max_sec);
    pseudo.emb = ClusterCentroid(clusters_[j].first);
    const Decision d = DecideSeg(pseudo, models);
    if (d.status == "identified")
      for (int i : clusters_[j].second) { segments_[size_t(i)].promoted = d.speaker; segments_[size_t(i)].promoted_conf = d.confidence; }
  }
  return Ids(Rescore());
}

void LabelingSession::Dismiss(int seg_id) {
  Segment& s = segments_.at(size_t(seg_id));
  s.dismissed = true;
  if (!s.cluster.empty() && !Contains(dismissed_clusters_, s.cluster)) dismissed_clusters_.push_back(s.cluster);
}

std::vector<std::string> LabelingSession::ClusterIds() const {
  std::vector<std::string> out;
  for (const auto& c : clusters_) out.push_back(c.first);
  return out;
}

}  // namespace oed
