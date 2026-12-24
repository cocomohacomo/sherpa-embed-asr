/**
 * @file diarization_relabel.cpp
 * @brief Session relabeling: history, live relabel, deferred speakers and the user's edits.
 *        The clustering itself: diarization_recluster.cpp.
 */
#include <algorithm>
#include <cmath>
#include <map>
#include <cstdio>
#include "diarization_internal.hpp"
#include "text_format.hpp"

namespace sherpa_embed_asr {
using namespace diar_detail;  // NOLINT

void OnlineSpeakerClusterer::Record(const std::vector<float>& emb, double t0, double t1,
                                    const std::string& spk) {
  if (emb.empty() || static_cast<int32_t>(history_.size()) >= opt_.relabel_max_items) return;
  /* python: l2(float32) then float64 */
  std::vector<float> ef = emb;
  L2Normalize(&ef);
  std::vector<double> e(ef.begin(), ef.end());
  int32_t micro = -1;
  if (t1 - t0 >= opt_.relabel_min_sec) {
    double best = -2.0;
    int32_t best_k = -1;
    for (size_t k = 0; k < micro_.size(); ++k) {
      double nn = 0.0, d = 0.0;
      for (size_t i = 0; i < e.size(); ++i) {
        nn += micro_[k][i] * micro_[k][i];
        d += e[i] * micro_[k][i];
      }
      const double v = d / std::sqrt(nn);
      if (v > best) {
        best = v;
        best_k = static_cast<int32_t>(k);
      }
    }
    if (best_k >= 0 && (best >= opt_.relabel_micro_threshold || micro_.size() >= kRelabelMaxMicro)) {
      if (best < opt_.relabel_micro_threshold) ++record_forced_; /* the cap, not the voice, decided */
      for (size_t i = 0; i < e.size(); ++i) micro_[static_cast<size_t>(best_k)][i] += e[i];
      micro = best_k;
    } else {
      micro_.push_back(e);
      micro = static_cast<int32_t>(micro_.size()) - 1;
    }
  }
  if (micro >= 0) {
    const double w = std::max(1e-3, t1 - t0);
    if (mu_sum_.size() != e.size()) {
      mu_sum_.assign(e.size(), 0.0);
      mu_w_ = 0.0;
      mu_n_ = 0;
    }
    for (size_t i = 0; i < e.size(); ++i) mu_sum_[i] += w * e[i];
    mu_w_ += w;
    ++mu_n_;
  }
  history_.push_back({t0, t1, std::move(e), spk, micro, spk, spk});
}

std::vector<RelabelSegment> OnlineSpeakerClusterer::Relabel(int32_t num_speakers, bool live) {
  std::vector<RelabelSegment> rows = RelabelAuto(num_speakers, live);
  ApplyUserEdits(&rows);
  return rows;
}

bool OnlineSpeakerClusterer::MaybeLiveRelabel(double t_now, std::vector<RelabelSegment>* out) {
  /* A relabel holds the finalization worker for its run. Without consensus
   * it is bounded by the micro cap (measured worst case, RelabelAuto alone:
   * 0.37 / 0.92 / 0.81 s at 2880 / 6000 / 20000 pieces), so it keeps the
   * plain interval: fresher labels, <= ~3 % of the worker. Consensus clusters
   * 9 times (2.5 / 4.5 / 9.5 s): past 2880 pieces its interval grows 3x as
   * fast as the history (<= ~2.5 % past 2880; shorter sessions unchanged).
   * Deterministic (no wall clock): the same input relabels at the same points.
   * See docs/DECODE_INTEGRITY_DECISIONS.md. */
  const double grown = static_cast<double>(history_.size()) / 2880.0;
  const double scale = opt_.relabel_consensus && grown > 1.0 ? grown * 3.0 : 1.0;
  if (opt_.live_relabel_sec <= 0 || t_now - last_live_relabel_ < opt_.live_relabel_sec * scale) return false;
  int32_t long_pieces = 0;
  for (const auto& h : history_) long_pieces += h.micro >= 0 ? 1 : 0;
  if (long_pieces < opt_.live_relabel_min_pieces) return false;
  last_live_relabel_ = t_now;
  *out = Relabel(0, true);
  ApplyRelabel(*out);
  return true;
}

void OnlineSpeakerClusterer::ApplyRelabel(const std::vector<RelabelSegment>& segs) {
  std::vector<std::string> order;
  std::vector<std::vector<double>> sums;
  std::vector<double> dur, last;
  std::vector<bool> has_sum;
  auto idx = [&](const std::string& id) -> size_t {
    for (size_t i = 0; i < order.size(); ++i)
      if (order[i] == id) return i;
    order.push_back(id);
    sums.emplace_back();
    dur.push_back(0.0);
    last.push_back(-1e9);
    has_sum.push_back(false);
    return order.size() - 1;
  };
  for (size_t i = 0; i < history_.size() && i < segs.size(); ++i) {
    HistoryItem& h = history_[i];
    h.current = segs[i].to;
    const size_t k = idx(h.current);
    last[k] = std::max(last[k], h.t1);
    if (h.micro >= 0) {
      if (!has_sum[k]) {
        sums[k].assign(h.emb.size(), 0.0);
        has_sum[k] = true;
      }
      for (size_t d = 0; d < h.emb.size(); ++d) sums[k][d] += h.emb[d];
      dur[k] += h.t1 - h.t0;
    }
  }
  const float mem = static_cast<float>(std::max(1, opt_.speaker_memory));
  for (size_t k = 0; k < order.size(); ++k) {
    if (!has_sum[k]) continue;
    std::vector<float> cent;
    cent.reserve(sums[k].size());
    for (double x : sums[k]) cent.push_back(static_cast<float>(x));
    L2Normalize(&cent);
    const int i = IndexOf(order[k]);
    if (i < 0) {
      Prototype p;
      p.spk_id = order[k];
      p.centroid = cent;
      p.weight = 1.f;
      p.last_end = last[k];
      p.touch = ++touch_;
      prototypes_.push_back(std::move(p));
    }
    Prototype& p = prototypes_[static_cast<size_t>(i < 0 ? static_cast<int>(prototypes_.size()) - 1 : i)];
    p.centroid = cent;
    p.weight = std::min(static_cast<float>(dur[k]), mem);
    p.last_end = std::max(p.last_end, last[k]);
  }
  if (!history_.empty()) last_spk_ = history_.back().current;
  for (auto& p : prototypes_) p.retractable = false; /* ids / centroids rebuilt */
  EnforceSoftCap();
}

/* ---- user feedback (docs/REALTIME_FEEDBACK.md) ---------------------------- */

std::string OnlineSpeakerClusterer::Resolve(const std::string& id) const { return book_.Resolve(id); }

std::vector<RelabelSegment> OnlineSpeakerClusterer::CurrentRows() const {
  std::vector<RelabelSegment> rows;
  rows.reserve(history_.size());
  /* deferred: `to` starts as the clustering's id, ApplyDeferred decides */
  for (const auto& h : history_) rows.push_back({h.t0, h.t1, h.spk, deferred_ ? h.cluster : h.current});
  ApplyDeferred(&rows);
  return rows;
}

void OnlineSpeakerClusterer::ApplyUserEdits(std::vector<RelabelSegment>* rows) const {
  book_.ApplyUser(rows);
  ApplyDeferred(rows);
}

/* ---- deferred speakers ------------------------------------------------------ */

/* a piece's answer: the user's, else an identified voiceprint (enrolled
 * people are known from the first minute; the user still wins) */
const std::string* OnlineSpeakerClusterer::DeferredLabel(const HistoryItem& h) const {
  const auto k = PieceKey(h.t0, h.t1);
  if (const std::string* p = book_.Pinned(k, SpeakerBook::Source::kUser)) return p;
  return book_.Pinned(k, SpeakerBook::Source::kVoiceprint);
}

OnlineSpeakerClusterer::DeferredModel OnlineSpeakerClusterer::BuildDeferred() const {
  DeferredModel m;
  double wsum = 0.0;
  for (const auto& h : history_) {
    const double w = h.t1 - h.t0;
    if (m.mu.empty()) m.mu.assign(h.emb.size(), 0.0);
    if (h.emb.size() != m.mu.size()) continue;
    for (size_t i = 0; i < h.emb.size(); ++i) m.mu[i] += w * h.emb[i];
    wsum += w;
  }
  if (wsum <= 0.0) return m;
  for (double& x : m.mu) x /= wsum;
  for (const auto& h : history_) {
    const std::string* p = DeferredLabel(h);
    if (!p || h.emb.size() != m.mu.size()) continue;
    const std::string who = Resolve(*p);
    auto it = std::find_if(m.people.begin(), m.people.end(), [&](const auto& x) { return x.first == who; });
    if (it == m.people.end()) {
      m.people.emplace_back(who, std::vector<double>(m.mu.size(), 0.0));
      it = m.people.end() - 1;
    }
    double nn = 0.0;
    for (size_t i = 0; i < h.emb.size(); ++i) nn += (h.emb[i] - m.mu[i]) * (h.emb[i] - m.mu[i]);
    const double w = (h.t1 - h.t0) / (std::sqrt(nn) + 1e-12);
    for (size_t i = 0; i < h.emb.size(); ++i) it->second[i] += w * (h.emb[i] - m.mu[i]);
  }
  /* clusters -> people: the answered time of each cluster, by person */
  std::map<std::string, std::map<std::string, double>> votes;
  for (const auto& h : history_)
    if (const std::string* p = DeferredLabel(h)) votes[Resolve(h.cluster)][Resolve(*p)] += h.t1 - h.t0;
  for (const auto& v : votes) {
    const auto best = std::max_element(v.second.begin(), v.second.end(),
                                       [](const auto& a, const auto& b) { return a.second < b.second; });
    m.cluster_person[v.first] = best->first;
  }
  for (auto& p : m.people) {
    double nn = 0.0;
    for (double x : p.second) nn += x * x;
    nn = std::sqrt(nn) + 1e-12;
    for (double& x : p.second) x /= nn;
  }
  return m;
}

std::vector<std::pair<double, std::string>> OnlineSpeakerClusterer::DeferredSims(const DeferredModel& m,
                                                                                 const HistoryItem& h) const {
  std::vector<std::pair<double, std::string>> sims;
  if (h.emb.size() != m.mu.size()) return sims;
  double nn = 0.0;
  for (size_t i = 0; i < h.emb.size(); ++i) nn += (h.emb[i] - m.mu[i]) * (h.emb[i] - m.mu[i]);
  nn = std::sqrt(nn) + 1e-12;
  for (const auto& p : m.people) {
    double d = 0.0;
    for (size_t i = 0; i < h.emb.size(); ++i) d += (h.emb[i] - m.mu[i]) / nn * p.second[i];
    sims.emplace_back(d, p.first);
  }
  std::sort(sims.begin(), sims.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
  return sims;
}

std::string OnlineSpeakerClusterer::DeferredDecide(const DeferredModel& m, const HistoryItem& h,
                                                  const std::string* cluster) const {
  if (const std::string* p = DeferredLabel(h)) return Resolve(*p);
  const auto sims = DeferredSims(m, h);
  if (!sims.empty()) {
    if (sims.size() == 1 ? sims[0].first >= deferred_far_ + deferred_margin_
                         : sims[0].first - sims[1].first >= deferred_margin_ && sims[0].first >= deferred_far_)
      return sims[0].second;
  }
  /* the voice cluster already stands for an answered person (its id is
   * theirs: an enrolled voiceprint, or the id the user's answer made) */
  if (deferred_cluster_) {
    const std::string c = Resolve(cluster ? *cluster : h.cluster);
    const auto it = m.cluster_person.find(c);
    if (it != m.cluster_person.end()) return it->second;
    for (const auto& p : m.people)
      if (p.first == c) return c;
  }
  return "?";
}

void OnlineSpeakerClusterer::ApplyDeferred(std::vector<RelabelSegment>* rows) const {
  if (!deferred_ || !rows || rows->empty()) return;
  const DeferredModel m = BuildDeferred();
  std::map<std::pair<int64_t, int64_t>, const HistoryItem*> by_key;
  for (const auto& h : history_) by_key[PieceKey(h.t0, h.t1)] = &h;
  for (auto& r : *rows) {
    const auto it = by_key.find(PieceKey(r.t0, r.t1));
    if (it != by_key.end()) {
      const std::string cl = r.to; /* the clustering's id after this relabel */
      r.to = DeferredDecide(m, *it->second, &cl);
    }
  }
}

std::string OnlineSpeakerClusterer::LabelRequestsJson(int32_t k, double min_sec) const {
  const DeferredModel m = BuildDeferred();
  struct Cand {
    const HistoryItem* h;
    bool fresh;
    double top, gap;
    std::vector<std::pair<double, std::string>> sims;
  };
  std::vector<Cand> cands;
  for (const auto& h : history_) {
    if (h.t1 - h.t0 < min_sec || DeferredLabel(h)) continue;
    Cand c{&h, false, -9.0, -9.0, DeferredSims(m, h)};
    if (!c.sims.empty()) {
      c.top = c.sims[0].first;
      c.gap = c.sims.size() > 1 ? c.sims[0].first - c.sims[1].first : c.sims[0].first;
    }
    c.fresh = c.top < deferred_far_;
    if (c.fresh || DeferredDecide(m, h) == "?") cands.push_back(std::move(c));
  }
  /* hybrid: new voices first (oldest first), then the least sure */
  std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
    if (a.fresh != b.fresh) return a.fresh;
    if (a.fresh) return a.h->t0 < b.h->t0;
    return a.gap < b.gap;
  });
  if (k >= 0 && static_cast<int32_t>(cands.size()) > k) cands.resize(static_cast<size_t>(k));
  std::string o = "[";
  for (size_t i = 0; i < cands.size(); ++i) {
    const Cand& c = cands[i];
    o += (i ? "," : "") + std::string("{\"t0\":") + FormatFixed(c.h->t0, 3) + ",\"t1\":" + FormatFixed(c.h->t1, 3) +
         ",\"why\":\"" + (c.fresh ? "new_voice" : "uncertain") + "\",\"candidates\":[";
    for (size_t j = 0; j < c.sims.size() && j < 3; ++j)
      o += std::string(j ? "," : "") + "{\"speaker\":" + JsonQuote(c.sims[j].second) +
           ",\"score\":" + FormatFixed(c.sims[j].first, 3) + "}";
    o += "]}";
  }
  return o + "]";
}

std::vector<RelabelSegment> OnlineSpeakerClusterer::MergeSpeakers(const std::string& from, const std::string& into,
                                                                  std::string* err) {
  const std::string a = Resolve(from), b = Resolve(into);
  if (a.empty() || b.empty() || a == b) {
    if (err) *err = "merge needs two different speakers";
    return {};
  }
  bool found_a = false;
  for (const auto& h : history_) found_a |= Resolve(h.current) == a;
  if (!found_a) {
    if (err) *err = "unknown speaker: " + from;
    return {};
  }
  book_.Merge(a, b); /* the user's pins and the name follow */
  /* the user said these are one person: keep every piece of both together
   * through later relabels (new pieces stay automatic) */
  for (auto& h : history_) {
    if (Resolve(h.current) == b) {
      h.current = b;
      book_.Pin(PieceKey(h.t0, h.t1), b, SpeakerBook::Source::kUser);
    }
  }
  if (last_spk_ == a) last_spk_ = b;
  const std::vector<RelabelSegment> rows = CurrentRows();
  ApplyRelabel(rows); /* centroids from the pieces as they now stand */
  prototypes_.erase(std::remove_if(prototypes_.begin(), prototypes_.end(),
                                   [&](const Prototype& p) { return p.spk_id == a; }),
                    prototypes_.end());
  return rows;
}

std::vector<RelabelSegment> OnlineSpeakerClusterer::MoveSegment(double t0, double t1, const std::string& id,
                                                                std::string* err, std::string* new_id) {
  int best = -1;
  double best_ov = 0.0;
  for (size_t i = 0; i < history_.size(); ++i) {
    const double ov = std::min(t1, history_[i].t1) - std::max(t0, history_[i].t0);
    if (ov > best_ov) {
      best_ov = ov;
      best = static_cast<int>(i);
    }
  }
  if (best < 0) {
    if (err) *err = "no speaker piece overlaps the given time";
    return {};
  }
  const std::string target = id.empty() ? "spk_" + std::to_string(next_id_++) : Resolve(id);
  if (new_id) *new_id = target;
  HistoryItem& h = history_[static_cast<size_t>(best)];
  h.current = target;
  book_.Pin(PieceKey(h.t0, h.t1), target, SpeakerBook::Source::kUser);
  const std::vector<RelabelSegment> rows = CurrentRows();
  ApplyRelabel(rows);
  return rows;
}

void OnlineSpeakerClusterer::RenameSpeaker(const std::string& id, const std::string& name) {
  book_.SetName(id, name);
}

std::string OnlineSpeakerClusterer::DisplayName(const std::string& id) const {
  return book_.Name(id);
}

std::string OnlineSpeakerClusterer::SpeakersJson() const {
  struct Row {
    std::string id;
    double sec = 0.0, first = 1e300, last = -1e300;
    int32_t pieces = 0;
  };
  std::vector<Row> rows;
  for (const auto& h : history_) {
    const std::string id = Resolve(h.current);
    auto it = std::find_if(rows.begin(), rows.end(), [&](const Row& r) { return r.id == id; });
    if (it == rows.end()) {
      rows.push_back(Row{id});
      it = rows.end() - 1;
    }
    it->sec += h.t1 - h.t0;
    it->pieces += 1;
    it->first = std::min(it->first, h.t0);
    it->last = std::max(it->last, h.t1);
  }
  std::stable_sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.sec > b.sec; });
  std::string js = "[";
  for (size_t i = 0; i < rows.size(); ++i) {
    const Row& r = rows[i];
    js += (i ? "," : "") + std::string("{\"id\":") + JsonQuote(r.id) + ",\"name\":" + JsonQuote(DisplayName(r.id)) +
          ",\"seconds\":" + FormatFixed(r.sec, 2) + ",\"pieces\":" + std::to_string(r.pieces) +
          ",\"first\":" + FormatFixed(r.first, 2) + ",\"last\":" + FormatFixed(r.last, 2) + "}";
  }
  return js + "]";
}

}  // namespace sherpa_embed_asr
