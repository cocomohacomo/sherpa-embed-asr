/**
 * @file diarization.cpp
 * @brief Native port of python/sherpa_embed_asr/diarization/ (Phase 11–14).
 *
 * Keep this file behaviourally identical to the Python reference; the
 * equivalence test (python/tests/test_native_abi.py) compares both on the
 * same audio.
 */
#include "diarization_internal.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <set>
#include <sstream>

#include "sherpa_embed_asr/campplus_trunk.hpp"

#ifndef SHERPA_EMBED_ASR_HAS_SHERPA
#define SHERPA_EMBED_ASR_HAS_SHERPA 0
#endif
#if SHERPA_EMBED_ASR_HAS_SHERPA
#include "sherpa-onnx/c-api/c-api.h"
#endif

namespace sherpa_embed_asr {
using namespace diar_detail;  // NOLINT

void L2Normalize(std::vector<float>* v) {
  double n2 = 0.0;
  for (float x : *v) n2 += static_cast<double>(x) * x;
  const double n = std::sqrt(n2);
  if (n <= 1e-12) {
    std::fill(v->begin(), v->end(), 0.f);
    if (!v->empty()) (*v)[0] = 1.f;
    return;
  }
  for (float& x : *v) x = static_cast<float>(x / n);
}

float Dot(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return 0.f;
  double s = 0.0;
  for (size_t i = 0; i < a.size(); ++i) s += static_cast<double>(a[i]) * b[i];
  return static_cast<float>(s);
}

/* ------------------------------------------------------------------ */
OnlineSpeakerClusterer::OnlineSpeakerClusterer(DiarizationOptions opt)
    : opt_(std::move(opt)) {
  if (opt_.soft_cap <= 0) opt_.soft_cap = 32;
}

OnlineSpeakerClusterer::~OnlineSpeakerClusterer() = default;

bool OnlineSpeakerClusterer::UseTrunk() const {
  return trunk_ && trunk_->emb.Loaded();
}

bool OnlineSpeakerClusterer::LoadModels(std::string* warning) {
  bool ok = true;
  std::string backend = opt_.embed_backend;
  for (char& ch : backend)
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  const bool want_trunk = (backend == "trunk");

  if (want_trunk) {
    CampplusTrunkOptions to;
    to.trunk_model = opt_.trunk_model;
    to.head_model = opt_.head_model;
    to.sample_rate = opt_.sample_rate;
    to.num_threads = opt_.num_threads > 0 ? opt_.num_threads : 1;
    to.share_trunk = opt_.embed_trunk_share;
    trunk_ = std::make_unique<TrunkEmbedder>();
    std::string err;
    if (!trunk_->emb.Load(to, &err)) {
      trunk_.reset();
      ok = false;
      if (warning) *warning += "trunk_embed_missing: " + err + "; ";
    }
  }

#if SHERPA_EMBED_ASR_HAS_SHERPA
  /* Product default (host) and trunk fallback both use sherpa CAM++. */
  if (!want_trunk || !UseTrunk()) {
    if (!opt_.embedding_model.empty()) {
      SherpaOnnxSpeakerEmbeddingExtractorConfig c{};
      c.model = opt_.embedding_model.c_str();
      c.num_threads = opt_.num_threads > 0 ? opt_.num_threads : 1;
      c.provider = "cpu";
      extractor_ = std::make_unique<Extractor>();
      extractor_->ex = SherpaOnnxCreateSpeakerEmbeddingExtractor(&c);
      if (!extractor_->ex) {
        extractor_.reset();
        ok = false;
        if (warning) *warning += "embedding_missing: " + opt_.embedding_model + "; ";
      }
    }
  }
#endif
  if (!opt_.segmentation_model.empty() && (opt_.seg_overlap || opt_.seg_aizuchi)) {
    std::string err;
    if (!segmenter_.Load(opt_.segmentation_model, &err)) {
      ok = false;
      if (warning) *warning += "segmentation_missing: " + err + "; ";
    }
  }
  return ok;
}

bool OnlineSpeakerClusterer::EmbeddingLoaded() const {
  if (UseTrunk()) return true;
#if SHERPA_EMBED_ASR_HAS_SHERPA
  return extractor_ && extractor_->ex;
#else
  return false;
#endif
}

void OnlineSpeakerClusterer::Reset() {
  prototypes_.clear();
  next_id_ = 0;
  touch_ = 0;
  last_spk_.clear();
  last_end_ = -1e9;
  dim_ = 0;
  history_.clear();
  micro_.clear();
  merged_.clear();
  names_.clear();
  user_pins_.clear();
  created_.clear();
  last_live_relabel_ = 0.0;
  mu_sum_.clear();
  mu_w_ = 0.0;
  mu_n_ = 0;
  ClearEmbedCache();
  embed_cache_.ResetCounters();
  seg_calls_ = 0;
  seg_skips_ = 0;
}

void OnlineSpeakerClusterer::SetSoftCap(int32_t max_prototypes) {
  opt_.soft_cap = max_prototypes <= 0 ? 32 : max_prototypes;
  EnforceSoftCap();
}

/* ------------------------------------------------------------------ */
void OnlineSpeakerClusterer::ClearEmbedCache() const { embed_cache_.Clear(); }

void OnlineSpeakerClusterer::PruneEmbedCache(int64_t keep_after_abs) const {
  embed_cache_.Prune(keep_after_abs);
}

std::vector<float> OnlineSpeakerClusterer::EmbedCached(int64_t abs_start,
                                                       const float* samples,
                                                       int32_t n) const {
  if (!opt_.embed_cache || !samples || n <= 0) {
    embed_cache_.CountCall();
    return Embed(samples, n);
  }
  const EmbedCache::Key key{abs_start, n};
  std::vector<float> out;
  if (embed_cache_.Find(key, &out)) return out;
  out = Embed(samples, n); /* outside the lock: the other thread keeps going */
  if (!out.empty()) embed_cache_.Put(key, out, opt_.embed_cache_max);
  return out;
}

std::vector<float> OnlineSpeakerClusterer::Embed(const float* samples,
                                                 int32_t n) const {
  if (UseTrunk() && samples && n > 0) {
    std::vector<float> out = trunk_->emb.Embed(samples, n);
    if (!out.empty()) return out;
  }
#if SHERPA_EMBED_ASR_HAS_SHERPA
  if (extractor_ && extractor_->ex && samples && n > 0) {
    const SherpaOnnxOnlineStream* s =
        SherpaOnnxSpeakerEmbeddingExtractorCreateStream(extractor_->ex);
    SherpaOnnxOnlineStreamAcceptWaveform(s, opt_.sample_rate, samples, n);
    SherpaOnnxOnlineStreamInputFinished(s);
    std::vector<float> out;
    if (SherpaOnnxSpeakerEmbeddingExtractorIsReady(extractor_->ex, s)) {
      const float* e = SherpaOnnxSpeakerEmbeddingExtractorComputeEmbedding(extractor_->ex, s);
      const int32_t dim = SherpaOnnxSpeakerEmbeddingExtractorDim(extractor_->ex);
      if (e) {
        out.assign(e, e + dim);
        SherpaOnnxSpeakerEmbeddingExtractorDestroyEmbedding(e);
      }
    }
    SherpaOnnxDestroyOnlineStream(s);
    if (!out.empty()) {
      L2Normalize(&out);
      return out;
    }
  }
#endif
  if (!samples || n <= 0) return {};
  return BandFingerprint(samples, n);
}

std::vector<float> OnlineSpeakerClusterer::BandFingerprint(const float* samples,
                                                           int32_t n) const {
  const int bands = std::max(8, opt_.n_bands);
  std::vector<float> out(static_cast<size_t>(bands), 0.f);
  const int nfft = std::min(n, 512);
  if (nfft < 2) {
    out[0] = 1.f;
    return out;
  }
  const int bins = nfft / 2 + 1;
  std::vector<float> mag(static_cast<size_t>(bins), 0.f);
  // MSVC <cmath> omits M_PI unless _USE_MATH_DEFINES; use a portable constant.
  constexpr double k_pi = 3.14159265358979323846;
  for (int k = 0; k < bins; ++k) {
    double re = 0.0, im = 0.0;
    for (int i = 0; i < nfft; ++i) {
      const double w = 0.5 - 0.5 * std::cos(2.0 * k_pi * i / (nfft - 1));
      const double ang = -2.0 * k_pi * k * i / nfft;
      re += samples[i] * w * std::cos(ang);
      im += samples[i] * w * std::sin(ang);
    }
    mag[static_cast<size_t>(k)] = static_cast<float>(std::sqrt(re * re + im * im) + 1e-8);
  }
  for (int b = 0; b < bands; ++b) {
    const int lo = (b * bins) / bands;
    int hi = ((b + 1) * bins) / bands;
    if (hi <= lo) hi = std::min(lo + 1, bins);
    double acc = 0.0;
    for (int k = lo; k < hi; ++k) acc += mag[static_cast<size_t>(k)];
    out[static_cast<size_t>(b)] = static_cast<float>(std::log(acc / std::max(1, hi - lo) + 1e-8));
  }
  L2Normalize(&out);
  return out;
}

/* ------------------------------------------------------------------ */
std::vector<float> OnlineSpeakerClusterer::Similarities(const std::vector<float>& emb) const {
  std::vector<float> s;
  s.reserve(prototypes_.size());
  for (const auto& p : prototypes_)
    s.push_back(p.centroid.size() == emb.size() ? Dot(p.centroid, emb) : 0.f);
  return s;
}

std::vector<double> OnlineSpeakerClusterer::CentredSimilarities(const std::vector<float>& emb) const {
  std::vector<double> out;
  if (!opt_.live_center || mu_sum_.empty() || mu_n_ < opt_.live_center_min_pieces) return out;
  if (mu_sum_.size() != emb.size() || prototypes_.empty()) return out;
  std::vector<double> mu(mu_sum_.size()), e(emb.size());
  for (size_t i = 0; i < mu.size(); ++i) mu[i] = mu_sum_[i] / mu_w_;
  double ne = 0.0;
  for (size_t i = 0; i < e.size(); ++i) {
    e[i] = static_cast<double>(emb[i]) - mu[i];
    ne += e[i] * e[i];
  }
  ne = std::sqrt(ne) + 1e-12;
  for (double& x : e) x /= ne;
  out.assign(prototypes_.size(), 0.0);
  for (size_t k = 0; k < prototypes_.size(); ++k) {
    const auto& c = prototypes_[k].centroid;
    if (c.size() != emb.size() || !AnyNonZero(c)) continue;
    double nc = 0.0, d = 0.0;
    std::vector<double> v(c.size());
    for (size_t i = 0; i < c.size(); ++i) {
      v[i] = static_cast<double>(c[i]) - mu[i];
      nc += v[i] * v[i];
    }
    nc = std::sqrt(nc) + 1e-12;
    for (size_t i = 0; i < c.size(); ++i) d += (v[i] / nc) * e[i];
    out[k] = d;
  }
  return out;
}

int OnlineSpeakerClusterer::IndexOf(const std::string& id) const {
  for (size_t i = 0; i < prototypes_.size(); ++i)
    if (prototypes_[i].spk_id == id) return static_cast<int>(i);
  return -1;
}

std::string OnlineSpeakerClusterer::TouchProto(int index, double t1) {
  Prototype& p = prototypes_[static_cast<size_t>(index)];
  ++p.uses;
  p.touch = ++touch_;
  p.last_end = std::max(p.last_end, t1);
  last_spk_ = p.spk_id;
  last_end_ = t1;
  return p.spk_id;
}

std::string OnlineSpeakerClusterer::UpdateProto(int index, const std::vector<float>& emb,
                                                double t1, double dur) {
  Prototype& p = prototypes_[static_cast<size_t>(index)];
  if (dur >= opt_.min_update_sec) {
    const float mem = static_cast<float>(std::max(1, opt_.speaker_memory));
    const float w = std::min(p.weight, mem);
    const float add = static_cast<float>(std::max(dur, 1e-3));
    if (p.centroid.size() != emb.size() || !AnyNonZero(p.centroid)) {
      p.centroid = emb;
    } else {
      for (size_t k = 0; k < emb.size(); ++k) p.centroid[k] = p.centroid[k] * w + emb[k] * add;
      L2Normalize(&p.centroid);
    }
    p.weight = w + add;
  }
  return TouchProto(index, t1);
}

std::string OnlineSpeakerClusterer::NewSpeaker(const std::vector<float>& emb, double t1,
                                               double dur) {
  Prototype p;
  p.spk_id = "spk_" + std::to_string(next_id_++);
  p.centroid = emb;
  p.weight = static_cast<float>(std::max(dur, 1e-3));
  p.last_end = t1;
  p.touch = ++touch_;
  if (!dim_ && AnyNonZero(emb)) dim_ = emb.size();
  const std::string id = p.spk_id;
  prototypes_.push_back(std::move(p));
  if (!defer_soft_cap_) {
    const size_t before = prototypes_.size();
    EnforceSoftCap();
    if (prototypes_.size() < before) prototypes_.back().retractable = false; /* merged two others */
  }
  created_.push_back(id);
  last_spk_ = id;
  last_end_ = t1;
  return id;
}

std::vector<std::pair<std::string, int32_t>> OnlineSpeakerClusterer::CreatedSpeakers() const {
  std::vector<std::pair<std::string, int32_t>> out;
  for (const auto& id : created_) {
    const int i = IndexOf(id);
    if (i >= 0) out.emplace_back(id, prototypes_[static_cast<size_t>(i)].uses);
  }
  return out;
}

bool OnlineSpeakerClusterer::Retract(const std::string& spk_id, int32_t uses,
                                     const std::vector<std::pair<std::string, int32_t>>& movable,
                                     std::vector<std::pair<std::string, std::string>>* renames) {
  if (renames) renames->clear();
  const int i = IndexOf(spk_id);
  if (i < 0 || spk_id.rfind("spk_", 0) != 0) return false;
  const Prototype& proto = prototypes_[static_cast<size_t>(i)];
  if (!proto.retractable || proto.uses != uses) return false;
  const int32_t idx = std::atoi(spk_id.c_str() + 4);
  std::vector<std::string> newer;
  for (int32_t k = idx + 1; k < next_id_; ++k) newer.push_back("spk_" + std::to_string(k));
  for (const auto& nid : newer) {
    const int j = IndexOf(nid);
    bool ok = false;
    for (const auto& m : movable)
      if (m.first == nid && j >= 0 && prototypes_[static_cast<size_t>(j)].uses == m.second) ok = true;
    if (!ok) return false;
  }
  std::vector<size_t> drop;
  for (size_t k = 0; k < history_.size(); ++k)
    if (history_[k].spk == spk_id) drop.push_back(k);
  std::vector<int32_t> members(micro_.size(), 0);
  for (const auto& h : history_)
    if (h.micro >= 0) ++members[static_cast<size_t>(h.micro)];
  for (size_t k : drop)
    if (history_[k].micro >= 0) --members[static_cast<size_t>(history_[k].micro)];
  for (size_t k : drop) {
    const HistoryItem& h = history_[k];
    if (h.micro < 0) continue;
    const size_t m = static_cast<size_t>(h.micro);
    if (members[m] > 0)
      for (size_t d = 0; d < h.emb.size(); ++d) micro_[m][d] = micro_[m][d] - h.emb[d];
    const double w = std::max(1e-3, h.t1 - h.t0);
    for (size_t d = 0; d < h.emb.size(); ++d) mu_sum_[d] = mu_sum_[d] - w * h.emb[d];
    mu_w_ -= w;
    --mu_n_;
  }
  for (size_t j = drop.size(); j-- > 0;) history_.erase(history_.begin() + static_cast<std::ptrdiff_t>(drop[j]));
  /* micro-clusters left without members go; later indices move down */
  std::vector<int32_t> remap(micro_.size(), -1);
  std::vector<std::vector<double>> kept_micro;
  for (size_t m = 0; m < micro_.size(); ++m) {
    if (members[m] == 0) continue;
    remap[m] = static_cast<int32_t>(kept_micro.size());
    kept_micro.push_back(std::move(micro_[m]));
  }
  micro_ = std::move(kept_micro);
  for (auto& h : history_)
    if (h.micro >= 0) h.micro = remap[static_cast<size_t>(h.micro)];
  prototypes_.erase(prototypes_.begin() + i);
  if (last_spk_ == spk_id) {
    if (!history_.empty()) {
      last_spk_ = history_.back().current;
      last_end_ = history_.back().t1;
    } else {
      last_spk_.clear();
      last_end_ = -1e9;
    }
  }
  auto renamed = [&](const std::string& id) {
    for (const auto& nid : newer)
      if (id == nid) return "spk_" + std::to_string(std::atoi(nid.c_str() + 4) - 1);
    return id;
  };
  for (const auto& nid : newer)
    if (renames) renames->emplace_back(nid, renamed(nid));
  for (auto& p : prototypes_) p.spk_id = renamed(p.spk_id);
  for (auto& h : history_) {
    h.spk = renamed(h.spk);
    h.current = renamed(h.current);
  }
  last_spk_ = renamed(last_spk_);
  std::vector<std::string> kept;
  for (const auto& c : created_)
    if (c != spk_id) kept.push_back(renamed(c));
  created_ = kept;
  --next_id_;
  return true;
}

std::string OnlineSpeakerClusterer::GapOrNew(double t0, double t1) {
  if (!last_spk_.empty() && (t0 - last_end_) <= opt_.speaker_gap_seconds) {
    last_end_ = t1;
    const int i = IndexOf(last_spk_);
    if (i >= 0) ++prototypes_[static_cast<size_t>(i)].uses;
    return last_spk_;
  }
  return NewSpeaker(std::vector<float>(dim_ ? dim_ : 1, 0.f), t1, 0.0);
}

void OnlineSpeakerClusterer::EnforceSoftCap() {
  int32_t cap = opt_.soft_cap;
  if (opt_.max_speakers > 0) cap = cap > 0 ? std::min(cap, opt_.max_speakers) : opt_.max_speakers;
  if (cap <= 0) return;
  while (static_cast<int32_t>(prototypes_.size()) > cap) {
    size_t victim = 0;
    for (size_t i = 1; i < prototypes_.size(); ++i)
      if (prototypes_[i].touch < prototypes_[victim].touch) victim = i;
    int best = -1;
    float best_sim = -2.f;
    for (size_t i = 0; i < prototypes_.size(); ++i) {
      if (i == victim) continue;
      const float s = prototypes_[i].centroid.size() == prototypes_[victim].centroid.size()
                          ? Dot(prototypes_[victim].centroid, prototypes_[i].centroid)
                          : -1.f;
      if (s > best_sim) {
        best_sim = s;
        best = static_cast<int>(i);
      }
    }
    if (best < 0) break;
    Prototype& b = prototypes_[static_cast<size_t>(best)];
    const Prototype& v = prototypes_[victim];
    if (b.centroid.size() == v.centroid.size()) {
      const float w = b.weight + v.weight;
      if (w > 0) {
        for (size_t k = 0; k < b.centroid.size(); ++k)
          b.centroid[k] = b.centroid[k] * b.weight + v.centroid[k] * v.weight;
        L2Normalize(&b.centroid);
      }
      b.weight = w;
    }
    b.last_end = std::max(b.last_end, v.last_end);
    b.uses += v.uses;
    b.retractable = false;
    const std::string victim_id = v.spk_id, best_id = b.spk_id;
    prototypes_.erase(prototypes_.begin() + static_cast<std::ptrdiff_t>(victim));
    if (last_spk_ == victim_id) last_spk_ = best_id;
  }
}

int OnlineSpeakerClusterer::ExemplarSpeaker(const std::vector<float>& emb, double chosen_centred) const {
  if (!opt_.user_exemplars || user_pins_.empty() || mu_w_ <= 0.0 || mu_sum_.size() != emb.size()) return -1;
  std::vector<double> mu(mu_sum_.size()), e(emb.size());
  double ne = 0.0;
  for (size_t i = 0; i < mu.size(); ++i) {
    mu[i] = mu_sum_[i] / mu_w_;
    e[i] = static_cast<double>(emb[i]) - mu[i];
    ne += e[i] * e[i];
  }
  ne = std::sqrt(ne) + 1e-12;
  double best = -2.0;
  std::string who;
  for (const auto& h : history_) {
    const auto it = user_pins_.find(PieceKey(h.t0, h.t1));
    if (it == user_pins_.end() || h.emb.size() != e.size()) continue;
    double d = 0.0, nh = 0.0;
    for (size_t i = 0; i < e.size(); ++i) {
      const double x = h.emb[i] - mu[i];
      d += x * e[i];
      nh += x * x;
    }
    d /= ne * (std::sqrt(nh) + 1e-12);
    if (d > best) {
      best = d;
      who = it->second;
    }
  }
  if (who.empty() || best <= chosen_centred) return -1;
  return IndexOf(Resolve(who));
}

std::string OnlineSpeakerClusterer::AssignEmbedding(const std::vector<float>& in, double t0,
                                                    double t1, bool allow_sticky) {
  if (in.empty()) return GapOrNew(t0, t1);
  std::vector<float> emb = in;
  L2Normalize(&emb);
  if (dim_ && emb.size() != dim_) return GapOrNew(t0, t1);
  const double dur = std::max(0.0, t1 - t0);
  const std::vector<float> sims = Similarities(emb);
  int best_i = -1;
  float best_sim = -1.f;
  for (size_t i = 0; i < sims.size(); ++i)
    if (best_i < 0 || sims[i] > best_sim) {
      best_i = static_cast<int>(i);
      best_sim = sims[i];
    }
  /* live_center: join only when the raw AND the centred cosine pass */
  const std::vector<double> centred = CentredSimilarities(emb);
  std::vector<bool> joinable(sims.size());
  for (size_t i = 0; i < sims.size(); ++i)
    joinable[i] = sims[i] >= opt_.similarity_threshold &&
                  (centred.empty() || centred[i] >= opt_.live_center_threshold);
  if (!centred.empty()) {
    int bc = -1;
    for (size_t i = 0; i < sims.size(); ++i)
      if (joinable[i] && (bc < 0 || centred[i] > centred[static_cast<size_t>(bc)])) bc = static_cast<int>(i);
    if (bc >= 0) best_i = bc;
  }
  (void)best_sim;
  if (best_i >= 0 && joinable[static_cast<size_t>(best_i)]) {
    const int ex = ExemplarSpeaker(emb, centred.empty() ? -2.0 : centred[static_cast<size_t>(best_i)]);
    return UpdateProto(ex >= 0 ? ex : best_i, emb, t1, dur);
  }
  const bool short_piece = best_i >= 0 && dur < opt_.min_new_speaker_sec;
  if (short_piece && opt_.short_centred && !centred.empty()) {
    int bc = 0;
    for (size_t i = 1; i < centred.size(); ++i)
      if (centred[i] > centred[static_cast<size_t>(bc)]) bc = static_cast<int>(i);
    best_i = bc;
  }
  if (short_piece) {
    const int ex = ExemplarSpeaker(emb, centred.empty() ? -2.0 : centred[static_cast<size_t>(best_i)]);
    return TouchProto(ex >= 0 ? ex : best_i, t1); /* nearest, not sticky */
  }
  if (allow_sticky && dur < opt_.sticky_max_sec && !last_spk_.empty() &&
      (t0 - last_end_) <= opt_.speaker_gap_seconds) {
    const int li = IndexOf(last_spk_);
    if (li >= 0) {
      const float sticky = std::min(opt_.sticky_similarity, opt_.similarity_threshold);
      const bool seed = !AnyNonZero(prototypes_[static_cast<size_t>(li)].centroid);
      bool ok = sims[static_cast<size_t>(li)] >= sticky;
      if (ok && !centred.empty())
        ok = centred[static_cast<size_t>(li)] >= std::min(opt_.live_center_sticky, opt_.live_center_threshold);
      if (seed || ok) return UpdateProto(li, emb, t1, dur);
    }
  }
  /* python expected_speakers: past it, a further voice needs a longer piece */
  if (opt_.expected_speakers > 0 && best_i >= 0 &&
      static_cast<int32_t>(prototypes_.size()) >= opt_.expected_speakers && dur < opt_.extra_speaker_min_sec)
    return TouchProto(best_i, t1);
  return NewSpeaker(emb, t1, dur);
}

std::string OnlineSpeakerClusterer::Assign(const float* samples, int32_t n, double t0,
                                           double t1) {
  return AssignEmbedding(Embed(samples, n), t0, t1, true);
}

/* ------------------------------------------------------------------ */
}  // namespace sherpa_embed_asr
