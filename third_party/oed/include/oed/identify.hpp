/**
 * @file identify.hpp
 * @brief Header-only port of oed's enrolled-speaker identification for native hosts
 *        (sherpa-embed-asr OnlineSpeakerClusterer::AssignEmbedding hook).
 *
 * Mirrors python: oed.scoring (Calibrator.llr, posteriors, decide) and
 * oed.profiles.ProfileStore.score(mode="mean") over a *profile bundle*
 * exported by scripts/export_profile_bundle.py (centroids only; the full
 * ProfileStore with samples / history stays on the management side).
 *
 * Bundle layout (little endian):
 *   char[8]  "OEDBNDL1"
 *   u32 dim, u32 n_speakers, f64 beta[4], f64 prior_unknown,
 *   f64 policy[6] = accept, unknown, margin, min_dur, min_snr, min_profile_quality
 *   u32 len + bytes model_id
 *   per speaker: u32 len + bytes id, u32 len + bytes display name, f32 quality, f32 centroid[dim]
 */
#ifndef OED_IDENTIFY_HPP_
#define OED_IDENTIFY_HPP_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace oed {

struct Policy {
  double accept = 0.95, unknown = 0.95, margin = 0.30, min_dur = 0.8, min_snr = 5.0, min_profile_quality = 0.3;
};

struct Candidate {
  std::string speaker;  /* "unknown" for the open-set hypothesis */
  double llr = 0.0;     /* NaN for "unknown" */
  double posterior = 0.0;
};

struct Decision {
  std::string status;   /* identified | unknown | unidentifiable */
  std::string speaker;  /* enrolled id when identified */
  double confidence = 0.0;
  double evidence_quality = 0.0;
  std::vector<std::string> reasons;
  std::vector<Candidate> candidates;
};

struct Speaker {
  std::string id, name;
  float quality = 1.f;
  std::vector<float> centroid;  /* L2-normalized */
};

class Identifier {
 public:
  bool Load(const std::string& path, std::string* err = nullptr) {
    std::ifstream f(path, std::ios::binary);
    return Load(f, err);
  }
  /* the OEDBNDL1 bytes from any stream (a host reads the file its own way:
   * wide paths on Windows) */
  bool Load(std::istream& f, std::string* err = nullptr) {
    char magic[8];
    if (!f.read(magic, 8) || std::memcmp(magic, "OEDBNDL1", 8) != 0) return Fail(err, "bad magic");
    uint32_t dim = 0, n = 0;
    if (!Rd(f, &dim) || !Rd(f, &n)) return Fail(err, "truncated header");
    for (double& b : beta_) if (!Rd(f, &b)) return Fail(err, "truncated beta");
    if (!Rd(f, &prior_unknown_)) return Fail(err, "truncated prior");
    double* pol[6] = {&policy_.accept, &policy_.unknown, &policy_.margin, &policy_.min_dur, &policy_.min_snr, &policy_.min_profile_quality};
    for (double* p : pol) if (!Rd(f, p)) return Fail(err, "truncated policy");
    if (!RdStr(f, &model_id_)) return Fail(err, "truncated model id");
    speakers_.clear();
    for (uint32_t i = 0; i < n; ++i) {
      Speaker s;
      if (!RdStr(f, &s.id) || !RdStr(f, &s.name) || !Rd(f, &s.quality)) return Fail(err, "truncated speaker");
      s.centroid.resize(dim);
      if (!f.read(reinterpret_cast<char*>(s.centroid.data()), sizeof(float) * dim)) return Fail(err, "truncated centroid");
      speakers_.push_back(std::move(s));
    }
    dim_ = dim;
    return true;
  }

  bool Enabled() const { return !speakers_.empty(); }
  size_t Dim() const { return dim_; }
  const std::string& ModelId() const { return model_id_; }
  const std::vector<Speaker>& Speakers() const { return speakers_; }
  Policy& MutablePolicy() { return policy_; }

  /** Calibrated LLR for raw cosine s at piece duration dur (python Calibrator.llr). */
  double Llr(double s, double dur) const {
    const double ld = std::log(std::max(dur, 1e-3));
    return beta_[0] * s + beta_[1] * s * ld + beta_[2] * ld + beta_[3];
  }

  /** emb: any-norm embedding of one piece; dur: its speech seconds. */
  Decision Decide(const std::vector<float>& emb, double dur, double snr = 30.0, bool overlap = false,
                  size_t top_k = 3) const {
    Decision d;
    if (speakers_.empty() || emb.size() != dim_) {
      d.status = "unidentifiable";
      d.reasons.push_back("no_profiles");
      return d;
    }
    double nrm = 0.0;
    for (float v : emb) nrm += double(v) * v;
    nrm = std::sqrt(nrm) + 1e-9;
    const size_t n = speakers_.size();
    std::vector<double> llr(n), logit(n + 1);
    for (size_t i = 0; i < n; ++i) {
      double s = 0.0;
      for (size_t k = 0; k < dim_; ++k) s += double(speakers_[i].centroid[k]) * emb[k];
      llr[i] = Llr(s / nrm, dur);
      logit[i] = llr[i] + std::log((1.0 - prior_unknown_) / n);
    }
    logit[n] = std::log(prior_unknown_);
    const double mx = *std::max_element(logit.begin(), logit.end());
    double z = 0.0;
    for (double& l : logit) { l = std::exp(l - mx); z += l; }
    std::vector<double> post(n + 1);
    for (size_t i = 0; i <= n; ++i) post[i] = logit[i] / z;

    std::vector<size_t> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return post[a] > post[b]; });
    for (size_t j = 0; j < std::min(top_k, n); ++j)
      d.candidates.push_back({speakers_[order[j]].id, llr[order[j]], post[order[j]]});
    d.candidates.push_back({"unknown", std::nan(""), post[n]});

    if (dur < policy_.min_dur) d.reasons.push_back("too_short");
    if (snr < policy_.min_snr) d.reasons.push_back("low_snr");
    if (overlap) d.reasons.push_back("overlap_contaminated");
    const size_t top = order[0];
    const double p1 = post[top], p2 = n > 1 ? post[order[1]] : 0.0, pu = post[n];
    d.evidence_quality = EvidenceQuality(dur, snr);
    const bool hard = !d.reasons.empty();
    if (!hard && pu >= policy_.unknown) { d.status = "unknown"; d.confidence = pu; return d; }
    if (!hard && p1 >= policy_.accept && p1 - std::max(p2, pu) >= policy_.margin) {
      if (speakers_[top].quality < policy_.min_profile_quality) {
        d.reasons.push_back("profile_weak");
      } else {
        d.status = "identified"; d.speaker = speakers_[top].id; d.confidence = p1; return d;
      }
    }
    if (!hard) {
      if (p1 - std::max(p2, pu) < policy_.margin) d.reasons.push_back("ambiguous");
      if (std::max(p1, pu) < std::min(policy_.accept, policy_.unknown)) d.reasons.push_back("low_confidence");
      if (d.reasons.empty()) d.reasons.push_back("low_confidence");
    }
    d.status = "unidentifiable";
    d.confidence = std::max(p1, pu);
    return d;
  }

  static double EvidenceQuality(double dur, double snr) {
    const double qd = 1.0 / (1.0 + std::exp(-3.0 * (std::log(std::max(dur, 1e-3)) - std::log(1.0))));
    const double qs = 1.0 / (1.0 + std::exp(-(snr - 8.0) / 3.0));
    return qd * qs;
  }

 private:
  template <class T> static bool Rd(std::istream& f, T* v) { return bool(f.read(reinterpret_cast<char*>(v), sizeof(T))); }
  static bool RdStr(std::istream& f, std::string* s) {
    uint32_t len = 0;
    if (!Rd(f, &len) || len > (1u << 20)) return false;
    s->assign(len, '\0');
    return len == 0 || bool(f.read(&(*s)[0], len));
  }
  static bool Fail(std::string* err, const char* m) { if (err) *err = m; return false; }

  size_t dim_ = 0;
  double beta_[4] = {12.0, 0.0, 0.0, -4.0};
  double prior_unknown_ = 0.25;
  Policy policy_;
  std::string model_id_;
  std::vector<Speaker> speakers_;
};

}  // namespace oed

#endif  /* OED_IDENTIFY_HPP_ */
