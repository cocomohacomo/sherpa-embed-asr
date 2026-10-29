/**
 * @file diarization.cpp
 * @brief Unbounded online clustering implementation (Phase 2/3).
 *
 * Soft-cap is an RSS guard. Product default is unbounded speakers —
 * do NOT clamp to suite MAX_SPEAKERS=3.
 */
#include "asr_sherpa_lfm/diarization.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>

namespace asr_sherpa_lfm {
namespace {

constexpr float kEps = 1e-8f;

}  // namespace

OnlineSpeakerClusterer::OnlineSpeakerClusterer(DiarizationOptions opt)
    : opt_(opt) {
  if (opt_.soft_cap <= 0) {
    opt_.soft_cap = 32;
  }
}

void OnlineSpeakerClusterer::Reset() {
  prototypes_.clear();
  next_id_ = 0;
  touch_ = 0;
  last_spk_.clear();
  last_end_ = -1e9;
}

void OnlineSpeakerClusterer::SetSoftCap(int32_t max_prototypes) {
  opt_.soft_cap = max_prototypes <= 0 ? 32 : max_prototypes;
  EnforceSoftCap();
}

void OnlineSpeakerClusterer::L2Normalize(std::vector<float>* v) {
  float n2 = 0.f;
  for (float x : *v) {
    n2 += x * x;
  }
  const float n = std::sqrt(n2);
  if (n <= 1e-12f) {
    std::fill(v->begin(), v->end(), 0.f);
    if (!v->empty()) {
      (*v)[0] = 1.f;
    }
    return;
  }
  for (float& x : *v) {
    x /= n;
  }
}

float OnlineSpeakerClusterer::Dot(const std::vector<float>& a,
                                  const std::vector<float>& b) {
  const size_t n = std::min(a.size(), b.size());
  float s = 0.f;
  for (size_t i = 0; i < n; ++i) {
    s += a[i] * b[i];
  }
  return s;
}

std::vector<float> OnlineSpeakerClusterer::Embed(const float* samples,
                                                 int32_t n) const {
  const int bands = std::max(8, opt_.n_bands);
  std::vector<float> out(static_cast<size_t>(bands), 0.f);
  if (!samples || n <= 0) {
    out[0] = 1.f;
    return out;
  }
  const int nfft = std::min(n, 512);
  std::vector<float> windowed(static_cast<size_t>(nfft), 0.f);
  for (int i = 0; i < nfft; ++i) {
    const float w =
        0.5f - 0.5f * std::cos(2.f * 3.14159265f * static_cast<float>(i) /
                               static_cast<float>(nfft - 1));
    windowed[static_cast<size_t>(i)] = samples[i] * w;
  }
  const int bins = nfft / 2 + 1;
  std::vector<float> mag(static_cast<size_t>(bins), 0.f);
  for (int k = 0; k < bins; ++k) {
    float re = 0.f;
    float im = 0.f;
    for (int i = 0; i < nfft; ++i) {
      const float ang =
          -2.f * 3.14159265f * static_cast<float>(k) * static_cast<float>(i) /
          static_cast<float>(nfft);
      re += windowed[static_cast<size_t>(i)] * std::cos(ang);
      im += windowed[static_cast<size_t>(i)] * std::sin(ang);
    }
    mag[static_cast<size_t>(k)] = std::sqrt(re * re + im * im) + kEps;
  }
  for (int b = 0; b < bands; ++b) {
    const int lo = (b * bins) / bands;
    int hi = ((b + 1) * bins) / bands;
    if (hi <= lo) {
      hi = std::min(lo + 1, bins);
    }
    float acc = 0.f;
    for (int k = lo; k < hi; ++k) {
      acc += mag[static_cast<size_t>(k)];
    }
    out[static_cast<size_t>(b)] =
        std::log(acc / static_cast<float>(hi - lo) + kEps);
  }
  L2Normalize(&out);
  return out;
}

std::string OnlineSpeakerClusterer::NewSpeaker(const std::vector<float>& emb,
                                               double t1) {
  std::ostringstream oss;
  oss << "spk_" << next_id_++;
  const std::string id = oss.str();
  Prototype p;
  p.spk_id = id;
  p.centroid = emb;
  p.weight = 1.f;
  p.last_end = t1;
  p.touch = ++touch_;
  prototypes_.push_back(std::move(p));
  EnforceSoftCap();
  last_spk_ = id;
  last_end_ = t1;
  /* If soft-cap merged the brand-new id away, fall back to nearest kept. */
  bool found = false;
  for (const auto& proto : prototypes_) {
    if (proto.spk_id == id) {
      found = true;
      break;
    }
  }
  if (!found && !prototypes_.empty()) {
    last_spk_ = prototypes_.back().spk_id;
  }
  return last_spk_;
}

std::string OnlineSpeakerClusterer::GapOrNew(double t0, double t1) {
  if (!last_spk_.empty() &&
      (t0 - last_end_) <= static_cast<double>(opt_.speaker_gap_seconds)) {
    last_end_ = t1;
    return last_spk_;
  }
  std::vector<float> emb(static_cast<size_t>(std::max(8, opt_.n_bands)), 0.f);
  emb[0] = 1.f;
  L2Normalize(&emb);
  return NewSpeaker(emb, t1);
}

void OnlineSpeakerClusterer::EnforceSoftCap() {
  int32_t cap = opt_.soft_cap > 0 ? opt_.soft_cap : 32;
  if (opt_.max_speakers > 0) {
    cap = std::min(cap, opt_.max_speakers);
  }
  while (static_cast<int32_t>(prototypes_.size()) > cap) {
    auto victim = std::min_element(
        prototypes_.begin(), prototypes_.end(),
        [](const Prototype& a, const Prototype& b) {
          return a.touch < b.touch;
        });
    if (victim == prototypes_.end()) {
      break;
    }
    int best = -1;
    float best_sim = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < static_cast<int>(prototypes_.size()); ++i) {
      if (&prototypes_[static_cast<size_t>(i)] == &(*victim)) {
        continue;
      }
      const float sim =
          Dot(victim->centroid, prototypes_[static_cast<size_t>(i)].centroid);
      if (sim > best_sim) {
        best_sim = sim;
        best = i;
      }
    }
    if (best < 0) {
      prototypes_.erase(victim);
      continue;
    }
    auto& keep = prototypes_[static_cast<size_t>(best)];
    const float w = keep.weight + victim->weight;
    for (size_t d = 0; d < keep.centroid.size(); ++d) {
      const float vc =
          d < victim->centroid.size() ? victim->centroid[d] : 0.f;
      keep.centroid[d] =
          (keep.centroid[d] * keep.weight + vc * victim->weight) / w;
    }
    L2Normalize(&keep.centroid);
    keep.weight = w;
    keep.last_end = std::max(keep.last_end, victim->last_end);
    prototypes_.erase(victim);
  }
}

std::string OnlineSpeakerClusterer::Assign(const float* samples,
                                           int32_t num_samples,
                                           double t0,
                                           double t1) {
  if (!samples || num_samples <= 0) {
    return GapOrNew(t0, t1);
  }
  std::vector<float> emb = Embed(samples, num_samples);
  int best_i = -1;
  float best_sim = -1.f;
  for (int i = 0; i < static_cast<int>(prototypes_.size()); ++i) {
    const float sim = Dot(emb, prototypes_[static_cast<size_t>(i)].centroid);
    if (sim > best_sim) {
      best_sim = sim;
      best_i = i;
    }
  }
  if (best_i >= 0 && best_sim >= opt_.similarity_threshold) {
    auto& proto = prototypes_[static_cast<size_t>(best_i)];
    const float mem =
        static_cast<float>(std::max(1, opt_.speaker_memory));
    const float w = std::min(proto.weight, mem - 1.f);
    for (size_t d = 0; d < proto.centroid.size(); ++d) {
      const float e = d < emb.size() ? emb[d] : 0.f;
      proto.centroid[d] = (proto.centroid[d] * w + e) / (w + 1.f);
    }
    L2Normalize(&proto.centroid);
    proto.weight = w + 1.f;
    proto.last_end = t1;
    proto.touch = ++touch_;
    last_spk_ = proto.spk_id;
    last_end_ = t1;
    return proto.spk_id;
  }
  return NewSpeaker(emb, t1);
}

}  // namespace asr_sherpa_lfm

#include "asr_sherpa_lfm/asr_c_api.h"

extern "C" {

ASR_API int asr_diarization_available(void) { return 1; }

}  /* extern "C" */
