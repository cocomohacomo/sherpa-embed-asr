/**
 * @file diarization_internal.hpp
 * @brief Helpers shared by the diarization translation units (R5 split of
 *        diarization.cpp). Internal; not installed.
 */
#ifndef SHERPA_EMBED_ASR_DIARIZATION_INTERNAL_HPP_
#define SHERPA_EMBED_ASR_DIARIZATION_INTERNAL_HPP_

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "sherpa_embed_asr/campplus_trunk.hpp"
#include "sherpa_embed_asr/diarization.hpp"

#ifndef SHERPA_EMBED_ASR_HAS_SHERPA
#define SHERPA_EMBED_ASR_HAS_SHERPA 0
#endif
#if SHERPA_EMBED_ASR_HAS_SHERPA
#include "sherpa-onnx/c-api/c-api.h"
#endif

namespace sherpa_embed_asr {
namespace diar_detail {

/* Relabel clusters micro clusters with an m x m matrix of doubles (8 m^2
 * bytes, per clustering run): m is capped so a long session cannot ask for
 * gigabytes (20000 items, one micro each: ~3 GB). Past the cap a long piece
 * joins its nearest micro cluster even below relabel_micro_threshold; up to
 * the cap (~2 h of 2.5 s pieces in the worst case, one micro a piece) the
 * result is unchanged. 3072: <= 72 MB a matrix. */
constexpr size_t kRelabelMaxMicro = 3072;

inline bool AnyNonZero(const std::vector<float>& v) {
  for (float x : v)
    if (x != 0.f) return true;
  return false;
}

/* numpy.percentile (linear interpolation). */
inline double Percentile(std::vector<double> v, double q) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  const double pos = q / 100.0 * static_cast<double>(v.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(pos));
  const size_t hi = std::min(v.size() - 1, lo + 1);
  return v[lo] + (v[hi] - v[lo]) * (pos - static_cast<double>(lo));
}

inline int32_t Quietest(const float* audio, int32_t n, int32_t center, int32_t radius,
                 int32_t frame) {
  const int32_t lo = std::max(0, center - radius);
  const int32_t hi = std::min(n - frame, center + radius);
  if (frame <= 0 || hi <= lo) return center;
  std::vector<double> csum(static_cast<size_t>(hi - lo + frame) + 1, 0.0);
  for (int32_t i = 0; i < hi - lo + frame; ++i) {
    const double x = audio[lo + i];
    csum[static_cast<size_t>(i) + 1] = csum[static_cast<size_t>(i)] + x * x;
  }
  int32_t best = 0;
  double best_e = std::numeric_limits<double>::infinity();
  for (int32_t i = 0; i <= hi - lo; ++i) {
    const double e = csum[static_cast<size_t>(i + frame)] - csum[static_cast<size_t>(i)];
    if (e < best_e) {
      best_e = e;
      best = i;
    }
  }
  return lo + best + frame / 2;
}

/* python _pause_center: middle sample of the paused run nearest center
 * (only runs overlapping center +- radius); -1 when there is none. */
inline int32_t PauseCenter(const std::vector<bool>& mask, int32_t center, int32_t radius, int32_t frame) {
  if (mask.empty() || frame <= 0) return -1;
  const int32_t nf = static_cast<int32_t>(mask.size());
  const int32_t lo = center - radius;
  const int32_t f_lo = lo <= 0 ? 0 : lo / frame;
  const int32_t f_hi = std::min(nf, (center + radius) / frame + 1);
  int32_t best = -1;
  int64_t best_d = -1;
  int32_t i = f_lo;
  while (i < f_hi) {
    if (!mask[static_cast<size_t>(i)]) {
      ++i;
      continue;
    }
    int32_t a = i;
    while (a > 0 && mask[static_cast<size_t>(a - 1)]) --a;
    int32_t b = i;
    while (b < nf && mask[static_cast<size_t>(b)]) ++b;
    const int32_t mid = static_cast<int32_t>((static_cast<int64_t>(a) + b) * frame / 2);
    const int64_t d = std::llabs(static_cast<int64_t>(mid) - center);
    if (best_d < 0 || d < best_d) {
      best = mid;
      best_d = d;
    }
    i = b;
  }
  return best;
}

inline std::vector<float> MeanNormalized(const std::vector<std::vector<float>>& w,
                                  const std::vector<int>& idx) {
  std::vector<float> m(w[static_cast<size_t>(idx[0])].size(), 0.f);
  for (int i : idx)
    for (size_t k = 0; k < m.size(); ++k) m[k] += w[static_cast<size_t>(i)][k];
  for (float& x : m) x /= static_cast<float>(idx.size());
  L2Normalize(&m);
  return m;
}

inline bool WindowsMissing(const std::vector<std::vector<float>>& w,
                    const std::vector<int>& idx) {
  if (idx.empty()) return true;
  for (int i : idx)
    if (w[static_cast<size_t>(i)].empty()) return true;
  return false;
}

inline void ContextWindows(const std::vector<int32_t>& starts, int32_t b, int32_t win,
                    std::vector<int>* left, std::vector<int>* right) {
  left->clear();
  right->clear();
  for (size_t j = 0; j < starts.size(); ++j) {
    if (starts[j] + win <= b) left->push_back(static_cast<int>(j));
    if (starts[j] >= b) right->push_back(static_cast<int>(j));
  }
  if (left->size() > 2) left->erase(left->begin(), left->end() - 2);
  if (right->size() > 2) right->resize(2);
}

/* python _pause_mask: frames inside quiet runs of >= min_sec. */
inline std::vector<bool> PauseMask(const float* audio, int32_t n, int32_t sr, float min_sec, float rel_db) {
  const int32_t frame = std::max(1, static_cast<int32_t>(0.02 * sr));
  const int32_t nf = n / frame;
  if (nf < 3 || min_sec <= 0) return {};
  std::vector<double> db(static_cast<size_t>(nf));
  for (int32_t f = 0; f < nf; ++f) {
    double s = 0.0;
    for (int32_t i = 0; i < frame; ++i) {
      const double x = audio[static_cast<size_t>(f) * frame + i];
      s += x * x;
    }
    db[static_cast<size_t>(f)] = 20.0 * std::log10(std::sqrt(s / frame + 1e-12));
  }
  const double floor_db = Percentile(db, 90.0) - rel_db;
  const int32_t need = std::max(1, static_cast<int32_t>(std::lround(min_sec / 0.02)));
  std::vector<bool> out(static_cast<size_t>(nf), false);
  int32_t i = 0;
  while (i < nf) {
    if (!(db[static_cast<size_t>(i)] < floor_db)) {
      ++i;
      continue;
    }
    int32_t j = i;
    while (j < nf && db[static_cast<size_t>(j)] < floor_db) ++j;
    if (j - i >= need)
      for (int32_t k = i; k < j; ++k) out[static_cast<size_t>(k)] = true;
    i = j;
  }
  return out;
}

inline std::vector<OverlapRange> ClipOv(const std::vector<OverlapRange>& ovs,
                                 int32_t lo, int32_t hi) {
  std::vector<OverlapRange> out;
  for (const auto& o : ovs) {
    const int32_t a = std::max(o.start, lo), b = std::min(o.end, hi);
    if (b > a) out.push_back({a, b, o.speaker});
  }
  return out;
}

/* Contiguous runs of mask over frame indices idx (half-open frame ids). */
inline std::vector<std::pair<int32_t, int32_t>> Runs(const std::vector<bool>& mask,
                                              const std::vector<int32_t>& idx,
                                              int32_t min_frames) {
  std::vector<std::pair<int32_t, int32_t>> runs;
  int start = -1;
  for (size_t j = 0; j < mask.size(); ++j) {
    if (mask[j] && start < 0) {
      start = static_cast<int>(j);
    } else if (!mask[j] && start >= 0) {
      if (static_cast<int32_t>(j) - start >= min_frames)
        runs.emplace_back(idx[static_cast<size_t>(start)], idx[j - 1] + 1);
      start = -1;
    }
  }
  if (start >= 0 && static_cast<int32_t>(mask.size()) - start >= min_frames)
    runs.emplace_back(idx[static_cast<size_t>(start)], idx.back() + 1);
  return runs;
}

}  // namespace diar_detail

struct OnlineSpeakerClusterer::Extractor {
#if SHERPA_EMBED_ASR_HAS_SHERPA
  const SherpaOnnxSpeakerEmbeddingExtractor* ex = nullptr;
  ~Extractor() {
    if (ex) SherpaOnnxDestroySpeakerEmbeddingExtractor(ex);
  }
#endif
};

struct OnlineSpeakerClusterer::TrunkEmbedder {
  CampplusTrunkEmbedder emb;
};

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_DIARIZATION_INTERNAL_HPP_ */
