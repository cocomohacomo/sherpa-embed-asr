/**
 * @file diarization.cpp
 * @brief Native port of python/sherpa_embed_asr/diarization/ (Phase 11–14).
 *
 * Keep this file behaviourally identical to the Python reference; the
 * equivalence test (python/tests/test_native_abi.py) compares both on the
 * same audio.
 */
#include "sherpa_embed_asr/diarization.hpp"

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

namespace {

bool AnyNonZero(const std::vector<float>& v) {
  for (float x : v)
    if (x != 0.f) return true;
  return false;
}

/* numpy.percentile (linear interpolation). */
double Percentile(std::vector<double> v, double q) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  const double pos = q / 100.0 * static_cast<double>(v.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(pos));
  const size_t hi = std::min(v.size() - 1, lo + 1);
  return v[lo] + (v[hi] - v[lo]) * (pos - static_cast<double>(lo));
}

int32_t Quietest(const float* audio, int32_t n, int32_t center, int32_t radius,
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
int32_t PauseCenter(const std::vector<bool>& mask, int32_t center, int32_t radius, int32_t frame) {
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

std::vector<float> MeanNormalized(const std::vector<std::vector<float>>& w,
                                  const std::vector<int>& idx) {
  std::vector<float> m(w[static_cast<size_t>(idx[0])].size(), 0.f);
  for (int i : idx)
    for (size_t k = 0; k < m.size(); ++k) m[k] += w[static_cast<size_t>(i)][k];
  for (float& x : m) x /= static_cast<float>(idx.size());
  L2Normalize(&m);
  return m;
}

bool WindowsMissing(const std::vector<std::vector<float>>& w,
                    const std::vector<int>& idx) {
  if (idx.empty()) return true;
  for (int i : idx)
    if (w[static_cast<size_t>(i)].empty()) return true;
  return false;
}

void ContextWindows(const std::vector<int32_t>& starts, int32_t b, int32_t win,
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
std::vector<bool> PauseMask(const float* audio, int32_t n, int32_t sr, float min_sec, float rel_db) {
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

std::vector<OverlapRange> ClipOv(const std::vector<OverlapRange>& ovs,
                                 int32_t lo, int32_t hi) {
  std::vector<OverlapRange> out;
  for (const auto& o : ovs) {
    const int32_t a = std::max(o.start, lo), b = std::min(o.end, hi);
    if (b > a) out.push_back({a, b, o.speaker});
  }
  return out;
}

/* Contiguous runs of mask over frame indices idx (half-open frame ids). */
std::vector<std::pair<int32_t, int32_t>> Runs(const std::vector<bool>& mask,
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

}  // namespace

/* ------------------------------------------------------------------ */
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
  created_.clear();
  last_live_relabel_ = 0.0;
  mu_sum_.clear();
  mu_w_ = 0.0;
  mu_n_ = 0;
  ClearEmbedCache();
  embed_calls_ = 0;
  embed_cache_hits_ = 0;
  seg_calls_ = 0;
  seg_skips_ = 0;
}

void OnlineSpeakerClusterer::SetSoftCap(int32_t max_prototypes) {
  opt_.soft_cap = max_prototypes <= 0 ? 32 : max_prototypes;
  EnforceSoftCap();
}

/* ------------------------------------------------------------------ */
void OnlineSpeakerClusterer::ClearEmbedCache() const { embed_cache_.clear(); }

void OnlineSpeakerClusterer::PruneEmbedCache(int64_t keep_after_abs) const {
  for (auto it = embed_cache_.begin(); it != embed_cache_.end();) {
    if (it->first.abs_start + it->first.n <= keep_after_abs)
      it = embed_cache_.erase(it);
    else
      ++it;
  }
}

std::vector<float> OnlineSpeakerClusterer::EmbedCached(int64_t abs_start,
                                                       const float* samples,
                                                       int32_t n) const {
  ++embed_calls_;
  if (!opt_.embed_cache || !samples || n <= 0) return Embed(samples, n);
  const EmbedCacheKey key{abs_start, n};
  auto it = embed_cache_.find(key);
  if (it != embed_cache_.end()) {
    ++embed_cache_hits_;
    return it->second;
  }
  std::vector<float> out = Embed(samples, n);
  if (out.empty()) return out;
  const int32_t cap = std::max(1, opt_.embed_cache_max);
  while (static_cast<int32_t>(embed_cache_.size()) >= cap) {
    embed_cache_.erase(embed_cache_.begin());
  }
  embed_cache_.emplace(key, out);
  return out;
}

void OnlineSpeakerClusterer::SeedPlanWindows(int64_t stream_origin,
                                             const float* audio, int32_t n,
                                             int32_t center) const {
  if (!opt_.embed_cache || !audio || n <= 0 || center < 0) return;
  const int32_t sr = opt_.sample_rate;
  const int32_t win = static_cast<int32_t>(opt_.change_window_sec * sr);
  const int32_t hop = std::max(1, static_cast<int32_t>(opt_.change_hop_sec * sr));
  if (win <= 0 || n < win) return;
  /* Same hop grid and ContextWindows(… ≤2 left, ≤2 right) as Plan. */
  std::vector<int32_t> starts;
  for (int32_t s = 0; s + win <= n; s += hop) starts.push_back(s);
  if (!starts.empty() && starts.back() + win < n) starts.push_back(n - win);
  if (starts.empty()) return;
  std::vector<int> left, right;
  ContextWindows(starts, center, win, &left, &right);
  for (int idx : left) {
    const int32_t s = starts[static_cast<size_t>(idx)];
    (void)EmbedCached(stream_origin + s, audio + s, win);
  }
  for (int idx : right) {
    const int32_t s = starts[static_cast<size_t>(idx)];
    (void)EmbedCached(stream_origin + s, audio + s, win);
  }
}

int32_t OnlineSpeakerClusterer::FindTurnCut(const float* audio, int32_t n, int32_t lo,
                                            int32_t hi, int32_t win, float threshold,
                                            float pause_sec, int32_t after,
                                            int64_t stream_origin, int32_t* checked,
                                            int32_t* pause_lo, int32_t* pause_hi) const {
  *checked = after;
  *pause_lo = *pause_hi = -1;
  if (!EmbeddingLoaded() || hi <= lo || win <= 0) return -1;
  PruneEmbedCache(stream_origin);
  const int32_t sr = opt_.sample_rate;
  /* Phase 23: use Plan's hop grid so turn-commit embeds are cache hits in
   * LabelSegment (pause-centred c±win never matched change_hop starts). */
  const int32_t plan_win = static_cast<int32_t>(opt_.change_window_sec * sr);
  const int32_t hop = std::max(1, static_cast<int32_t>(opt_.change_hop_sec * sr));
  const int32_t use_win = plan_win > 0 ? plan_win : win;
  std::vector<int32_t> starts;
  if (use_win > 0 && n >= use_win) {
    for (int32_t s = 0; s + use_win <= n; s += hop) starts.push_back(s);
    if (!starts.empty() && starts.back() + use_win < n) starts.push_back(n - use_win);
  }
  const std::vector<bool> mask = PauseMask(audio, n, sr, pause_sec, opt_.pause_db);
  const int32_t frame = std::max(1, static_cast<int32_t>(0.02 * sr));
  const int32_t nf = static_cast<int32_t>(mask.size());
  int32_t i = 0;
  while (i < nf) {
    if (!mask[static_cast<size_t>(i)]) {
      ++i;
      continue;
    }
    int32_t j = i;
    while (j < nf && mask[static_cast<size_t>(j)]) ++j;
    const int32_t c = ((i + j) / 2) * frame + frame / 2;
    if (c > hi) break;
    if (c >= lo && c > after && c - win >= 0 && c + win <= n) {
      *checked = c;
      float sim = 1.f;
      if (!starts.empty()) {
        std::vector<int> left, right;
        ContextWindows(starts, c, use_win, &left, &right);
        std::vector<std::vector<float>> w(starts.size());
        auto fill = [&](const std::vector<int>& idx) {
          for (int k : idx) {
            const int32_t s = starts[static_cast<size_t>(k)];
            w[static_cast<size_t>(k)] =
                EmbedCached(stream_origin + s, audio + s, use_win);
          }
        };
        fill(left);
        fill(right);
        if (!WindowsMissing(w, left) && !WindowsMissing(w, right))
          sim = Dot(MeanNormalized(w, left), MeanNormalized(w, right));
      } else {
        const auto left = EmbedCached(stream_origin + c - win, audio + c - win, win);
        const auto right = EmbedCached(stream_origin + c, audio + c, win);
        sim = Dot(left, right);
      }
      if (sim < threshold) {
        *pause_lo = i * frame;
        *pause_hi = j * frame;
        return Quietest(audio, n, c, (j - i) * frame / 2, frame);
      }
    }
    i = j;
  }
  return -1;
}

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
    if (best_k >= 0 && best >= opt_.relabel_micro_threshold) {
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
  history_.push_back({t0, t1, std::move(e), spk, micro, spk});
}

namespace {
/* python RELABEL_K_MIN_SEC / RELABEL_K_SHARE */
constexpr double kRelabelKMinSec = 3.0;
constexpr double kRelabelKShare = 0.02;
}  // namespace

std::vector<RelabelSegment> OnlineSpeakerClusterer::Relabel(int32_t num_speakers, bool live) {
  size_t k = num_speakers > 0 ? static_cast<size_t>(num_speakers) : 0;
  std::vector<RelabelSegment> out;
  if (history_.empty()) return out;
  /* groups follow micro order (micro clusters are never empty) */
  const size_t m = micro_.size();
  std::vector<std::vector<size_t>> groups(m);
  for (size_t i = 0; i < history_.size(); ++i)
    if (history_[i].micro >= 0) groups[static_cast<size_t>(history_[i].micro)].push_back(i);
  if (m == 0) {
    for (const auto& h : history_) out.push_back({h.t0, h.t1, h.spk, h.current});
    return out;
  }
  auto dot = [](const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
  };
  const size_t dim0 = history_[groups[0][0]].emb.size();
  /* per-piece vectors: as recorded, or session-centred (python
   * _relabel_vectors); centring needs one embedding dimension. */
  bool center = opt_.relabel_center;
  for (const auto& h : history_)
    if (h.emb.size() != dim0) center = false;
  std::vector<std::vector<double>> vec;
  vec.reserve(history_.size());
  if (center) {
    std::vector<double> mu(dim0, 0.0);
    double wsum = 0.0;
    for (const auto& h : history_) {
      if (h.micro < 0) continue;
      const double w = std::max(1e-3, h.t1 - h.t0);
      for (size_t d = 0; d < dim0; ++d) mu[d] += w * h.emb[d];
      wsum += w;
    }
    for (double& x : mu) x /= wsum;
    for (const auto& h : history_) {
      std::vector<double> v(dim0);
      double nn = 0.0;
      for (size_t d = 0; d < dim0; ++d) {
        v[d] = h.emb[d] - mu[d];
        nn += v[d] * v[d];
      }
      nn = std::sqrt(nn) + 1e-12;
      for (double& x : v) x /= nn;
      vec.push_back(std::move(v));
    }
  } else {
    for (const auto& h : history_) vec.push_back(h.emb);
  }
  /* average linkage from micro-cluster sums (python: M @ M.T) */
  std::vector<std::vector<double>> sums;
  if (center) {
    sums.assign(m, std::vector<double>(dim0, 0.0));
    for (size_t g = 0; g < m; ++g)
      for (size_t i : groups[g])
        for (size_t d = 0; d < dim0; ++d) sums[g][d] += vec[i][d];
  }
  const std::vector<std::vector<double>>& M = center ? sums : micro_;
  /* python _relabel_assign: cluster per history item, automatic (k = 0) or
   * k speakers → n_cl */
  auto cluster = [&](const size_t k, std::vector<int32_t>* assign_out) -> size_t {
    const double merge_thr = center ? opt_.relabel_center_threshold : opt_.relabel_threshold;
    std::vector<std::vector<double>> B(m, std::vector<double>(m, 0.0));
    for (size_t a = 0; a < m; ++a)
      for (size_t b = 0; b < m; ++b) B[a][b] = dot(M[a], M[b]);
    std::vector<double> sizes(m);
    for (size_t a = 0; a < m; ++a) sizes[a] = static_cast<double>(groups[a].size());
    std::vector<size_t> alive(m);
    for (size_t a = 0; a < m; ++a) alive[a] = a;
    std::vector<std::vector<size_t>> members(m);
    for (size_t a = 0; a < m; ++a) members[a] = {a};
    /* python _relabel_merge_k: with a speaker count, merge (no threshold)
     * until no more than k clusters are big; small ones follow. */
    std::vector<double> cdur(m, 0.0);
    double big_sec = 0.0;
    if (k > 0) {
      double total = 0.0;
      for (size_t g = 0; g < m; ++g) {
        for (size_t i : groups[g]) cdur[g] += history_[i].t1 - history_[i].t0;
        total += cdur[g];
      }
      big_sec = std::max(kRelabelKMinSec, kRelabelKShare * total);
    }
    auto n_big = [&]() {
      size_t n = 0;
      for (size_t a : alive) n += cdur[a] >= big_sec ? 1 : 0;
      return n;
    };
    while (k > 0 ? (alive.size() > k && n_big() > k) : alive.size() > 1) {
      double best = -9.0;
      size_t ba = 0, bb = 0;
      for (size_t x = 0; x < alive.size(); ++x)
        for (size_t y = x + 1; y < alive.size(); ++y) {
          const size_t a = alive[x], b = alive[y];
          const double v = B[a][b] / (sizes[a] * sizes[b]);
          if (v > best) {
            best = v;
            ba = a;
            bb = b;
          }
        }
      if (k == 0 && best < merge_thr) break;
      for (size_t q = 0; q < m; ++q) B[ba][q] += B[bb][q];
      for (size_t q = 0; q < m; ++q) B[q][ba] += B[q][bb];
      sizes[ba] += sizes[bb];
      cdur[ba] += cdur[bb];
      members[ba].insert(members[ba].end(), members[bb].begin(), members[bb].end());
      members[bb].clear();
      alive.erase(std::find(alive.begin(), alive.end(), bb));
    }
    std::vector<int32_t> cluster_of(m, 0);
    if (k > 0) {
      /* the k largest clusters keep a slot; the others join the most similar */
      std::vector<size_t> keep = alive;
      std::sort(keep.begin(), keep.end(), [&](size_t a, size_t b) {
        if (cdur[a] != cdur[b]) return cdur[a] > cdur[b];
        return a < b;
      });
      keep.resize(std::min(keep.size(), std::max<size_t>(1, k)));
      std::sort(keep.begin(), keep.end());
      for (size_t c = 0; c < keep.size(); ++c)
        for (size_t g : members[keep[c]]) cluster_of[g] = static_cast<int32_t>(c);
      for (size_t a : alive) {
        if (std::find(keep.begin(), keep.end(), a) != keep.end()) continue;
        int32_t bc = 0;
        double bv = -9.0;
        for (size_t c = 0; c < keep.size(); ++c) {
          const double v = B[a][keep[c]] / (sizes[a] * sizes[keep[c]]);
          if (v > bv) {
            bv = v;
            bc = static_cast<int32_t>(c);
          }
        }
        for (size_t g : members[a]) cluster_of[g] = bc;
      }
      alive = keep;
    } else {
      for (size_t c = 0; c < alive.size(); ++c)
        for (size_t g : members[alive[c]]) cluster_of[g] = static_cast<int32_t>(c);
    }
    const size_t n_cl = alive.size();
    const size_t dim = history_[groups[0][0]].emb.size();
    std::vector<std::vector<double>> cent(n_cl, std::vector<double>(dim, 0.0));
    for (size_t g = 0; g < m; ++g)
      for (size_t i : groups[g])
        for (size_t d = 0; d < dim; ++d) cent[static_cast<size_t>(cluster_of[g])][d] += vec[i][d];
    for (auto& c : cent) {
      double nn = 0.0;
      for (double x : c) nn += x * x;
      nn = std::sqrt(nn) + 1e-12;
      for (double& x : c) x /= nn;
    }
    /* short pieces follow where their live id went (by long-piece speech) */
    std::vector<std::pair<std::string, std::vector<double>>> follow;
    for (const auto& h : history_) {
      if (h.micro < 0) continue;
      const int32_t c = cluster_of[static_cast<size_t>(h.micro)];
      auto it = std::find_if(follow.begin(), follow.end(), [&](const auto& f) { return f.first == h.current; });
      if (it == follow.end()) {
        follow.push_back({h.current, std::vector<double>(n_cl, 0.0)});
        it = follow.end() - 1;
      }
      it->second[static_cast<size_t>(c)] += h.t1 - h.t0;
    }
    auto target_of = [&](const std::string& spk) -> int32_t {
      for (const auto& f : follow) {
        if (f.first != spk) continue;
        int32_t best = -1;
        double bv = -1.0;
        for (size_t c = 0; c < f.second.size(); ++c)
          if (f.second[c] > 0.0 && f.second[c] > bv) {
            bv = f.second[c];
            best = static_cast<int32_t>(c);
          }
        return best;
      }
      return -1;
    };
    std::vector<int32_t> assign(history_.size());
    for (size_t i = 0; i < history_.size(); ++i) {
      const auto& h = history_[i];
      const int32_t tgt = (h.micro < 0 && opt_.relabel_short_follow) ? target_of(h.current) : -1;
      if (h.micro >= 0) {
        assign[i] = cluster_of[static_cast<size_t>(h.micro)];
      } else if (tgt >= 0) {
        assign[i] = tgt;
      } else {
        int32_t bi = 0;
        double bv = -1e300;
        for (size_t c = 0; c < n_cl; ++c) {
          const double v = vec[i].size() == dim ? dot(cent[c], vec[i]) : -1e300;
          if (v > bv) {
            bv = v;
            bi = static_cast<int32_t>(c);
          }
        }
        assign[i] = bi;
      }
    }
    /* python relabel_absorb_share: small clusters go to the nearest large one */
    if (opt_.relabel_absorb_share > 0 && k == 0 && !live) { /* final pass only */
      std::vector<double> size(n_cl, 0.0);
      for (size_t i = 0; i < history_.size(); ++i) size[static_cast<size_t>(assign[i])] += history_[i].t1 - history_[i].t0;
      double all = 0.0;
      for (double v : size) all += v;
      const double floor_sec = opt_.relabel_absorb_share * all;
      std::vector<size_t> major;
      for (size_t c = 0; c < n_cl; ++c)
        if (size[c] >= floor_sec) major.push_back(c);
      if (!major.empty()) {
        std::vector<int32_t> into(n_cl);
        for (size_t c = 0; c < n_cl; ++c) {
          if (std::find(major.begin(), major.end(), c) != major.end()) {
            into[c] = static_cast<int32_t>(c);
            continue;
          }
          size_t best = major[0];
          double bv = -1e300;
          for (size_t mj : major) {
            const double v = dot(cent[c], cent[mj]);
            if (v > bv || (v == bv && mj < best)) { /* python max(key=(sim, -m)) */
              bv = v;
              best = mj;
            }
          }
          into[c] = static_cast<int32_t>(best);
        }
        for (auto& a : assign) a = into[static_cast<size_t>(a)];
      }
    }
    *assign_out = std::move(assign);
    return n_cl;
  };
  /* python _relabel_names: label per history item; commit = false counts
   * only (placeholders for new clusters, no id used up) */
  auto label_all = [&](const std::vector<int32_t>& assign, const size_t n_cl, const size_t k,
                       const bool commit) -> std::vector<std::string> {
    /* cluster -> id: keep the online id sharing the most speech (one-to-one) */
    std::vector<std::pair<std::pair<int32_t, std::string>, double>> share;
    for (size_t i = 0; i < history_.size(); ++i) {
      const std::pair<int32_t, std::string> key{assign[i], history_[i].current};
      auto it = std::find_if(share.begin(), share.end(), [&](const auto& s) { return s.first == key; });
      if (it == share.end()) share.push_back({key, history_[i].t1 - history_[i].t0});
      else it->second += history_[i].t1 - history_[i].t0;
    }
    std::sort(share.begin(), share.end(), [](const auto& a, const auto& b) {
      if (a.second != b.second) return a.second > b.second;
      if (a.first.first != b.first.first) return a.first.first < b.first.first;
      return a.first.second < b.first.second;
    });
    std::vector<std::string> names(n_cl);
    std::vector<std::string> used;
    for (const auto& s : share) {
      const size_t c = static_cast<size_t>(s.first.first);
      if (!names[c].empty() || std::find(used.begin(), used.end(), s.first.second) != used.end()) continue;
      names[c] = s.first.second;
      used.push_back(s.first.second);
    }
    /* a cluster may only introduce a new speaker with enough speech */
    std::vector<double> total(n_cl, 0.0);
    for (size_t i = 0; i < history_.size(); ++i)
      total[static_cast<size_t>(assign[i])] += history_[i].t1 - history_[i].t0;
    for (size_t c = 0; c < n_cl; ++c)
      if (names[c].empty() && (k > 0 || total[c] >= opt_.relabel_min_cluster_sec))
        names[c] = commit ? "spk_" + std::to_string(next_id_++) : std::string(1, '\0') + "new" + std::to_string(c);
    std::vector<std::string> labels(history_.size());
    for (size_t i = 0; i < history_.size(); ++i) {
      const std::string& nm = names[static_cast<size_t>(assign[i])];
      labels[i] = nm.empty() ? history_[i].current : nm;
    }
    return labels;
  };
  std::vector<int32_t> assign;
  size_t n_cl = cluster(0, &assign);
  if (k > 0) {
    std::vector<std::string> labels = label_all(assign, n_cl, 0, false);
    std::sort(labels.begin(), labels.end());
    labels.erase(std::unique(labels.begin(), labels.end()), labels.end());
    if (labels.size() == k) k = 0; /* the automatic result already has k speakers: keep it */
    else n_cl = cluster(k, &assign);
  }
  const std::vector<std::string> labels = label_all(assign, n_cl, k, true);
  for (size_t i = 0; i < history_.size(); ++i)
    out.push_back({history_[i].t0, history_[i].t1, history_[i].spk, labels[i]});
  return out;
}

bool OnlineSpeakerClusterer::MaybeLiveRelabel(double t_now, std::vector<RelabelSegment>* out) {
  if (opt_.live_relabel_sec <= 0 || t_now - last_live_relabel_ < opt_.live_relabel_sec) return false;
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
  if (best_i >= 0 && joinable[static_cast<size_t>(best_i)]) return UpdateProto(best_i, emb, t1, dur);
  const bool short_piece = best_i >= 0 && dur < opt_.min_new_speaker_sec;
  if (short_piece) return TouchProto(best_i, t1); /* nearest, not sticky */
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
void OnlineSpeakerClusterer::Plan(const float* audio, int32_t n, int64_t stream_origin,
                                  std::vector<std::pair<int32_t, int32_t>>* spans,
                                  std::vector<std::vector<float>>* embs) const {
  const int32_t sr = opt_.sample_rate;
  const int32_t win = static_cast<int32_t>(opt_.change_window_sec * sr);
  const int32_t hop = std::max(1, static_cast<int32_t>(opt_.change_hop_sec * sr));
  const int32_t min_piece = static_cast<int32_t>(opt_.min_piece_sec * sr);
  const bool can_split = opt_.change_detection && n >= std::max(2 * min_piece, win + hop);
  spans->clear();
  embs->clear();
  if (!EmbeddingLoaded() || win <= 0 || !can_split) {
    spans->emplace_back(0, n);
    embs->push_back({});
    return;
  }
  std::vector<int32_t> starts;
  for (int32_t s = 0; s + win <= n; s += hop) starts.push_back(s);
  if (starts.back() + win < n) starts.push_back(n - win);
  std::set<int> needed;
  if (opt_.change_cut == "pause_only") {
    const int32_t frame = std::max(1, static_cast<int32_t>(0.02 * sr));
    const std::vector<bool> snap_mask =
        PauseMask(audio, n, sr, opt_.change_snap_pause_sec, opt_.change_snap_db);
    std::vector<int> left, right;
    for (int32_t s : starts) {
      const int32_t b = s + win;
      if (b < min_piece || n - b < min_piece) continue;
      if (PauseCenter(snap_mask, b, hop / 2, frame) < 0) continue;
      ContextWindows(starts, b, win, &left, &right);
      needed.insert(left.begin(), left.end());
      needed.insert(right.begin(), right.end());
    }
  } else {
    for (int i = 0; i < static_cast<int>(starts.size()); ++i) needed.insert(i);
  }
  if (needed.empty()) {
    spans->emplace_back(0, n);
    embs->push_back({});
    return;
  }
  std::vector<std::vector<float>> w(starts.size());
  /* P2: shared-trunk path embeds every needed window in one trunk forward. */
  if (UseTrunk() && opt_.embed_trunk_share) {
    std::vector<int32_t> need_starts;
    need_starts.reserve(needed.size());
    std::vector<int> need_idx;
    need_idx.reserve(needed.size());
    for (int i : needed) {
      need_idx.push_back(i);
      need_starts.push_back(starts[static_cast<size_t>(i)]);
    }
    const auto batch =
        trunk_->emb.EmbedWindows(audio, n, need_starts, win);
    for (size_t k = 0; k < need_idx.size(); ++k) {
      const int i = need_idx[k];
      const int32_t s = need_starts[k];
      w[static_cast<size_t>(i)] = batch[k];
      ++embed_calls_;
      if (opt_.embed_cache && !batch[k].empty()) {
        const EmbedCacheKey key{stream_origin + s, win};
        const int32_t cap = std::max(1, opt_.embed_cache_max);
        while (static_cast<int32_t>(embed_cache_.size()) >= cap)
          embed_cache_.erase(embed_cache_.begin());
        embed_cache_[key] = batch[k];
      }
    }
  } else {
    for (int i : needed) {
      const int32_t s = starts[static_cast<size_t>(i)];
      w[static_cast<size_t>(i)] =
          EmbedCached(stream_origin + s, audio + s, win);
    }
  }
  const std::vector<int32_t> cuts = ChangePoints(audio, n, starts, win, w, min_piece);
  std::vector<int32_t> bounds{0};
  bounds.insert(bounds.end(), cuts.begin(), cuts.end());
  bounds.push_back(n);
  for (size_t i = 0; i + 1 < bounds.size(); ++i) {
    const int32_t a = bounds[i], b = bounds[i + 1];
    std::vector<int> inside;
    for (size_t j = 0; j < starts.size(); ++j)
      if (starts[j] >= a && starts[j] + win <= b) inside.push_back(static_cast<int>(j));
    spans->emplace_back(a, b);
    embs->push_back(WindowsMissing(w, inside) ? std::vector<float>() : MeanNormalized(w, inside));
  }
}

std::vector<int32_t> OnlineSpeakerClusterer::ChangePoints(
    const float* audio, int32_t n, const std::vector<int32_t>& starts, int32_t win,
    const std::vector<std::vector<float>>& w, int32_t min_piece) const {
  const int32_t sr = opt_.sample_rate;
  const std::vector<bool> paused = PauseMask(audio, n, sr, opt_.pause_min_sec, opt_.pause_db);
  const int32_t frame = std::max(1, static_cast<int32_t>(0.02 * sr));
  const int32_t hop_c = static_cast<int32_t>(opt_.change_hop_sec * sr);
  std::vector<std::pair<float, int32_t>> cands;
  for (size_t i = 0; i < starts.size(); ++i) {
    const int32_t b = starts[i] + win;
    if (b < min_piece || n - b < min_piece) continue;
    std::vector<int> left, right;
    ContextWindows(starts, b, win, &left, &right);
    if (WindowsMissing(w, left) || WindowsMissing(w, right)) continue;
    const float sim = Dot(MeanNormalized(w, left), MeanNormalized(w, right));
    float bar = opt_.change_threshold;
    if (!paused.empty()) {
      const int32_t f0 = std::max(0, (b - hop_c / 2) / frame);
      const int32_t f1 = std::min(static_cast<int32_t>(paused.size()), (b + hop_c / 2) / frame + 1);
      for (int32_t f = f0; f < f1; ++f)
        if (paused[static_cast<size_t>(f)]) {
          bar = std::max(opt_.change_threshold, opt_.pause_change_threshold);
          break;
        }
    }
    if (sim < bar) cands.emplace_back(sim, b);
  }
  std::sort(cands.begin(), cands.end());
  std::vector<int32_t> cuts;
  for (const auto& c : cands) {
    bool ok = true;
    for (int32_t x : cuts)
      if (std::abs(c.second - x) < min_piece) ok = false;
    if (ok) cuts.push_back(c.second);
  }
  const int32_t hop = static_cast<int32_t>(opt_.change_hop_sec * sr);
  const std::string& mode = opt_.change_cut;
  const bool use_pause = mode == "pause" || mode == "pause_only";
  const std::vector<bool> snap_mask =
      use_pause ? PauseMask(audio, n, sr, opt_.change_snap_pause_sec, opt_.change_snap_db) : std::vector<bool>();
  std::vector<int32_t> snapped;
  for (int32_t c : cuts) {
    const int32_t p = PauseCenter(snap_mask, c, hop / 2, frame);
    if (p >= 0)
      snapped.push_back(p);
    else if (mode != "pause_only")
      snapped.push_back(Quietest(audio, n, c, hop / 2, static_cast<int32_t>(0.02 * sr)));
  }
  std::sort(snapped.begin(), snapped.end());
  std::vector<int32_t> out;
  int32_t prev = 0;
  for (int32_t c : snapped) {
    if (c - prev >= min_piece / 2 && n - c >= min_piece / 2) {
      out.push_back(c);
      prev = c;
    }
  }
  return out;
}

/* ------------------------------------------------------------------ */
std::string OnlineSpeakerClusterer::Partner(const std::vector<float>& emb,
                                            const std::string& primary) const {
  if (emb.empty() || prototypes_.empty()) return {};
  std::vector<float> e = emb;
  L2Normalize(&e);
  const std::vector<float> sims = Similarities(e);
  std::string best;
  float best_sim = -1.f;
  for (size_t i = 0; i < prototypes_.size(); ++i) {
    if (prototypes_[i].spk_id == primary || !AnyNonZero(prototypes_[i].centroid)) continue;
    if (sims[i] > best_sim) {
      best = prototypes_[i].spk_id;
      best_sim = sims[i];
    }
  }
  return best;
}

std::vector<SpeakerPiece> OnlineSpeakerClusterer::ApplySegmentation(
    const float* audio, int32_t n, double t0, int64_t stream_origin,
    std::vector<SpeakerPiece> pieces) {
  const int32_t sr = opt_.sample_rate;
  const std::vector<int32_t> cls = segmenter_.Frames(audio, n);
  const int32_t nf = static_cast<int32_t>(cls.size());
  std::vector<int32_t> f_lo(static_cast<size_t>(nf)), f_hi(static_cast<size_t>(nf));
  for (int32_t f = 0; f < nf; ++f) {
    const int32_t c = f * kSegFrameShift + kSegFrameSize / 2;
    f_lo[static_cast<size_t>(f)] = std::clamp(c - kSegFrameShift / 2, 0, n);
    f_hi[static_cast<size_t>(f)] = std::clamp(f_lo[static_cast<size_t>(f)] + kSegFrameShift, 0, n);
  }
  std::vector<SpeakerPiece> out;
  for (SpeakerPiece piece : pieces) {
    std::vector<int32_t> idx;
    for (int32_t f = 0; f < nf; ++f)
      if (f_lo[static_cast<size_t>(f)] >= piece.start && f_hi[static_cast<size_t>(f)] <= piece.end) idx.push_back(f);
    if (idx.empty()) {
      out.push_back(piece);
      continue;
    }
    int excl[3] = {0, 0, 0};
    for (int32_t f : idx) {
      const int32_t s = PowersetSingle(cls[static_cast<size_t>(f)]);
      if (s >= 0) ++excl[s];
    }
    int dom = -1;
    if (excl[0] || excl[1] || excl[2]) dom = static_cast<int>(std::max_element(excl, excl + 3) - excl);
    if (opt_.seg_overlap && dom >= 0) {
      const int32_t min_frames = std::max(1, static_cast<int32_t>(opt_.seg_min_overlap_sec * sr / kSegFrameShift));
      std::vector<bool> two;
      for (int32_t f : idx) {
        const int32_t c = cls[static_cast<size_t>(f)];
        two.push_back(PowersetSize(c) == 2 && PowersetHas(c, dom));
      }
      for (const auto& run : Runs(two, idx, min_frames)) {
        const int32_t a = run.first, b = run.second;
        std::set<int> others;
        for (int32_t f = a; f < b; ++f)
          for (int s = 0; s < 3; ++s)
            if (s != dom && PowersetHas(cls[static_cast<size_t>(f)], s)) others.insert(s);
        std::vector<float> emb;
        if (!others.empty()) {
          const int pl = *others.begin();
          std::vector<float> clip;
          size_t cnt = 0;
          for (int32_t f = 0; f < nf; ++f)
            if (PowersetSingle(cls[static_cast<size_t>(f)]) == pl) ++cnt;
          if (static_cast<int64_t>(cnt) * kSegFrameShift >= static_cast<int64_t>(0.4 * sr)) {
            for (int32_t f = 0; f < nf; ++f)
              if (PowersetSingle(cls[static_cast<size_t>(f)]) == pl)
                clip.insert(clip.end(), audio + f_lo[static_cast<size_t>(f)], audio + f_hi[static_cast<size_t>(f)]);
            /* Clip is reassembled frames — not a contiguous ring span. */
            emb = Embed(clip.data(), static_cast<int32_t>(clip.size()));
          }
        }
        const int32_t lo = f_lo[static_cast<size_t>(a)], hi = f_hi[static_cast<size_t>(b - 1)];
        if (emb.empty())
          emb = EmbedCached(stream_origin + lo, audio + lo, hi - lo);
        piece.overlaps.push_back({lo, hi, Partner(emb, piece.speaker)});
      }
    }
    if (!(opt_.seg_aizuchi && dom >= 0)) {
      out.push_back(piece);
      continue;
    }
    /* aizuchi: short exclusive runs of another local speaker */
    const int32_t min_frames = std::max(1, static_cast<int32_t>(opt_.seg_min_aizuchi_sec * sr / kSegFrameShift));
    std::vector<bool> other;
    for (int32_t f : idx) {
      const int32_t s = PowersetSingle(cls[static_cast<size_t>(f)]);
      other.push_back(s >= 0 && s != dom);
    }
    const auto runs = Runs(other, idx, min_frames);
    if (runs.empty()) {
      out.push_back(piece);
      continue;
    }
    std::vector<SpeakerPiece> sub;
    int32_t cursor = piece.start;
    const int pi = IndexOf(piece.speaker);
    const int32_t frag = static_cast<int32_t>(0.2 * sr);
    for (const auto& run : runs) {
      int32_t lo = f_lo[static_cast<size_t>(run.first)], hi = f_hi[static_cast<size_t>(run.second - 1)];
      if (lo - cursor < frag) lo = cursor;
      if (piece.end - hi < frag) hi = piece.end;
      if (hi - lo > static_cast<int32_t>(opt_.min_piece_sec * sr) * 2) continue;
      std::vector<float> emb =
          EmbedCached(stream_origin + lo, audio + lo, hi - lo);
      std::vector<float> sims;
      if (!emb.empty()) {
        std::vector<float> e = emb;
        L2Normalize(&e);
        sims = Similarities(e);
      }
      const std::string spk = Partner(emb, piece.speaker);
      if (spk.empty() || pi < 0) continue;
      const int si = IndexOf(spk);
      if (!sims.empty() && sims[static_cast<size_t>(si)] <= sims[static_cast<size_t>(pi)]) continue;
      if (lo > cursor) {
        SpeakerPiece head = piece;
        head.start = cursor;
        head.end = lo;
        head.overlaps = ClipOv(piece.overlaps, cursor, lo);
        sub.push_back(head);
      }
      SpeakerPiece a;
      a.start = lo;
      a.end = hi;
      a.speaker = spk;
      sub.push_back(a);
      TouchProto(si, t0 + static_cast<double>(hi) / sr);
      cursor = hi;
    }
    if (sub.empty()) {
      out.push_back(piece);
      continue;
    }
    if (cursor < piece.end) {
      SpeakerPiece tail = piece;
      tail.start = cursor;
      tail.overlaps = ClipOv(piece.overlaps, cursor, piece.end);
      sub.push_back(tail);
    }
    if (pi >= 0) TouchProto(pi, t0 + static_cast<double>(piece.end) / sr);
    out.insert(out.end(), sub.begin(), sub.end());
  }
  return out;
}

std::vector<SpeakerPiece> OnlineSpeakerClusterer::LabelSegment(const float* audio,
                                                               int32_t n, double t0) {
  std::vector<SpeakerPiece> out;
  created_.clear();
  if (!audio || n <= 0) return out;
  const int32_t sr = opt_.sample_rate;
  const int64_t origin = static_cast<int64_t>(std::llround(t0 * sr));
  PruneEmbedCache(origin);
  std::vector<std::pair<int32_t, int32_t>> spans;
  std::vector<std::vector<float>> embs;
  Plan(audio, n, origin, &spans, &embs);
  for (size_t k = 0; k < spans.size(); ++k) {
    const int32_t a = spans[k].first, b = spans[k].second;
    std::vector<float> emb = embs[k];
    if (emb.empty()) emb = EmbedCached(origin + a, audio + a, b - a);
    SpeakerPiece p;
    p.start = a;
    p.end = b;
    p.speaker = AssignEmbedding(emb, t0 + static_cast<double>(a) / sr,
                                t0 + static_cast<double>(b) / sr, k == 0);
    Record(emb, t0 + static_cast<double>(a) / sr, t0 + static_cast<double>(b) / sr, p.speaker);
    out.push_back(p);
  }
  /* merge adjacent same-speaker pieces */
  std::vector<SpeakerPiece> merged;
  for (auto& p : out) {
    if (!merged.empty() && merged.back().speaker == p.speaker && merged.back().end == p.start) {
      merged.back().end = p.end;
      merged.back().overlaps.insert(merged.back().overlaps.end(), p.overlaps.begin(), p.overlaps.end());
    } else {
      merged.push_back(p);
    }
  }
  /* E4 micro: skip when overlap and aizuchi are both off.
   * P4: also skip when Plan found no speaker-change cut (single span). */
  const bool want_seg =
      segmenter_.Loaded() && n >= static_cast<int32_t>(0.5 * sr) &&
      (opt_.seg_overlap || opt_.seg_aizuchi);
  const bool skip_no_change = opt_.seg_skip_no_change && spans.size() <= 1;
  if (want_seg && !skip_no_change) {
    ++seg_calls_;
    merged = ApplySegmentation(audio, n, t0, origin, std::move(merged));
  } else if (want_seg && skip_no_change) {
    ++seg_skips_;
  }
  if (opt_.trim_silence_db > 0) TrimPieces(audio, n, sr, &merged, opt_.trim_silence_db);
  return merged;
}

void TrimPieces(const float* audio, int32_t n, int32_t sr, std::vector<SpeakerPiece>* pieces,
                float rel_db) {
  const int32_t frame = std::max(1, static_cast<int32_t>(0.02 * sr));
  const int32_t nf = n / frame;
  if (nf < 3) return;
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
  const int32_t margin = static_cast<int32_t>(0.05 * sr);
  for (SpeakerPiece& p : *pieces) {
    const int32_t f0 = p.start / frame;
    const int32_t f1 = std::min(nf, (p.end + frame - 1) / frame);
    int first = -1, last = -1;
    for (int32_t f = f0; f < f1; ++f)
      if (db[static_cast<size_t>(f)] > floor_db) {
        if (first < 0) first = f;
        last = f;
      }
    if (first < 0) {
      p.speech_start = p.start;
      p.speech_end = p.end;
      continue;
    }
    int32_t s0 = std::max(p.start, first * frame - margin);
    int32_t s1 = std::min(p.end, (last + 1) * frame + margin);
    if (s1 <= s0) {
      s0 = p.start;
      s1 = p.end;
    }
    p.speech_start = s0;
    p.speech_end = s1;
  }
}

}  // namespace sherpa_embed_asr
