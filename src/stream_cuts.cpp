/**
 * @file stream_cuts.cpp
 * @brief Commit cut selection (moved verbatim from Engine::Maybe*Commit).
 */
#include "stream_cuts.hpp"

#include <algorithm>
#include <cmath>

namespace sherpa_embed_asr {

QuietFrame FindQuietFrame(const std::vector<float>& audio, int32_t frame, double quiet_db, double quiet_rel) {
  QuietFrame out;
  const int32_t nf = frame > 0 ? static_cast<int32_t>(audio.size()) / frame : 0;
  if (nf < 8) return out;
  std::vector<double> db(static_cast<size_t>(nf));
  for (int32_t f = 0; f < nf; ++f) {
    double s = 0.0;
    for (int32_t i = 0; i < frame; ++i) {
      const double x = audio[static_cast<size_t>(f) * frame + i];
      s += x * x;
    }
    db[static_cast<size_t>(f)] = 10.0 * std::log10(s / frame + 1e-10);
  }
  /* np.convolve(db, ones(w)/w, "same") */
  const int32_t w = std::max(1, static_cast<int32_t>(std::lround(0.12 / 0.02)));
  std::vector<double> sm(static_cast<size_t>(nf), 0.0);
  /* numpy "same" keeps full-conv indices [(w-1)/2, ...): frame i averages
   * db[i - (w-1-(w-1)/2) .. i + (w-1)/2]. */
  const int32_t off = (w - 1) - (w - 1) / 2;
  for (int32_t i = 0; i < nf; ++i) {
    double acc = 0.0;
    for (int32_t k = 0; k < w; ++k) {
      const int32_t j = i - off + k;
      if (j >= 0 && j < nf) acc += db[static_cast<size_t>(j)];
    }
    sm[static_cast<size_t>(i)] = acc / w;
  }
  const int32_t kmin = static_cast<int32_t>(std::min_element(sm.begin(), sm.end()) - sm.begin());
  std::vector<double> sorted = db;
  std::sort(sorted.begin(), sorted.end());
  /* numpy.percentile (linear interpolation) */
  auto pct = [&](double q) {
    const double ps = q * (nf - 1);
    const size_t i0 = static_cast<size_t>(std::floor(ps));
    const size_t i1 = std::min(sorted.size() - 1, i0 + 1);
    return sorted[i0] + (sorted[i1] - sorted[i0]) * (ps - static_cast<double>(i0));
  };
  const double p90 = pct(0.9);
  double depth = quiet_db;
  if (quiet_rel > 0) depth = std::min(depth, quiet_rel * (p90 - pct(0.05)));
  out.frame = kmin;
  out.quiet = sm[static_cast<size_t>(kmin)] < p90 - depth;
  return out;
}

int32_t LowestEnergyFrame(const std::vector<float>& audio, int32_t frame) {
  if (frame <= 0 || static_cast<int32_t>(audio.size()) < frame) return -1;
  const int32_t nf = static_cast<int32_t>(audio.size()) / frame;
  int32_t kmin = 0;
  double emin = 0.0;
  for (int32_t f = 0; f < nf; ++f) {
    double s = 0.0;
    for (int32_t i = 0; i < frame; ++i) {
      const double x = audio[static_cast<size_t>(f) * frame + i];
      s += x * x;
    }
    if (f == 0 || s < emin) {
      emin = s;
      kmin = f;
    }
  }
  return kmin;
}

bool FindSentenceGap(const std::u32string& ch, const std::vector<float>& ts, int64_t origin, int64_t start,
                     int64_t limit, double sr, const SentenceGapParams& p,
                     const std::function<double(const std::u32string&, int32_t*)>& end_prob, int64_t* best_lo,
                     int64_t* best_hi) {
  std::u32string text;
  *best_lo = *best_hi = -1;
  for (size_t i = 0; i + 1 < ch.size() && i + 1 < ts.size(); ++i) {
    text.push_back(ch[i]);
    const double t_i = ts[i], t_n = ts[i + 1];
    if (t_n - t_i < p.gap_sec || text.size() < 4) continue;
    const int64_t lo = origin + static_cast<int64_t>((t_i + 0.10) * sr);
    const int64_t hi = origin + static_cast<int64_t>(t_n * sr);
    if (hi > limit || lo <= start) continue;
    int32_t evidence = 0;
    const double pe = end_prob(text, &evidence);
    const double lo_p = std::log(std::max(pe, 1e-6) / std::max(1.0 - pe, 1e-6));
    if (evidence >= p.min_evidence && lo_p > p.min_logodds) {
      *best_lo = lo;
      *best_hi = hi;
    }
  }
  return *best_lo >= 0;
}

}  // namespace sherpa_embed_asr
