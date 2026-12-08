/**
 * @file diarization_turncut.cpp
 * @brief Turn-cut search on the open utterance (FindTurnCut, SeedPlanWindows).
 *        (split from diarization.cpp; python/sherpa_embed_asr/diarization/).
 */
#include "diarization_internal.hpp"

namespace sherpa_embed_asr {
using namespace diar_detail;  // NOLINT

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
  /* No pruning here: this runs on the push thread, ahead of the worker, and
   * would drop windows of utterances still waiting to be labeled (the hits
   * then depended on thread timing). LabelSegment prunes in stream order. */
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
  /* reused across the pauses of this call (was allocated per pause) */
  std::vector<int> left, right;
  std::vector<std::vector<float>> w(starts.size());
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
        for (int k : left) w[static_cast<size_t>(k)].clear(); /* the last pause's windows */
        for (int k : right) w[static_cast<size_t>(k)].clear();
        left.clear();
        right.clear();
        ContextWindows(starts, c, use_win, &left, &right);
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
        const auto el = EmbedCached(stream_origin + c - win, audio + c - win, win);
        const auto er = EmbedCached(stream_origin + c, audio + c, win);
        sim = Dot(el, er);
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

}  // namespace sherpa_embed_asr
