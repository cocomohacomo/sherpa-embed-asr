/**
 * @file stream_cuts.hpp
 * @brief Where to cut an open utterance (early / sentence commits): pure
 *        functions on PCM and decoded text, no models (REFACTOR A1). Internal.
 */
#ifndef SHERPA_EMBED_ASR_STREAM_CUTS_HPP_
#define SHERPA_EMBED_ASR_STREAM_CUTS_HPP_

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace sherpa_embed_asr {

struct QuietFrame {
  int32_t frame = -1;  /* index of the quietest smoothed 20 ms frame; -1: too short */
  bool quiet = false;  /* deep enough below the loud frames to be a pause */
};

/**
 * Early commit (python _maybe_early_commit): 20 ms frame energies (dB),
 * smoothed over 0.12 s like np.convolve(..., "same"); the quietest frame is
 * a pause when it lies more than min(quiet_db, quiet_rel × (p90 − p5)) below
 * the 90th percentile (quiet_rel <= 0: quiet_db only). Needs ≥ 8 frames.
 */
QuietFrame FindQuietFrame(const std::vector<float>& audio, int32_t frame, double quiet_db, double quiet_rel);

/** Index of the lowest-energy whole frame (first on ties); -1 when shorter than a frame. */
int32_t LowestEnergyFrame(const std::vector<float>& audio, int32_t frame);

struct SentenceGapParams {
  double gap_sec = 0.4;     /* min silence between two characters */
  double min_logodds = 2.0; /* end-of-sentence log-odds */
  int32_t min_evidence = 30;
};

/**
 * Sentence commit: the last gap (between chars i and i+1 of a partial
 * decode, at least 4 chars in) whose end-of-sentence probability passes,
 * as absolute samples [lo, hi). end_prob(text_so_far, &evidence) gives
 * P(sentence ends here). lo = origin + (t_i + 0.1 s), hi = origin + t_{i+1};
 * a gap must lie in (start, limit]. Returns false when none qualifies.
 */
bool FindSentenceGap(const std::u32string& chars, const std::vector<float>& times, int64_t origin, int64_t start,
                     int64_t limit, double sample_rate, const SentenceGapParams& p,
                     const std::function<double(const std::u32string&, int32_t*)>& end_prob, int64_t* lo,
                     int64_t* hi);

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_STREAM_CUTS_HPP_ */
