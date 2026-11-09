/**
 * @file finalize_split.hpp
 * @brief Whole-utterance decode → per speaker piece text (python
 *        _split_segment, Phase 17). Pure; no models. Internal.
 */
#ifndef SHERPA_EMBED_ASR_FINALIZE_SPLIT_HPP_
#define SHERPA_EMBED_ASR_FINALIZE_SPLIT_HPP_

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "sherpa_embed_asr/decoded.hpp"

namespace sherpa_embed_asr {

/**
 * Give each piece [lo, hi) (samples of the decoded audio, contiguous, in
 * order) the characters whose start time + shift_sec is before the piece's
 * end; punctuation / spaces stay with the current piece. Times and tokens
 * move to the piece's clock; the decode wall is shared by piece length.
 * Requires whole.times when whole.text is not empty.
 */
std::vector<DecodedUtterance> SplitByPieces(const DecodedUtterance& whole,
                                            const std::vector<std::pair<int32_t, int32_t>>& pieces,
                                            double sample_rate, double shift_sec);

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_FINALIZE_SPLIT_HPP_ */
