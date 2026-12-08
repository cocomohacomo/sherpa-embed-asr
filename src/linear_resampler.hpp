/* Streaming form of ResampleLinear (voiceprint_db.cpp): the same samples, fed
 * in blocks, holding only a few input samples instead of the whole input. */
#ifndef SHERPA_EMBED_ASR_LINEAR_RESAMPLER_HPP_
#define SHERPA_EMBED_ASR_LINEAR_RESAMPLER_HPP_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace sherpa_embed_asr {

class StreamLinearResampler {
 public:
  StreamLinearResampler(int32_t src_rate, int32_t dst_rate)
      : src_(src_rate), dst_(dst_rate), step_(static_cast<double>(src_rate) / static_cast<double>(dst_rate)) {}

  /* appends the output samples x[0..n) completes to *out */
  void Push(const float* x, int64_t n, std::vector<float>* out) {
    if (n <= 0) return;
    if (src_ == dst_) {
      out->insert(out->end(), x, x + n);
      n_in_ += n;
      return;
    }
    tail_.insert(tail_.end(), x, x + n);
    n_in_ += n;
    for (;;) {
      const double pos = static_cast<double>(i_out_) * step_;
      const int64_t a = static_cast<int64_t>(pos);
      if (a + 1 >= n_in_) break; /* its right neighbour is still to come */
      const double t = pos - static_cast<double>(a);
      out->push_back(static_cast<float>(At(a) * (1.0 - t) + At(a + 1) * t));
      ++i_out_;
    }
    const int64_t keep_from = static_cast<int64_t>(static_cast<double>(i_out_) * step_);
    const int64_t drop = std::min<int64_t>(keep_from - tail0_, static_cast<int64_t>(tail_.size()) - 1); /* the last stays: the end clamps to it */
    if (drop > 0) {
      tail_.erase(tail_.begin(), tail_.begin() + drop);
      tail0_ += drop;
    }
  }

  /* the last samples (clamped at the input's end, as ResampleLinear) and
   * the output trimmed to ResampleLinear's length */
  void Finish(std::vector<float>* out, size_t out_base) {
    if (n_in_ <= 0 || src_ == dst_) return;
    const int64_t m =
        std::max<int64_t>(1, static_cast<int64_t>(std::llround(static_cast<double>(n_in_) * dst_ / src_)));
    for (; i_out_ < m; ++i_out_) {
      const double pos = static_cast<double>(i_out_) * step_;
      const int64_t a = std::min<int64_t>(static_cast<int64_t>(pos), n_in_ - 1);
      const int64_t b = std::min<int64_t>(a + 1, n_in_ - 1);
      const double t = pos - static_cast<double>(a);
      out->push_back(static_cast<float>(At(a) * (1.0 - t) + At(b) * t));
    }
    if (out->size() > out_base + static_cast<size_t>(m)) out->resize(out_base + static_cast<size_t>(m));
  }

 size_t held() const { return tail_.size(); } /* input samples kept between blocks */

 private:
  double At(int64_t k) const { return tail_[static_cast<size_t>(k - tail0_)]; }

  int32_t src_, dst_;
  double step_;
  int64_t n_in_ = 0, i_out_ = 0, tail0_ = 0;
  std::vector<float> tail_;
};

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_LINEAR_RESAMPLER_HPP_ */
