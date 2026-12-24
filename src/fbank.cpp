/**
 * @file fbank.cpp
 */
#include "fbank.hpp"

#if SHERPA_EMBED_ASR_HAS_TRUNK
#include <algorithm>
#include <cmath>
#include <new>
#include <stdexcept>
#include <type_traits>

#include "kaldi-native-fbank/csrc/feature-fbank.h"
#include "kaldi-native-fbank/csrc/feature-functions.h"
#include "kiss_fftr.h"

namespace sherpa_embed_asr {
namespace {

knf::FbankOptions Options(int32_t sample_rate) {
  knf::FbankOptions o;
  o.frame_opts.samp_freq = static_cast<float>(sample_rate);
  o.frame_opts.dither = 0.0f;
  o.frame_opts.snip_edges = false;
  o.mel_opts.num_bins = Fbank::kBins;
  o.mel_opts.low_freq = 20.0f;
  o.mel_opts.high_freq = -400.0f; /* negative: Nyquist + high_freq (Kaldi); 7600 Hz at 16 kHz */
  return o;
}

struct PlanFree {
  void operator()(kiss_fftr_cfg p) const { kiss_fftr_free(p); }
};
using Plan = std::unique_ptr<std::remove_pointer_t<kiss_fftr_cfg>, PlanFree>;

}  // namespace

struct Fbank::Impl {
  explicit Impl(int32_t sample_rate)
      : opts(Options(sample_rate)), window(opts.frame_opts), mel(opts.mel_opts, opts.frame_opts, 1.0f),
        size(opts.frame_opts.PaddedWindowSize()) {}
  const knf::FbankOptions opts;
  const knf::FeatureWindowFunction window;
  const knf::MelBanks mel;
  const int32_t size; /* FFT points */
};

Fbank::Fbank(int32_t sample_rate) : impl_(std::make_unique<Impl>(sample_rate)) {}
Fbank::~Fbank() = default;

std::vector<float> Fbank::Compute(const float* samples, int32_t n, int32_t* frames) const {
  const Impl& m = *impl_;
  *frames = 0;
  if (!samples || n <= 0) return {};
  const int32_t count = knf::NumFrames(n, m.opts.frame_opts, true);
  if (count <= 0) return {};
  /* a plan has its own work buffer: one per call, not one for all threads */
  const Plan plan(kiss_fftr_alloc(m.size, 0, nullptr, nullptr));
  if (!plan) throw std::bad_alloc();
  const std::vector<float> wave(samples, samples + n);
  std::vector<float> frame;
  std::vector<kiss_fft_cpx> bins(static_cast<size_t>(m.size) / 2 + 1);
  std::vector<float> out(static_cast<size_t>(count) * kBins);
  for (int32_t f = 0; f < count; ++f) {
    std::fill(frame.begin(), frame.end(), 0.f); /* ExtractWindow writes the window, not the padding */
    knf::ExtractWindow(0, wave, f, m.opts.frame_opts, m.window, &frame);
    kiss_fftr(plan.get(), frame.data(), bins.data());
    /* knf::Rfft's packing: [0] = bin 0, [1] = the last bin, then re, im */
    frame[0] = bins.front().r;
    frame[1] = bins.back().r;
    for (int32_t i = 1; i < m.size / 2; ++i) {
      frame[static_cast<size_t>(2 * i)] = bins[static_cast<size_t>(i)].r;
      frame[static_cast<size_t>(2 * i + 1)] = bins[static_cast<size_t>(i)].i;
    }
    knf::ComputePowerSpectrum(&frame);
    float* row = out.data() + static_cast<size_t>(f) * kBins;
    m.mel.Compute(frame.data(), row);
    for (int32_t b = 0; b < kBins; ++b) row[b] = std::log(std::max(row[b], m.opts.eps));
  }
  *frames = count;
  return out;
}

}  // namespace sherpa_embed_asr
#endif
