/**
 * Dev smoke: CAM++ trunk/head embedder (Phase 21 P2).
 * Requires models/campplus_split/{campplus_trunk,campplus_head}.onnx
 * (python scripts/split_campplus_trunk.py --check).
 *
 *   campplus_trunk_smoke [trunk.onnx head.onnx] [--threads N]
 *   campplus_trunk_smoke --fbank     (no model: src/fbank.cpp = kaldi-native-fbank, bit for bit)
 *
 * --threads N (REFACTOR B14): N threads call Embed / EmbedWindows on one
 * embedder at once, as the push thread (turn-cut search) and the
 * finalization worker do; every result must equal the single-thread one.
 * Run under -fsanitize=thread in the nightly tsan job.
 */
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "sherpa_embed_asr/campplus_trunk.hpp"
#include "sherpa_embed_asr/diarization.hpp"
#if SHERPA_EMBED_ASR_HAS_TRUNK
#include "fbank.hpp"
#include "kaldi-native-fbank/csrc/online-feature.h"
#endif

using namespace sherpa_embed_asr;

namespace {

std::vector<float> Tone(float freq, float sec, int32_t sr) {
  const int32_t n = static_cast<int32_t>(sec * sr);
  std::vector<float> out(static_cast<size_t>(n));
  constexpr double k_pi = 3.14159265358979323846;
  for (int32_t i = 0; i < n; ++i) {
    out[static_cast<size_t>(i)] =
        static_cast<float>(0.25 * std::sin(2.0 * k_pi * freq * i / sr));
  }
  return out;
}

/* Broadband noise matches speech crop parity better than pure tones. */
std::vector<float> Noise(float sec, int32_t sr, uint32_t seed) {
  const int32_t n = static_cast<int32_t>(sec * sr);
  std::vector<float> out(static_cast<size_t>(n));
  uint32_t s = seed ? seed : 1u;
  for (int32_t i = 0; i < n; ++i) {
    s = s * 1664525u + 1013904223u;
    const float u = static_cast<float>(s >> 8) * (1.f / 16777216.f);
    out[static_cast<size_t>(i)] = 0.08f * (2.f * u - 1.f);
  }
  return out;
}

float Cosine(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size() || a.empty()) return 0.f;
  double s = 0.0;
  for (size_t i = 0; i < a.size(); ++i)
    s += static_cast<double>(a[i]) * b[i];
  return static_cast<float>(s);
}

/* the shared features against kaldi-native-fbank's own OnlineFbank */
int CheckFbank() {
#if SHERPA_EMBED_ASR_HAS_TRUNK
  for (const int32_t sr : {16000, 8000}) {
    knf::FbankOptions o;
    o.frame_opts.samp_freq = static_cast<float>(sr);
    o.frame_opts.dither = 0.f;
    o.frame_opts.snip_edges = false;
    o.mel_opts.num_bins = Fbank::kBins;
    o.mel_opts.low_freq = 20.f;
    o.mel_opts.high_freq = -400.f;
    const Fbank ours(sr);
    for (const int32_t n : {1, 79, 80, 200, 400, 401, 3999, 16000, 33333}) {
      std::vector<float> x = Noise(3.f, 16000, static_cast<uint32_t>(n));
      x.resize(static_cast<size_t>(n));
      if (n == 3999) std::fill(x.begin(), x.end(), 0.f); /* silence: the log's floor */
      knf::OnlineFbank theirs(o);
      theirs.AcceptWaveform(static_cast<float>(sr), x.data(), n);
      theirs.InputFinished();
      int32_t frames = 0;
      const std::vector<float> y = ours.Compute(x.data(), n, &frames);
      bool same = frames == theirs.NumFramesReady() && y.size() == static_cast<size_t>(frames) * Fbank::kBins;
      for (int32_t f = 0; same && f < frames; ++f)
        same = std::memcmp(y.data() + static_cast<size_t>(f) * Fbank::kBins, theirs.GetFrame(f), Fbank::kBins * sizeof(float)) == 0;
      if (!same) {
        std::cerr << "fbank differs from kaldi-native-fbank: " << sr << " Hz, " << n << " samples, " << frames << " frames\n";
        return 10;
      }
    }
  }
  std::cout << "ok fbank\n";
#endif
  return 0;
}

}  // namespace

/* B14: one embedder, many threads; results must match the serial ones. */
int Concurrent(const CampplusTrunkEmbedder& emb, int threads) {
  constexpr int32_t sr = 16000;
  std::vector<std::vector<float>> clips;
  for (uint32_t k = 0; k < 4; ++k) clips.push_back(Noise(2.0f + 0.5f * static_cast<float>(k), sr, 7u + k));
  const auto utt = Noise(6.0f, sr, 99u);
  const int32_t win = sr * 3 / 2, hop = sr * 3 / 4;
  std::vector<int32_t> starts;
  for (int32_t s = 0; s + win <= static_cast<int32_t>(utt.size()); s += hop) starts.push_back(s);
  std::vector<std::vector<float>> ref_clip;
  for (const auto& c : clips) ref_clip.push_back(emb.Embed(c.data(), static_cast<int32_t>(c.size())));
  const auto ref_win = emb.EmbedWindows(utt.data(), static_cast<int32_t>(utt.size()), starts, win);
  std::atomic<int> bad{0}, calls{0};
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; ++t) {
    pool.emplace_back([&, t] {
      for (int it = 0; it < 6; ++it) {
        if ((t + it) % 2 == 0) {
          const size_t k = static_cast<size_t>(t + it) % clips.size();
          const auto e = emb.Embed(clips[k].data(), static_cast<int32_t>(clips[k].size()));
          if (e != ref_clip[k]) ++bad;
        } else {
          const auto w = emb.EmbedWindows(utt.data(), static_cast<int32_t>(utt.size()), starts, win);
          if (w != ref_win) ++bad;
        }
        ++calls;
      }
    });
  }
  for (auto& th : pool) th.join();
  if (bad) {
    std::cerr << "concurrent embeddings differ from the serial ones: " << bad << " of " << calls << "\n";
    return 10;
  }
  std::cout << "ok concurrent threads=" << threads << " calls=" << calls << " (identical to serial)\n";
  return 0;
}

int main(int argc, char** argv) {
  const char* trunk_path = "models/campplus_split/campplus_trunk.onnx";
  const char* head_path = "models/campplus_split/campplus_head.onnx";
  int threads = 0;
  std::vector<const char*> pos;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
    else pos.push_back(argv[i]);
  }
  if (const int bad = CheckFbank(); bad || (argc == 2 && std::string(argv[1]) == "--fbank")) return bad;
  if (pos.size() >= 2) {
    trunk_path = pos[0];
    head_path = pos[1];
  }

  CampplusTrunkOptions opt;
  opt.trunk_model = trunk_path;
  opt.head_model = head_path;
  opt.sample_rate = 16000;
  opt.num_threads = 1;
  opt.share_trunk = true;

  CampplusTrunkEmbedder emb;
  std::string err;
  if (!emb.Load(opt, &err)) {
    std::cerr << "load failed: " << err << "\n";
    return 2;
  }

  if (threads > 0) return Concurrent(emb, threads);

  auto pcm = Tone(220.f, 3.0f, 16000);
  const auto a = emb.Embed(pcm.data(), static_cast<int32_t>(pcm.size()));
  const auto b = emb.Embed(pcm.data(), static_cast<int32_t>(pcm.size()));
  if (a.empty() || a.size() != 192 || Cosine(a, b) < 0.999f) {
    std::cerr << "per-clip embed unstable dim=" << a.size()
              << " cos=" << Cosine(a, b) << "\n";
    return 3;
  }

  auto long_pcm = Noise(8.0f, 16000, 42u);
  const int32_t win = 16000 * 3 / 2; /* 1.5 s */
  const int32_t hop = 16000 * 3 / 4; /* 0.75 s */
  std::vector<int32_t> starts;
  for (int32_t s = 0;
       s + win <= static_cast<int32_t>(long_pcm.size()); s += hop)
    starts.push_back(s);

  /* Same utterance CMN: shared crop vs per-window trunk. */
  const auto shared_e =
      emb.EmbedWindows(long_pcm.data(),
                       static_cast<int32_t>(long_pcm.size()), starts, win);
  const auto per_e =
      emb.EmbedWindowsPerTrunk(long_pcm.data(),
                               static_cast<int32_t>(long_pcm.size()), starts,
                               win);
  float min_cos = 1.f;
  float mean_cos = 0.f;
  for (size_t i = 0; i < starts.size(); ++i) {
    if (shared_e[i].empty() || per_e[i].empty()) {
      std::cerr << "empty embedding at window " << i << "\n";
      return 6;
    }
    const float c = Cosine(shared_e[i], per_e[i]);
    min_cos = std::min(min_cos, c);
    mean_cos += c;
  }
  mean_cos /= static_cast<float>(starts.size());
  /* Receptive-field / pad mismatch: mean cos ≈ 0.97 on speech-like noise. */
  if (mean_cos < 0.93f || min_cos < 0.88f) {
    std::cerr << "shared vs per-trunk cos too low: mean=" << mean_cos
              << " min=" << min_cos << "\n";
    return 7;
  }

  /* Clusterer wiring: embed_backend=trunk. */
  DiarizationOptions dopt;
  dopt.embed_backend = "trunk";
  dopt.trunk_model = trunk_path;
  dopt.head_model = head_path;
  dopt.embed_trunk_share = true;
  dopt.embedding_model.clear();
  dopt.segmentation_model.clear();
  dopt.seg_overlap = false;
  dopt.seg_aizuchi = false;
  OnlineSpeakerClusterer c(dopt);
  std::string warn;
  if (!c.LoadModels(&warn) || !c.EmbeddingLoaded()) {
    std::cerr << "clusterer trunk load failed: " << warn << "\n";
    return 8;
  }
  const auto e = c.Embed(pcm.data(), static_cast<int32_t>(pcm.size()));
  if (e.size() != 192) {
    std::cerr << "clusterer Embed dim=" << e.size() << "\n";
    return 9;
  }

  std::cout << "ok dim=" << a.size() << " windows=" << starts.size()
            << " share_vs_per_mean_cos=" << mean_cos
            << " min_cos=" << min_cos << "\n";
  return 0;
}
