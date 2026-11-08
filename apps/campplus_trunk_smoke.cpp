/**
 * Dev smoke: CAM++ trunk/head embedder (Phase 21 P2).
 * Requires models/campplus_split/{campplus_trunk,campplus_head}.onnx
 * (python scripts/split_campplus_trunk.py --check).
 */
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "sherpa_embed_asr/campplus_trunk.hpp"
#include "sherpa_embed_asr/diarization.hpp"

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

}  // namespace

int main(int argc, char** argv) {
  const char* trunk_path = "models/campplus_split/campplus_trunk.onnx";
  const char* head_path = "models/campplus_split/campplus_head.onnx";
  if (argc >= 3) {
    trunk_path = argv[1];
    head_path = argv[2];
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
