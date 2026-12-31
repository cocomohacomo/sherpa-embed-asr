#include "crosstalk.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
constexpr int32_t kRate = 16000;
constexpr double kPi = 3.14159265358979323846;

float Noise(uint32_t* state) {
  *state = *state * 1664525u + 1013904223u;
  return (static_cast<float>(*state >> 8) / 16777216.f) * 2.f - 1.f;
}

void Fill(const std::string& mode, int channels, int32_t offset, int32_t count,
          std::vector<std::vector<float>>* pcm) {
  for (int c = 0; c < channels; ++c) {
    uint32_t rng = 101u + static_cast<uint32_t>(c) * 7919u;
    auto& dst = (*pcm)[static_cast<size_t>(c)];
    dst.resize(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
      const int32_t absolute = offset + i;
      const double t = static_cast<double>(absolute) / kRate;
      const double base = 110.0 + 13.0 * c;
      const double phase = std::fmod(t, 0.8);
      const double active_sec = mode == "all_active" ? 0.70 : 0.42;
      const double syllable = phase < active_sec ? std::pow(std::sin(kPi * phase / active_sec), 2.0) : 0.0;
      const double voice =
          0.16 * syllable * (std::sin(2.0 * kPi * base * t) + 0.27 * std::sin(2.0 * kPi * (2.03 * base) * t));
      const bool warmup = offset < static_cast<int32_t>(0.8 * kRate);
      const bool audible = warmup ? true : (mode == "all_active" || c == 0);
      const double scale = warmup ? (c == 0 ? 1.0 : 0.12) : 1.0;
      const float noise = 0.0005f * Noise(&rng);
      dst[static_cast<size_t>(i)] = static_cast<float>((audible ? voice * scale : 0.0) + noise);
    }
  }
}

uint64_t HashOutput(const std::vector<std::vector<float>>& out, size_t* total) {
  uint64_t h = 1469598103934665603ull;
  *total = 0;
  for (const auto& channel : out) {
    *total += channel.size();
    for (float value : channel) {
      uint32_t bits = 0;
      std::memcpy(&bits, &value, sizeof(bits));
      for (int b = 0; b < 4; ++b) {
        h ^= static_cast<unsigned char>((bits >> (8 * b)) & 0xffu);
        h *= 1099511628211ull;
      }
    }
  }
  return h;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: crosstalk_perf one_active|all_active CHANNELS\n");
    return 2;
  }
  const std::string mode = argv[1];
  const int channels = std::atoi(argv[2]);
  if ((mode != "one_active" && mode != "all_active") || channels < 2 || channels > 64 ||
      (mode == "all_active" && channels > 64)) {
    std::fprintf(stderr, "unsupported benchmark scenario\n");
    return 2;
  }

  constexpr int32_t kWarmup = static_cast<int32_t>(0.8 * kRate);
  constexpr int32_t kMeasured = static_cast<int32_t>(1.6 * kRate);
  sherpa_embed_asr::CrosstalkCanceller canceller;
  canceller.Init(channels, 32, 0.3f, 6.f);

  std::vector<std::vector<float>> warmup(static_cast<size_t>(channels));
  std::vector<std::vector<float>> measured(static_cast<size_t>(channels));
  Fill(mode, channels, 0, kWarmup, &warmup);
  Fill(mode, channels, kWarmup, kMeasured, &measured);
  std::vector<const float*> ptr(static_cast<size_t>(channels));
  std::vector<std::vector<float>> out(static_cast<size_t>(channels));

  for (int c = 0; c < channels; ++c) ptr[static_cast<size_t>(c)] = warmup[static_cast<size_t>(c)].data();
  canceller.Push(ptr.data(), kWarmup, &out);
  for (int c = 0; c < channels; ++c) ptr[static_cast<size_t>(c)] = measured[static_cast<size_t>(c)].data();

  const auto begin = std::chrono::steady_clock::now();
  canceller.Push(ptr.data(), kMeasured, &out);
  canceller.Flush(&out);
  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();

  size_t total = 0;
  const uint64_t hash = HashOutput(out, &total);
  std::printf("{\"mode\":\"%s\",\"channels\":%d,\"elapsed_ms\":%.3f,\"output_samples\":%zu,\"hash\":\"%016llx\"}\n",
              mode.c_str(), channels, elapsed_ms, total, static_cast<unsigned long long>(hash));
  return total == static_cast<size_t>(channels) * (kWarmup + kMeasured) ? 0 : 1;
}
