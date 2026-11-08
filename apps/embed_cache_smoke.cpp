/**
 * Dev smoke (not installed): session window-embedding cache.
 * Exit 0 on success; prints counters to stdout.
 */
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "sherpa_embed_asr/diarization.hpp"

using namespace sherpa_embed_asr;

namespace {

std::vector<float> Tone(float freq, float sec, int32_t sr) {
  const int32_t n = static_cast<int32_t>(sec * sr);
  std::vector<float> out(static_cast<size_t>(n));
  constexpr double k_pi = 3.14159265358979323846;
  for (int32_t i = 0; i < n; ++i) {
    out[static_cast<size_t>(i)] =
        static_cast<float>(0.3 * std::sin(2.0 * k_pi * freq * i / sr));
  }
  return out;
}

bool Near(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size() || a.empty()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (std::fabs(a[i] - b[i]) > 1e-5f) return false;
  }
  return true;
}

}  // namespace

int main() {
  DiarizationOptions opt;
  opt.embed_cache = true;
  opt.embed_cache_max = 64;
  OnlineSpeakerClusterer c(opt);
  const int32_t sr = opt.sample_rate;
  const int32_t win = static_cast<int32_t>(1.5f * sr);
  auto pcm = Tone(220.f, 4.0f, sr);
  if (static_cast<int32_t>(pcm.size()) < 2 * win) {
    std::cerr << "pcm too short\n";
    return 2;
  }

  const auto a = c.EmbedCached(1000, pcm.data(), win);
  const auto b = c.EmbedCached(1000, pcm.data(), win);
  if (a.empty() || !Near(a, b)) {
    std::cerr << "cache miss or mismatch on second lookup\n";
    return 3;
  }
  if (c.EmbedCalls() != 2 || c.EmbedCacheHits() != 1) {
    std::cerr << "expected calls=2 hits=1 got calls=" << c.EmbedCalls()
              << " hits=" << c.EmbedCacheHits() << "\n";
    return 4;
  }

  /* Different absolute start → miss even if samples coincide. */
  const auto d = c.EmbedCached(1000 + win, pcm.data() + win, win);
  if (d.empty() || c.EmbedCalls() != 3 || c.EmbedCacheHits() != 1) {
    std::cerr << "unexpected after third embed\n";
    return 5;
  }

  /* Off → never hits. */
  DiarizationOptions off = opt;
  off.embed_cache = false;
  OnlineSpeakerClusterer c2(off);
  (void)c2.EmbedCached(0, pcm.data(), win);
  (void)c2.EmbedCached(0, pcm.data(), win);
  if (c2.EmbedCacheHits() != 0 || c2.EmbedCacheSize() != 0) {
    std::cerr << "cache should stay empty when disabled\n";
    return 6;
  }

  /* FindTurnCut then LabelSegment should reuse overlapping windows when an
   * embedding model is loaded; without one, FindTurnCut is a no-op. Still
   * exercise LabelSegment for stability. */
  const auto pieces = c.LabelSegment(pcm.data(), static_cast<int32_t>(pcm.size()),
                                     1000.0 / sr);
  if (pieces.empty()) {
    std::cerr << "LabelSegment returned empty\n";
    return 7;
  }

  /* Phase 22: SeedPlanWindows fills hop-aligned keys; second seed hits. */
  DiarizationOptions seed_opt = opt;
  OnlineSpeakerClusterer c3(seed_opt);
  const int32_t n = static_cast<int32_t>(pcm.size());
  const int32_t center = win;
  c3.SeedPlanWindows(/*stream_origin=*/5000, pcm.data(), n, center);
  const int64_t calls_seed = c3.EmbedCalls();
  const int64_t hits_seed = c3.EmbedCacheHits();
  if (calls_seed <= 0 || hits_seed != 0) {
    std::cerr << "first SeedPlanWindows: calls=" << calls_seed
              << " hits=" << hits_seed << "\n";
    return 8;
  }
  c3.SeedPlanWindows(5000, pcm.data(), n, center);
  if (c3.EmbedCacheHits() <= hits_seed) {
    std::cerr << "second SeedPlanWindows should hit cache, hits="
              << c3.EmbedCacheHits() << "\n";
    return 9;
  }

  std::cout << "ok calls=" << c.EmbedCalls() << " hits=" << c.EmbedCacheHits()
            << " size=" << c.EmbedCacheSize() << " pieces=" << pieces.size()
            << " seed_calls=" << c3.EmbedCalls()
            << " seed_hits=" << c3.EmbedCacheHits() << "\n";
  return 0;
}
