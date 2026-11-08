/**
 * Dev smoke (Phase 21 P4): skip segmentation-3.0 when Plan has no change cut.
 */
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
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

}  // namespace

int main(int argc, char** argv) {
  const char* emb =
      argc > 1 ? argv[1]
               : "models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx";
  const char* seg =
      argc > 2 ? argv[2]
               : "models/sherpa-onnx-pyannote-segmentation-3-0/model.onnx";

  DiarizationOptions opt;
  opt.embedding_model = emb;
  opt.segmentation_model = seg;
  opt.seg_overlap = true;
  opt.seg_aizuchi = true;
  opt.seg_skip_no_change = true;
  opt.change_cut = "pause_only";
  opt.change_detection = true;
  opt.embed_cache = false;

  OnlineSpeakerClusterer c(opt);
  std::string warn;
  (void)c.LoadModels(&warn);
  if (!c.EmbeddingLoaded()) {
    std::cerr << "embedding model missing: " << emb << " (" << warn << ")\n";
    return 3;
  }
  if (!c.SegmentationLoaded()) {
    std::cerr << "segmentation model missing (soft skip): " << seg << "\n";
    return 0; /* model not fetched in this environment */
  }

  /* Steady tone, no pause → pause_only Plan yields one span → skip seg. */
  auto pcm = Tone(220.f, 3.0f, opt.sample_rate);
  const auto pieces =
      c.LabelSegment(pcm.data(), static_cast<int32_t>(pcm.size()), 0.0);
  if (pieces.empty()) {
    std::cerr << "LabelSegment empty\n";
    return 4;
  }
  if (c.SegCalls() != 0 || c.SegSkips() < 1) {
    std::cerr << "expected skip: calls=" << c.SegCalls()
              << " skips=" << c.SegSkips() << "\n";
    return 5;
  }

  /* Kill switch: always run seg on long audio. */
  DiarizationOptions on = opt;
  on.seg_skip_no_change = false;
  OnlineSpeakerClusterer c2(on);
  if (!c2.LoadModels(&warn) || !c2.SegmentationLoaded()) {
    std::cerr << "reload failed: " << warn << "\n";
    return 6;
  }
  (void)c2.LabelSegment(pcm.data(), static_cast<int32_t>(pcm.size()), 0.0);
  if (c2.SegCalls() < 1 || c2.SegSkips() != 0) {
    std::cerr << "expected call when skip off: calls=" << c2.SegCalls()
              << " skips=" << c2.SegSkips() << "\n";
    return 7;
  }

  std::cout << "ok skips=" << c.SegSkips() << " calls_off=" << c2.SegCalls()
            << " pieces=" << pieces.size() << "\n";
  return 0;
}
