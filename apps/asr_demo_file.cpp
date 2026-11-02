/**
 * @file asr_demo_file.cpp
 * @brief File PCM demo for sherpa-embed-asr (16-bit WAV mono preferred).
 *
 * Reads raw float32 PCM (.f32) or falls back to a minimal WAV reader.
 * Measures aggregate RTF via the C ABI.
 */
#include "sherpa_embed_asr/asr_c_api.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

void OnEvent(const AsrEvent* ev, void* /*user*/) {
  if (!ev) {
    return;
  }
  switch (ev->type) {
    case ASR_EVENT_PARTIAL:
      std::cout << "[partial] " << (ev->text ? ev->text : "") << "\n";
      break;
    case ASR_EVENT_FINAL:
      std::cout << "[final]   " << (ev->text ? ev->text : "")
                << "  rtf=" << ev->rtf << "\n";
      break;
    case ASR_EVENT_METRICS:
      std::cout << "[metrics] " << (ev->text ? ev->text : "")
                << " provider=" << (ev->provider_used ? ev->provider_used : "")
                << " fallback_cpu=" << ev->fell_back_to_cpu
                << " rtf=" << ev->rtf << "\n";
      break;
    case ASR_EVENT_SPEAKER:
      std::cout << "[speaker] " << (ev->spk_id ? ev->spk_id : "") << "\n";
      break;
    case ASR_EVENT_POLISHED:
      std::cout << "[polish]  " << (ev->text ? ev->text : "") << "\n";
      break;
    case ASR_EVENT_ERROR:
      std::cerr << "[error]   " << (ev->text ? ev->text : "") << "\n";
      break;
  }
}

bool LoadWavPcm16Mono(const std::string& path,
                      std::vector<float>* out,
                      int32_t* sample_rate) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    return false;
  }
  char riff[12];
  ifs.read(riff, 12);
  if (!ifs || std::string(riff, 4) != "RIFF" ||
      std::string(riff + 8, 4) != "WAVE") {
    return false;
  }
  uint16_t audio_format = 0;
  uint16_t num_channels = 0;
  uint32_t sr = 0;
  uint16_t bits = 0;
  std::vector<char> data;
  while (ifs) {
    char id[4];
    uint32_t size = 0;
    ifs.read(id, 4);
    ifs.read(reinterpret_cast<char*>(&size), 4);
    if (!ifs) {
      break;
    }
    if (std::string(id, 4) == "fmt ") {
      uint16_t block_align = 0;
      uint32_t byte_rate = 0;
      ifs.read(reinterpret_cast<char*>(&audio_format), 2);
      ifs.read(reinterpret_cast<char*>(&num_channels), 2);
      ifs.read(reinterpret_cast<char*>(&sr), 4);
      ifs.read(reinterpret_cast<char*>(&byte_rate), 4);
      ifs.read(reinterpret_cast<char*>(&block_align), 2);
      ifs.read(reinterpret_cast<char*>(&bits), 2);
      if (size > 16) {
        ifs.seekg(size - 16, std::ios::cur);
      }
    } else if (std::string(id, 4) == "data") {
      data.resize(size);
      ifs.read(data.data(), size);
      break;
    } else {
      ifs.seekg(size, std::ios::cur);
    }
  }
  if (audio_format != 1 || num_channels != 1 || bits != 16 || data.empty()) {
    return false;
  }
  *sample_rate = static_cast<int32_t>(sr);
  const size_t n = data.size() / 2;
  out->resize(n);
  const auto* pcm = reinterpret_cast<const int16_t*>(data.data());
  for (size_t i = 0; i < n; ++i) {
    (*out)[i] = static_cast<float>(pcm[i]) / 32768.f;
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "Usage: " << argv[0]
              << " <wav16mono.wav> [--provider cpu|openvino:...]"
              << " [--polish keba|filler|normalize] [--low-mem]\n";
    return 1;
  }
  const std::string wav = argv[1];
  const char* provider = nullptr;
  AsrPolishLevel polish = ASR_POLISH_OFF;
  bool low_mem = false;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--provider" && i + 1 < argc) {
      provider = argv[++i];
    } else if (a == "--polish" && i + 1 < argc) {
      const std::string p = argv[++i];
      if (p == "keba" || p == "a") {
        polish = ASR_POLISH_KEBA;
      } else if (p == "filler" || p == "b") {
        polish = ASR_POLISH_FILLER;
      } else if (p == "normalize" || p == "c" || p == "seibun") {
        polish = ASR_POLISH_NORMALIZE;
      } else if (p == "summarize") {
        polish = ASR_POLISH_SUMMARIZE;
      }
    } else if (a == "--low-mem") {
      low_mem = true;
    }
  }

  std::vector<float> pcm;
  int32_t sr = 0;
  if (!LoadWavPcm16Mono(wav, &pcm, &sr)) {
    std::cerr << "Failed to load 16-bit mono WAV: " << wav << "\n";
    return 1;
  }
  if (sr != 16000) {
    std::cerr << "Expected 16 kHz WAV, got " << sr << "\n";
    return 1;
  }

  AsrConfig cfg;
  if (low_mem) {
    asr_config_init_low_mem(&cfg);
  } else {
    asr_config_init_defaults(&cfg);
  }
  if (provider) {
    cfg.provider = provider;
  }
  cfg.polish_level = polish;

  std::cout << "sherpa-embed-asr " << asr_version() << "\n";
  std::cout << "polish_available=" << asr_polish_available()
            << " low_mem=" << (low_mem ? 1 : 0)
            << " threads=" << cfg.num_threads_asr << "\n";
  AsrEngine* engine = asr_engine_create(&cfg);
  asr_engine_set_callback(engine, OnEvent, nullptr);

  if (asr_engine_provider_used(engine)[0] == '\0' &&
      asr_engine_last_error(engine)[0] != '\0') {
    std::cerr << "Init error: " << asr_engine_last_error(engine) << "\n";
    asr_engine_destroy(engine);
    return 2;
  }

  constexpr int32_t kChunk = 1600; /* 100 ms */
  for (size_t i = 0; i < pcm.size(); i += static_cast<size_t>(kChunk)) {
    const int32_t n = static_cast<int32_t>(
        std::min(pcm.size() - i, static_cast<size_t>(kChunk)));
    if (asr_engine_push_pcm(engine, pcm.data() + i, n) != 0) {
      std::cerr << "push error: " << asr_engine_last_error(engine) << "\n";
      break;
    }
  }
  asr_engine_flush(engine);

  /* Allow async polish worker to finish a first job when enabled. */
  if (polish != ASR_POLISH_OFF && asr_polish_available()) {
    std::cout << "(waiting briefly for async polish…)\n";
    std::this_thread::sleep_for(std::chrono::seconds(15));
  }

  std::cout << "segments=" << asr_engine_segment_count(engine)
            << " aggregate_rtf=" << asr_engine_rtf(engine)
            << " provider=" << asr_engine_provider_used(engine)
            << " fallback_cpu=" << asr_engine_fell_back_to_cpu(engine)
            << "\n";
  asr_engine_destroy(engine);
  return 0;
}
