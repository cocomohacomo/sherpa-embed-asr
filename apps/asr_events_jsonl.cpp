/**
 * @file asr_events_jsonl.cpp
 * @brief Run the C ABI on a WAV and print every event as one JSON line.
 *
 * Used by python/tests/test_native_abi.py to check native ↔ Python
 * equivalence.  Usage:
 *   asr_events_jsonl <wav16k.wav> [--diarization] [--options "k=v;k=v"]
 *                    [--chunk 1600] [--model-dir DIR] [--vad PATH]
 */
#include "sherpa_embed_asr/asr_c_api.h"
#include "utf8_args.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <chrono>
#include <thread>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

/* 16-bit PCM WAV; interleaved when it has several channels (*channels). */
bool LoadWavPcm16Mono(const std::string& path,
                      std::vector<float>* out,
                      int32_t* sample_rate,
                      uint16_t* channels = nullptr) {
  std::ifstream ifs(Utf8Path(path), std::ios::binary);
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
  if (audio_format != 1 || num_channels < 1 || bits != 16 || data.empty()) {
    return false;
  }
  *sample_rate = static_cast<int32_t>(sr);
  if (channels) *channels = num_channels;
  else if (num_channels != 1) return false;
  const size_t n = data.size() / 2;
  out->resize(n);
  const auto* pcm = reinterpret_cast<const int16_t*>(data.data());
  for (size_t i = 0; i < n; ++i) {
    (*out)[i] = static_cast<float>(pcm[i]) / 32768.f;
  }
  return true;
}

std::string Esc(const char* s) {
  std::string out;
  if (!s) return "null";
  out.push_back('"');
  for (const char* p = s; *p; ++p) {
    const char c = *p;
    if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
    else if (c == '\n') out += "\\n";
    else if (static_cast<unsigned char>(c) < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); out += b; }
    else out.push_back(c);
  }
  out.push_back('"');
  return out;
}

const char* TypeName(AsrEventType t) {
  switch (t) {
    case ASR_EVENT_PARTIAL: return "partial";
    case ASR_EVENT_FINAL: return "final";
    case ASR_EVENT_SPEAKER: return "speaker";
    case ASR_EVENT_POLISHED: return "polished";
    case ASR_EVENT_METRICS: return "metrics";
    case ASR_EVENT_ERROR: return "error";
    case ASR_EVENT_TURN: return "turn";
    case ASR_EVENT_OVERLAP: return "overlap";
    case ASR_EVENT_RELABEL: return "relabel";
    case ASR_EVENT_LLM_CONTEXT: return "llm_context"; /* text: an llm_context / llm_update record */
    case ASR_EVENT_CORRECTION: return "correction";
    case ASR_EVENT_NORMALIZED: return "normalized";
    default: break;
  }
  return "unknown";
}

bool g_channels = false; /* the file has several: finals tell theirs */

void OnEvent(const AsrEvent* e, void*) {
  if (e->type == ASR_EVENT_METRICS || e->type == ASR_EVENT_PARTIAL) return;
  /* another language's final (docs/MULTILINGUAL.md); Japanese lines unchanged */
  std::string lang;
  if (e->type == ASR_EVENT_FINAL && e->language && std::string(e->language) != "ja")
    lang = std::string(",\"language\":") + Esc(e->language);
  if (e->type == ASR_EVENT_FINAL && g_channels) lang += ",\"channel\":" + std::to_string(e->channel);
  std::printf("{\"type\":\"%s\",\"t0\":%.4f,\"t1\":%.4f,\"speech_t0\":%.4f,\"speech_t1\":%.4f,"
              "\"text\":%s,\"raw_text\":%s,\"spk_id\":%s,\"other_spk_id\":%s,\"turn_index\":%d,"
              "\"overlapped\":%d,\"backchannel\":%d,\"speaker_count\":%d%s}\n",
              TypeName(e->type), e->t0_sec, e->t1_sec, e->speech_t0_sec, e->speech_t1_sec,
              Esc(e->text).c_str(), Esc(e->raw_text).c_str(), Esc(e->spk_id).c_str(),
              Esc(e->other_spk_id).c_str(), e->turn_index, e->overlapped, e->backchannel,
              e->speaker_count, lang.c_str());
}

}  // namespace

int main(int argc, char** argv) {
  const Utf8Args utf8(&argc, &argv);
  if (argc < 2) {
    std::cerr << "usage: asr_events_jsonl <wav> [--diarization] [--options k=v;..] [--chunk N] [--threads N] [--export-dir DIR]\n";
    return 2;
  }
  std::string options, model_dir, vad, export_dir;
  bool dia = false;
  int chunk = 1600;
  int threads = 0; /* 0 = library default (num_threads_asr) */
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--diarization") dia = true;
    else if (a == "--options" && i + 1 < argc) options = argv[++i];
    else if (a == "--chunk" && i + 1 < argc) chunk = std::atoi(argv[++i]);
    else if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
    else if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
    else if (a == "--vad" && i + 1 < argc) vad = argv[++i];
    else if (a == "--export-dir" && i + 1 < argc) export_dir = argv[++i];
  }
  AsrConfig cfg;
  asr_config_init_defaults(&cfg);
  cfg.enable_diarization = dia ? 1 : 0;
  if (threads > 0) cfg.num_threads_asr = threads;
  if (!model_dir.empty()) cfg.model_dir = model_dir.c_str();
  if (!vad.empty()) cfg.vad_model_path = vad.c_str();
  std::vector<float> pcm;
  int32_t sr = 0;
  uint16_t nch = 1;
  if (!LoadWavPcm16Mono(argv[1], &pcm, &sr, &nch)) {
    std::cerr << "need 16-bit PCM WAV\n";
    return 1;
  }
  cfg.sample_rate = sr; /* converted by the engine */
  AsrEngine* eng = asr_engine_create_ex(&cfg, options.c_str());
  asr_engine_set_callback(eng, OnEvent, nullptr);
  const char* err = asr_engine_last_error(eng);
  if (err && *err) std::fprintf(stderr, "last_error: %s\n", err);
  g_channels = nch > 1;
  if (nch > 1) {
    /* several channels (docs/MULTICHANNEL_PLAN.md): interleaved frames; the
     * option input_mode decides mix / separate / auto */
    const size_t frames = pcm.size() / nch;
    for (size_t i = 0; i < frames; i += static_cast<size_t>(chunk)) {
      const int32_t n = static_cast<int32_t>(std::min<size_t>(chunk, frames - i));
      if (asr_engine_push_pcm_interleaved(eng, pcm.data() + i * nch, n, nch) != 0) {
        std::fprintf(stderr, "push failed: %s\n", asr_engine_last_error(eng));
        return 1;
      }
    }
  }
  for (size_t i = 0; nch == 1 && i < pcm.size(); i += static_cast<size_t>(chunk)) {
    const int32_t n = static_cast<int32_t>(std::min<size_t>(chunk, pcm.size() - i));
    if (asr_engine_push_pcm(eng, pcm.data() + i, n) != 0) {
      std::fprintf(stderr, "push failed: %s\n", asr_engine_last_error(eng));
      return 1;
    }
  }
  asr_engine_flush(eng);
  /* context correction runs after the finals: wait for it (stats json) */
  for (int k = 0; k < 1200; ++k) {
    char st[1024] = {0};
    if (asr_engine_stats_json(eng, st, sizeof(st)) < 0) break;
    const char* p = std::strstr(st, "\"correction_pending\":");
    if (!p || std::atoll(p + 21) == 0) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  if (!export_dir.empty()) {
    for (const char* fmt : {"json", "srt", "vtt", "txt"}) {
      const int n = asr_engine_export(eng, fmt, nullptr, 0);
      std::string buf(static_cast<size_t>(n) + 1, '\0');
      asr_engine_export(eng, fmt, &buf[0], n + 1);
      buf.resize(static_cast<size_t>(n));
      std::ofstream(Utf8Path(export_dir + "/transcript." + fmt), std::ios::binary) << buf;
    }
  }
  std::fprintf(stderr, "segments=%lld rtf=%.4f\n", static_cast<long long>(asr_engine_segment_count(eng)), asr_engine_rtf(eng));
  asr_engine_destroy(eng);
  return 0;
}
