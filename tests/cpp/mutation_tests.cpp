/**
 * @file mutation_tests.cpp
 * @brief Damaged files into every parser of a host's file (no models): an error or a result, never
 * a crash, a hang or a huge allocation. Fixed seeds; nightly runs it under ASan / UBSan.
 *
 *   sherpa_embed_asr_mutation_tests [rounds per seed file, default 300]
 */
#include <chrono>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "archive.hpp"
#include "onnx_writer.hpp"
#include "secure_store.hpp"
#include "swoosh_fusion.hpp"
#include "oed/store.hpp"
#include "sherpa_embed_asr/asr_c_api.h"
#include "sherpa_embed_asr/voiceprint.hpp"

namespace fs = std::filesystem;

namespace {

void Put(std::string* s, uint32_t v, int n) {
  for (int i = 0; i < n; ++i) s->push_back(static_cast<char>(v >> (8 * i)));
}

std::string Wav(uint16_t format, uint16_t ch, uint16_t bits, int frames) {
  std::string data;
  for (int i = 0; i < frames * ch * bits / 8; ++i) data.push_back(static_cast<char>(i * 37));
  std::string s = "RIFF";
  Put(&s, static_cast<uint32_t>(36 + data.size()), 4);
  s += "WAVEfmt ";
  Put(&s, 16, 4); Put(&s, format, 2); Put(&s, ch, 2); Put(&s, 16000, 4);
  Put(&s, 16000u * ch * bits / 8, 4); Put(&s, ch * bits / 8u, 2); Put(&s, bits, 2);
  s += "data";
  Put(&s, static_cast<uint32_t>(data.size()), 4);
  return s + data;
}

/* 128 kbit/s 44.1 kHz stereo frames of silence */
std::string Mp3(int frames) {
  std::string f("\xFF\xFB\x90\x64", 4);
  f.resize(417, '\0');
  std::string s;
  for (int i = 0; i < frames; ++i) s += f;
  return s;
}

std::string Caf(int frames) {
  const auto be = [](std::string* s, uint64_t v, int n) { for (int i = n - 1; i >= 0; --i) s->push_back(static_cast<char>(v >> (8 * i))); };
  std::string s("caff\0\1\0\0desc", 12);
  be(&s, 32, 8);
  double rate = 16000; uint64_t bits; std::memcpy(&bits, &rate, 8);
  be(&s, bits, 8); s += "lpcm"; be(&s, 0, 4); be(&s, 2, 4); be(&s, 1, 4); be(&s, 1, 4); be(&s, 16, 4);
  s += "data"; be(&s, 4 + 2u * frames, 8); be(&s, 0, 4);
  for (int i = 0; i < frames; ++i) be(&s, static_cast<uint64_t>(i * 91), 2);
  return s;
}

std::string Slurp(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(f), {});
}
void Spill(const fs::path& p, const std::string& s) { std::ofstream(p, std::ios::binary | std::ios::trunc) << s; }

std::string Mutate(const std::string& in, std::mt19937* rng) {
  std::string s = in;
  const auto at = [&](size_t n) { return static_cast<size_t>((*rng)() % std::max<size_t>(1, n)); };
  const int edits = 1 + static_cast<int>((*rng)() % 4);
  for (int e = 0; e < edits && !s.empty(); ++e) {
    /* mostly the header, where sizes and counts are */
    const size_t p = (*rng)() % 3 ? at(std::min<size_t>(s.size(), 96)) : at(s.size());
    switch ((*rng)() % 6) {
      case 0: s[p] = static_cast<char>((*rng)()); break;
      case 1: s[p] = static_cast<char>(s[p] ^ (1 << ((*rng)() % 8))); break;
      case 2: s.resize(p); break;
      case 3: s.insert(p, s.substr(at(s.size()), at(64))); break;
      case 4: s.erase(p, 1 + at(16)); break;
      default: { /* a size field at an extreme */
        static const uint32_t kBig[] = {0, 1, 0x7FFFFFFF, 0x80000000u, 0xFFFFFFFFu, 0xFFFF};
        const uint32_t v = kBig[(*rng)() % 6];
        for (size_t i = 0; i < 4 && p + i < s.size(); ++i) s[p + i] = static_cast<char>(v >> (8 * i));
      }
    }
  }
  return s;
}

void DecodeAudio(const std::string& bytes, const fs::path& file) {
  float* x = nullptr;
  int64_t frames = 0;
  int32_t ch = 0, sr = 0;
  char fmt[16], err[256];
  if (asr_audio_decode_memory(bytes.data(), static_cast<int64_t>(bytes.size()), &x, &frames, &ch, &sr, fmt, 16, err, 256) == ASR_OK) {
    volatile float last = frames > 0 ? x[frames * ch - 1] : 0.f; /* every promised sample is there */
    (void)last;
  }
  asr_buffer_free(x);
  Spill(file, bytes);
  AsrAudioReader* r = nullptr;
  if (asr_audio_reader_open(file.string().c_str(), &r, &ch, &sr, &frames, fmt, 16, err, 256) == ASR_OK) {
    std::vector<float> buf(static_cast<size_t>(ch) * 1024);
    int64_t got = 0;
    while (asr_audio_reader_read(r, buf.data(), 1024, &got, err, 256) == ASR_OK && got > 0) {}
  }
  asr_audio_reader_close(r);
}

/* A failed create still returns an engine so the host can read its error.
 * Stats must remain safe before Impl exists and while the diarizer is created
 * concurrently by the soft-cap API. This is model-free and runs in mutation CI. */
bool StatsSafeAfterFailedInit(const fs::path& dir) {
  AsrConfig cfg{};
  asr_config_init_defaults(&cfg);
  const std::string missing = (dir / "intentionally_missing_asr_model").string();
  cfg.model_dir = missing.c_str();
  AsrEngine* engine = asr_engine_create_ex(&cfg, "");
  if (!engine) return false;
  if (asr_engine_is_ready(engine) != 0) {
    asr_engine_destroy(engine);
    return false; /* the test must exercise the post-failed-init path */
  }

  auto read_stats = [&]() {
    char json[8192] = {};
    const int n = asr_engine_stats_json(engine, json, sizeof(json));
    return n >= 0 && std::strstr(json, "\"session_audio_dropped\"") &&
           std::strstr(json, "\"diarization_active\"") && std::strstr(json, "\"punct_model\"");
  };
  bool ok = read_stats(); /* after failed Init: Impl may still be null */

  std::atomic<bool> start{false};
  std::thread setter([&] {
    while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
    for (int i = 0; i < 2000; ++i)
      asr_diarization_set_soft_cap(engine, 4 + (i % 12));
  });
  start.store(true, std::memory_order_release);
  for (int i = 0; i < 2000; ++i) ok = read_stats() && ok;
  setter.join();
  char final_json[8192] = {};
  const int final_n = asr_engine_stats_json(engine, final_json, sizeof(final_json));
  ok = ok && final_n >= 0 && std::strstr(final_json, "\"diarization_active\":1");
  asr_engine_destroy(engine);
  return ok;
}

}  // namespace

#ifndef _WIN32
/* A label whose write failed right after another program's change was read in
 * stays pending: a later change of that program must not drop it. */
bool PendingLabelSurvives(const fs::path& dir) {
  const std::string path = (dir / "labels.oed").string(), key = (dir / "labels.key").string();
  std::string err;
  oed::Store other("campplus", "campplus"); /* the other program's store, not encrypted */
  const auto add = [&](const char* id, size_t axis) {
    std::vector<double> e(192, 0.0);
    e[axis] = 1.0;
    other.AddUserSample(id, e, 5.0, "enroll", 1.0, "default", id, "");
    return other.Save(path, &err);
  };
  if (!add("alice", 1)) return false;
  Spill(key, std::string(32, 'k')); /* readable by others: refused, so every encrypted write fails */
  fs::permissions(key, fs::perms::group_read | fs::perms::others_read, fs::perm_options::add);
  sherpa_embed_asr::VoiceprintOptions vp;
  vp.store = path;
  vp.key_file = key;
  std::string warn;
  sherpa_embed_asr::IdentifyingClusterer c(sherpa_embed_asr::DiarizationOptions{}, vp, &warn);
  std::vector<float> voice(192, 0.f);
  voice[7] = 1.f;
  c.LabelEmbedding(voice, 0.0, 4.0, false);
  if (!add("carol", 2)) return false;
  (void)c.LabelSpeaker(0.0, 4.0, "bob", "Bob", &err);
  if (!add("dave", 3)) return false;
  (void)c.ReloadVoiceprint(&err);
  const std::string js = c.ProfilesJson();
  if (js.find("carol") != std::string::npos && js.find("bob") != std::string::npos) return true;
  std::fprintf(stderr, "pending label lost: %s (%s)\n", js.c_str(), warn.c_str());
  return false;
}
#endif

int main(int argc, char** argv) {
  const int rounds = argc > 1 ? std::atoi(argv[1]) : 300;
  const fs::path dir = fs::temp_directory_path() / ("asr_mutation_" + std::to_string(std::random_device{}()));
  fs::create_directories(dir);
  if (!StatsSafeAfterFailedInit(dir)) {
    std::fprintf(stderr, "StatsSnapshot failed after failed init / concurrent diarizer setup\n");
    return 1;
  }
#ifndef _WIN32
  if (sherpa_embed_asr::SecureStoreAvailable() && !PendingLabelSurvives(dir)) return 1;
#endif
  using sherpa_embed_asr::ArchiveEntry;
  using sherpa_embed_asr::kSettingsMagic;
  std::string err, plain;
  if (!sherpa_embed_asr::EncodeArchive(kSettingsMagic, {ArchiveEntry("options.json", "{\"a\":1}"), ArchiveEntry("terms", std::string(300, 'x'))},
                                       &plain, &err)) {
    std::fprintf(stderr, "EncodeArchive: %s\n", err.c_str());
    return 1;
  }
  const fs::path file = dir / "input.bin", out = dir / "sealed.bin";
  const std::string path = file.string(), user = dir.string();
  const auto archive = [&](const std::string& b) {
    std::vector<ArchiveEntry> entries;
    std::string e;
    (void)sherpa_embed_asr::DecodeArchive(kSettingsMagic, b, &entries, &e);
  };
  const auto store = [&](const std::string& b) {
    Spill(file, b);
    oed::Store s;
    std::string e;
    sherpa_embed_asr::SecureStoreOptions opt;
    opt.key_file = (dir / "key").string();
    (void)sherpa_embed_asr::LoadSecureStore(path, opt, &s, &e);
  };
  const auto unseal = [&](const std::string& b) {
    Spill(file, b);
    void* data = nullptr;
    int64_t n = 0;
    char e[256];
    if (asr_file_unseal(user.c_str(), path.c_str(), nullptr, &data, &n, e, 256) == ASR_OK && n > 0) {
      volatile char last = static_cast<const char*>(data)[n - 1];
      (void)last;
    }
    asr_buffer_free(data);
  };
  const auto dictionary = [&](const std::string& b) {
    Spill(file, b);
    char text[256];
    (void)asr_dictionary_apply(path.c_str(), "点検のため停止中です。", text, 256);
  };
  const auto options = [&](const std::string& b) {
    std::vector<char> text(1 << 16);
    (void)asr_options_dump(nullptr, std::string(b.c_str()).c_str(), text.data(), 1 << 16);
    Spill(file, b);
    (void)asr_options_dump(nullptr, ("config=" + path).c_str(), text.data(), 1 << 16);
  };
  const auto audio = [&](const std::string& b) { DecodeAudio(b, file); };

  struct Case { const char* name; std::string seed; std::function<void(const std::string&)> run; };
  const auto onnx = [](const std::string& b) {
    std::string m = b;
    sherpa_embed_asr::FuseSwoosh(reinterpret_cast<uint8_t*>(m.data()), m.size());
  };
  std::vector<Case> cases = {
      {"onnx", onnx_writer::SwooshModel(false, "w"), onnx}, {"onnx-max", onnx_writer::SwooshModel(true, "w"), onnx},
      {"wav16", Wav(1, 1, 16, 900), audio},   {"wav24x2", Wav(1, 2, 24, 400), audio},
      {"wavfloat", Wav(3, 1, 32, 400), audio}, {"mp3", Mp3(6), audio},
      {"caf", Caf(500), audio},               {"archive", plain, archive},
      {"dictionary", "停止中\tていしちゅう\n# note\n点検 => 点検作業\n{\"a\": [\"b\"]}\n", dictionary},
      {"options", "config=x;emit_partials=1;max_speech_sec=12.5;diarization.similarity_threshold=0.3", options},
      {"json", "{\"diarization\":{\"speaker_gap_seconds\":1.0,\"x\":[1,2,{\"y\":null}]},\"provider\":\"cpu\"}", options},
  };
  if (asr_seal_available()) {
    char e[256] = "";
    if (asr_file_seal(user.c_str(), out.string().c_str(), "hello", 5, nullptr, e, 256) != ASR_OK) {
      std::fprintf(stderr, "asr_file_seal: %s\n", e);
      return 1;
    }
    cases.push_back({"sealed", Slurp(out), unseal});
    oed::Store s;
    sherpa_embed_asr::SecureStoreOptions opt;
    opt.key_file = (dir / "key").string();
    for (const bool encrypt : {true, false}) {
      opt.encrypt = encrypt;
      if (!sherpa_embed_asr::SaveSecureStore(out.string(), opt, s, &err)) {
        std::fprintf(stderr, "SaveSecureStore: %s\n", err.c_str());
        return 1;
      }
      cases.push_back({encrypt ? "store" : "store-plain", Slurp(out), store});
    }
  }
  int slow = 0;
  for (const Case& c : cases) {
    std::mt19937 rng(20261224);
    double worst = 0;
    c.run(c.seed);
    c.run("");
    for (int i = 0; i < rounds; ++i) {
      const std::string b = Mutate(c.seed, &rng);
      Spill(dir / "last.bin", b); /* stays when the process dies: the input to look at */
      const auto t = std::chrono::steady_clock::now();
      c.run(b);
      worst = std::max(worst, std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
    }
    std::printf("%-12s %d damaged files, slowest %.3f s\n", c.name, rounds, worst);
    if (worst > 5.0) ++slow;
  }
  std::error_code ec;
  fs::remove_all(dir, ec);
  if (slow) std::fprintf(stderr, "%d kinds took over 5 s for one file\n", slow);
  return slow ? 1 : 0;
}
