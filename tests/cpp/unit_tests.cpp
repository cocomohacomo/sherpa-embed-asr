/**
 * @file unit_tests.cpp
 * @brief Model-free C++ unit tests (no framework; ctest / smoke CI).
 */
#include <cmath>
#include <cstring>
#include <limits>
#include <cstdlib>
#include "path_util.hpp"
#include "linear_resampler.hpp"
#include "settings_apply.hpp"
#include "settings_pack.hpp"
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <cstdio>
#include <string>
#include <vector>

#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <new>
#include <thread>

#include "finalize_split.hpp"
#include "asr_model.hpp"
#include "text_format.hpp"
#include "crosstalk.hpp"
#include "input_resampler.hpp"
#include "mix_polarity.hpp"
#include "aux_iva.hpp"
#include "fft.hpp"
#include "secure_store.hpp"
#include "speaker_model_id.hpp"
#include "voiceprint_db.hpp"
#include "oed/store.hpp"
#include "sherpa_embed_asr/finalize_queue.hpp"
#include "sherpa_embed_asr/term_learner.hpp"
#include "sherpa_embed_asr/punct_tidy.hpp"
#include "sherpa_embed_asr/homophone.hpp"
#include "stream_cuts.hpp"
#include "sherpa_embed_asr/audio_conditioning.hpp"
#include "sherpa_embed_asr/correction.hpp"
#include "sherpa_embed_asr/seibunka.hpp"
#include "sherpa_embed_asr/text_scorer.hpp"
#include "sherpa_embed_asr/textpost.hpp"
#include "sherpa_embed_asr/diarization.hpp"
#include "archive.hpp"
#include "byte_io.hpp"
#include "session_audio.hpp"
#include "audio_decode.hpp"
#include "user_dir.hpp"
#include "file_io.hpp"
#include "sherpa_embed_asr/speaker_book.hpp"
#include "sherpa_embed_asr/transcript.hpp"
#include "sherpa_embed_asr/ngram_scorer.hpp"
#include "sherpa_embed_asr/punct_loglinear.hpp"
#include "sherpa_embed_asr/seibunka_ranker.hpp"
#include "sherpa_embed_asr/segmentation.hpp"
#include "dense.hpp"
#include "onnx_writer.hpp"
#include "hotword_graph.hpp"
#include "swoosh_fusion.hpp"

using namespace sherpa_embed_asr;

static int g_fail = 0;
#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); \
      ++g_fail;                                                             \
    }                                                                       \
  } while (0)

static void TestSplitTwoPieces() {
  DecodedUtterance w;
  w.text = "あいう、えお";
  w.times = {0.10f, 0.40f, 0.90f, 1.20f, 1.50f}; /* 、 has no time */
  w.wall = 2.0;
  AsrToken t1{"あ", 0.10, false, 0.0}, t2{"え", 1.20, false, 0.0};
  w.tokens = {t1, t2};
  /* pieces: [0, 1.0 s) and [1.0 s, 2.0 s) at 16 kHz */
  const auto s = SplitByPieces(w, {{0, 16000}, {16000, 32000}}, 16000.0, 0.0);
  CHECK(s.size() == 2);
  CHECK(s[0].text == "あいう、");
  CHECK(s[1].text == "えお");
  CHECK(s[0].times.size() == 3 && s[1].times.size() == 2);
  CHECK(std::fabs(s[1].times[0] - 0.20f) < 1e-5);   /* on the piece's clock */
  CHECK(std::fabs(s[0].wall - 1.0) < 1e-9 && std::fabs(s[1].wall - 1.0) < 1e-9);
  CHECK(s[0].tokens.size() == 1 && s[1].tokens.size() == 1);
  CHECK(std::fabs(s[1].tokens[0].t - 0.20) < 1e-9);
}

static void TestSplitShiftMovesBoundaryChar() {
  DecodedUtterance w;
  w.text = "かき";
  w.times = {0.50f, 0.95f};
  /* shift 0.1 s: "き" (0.95 + 0.1 >= 1.0) goes to the second piece */
  const auto s = SplitByPieces(w, {{0, 16000}, {16000, 32000}}, 16000.0, 0.1);
  CHECK(s[0].text == "か");
  CHECK(s[1].text == "き");
}

static void TestSplitPunctuationAndTokenBoundary() {
  DecodedUtterance w;
  w.text = "あ、い。う";
  w.times = {0.90f, 1.00f, 1.10f};
  w.wall = 1.0;
  w.tokens = {AsrToken{"a", 0.90, false, 0.0}, AsrToken{"i", 1.00, false, 0.0}};
  const auto s = SplitByPieces(w, {{0, 16000}, {16000, 32000}}, 16000.0, 0.0);
  CHECK(s.size() == 2);
  CHECK(s[0].text == "あ、");
  CHECK(s[1].text == "い。う");
  CHECK(s[0].times.size() == 1 && std::fabs(s[0].times[0] - 0.90f) < 1e-6f);
  CHECK(s[1].times.size() == 2 && std::fabs(s[1].times[0]) < 1e-6f &&
        std::fabs(s[1].times[1] - 0.10f) < 1e-6f);
  CHECK(s[0].tokens.size() == 1 && s[0].tokens[0].text == "a");
  CHECK(s[1].tokens.size() == 1 && s[1].tokens[0].text == "i");
  CHECK(std::fabs(s[0].tokens[0].t - 0.90) < 1e-9);
  CHECK(std::fabs(s[1].tokens[0].t) < 1e-9);
  CHECK(std::fabs(s[0].wall - 0.5) < 1e-9 && std::fabs(s[1].wall - 0.5) < 1e-9);
}


static void TestSplitMissingAndShortTimesFallback() {
  DecodedUtterance w;
  w.text = "あいう";
  w.wall = 2.0;
  const auto missing = SplitByPieces(w, {{0, 16000}, {16000, 32000}}, 16000.0, 0.0);
  CHECK(missing.size() == 2);
  CHECK(missing[0].text.empty() && missing[1].text == "あいう");
  CHECK(missing[1].times.size() == 3);
  for (float t : missing[1].times) CHECK(std::fabs(t - 1.0f) < 1e-6f);

  w.times = {0.25f};
  const auto short_times = SplitByPieces(w, {{0, 16000}, {16000, 32000}}, 16000.0, 0.0);
  CHECK(short_times[0].text == "あ" && short_times[1].text == "いう");
  CHECK(short_times[0].times.size() == 1 && std::fabs(short_times[0].times[0] - 0.25f) < 1e-6f);
  CHECK(short_times[1].times.size() == 2);
  CHECK(std::fabs(short_times[1].times[0] - 1.0f) < 1e-6f &&
        std::fabs(short_times[1].times[1] - 1.0f) < 1e-6f);
}

static void TestSplitPunctuationPrefixAndUnicodeWhitespace() {
  DecodedUtterance w;
  w.text = "、あ";
  w.times = {1.0f};
  const auto prefix = SplitByPieces(w, {{0, 16000}, {16000, 32000}}, 16000.0, 0.0);
  /* leading punctuation before the first timed char: not specified yet (not asserted) */
  (void)prefix;

  w.text = "　あ　い　";
  w.times = {0.25f, 1.25f};
  const auto spaces = SplitByPieces(w, {{0, 16000}, {16000, 32000}}, 16000.0, 0.0);
  CHECK(spaces[0].text == "あ" && spaces[1].text == "い");
}

static void TestSplitShiftExactBoundary() {
  DecodedUtterance w;
  w.text = "あい";
  w.times = {0.8749f, 0.875f};
  const auto s = SplitByPieces(w, {{0, 16000}, {16000, 32000}}, 16000.0, 0.125);
  CHECK(s[0].text == "あ" && s[1].text == "い");
}

static void TestSplitEmpty() {
  DecodedUtterance w;
  const auto s = SplitByPieces(w, {{0, 100}, {100, 200}}, 16000.0, 0.0);
  CHECK(s.size() == 2 && s[0].text.empty() && s[1].text.empty());
}

static std::string Slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

/* WriteArchive consumes its entries: a test's copy */
static std::vector<ArchiveEntry>* Copy(const std::vector<ArchiveEntry>& v) {
  static std::vector<ArchiveEntry> t;
  t = v;
  return &t;
}

static bool WriteSettingsPack(const std::string& path, const std::vector<ArchiveEntry>& entries, std::string* err) {
  return WriteArchive(path, kSettingsMagic, Copy(entries), nullptr, err);
}
static bool ReadSettingsPack(const std::string& path, std::vector<ArchiveEntry>* entries, std::string* err) {
  return ReadArchive(path, kSettingsMagic, SealKey{}, 1u << 29, entries, nullptr, err);
}

static void TestSettingsPackIo() {
  const std::string path = "seaset-unit-test.seaset";
  std::string err;
  std::vector<ArchiveEntry> in = {{"manifest.json", "{}"}, {"hotwords.txt", "term:2"}};
  CHECK(WriteSettingsPack(path, in, &err));
  std::vector<ArchiveEntry> out;
  CHECK(ReadSettingsPack(path, &out, &err));
  CHECK(out.size() == 2);
  CHECK(out[0].name == "manifest.json" && out[0].data == "{}");
  CHECK(out[1].name == "hotwords.txt" && out[1].data == "term:2");
  CHECK(!std::filesystem::exists(path + ".tmp"));
#ifndef _WIN32
  /* voiceprints and names travel in plain form: owner-only */
  CHECK((std::filesystem::status(path).permissions() &
         (std::filesystem::perms::group_all | std::filesystem::perms::others_all)) == std::filesystem::perms::none);
#endif

  {
    std::ifstream f(path, std::ios::binary);
    std::string bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    bytes.push_back('x');
    std::ofstream w(path, std::ios::binary | std::ios::trunc);
    w.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  }
  CHECK(!ReadSettingsPack(path, &out, &err));
  CHECK(err.find("trailing") != std::string::npos);

  auto put32 = [](std::string* o, uint32_t v) {
    for (int i = 0; i < 4; ++i) o->push_back(static_cast<char>((v >> (8 * i)) & 0xff));
  };
  auto put16 = [](std::string* o, uint16_t v) {
    o->push_back(static_cast<char>(v & 0xff));
    o->push_back(static_cast<char>((v >> 8) & 0xff));
  };
  auto put64 = [](std::string* o, uint64_t v) {
    for (int i = 0; i < 8; ++i) o->push_back(static_cast<char>((v >> (8 * i)) & 0xff));
  };
  std::string evil = "SEASET01";
  put32(&evil, 1);
  put32(&evil, 1);
  put16(&evil, 1);
  evil.push_back('a');
  put64(&evil, ~uint64_t{0});
  {
    std::ofstream w(path, std::ios::binary | std::ios::trunc);
    w.write(evil.data(), static_cast<std::streamsize>(evil.size()));
  }
  CHECK(!ReadSettingsPack(path, &out, &err));
  CHECK(err.find("truncated") != std::string::npos);

  std::string bomb = "SEASET01";
  put32(&bomb, 1);
  put32(&bomb, 0xffffffffu);
  {
    std::ofstream w(path, std::ios::binary | std::ios::trunc);
    w.write(bomb.data(), static_cast<std::streamsize>(bomb.size()));
  }
  CHECK(!ReadSettingsPack(path, &out, &err));
  CHECK(err.find("too many") != std::string::npos);

  CHECK(!WriteSettingsPack(path, {{"a.json", "1"}, {"a.json", "2"}}, &err));
  CHECK(err.find("duplicate") != std::string::npos);
  std::filesystem::remove(path);
}


/* sealed archives: passphrase (portable), device key, wrong key, tamper */

static void TestArchiveDecodeHostileNamesAndAtomicity() {
  auto put16 = [](std::string* out, uint16_t v) {
    out->push_back(static_cast<char>(v & 0xff));
    out->push_back(static_cast<char>((v >> 8) & 0xff));
  };
  auto put32 = [](std::string* out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out->push_back(static_cast<char>((v >> (8 * i)) & 0xff));
  };
  auto put64 = [](std::string* out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out->push_back(static_cast<char>((v >> (8 * i)) & 0xff));
  };
  auto make = [&](const std::vector<std::pair<std::string, std::string>>& values) {
    std::string bytes = "SEASET01";
    put32(&bytes, 1);
    put32(&bytes, static_cast<uint32_t>(values.size()));
    for (const auto& value : values) {
      put16(&bytes, static_cast<uint16_t>(value.first.size()));
      bytes += value.first;
      put64(&bytes, value.second.size());
      bytes += value.second;
    }
    return bytes;
  };
  auto rejected_without_mutation = [&](const std::string& bytes) {
    std::vector<ArchiveEntry> out = {{"sentinel", "unchanged"}};
    std::string err;
    const bool ok = DecodeArchive(kSettingsMagic, bytes, &out, &err);
    CHECK(!ok);
    CHECK(out.size() == 1 && out[0].name == "sentinel" && out[0].data == "unchanged");
    CHECK(!err.empty());
  };

  rejected_without_mutation(make({{"../escape", "x"}}));
  rejected_without_mutation(make({{"nested/file", "x"}}));
  rejected_without_mutation(make({{"nested\\\\file", "x"}}));
  rejected_without_mutation(make({{std::string("bad\\x01name", 8), "x"}}));
  rejected_without_mutation(make({{"", "x"}}));
  rejected_without_mutation(make({{std::string(65, 'n'), "x"}}));
  rejected_without_mutation(make({{"same", "one"}, {"same", "two"}}));

  std::string huge_count = "SEASET01";
  put32(&huge_count, 1);
  put32(&huge_count, 0xffffffffu);
  rejected_without_mutation(huge_count);

  std::string truncated_name = "SEASET01";
  put32(&truncated_name, 1); put32(&truncated_name, 1);
  put16(&truncated_name, 4); truncated_name += "ab";
  rejected_without_mutation(truncated_name);

  std::string truncated_payload = "SEASET01";
  put32(&truncated_payload, 1); put32(&truncated_payload, 1);
  put16(&truncated_payload, 1); truncated_payload += "a";
  put64(&truncated_payload, 100); truncated_payload += "short";
  rejected_without_mutation(truncated_payload);

  std::string trailing = make({{"ok", "data"}});
  trailing.push_back('!');
  rejected_without_mutation(trailing);

  std::vector<ArchiveEntry> out = {{"stale", "old"}};
  std::string err;
  CHECK(DecodeArchive(kSettingsMagic, make({{"ok", "data"}}), &out, &err));
  CHECK(out.size() == 1 && out[0].name == "ok" && out[0].data == "data");
  CHECK(DecodeArchive(kSettingsMagic, make({}), &out, &err));
  CHECK(out.empty());

  /* Canonical v1 byte fixture: magic | version | count | name | u64 payload length | payload. */
  std::string golden = "SEASET01";
  put32(&golden, 1); put32(&golden, 1);
  put16(&golden, 1); golden += "a";
  put64(&golden, 1); golden += "b";
  std::string encoded, encode_err;
  CHECK(EncodeArchive(kSettingsMagic, {{"a", "b"}}, &encoded, &encode_err));
  CHECK(encoded == golden);
  CHECK(DecodeArchive(kSettingsMagic, golden, &out, &err));
  CHECK(out.size() == 1 && out[0].name == "a" && out[0].data == "b");

  std::string unknown_version = golden;
  unknown_version[8] = 2;
  rejected_without_mutation(unknown_version);
}


static void TestSealedArchive() {
  namespace fs = std::filesystem;
  if (!SealAvailable()) {
    std::fprintf(stderr, "sealed archive: no crypto backend, skipped\n");
    return;
  }
  const fs::path dir = fs::path("sea_archive_unit_" + std::to_string(std::rand()));
  fs::create_directories(dir);
  const std::string path = (dir / "s.seases").string();
  const std::vector<ArchiveEntry> in = {{"manifest.json", "{\"k\":\"山田\"}"}, {"audio.pcm16", std::string(5000, 'a')}};
  std::string err;
  SealKey pass;
  pass.passphrase = "correct horse";
  pass.label = "saved session";
  CHECK(!WriteArchive(path, kSessionMagic, Copy(in), &pass, &err, 4096)); /* larger than it may be read back */
  CHECK(!fs::exists(path) && err.find("too large") != std::string::npos);
  {
    /* a write that fails (the folder is a file) leaves nothing behind */
    const fs::path blocker = dir / "blocker";
    std::ofstream(blocker.string()) << "x";
    CHECK(!WriteArchive((blocker / "s.seases").string(), kSessionMagic, Copy(in), &pass, &err));
    size_t files = 0;
    for (const auto& f : fs::directory_iterator(dir)) files += f.path().filename().string().find(".tmp") != std::string::npos;
    CHECK(files == 0);
    fs::remove(blocker);
    /* a write that fails over an existing archive leaves it as it was:
     * refused for its size, or the name taken by a folder (the rename fails) */
    const std::string keep = (dir / "keep.seases").string();
    CHECK(WriteArchive(keep, kSessionMagic, Copy(in), &pass, &err));
    const std::string before = Slurp(keep);
    CHECK(!WriteArchive(keep, kSessionMagic, Copy(in), &pass, &err, 4096));
    CHECK(Slurp(keep) == before);
    const fs::path taken = dir / "taken.seases";
    fs::create_directories(taken / "inside");
    CHECK(!WriteArchive(taken.string(), kSessionMagic, Copy(in), &pass, &err));
    CHECK(fs::is_directory(taken / "inside"));
    files = 0;
    for (const auto& f : fs::directory_iterator(dir)) files += f.path().filename().string().find(".tmp") != std::string::npos;
    CHECK(files == 0);
    fs::remove_all(taken);
    fs::remove(keep);
  }
  CHECK(WriteArchive(path, kSessionMagic, Copy(in), &pass, &err));
  const std::string disk = Slurp(path);
  CHECK(disk.compare(0, 8, "SEASEC01") == 0);
  CHECK(disk.find("manifest") == std::string::npos && disk.find("山田") == std::string::npos);
  CHECK(SealSource(disk, kSealedMagic) == 3);
  std::vector<ArchiveEntry> out;
  bool sealed = false;
  CHECK(ReadArchive(path, kSessionMagic, pass, 1u << 20, &out, &sealed, &err));
  CHECK(sealed && out.size() == 2 && out[0].data == in[0].data && out[1].data == in[1].data);
  SealKey wrong = pass;
  wrong.passphrase = "wrong";
  CHECK(!ReadArchive(path, kSessionMagic, wrong, 1u << 20, &out, nullptr, &err));
  CHECK(err.find("passphrase") != std::string::npos);
  CHECK(!ReadArchive(path, kSessionMagic, SealKey{}, 1u << 20, &out, nullptr, &err));
  CHECK(err.find("passphrase") != std::string::npos);
  /* another kind of archive inside: refused after opening */
  CHECK(!ReadArchive(path, kSettingsMagic, pass, 1u << 20, &out, nullptr, &err));
  CHECK(err.find("SEASET01") != std::string::npos);
  {
    std::string bad = disk;
    bad[bad.size() / 2] = static_cast<char>(bad[bad.size() / 2] ^ 1);
    std::ofstream w(path, std::ios::binary | std::ios::trunc);
    w.write(bad.data(), static_cast<std::streamsize>(bad.size()));
  }
  CHECK(!ReadArchive(path, kSessionMagic, pass, 1u << 20, &out, nullptr, &err));
  /* device key (DPAPI on Windows; a key file elsewhere, made on first use) */
  const SealKey dev = ArchiveKey(dir.string(), "", "settings pack");
  CHECK(WriteArchive(path, kSettingsMagic, Copy(in), &dev, &err));
  CHECK(ReadArchive(path, kSettingsMagic, dev, 1u << 20, &out, &sealed, &err));
  CHECK(sealed && out.size() == 2);
#ifndef _WIN32
  CHECK(fs::exists(DeviceKeyFile(dir.string())));
  CHECK((fs::status(DeviceKeyFile(dir.string())).permissions() & (fs::perms::group_all | fs::perms::others_all)) ==
        fs::perms::none);
  CHECK((fs::status(dir / "keys").permissions() & (fs::perms::group_all | fs::perms::others_all)) == fs::perms::none);
#endif
  std::error_code ec;
  fs::remove_all(dir, ec);
}

/* model / dictionary files: one reader (UTF-8 path, size cap, one error style) */
static void TestReadModelFile() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::u8path(u8"sea_読み込み_" + std::to_string(std::rand()));
  fs::create_directories(dir);
  const std::string path = (dir / fs::u8path(u8"辞書.tsv")).u8string();
  {
    std::ofstream w(fs::u8path(path), std::ios::binary);
    w << "あ\tい\n";
  }
  std::string data, err;
  CHECK(ReadModelFile(path, &data, &err) && data == "あ\tい\n");
  CHECK(!ReadModelFile(path, &data, &err, 3) && err.find("too large") != std::string::npos);
  CHECK(!ReadModelFile(path + ".none", &data, &err) && err.find("not found") != std::string::npos);
  std::error_code ec;
  fs::remove_all(dir, ec);
}

static void TestUserDir() {
  CHECK(UserDir("/x/y") == "/x/y");
  CHECK(!UserDir("").empty());
  CHECK(UserDir("").find("sherpa-embed-asr") != std::string::npos ||
        std::getenv("SHERPA_EMBED_ASR_USER_DIR") != nullptr);
  CHECK(UserPath("/base", "") == "");
#ifndef _WIN32
  CHECK(UserPath("/base", "/abs/f.seases") == "/abs/f.seases");
  CHECK(UserPath("/base", "sessions/a.seases") == "/base/sessions/a.seases");
  CHECK(DeviceKeyFile("/base") == "/base/keys/device.key");
#endif
}

static void TestByteIo() {
  ByteWriter w;
  w.U8(7);
  w.I32(-5);
  w.F64(1.25);
  w.Str("あい");
  w.F32s({1.f, 2.f});
  ByteReader r(w.bytes());
  CHECK(r.U8() == 7 && r.I32() == -5 && r.F64() == 1.25 && r.Str() == "あい");
  const auto v = r.F32s();
  CHECK(v.size() == 2 && v[1] == 2.f && r.done());
  /* a hostile count fails without allocating */
  ByteWriter h;
  h.U64(~0ull);
  ByteReader hr(h.bytes());
  CHECK(hr.F64s().empty() && !hr.ok());
  const std::string cut_off("\x01\x02");
  ByteReader tr(cut_off);
  tr.U32();
  CHECK(!tr.ok());
}

static void TestSessionAudioWavStreamed() {
  /* streamed WriteWav: samples across 64 K blocks, the gap as silence */
  SessionAudio a(16000);
  std::vector<float> x(70000, 0.5f);
  a.Append(x.data(), 70000);
  a.Begin(5.0); /* gap 70000..80000 */
  std::vector<float> y(10, -0.25f);
  a.Append(y.data(), 10);
  const std::string wav = "sea_session_stream.wav";
  std::string err;
  CHECK(a.WriteWav(wav, &err));
  const std::string d = Slurp(wav);
  std::remove(wav.c_str());
  CHECK(d.size() == 44 + 80010 * 2);
  auto at = [&](size_t i) {
    return static_cast<int16_t>(static_cast<uint8_t>(d[44 + 2 * i]) | static_cast<uint8_t>(d[45 + 2 * i]) << 8);
  };
  CHECK(at(0) == 16384 && at(65535) == 16384 && at(65536) == 16384 && at(69999) == 16384);
  CHECK(at(70000) == 0 && at(79999) == 0);
  CHECK(at(80000) == -8192 && at(80009) == -8192);
}

static void TestStreamedArchiveEntryFailures() {
  /* a streamed entry that fails, writes the wrong size or throws: nothing
   * written, an existing archive kept */
  namespace fs = std::filesystem;
  const fs::path dir = fs::path("sea_stream_unit_" + std::to_string(std::rand()));
  fs::create_directories(dir);
  const std::string keep = (dir / "keep.seases").string();
  std::string err;
  auto entries = [](int mode) {
    std::vector<ArchiveEntry> v;
    v.push_back({"manifest.json", "{}"});
    ArchiveEntry e{"audio.pcm16", {}};
    e.stream_size = 8;
    e.stream = [mode](std::string* out) {
      if (mode == 1) return false;
      if (mode == 3) throw std::runtime_error("boom");
      out->append(mode == 2 ? 7 : 8, 'z');
      return true;
    };
    v.push_back(std::move(e));
    return v;
  };
  auto good = entries(0);
  CHECK(WriteArchive(keep, kSessionMagic, &good, nullptr, &err));
  std::vector<ArchiveEntry> back;
  bool sealed = true;
  CHECK(ReadArchive(keep, kSessionMagic, SealKey{}, 1u << 20, &back, &sealed, &err));
  CHECK(back.size() == 2 && back[1].data == std::string(8, 'z'));
  const std::string before = Slurp(keep);
  for (int mode = 1; mode <= 3; ++mode) {
    auto bad = entries(mode);
    bool threw = false;
    try {
      CHECK(!WriteArchive(keep, kSessionMagic, &bad, nullptr, &err));
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw == (mode == 3));
    CHECK(Slurp(keep) == before);
  }
  size_t files = 0;
  for (const auto& f : fs::directory_iterator(dir)) files += 1;
  CHECK(files == 1);
  std::string enc;
  CHECK(!EncodeArchive(kSessionMagic, entries(0), &enc, &err));
  fs::remove_all(dir);
}

static void TestSessionAudioSaveWhileAppending() {
  /* saves while another thread appends: each save is an exact prefix of the
   * final audio, Append never waits for a whole save, a Clear fails it */
  SessionAudio a(16000);
  std::vector<float> x(1600);
  for (size_t i = 0; i < x.size(); ++i) x[i] = 0.0005f * static_cast<float>(i % 1000);
  for (int i = 0; i < 2000; ++i) a.Append(x.data(), 1600); /* 200 s held */
  std::atomic<bool> run{true};
  std::atomic<long long> worst_us{0};
  std::thread feeder([&] {
    /* Extent() is taken again for each save, and this thread appends the
     * whole time. A tight loop on a slow CPU grows the buffer faster than
     * the save can copy it (PC-A: std::bad_alloc, previously an
     * uncaught terminate / 0xc0000409). A short pause keeps the overlap
     * and bounds the audio. */
    while (run) {
      const auto t0 = std::chrono::steady_clock::now();
      a.Append(x.data(), 160);
      const long long us = std::chrono::duration_cast<std::chrono::microseconds>(
                               std::chrono::steady_clock::now() - t0).count();
      if (us > worst_us) worst_us = us;
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
  });
  std::vector<std::string> saves;
  long long save_us = 0;
  for (int i = 0; i < 5; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    const SessionAudio::SaveExtent e = a.Extent();
    std::string s;
    s.reserve(static_cast<size_t>(e.bytes));
    CHECK(a.AppendSave(e, &s));
    CHECK(s.size() == e.bytes);
    save_us = std::max<long long>(save_us, std::chrono::duration_cast<std::chrono::microseconds>(
                                               std::chrono::steady_clock::now() - t0).count());
    saves.push_back(std::move(s));
  }
  run = false;
  feeder.join();
  const std::string all = a.SaveBytes();
  for (const auto& s : saves) { /* same audio as the final: the header's counts differ */
    CHECK(s.size() <= all.size());
    CHECK(s.compare(32, std::string::npos, all, 32, s.size() - 32) == 0);
  }
  std::fprintf(stderr, "session audio save: %.1f ms per 200 s save, worst Append wait %.2f ms\n", save_us / 1000.0,
               worst_us.load() / 1000.0);
  /* replaced in the middle of a save: refused, the caller's bytes kept */
  const SessionAudio::SaveExtent e = a.Extent();
  std::thread clearer([&] { a.Clear(); });
  clearer.join();
  std::string s = "pre";
  CHECK(!a.AppendSave(e, &s) && s == "pre");
}

static void TestSeparatorsChunkInvariant() {
  /* AuxIVA / crosstalk consume hops by offset (one erase per push): the
   * output does not depend on how the input was cut */
  const int n = 16000 * 3;
  std::vector<std::vector<float>> x(2, std::vector<float>(static_cast<size_t>(n)));
  unsigned r = 7;
  for (int i = 0; i < n; ++i) {
    r = r * 1103515245u + 12345u;
    const float v = static_cast<float>((r >> 9) & 0xffff) / 65536.f - 0.5f;
    x[0][static_cast<size_t>(i)] = 0.3f * std::sin(0.01f * i) + 0.1f * v;
    x[1][static_cast<size_t>(i)] = 0.2f * std::sin(0.013f * i + 1.f) + 0.1f * v;
  }
  auto run = [&](auto& t, int chunk) {
    std::vector<std::vector<float>> out(2);
    for (int i = 0; i < n; i += chunk) {
      const int m = std::min(chunk, n - i);
      const float* p[2] = {x[0].data() + i, x[1].data() + i};
      t.Push(p, m, &out);
    }
    t.Flush(&out);
    return out;
  };
  std::vector<std::vector<float>> ref_iva, ref_ct;
  for (int chunk : {n, 16000, 1600, 333}) {
    OnlineAuxIva iva;
    iva.Init();
    CrosstalkCanceller ct;
    ct.Init(2);
    const auto a = run(iva, chunk), b = run(ct, chunk);
    if (ref_iva.empty()) {
      ref_iva = a;
      ref_ct = b;
      CHECK(a[0].size() == static_cast<size_t>(n) && b[0].size() == static_cast<size_t>(n));
    }
    CHECK(a == ref_iva);
    CHECK(b == ref_ct);
  }
  /* someone speaks in channel 1 only, leaking into 0: the filters adapt,
   * and the AVX2 loops give the portable ones' bits */
  for (int i = 0; i < n; ++i) {
    const bool on = (i / 8000) % 2 == 1;
    x[1][static_cast<size_t>(i)] = on ? 0.4f * std::sin(0.013f * i) * std::sin(0.0007f * i) : 1e-4f * std::sin(0.3f * i);
    x[0][static_cast<size_t>(i)] = 0.1f * (i > 30 ? x[1][static_cast<size_t>(i - 30)] : 0.f) + 1e-4f * std::sin(0.2f * i);
  }
  CrosstalkCanceller fast, plain;
  fast.Init(2);
  plain.Init(2);
  plain.SetPortable(true);
  const auto f = run(fast, 1600), p = run(plain, 1600);
  double worst = 0.0;
  for (size_t c = 0; c < 2; ++c)
    for (size_t i = 0; i < f[c].size() && i < p[c].size(); ++i)
      worst = std::max(worst, std::fabs(static_cast<double>(f[c][i]) - p[c][i]));
  if (f != p) std::fprintf(stderr, "crosstalk: AVX2 and portable differ by up to %g\n", worst);
  CHECK(f == p);
  double before = 0.0, after = 0.0; /* it did adapt: the last leak is weaker */
  for (int i = n - 8000; i < n; ++i) {
    before += x[0][static_cast<size_t>(i)] * x[0][static_cast<size_t>(i)];
    after += f[0][static_cast<size_t>(i)] * f[0][static_cast<size_t>(i)];
  }
  CHECK(after < 0.5 * before);
}

static void TestSessionAudioSaveExtent() {
  /* the archive streams audio from an extent taken earlier: audio appended
   * after it is left out, a replaced session is refused */
  SessionAudio a(16000);
  std::vector<float> x(1000);
  for (size_t i = 0; i < x.size(); ++i) x[i] = 0.001f * static_cast<float>(i % 300);
  a.Append(x.data(), 600);
  a.Begin(10.0);
  a.Append(x.data(), 500);
  const std::string want = a.SaveBytes();
  const SessionAudio::SaveExtent e = a.Extent();
  CHECK(e.bytes == want.size());
  a.Append(x.data() + 500, 400); /* grows the last span after the extent */
  a.Begin(20.0);
  a.Append(x.data(), 100);
  std::string got = "pre";
  CHECK(a.AppendSave(e, &got));
  CHECK(got == "pre" + want);
  a.Clear();
  std::string none;
  CHECK(!a.AppendSave(e, &none));
}

static void TestSessionAudioDropped() {
  /* past what a saved session holds, audio is dropped and counted; the count follows
   * the held audio: reset by Clear(false) and LoadBytes, kept by Clear(true) */
  const int64_t max = ((4ll << 30) - (256ll << 20)) / 2;
  SessionAudio a(16000);
  a.Begin(static_cast<double>(max - 10) / 16000.0);
  std::vector<float> x(100, 0.1f);
  a.Append(x.data(), 100);
  CHECK(a.Dropped() == 90);
  const float* ch[2] = {x.data(), x.data()};
  a.AppendMean(ch, 2, 100);
  CHECK(a.Dropped() == 190);
  a.Clear(true);
  CHECK(a.Dropped() == 190);
  const std::string saved = a.SaveBytes();
  std::string err;
  CHECK(a.LoadBytes(saved, &err));
  CHECK(a.Dropped() == 0);
  a.Append(x.data(), 5);
  CHECK(a.Dropped() == 5);
  a.Clear(false);
  CHECK(a.Dropped() == 0);
}

static void TestSessionAudio() {
  SessionAudio a(16000);
  std::vector<float> x(1600, 0.5f);
  a.Begin(0.0);
  a.Append(x.data(), 1600);
  a.Begin(0.1); /* continues */
  a.Append(x.data(), 1600);
  a.Begin(2.0); /* a gap: a new span */
  const float* ch[2] = {x.data(), x.data()};
  a.AppendMean(ch, 2, 1600);
  CHECK(std::fabs(a.Seconds() - 0.3) < 1e-9);
  const std::string bytes = a.SaveBytes();
  CHECK(bytes.size() < 4 * 1600 * 2 + 200); /* the gap costs nothing */
  SessionAudio b(16000);
  std::string err;
  CHECK(b.LoadBytes(bytes, &err));
  CHECK(b.SaveBytes() == bytes);
  CHECK(!b.LoadBytes(bytes.substr(0, bytes.size() - 1), &err));
  CHECK(b.SaveBytes() == bytes); /* failed restore keeps the previous audio */

  ByteWriter overflow;
  overflow.U32(1);
  overflow.U32(16000);
  overflow.U64(1);
  overflow.I64(std::numeric_limits<int64_t>::max());
  overflow.U64(1);
  overflow.U16(0);
  CHECK(!b.LoadBytes(overflow.bytes(), &err));
  CHECK(b.SaveBytes() == bytes);

  ByteWriter negative;
  negative.U32(1);
  negative.U32(16000);
  negative.U64(1);
  negative.I64(-1);
  negative.U64(1);
  negative.U16(0);
  CHECK(!b.LoadBytes(negative.bytes(), &err));
  CHECK(b.SaveBytes() == bytes);

  const std::string wav = "sea_session_unit.wav";
  CHECK(b.WriteWav(wav, &err));
  const std::string disk = Slurp(wav);
  CHECK(disk.compare(0, 4, "RIFF") == 0 && disk.size() == 44 + static_cast<size_t>(2.1 * 16000) * 2);
  std::remove(wav.c_str());
  b.Clear(true);
  b.Append(x.data(), 10);
  SessionAudio c(16000);
  CHECK(c.LoadBytes(b.SaveBytes(), &err));
  CHECK(std::fabs(c.Seconds() - 10.0 / 16000) < 1e-9);
}

static void TestTranscriptAndBookBytes() {
  TranscriptNative t;
  TranscriptSegmentNative s;
  s.start = 1.0;
  s.end = 2.5;
  s.text = "こんにちは";
  s.normalized = "今日は";
  s.has_normalized = true;
  s.speaker_live = "spk_1";
  s.chars = {{U'こ', 1.1}, {U'ん', 1.2}};
  s.backchannel = true;
  t.AddFinal(s);
  t.SetRelabel({{1.0, 2.5, "spk_1", "spk_2"}});
  TranscriptSegmentNative hidden;
  hidden.start = 2.6;
  hidden.end = 3.0;
  hidden.text = "えー";
  hidden.normalized = "";
  hidden.has_normalized = true;
  hidden.speaker_live = "spk_1";
  t.AddFinal(hidden);

  std::string json, srt, vtt, txt;
  CHECK(t.Export("json", &json));
  CHECK(json.find("\"text\":\"こんにちは\"") != std::string::npos);
  CHECK(json.find("\"normalized\":\"今日は\"") != std::string::npos);
  CHECK(json.find("\"normalized\":\"\",") != std::string::npos);
  const std::string expected_json =
      "{\"version\":1,\"speakers\":[\"spk_2\",\"spk_1\"],\"segments\":[\n"
      "{\"start\":1.000,\"end\":2.500,\"speaker\":\"spk_2\",\"speaker_live\":\"spk_1\","
      "\"text\":\"こんにちは\",\"normalized\":\"今日は\",\"overlapped\":false,"
      "\"backchannel\":true,\"chars\":[{\"c\":\"こ\",\"t\":1.100},{\"c\":\"ん\",\"t\":1.200}]},\n"
      "{\"start\":2.600,\"end\":3.000,\"speaker\":\"spk_1\",\"speaker_live\":\"spk_1\","
      "\"text\":\"えー\",\"normalized\":\"\",\"overlapped\":false,"
      "\"backchannel\":false,\"chars\":[]}\n]}\n";
  CHECK(json == expected_json);
  CHECK(t.Export("srt", &srt));
  CHECK(srt == "1\n00:00:01,000 --> 00:00:02,500\n[spk_2] 今日は\n\n");
  CHECK(t.Export("vtt", &vtt));
  CHECK(vtt == "WEBVTT\n\n00:00:01.000 --> 00:00:02.500\n<v spk_2>今日は\n\n");
  CHECK(t.Export("txt", &txt));
  CHECK(txt == "[00:00:01] spk_2: 今日は\n");

  { /* the user's edit stays when the 正文 of the text before it comes late; cues stay one line */
    TranscriptNative e;
    TranscriptSegmentNative one;
    one.start = 0.0;
    one.end = 1.0;
    one.text = "あーるあんどでぃー";
    e.AddFinal(one);
    CHECK(e.EditText(0.0, 1.0, "R&D <甲>\n\n乙", nullptr));
    CHECK(e.SetNormalized(0.0, 1.0, "アールアンドディー。"));
    std::string out;
    CHECK(e.Export("srt", &out) && out == "1\n00:00:00,000 --> 00:00:01,000\nR&D <甲> 乙\n\n");
    CHECK(e.Export("vtt", &out) && out == "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nR&amp;D &lt;甲&gt; 乙\n\n");
  }

  const std::string bytes = t.SaveBytes();
  TranscriptNative u;
  std::string err;
  CHECK(u.LoadBytes(bytes, &err));
  std::string a, b;
  CHECK(t.Export("json", &a) && u.Export("json", &b) && a == b);
  CHECK(u.SaveBytes() == bytes);
  CHECK(!u.LoadBytes(bytes + "x", &err) && u.size() == 2);

  /* Locate serialized fields by parsing the schema, not by hard-coded offsets.
   * This keeps corruption tests stable when fixture strings or segment counts change. */
  auto transcript_offsets = [](const std::string& blob, size_t* char_time, size_t* relabel_t0,
                               size_t* relabel_t1) {
    ByteReader r(blob);
    if (r.U32() != 1) return false;
    const uint64_t count = r.Count(49);
    for (uint64_t i = 0; i < count && r.ok(); ++i) {
      r.F64(); r.F64();
      r.Str(); r.Str(); r.Str();
      r.U8();
      const uint64_t chars = r.Count(16);
      for (uint64_t j = 0; j < chars && r.ok(); ++j) {
        r.Str();
        const size_t at = r.pos();
        r.F64();
        if (i == 0 && j == 0 && char_time) *char_time = at;
      }
    }
    const uint64_t relabels = r.Count(32);
    for (uint64_t i = 0; i < relabels && r.ok(); ++i) {
      const size_t t0 = r.pos(); r.F64();
      const size_t t1 = r.pos(); r.F64();
      if (i == 0) {
        if (relabel_t0) *relabel_t0 = t0;
        if (relabel_t1) *relabel_t1 = t1;
      }
      r.Str(); r.Str();
    }
    return r.done();
  };
  size_t char_time_offset = 0, relabel_t0_offset = 0, relabel_t1_offset = 0;
  CHECK(transcript_offsets(bytes, &char_time_offset, &relabel_t0_offset, &relabel_t1_offset));
  auto overwrite_f64 = [](std::string* blob, size_t at, double value) {
    uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    for (size_t i = 0; i < 8; ++i)
      (*blob)[at + i] = static_cast<char>((bits >> (8 * i)) & 0xffu);
  };

  /* Serialized times are untrusted: reject NaN, infinities and reversed ranges
   * without replacing the already loaded transcript. */
  std::string bad_time = bytes;
  const char qnan[8] = {0, 0, 0, 0, 0, 0, static_cast<char>(0xf8), static_cast<char>(0x7f)};
  bad_time.replace(12, 8, qnan, sizeof(qnan)); /* first segment start */
  CHECK(!u.LoadBytes(bad_time, &err) && u.size() == 2);
  bad_time = bytes;
  const char before_start[8] = {0, 0, 0, 0, 0, 0, static_cast<char>(0xe0), static_cast<char>(0x3f)};
  bad_time.replace(20, 8, before_start, sizeof(before_start)); /* first segment end = 0.5 */
  CHECK(!u.LoadBytes(bad_time, &err) && u.size() == 2);
  bad_time = bytes;
  bad_time[81] = static_cast<char>(static_cast<unsigned char>(bad_time[81]) | 0x80u);
  CHECK(!u.LoadBytes(bad_time, &err) && u.SaveBytes() == bytes); /* unknown segment flag */

  bad_time = bytes;
  overwrite_f64(&bad_time, char_time_offset, std::numeric_limits<double>::quiet_NaN());
  CHECK(!u.LoadBytes(bad_time, &err) && u.SaveBytes() == bytes); /* non-finite character time */

  bad_time = bytes;
  overwrite_f64(&bad_time, char_time_offset, std::numeric_limits<double>::infinity());
  CHECK(!u.LoadBytes(bad_time, &err) && u.SaveBytes() == bytes); /* infinite character time */

  bad_time = bytes;
  overwrite_f64(&bad_time, relabel_t0_offset, std::numeric_limits<double>::quiet_NaN());
  CHECK(!u.LoadBytes(bad_time, &err) && u.SaveBytes() == bytes); /* non-finite relabel start */

  bad_time = bytes;
  overwrite_f64(&bad_time, relabel_t1_offset, -1.0);
  CHECK(!u.LoadBytes(bad_time, &err) && u.SaveBytes() == bytes); /* negative relabel end */

  bad_time = bytes;
  overwrite_f64(&bad_time, relabel_t1_offset, 0.5);
  CHECK(!u.LoadBytes(bad_time, &err) && u.SaveBytes() == bytes); /* reversed relabel range */

  SpeakerBook book;
  book.Merge("spk_3", "spk_1");
  book.SetName("spk_1", "山田");
  book.Pin(SpeakerBook::PieceKey(1.0, 2.0), "spk_1", SpeakerBook::Source::kUser);
  SpeakerBook back;
  CHECK(back.LoadBytes(book.SaveBytes()));
  CHECK(back.Resolve("spk_3") == "spk_1" && back.Name("spk_1") == "山田");
  CHECK(back.Pinned(SpeakerBook::PieceKey(1.0, 2.0), SpeakerBook::Source::kUser) != nullptr);
  CHECK(!back.LoadBytes("xx") && back.Name("spk_1") == "山田");
}

static void TestEmbedCache() {
  EmbedCache c;
  std::vector<float> out;
  CHECK(!c.Find({0, 10}, &out));
  c.Put({0, 10}, {1.f, 2.f}, 2);
  c.Put({5, 10}, {3.f}, 2);
  c.Put({9, 10}, {4.f}, 2); /* cap 2: oldest key (0) evicted */
  CHECK(!c.Find({0, 10}, &out));
  CHECK(c.Find({9, 10}, &out) && out.size() == 1 && out[0] == 4.f);
  c.Prune(15); /* drops windows ending at or before 15: {5,10} */
  CHECK(!c.Find({5, 10}, &out));
  CHECK(c.Calls() == 4 && c.Hits() == 1);
  c.Clear();
  CHECK(c.Size() == 0);
  /* two input channels at the same position: each its own voice */
  const auto at = [](int32_t ch, int64_t s) { return EmbedCache::At(ch, s); };
  CHECK(at(-1, 7) == 7 && at(0, 7) == 7 && at(1, 7) != 7);
  c.Put({at(0, 100), 10}, {1.f}, 8);
  c.Put({at(1, 100), 10}, {2.f}, 8);
  CHECK(c.Find({at(0, 100), 10}, &out) && out[0] == 1.f);
  CHECK(c.Find({at(1, 100), 10}, &out) && out[0] == 2.f);
  c.Prune(at(1, 200)); /* channel 1 labelled up to 200: channel 0's windows stay */
  CHECK(c.Find({at(0, 100), 10}, &out) && !c.Find({at(1, 100), 10}, &out));
  c.Put({at(1, 50), 10}, {3.f}, 8);
  c.Put({at(1, 300), 10}, {4.f}, 2); /* full: the oldest position goes, whichever channel */
  CHECK(c.Find({at(0, 100), 10}, &out) && !c.Find({at(1, 50), 10}, &out));
}

static FinalJob Job(int id) {
  FinalJob j;
  j.audio = std::make_shared<const std::vector<float>>(static_cast<size_t>(100 + id), 0.f);
  j.audio_t0 = id;
  return j;
}

static void TestQueueOrderAndPredecode() {
  FinalizeQueue q;
  std::mutex mu;
  std::vector<int> order;
  std::atomic<int> decoded{0};
  q.Configure(
      3, 4,
      [&](PreDecode& p) {
        /* later jobs finish decoding first: the worker must still emit in order */
        std::this_thread::sleep_for(std::chrono::milliseconds(30 - static_cast<int>(p.audio->size() - 100) * 3));
        p.whole.text = std::to_string(p.audio->size());
        ++decoded;
      },
      [&](FinalJob& j) {
        CHECK(j.pre != nullptr);
        if (j.pre) CHECK(j.pre->Wait().text == std::to_string(j.audio->size()));
        std::lock_guard<std::mutex> lk(mu);
        order.push_back(static_cast<int>(j.audio_t0));
      });
  for (int i = 0; i < 8; ++i) q.Submit(Job(i), true); /* > max_pending: back-pressure */
  q.WaitIdle();
  CHECK(order.size() == 8);
  for (size_t i = 0; i < order.size(); ++i) CHECK(order[i] == static_cast<int>(i));
  CHECK(decoded == 8);
  CHECK(q.PendingSamples() == 0);
  std::string err;
  CHECK(!q.Failed(&err));
}

static void TestQueueStickyError() {
  FinalizeQueue q;
  std::atomic<int> processed{0};
  q.Configure(
      0, 32, nullptr,
      [&](FinalJob& j) {
        ++processed;
        if (j.audio_t0 == 1) throw std::runtime_error("boom");
      });
  for (int i = 0; i < 3; ++i) q.Submit(Job(i), true); /* no pool: predecode ignored */
  q.WaitIdle();
  std::string err;
  CHECK(processed == 3); /* later jobs still run */
  CHECK(q.Failed(&err) && err == "async finalization: boom");
  q.ClearError();
  CHECK(!q.Failed(&err));
}

static void TestQueueDecodeErrorReachesWorker() {
  FinalizeQueue q;
  std::string seen;
  q.Configure(
      1, 32, [](PreDecode&) { throw std::runtime_error("decode failed"); },
      [&](FinalJob& j) { j.pre->Wait(); });
  q.Submit(Job(0), true);
  q.WaitIdle();
  CHECK(q.Failed(&seen) && seen == "async finalization: decode failed");
}

/* allocation failure injection: the n-th allocation on the arming thread throws */
static thread_local int g_fail_alloc_in = 0;
void* operator new(std::size_t n) {
  if (g_fail_alloc_in > 0 && --g_fail_alloc_in == 0) throw std::bad_alloc();
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
/* the nothrow form too: under ASan the default one is ASan's own, which does not
 * pair with the free() below (std::stable_sort's buffer uses it) */
void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
  if (g_fail_alloc_in > 0 && --g_fail_alloc_in == 0) return nullptr;
  return std::malloc(n ? n : 1);
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

static void TestQueueSubmitAllocationFailure() {
  /* an allocation failing anywhere in Submit leaves the queue consistent:
   * nothing half-queued, the counters back, WaitIdle returns */
  FinalizeQueue q;
  std::atomic<int> done{0};
  q.Configure(1, 4, [](PreDecode& p) { p.whole.text = "x"; },
              [&](FinalJob& j) {
                if (j.pre) j.pre->Wait();
                ++done;
              });
  q.Submit(Job(0), true); /* threads started: the armed allocations are Submit's own */
  q.WaitIdle();
  int threw = 0, ok = 1;
  for (int k = 1; k <= 12; ++k) {
    FinalJob j = Job(k);
    g_fail_alloc_in = k;
    try {
      q.Submit(std::move(j), true);
      ++ok;
    } catch (const std::bad_alloc&) {
      ++threw;
    }
    g_fail_alloc_in = 0;
  }
  q.WaitIdle();
  CHECK(threw > 0);
  CHECK(done == ok);
  CHECK(q.PendingSamples() == 0);
  q.Submit(Job(99), true);
  q.WaitIdle();
  CHECK(done == ok + 1);
  std::string err;
  CHECK(!q.Failed(&err));
}

static void TestQueueStartAllocationFailure() {
  /* an allocation failing while the first Submit starts the threads: the
   * Submit throws or runs with fewer pool threads; either way later jobs run */
  for (int k = 1; k <= 10; ++k) {
    FinalizeQueue q;
    std::atomic<int> done{0};
    q.Configure(3, 4, [](PreDecode& p) { p.whole.text = "x"; },
                [&](FinalJob& j) {
                  if (j.pre) j.pre->Wait();
                  ++done;
                });
    int ok = 0;
    FinalJob first = Job(1);
    g_fail_alloc_in = k;
    try {
      q.Submit(std::move(first), true);
      ++ok;
    } catch (const std::bad_alloc&) {
    }
    g_fail_alloc_in = 0;
    q.Submit(Job(2), true);
    q.WaitIdle();
    CHECK(done == ok + 1);
    CHECK(q.PendingSamples() == 0);
  }
}

/* a settings target in memory that fails the step it is told to */
struct FakeSettings final : SettingsTarget {
  std::string dict = "[d0]", hot = "h0", homo = "m0", spk = "[s0]", vp = "v0", opt = "o0";
  std::string fail; /* the step that fails: dict hot homo spk vp opt, or "read_vp" / "restore" */
  bool ProbeDictionary(const std::string&, std::string*) const override { return true; }
  bool TextStagesOn() const override { return true; }
  bool ProbeVoiceprints(const std::string&, std::string*) const override { return true; }
  std::string Dictionary() const override { return dict; }
  std::string Hotwords() const override { return hot; }
  std::string Homophone() const override { return homo; }
  std::string Speakers() const override { return spk; }
  bool Voiceprints(std::string* b, std::string* err) const override {
    if (fail == "read_vp") {
      *err = "unreadable";
      return false;
    }
    *b = vp;
    return true;
  }
  bool Set(std::string* field, const std::string& v, const char* step) {
    if (fail == step || (fail == "restore" && v.find('1') == std::string::npos && std::string(step) == "hot")) return false;
    *field = v;
    if (fail == "restore" && std::string(step) == "opt") return false; /* opt fails, then restoring hot fails */
    return true;
  }
  bool SetDictionary(const std::string& v, std::string*) override { return Set(&dict, v, "dict"); }
  bool SetHotwords(const std::string& v, std::string*) override { return Set(&hot, v, "hot"); }
  bool SetHomophone(const std::string& v, std::string*) override { return Set(&homo, v, "homo"); }
  bool SetSpeakers(const std::string& v, std::string*) override { return Set(&spk, v, "spk"); }
  bool SetVoiceprints(const std::string& v, std::string*) override { return Set(&vp, v, "vp"); }
  bool SetOptions(const std::string& v, std::string*) override { return Set(&opt, v, "opt"); }
};

static void TestStreamLinearResamplerLong() {
  /* a minute at the enroll range's ends, random blocks (some just over the
   * reader's 8192): bit-identical to the whole resample, little held */
  uint32_t seed = 12345;
  auto rnd = [&]() { return seed = seed * 1664525u + 1013904223u; };
  for (int32_t sr : {8000, 44100, 192000}) {
    const int64_t n = static_cast<int64_t>(sr) * 60 + 7;
    std::vector<float> x(static_cast<size_t>(n));
    for (auto& v : x) v = static_cast<float>(static_cast<int32_t>(rnd() >> 8) - (1 << 23)) / (1 << 23);
    StreamLinearResampler rs(sr, 16000);
    std::vector<float> got;
    size_t most = 0;
    for (int64_t i = 0; i < n;) {
      const int64_t k = std::min<int64_t>(n - i, rnd() % 3 == 0 ? 8191 + static_cast<int64_t>(rnd() % 3) : 1 + rnd() % 9000);
      rs.Push(x.data() + i, k, &got);
      most = std::max(most, rs.held());
      i += k;
    }
    rs.Finish(&got, 0);
    const std::vector<float> want = ResampleLinear(x.data(), n, sr, 16000);
    CHECK(got == want);
    CHECK(most <= 9000 + 16); /* a block and a sample or two, never the input */
  }
}

static void TestQueueStopSubmitRace() {
  /* Stop (from two threads) while others Submit: no hang, every accepted job
   * processed once; a Submit during a Stop throws and the next one restarts */
  FinalizeQueue q;
  std::atomic<int> done{0};
  auto configure = [&]() {
    q.Configure(2, 4, [](PreDecode& p) { p.whole.text = "x"; },
                [&](FinalJob& j) {
                  if (j.pre) j.pre->Wait();
                  ++done;
                });
  };
  configure();
  std::atomic<bool> stop{false};
  std::atomic<int> accepted{0};
  std::vector<std::thread> subs;
  for (int t = 0; t < 3; ++t)
    subs.emplace_back([&, t]() {
      for (int i = 0; !stop; ++i) {
        try {
          q.Submit(Job(t * 1000 + i % 50), true);
          ++accepted;
        } catch (const std::runtime_error&) { /* stopping: retried */
        }
      }
    });
  std::thread other([&]() {
    for (int r = 0; r < 20; ++r) q.Stop();
  });
  for (int r = 0; r < 20; ++r) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    q.Stop();
  }
  other.join();
  stop = true;
  for (auto& t : subs) t.join();
  configure();
  q.Submit(Job(1), true);
  ++accepted;
  q.WaitIdle();
  CHECK(done == accepted);
  CHECK(q.PendingSamples() == 0);
}

static void TestSettingsImportAllOrNothing() {
  const std::vector<ArchiveEntry> pack = {{"dictionary.json", "[d1]"}, {"hotwords.txt", "h1"},
                                          {"homophone_evidence.tsv", "m1"}, {"speakers.json", "[1]"},
                                          {"voiceprints.oed", "v1"}, {"options.json", "{}"}};
  std::string warn, err;
  {
    FakeSettings t;
    CHECK(ApplySettingsTo(&t, pack, kSettingsAll, true, &warn, &err));
    CHECK(t.dict == "[d1]" && t.hot == "h1" && t.homo == "m1" && t.spk == "[1]" && t.vp == "v1" && t.opt == "{}");
  }
  /* any step failing leaves every component as it was (options last: the voiceprints are put back too) */
  for (const char* step : {"dict", "hot", "homo", "spk", "vp", "opt", "read_vp"}) {
    FakeSettings t;
    t.fail = step;
    CHECK(!ApplySettingsTo(&t, pack, kSettingsAll, true, &warn, &err));
    CHECK(t.dict == "[d0]" && t.hot == "h0" && t.homo == "m0" && t.spk == "[s0]" && t.vp == "v0" && t.opt == "o0");
    CHECK(err.find("could not put back") == std::string::npos);
  }
  /* a component that cannot be put back is named, not hidden */
  FakeSettings t;
  t.fail = "restore";
  CHECK(!ApplySettingsTo(&t, pack, kSettingsAll, true, &warn, &err));
  CHECK(err.find("could not put back: hotwords") != std::string::npos);
  CHECK(t.vp == "v0" && t.dict == "[d0]");
}

static void TestStreamLinearResampler() {
  /* the same samples as resampling the whole input (ResampleLinear), fed in odd blocks */
  auto whole = [](const std::vector<float>& x, int32_t sr, int32_t dr) {
    const int64_t n = static_cast<int64_t>(x.size());
    const int64_t m = std::max<int64_t>(1, static_cast<int64_t>(std::llround(static_cast<double>(n) * dr / sr)));
    std::vector<float> out(static_cast<size_t>(m));
    const double step = static_cast<double>(sr) / dr;
    for (int64_t i = 0; i < m; ++i) {
      const double p = static_cast<double>(i) * step;
      const int64_t a = std::min<int64_t>(static_cast<int64_t>(p), n - 1), b = std::min<int64_t>(a + 1, n - 1);
      const double t = p - static_cast<double>(a);
      out[static_cast<size_t>(i)] = static_cast<float>(x[static_cast<size_t>(a)] * (1.0 - t) + x[static_cast<size_t>(b)] * t);
    }
    return out;
  };
  for (int32_t sr : {8000, 11025, 16000, 22050, 44100, 48000, 96000, 128000, 192000}) {
    for (int64_t n : {1, 2, 3, 9, 10, 1000, 12345}) {
      std::vector<float> x(static_cast<size_t>(n));
      for (int64_t i = 0; i < n; ++i) x[static_cast<size_t>(i)] = std::sin(0.01f * static_cast<float>(i * i % 997));
      StreamLinearResampler rs(sr, 16000);
      std::vector<float> got;
      for (int64_t i = 0, k = 1; i < n; i += k, k = k % 7 + 3) rs.Push(x.data() + i, std::min(k, n - i), &got);
      rs.Finish(&got, 0);
      const std::vector<float> want = whole(x, sr, 16000);
      CHECK(sr == 16000 ? got == x : got == want);
    }
  }
}

static std::vector<float> Tone(int frames_loud, int frames_quiet, int frames_loud2, int frame) {
  std::vector<float> a;
  auto add = [&](int frames, float amp) {
    for (int i = 0; i < frames * frame; ++i) a.push_back(amp * std::sin(0.3f * static_cast<float>(i)));
  };
  add(frames_loud, 0.5f);
  add(frames_quiet, 0.001f);
  add(frames_loud2, 0.5f);
  return a;
}

static void TestQuietFrame() {
  const int frame = 320;
  const auto a = Tone(20, 10, 20, frame);
  const QuietFrame q = FindQuietFrame(a, frame, 35.0, 0.5);
  CHECK(q.frame >= 20 && q.frame < 30); /* inside the pause */
  CHECK(q.quiet);
  const auto flat = Tone(40, 0, 0, frame); /* no pause (absolute depth only) */
  CHECK(!FindQuietFrame(flat, frame, 35.0, 0.0).quiet);
  CHECK(FindQuietFrame(Tone(5, 0, 0, frame), frame, 35.0, 0.5).frame == -1); /* < 8 frames */
}

static void TestLowestEnergyFrame() {
  const int frame = 320;
  const int32_t k = LowestEnergyFrame(Tone(3, 2, 3, frame), frame);
  CHECK(k == 3 || k == 4);
  CHECK(LowestEnergyFrame(std::vector<float>(100, 0.f), frame) == -1);
}

static void TestSentenceGap() {
  const std::u32string ch = U"これはテストですそして";
  std::vector<float> ts;
  for (size_t i = 0; i < ch.size(); ++i) ts.push_back(0.1f * static_cast<float>(i) + (i >= 8 ? 1.0f : 0.f));
  SentenceGapParams p;
  p.gap_sec = 0.4;
  p.min_logodds = 1.0;
  p.min_evidence = 1;
  /* "ですそ": the gap after char 7 (す) is 1.1 s */
  auto end_prob = [](const std::u32string& t, int32_t* ev) {
    *ev = 10;
    return t.size() == 8 ? 0.95 : 0.1;
  };
  int64_t lo = 0, hi = 0;
  CHECK(FindSentenceGap(ch, ts, 1000, 0, 1000000, 16000.0, p, end_prob, &lo, &hi));
  CHECK(lo == 1000 + static_cast<int64_t>((static_cast<double>(ts[7]) + 0.10) * 16000.0));
  CHECK(hi == 1000 + static_cast<int64_t>(static_cast<double>(ts[8]) * 16000.0));
  /* the gap must end before the limit */
  CHECK(!FindSentenceGap(ch, ts, 1000, 0, hi - 1, 16000.0, p, end_prob, &lo, &hi));
}

static void TestCorrectionHelpers() {
  CHECK(CharEditDistance("見混み", "見込み") == 1);
  std::vector<AsrToken> toks = {{"見", 0.0, true, -0.1}, {"混", 0.1, true, -2.0}, {"み", 0.2, true, -1.5},
                                {"で", 0.3, true, -0.1}};
  CHECK(MarkLowConfidence(toks, -1.0) == "見【混み】で");
  CHECK(MarkLowConfidence(toks, -5.0).empty());

  /* token chars and their log-probs (whitespace dropped) */
  std::vector<double> lp;
  std::vector<AsrToken> t2 = {{"見", 0.0, true, -0.1}, {" 混み", 0.1, true, -0.7}, {"で", 0.3, true, -0.01}};
  CHECK(TokenChars(t2, &lp) == U"見混みで");
  CHECK(lp.size() == 4 && lp[1] == -0.7 && lp[2] == -0.7);
  /* flags: ASR alone (<= -0.5), or LM surprisal with a slightly unsure ASR */
  const std::vector<double> sur = {1.0, 2.0, 2.0, 12.0};
  auto spans = FlagSpans(lp, sur, -0.5, 10.5, -0.05, 4);
  CHECK(spans.size() == 1 && spans[0].first == 1 && spans[0].second == 3);
  spans = FlagSpans(lp, sur, -0.5, 10.5, -0.005, 4);
  CHECK(spans.size() == 1 && spans[0].first == 1 && spans[0].second == 4);
  CHECK(FlagSpans({-1, -1, -1, -1, -1, -1}, {}, -0.5, 10.5, -0.05, 4).size() == 2);  /* max length 4 */
  /* re-decoded variants must change only flagged spans (±1) */
  const std::vector<CharSpan> sp = {{9, 11}};
  CHECK(ChangesInside(U"来週は回復に向かう見混みです", U"来週は回復に向かう見込みです", sp, 1));
  CHECK(!ChangesInside(U"来週は回復に向かう見混みです", U"再来週は回復に向かう見込みです", sp, 1));
  CHECK(ChangesInside(U"あいう", U"あいう", {}, 1));
  CHECK(MarkSpans(U"来週は見混みです", {{3, 5}}) == "来週は【見混】みです");
  /* acoustic side of the decision */
  const std::vector<double> a_lp = {-0.01, -0.9, -0.8, -0.01};
  CHECK(AcousticallyBetter(U"見混みで", a_lp, U"見込みで", {-0.01, -0.2, -0.8, -0.01}, -0.5));
  CHECK(!AcousticallyBetter(U"見混みで", a_lp, U"見込みで", {-0.01, -0.95, -0.8, -0.01}, -0.5));
  CHECK(!AcousticallyBetter(U"見混みで", a_lp, U"見込みで", {-0.01, -0.6, -0.8, -0.01}, -0.5)); /* still doubtful */
  CHECK(AcousticallyBetter(U"えっ私", {-0.9, -0.7, -0.01}, U"私", {-0.01}, -0.5));   /* doubted chars deleted */
  CHECK(!AcousticallyBetter(U"話で私", {-0.1, -0.2, -0.01}, U"私", {-0.01}, -0.5));   /* sure chars kept */
  /* session terms: spans and the term-swap gate */
  const auto ts = TermSpans(U"今日はキャッシュバックの話");
  CHECK(ts.size() == 2 && ts[0] == CharSpan(0, 2) && ts[1] == CharSpan(3, 11)); /* 話 alone is not a term */
  bool swaps = false;
  CHECK(ChangesAllowed(U"ほんとにいやだ", U"本当にいやだ", {}, {U"本当"}, 1, &swaps) && swaps);
  CHECK(!ChangesAllowed(U"ほんとにいやだ", U"本当にいやだ", {}, {U"今日"}, 1, &swaps));      /* not a session term */
  CHECK(!ChangesAllowed(U"よしまた来週も会おう", U"よし", {}, {U"来週"}, 1, &swaps));      /* deletion of a tail */
  CHECK(ChangesAllowed(U"見混みでほんと", U"見込みで本当", {{0, 2}}, {U"本当"}, 1, &swaps) && !swaps);
  CHECK(!ChangesAllowed(U"今日は", U"本日は", {}, {U"本日"}, 1, &swaps));                 /* kanji replaced: not a swap */
  CHECK(!AcousticallyBetter(U"じろじろ", {-0.9, -0.9, -0.9, -0.9}, U"ジロジロ", {0, 0, 0, 0}, -0.5)); /* script only */
  CHECK(CorrectionOptionsJson({{"a\"b", 0.25}, {"c", 0.75}}) ==
        "[{\"text\":\"a\\\"b\",\"prob\":0.2500},{\"text\":\"c\",\"prob\":0.7500}]");
}

/* a scorer that likes kanji: every applicable edit "wins" */
class KanjiLover : public TextScorer {
 public:
  bool Loaded() const override { return true; }
  double LogLikAfter(const std::string&, const std::string& text) override {
    double n = 0;
    for (char32_t c : Utf8ToU32(text)) n += (c >= 0x4e00 && c <= 0x9fef) ? 5.0 : 0.0;
    return n;
  }
};

static void TestSeibunkaWordBounds() {
  /* the platform's temp folder (/tmp does not exist on Windows) */
  const std::filesystem::path dir = std::filesystem::temp_directory_path();
  const std::string table = (dir / "sea_unit_kana_kanji.tsv").string(), keep = (dir / "sea_unit_keep.tsv").string();
  {
    std::ofstream t(table, std::ios::binary);
    t << u8"ざんしん\t斬新:4000\n" << u8"がい\t外:3000\n" << u8"やりがい\tやり甲斐:5000\n"
      << u8"ください\t下さい:3000\n" << u8"つき\t月:3000\n" << u8"つきあう\t付き合う:4000\n";
    std::ofstream k(keep, std::ios::binary);
    k << u8"ください\t下さい\n";
  }
  KanaKanjiDict d;
  CHECK(d.Load(table));
  CHECK(!d.Find(U"ください").empty());
  const size_t before = d.size();
  CHECK(d.LoadKeep(keep) == 1);
  CHECK(d.Find(U"ください").empty() && d.size() == before - 1); /* kept in kana */
  std::u32string rd;
  CHECK(d.ReadingOf(U"斬新", &rd) && rd == U"ざんしん" && !d.ReadingOf(U"新", &rd));
  CHECK(d.Find(U"ざんしん").size() == 1 && d.Find(U"ざんしん")[0].surface == U"斬新" && d.Find(U"ざん").empty());
  CHECK(d.IsWord(U"やりがい") && !d.IsWord(U"がい")); /* 3+ kana words only */
  Seibunka sb;
  SeibunkaParams sp;
  sp.word_bounds = true;
  sb.Init(sp, &d);
  KanjiLover lm;
  const SeibunkaOutput o = sb.Normalize(u8"こんなざんしんなやりがいをください。", &lm);
  CHECK(o.text == u8"こんな斬新なやりがいをください。"); /* not やり外 (inside a word) */
  const SeibunkaOutput o2 = sb.Normalize(u8"あの人とつきあうのは無理。", &lm);
  /* つきあう is a word (付き合う has kana inside: not a candidate), so つき is not 月 */
  CHECK(o2.text == u8"あの人とつきあうのは無理。");
  std::remove(table.c_str());
  std::remove(keep.c_str());
}

static void TestSeibunkaRules() {
  /* fillers: interjection-only sentences go, demonstratives stay */
  CHECK(RemoveFillers(u8"まあ。あの森に行った。") == u8"あの森に行った。");
  CHECK(RemoveFillers(u8"えっ、本当？") == u8"本当？");
  CHECK(RemoveFillers(u8"そうですね。えーと。") == u8"そうですね。");
  CHECK(RemoveFillers(u8"合計になります。まあ。次です。") == u8"合計になります。次です。");
  CHECK(RemoveFillers(u8"本当ですか？えー、はい。") == u8"本当ですか？はい。");
  CHECK(RemoveFillers(u8"会議を、えーと。") == u8"会議を。");
  CHECK(RemoveFillers(u8"えーと会議は3時から。") == u8"会議は3時から。");
  CHECK(RemoveFillers(u8"お茶を飲む。") == u8"お茶を飲む。");      /* お + word: not a filler */
  CHECK(RemoveFillers(u8"おっと、危ない。") == u8"危ない。");
  CHECK(RemoveFillers(u8"うん、今月10日。") == u8"うん、今月10日。");   /* an answer: meaning, kept */
  CHECK(RemoveFillers(u8"さあ、わからない。") == u8"さあ、わからない。");
  CHECK(RemoveFillers(u8"今日はいい天気。") == u8"今日はいい天気。");
  /* clause level: a filler / exclamation / laughter clause anywhere goes */
  CHECK(RemoveFillers(u8"会議は、えー、3時から。") == u8"会議は、3時から。");
  CHECK(RemoveFillers(u8"そうですね、えー。") == u8"そうですね。");
  CHECK(RemoveFillers(u8"ハハハ、それはいい。") == u8"それはいい。");
  CHECK(RemoveFillers(u8"フフッ。") == u8"");
  CHECK(RemoveFillers(u8"あー、うーん、まあそうですね。") == u8"まあそうですね。");
  CHECK(RemoveFillers(u8"よっしゃ。勝った。") == u8"勝った。");
  CHECK(RemoveFillers(u8"おい、何だ。") == u8"おい、何だ。");            /* a call: meaning, kept */
  CHECK(KeepKana(U"こと") && KeepKana(U"する") && !KeepKana(U"かいぎ"));
  /* table lines: kanji + okurigana that ends the reading, near the best cost */
  auto e = KanaKanjiDict::ParseLine(U"さんぽ", "散歩:4074,散ぽ:9754");
  CHECK(e.size() == 1 && e[0].surface == U"散歩");                      /* 散ぽ: 5680 rarer */
  e = KanaKanjiDict::ParseLine(U"たのしい", "楽しい:3000,愉しい:5000,楽い:6000,たの死い:3100");
  CHECK(e.size() == 2 && e[0].surface == U"楽しい" && e[1].surface == U"愉しい"); /* 楽い: rarer; たの死い: not kanji-first */
  e = KanaKanjiDict::ParseLine(U"いく", "行く:119,行:200");
  CHECK(e.size() == 2);
  e = KanaKanjiDict::ParseLine(U"かう", "買う:3000,買え:3100");
  CHECK(e.size() == 1 && e[0].surface == U"買う");                       /* okurigana え does not end かう */
  e = KanaKanjiDict::ParseLine(U"ひきょう", "卑怯:4784,秘境:5479");
  CHECK(e.size() == 2 && e[0].surface == U"卑怯");                      /* most common first */
  /* the JSON of edits */
  SeibunkaOutput o;
  o.applied.push_back({u8"ざんしん", u8"斬新", 20.5});
  o.suggestions.push_back({u8"ひきょう", u8"秘境", 3.0});
  CHECK(SeibunkaEditsJson(o) == u8"{\"applied\":[{\"from\":\"ざんしん\",\"to\":\"斬新\",\"gain\":20.500}],"
                                u8"\"suggestions\":[{\"from\":\"ひきょう\",\"to\":\"秘境\",\"gain\":3.000}]}");
}

static void TestTermGraph() {
  TermGraph g(4, 3);
  g.AddFinal({"会議室", "予算"});
  g.AddFinal({"予算", "資料"});
  g.AddFinal({"予算", "会議室", "誤認識"});
  /* recurring terms only; the hub of the graph first */
  const std::vector<std::string> top = g.Top(10, 2);
  CHECK(top.size() == 2 && top[0] == "予算" && top[1] == "会議室");
  CHECK(g.Top(1, 1).size() == 1);
  /* bounded: the rarest, oldest node goes */
  g.AddFinal({"新語"});
  g.AddFinal({"別語"});
  CHECK(g.size() == 4);
  CHECK(g.Top(10, 2).size() == 2);
  g.Clear();
  CHECK(g.size() == 0 && g.Top(10, 1).empty());
}


static void TestTranscriptFinalRecordIsolation() {
  TranscriptNative t;
  TranscriptSegmentNative a;
  a.start = 0.0; a.end = 1.0; a.text = "raw0"; a.speaker_live = "spk_0";
  TranscriptSegmentNative b;
  b.start = 2.0; b.end = 3.0; b.text = "raw1"; b.speaker_live = "spk_1";
  t.AddFinal(a);
  t.AddFinal(b);

  CHECK(t.SetNormalized(0.0, 1.0, "normalized0"));
  CHECK(t.ReplaceText(0.0, 1.0, "raw0", "corrected0"));
  CHECK(!t.ReplaceText(0.0, 1.0, "stale-original", "must-not-apply"));
  std::string before;
  CHECK(t.EditText(2.0, 3.0, "edited1", &before) && before == "raw1");
  CHECK(!t.SetNormalized(8.0, 9.0, "orphan"));

  /* two channels' finals of the same times: the text goes to its own */
  TranscriptNative two;
  a.channel = 0;
  two.AddFinal(a);
  a.channel = 1; a.text = "other";
  two.AddFinal(a);
  CHECK(two.SetNormalized(0.0, 1.0, "first.", 0));
  CHECK(two.SetNormalized(0.0, 1.0, "second.", 1));
  CHECK(!two.SetNormalized(0.0, 1.0, "none", 2));
  CHECK(!two.ReplaceText(0.0, 1.0, "raw0", "x", 1));
  std::string both;
  CHECK(two.Export("json", &both));
  CHECK(both.find("first.") != std::string::npos && both.find("second.") != std::string::npos);
  CHECK(!t.EditText(8.0, 9.0, "orphan", nullptr));

  TranscriptSegmentNative c;
  c.start = 4.0; c.end = 5.0; c.text = "later"; c.speaker_live = "spk_2";
  t.AddFinal(c);
  t.SetRelabel({{0.0, 1.0, "spk_0", "spk_A"}});

  CHECK(t.size() == 3);
  CHECK(t.SpeakerOf(a) == "spk_A" && a.speaker_live == "spk_0");
  std::string json;
  CHECK(t.Export("json", &json));
  CHECK(json.find("\"text\":\"corrected0\"") != std::string::npos);
  CHECK(json.find("\"normalized\":\"normalized0\"") != std::string::npos);
  CHECK(json.find("\"text\":\"edited1\",\"normalized\":\"edited1\"") != std::string::npos);
  CHECK(json.find("\"text\":\"later\"") != std::string::npos);
  CHECK(json.find("\"speaker_live\":\"spk_0\"") != std::string::npos);
}

static void TestConditioningSplit() {
  /* quiet harmonic bursts: the gain engages */
  std::vector<float> x(16000 * 20);
  for (size_t i = 0; i < x.size(); ++i) {
    const double t = static_cast<double>(i) / 16000.0;
    const bool on = std::fmod(t, 1.5) < 1.0;
    x[i] = on ? static_cast<float>(0.006 * (std::sin(2 * 3.14159265 * 150 * t) + 0.5 * std::sin(2 * 3.14159265 * 300 * t)))
              : 0.f;
  }
  AudioConditioningParams p;
  AudioConditioner whole, split, nogain;
  whole.Init(p);
  split.Init(p);
  AudioConditioningParams q = p;
  q.gain = false;
  nogain.Init(q);
  std::vector<float> a = x, asr(x.size()), vad(x.size()), b = x;
  whole.Process(a.data(), a.size());
  nogain.Process(b.data(), b.size());
  for (size_t i = 0; i < x.size(); i += 777)
    split.ProcessSplit(x.data() + i, asr.data() + i, vad.data() + i, std::min<size_t>(777, x.size() - i));
  CHECK(whole.Stats().gain_db > 5.0);                 /* the gain engaged */
  CHECK(split.Stats().gain_db == whole.Stats().gain_db);
  double dv = 0, da = 0;
  for (size_t i = 0; i < x.size(); ++i) {
    dv = std::max(dv, static_cast<double>(std::fabs(vad[i] - a[i])));
    da = std::max(da, static_cast<double>(std::fabs(asr[i] - b[i])));
  }
  CHECK(dv < 1e-7);  /* VAD feed = the conditioned signal */
  CHECK(da < 1e-7);  /* ASR feed = high-pass only */
}

static void TestTermsFromEdit() {
  using V = std::vector<std::string>;
  CHECK(TermsFromEdit("屋根からの落雪に注意", "屋根からの落石に注意") == V{"落石"});
  CHECK(TermsFromEdit("やんばるくいなとの出会い", "ヤンバルクイナとの出会い") == V{"ヤンバルクイナ"});
  CHECK(TermsFromEdit("ほんとにそうですね", "本当にそうですね") == V{"本当"});
  CHECK(TermsFromEdit("そうですね。", "そうですよね、") == V{});        /* kana / punctuation only */
  CHECK(TermsFromEdit("会議で話した", "会議で話した") == V{});            /* nothing changed */
  CHECK(TermsFromEdit("くばねてすを使う", "Kubernetesを使う") == V{"Kubernetes"});
  CHECK(TermsFromEdit("田中さんと鈴木さん", "田仲さんと鈴樹さん") == (V{"田仲", "鈴樹"}));
  CHECK(TermsFromEdit("あ", "字") == V{});                               /* one character: no term */
}

/* Homophone choices (docs/HOMOPHONE.md), without an n-gram: options are
 * equally likely, so the mechanics show — pending points, the user's pick,
 * positions after a replacement, evidence deciding the rest. */
static void TestHomophoneSession() {
  using namespace sherpa_embed_asr;
  HomophoneSession h;
  HomophoneParams hp;
  h.Init(nullptr, hp);
  auto final_of = [](const std::string& text, size_t at, size_t len, const std::string& cur) {
    SeibunkaOutput s;
    s.text = text;
    s.choices.push_back({at, len, "げんか", cur, {"原価", "喧嘩"}});
    return s;
  };
  SeibunkaOutput two = final_of("げんかとげんかの話", 0, 3, "げんか");
  two.choices.push_back({4, 3, "げんか", "げんか", {"原価", "喧嘩"}});
  CHECK(h.AddFinal(1, two) == "げんかとげんかの話");
  CHECK(h.AddFinal(2, final_of("またげんかした", 2, 3, "げんか")) == "またげんかした");
  CHECK(h.Pending().size() == 3);
  CHECK(h.Marked(2) == "また[げんか/原価/喧嘩/other]した");
  /* one kana-vs-one-spelling point is not a homophone: never pending */
  SeibunkaOutput style;
  style.text = "おいしくできた";
  style.choices.push_back({0, 4, "おいしく", "おいしく", {"美味しく"}});
  h.AddFinal(3, style);
  CHECK(h.Pending().size() == 3);
  std::string err;
  /* the pick: its final changes, the later point of the same final moves with it */
  auto ups = h.Choose(h.Pending()[0].id, "喧嘩", &err);
  CHECK(!ups.empty() && ups[0].by_user && ups[0].final_id == 1);
  /* without an n-gram one pick (3 nats: 20 : 1 : 1 → 0.91) already decides the rest */
  CHECK(h.Text(1) == "喧嘩と喧嘩の話");
  CHECK(h.Text(2) == "また喧嘩した");
  CHECK(h.Pending().empty());
  CHECK(ups.size() == 2 && !ups[1].by_user && ups[1].before == "またげんかした");
  CHECK(h.Choose(999, "喧嘩", &err).empty() && !err.empty());
  CHECK(h.AddFinal(4, final_of("げんかはやめよう", 0, 3, "げんか")) == "喧嘩はやめよう"); /* later finals start from the evidence */
  h.Clear();
  CHECK(h.AddFinal(5, final_of("げんかはやめよう", 0, 3, "げんか")) == "げんかはやめよう");
  /* a waiting point is estimated again when evidence arrives from elsewhere (a loaded file) */
  h.AddFinal(6, final_of("またげんかした", 2, 3, "げんか"));
  CHECK(h.Pending().size() == 2);
  CHECK(h.AddEvidence("げんか\t喧嘩\t3\n") == 1);
  h.AddFinal(7, final_of("げんかの話", 0, 3, "げんか"));
  CHECK(h.Text(5) == "喧嘩はやめよう" && h.Text(6) == "また喧嘩した" && h.Text(7) == "喧嘩の話");
  CHECK(h.Pending().empty());
  /* a final that waits for a pick does not keep every later one in memory */
  h.Clear();
  h.AddFinal(0, final_of("げんかの話", 0, 3, "げんか"));
  SeibunkaOutput plain;
  plain.text = "はい";
  for (int64_t i = 1; i <= 4200; ++i) h.AddFinal(i, plain);
  CHECK(h.Text(0) == "げんかの話" && h.Text(1).empty() && h.Text(4200) == "はい" && h.Pending().size() == 1);
  /* a term with a line break is still one hotword line */
  CHECK(TermDictionaryNative::HotwordLine(U"会議\n室", 2.0, 4.0, {U'会', U'議', U'室'}) == "会議 室 :2");
}

/* Symbols kept around the punctuation model; wrong commas out (docs/POSTPROCESS.md). */
static float HotwordScoreForOrder(bool high_prefix_first) {
  HotwordGraph graph;
  if (high_prefix_first) {
    graph.Add({1, 6}, 5.f);       // A X: raises A's shared prefix score first
    graph.Add({2, 4}, 5.f);       // B D: failure transition after A B
    graph.Add({1, 2, 3}, 3.f);    // A B C
  } else {
    graph.Add({1, 2, 3}, 3.f);
    graph.Add({2, 4}, 5.f);
    graph.Add({1, 6}, 5.f);       // raises A after A B C already exists
  }
  graph.Finish();
  const int32_t sequence[] = {1, 2, 4};  // A B then failure-link to B D
  const HotwordState* state = graph.Root();
  float total = 0.f;
  for (int32_t token : sequence) total += graph.Step(&state, token);
  return total;
}

static void TestHotwordGraphSharedPrefixOrder() {
  const float early = HotwordScoreForOrder(false);
  const float late = HotwordScoreForOrder(true);
  CHECK(std::fabs(early - 10.f) < 1e-5f);
  CHECK(std::fabs(late - 10.f) < 1e-5f);
  CHECK(std::fabs(early - late) < 1e-5f);
}

static void TestPunctTidy() {
  using namespace sherpa_embed_asr;
  /* caption brackets go with their times; ⁉ is kept as ？ */
  PunctInput in = PreparePunctInput("［射抜け］", {0.f, 0.1f, 0.2f, 0.3f, 0.4f});
  CHECK(in.text == "射抜け" && in.times.size() == 3 && in.times[0] == 0.1f);
  in = PreparePunctInput("ですか⁉すごい", {0, 1, 2, 3, 4, 5, 6});
  CHECK(in.text == "ですかすごい" && in.times.size() == 6 && in.kept.size() == 1);
  CHECK(RestoreKeptMarks("ですか、すごい。", in.kept) == "ですか？すごい。");
  /* a decimal point and a middle dot come back; the model's mark there gives way */
  in = PreparePunctInput("一．五センチ", {});
  CHECK(RestoreKeptMarks("一、五センチ", in.kept) == "一．五センチ");
  in = PreparePunctInput("約3.5倍", {});
  CHECK(ConvertNumerals(RestoreKeptMarks("約35倍。", in.kept)) == "約3.5倍。");
  in = PreparePunctInput("東京・府中市", {});
  CHECK(RestoreKeptMarks("東京府中市。", in.kept) == "東京・府中市。");
  CHECK(ConvertNumerals("厚さ一．五cm") == "厚さ1.5cm");
  CHECK(ConvertNumerals("三十分後に十分注意") == "30分後に十分注意"); /* 十分 the idiom only on its own */
  CHECK(ConvertNumerals("二日酔いの第一四半期") == "二日酔いの第一四半期");
  /* rules without the n-gram */
  CHECK(TidyMarks("合体が始まり、ます。", nullptr, -6) == "合体が始まります。");
  CHECK(TidyMarks("似たような、訪問があった", nullptr, -6) == "似たような訪問があった");
  CHECK(TidyMarks("瞬間、異臭がして", nullptr, -6) == "瞬間、異臭がして");
  CHECK(TidyMarks("伝説は知っていましたが。", nullptr, -6) == "伝説は知っていましたが、");
  CHECK(TidyMarks("本当に嫌だ。", nullptr, -6) == "本当に嫌だ。");
  CHECK(TidyMarks("私たちは同僚、なんだろ", nullptr, -6) == "私たちは同僚なんだろ");
}

/* Learned hotwords (docs/SPEAKER_HOTWORD_PLAN.md §5): the word the edit
 * introduced, grown to the dictionary word, with what the recognizer wrote. */
static void TestLearnTerms() {
  using namespace sherpa_embed_asr;
  const std::string path = (std::filesystem::temp_directory_path() / "sea_kk_test.tsv").string();
  {
    std::ofstream f(path);
    f << "すばらしい\t素晴らしい:3000\n" << "らくせき\t落石:5000\n";
  }
  KanaKanjiDict dict;
  CHECK(dict.Load(path));
  TermLearnerParams tp;
  auto t = LearnTermsFromEdit("すばらしい作品だ", "素晴らしい作品だ", &dict, nullptr, tp);
  CHECK(t.size() == 1 && t[0].term == "素晴らしい" && t[0].completed && t[0].heard == "すばらしい");
  CHECK(t[0].score == tp.score_max); /* no n-gram: the cap */
  t = LearnTermsFromEdit("屋根からの落雪に注意", "屋根からの落石に注意", &dict, nullptr, tp);
  CHECK(t.size() == 1 && t[0].term == "落石" && !t[0].completed && t[0].heard == "落雪");
  t = LearnTermsFromEdit("すばらしい作品だ", "素晴らしい作品だ", nullptr, nullptr, tp); /* no table: the run */
  CHECK(t.size() == 1 && t[0].term == "素晴");
  CHECK(LearnTermsFromEdit("そうですね。", "そうですよね、", &dict, nullptr, tp).empty());
  std::filesystem::remove(path);
}

/* The canceller keeps the time axis: with nothing to learn (no channel ever
 * carries a speaker above its floor) the output is the input, sample for
 * sample, also across odd push sizes and the flush. */
/* A microphone nobody uses (only its own noise): the canceller must not learn
 * from it. It turned the noise over a weak sound of the other channel into a
 * gain, and the next loud voice came out of the unused channel. */
static void TestCrosstalkUnusedMicrophone() {
  using sherpa_embed_asr::CrosstalkCanceller;
  CrosstalkCanceller x;
  x.Init(2);
  const int n = 16000 * 12;
  std::vector<float> a(static_cast<size_t>(n)), b(static_cast<size_t>(n));
  uint32_t r = 5;
  auto noise = [&] {
    r = r * 1664525u + 1013904223u;
    return static_cast<float>(r >> 8) / 16777216.f - 0.5f;
  };
  for (int i = 0; i < n; ++i) { /* 0.6 s of voice, 0.4 s of pause; every other one 30 dB weaker */
    const int part = i % 16000, turn = i / 16000;
    const double env = part < 9600 ? std::sin(3.14159265358979 * part / 9600) * (turn % 2 ? 0.3 : 0.01) : 0.0;
    double s = 0.0;
    for (int h = 1; h <= 10; ++h) s += std::sin(2 * 3.14159265358979 * (110 + 15 * turn) * h * i / 16000.0) / h;
    a[static_cast<size_t>(i)] = static_cast<float>(env * s) + 3e-4f * noise();
    b[static_cast<size_t>(i)] = 3e-4f * noise();
  }
  std::vector<std::vector<float>> out(2);
  const float* in[2] = {a.data(), b.data()};
  x.Push(in, n, &out);
  x.Flush(&out);
  double before = 0.0, worst = 0.0;
  for (const float v : b) before += static_cast<double>(v) * v / n;
  for (size_t i = 0; i + 1600 <= out[1].size(); i += 1600) {
    double e = 0.0;
    for (size_t k = i; k < i + 1600; ++k) e += static_cast<double>(out[1][k]) * out[1][k] / 1600;
    worst = std::max(worst, e);
  }
  if (worst > 2 * before) std::fprintf(stderr, "unused microphone: %.1f dB louder\n", 10 * std::log10(worst / before));
  CHECK(worst <= 2 * before);
}

/* Two headsets with no cross-talk, the voices overlapping at the turns: the
 * filter learns a little of the other voice there, and while its own speaker
 * was silent the channel gave the other's words out of nothing. */
static void TestCrosstalkSilentAfterOverlap() {
  using sherpa_embed_asr::CrosstalkCanceller;
  CrosstalkCanceller x;
  x.Init(2);
  const int turn = 16000 * 3, over = 6400, turns = 8, n = turn * turns + over;
  std::vector<std::vector<float>> in(2, std::vector<float>(static_cast<size_t>(n), 0.f)), out(2);
  uint32_t r = 7;
  for (int t = 0; t < turns; ++t) {
    double low = 0.0;
    for (int i = 0; i < turn + over; ++i) { /* syllables of coloured noise over a voice's harmonics */
      r = r * 1664525u + 1013904223u;
      low = 0.8 * low + 0.2 * (static_cast<double>(r >> 8) / 16777216.0 - 0.5);
      double s = low;
      for (int h = 1; h <= 8; ++h) s += 0.2 * std::sin(2 * 3.14159265358979 * (110 + 70 * (t % 2) + t) * h * i / 16000.0) / h;
      const double env = std::fabs(std::sin(3.14159265358979 * i / 3700.0)) * std::min(1.0, std::min(i, turn + over - i) / 800.0);
      in[static_cast<size_t>(t % 2)][static_cast<size_t>(t * turn + i)] += static_cast<float>(0.3 * env * s);
    }
  }
  const float* p[2] = {in[0].data(), in[1].data()};
  x.Push(p, n, &out);
  x.Flush(&out);
  double worst = 0.0, voice = 0.0;
  for (int t = 1; t < turns; ++t) { /* the other's turn, 0.6 s after this channel's voice ended */
    const auto& silent = out[static_cast<size_t>((t + 1) % 2)];
    const auto& talks = in[static_cast<size_t>(t % 2)];
    double e = 0.0, v = 0.0;
    for (int i = t * turn + over + 9600; i < (t + 1) * turn - 1600; ++i) {
      e += static_cast<double>(silent[static_cast<size_t>(i)]) * silent[static_cast<size_t>(i)];
      v += static_cast<double>(talks[static_cast<size_t>(i)]) * talks[static_cast<size_t>(i)];
    }
    worst = std::max(worst, e / v);
    voice += v;
  }
  if (worst > 1e-6) std::fprintf(stderr, "silent channel: the other's voice at %.1f dB\n", 10 * std::log10(worst));
  CHECK(voice > 0.0);
  CHECK(worst <= 1e-6);
}

static void TestInputResampler() {
  using sherpa_embed_asr::InputResampler;
  for (const int32_t rate : {48000, 44100, 96000, 22050, 8000, 11025, 47999, 768000, 1000}) {
    const auto f = InputResampler::Design(rate);
    CHECK(f->rows.size() * sizeof(float) < (rate > 192000 ? 1u << 23 : 1u << 20)); /* no table of megabytes */
    const double nyq = std::min(rate, 16000) / 2.0, tone = nyq * 0.4;
    const int n = rate + rate / 7 + 13;
    std::vector<float> x(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) x[static_cast<size_t>(i)] = 0.5f * static_cast<float>(std::sin(2 * 3.14159265358979 * tone * i / rate));
    auto run = [&](int step, bool portable) {
      InputResampler r(f);
      r.SetPortable(portable);
      std::vector<float> y;
      for (int i = 0; i < n; i += step) r.Push(x.data() + i, std::min(step, n - i), &y);
      r.Flush(&y);
      return y;
    };
    const auto y = run(rate / 10, false);
    /* every push size and either loop: the same bits; the length is the input's */
    CHECK(y == run(rate / 10, true));
    CHECK(y == run(37, false));
    CHECK(y == run(n, false));
    CHECK(static_cast<int64_t>(y.size()) == (static_cast<int64_t>(n) * 16000 + rate - 1) / rate);
    /* no delay, no change of level: output i is the tone at i / 16000 s */
    double worst = 0.0;
    const size_t edge = static_cast<size_t>(20.0 * 16000 / std::min(rate, 16000));
    for (size_t i = edge; i + edge < y.size(); ++i)
      worst = std::max(worst, std::fabs(y[i] - 0.5 * std::sin(2 * 3.14159265358979 * tone * static_cast<double>(i) / 16000)));
    if (worst > 1e-3) std::fprintf(stderr, "resampler %d Hz: off by %g\n", rate, worst);
    CHECK(worst <= 1e-3);
  }
  /* what 16 kHz cannot hold does not come back as another tone */
  for (const double tone : {9000.0, 12000.0, 15900.0, 20000.0}) {
    InputResampler r(InputResampler::Design(48000));
    std::vector<float> x(48000), y;
    for (size_t i = 0; i < x.size(); ++i) x[i] = 0.5f * static_cast<float>(std::sin(2 * 3.14159265358979 * tone * static_cast<double>(i) / 48000));
    r.Push(x.data(), static_cast<int32_t>(x.size()), &y);
    double worst = 0.0;
    for (size_t i = 100; i < y.size(); ++i) worst = std::max(worst, std::fabs(static_cast<double>(y[i])));
    const double most = tone < 10000 ? 1.5e-3 : 0.5e-3; /* -50 dB next to the edge, -60 dB beyond */
    if (worst > most) std::fprintf(stderr, "resampler alias of %g Hz: %g\n", tone, worst);
    CHECK(worst <= most);
  }
}

/* input_mode=mix: a channel in opposite phase is turned over; two voices or
 * two microphones apart are not, and then the sum is the plain mean. */
static void TestMixPolarity() {
  using sherpa_embed_asr::MixPolarity;
  const int n = 16000 * 3;
  uint32_t r = 7;
  auto noise = [&] {
    r = r * 1664525u + 1013904223u;
    return static_cast<float>(r >> 8) / 16777216.f - 0.5f;
  };
  std::vector<float> v(static_cast<size_t>(n)), w(static_cast<size_t>(n));
  float a = 0.f, b = 0.f;
  for (int i = 0; i < n; ++i) { /* a voiced-like signal: 125 Hz with harmonics and breath */
    double s = 0.0;
    for (int h = 1; h <= 12; ++h) s += std::sin(2 * 3.14159265358979 * 125 * h * i / 16000.0 + h) / h;
    a = 0.7f * a + 0.3f * noise();
    b = 0.7f * b + 0.3f * noise();
    v[static_cast<size_t>(i)] = 0.08f * static_cast<float>(s) + 0.1f * a;
    w[static_cast<size_t>(i)] = 0.3f * b;
  }
  auto run = [&](const std::vector<float>& x, const std::vector<float>& y, int step, int32_t* turned) {
    MixPolarity m;
    std::vector<float> out(static_cast<size_t>(n), 0.f);
    for (int i = 0; i < n; i += step) {
      const float* in[2] = {x.data() + i, y.data() + i};
      m.Add(in, 2, std::min(step, n - i), 0.5f, out.data() + i);
    }
    *turned = m.Inverted();
    return out;
  };
  std::vector<float> neg(v), late(v), half(v);
  for (auto& s : neg) s = -s;
  for (int i = n - 1; i >= 0; --i) late[static_cast<size_t>(i)] = i >= 64 ? v[static_cast<size_t>(i - 64)] : 0.f; /* 4 ms: half a period */
  for (int i = n / 2; i < n; ++i) half[static_cast<size_t>(i)] = -half[static_cast<size_t>(i)];
  int32_t turned = 0;
  const auto fixed = run(v, neg, 1600, &turned);
  CHECK(turned == 1);
  CHECK(fixed == run(v, neg, 37, &turned));
  for (int i = 8000; i < n; ++i) CHECK(std::fabs(fixed[static_cast<size_t>(i)] - v[static_cast<size_t>(i)]) < 1e-6f);
  for (const auto* other : {&w, &late, &v}) {
    const auto out = run(v, *other, 1600, &turned);
    CHECK(turned == 0);
    bool plain = true;
    for (int i = 0; i < n; ++i) {
      float want = 0.f;
      want += v[static_cast<size_t>(i)] * 0.5f;
      want += (*other)[static_cast<size_t>(i)] * 0.5f;
      plain = plain && out[static_cast<size_t>(i)] == want;
    }
    CHECK(plain);
  }
  std::vector<float> back(neg); /* the wiring changes back: found again */
  for (int i = n / 2; i < n; ++i) back[static_cast<size_t>(i)] = v[static_cast<size_t>(i)];
  run(v, back, 1600, &turned);
  CHECK(turned == 0);
  run(v, half, 1600, &turned);
  CHECK(turned == 1);
}

static void TestCrosstalkAlignment() {
  using sherpa_embed_asr::CrosstalkCanceller;
  CrosstalkCanceller x;
  x.Init(2);
  const int n = 16000 + 77;
  std::vector<float> a(n), b(n);
  uint32_t r = 1;
  for (int i = 0; i < n; ++i) {
    r = r * 1664525u + 1013904223u;
    /* two steady noises of the same level: never "own voice" (nothing
     * stands above its noise floor), so the filters stay zero and the output
     * must be the input, sample for sample */
    a[i] = (static_cast<float>(r >> 8) / 16777216.f - 0.5f) * 1e-3f;
    r = r * 1664525u + 1013904223u;
    b[i] = (static_cast<float>(r >> 8) / 16777216.f - 0.5f) * 1e-3f;
  }
  std::vector<std::vector<float>> out(2);
  for (int i = 0; i < n;) {
    const int m = std::min(n - i, 333);
    const float* in[2] = {a.data() + i, b.data() + i};
    x.Push(in, m, &out);
    i += m;
  }
  x.Flush(&out);
  CHECK(out[0].size() == a.size() && out[1].size() == b.size());
  double err = 0.0;
  for (int i = 0; i < n; ++i) err = std::max(err, static_cast<double>(std::fabs(out[0][i] - a[i]) + std::fabs(out[1][i] - b[i])));
  CHECK(err < 1e-6);
}

static void TestSecureStore() {
  namespace fs = std::filesystem;
  using namespace sherpa_embed_asr;
  if (!SecureStoreAvailable()) {
    std::fprintf(stderr, "secure store: no crypto backend, skipped\n");
    return;
  }
  /* Relative ASCII path: SaveSecureStore takes UTF-8, while path::string()
   * on Windows is the ANSI code page. A temp dir under a non-ASCII user
   * profile (管理者) is not valid UTF-8, so the store path was not found. */
  const fs::path dir = fs::path("sea_secure_unit_" + std::to_string(std::rand()));
  fs::create_directories(dir);
  const std::string path = (dir / "voiceprints.oed").string();
  oed::Store st("campplus", "campplus");
  std::vector<double> emb(192, 0.0);
  emb[3] = 1.0;
  st.AddUserSample("yamada", emb, 5.0, "enroll", 1.0, "enroll", "山田", "");
  SecureStoreOptions opt;
  std::string err;
  if (!SaveSecureStore(path, opt, st, &err)) {
    /* the reason (with the Windows / CNG error code) is the diagnosis; the
     * checks below would only repeat the failure */
    std::fprintf(stderr, "%s:%d: SaveSecureStore failed: %s (store %s)\n", __FILE__, __LINE__, err.c_str(),
                 path.c_str());
    ++g_fail;
    std::error_code ec;
    fs::remove_all(dir, ec);
    return;
  }
  const std::string disk = Slurp(path);
  CHECK(disk.compare(0, 8, "SEAVPE01") == 0);
  CHECK(disk.find("yamada") == std::string::npos && disk.find("山田") == std::string::npos);
  CHECK(IsEncryptedStoreFile(path));
#ifndef _WIN32
  CHECK((fs::status(path).permissions() & (fs::perms::group_all | fs::perms::others_all)) == fs::perms::none);
  CHECK((fs::status(path + ".key").permissions() & (fs::perms::group_all | fs::perms::others_all)) == fs::perms::none);
#endif
  oed::Store back;
  CHECK(LoadSecureStore(path, opt, &back, &err) == StoreLoad::kLoaded);
  if (!err.empty()) std::fprintf(stderr, "secure store load: %s\n", err.c_str());
  CHECK(back.Profiles().size() == 1 && back.Profiles()[0].name == "山田");
  /* a fresh key and nonce per save: same content, different bytes */
  CHECK(SaveSecureStore(path, opt, st, &err));
  CHECK(Slurp(path) != disk);
  /* tampering with any byte (header or body) is detected */
  for (size_t at : {size_t(9), disk.size() / 2, disk.size() - 1}) {
    std::string bad = Slurp(path);
    bad[at] = static_cast<char>(bad[at] ^ 0x01);
    std::ofstream(path, std::ios::binary | std::ios::trunc) << bad;
    oed::Store x;
    CHECK(LoadSecureStore(path, opt, &x, &err) == StoreLoad::kFailed);
    CHECK(x.Profiles().empty());
  }
  CHECK(SaveSecureStore(path, opt, st, &err));
#ifndef _WIN32
  /* another key cannot open it; a key readable by others is refused */
  SecureStoreOptions other;
  other.key_file = (dir / "other.key").string();
  {
    oed::Store tmp("campplus", "campplus");
    CHECK(SaveSecureStore((dir / "x.oed").string(), other, tmp, &err)); /* creates other.key */
  }
  oed::Store y;
  CHECK(LoadSecureStore(path, other, &y, &err) == StoreLoad::kFailed);
  fs::permissions(path + ".key", fs::perms::others_read, fs::perm_options::add);
  CHECK(LoadSecureStore(path, opt, &y, &err) == StoreLoad::kFailed);
  CHECK(err.find("readable by others") != std::string::npos);
  fs::permissions(path + ".key", fs::perms::others_read, fs::perm_options::remove);
#endif
  /* an older plaintext OEDSTOR2 is read as such (the engine re-saves it encrypted) */
  CHECK(st.Save(path, &err));
  oed::Store plain;
  CHECK(LoadSecureStore(path, opt, &plain, &err) == StoreLoad::kLoadedPlain);
  CHECK(plain.Profiles().size() == 1);
  CHECK(LoadSecureStore((dir / "none.oed").string(), opt, &plain, &err) == StoreLoad::kMissing);
  fs::remove_all(dir);
}

#ifndef _WIN32
/* the first seals on a machine, several at once (two programs, two threads):
 * they share one key, none fails, and no half-written key is ever read */
static void TestDeviceKeyFirstUseConcurrent() {
  namespace fs = std::filesystem;
  using namespace sherpa_embed_asr;
  if (!SealAvailable()) return;
  const fs::path dir = "sea_key_unit";
  std::error_code ec;
  fs::remove_all(dir, ec);
  const char magic[8] = {'U', 'N', 'I', 'T', 'K', 'E', 'Y', '1'};
  int failed = 0;
  for (int round = 0; round < 40; ++round) {
    SealKey key;
    key.key_file = (dir / std::to_string(round) / "device.key").string();
    std::atomic<int> ready{0}, bad{0};
    std::vector<std::thread> ts;
    for (int k = 0; k < 6; ++k)
      ts.emplace_back([&] {
        std::string sealed, plain, err;
        ready.fetch_add(1);
        while (ready.load() < 6) std::this_thread::yield();
        if (!SealBytes(magic, "text", key, &sealed, &err) || !OpenBytes(magic, sealed, key, &plain, &err) ||
            plain != "text")
          bad.fetch_add(1);
      });
    for (auto& t : ts) t.join();
    failed += bad.load();
  }
  CHECK(failed == 0);
  fs::remove_all(dir, ec);
}
#endif

static void TestStoreSampleIdsAfterLoad() {
  /* a sample added after a load never takes a loaded sample's id: removing
   * one sample (unlabel, asr_voiceprint_db_remove_sample) removes only it */
  oed::Store st("campplus", "campplus");
  std::vector<double> emb(8, 0.0);
  emb[1] = 1.0;
  const std::string a = st.AddUserSample("p", emb, 3.0, "enroll", 1.0, "default", "P", "");
  const std::string b = st.AddUserSample("p", emb, 3.0, "enroll", 1.0, "default", "P", "");
  oed::Store back;
  std::string err;
  CHECK(back.LoadBytes(st.SaveBytes(), &err));
  const std::string c = back.AddUserSample("p", emb, 3.0, "user", 1.0, "s", "P", "");
  CHECK(c != a && c != b);
  back.RemoveSample("p", c);
  CHECK(back.Find("p") && back.Find("p")->samples.size() == 2);
}

static void TestAuxIva() {
  /* two sources, two microphones: s1 arrives 2 samples later at mic 2, s2 2
   * samples earlier (about 4 cm). After adaptation each output carries one
   * source well above the other; silence stays finite; output length = input. */
  using sherpa_embed_asr::OnlineAuxIva;
  const int n = 16000 * 30;
  std::vector<float> s1(n), s2(n), m0(n), m1(n);
  uint32_t r = 7;
  auto noise = [&r]() { r = r * 1664525u + 1013904223u; return static_cast<float>(r >> 8) / 16777216.f - 0.5f; };
  /* speech-like: noise with a slow on/off envelope, the two not in step */
  for (int i = 0; i < n; ++i) {
    const float e1 = std::sin(i * 3.1416f / 8000.f) > -0.2f ? 1.f : 0.05f;
    const float e2 = std::sin(i * 3.1416f / 11000.f + 1.f) > -0.2f ? 1.f : 0.05f;
    s1[i] = noise() * 0.1f * e1;
    s2[i] = noise() * 0.1f * e2;
  }
  for (int i = 0; i < n; ++i) {
    m0[i] = s1[i] + s2[i];
    m1[i] = (i >= 2 ? s1[i - 2] : 0.f) * 0.9f + (i + 2 < n ? s2[i + 2] : 0.f) * 1.1f;
  }
  OnlineAuxIva iva;
  iva.Init();
  std::vector<std::vector<float>> out(2);
  for (int i = 0; i < n; i += 1000) {
    const float* p[2] = {m0.data() + i, m1.data() + i};
    iva.Push(p, std::min(1000, n - i), &out);
  }
  iva.Flush(&out);
  CHECK(static_cast<int>(out[0].size()) == n && static_cast<int>(out[1].size()) == n);
  /* the last 10 s: the share of each source in each output (least squares on s1, s2) */
  double best = -1e9;
  for (int k = 0; k < 2; ++k) {
    double a11 = 0, a12 = 0, a22 = 0, b1 = 0, b2 = 0;
    for (int i = n - 160000; i < n; ++i) {
      a11 += double(s1[i]) * s1[i]; a12 += double(s1[i]) * s2[i]; a22 += double(s2[i]) * s2[i];
      b1 += double(s1[i]) * out[k][i]; b2 += double(s2[i]) * out[k][i];
    }
    const double det = a11 * a22 - a12 * a12;
    const double g1 = (b1 * a22 - b2 * a12) / det, g2 = (b2 * a11 - b1 * a12) / det;
    best = std::max(best, 20.0 * std::log10(std::fabs(g1) / (std::fabs(g2) + 1e-12)));
    best = std::max(best, 20.0 * std::log10(std::fabs(g2) / (std::fabs(g1) + 1e-12)));
  }
  CHECK(best > 10.0); /* the mixture itself: 0 dB */
  for (const auto& o : out)
    for (float v : o) CHECK(std::isfinite(v));
  /* silence then signal: still finite */
  OnlineAuxIva q;
  q.Init();
  std::vector<float> z(16000 * 5, 0.f);
  std::vector<std::vector<float>> o2(2);
  const float* pz[2] = {z.data(), z.data()};
  q.Push(pz, static_cast<int>(z.size()), &o2);
  const float* pm[2] = {m0.data(), m1.data()};
  q.Push(pm, 16000, &o2);
  for (const auto& o : o2)
    for (float v : o) CHECK(std::isfinite(v));
}

static void TestRealFft() {
  /* against a direct DFT, and forward -> inverse gives n x */
  for (size_t n : {size_t(8), size_t(512), size_t(2048)}) {
    std::vector<float> x(n), back(n);
    uint32_t r = 11;
    for (auto& v : x) { r = r * 1664525u + 1013904223u; v = static_cast<float>(r >> 8) / 16777216.f - 0.5f; }
    sherpa_embed_asr::RealFft f(n);
    std::vector<std::complex<float>> X(n / 2 + 1);
    f.Forward(x.data(), X.data());
    double err = 0.0, ref = 0.0;
    for (size_t k = 0; k <= n / 2; ++k) {
      std::complex<double> d = 0.0;
      for (size_t t = 0; t < n; ++t) d += double(x[t]) * std::polar(1.0, -2.0 * 3.14159265358979323846 * double(k * t) / double(n));
      err = std::max(err, std::abs(d - std::complex<double>(X[k])));
      ref = std::max(ref, std::abs(d));
    }
    CHECK(err < 1e-4 * ref);
    f.Inverse(X.data(), back.data());
    double e2 = 0.0;
    for (size_t t = 0; t < n; ++t) e2 = std::max(e2, std::fabs(back[t] / double(n) - x[t]));
    CHECK(e2 < 1e-5);
  }
}

static void TestTextFormat() {
  using namespace sherpa_embed_asr;
  /* locale-free numbers both ways (a host LC_NUMERIC with ',' must not leak) */
  CHECK(FormatFixed(0.25, 3) == "0.250");
  CHECK(FormatFixed(-1.0 / 3.0, 2) == "-0.33");
  CHECK(FormatGeneral(4.0, 3) == "4" && FormatGeneral(0.3, 9) == "0.3");
  CHECK(FormatFixed(std::nan(""), 3) == "null" && FormatGeneral(INFINITY, 6) == "null");
  double v = 0.0;
  CHECK(ParseWholeDouble(" 0.3 ", &v) && v == 0.3);
  CHECK(ParseWholeDouble("+2", &v) && v == 2.0);
  CHECK(!ParseWholeDouble("0.3x", &v) && !ParseWholeDouble("", &v) && !ParseWholeDouble("nan", &v));
  CHECK(ParseLeadingDouble("1.5\tx") == 1.5 && ParseLeadingDouble("abc", -1.0) == -1.0);
  /* one JSON string escaper */
  CHECK(JsonQuote("a\"b\\c\n\x01") == "\"a\\\"b\\\\c\\n\\u0001\"");
  CHECK(JsonEscape(u8"会議") == u8"会議");
}

static void TestFindTransducer() {
  using namespace sherpa_embed_asr;
  namespace fs = std::filesystem;
  /* Relative ASCII path. temp_directory_path() sits under the user profile;
   * on a cp932 Windows account (管理者) path::string() / ofstream cannot
   * encode that folder and throw. Same reason as TestSecureStore. */
  const fs::path d = "sea_find_transducer";
  std::error_code ec;
  fs::remove_all(d, ec);
  fs::create_directories(d);
  for (const char* f : {"encoder-x.onnx", "encoder-x.int8.onnx", "decoder-x.onnx", "joiner-x.int8.onnx", "tokens.txt"})
    std::ofstream(d / f) << "x";
  const std::string dir = d.u8string();
  /* named files missing: the folder's own (int8 first) */
  TransducerFiles want;
  want.encoder = SchemaDefault("encoder");
  TransducerFiles f = FindTransducer(dir, want);
  CHECK(f.Missing().empty());
  CHECK(fs::path(f.encoder).filename() == "encoder-x.int8.onnx");
  CHECK(fs::path(f.decoder).filename() == "decoder-x.onnx");
  /* a named file that exists wins */
  want.encoder = "encoder-x.onnx";
  CHECK(fs::path(FindTransducer(dir, want).encoder).filename() == "encoder-x.onnx");
  /* ".q8." is 8-bit too: not the FP32 file beside it */
  fs::remove(d / "encoder-x.int8.onnx", ec);
  std::ofstream(d / "encoder-x.q8.onnx") << "x";
  CHECK(fs::path(FindTransducer(dir).encoder).filename() == "encoder-x.q8.onnx");
  fs::remove(d / "joiner-x.int8.onnx", ec);
  CHECK(FindTransducer(dir).Missing() == "joiner");
  fs::remove_all(d, ec);
}

/* A persistent replace failure must preserve the destination and clean
 * the private temporary file instead of falling back to a non-atomic write. */
static void TestAtomicWritePreservesDestinationOnReplaceFailure() {
  namespace fs = std::filesystem;
  const fs::path dir = "atomic-write-blocked-unit-test";
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir / "store.bin");
  std::string err;
  CHECK(!WritePrivateFileAtomic((dir / "store.bin").string(), "replacement", &err));
  CHECK(!err.empty());
  CHECK(fs::is_directory(dir / "store.bin"));
  size_t entries = 0;
  for (const auto& entry : fs::directory_iterator(dir)) {
    (void)entry;
    ++entries;
  }
  CHECK(entries == 1);  // only the original destination directory remains
  fs::remove_all(dir, ec);
}

/* two writers of one file: each atomic write lands whole (one of the two
 * contents), and no temporary file is left behind */
static void TestAtomicWriteConcurrent() {
  const std::filesystem::path dir = "atomic-write-unit-test";
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  const std::string path = (dir / "store.bin").string();
  const std::string a(200000, 'a'), b(300000, 'b');
  std::atomic<int> failures{0};
  std::mutex errors_mutex;
  std::vector<std::string> errors;
  auto writer = [&](const std::string* data) {
    for (int i = 0; i < 50; ++i) {
      std::string err;
      if (!WritePrivateFileAtomic(path, *data, &err)) {
        failures.fetch_add(1);
        std::lock_guard<std::mutex> lock(errors_mutex);
        if (errors.size() < 8) errors.push_back(err);
      }
    }
  };
  std::thread t1(writer, &a), t2(writer, &b);
  t1.join();
  t2.join();
  if (failures.load() != 0) {
    for (const auto& err : errors) std::fprintf(stderr, "atomic write diagnostic: %s\n", err.c_str());
  }
  CHECK(failures.load() == 0);
  const std::string got = Slurp(path);
  CHECK(got == a || got == b);
  int files = 0;
  for (const auto& e : std::filesystem::directory_iterator(dir)) {
    (void)e;
    ++files;
  }
  CHECK(files == 1);
  std::filesystem::remove_all(dir, ec);
}

/* a long session pushed in small pieces: linear, not one reallocation per push */
static void TestSessionAudioLongAppend() {
  SessionAudio rec(16000);
  std::vector<float> chunk(1600, 0.25f);
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < 6000; ++i) rec.Append(chunk.data(), static_cast<int32_t>(chunk.size()));
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  CHECK(std::fabs(rec.Seconds() - 600.0) < 1e-6);
  CHECK(sec < 5.0); /* ~0.05 s; the per-push exact reserve took ~18 s */
}

/* the decoder's sample buffer: grows, keeps values, hands its memory over */
static void TestSampleBuffer() {
  SampleBuffer b;
  CHECK(b.empty() && b.data() == nullptr);
  std::vector<float> x(10000);
  for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(i);
  for (int k = 0; k < 50; ++k) b.append(x.data(), x.size());
  CHECK(b.size() == 500000);
  CHECK(b[123456] == static_cast<float>(123456 % 10000));
  SampleBuffer moved(std::move(b));
  CHECK(b.empty() && moved.size() == 500000);
  moved.resize(500002);
  CHECK(moved[500001] == 0.f);
  float* p = moved.release();
  CHECK(p != nullptr && moved.empty() && moved.data() == nullptr);
  CHECK(p[499999] == 9999.f);
  std::free(p);
}

/* two programs (here: two holders on two threads, each with its own lock
 * handle) enrolling into one store at once: nobody's enrolment is lost */
static void TestVoiceprintDbConcurrentCommit() {
  namespace fs = std::filesystem;
  const fs::path dir = "vp-lock-unit-test";
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir);
  const std::string path = (dir / "voiceprints.oed").string();
  SecureStoreOptions opt;
  opt.encrypt = false; /* the lock is what is tested; plain keeps it fast */
  constexpr int kEach = 25;
  std::atomic<int> failures{0};
  auto holder = [&](char tag) {
    VoiceprintDb db;
    db.Open(path, opt, nullptr);
    for (int i = 0; i < kEach; ++i) {
      std::vector<double> emb(192, 0.0);
      emb[static_cast<size_t>(i % 192)] = 1.0;
      const std::string id = std::string(1, tag) + std::to_string(i);
      std::string err;
      const bool ok = db.Commit(
          [&](oed::Store& st, std::string*) {
            st.AddUserSample(id, emb, 2.0, "enroll", 1.0, "default", id, "unit");
            return true;
          },
          &err);
      if (!ok) failures.fetch_add(1);
    }
  };
  std::thread t1(holder, 'a'), t2(holder, 'b');
  t1.join();
  t2.join();
  CHECK(failures.load() == 0);
  VoiceprintDb check;
  check.Open(path, opt, nullptr);
  CHECK(check.Store().Profiles().size() == 2 * kEach);
  /* a write waits for the lock and gives up as "busy" past the timeout */
  {
    FileLock held;
    std::string err;
    CHECK(held.Acquire(path, 1000, &err));
    VoiceprintDb other;
    other.Open(path, opt, nullptr);
    other.SetLockTimeout(100);
    CHECK(!other.Commit([](oed::Store&, std::string*) { return true; }, &err));
    CHECK(err.rfind("busy:", 0) == 0);
  }
  fs::remove_all(dir, ec);
}

/* Voiceprints are only used with the speaker model that made them (docs/VOICEPRINT_DB.md §7). */
static void TestVoiceprintModel() {
  namespace fs = std::filesystem;
  std::vector<float> a(192), b(192);
  for (size_t i = 0; i < a.size(); ++i) {
    a[i] = std::sin(static_cast<float>(i) * 1.7f);
    b[i] = std::cos(static_cast<float>(i) * 0.9f);
  }
  const std::string ida = SpeakerModelId(a), idb = SpeakerModelId(b), shipped = ShippedSpeakerModelId();
  std::vector<float> near = a;
  for (size_t i = 0; i < near.size(); ++i) near[i] += 0.02f * b[i];
  CHECK(SpeakerModelId(std::vector<float>(192, 0.f)).empty());
  CHECK(CompareSpeakerModels(ida, SpeakerModelId(near)) == ModelMatch::kSame);
  CHECK(CompareSpeakerModels(ida, idb) == ModelMatch::kOther);
  CHECK(CompareSpeakerModels(ida, SpeakerModelId({1.f, 0.f})) == ModelMatch::kOther); /* another size */
  /* names from before the ids: the shipped CAM++ */
  CHECK(CompareSpeakerModels("campplus", shipped) == ModelMatch::kSame);
  CHECK(CompareSpeakerModels("3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx@28281138", shipped) == ModelMatch::kSame);
  CHECK(CompareSpeakerModels("campplus", ida) == ModelMatch::kOther);
  CHECK(CompareSpeakerModels("3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx@1", shipped) == ModelMatch::kOther);
  CHECK(CompareSpeakerModels("my model", ida) == ModelMatch::kUnknown);
  CHECK(SpeakerProbeSound(16000).size() == 48000);

  const fs::path dir = "vp-model-unit-test";
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir);
  const std::string path = (dir / "voiceprints.oed").string();
  SecureStoreOptions opt;
  opt.encrypt = false;
  std::string err;
  auto add = [](oed::Store& st, std::string*) {
    st.AddUserSample("p", std::vector<double>(192, 0.1), 2.0, "enroll", 1.0, "default", "P", "unit");
    return true;
  };
  VoiceprintDb first;
  first.Open(path, opt, nullptr);
  CHECK(first.UseModel(ida).empty());
  CHECK(first.Commit(add, &err));
  VoiceprintDb other; /* the model was changed: nothing to compare with, the file stays */
  other.Open(path, opt, nullptr);
  CHECK(other.Store().Profiles().size() == 1);
  CHECK(!other.UseModel(idb).empty());
  CHECK(other.Locked() && other.Store().Profiles().empty());
  CHECK(!other.Commit(add, &err) && err.find("another speaker model") != std::string::npos);
  VoiceprintDb same;
  same.Open(path, opt, nullptr);
  CHECK(same.UseModel(SpeakerModelId(near)).empty() && !same.Locked() && same.Store().Profiles().size() == 1);
  CHECK(same.Store().ModelId() == ida); /* the mark does not drift */
  /* deleted by another holder: the store is free for the new model */
  CHECK(same.Commit([](oed::Store& st, std::string*) { return st.Delete("p"); }, &err));
  CHECK(other.Refresh(&err) && !other.Locked());
  CHECK(other.Commit(add, &err));
  /* and now the first model's holder is the one that must not use it */
  CHECK(first.Refresh(&err) && first.Locked() && first.Store().Profiles().empty());
  fs::remove_all(dir, ec);
}

/* AddMatVec: the same floats as the plain row loop, also past the 4-column blocks */
static void TestDenseMatVec() {
  for (size_t cols : {1u, 3u, 4u, 7u, 9u}) {
    const size_t rows = 11;
    std::vector<float> m(rows * cols), x(cols), want(rows), got(rows);
    for (size_t i = 0; i < m.size(); ++i) m[i] = std::sin(static_cast<float>(i) * 1.7f);
    for (size_t i = 0; i < cols; ++i) x[i] = std::cos(static_cast<float>(i) * 0.9f);
    for (size_t r = 0; r < rows; ++r) {
      float a = static_cast<float>(r) * 0.1f;
      got[r] = a;
      for (size_t c = 0; c < cols; ++c) a += m[r * cols + c] * x[c];
      want[r] = a;
    }
    ToColumns(&m, 1, rows, cols);
    AddMatVec(m.data(), rows, x.data(), cols, got.data());
    for (size_t r = 0; r < rows; ++r) CHECK(std::fabs(got[r] - want[r]) <= 1e-6f);
  }
}

/* damaged model files: an error message, not gigabytes or a read past the end */
static void TestDamagedModelFiles() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / "sea_unit_damaged_models";
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir);
  const auto u32 = [](std::initializer_list<uint32_t> v) {
    std::string b;
    for (uint32_t x : v) b.append(reinterpret_cast<const char*>(&x), 4);
    return b;
  };
  const auto file = [&](const std::string& bytes) {
    const fs::path p = dir / "m.bin";
    std::ofstream(p, std::ios::binary) << bytes;
    return p.u8string();
  };
  const uint32_t big = 0xffffffffu;
  for (const std::string& b : {std::string("SBRANK01") + u32({big, 8, 8, 4}), std::string("SBRANK01") + u32({3, big, 1024, 4, 0, 0, 65}),
                               std::string("SBRANK01") + u32({1, 1, 1, 4, 65}) + std::string(4096, '\0'),
                               std::string("SBRANK01") + u32({3, 1, 1, big, 0, 0, 65}) + std::string(4096, '\0')}) {
    SeibunkaRanker r;
    std::string err;
    CHECK(!r.Load(file(b), &err));
    CHECK(!err.empty() && !r.Loaded());
  }
  for (const std::string& b : {std::string("PUNCTGR1") + u32({big, 8, 8}), std::string("PUNCTGR1") + u32({1, 1, 1, 65}) + std::string(4096, '\0'),
                               std::string("PUNCTGR1") + u32({2, big, 4096, 0, 65}) + std::string(64, '\0'),
                               std::string("PUNCTLL1") + u32({1u << 31})}) {
    LogLinearPunct p;
    std::string err;
    CHECK(!p.LoadBytes(b, "m", &err));
    CHECK(!err.empty() && !p.Loaded());
  }
  {
    NgramScorer n;
    std::string err;
    CHECK(!n.Load(file("SBNGRAM1" + u32({1, 10}) + std::string(16, '\0') + u32({big})), &err));
    CHECK(!err.empty());
  }
  /* protobuf: an endless varint, float_data with a varint wire type, a cut-off length */
  for (const std::string& b : {std::string(64, '\xff'), std::string("\x3a\x06\x2a\x04\x20\x05\x4a\x7f", 8), std::string("\x3a\x7f\x2a", 3)}) {
    PyannoteSegmenter seg;
    std::string err;
    CHECK(!seg.Load(file(b), &err));
    CHECK(!err.empty() && !seg.Loaded());
  }
  fs::remove_all(dir, ec);
}

/* saved speakers whose micro clusters do not fit the pieces are refused */
static void TestDamagedSpeakerState() {
  const auto state = [](uint64_t micro_len, uint64_t micro_count) {
    ByteWriter w;
    w.U32(1);
    w.Str(OnlineSpeakerClusterer().ModelTag());
    w.U64(0); /* prototypes */
    w.U64(1);
    w.F64(0.0);
    w.F64(1.0);
    w.F64s({1.0, 0.0, 0.0, 0.0});
    w.Str("spk_0");
    w.I32(0);
    w.Str("spk_0");
    w.Str("spk_0");
    w.U64(micro_count);
    for (uint64_t i = 0; i < micro_count; ++i) w.F64s(std::vector<double>(micro_len, 0.5));
    w.Str(SpeakerBook().SaveBytes());
    w.I32(1);
    w.I64(1);
    w.Str("spk_0");
    w.F64(1.0);
    w.U64(4);
    w.F64s({});
    w.F64(0.0);
    w.I32(0);
    w.F64(0.0);
    w.Str("");
    return std::move(w.bytes());
  };
  const auto loads = [](const std::string& b) {
    OnlineSpeakerClusterer c;
    std::string err;
    return c.LoadState(b, &err);
  };
  CHECK(loads(state(4, 1)));
  CHECK(!loads(state(9, 1))); /* longer than the pieces: read past their end at the next relabel */
  CHECK(!loads(state(4, 2))); /* a micro cluster without a member */
}

static void Run(const char* name, void (*fn)()) {
  /* ctest on Windows captured nothing: stdout is block-buffered when it is
   * not a console, and a fastfail (0xc0000409) does not flush it. The last
   * line on stderr is the test that was entered. */
  std::fprintf(stderr, "unit_tests: %s\n", name);
  std::fflush(stderr);
  try {
    fn();
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "unit_tests: %s threw %s\n", name, ex.what());
    std::fflush(stderr);
    ++g_fail;
  } catch (...) {
    std::fprintf(stderr, "unit_tests: %s threw\n", name);
    std::fflush(stderr);
    ++g_fail;
  }
}

static void TestTrimDecoded() {
  using namespace sherpa_embed_asr;
  const auto token = [](const char* t, double at) { AsrToken a; a.text = t; a.t = at; return a; };
  std::vector<float> times{0.f, 0.1f, 0.2f, 0.3f, 0.4f};
  std::vector<AsrToken> toks{token("そ", 0.0), token("れで", 0.1), token("、", 0.3), token("は、", 0.3), token("い", 0.4)};
  TrimDecoded(2, 2, &times, &toks); /* それ|で|はい: a token cut in the middle, marks without a time */
  CHECK(times.size() == 1 && times[0] == 0.2f);
  CHECK(toks.size() == 2 && toks[0].text == "で" && toks[1].text == "、");
  TrimDecoded(9, 9, &times, &toks); /* more than there is */
  CHECK(times.empty() && toks.empty());
  TrimDecoded(1, 1, nullptr, nullptr);
}

static void TestSwooshArithmetic() {
  using namespace sherpa_embed_asr;
  for (const SwooshParams p : {SwooshParams{1.f, 0.08f, 0.313261687f}, SwooshParams{4.f, 0.08f, 0.035f}}) {
    std::vector<float> x;
    for (int i = -4000; i <= 4000; ++i) x.push_back(static_cast<float>(i) * 0.01f);
    x.insert(x.end(), {-1e30f, -200.f, 200.f, p.off, 1e5f}); /* and a length that is not a multiple of 8 */
    std::vector<float> y(x.size()), one(1);
    Swoosh(x.data(), y.data(), x.size(), p);
    double worst = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
      const double t = static_cast<double>(x[i]) - p.off;
      const double want = std::max(t, 0.0) + std::log1p(std::exp(-std::fabs(t))) - static_cast<double>(p.slope) * x[i] - p.c;
      worst = std::max(worst, std::fabs(y[i] - want) / std::max(1.0, std::fabs(want)));
      Swoosh(&x[i], one.data(), 1, p); /* a value does not depend on its place */
      CHECK(one[0] == y[i]);
    }
    CHECK(worst < 2e-6);
    std::vector<float> same = x;
    Swoosh(same.data(), same.data(), same.size(), p);
    CHECK(same == y);
  }
  std::vector<float> v;
  for (int i = 0; i < 5224; ++i) v.push_back(static_cast<float>((i * 7919) % 1000) * -0.03f);
  double sum = 0.0;
  for (float f : v) sum += std::exp(static_cast<double>(f));
  CHECK(std::fabs(LogSumExp(v.data(), v.size()) - std::log(sum)) < 1e-5);
  CHECK(LogSumExp(v.data(), 1) == v[0]);
  for (size_t at : {size_t{0}, size_t{7}, size_t{8}, size_t{5223}}) {
    std::vector<float> w(5224, -1.f);
    w[at] = 1.f;
    CHECK(NextAbove(w.data(), 0, w.size(), 0.f) == at);
    CHECK(NextAbove(w.data(), at + 1, w.size(), 0.f) == w.size());
  }
}

static void TestSwooshFusion() {
  using sherpa_embed_asr::FuseSwoosh;
  for (const bool max_form : {false, true}) {
    const std::string before = onnx_writer::SwooshModel(max_form);
    std::string m = before;
    CHECK(FuseSwoosh(reinterpret_cast<uint8_t*>(m.data()), m.size()) == 1);
    CHECK(m.size() == before.size());
    CHECK(m.find("Swoosh") != std::string::npos && m.find("sherpa_embed_asr") != std::string::npos);
    CHECK(m.find("Log") == std::string::npos); /* the group is gone, */
    CHECK(m.find(std::string(4096, 'w')) == before.find(std::string(4096, 'w'))); /* the weights did not move */
    CHECK(FuseSwoosh(reinterpret_cast<uint8_t*>(m.data()), m.size()) == 0); /* and it is done once */
  }
  std::string other = onnx_writer::SwooshModel(false);
  const size_t at = other.find("Mul");
  CHECK(at != std::string::npos);
  other.replace(at, 3, "Div"); /* not the same formula: nothing changes */
  std::string m = other;
  CHECK(FuseSwoosh(reinterpret_cast<uint8_t*>(m.data()), m.size()) == 0 && m == other);
  std::string cut = onnx_writer::SwooshModel(true);
  cut.resize(cut.size() / 2);
  m = cut;
  CHECK(FuseSwoosh(reinterpret_cast<uint8_t*>(m.data()), m.size()) == 0 && m == cut);
}

static void TestSherpaVersionTakesUtf8() {
  for (const char* v : {"1.13.4", "1.13.8", "1.13.10", "1.14.0", "2.0.1", "10.0.0", "", "unknown"})
    CHECK(SherpaVersionTakesUtf8(v));
  for (const char* v : {"1.13.3", "1.13.0", "1.12.39", "1.12.23", "0.9.9"}) CHECK(!SherpaVersionTakesUtf8(v));
  CHECK(SherpaVersionTakesUtf8(nullptr));
}

int main() {
  std::setvbuf(stderr, nullptr, _IONBF, 0);
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  Run("TestSherpaVersionTakesUtf8", TestSherpaVersionTakesUtf8);
#ifndef _WIN32
  Run("TestDeviceKeyFirstUseConcurrent", TestDeviceKeyFirstUseConcurrent);
#endif
  Run("TestVoiceprintDbConcurrentCommit", TestVoiceprintDbConcurrentCommit);
  Run("TestVoiceprintModel", TestVoiceprintModel);
  Run("TestSampleBuffer", TestSampleBuffer);
  Run("TestAtomicWritePreservesDestinationOnReplaceFailure", TestAtomicWritePreservesDestinationOnReplaceFailure);
  Run("TestAtomicWriteConcurrent", TestAtomicWriteConcurrent);
  Run("TestSessionAudioLongAppend", TestSessionAudioLongAppend);
  Run("TestTextFormat", TestTextFormat);
  Run("TestFindTransducer", TestFindTransducer);
  Run("TestRealFft", TestRealFft);
  Run("TestAuxIva", TestAuxIva);
  Run("TestSecureStore", TestSecureStore);
  Run("TestStoreSampleIdsAfterLoad", TestStoreSampleIdsAfterLoad);
  Run("TestSealedArchive", TestSealedArchive);
  Run("TestUserDir", TestUserDir);
  Run("TestReadModelFile", TestReadModelFile);
  Run("TestByteIo", TestByteIo);
  Run("TestSessionAudio", TestSessionAudio);
  Run("TestTranscriptAndBookBytes", TestTranscriptAndBookBytes);
  Run("TestTranscriptFinalRecordIsolation", TestTranscriptFinalRecordIsolation);
  Run("TestConditioningSplit", TestConditioningSplit);
  Run("TestTermsFromEdit", TestTermsFromEdit);
  Run("TestLearnTerms", TestLearnTerms);
  Run("TestHotwordGraphSharedPrefixOrder", TestHotwordGraphSharedPrefixOrder);
  Run("TestPunctTidy", TestPunctTidy);
  Run("TestHomophoneSession", TestHomophoneSession);
  Run("TestCrosstalkAlignment", TestCrosstalkAlignment);
  Run("TestCrosstalkUnusedMicrophone", TestCrosstalkUnusedMicrophone);
  Run("TestCrosstalkSilentAfterOverlap", TestCrosstalkSilentAfterOverlap);
  Run("TestInputResampler", TestInputResampler);
  Run("TestMixPolarity", TestMixPolarity);
  Run("TestTermGraph", TestTermGraph);
  Run("TestSeibunkaRules", TestSeibunkaRules);
  Run("TestSeibunkaWordBounds", TestSeibunkaWordBounds);
  Run("TestCorrectionHelpers", TestCorrectionHelpers);
  Run("TestQuietFrame", TestQuietFrame);
  Run("TestLowestEnergyFrame", TestLowestEnergyFrame);
  Run("TestSentenceGap", TestSentenceGap);
  Run("TestQueueOrderAndPredecode", TestQueueOrderAndPredecode);
  Run("TestQueueStickyError", TestQueueStickyError);
  Run("TestQueueDecodeErrorReachesWorker", TestQueueDecodeErrorReachesWorker);
  Run("TestQueueSubmitAllocationFailure", TestQueueSubmitAllocationFailure);
  Run("TestQueueStartAllocationFailure", TestQueueStartAllocationFailure);
  Run("TestStreamLinearResampler", TestStreamLinearResampler);
  Run("TestSettingsImportAllOrNothing", TestSettingsImportAllOrNothing);
  Run("TestStreamLinearResamplerLong", TestStreamLinearResamplerLong);
  Run("TestQueueStopSubmitRace", TestQueueStopSubmitRace);
  Run("TestSplitTwoPieces", TestSplitTwoPieces);
  Run("TestSplitShiftMovesBoundaryChar", TestSplitShiftMovesBoundaryChar);
  Run("TestSplitPunctuationAndTokenBoundary", TestSplitPunctuationAndTokenBoundary);
  Run("TestSplitMissingAndShortTimesFallback", TestSplitMissingAndShortTimesFallback);
  Run("TestSplitPunctuationPrefixAndUnicodeWhitespace", TestSplitPunctuationPrefixAndUnicodeWhitespace);
  Run("TestSplitShiftExactBoundary", TestSplitShiftExactBoundary);
  Run("TestSplitEmpty", TestSplitEmpty);
  Run("TestSettingsPackIo", TestSettingsPackIo);
  Run("TestArchiveDecodeHostileNamesAndAtomicity", TestArchiveDecodeHostileNamesAndAtomicity);
  Run("TestEmbedCache", TestEmbedCache);
  Run("TestSessionAudioDropped", TestSessionAudioDropped);
  Run("TestSessionAudioSaveExtent", TestSessionAudioSaveExtent);
  Run("TestSeparatorsChunkInvariant", TestSeparatorsChunkInvariant);
  Run("TestSessionAudioSaveWhileAppending", TestSessionAudioSaveWhileAppending);
  Run("TestStreamedArchiveEntryFailures", TestStreamedArchiveEntryFailures);
  Run("TestSessionAudioWavStreamed", TestSessionAudioWavStreamed);
  Run("TestDenseMatVec", TestDenseMatVec);
  Run("TestDamagedModelFiles", TestDamagedModelFiles);
  Run("TestDamagedSpeakerState", TestDamagedSpeakerState);
  Run("TestTrimDecoded", TestTrimDecoded);
  Run("TestSwooshArithmetic", TestSwooshArithmetic);
  Run("TestSwooshFusion", TestSwooshFusion);
  if (g_fail) {
    std::fprintf(stderr, "%d check(s) failed\n", g_fail);
    return 1;
  }
  std::printf("unit_tests: all passed\n");
  return 0;
}
