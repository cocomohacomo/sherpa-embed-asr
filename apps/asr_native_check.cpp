/**
 * Dev check: transducer.hpp against sherpa-onnx's recognizer, piece by piece of a WAV
 * (16 kHz mono 16-bit): text, times, log-probabilities, speed, and N threads on one model.
 *
 *   asr_native_check <model_dir> <wav> [--sec 7] [--threads 4] [--paths 8] [--greedy]
 *                    [--blank 0.3] [--hotwords "語 :3/..."] [--parallel 3] [--decoder x.onnx] [--quiet] [--speed]
 *
 * --speed: only the native decoder, the best of five passes. Exits 1 when more than --max-diff (default 0.05) of the characters are others.
 */
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "asr_model.hpp"
#include "sherpa_embed_asr/textpost.hpp"
#include "transducer.hpp"

using namespace sherpa_embed_asr;

namespace {

size_t EditDistance(const std::u32string& a, const std::u32string& b) {
  std::vector<size_t> row(b.size() + 1);
  for (size_t j = 0; j <= b.size(); ++j) row[j] = j;
  for (size_t i = 1; i <= a.size(); ++i) {
    size_t diag = row[0];
    row[0] = i;
    for (size_t j = 1; j <= b.size(); ++j) {
      const size_t up = row[j];
      row[j] = std::min({up + 1, row[j - 1] + 1, diag + (a[i - 1] != b[j - 1] ? 1 : 0)});
      diag = up;
    }
  }
  return row[b.size()];
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) return 2;
  double sec = 7.0, max_diff = 0.05;
  int parallel = 0;
  bool quiet = false, speed = false;
  std::string hot, decoder;
  DecodeSpec spec;
  spec.threads = 4;
  spec.beam = true;
  spec.max_active_paths = 8;
  spec.debug = true;
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--greedy") { spec.beam = false; continue; }
    if (a == "--quiet") { quiet = true; continue; }
    if (a == "--speed") { speed = true; continue; }
    if (i + 1 >= argc) return 2;
    const char* v = argv[++i];
    if (a == "--sec") sec = std::atof(v);
    else if (a == "--threads") spec.threads = std::atoi(v);
    else if (a == "--paths") spec.max_active_paths = std::atoi(v);
    else if (a == "--blank") spec.blank_penalty = static_cast<float>(std::atof(v));
    else if (a == "--hotwords") hot = v;
    else if (a == "--decoder") decoder = v;
    else if (a == "--parallel") parallel = std::atoi(v);
    else if (a == "--max-diff") max_diff = std::atof(v);
    else return 2;
  }
  std::ifstream f(argv[2], std::ios::binary);
  const std::string bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  if (bytes.size() < 44 + 3200) return 2;
  std::vector<float> x((bytes.size() - 44) / 2);
  for (size_t i = 0; i < x.size(); ++i) {
    int16_t s;
    std::memcpy(&s, bytes.data() + 44 + 2 * i, 2);
    x[i] = static_cast<float>(s) / 32768.f;
  }
  TransducerFiles files = FindTransducer(argv[1]);
  if (!decoder.empty()) files.decoder = decoder;
  const auto ms = [](std::chrono::steady_clock::time_point a) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
  };
  auto t0 = std::chrono::steady_clock::now();
  const auto mine = AsrRecognizer::Create(files, spec);
  const double load_mine = ms(t0);
  if (!mine || !mine->Native()) {
    std::fprintf(stderr, "the native decoder does not run this model\n");
    return 1;
  }
  const size_t step = static_cast<size_t>(sec * kAsrSampleRate);
  if (speed) {
    double best = 1e9;
    for (int k = 0; k < 5; ++k) {
      double wall = 0;
      for (size_t a = 0; a + 1600 <= x.size(); a += step) {
        RawDecode d;
        mine->Decode(x.data() + a, static_cast<int32_t>(std::min(step, x.size() - a)), hot, &d);
        wall += d.wall;
      }
      best = std::min(best, wall);
    }
    std::printf("RTF %.4f (load %.0f ms)\n", best * kAsrSampleRate / static_cast<double>(x.size()), load_mine);
    return 0;
  }
  DecodeSpec other = spec;
  other.native = false;
  other.debug = false;
  t0 = std::chrono::steady_clock::now();
  const auto ref = AsrRecognizer::Create(files, other);
  std::printf("load: native %.0f ms, sherpa-onnx %.0f ms\n", load_mine, ms(t0));
  if (!ref) return 1;

  double wall[2] = {0, 0}, max_lp = 0.0;
  std::mt19937 rng(1);
  size_t edits = 0, chars = 0, noise_differ = 0, noise_edits = 0, noise_times = 0;
  size_t pieces = 0, differ = 0, times = 0;
  std::vector<RawDecode> firsts;
  for (size_t a = 0; a + 1600 <= x.size(); a += step) {
    const int32_t n = static_cast<int32_t>(std::min(step, x.size() - a));
    RawDecode p, q;
    mine->Decode(x.data() + a, n, hot, &p);
    ref->Decode(x.data() + a, n, hot, &q);
    { /* what rounding alone does to sherpa-onnx: the same audio, 1/50 of the last bit of 16 */
      std::vector<float> y(x.begin() + static_cast<std::ptrdiff_t>(a), x.begin() + static_cast<std::ptrdiff_t>(a) + n);
      for (float& v : y) v += (static_cast<float>(rng() % 2001) / 1000.f - 1.f) * 6e-7f;
      RawDecode r;
      ref->Decode(y.data(), n, hot, &r);
      const size_t e = EditDistance(Utf8ToU32(r.text), Utf8ToU32(q.text));
      noise_differ += e > 0;
      noise_edits += e;
      noise_times += e == 0 && (r.tokens != q.tokens || r.times != q.times);
    }
    edits += EditDistance(Utf8ToU32(p.text), Utf8ToU32(q.text));
    chars += Utf8ToU32(q.text).size();
    if (a > 0 || x.size() <= step) wall[0] += p.wall, wall[1] += q.wall; /* the first run warms up */
    ++pieces;
    firsts.push_back(p);
    if (p.text != q.text) {
      ++differ;
      if (!quiet) std::printf("%7.1f s native: %s\n          sherpa: %s\n", static_cast<double>(a) / kAsrSampleRate, p.text.c_str(), q.text.c_str());
      continue;
    }
    for (size_t k = 0; k < std::min(p.logprobs.size(), q.logprobs.size()); ++k)
      max_lp = std::max(max_lp, static_cast<double>(std::fabs(p.logprobs[k] - q.logprobs[k])));
    if (p.tokens != q.tokens || p.times != q.times || p.logprobs.size() != q.logprobs.size()) {
      ++times;
      if (!quiet)
        for (size_t k = 0; k < std::min(p.times.size(), q.times.size()); ++k)
          if (p.times[k] != q.times[k])
            std::printf("  %s %.2f/%.2f s, log-prob %.2f/%.2f\n", p.tokens[k].c_str(), p.times[k], q.times[k], p.logprobs[k], q.logprobs[k]);
    }
  }
  std::printf("%zu pieces of %.1f s: %zu other text, %zu other tokens / times, log-prob diff <= %.3f\n", pieces, sec, differ, times, max_lp);
  std::printf("characters: %zu, changed %zu (%zu pieces); by rounding noise alone in sherpa-onnx %zu (%zu pieces, %zu other times)\n", chars, edits, differ, noise_edits, noise_differ, noise_times);
  std::printf("wall: native %.2f s, sherpa-onnx %.2f s (x%.2f)\n", wall[0], wall[1], wall[1] / std::max(1e-9, wall[0]));

  std::atomic<int> bad{0};
  std::vector<std::thread> pool;
  for (int k = 0; k < parallel; ++k)
    pool.emplace_back([&, k] {
      const auto rec = mine->With(spec);
      for (size_t i = 0; i < firsts.size(); ++i) {
        if (k == 0) rec->ReleaseMemory(); /* beside the other threads' decodes: no result may change */
        const size_t p = (i + static_cast<size_t>(k)) % firsts.size();
        /* the second time from the kept encoder output: the same to the last bit */
        for (const Encoding use : {Encoding::kKeep, Encoding::kReuse}) {
          RawDecode d;
          rec->Decode(x.data() + p * step, static_cast<int32_t>(std::min(step, x.size() - p * step)), hot, &d, use);
          if (d.text != firsts[p].text || d.times != firsts[p].times || d.logprobs != firsts[p].logprobs) ++bad;
        }
      }
    });
  for (auto& t : pool) t.join();
  if (parallel) std::printf("%d threads on one model: %d other results\n", parallel, bad.load());
  return bad.load() || static_cast<double>(edits) > std::max(2.0, max_diff * static_cast<double>(chars)) ? 1 : 0;
}
