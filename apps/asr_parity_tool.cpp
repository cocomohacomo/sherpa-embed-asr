/**
 * Dev tool (not installed): run the C++ text stages on stdin lines so the
 * Python tests can compare them with the Python implementation.
 *
 * One request per line, tab-separated; one result line each ("\n" in a
 * result is written as "\\n"):
 *   numerals<TAB>text
 *   punct<TAB>model<TAB>cut(0|1)<TAB>text<TAB>times (comma list, "-" = none)
 *       (model "a.bin+b.bin": log-linear a mixed with the BiGRU b)
 *   ngram<TAB>model<TAB>prefix<TAB>text   -> log P(text | prefix), %.9f
 *   rank<TAB>model<TAB>left<TAB>cand|cand|...<TAB>right -> log-softmax scores, comma list
 *   hotwords<TAB>dictionary<TAB>tokens.txt<TAB>base_score
 *   dict<TAB>dictionary<TAB>text
 */
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "sherpa_embed_asr/audio_conditioning.hpp"
#include "sherpa_embed_asr/diarization.hpp"
#include "sherpa_embed_asr/ngram_scorer.hpp"
#include "sherpa_embed_asr/seibunka_ranker.hpp"
#include "sherpa_embed_asr/textpost.hpp"
#include "sherpa_embed_asr/turns.hpp"

using namespace sherpa_embed_asr;

namespace {

std::vector<std::string> Split(const std::string& s, char sep) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string x;
  while (std::getline(ss, x, sep)) out.push_back(x);
  return out;
}

std::string Escape(const std::string& s) {
  std::string out;
  for (char c : s) {
    if (c == '\n') out += "\\n";
    else out.push_back(c);
  }
  return out;
}

}  // namespace

int main() {
  std::map<std::string, std::unique_ptr<PunctModelNative>> punct;
  std::map<std::string, std::unique_ptr<TermDictionaryNative>> dicts;
  std::map<std::string, std::unique_ptr<NgramScorer>> ngrams;
  std::map<std::string, std::unique_ptr<SeibunkaRanker>> rankers;
  auto dict = [&](const std::string& path) -> TermDictionaryNative* {
    auto& d = dicts[path];
    if (!d) {
      d = std::make_unique<TermDictionaryNative>();
      std::string err;
      if (!d->Load(path, &err)) std::cerr << err << "\n";
    }
    return d.get();
  };
  std::string line;
  while (std::getline(std::cin, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const std::vector<std::string> f = Split(line, '\t');
    std::string out;
    if (!f.empty() && f[0] == "numerals" && f.size() >= 2) {
      out = ConvertNumerals(f[1]);
    } else if (!f.empty() && f[0] == "punct" && f.size() >= 4) {
      auto& m = punct[f[1]];
      if (!m) {
        m = std::make_unique<PunctModelNative>();
        std::string err;
        const size_t plus = f[1].find('+');
        if (!m->Load(f[1].substr(0, plus), &err)) std::cerr << err << "\n";
        if (plus != std::string::npos && !m->LoadNn(f[1].substr(plus + 1), &err)) std::cerr << err << "\n";
      }
      std::vector<float> times;
      if (f.size() >= 5 && f[4] != "-" && !f[4].empty())
        for (const auto& t : Split(f[4], ',')) times.push_back(static_cast<float>(std::atof(t.c_str())));
      out = m->Punctuate(f[3], times, f[2] == "1");
    } else if (!f.empty() && f[0] == "hotwords" && f.size() >= 4) {
      out = dict(f[1])->Hotwords(LoadTokenChars(f[2]), std::atof(f[3].c_str()));
    } else if (!f.empty() && f[0] == "live" && f.size() >= 4) {
      /* live <live_center 0|1> <threshold> <t0,t1,e1;e2;...|...> → live ids */
      DiarizationOptions o;
      o.live_center = f[1] == "1";
      o.live_center_threshold = static_cast<float>(std::atof(f[2].c_str()));
      o.live_center_min_pieces = 4;
      OnlineSpeakerClusterer c(o);
      for (const auto& piece : Split(f[3], '|')) {
        const std::vector<std::string> p = Split(piece, ',');
        if (p.size() < 3) continue;
        std::vector<float> e;
        for (const auto& x : Split(p[2], ';')) e.push_back(static_cast<float>(std::atof(x.c_str())));
        out += (out.empty() ? "" : " ") + c.LabelEmbedding(e, std::atof(p[0].c_str()), std::atof(p[1].c_str()), false);
      }
    } else if (!f.empty() && f[0] == "relabel" && f.size() >= 4) {
      /* relabel <center 0|1> <threshold> <t0,t1,spk,e1;e2;...|...> [consensus 0|1] [speakers] → new ids */
      DiarizationOptions o;
      o.relabel_center = f[1] == "1";
      o.relabel_center_threshold = static_cast<float>(std::atof(f[2].c_str()));
      o.relabel_threshold = o.relabel_center_threshold;
      if (f.size() >= 5) o.relabel_consensus = f[4] == "1";
      const int32_t speakers = f.size() >= 6 ? std::atoi(f[5].c_str()) : 0;
      OnlineSpeakerClusterer c(o);
      for (const auto& piece : Split(f[3], '|')) {
        const std::vector<std::string> p = Split(piece, ',');
        if (p.size() < 4) continue;
        std::vector<float> e;
        for (const auto& x : Split(p[3], ';')) e.push_back(static_cast<float>(std::atof(x.c_str())));
        c.RecordPiece(e, std::atof(p[0].c_str()), std::atof(p[1].c_str()), p[2]);
      }
      const auto t_relabel = std::chrono::steady_clock::now();
      const auto relabeled = c.Relabel(speakers);
      if (f.size() >= 7 && f[6] == "time") /* the relabel alone (not the parsing or the recording), on stderr */
        std::cerr << "relabel_sec " << std::chrono::duration<double>(std::chrono::steady_clock::now() - t_relabel).count() << "\n";
      for (const auto& s : relabeled) out += (out.empty() ? "" : " ") + s.to;
      if (f.size() >= 7 && f[6] == "stats_reset") c.Reset(); /* the counters must clear with the clusterer */
      if (f.size() >= 7 && (f[6] == "stats" || f[6] == "stats_reset")) /* the bound counters after the labels */
        out += " | " + std::to_string(c.RelabelRecordForced()) + " " + std::to_string(c.RelabelConsensusCandidateForced()) +
               " " + std::to_string(c.RelabelConsensusSkipped());
    } else if (!f.empty() && f[0] == "ngram" && f.size() >= 4) {
      auto& m = ngrams[f[1]];
      if (!m) {
        m = std::make_unique<NgramScorer>();
        std::string err;
        if (!m->Load(f[1], &err)) std::cerr << err << "\n";
      }
      char buf[64];
      std::snprintf(buf, sizeof(buf), "%.9f", m->LogLikAfter(f[2], f[3]));
      out = buf;
    } else if (!f.empty() && f[0] == "rank" && f.size() >= 4) {
      auto& m = rankers[f[1]];
      if (!m) {
        m = std::make_unique<SeibunkaRanker>();
        std::string err;
        if (!m->Load(f[1], &err)) std::cerr << err << "\n";
      }
      std::vector<std::u32string> cands;
      for (const auto& c : Split(f[3], '|')) cands.push_back(Utf8ToU32(c));
      const std::vector<double> sc = m->Score(Utf8ToU32(f[2]), cands, Utf8ToU32(f.size() >= 5 ? f[4] : ""));
      char buf[64];
      for (size_t i = 0; i < sc.size(); ++i) {
        std::snprintf(buf, sizeof(buf), "%s%.9f", i ? "," : "", sc[i]);
        out += buf;
      }
    } else if (!f.empty() && f[0] == "cond" && f.size() >= 7) {
      /* cond <in.f32> <out.f32> <hpf_hz> <gain 0|1> <notch 0|1> [chunk]: raw
       * float32 in, conditioned float32 out, pushed in chunks; prints the stats */
      AudioConditioningParams cp;
      cp.hpf_hz = std::atof(f[3].c_str());
      cp.gain = f[4] == "1";
      cp.notch = f[5] == "1";
      const size_t chunk = f.size() >= 7 && !f[6].empty() ? std::max(1, std::atoi(f[6].c_str())) : 1600;
      AudioConditioner c;
      c.Init(cp);
      std::vector<float> x;
      if (FILE* in = std::fopen(f[1].c_str(), "rb")) {
        float buf[4096];
        size_t n;
        while ((n = std::fread(buf, sizeof(float), 4096, in)) > 0) x.insert(x.end(), buf, buf + n);
        std::fclose(in);
      }
      for (size_t i = 0; i < x.size(); i += chunk) c.Process(x.data() + i, std::min(chunk, x.size() - i));
      if (FILE* o = std::fopen(f[2].c_str(), "wb")) {
        std::fwrite(x.data(), sizeof(float), x.size(), o);
        std::fclose(o);
      }
      const AudioConditioningStats& st = c.Stats();
      char buf[256];
      std::snprintf(buf, sizeof(buf), "%.6f,%.6f,%.6f,%g,%lld,%lld", st.gain_db, st.speech_dbfs, st.noise_dbfs,
                    st.hum_hz, static_cast<long long>(st.clipped), static_cast<long long>(st.speech_frames));
      out = buf;
    } else if (!f.empty() && f[0] == "dict" && f.size() >= 3) {
      out = dict(f[1])->Apply(f[2]);
    } else {
      out = "?";
    }
    std::cout << Escape(out) << "\n";
  }
  return 0;
}
