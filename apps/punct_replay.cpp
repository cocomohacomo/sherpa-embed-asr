/**
 * @file punct_replay.cpp
 * @brief Punctuate saved finals exactly as the engine does (PunctModelNative,
 *        the ensemble and its thresholds) — for evaluating punctuation
 *        changes without running the recognizer again (scripts/eval_punct_replay.py).
 *
 *   punct_replay <punct_ja_conv.bin> <punct_ja_gru.bin|-> [cut_end_threshold] [ngram.bin|- tidy_threshold] < rows
 *   With an n-gram (or "-") the engine's steps around the model run too
 *   (PreparePunctInput / RestoreKeptMarks / TidyMarks, docs/POSTPROCESS.md).
 *   rows: "cut<TAB>raw text<TAB>t,t,t..." (times relative to the decoded audio, one per char)
 */
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "sherpa_embed_asr/ngram_scorer.hpp"
#include "sherpa_embed_asr/punct_tidy.hpp"
#include "sherpa_embed_asr/turns.hpp"

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: punct_replay <loglinear.bin> <gru.bin|-> [cut_end_threshold] < rows\n";
    return 2;
  }
  sherpa_embed_asr::PunctModelNative p;
  std::string err;
  if (!p.Load(argv[1], &err)) {
    std::cerr << "load: " << err << "\n";
    return 1;
  }
  if (std::string(argv[2]) != "-" && !p.LoadNn(argv[2], &err)) std::cerr << "nn: " << err << "\n";
  const double cut_thr = argc > 3 ? std::atof(argv[3]) : -4.0;
  p.cut_end_threshold = cut_thr;
  p.loglinear_params.cut_end_threshold = cut_thr;
  const bool tidy = argc > 5;
  sherpa_embed_asr::NgramScorer lm;
  if (tidy && std::string(argv[4]) != "-" && !lm.Load(argv[4], &err)) std::cerr << "ngram: " << err << "\n";
  const double tidy_thr = tidy ? std::atof(argv[5]) : 0.0;
  std::string line;
  while (std::getline(std::cin, line)) {
    std::stringstream ss(line);
    std::string cut, raw, ts;
    std::getline(ss, cut, '\t');
    std::getline(ss, raw, '\t');
    std::getline(ss, ts);
    std::vector<float> times;
    std::stringstream tt(ts);
    std::string x;
    while (std::getline(tt, x, ',')) times.push_back(static_cast<float>(std::atof(x.c_str())));
    if (!tidy) {
      std::cout << p.Punctuate(raw, times, cut == "1") << "\n";
      continue;
    }
    const sherpa_embed_asr::PunctInput in = sherpa_embed_asr::PreparePunctInput(raw, times);
    std::string out = p.Punctuate(in.text, in.times, cut == "1");
    out = sherpa_embed_asr::RestoreKeptMarks(out, in.kept);
    std::cout << sherpa_embed_asr::TidyMarks(out, lm.Loaded() ? &lm : nullptr, tidy_thr) << "\n";
  }
  return 0;
}
