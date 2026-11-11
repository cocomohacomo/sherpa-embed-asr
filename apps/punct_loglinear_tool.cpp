/**
 * @file punct_loglinear_tool.cpp
 * @brief Train / apply the Phase 18 log-linear punctuation model.
 *
 *   punct_loglinear_tool train <train.tsv> <out.bin> [epochs] [min_count] [log2_buckets]
 *       train.tsv: "source<TAB>punctuated text" per line
 *   punct_loglinear_tool apply <model.bin>  < lines  > punctuated lines
 *       (log-linear "PUNCTLL1" or BiGRU "PUNCTGR1" model)
 *       (default decision parameters, no pause information)
 */
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "sherpa_embed_asr/punct_loglinear.hpp"
#include "sherpa_embed_asr/textpost.hpp"

using sherpa_embed_asr::LogLinearPunct;

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: punct_loglinear_tool train <train.tsv> <out.bin> [epochs] [min_count] [log2_buckets]\n"
                 "       punct_loglinear_tool apply <model.bin>\n";
    return 2;
  }
  const std::string mode = argv[1];
  if (mode == "train" && argc >= 4) {
    std::ifstream in(argv[2]);
    std::vector<std::u32string> texts;
    std::string line;
    while (std::getline(in, line)) {
      const size_t tab = line.find('\t');
      texts.push_back(sherpa_embed_asr::Utf8ToU32(tab == std::string::npos ? line : line.substr(tab + 1)));
    }
    LogLinearPunct::TrainOptions opt;
    if (argc >= 5) opt.epochs = std::atoi(argv[4]);
    if (argc >= 6) opt.min_count = std::atoi(argv[5]);
    if (argc >= 7) opt.buckets = 1u << std::atoi(argv[6]);
    LogLinearPunct m;
    m.Train(texts, opt);
    if (!m.Save(argv[3])) {
      std::cerr << "cannot write " << argv[3] << "\n";
      return 1;
    }
    std::cerr << "trained on " << texts.size() << " lines -> " << argv[3] << "\n";
    return 0;
  }
  if (mode == "apply") {
    LogLinearPunct m;
    std::string err;
    if (!m.Load(argv[2], &err)) {
      std::cerr << err << "\n";
      return 1;
    }
    sherpa_embed_asr::LogLinearPunctParams p;
    m.ApplyGruParams(&p); /* BiGRU models carry their tuned thresholds */
    std::string line;
    while (std::getline(std::cin, line)) {
      std::u32string plain;
      std::vector<int> labels;
      LogLinearPunct::Boundaries(sherpa_embed_asr::Utf8ToU32(line), &plain, &labels);
      std::cout << sherpa_embed_asr::U32ToUtf8(m.Punctuate(plain, {}, p, true)) << "\n";
    }
    return 0;
  }
  std::cerr << "unknown mode " << mode << "\n";
  return 2;
}
