/**
 * @file seibunka_ranker.hpp
 * @brief Tiny character BiGRU candidate ranker of the 正文化 stage
 *        (docs/SEIBUNKA_RANKER.md): left context + SEP + candidate + SEP +
 *        right context -> one score per candidate; log-softmax over the kana
 *        and its same-reading spellings. Dependency-free (PyTorch GRU layout,
 *        "SBRANK01" from scripts/export_seibunka_ranker.py; numpy reference
 *        RankerNumpy there).
 */
#ifndef SHERPA_EMBED_ASR_SEIBUNKA_RANKER_HPP_
#define SHERPA_EMBED_ASR_SEIBUNKA_RANKER_HPP_

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace sherpa_embed_asr {

class SeibunkaRanker {
 public:
  bool Load(const std::string& path, std::string* err);
  bool Loaded() const { return h_ > 0; }
  /** log-softmax over @p cands (cands[0] = the kana as heard). */
  std::vector<double> Score(const std::u32string& left, const std::vector<std::u32string>& cands,
                            const std::u32string& right) const;

 private:
  int32_t Id(char32_t c) const;
  void Run(const std::vector<int32_t>& ids, int dir, std::vector<float>* out) const;

  uint32_t v_ = 0, e_ = 0, h_ = 0, ctx_ = 0;
  std::vector<std::pair<char32_t, int32_t>> stoi_; /* sorted */
  std::vector<float> emb_, w1_, b1_, w2_, b2_;
  std::vector<float> wih_[2], whh_[2], bih_[2], bhh_[2];
};

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_SEIBUNKA_RANKER_HPP_ */
