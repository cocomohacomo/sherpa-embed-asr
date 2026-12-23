/**
 * @file ngram_scorer.cpp
 * @brief Character n-gram scorer of the 正文化 stage (python reference:
 *        scripts/train_char_ngram.py CharNgram).
 */
#include "sherpa_embed_asr/ngram_scorer.hpp"
#include "file_io.hpp"
#include "path_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>

#include "sherpa_embed_asr/textpost.hpp"

namespace sherpa_embed_asr {
namespace {

constexpr char32_t kBos = 0x02;
constexpr double kQStep = 2048.0;

inline uint64_t Mix(uint64_t prev, char32_t c, uint64_t k) {
  uint64_t h = (prev * 0x9E3779B97F4A7C15ULL + static_cast<uint64_t>(c) + k) * 0xC2B2AE3D27D4EB4FULL;
  return h ^ (h >> 29);
}

inline float Dq(uint16_t q) { return static_cast<float>(std::exp2(q / kQStep) - 1.0); }

class Reader {
 public:
  explicit Reader(std::string data) : d_(std::move(data)) {}
  template <typename T>
  bool Get(T* out, size_t n = 1) {
    if (n > (d_.size() - off_) / sizeof(T)) return false;
    const size_t bytes = sizeof(T) * n;
    std::memcpy(out, d_.data() + off_, bytes); /* little endian hosts */
    off_ += bytes;
    return true;
  }
  size_t Left() const { return d_.size() - off_; }

 private:
  std::string d_;
  size_t off_ = 0;
};

}  // namespace

float NgramScorer::Table::Find(uint32_t key, float* second) const {
  const auto it = std::lower_bound(keys.begin(), keys.end(), key);
  if (it == keys.end() || *it != key) {
    if (second) *second = 0.f;
    return 0.f;
  }
  const size_t i = static_cast<size_t>(it - keys.begin());
  if (second) *second = b.empty() ? 0.f : b[i];
  return a[i];
}

bool NgramScorer::Load(const std::string& path, std::string* err) {
  std::string data;
  if (!ReadModelFile(path, &data, err)) return false;
  bytes_ = data.size();
  if (data.size() < 8 || data.compare(0, 8, "SBNGRAM1") != 0) {
    if (err) *err = "not an SBNGRAM1 file: " + path;
    return false;
  }
  Reader r(data.substr(8));
  uint32_t hdr[2];
  if (!r.Get(hdr, 2) || hdr[0] < 1 || hdr[0] > 12 || !r.Get(&total1_)) {
    if (err) *err = "bad n-gram header: " + path;
    return false;
  }
  const int32_t order = static_cast<int32_t>(hdr[0]);
  vocab_ = hdr[1];
  discount_.assign(order + 1, 0.0);
  if (!r.Get(discount_.data() + 1, order)) {
    if (err) *err = "truncated n-gram file: " + path;
    return false;
  }
  grams_.assign(order + 1, {});
  hists_.assign(order + 1, {});
  auto table = [&](Table* t, bool hist) {
    uint32_t n = 0;
    if (!r.Get(&n)) return false;
    if (n > r.Left() / (sizeof(t->keys[0]) + 2 * (hist ? 2 : 1))) return false; /* before allocating by a damaged count */
    t->keys.resize(n);
    std::vector<uint16_t> q(n);
    if (!r.Get(t->keys.data(), n) || !r.Get(q.data(), n)) return false;
    t->a.resize(n);
    for (uint32_t i = 0; i < n; ++i) t->a[i] = Dq(q[i]);
    if (hist) {
      if (!r.Get(q.data(), n)) return false;
      t->b.resize(n);
      for (uint32_t i = 0; i < n; ++i) t->b[i] = Dq(q[i]);
    }
    return true;
  };
  for (int32_t k = 1; k <= order; ++k) {
    if (!table(&grams_[k], false) || (k >= 2 && !table(&hists_[k], true))) {
      if (err) *err = "truncated n-gram file: " + path;
      return false;
    }
  }
  order_ = order;
  return true;
}

double NgramScorer::Prob(const std::u32string& s, size_t i) const {
  /* forward hashes of the k-grams ending at i and of their histories
   * (h_k(i) = Mix(h_{k-1}(i-1), c_i, k), as in training) */
  uint64_t gram[13] = {0}, hist[13] = {0};
  uint64_t prev[13] = {0}, cur[13] = {0};
  const size_t start = i + 1 >= static_cast<size_t>(order_) ? i + 1 - order_ : 0;
  int32_t avail = 0;
  for (size_t p = start; p <= i; ++p) {
    ++avail;
    for (int32_t k = 1; k <= avail; ++k) cur[k] = Mix(prev[k - 1], s[p], static_cast<uint64_t>(k));
    if (p == i)
      for (int32_t k = 1; k <= avail; ++k) {
        gram[k] = cur[k];
        hist[k] = prev[k - 1];
      }
    std::memcpy(prev, cur, sizeof(prev));
  }
  double p = (grams_[1].Find(static_cast<uint32_t>(gram[1] >> 32)) + 0.5) / (total1_ + 0.5 * vocab_);
  for (int32_t k = 2; k <= avail; ++k) {
    float nk = 0.f;
    const double hc = hists_[k].Find(static_cast<uint32_t>(hist[k] >> 32), &nk);
    if (hc <= 0.0) break;
    const double d = discount_[k];
    const double ck = grams_[k].Find(static_cast<uint32_t>(gram[k] >> 32));
    p = std::max(ck - d, 0.0) / hc + d * std::max<double>(nk, 1.0) / hc * p;
  }
  return std::max(p, 1e-12);
}

double NgramScorer::LogLikU32(const std::u32string& s, size_t start) const {
  double total = 0.0;
  for (size_t i = start; i < s.size(); ++i) total += std::log(Prob(s, i));
  return total;
}

std::vector<double> NgramScorer::Surprisal(const std::string& text) const {
  std::vector<double> out;
  if (!Loaded()) return out;
  std::u32string s;
  s.push_back(kBos);
  s += Utf8ToU32(text);
  out.reserve(s.size() - 1);
  for (size_t i = 1; i < s.size(); ++i) out.push_back(-std::log(Prob(s, i)));
  return out;
}

double NgramScorer::LogLikAfter(const std::string& prefix, const std::string& text) {
  if (!Loaded()) return std::numeric_limits<double>::quiet_NaN();
  const std::u32string p = Utf8ToU32(prefix);
  /* only the last order-1 chars of the prefix matter */
  const size_t keep = std::min<size_t>(p.size(), static_cast<size_t>(order_));
  std::u32string s;
  s.push_back(kBos);
  if (keep < p.size()) s.clear(); /* the sentence start is out of reach: no BOS */
  s += p.substr(p.size() - keep);
  const size_t start = s.size();
  s += Utf8ToU32(text);
  return LogLikU32(s, start);
}

}  // namespace sherpa_embed_asr
