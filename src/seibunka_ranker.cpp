/**
 * @file seibunka_ranker.cpp
 * @brief 正文化 candidate ranker (BiGRU), python reference
 *        scripts/export_seibunka_ranker.py RankerNumpy.
 */
#include "sherpa_embed_asr/seibunka_ranker.hpp"
#include "path_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>

namespace sherpa_embed_asr {
namespace {

float Half(uint16_t h) {
  const uint32_t sign = (h & 0x8000u) << 16, exp = (h >> 10) & 0x1fu, man = h & 0x3ffu;
  uint32_t bits;
  if (exp == 0) {
    if (man == 0) {
      bits = sign;
    } else { /* subnormal */
      int e = -1;
      uint32_t m = man;
      do {
        ++e;
        m <<= 1;
      } while (!(m & 0x400u));
      bits = sign | static_cast<uint32_t>(127 - 15 - e) << 23 | (m & 0x3ffu) << 13;
    }
  } else if (exp == 31) {
    bits = sign | 0x7f800000u | man << 13;
  } else {
    bits = sign | (exp + 112) << 23 | man << 13;
  }
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

constexpr int32_t kPad = 0, kSep = 1, kUnk = 2;

}  // namespace

bool SeibunkaRanker::Load(const std::string& path, std::string* err) {
  std::ifstream in(FsPath(path), std::ios::binary);
  if (!in) {
    if (err) *err = "cannot open " + path;
    return false;
  }
  const std::string d((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  size_t off = 8;
  auto get = [&](void* dst, size_t n) {
    if (off + n > d.size()) return false;
    std::memcpy(dst, d.data() + off, n);
    off += n;
    return true;
  };
  uint32_t dims[4];
  if (d.size() < 8 || d.compare(0, 8, "SBRANK01") != 0 || !get(dims, 16) || !dims[0] || !dims[1] || !dims[2] ||
      dims[2] > 1024) {
    if (err) *err = "not an SBRANK01 file: " + path;
    return false;
  }
  const uint32_t V = dims[0], E = dims[1], H = dims[2];
  std::vector<uint32_t> cps(V);
  if (!get(cps.data(), 4 * V)) return false;
  stoi_.clear();
  for (uint32_t i = 0; i < V; ++i)
    if (cps[i]) stoi_.emplace_back(static_cast<char32_t>(cps[i]), static_cast<int32_t>(i));
  std::sort(stoi_.begin(), stoi_.end());
  auto half = [&](std::vector<float>* v, size_t n) {
    std::vector<uint16_t> h(n);
    if (!get(h.data(), 2 * n)) return false;
    v->resize(n);
    for (size_t i = 0; i < n; ++i) (*v)[i] = Half(h[i]);
    return true;
  };
  bool ok = half(&emb_, static_cast<size_t>(V) * E);
  for (int dir = 0; dir < 2 && ok; ++dir)
    ok = half(&wih_[dir], 3u * H * E) && half(&whh_[dir], 3u * H * H) && half(&bih_[dir], 3u * H) &&
         half(&bhh_[dir], 3u * H);
  ok = ok && half(&w1_, static_cast<size_t>(H) * 4 * H) && half(&b1_, H) && half(&w2_, H) && half(&b2_, 1);
  if (!ok) {
    if (err) *err = "truncated SBRANK01 file: " + path;
    return false;
  }
  v_ = V;
  e_ = E;
  ctx_ = dims[3];
  h_ = H;
  return true;
}

int32_t SeibunkaRanker::Id(char32_t c) const {
  const auto it = std::lower_bound(stoi_.begin(), stoi_.end(), std::make_pair(c, int32_t(-1)));
  return it != stoi_.end() && it->first == c ? it->second : kUnk;
}

void SeibunkaRanker::Run(const std::vector<int32_t>& ids, int dir, std::vector<float>* out) const {
  const size_t n = ids.size(), H = h_, E = e_;
  out->assign(n * H, 0.f);
  std::vector<float> h(H, 0.f), gi(3 * H), gh(3 * H);
  const float* W = wih_[dir].data();
  const float* R = whh_[dir].data();
  for (size_t k = 0; k < n; ++k) {
    const size_t t = dir == 0 ? k : n - 1 - k;
    const float* x = emb_.data() + static_cast<size_t>(ids[t]) * E;
    for (size_t r = 0; r < 3 * H; ++r) {
      float a = bih_[dir][r], b = bhh_[dir][r];
      const float* wr = W + r * E;
      for (size_t c = 0; c < E; ++c) a += wr[c] * x[c];
      const float* rr = R + r * H;
      for (size_t c = 0; c < H; ++c) b += rr[c] * h[c];
      gi[r] = a;
      gh[r] = b;
    }
    for (size_t j = 0; j < H; ++j) {
      const float rg = 1.f / (1.f + std::exp(-(gi[j] + gh[j])));
      const float z = 1.f / (1.f + std::exp(-(gi[H + j] + gh[H + j])));
      const float nn = std::tanh(gi[2 * H + j] + rg * gh[2 * H + j]);
      h[j] = (1.f - z) * nn + z * h[j];
    }
    std::copy(h.begin(), h.end(), out->begin() + static_cast<std::ptrdiff_t>(t * H));
  }
}

std::vector<double> SeibunkaRanker::Score(const std::u32string& left, const std::vector<std::u32string>& cands,
                                          const std::u32string& right) const {
  std::vector<double> out;
  if (!Loaded() || cands.empty()) return out;
  const size_t H = h_;
  const std::u32string l = left.size() > ctx_ ? left.substr(left.size() - ctx_) : left;
  const std::u32string r = right.substr(0, ctx_);
  std::vector<std::vector<int32_t>> seqs;
  size_t T = 0;
  for (const std::u32string& c : cands) {
    std::vector<int32_t> s(ctx_ - l.size(), kPad);
    for (char32_t ch : l) s.push_back(Id(ch));
    s.push_back(kSep);
    for (char32_t ch : c) s.push_back(Id(ch));
    s.push_back(kSep);
    for (char32_t ch : r) s.push_back(Id(ch));
    T = std::max(T, s.size());
    seqs.push_back(std::move(s));
  }
  std::vector<float> fw, bw, feat(4 * H), z(H);
  for (size_t i = 0; i < cands.size(); ++i) {
    std::vector<int32_t>& s = seqs[i];
    s.resize(T, kPad); /* the candidates of one span share a length (as in training batches) */
    Run(s, 0, &fw);
    Run(s, 1, &bw);
    const size_t s1 = ctx_, s2 = ctx_ + 1 + cands[i].size();
    std::copy_n(fw.begin() + static_cast<std::ptrdiff_t>(s1 * H), H, feat.begin());
    std::copy_n(bw.begin() + static_cast<std::ptrdiff_t>(s1 * H), H, feat.begin() + static_cast<std::ptrdiff_t>(H));
    std::copy_n(fw.begin() + static_cast<std::ptrdiff_t>(s2 * H), H, feat.begin() + static_cast<std::ptrdiff_t>(2 * H));
    std::copy_n(bw.begin() + static_cast<std::ptrdiff_t>(s2 * H), H, feat.begin() + static_cast<std::ptrdiff_t>(3 * H));
    double score = b2_[0];
    for (size_t j = 0; j < H; ++j) {
      float a = b1_[j];
      const float* w = w1_.data() + j * 4 * H;
      for (size_t c = 0; c < 4 * H; ++c) a += w[c] * feat[c];
      score += static_cast<double>(w2_[j]) * std::tanh(a);
    }
    out.push_back(score);
  }
  const double m = *std::max_element(out.begin(), out.end());
  double sum = 0.0;
  for (double x : out) sum += std::exp(x - m);
  const double lse = m + std::log(sum);
  for (double& x : out) x -= lse;
  return out;
}

}  // namespace sherpa_embed_asr
