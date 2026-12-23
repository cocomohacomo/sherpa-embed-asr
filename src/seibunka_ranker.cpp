/**
 * @file seibunka_ranker.cpp
 * @brief 正文化 candidate ranker (BiGRU), python reference
 *        scripts/export_seibunka_ranker.py RankerNumpy.
 */
#include "sherpa_embed_asr/seibunka_ranker.hpp"
#include "dense.hpp"
#include "file_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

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
  std::string d;
  if (!ReadModelFile(path, &d, err)) return false;
  size_t off = 8;
  auto get = [&](void* dst, size_t n) {
    if (off > d.size() || n > d.size() - off) return false;
    std::memcpy(dst, d.data() + off, n);
    off += n;
    return true;
  };
  uint32_t dims[4];
  if (d.size() < 8 || d.compare(0, 8, "SBRANK01") != 0 || !get(dims, 16) || dims[0] <= static_cast<uint32_t>(kUnk) ||
      !dims[1] || !dims[2] || dims[2] > 1024 || dims[3] > 4096) {
    if (err) *err = "not an SBRANK01 file: " + path;
    return false;
  }
  const uint32_t V = dims[0], E = dims[1], H = dims[2];
  auto truncated = [&] {
    if (err) *err = "truncated SBRANK01 file: " + path;
    return false;
  };
  h_ = 0; /* not loaded until everything is */
  if (V > (d.size() - off) / 4) return truncated(); /* before allocating by a damaged count */
  std::vector<uint32_t> cps(V);
  if (!get(cps.data(), size_t{4} * V)) return truncated();
  stoi_.clear();
  for (uint32_t i = 0; i < V; ++i)
    if (cps[i]) stoi_.emplace_back(static_cast<char32_t>(cps[i]), static_cast<int32_t>(i));
  std::sort(stoi_.begin(), stoi_.end());
  auto half = [&](std::vector<float>* v, uint64_t n) {
    if (n > (d.size() - off) / 2) return false;
    std::vector<uint16_t> h(static_cast<size_t>(n));
    if (!get(h.data(), 2 * n)) return false;
    v->resize(n);
    for (size_t i = 0; i < n; ++i) (*v)[i] = Half(h[i]);
    return true;
  };
  bool ok = half(&emb_, static_cast<uint64_t>(V) * E);
  for (int dir = 0; dir < 2 && ok; ++dir)
    ok = half(&wih_[dir], uint64_t{3} * H * E) && half(&whh_[dir], uint64_t{3} * H * H) && half(&bih_[dir], 3u * H) &&
         half(&bhh_[dir], 3u * H);
  ok = ok && half(&w1_, static_cast<size_t>(H) * 4 * H) && half(&b1_, H) && half(&w2_, H) && half(&b2_, 1);
  if (!ok) return truncated();
  for (int dir = 0; dir < 2; ++dir) { /* column-major for AddMatVec */
    ToColumns(&wih_[dir], 1, size_t{3} * H, E);
    ToColumns(&whh_[dir], 1, size_t{3} * H, H);
  }
  ToColumns(&w1_, 1, H, size_t{4} * H);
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

void SeibunkaRanker::Step(int32_t id, int dir, State* st) const {
  const size_t H = h_, E = e_;
  std::vector<float>&gi = st->gi, &gh = st->gh, &h = st->h;
  std::copy(bih_[dir].begin(), bih_[dir].end(), gi.begin());
  std::copy(bhh_[dir].begin(), bhh_[dir].end(), gh.begin());
  AddMatVec(wih_[dir].data(), 3 * H, emb_.data() + static_cast<size_t>(id) * E, E, gi.data());
  AddMatVec(whh_[dir].data(), 3 * H, h.data(), H, gh.data());
  for (size_t j = 0; j < H; ++j) {
    const float rg = 1.f / (1.f + std::exp(-(gi[j] + gh[j])));
    const float z = 1.f / (1.f + std::exp(-(gi[H + j] + gh[H + j])));
    const float nn = std::tanh(gi[2 * H + j] + rg * gh[2 * H + j]);
    h[j] = (1.f - z) * nn + z * h[j];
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
  /* The score reads four states only: forward and backward at the two
   * separators. What the candidates share is run once: forward up to the first
   * separator (the left context), backward down to the second one (the right
   * context; again when the candidate length, so the padding, changes). */
  const size_t s1 = ctx_;
  State shared_fw(H), shared_bw(H), st(H);
  for (size_t t = 0; t <= s1; ++t) Step(seqs[0][t], 0, &shared_fw);
  size_t bw_len = std::u32string::npos;
  std::vector<float> feat(4 * H), act(H);
  for (size_t i = 0; i < cands.size(); ++i) {
    std::vector<int32_t>& s = seqs[i];
    s.resize(T, kPad); /* the candidates of one span share a length (as in training batches) */
    const size_t s2 = ctx_ + 1 + cands[i].size();
    if (cands[i].size() != bw_len) {
      std::fill(shared_bw.h.begin(), shared_bw.h.end(), 0.f);
      for (size_t t = T; t-- > s2;) Step(s[t], 1, &shared_bw);
      bw_len = cands[i].size();
    }
    std::copy(shared_fw.h.begin(), shared_fw.h.end(), feat.begin());
    st.h = shared_fw.h;
    for (size_t t = s1 + 1; t <= s2; ++t) Step(s[t], 0, &st);
    std::copy(st.h.begin(), st.h.end(), feat.begin() + static_cast<std::ptrdiff_t>(2 * H));
    std::copy(shared_bw.h.begin(), shared_bw.h.end(), feat.begin() + static_cast<std::ptrdiff_t>(3 * H));
    st.h = shared_bw.h;
    for (size_t t = s2; t-- > s1;) Step(s[t], 1, &st);
    std::copy(st.h.begin(), st.h.end(), feat.begin() + static_cast<std::ptrdiff_t>(H));
    double score = b2_[0];
    std::copy(b1_.begin(), b1_.end(), act.begin());
    AddMatVec(w1_.data(), H, feat.data(), 4 * H, act.data());
    for (size_t j = 0; j < H; ++j) score += static_cast<double>(w2_[j]) * std::tanh(act[j]);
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
