/**
 * @file punct_loglinear.cpp
 * @brief Hashed-feature log-linear punctuation (python punct_model.LogLinearPunct).
 *
 * Feature strings, hashing and decoding are mirrored byte-for-byte by the
 * python reference; python/tests/test_phase18_punct.py checks parity.
 */
#include "sherpa_embed_asr/punct_loglinear.hpp"
#include "dense.hpp"
#include "file_io.hpp"
#include "path_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <sstream>

#include "sherpa_embed_asr/textpost.hpp"

namespace sherpa_embed_asr {
namespace {

bool IsComma(char32_t c) { return c == U'、' || c == U'，' || c == U','; }
bool IsPeriod(char32_t c) { return c == U'。' || c == U'．' || c == U'.' || c == U'！' || c == U'!'; }
bool IsQuestion(char32_t c) { return c == U'？' || c == U'?'; }
/* python _STRIP + whitespace */
bool IsDropped(char32_t c) {
  static const std::u32string k = U"、。，,．.！!？?「」『』・…　 \t\r\n";
  return k.find(c) != std::u32string::npos;
}

char Cls(char32_t c) {
  if (c == U'^') return '^';
  if (c == U'$') return '$';
  if (c >= 0x3041 && c <= 0x3096) return 'H';
  if ((c >= 0x30A1 && c <= 0x30FA) || c == 0x30FC) return 'K';
  if ((c >= 0x4E00 && c <= 0x9FFF) || c == U'々' || c == U'〆' || c == U'ヶ') return 'C';
  if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= 0xFF21 && c <= 0xFF3A) ||
      (c >= 0xFF41 && c <= 0xFF5A))
    return 'A';
  if ((c >= '0' && c <= '9') || (c >= 0xFF10 && c <= 0xFF19)) return 'D';
  return 'O';
}

std::u32string LeftK(const std::u32string& s, size_t end, size_t k) {
  /* last k chars of s[0:end], '^'-padded in front */
  std::u32string out;
  if (end < k) out.assign(k - end, U'^');
  out += s.substr(end > k ? end - k : 0, std::min(end, k));
  return out;
}

std::u32string RightK(const std::u32string& s, size_t start, size_t k) {
  std::u32string out = start < s.size() ? s.substr(start, k) : std::u32string();
  if (out.size() < k) out.append(k - out.size(), U'$');
  return out;
}

std::string ClsStr(const std::u32string& s) {
  std::string out;
  for (char32_t c : s) out.push_back(Cls(c));
  return out;
}

void Softmax(const float* z, int k, double* lp) {
  double m = z[0];
  for (int i = 1; i < k; ++i) m = std::max(m, static_cast<double>(z[i]));
  double s = 0.0;
  for (int i = 0; i < k; ++i) s += std::exp(z[i] - m);
  const double ls = m + std::log(s);
  for (int i = 0; i < k; ++i) lp[i] = z[i] - ls;
}

}  // namespace

uint32_t LogLinearPunct::Hash(const std::string& feature, uint32_t buckets) {
  uint32_t h = 2166136261u;
  for (unsigned char c : feature) {
    h ^= c;
    h *= 16777619u;
  }
  return h & (buckets - 1);
}

namespace {
/* IEEE half <-> float (round to nearest even), exact both ways on load. */
uint16_t ToHalf(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((x >> 23) & 0xFF) - 127 + 15;
  uint32_t mant = x & 0x7FFFFFu;
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu); /* clamp to max */
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x800000u;
    const int shift = 14 - exp;
    uint32_t half = mant >> shift;
    const uint32_t rem = mant & ((1u << shift) - 1), mid = 1u << (shift - 1);
    if (rem > mid || (rem == mid && (half & 1u))) ++half;
    return static_cast<uint16_t>(sign | half);
  }
  uint32_t half = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
  const uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;
  return static_cast<uint16_t>(sign | half);
}

float FromHalf(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu, mant = h & 0x3FFu;
  uint32_t x;
  if (exp == 0) {
    if (mant == 0) {
      x = sign;
    } else { /* subnormal */
      int e = -1;
      uint32_t m = mant;
      do {
        ++e;
        m <<= 1;
      } while ((m & 0x400u) == 0);
      x = sign | (static_cast<uint32_t>(127 - 15 - e) << 23) | ((m & 0x3FFu) << 13);
    }
  } else if (exp == 31) {
    x = sign | 0x7F800000u | (mant << 13);
  } else {
    x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &x, 4);
  return f;
}
}  // namespace

void LogLinearPunct::Boundaries(const std::u32string& text, std::u32string* plain,
                                std::vector<int>* labels) {
  plain->clear();
  labels->clear();
  for (char32_t c : text) {
    if (IsDropped(c)) {
      if (!labels->empty()) {
        int& l = labels->back();
        if (IsQuestion(c)) l = 3;
        else if (IsPeriod(c)) l = std::max(l == 3 ? 3 : 2, l);
        else if (IsComma(c)) l = std::max(l, 1);
      }
      continue;
    }
    plain->push_back(c);
    labels->push_back(0);
  }
}

void LogLinearPunct::InnerFeatures(const std::u32string& s, size_t i, std::vector<uint32_t>* out) const {
  out->clear();
  const size_t e = i + 1;
  const std::u32string l1 = LeftK(s, e, 1), l2 = LeftK(s, e, 2), l3 = LeftK(s, e, 3), l4 = LeftK(s, e, 4);
  const std::u32string r1 = RightK(s, e, 1), r2 = RightK(s, e, 2), r3 = RightK(s, e, 3);
  const std::string L1 = U32ToUtf8(l1), L2 = U32ToUtf8(l2), L3 = U32ToUtf8(l3), L4 = U32ToUtf8(l4);
  const std::string R1 = U32ToUtf8(r1), R2 = U32ToUtf8(r2), R3 = U32ToUtf8(r3);
  const size_t n = s.size();
  const std::string feats[] = {
      "b",
      "l1=" + L1, "l2=" + L2, "l3=" + L3, "l4=" + L4,
      "r1=" + R1, "r2=" + R2, "r3=" + R3,
      "l1r1=" + L1 + "|" + R1, "l2r1=" + L2 + "|" + R1, "l1r2=" + L1 + "|" + R2,
      "l2r2=" + L2 + "|" + R2, "l3r1=" + L3 + "|" + R1,
      "t=" + ClsStr(l3) + "|" + ClsStr(r2),
      "p=" + std::to_string(std::min<size_t>(e, 8)),
      "q=" + std::to_string(std::min<size_t>(n - e, 8)),
  };
  for (const auto& f : feats) out->push_back(Hash(f, buckets_));
}

void LogLinearPunct::EndFeatures(const std::u32string& s, std::vector<uint32_t>* out) const {
  out->clear();
  const size_t n = s.size();
  const std::string feats[] = {
      "Eb",
      "e1=" + U32ToUtf8(LeftK(s, n, 1)), "e2=" + U32ToUtf8(LeftK(s, n, 2)),
      "e3=" + U32ToUtf8(LeftK(s, n, 3)), "e4=" + U32ToUtf8(LeftK(s, n, 4)),
      "e5=" + U32ToUtf8(LeftK(s, n, 5)),
      "et=" + ClsStr(LeftK(s, n, 4)),
      "en=" + std::to_string(std::min<size_t>(n, 12)),
  };
  for (const auto& f : feats) out->push_back(Hash(f, buckets_));
}

void LogLinearPunct::GruRun(const std::u32string& s, std::vector<float>* fw, std::vector<float>* bw,
                            bool backward) const {
  const Gru& g = gru_;
  const size_t n = s.size(), H = g.H, E = g.E;
  std::vector<float> x(n * E);
  for (size_t t = 0; t < n; ++t) {
    const auto it = std::lower_bound(g.stoi.begin(), g.stoi.end(), std::make_pair(s[t], int32_t(-1)));
    const int32_t id = it != g.stoi.end() && it->first == s[t] ? it->second : 1; /* <unk> */
    std::copy_n(g.emb.begin() + static_cast<size_t>(id) * E, E, x.begin() + t * E);
  }
  std::vector<float> gx(3 * H), gh(3 * H), h(H);
  for (int d = 0; d < (backward ? 2 : 1); ++d) {
    std::vector<float>* out = d == 0 ? fw : bw;
    out->assign(n * H, 0.f);
    const float* W = g.W.data() + static_cast<size_t>(d) * 3 * H * E;
    const float* R = g.R.data() + static_cast<size_t>(d) * 3 * H * H;
    const float* Wb = g.B.data() + static_cast<size_t>(d) * 6 * H;
    const float* Rb = Wb + 3 * H;
    std::fill(h.begin(), h.end(), 0.f);
    for (size_t k = 0; k < n; ++k) {
      const size_t t = d == 0 ? k : n - 1 - k;
      std::copy_n(Wb, 3 * H, gx.begin());
      std::copy_n(Rb, 3 * H, gh.begin());
      AddMatVec(W, 3 * H, x.data() + t * E, E, gx.data());
      AddMatVec(R, 3 * H, h.data(), H, gh.data());
      for (size_t j = 0; j < H; ++j) {
        const float z = 1.f / (1.f + std::exp(-(gx[j] + gh[j])));
        const float rg = 1.f / (1.f + std::exp(-(gx[H + j] + gh[H + j])));
        const float nn = std::tanh(gx[2 * H + j] + rg * gh[2 * H + j]);
        h[j] = (1.f - z) * nn + z * h[j];
      }
      std::copy(h.begin(), h.end(), out->begin() + t * H);
    }
  }
}

void LogLinearPunct::Scores(const std::u32string& s, std::vector<double>* inner, std::vector<double>* end) const {
  const size_t n = s.size();
  inner->assign(n * kInner, 0.0);
  end->assign(n * kEnd, 0.0);
  if (!IsGru()) {
    for (size_t i = 0; i + 1 < n; ++i) Inner(s, i, inner->data() + i * kInner);
    if (n) End(s, end->data() + (n - 1) * kEnd);
    return;
  }
  const size_t H = gru_.H;
  std::vector<float> fw, bw;
  GruRun(s, &fw, &bw, true);
  for (size_t i = 0; i < n; ++i) {
    float z[kInner], e[kEnd];
    for (int k = 0; k < kInner; ++k) {
      float a = gru_.ib[k];
      for (size_t j = 0; j < H; ++j) a += fw[i * H + j] * gru_.iw[j * kInner + k];
      if (i + 1 < n)
        for (size_t j = 0; j < H; ++j) a += bw[(i + 1) * H + j] * gru_.iw[(H + j) * kInner + k];
      z[k] = a;
    }
    for (int k = 0; k < kEnd; ++k) {
      float a = gru_.eb[k];
      for (size_t j = 0; j < H; ++j) a += fw[i * H + j] * gru_.ew[j * kEnd + k];
      e[k] = a;
    }
    Softmax(z, kInner, inner->data() + i * kInner);
    Softmax(e, kEnd, end->data() + i * kEnd);
  }
}

void LogLinearPunct::Inner(const std::u32string& s, size_t i, double lp[kInner]) const {
  if (IsGru()) {
    std::vector<double> in, en;
    Scores(s, &in, &en);
    std::copy_n(in.begin() + i * kInner, kInner, lp);
    return;
  }
  std::vector<uint32_t> f;
  InnerFeatures(s, i, &f);
  float z[kInner] = {0, 0, 0, 0};
  for (uint32_t h : f)
    for (int k = 0; k < kInner; ++k) z[k] += inner_[static_cast<size_t>(h) * kInner + k];
  Softmax(z, kInner, lp);
}

void LogLinearPunct::End(const std::u32string& s, double lp[kEnd]) const {
  if (IsGru()) {
    /* the end head reads the forward state only: no backward pass */
    const size_t n = s.size(), H = gru_.H;
    if (n == 0) {
      lp[0] = lp[1] = lp[2] = std::log(1.0 / 3);
      return;
    }
    std::vector<float> fw;
    GruRun(s, &fw, nullptr, false);
    float e[kEnd];
    for (int k = 0; k < kEnd; ++k) {
      float a = gru_.eb[k];
      for (size_t j = 0; j < H; ++j) a += fw[(n - 1) * H + j] * gru_.ew[j * kEnd + k];
      e[k] = a;
    }
    Softmax(e, kEnd, lp);
    return;
  }
  std::vector<uint32_t> f;
  EndFeatures(s, &f);
  float z[kEnd] = {0, 0, 0};
  for (uint32_t h : f)
    for (int k = 0; k < kEnd; ++k) z[k] += end_[static_cast<size_t>(h) * kEnd + k];
  Softmax(z, kEnd, lp);
}

double LogLinearPunct::EndProbability(const std::u32string& s) const {
  double lp[kEnd];
  End(s, lp);
  return std::exp(lp[0]) + std::exp(lp[1]);
}

std::u32string LogLinearPunct::Punctuate(const std::u32string& plain, const std::vector<float>& times,
                                         const LogLinearPunctParams& p, bool final_mark, bool cut) const {
  std::vector<double> inner, end;
  Scores(plain, &inner, &end);
  return Decide(plain, times, p, final_mark, cut, inner, plain.empty() ? nullptr : end.data() + (plain.size() - 1) * kEnd);
}

std::u32string LogLinearPunct::Decide(const std::u32string& plain, const std::vector<float>& times,
                                      const LogLinearPunctParams& p, bool final_mark, bool cut,
                                      const std::vector<double>& inner, const double* end) {
  std::u32string out;
  const int n = static_cast<int>(plain.size());
  int last = -10;
  for (int i = 0; i < n; ++i) {
    out.push_back(plain[static_cast<size_t>(i)]);
    if (i >= n - 1) break;
    if (i < 1 || n - 1 - i < p.min_gap || i - last < p.min_gap) continue;
    const double* lp = inner.data() + static_cast<size_t>(i) * kInner;
    double gap = 0.0;
    if (!times.empty() && static_cast<size_t>(i) + 1 < times.size())
      gap = static_cast<double>(times[static_cast<size_t>(i) + 1]) - static_cast<double>(times[static_cast<size_t>(i)]);
    const double lo_c = lp[1] - lp[0] + p.pause_weight * std::max(0.0, gap - p.pause_floor);
    const double bonus = p.period_pause_weight * std::max(0.0, gap - p.period_pause_floor);
    const double lo_p = lp[2] - lp[0] + bonus;
    const double lo_q = lp[3] - lp[0] + bonus + p.question_bias;
    if (std::max(lo_p, lo_q) - bonus > p.period_min_logodds && std::max(lo_p, lo_q) > p.period_threshold) {
      out.push_back(lo_q > lo_p ? U'？' : U'。');
      last = i;
    } else if (lo_c > p.comma_threshold) {
      out.push_back(U'、');
      last = i;
    }
  }
  if (!final_mark || n == 0 || !end) return out;
  const double* le = end;
  const double m = std::max(le[0], le[1]);
  const double lend = m + std::log(std::exp(le[0] - m) + std::exp(le[1] - m));
  /* python textpost._QUESTION_TAIL: every alternative ends in か / かな / かしら */
  auto ends = [&](const std::u32string& suf) {
    return plain.size() >= suf.size() && plain.compare(plain.size() - suf.size(), suf.size(), suf) == 0;
  };
  const bool rule_q = ends(U"か") || ends(U"かな") || ends(U"かしら");
  /* python LogLinearPunct.punctuate(cut=True): mid-sentence commit cut */
  if (cut && lend - le[2] <= p.cut_end_threshold) return out;
  if (!cut && p.final_comma && le[2] - lend > p.final_cont_threshold) out.push_back(U'、');
  else if (le[1] - le[0] > p.final_question_threshold || rule_q) out.push_back(U'？');
  else out.push_back(U'。');
  return out;
}

void LogLinearPunct::ApplyGruParams(LogLinearPunctParams* p) const {
  if (!IsGru()) return;
  p->comma_threshold = gru_.params[0];
  p->period_threshold = gru_.params[1];
  p->pause_weight = gru_.params[2];
  p->period_pause_weight = gru_.params[3];
  p->question_bias = gru_.params[4];
  p->final_cont_threshold = gru_.params[5];
  p->final_question_threshold = gru_.params[6];
}

bool LogLinearPunct::LoadGru(const std::string& path, std::string* error) {
  std::string data;
  if (!ReadModelFile(path, &data, error)) return false;
  return LoadGruBytes(data, path, error);
}

bool LogLinearPunct::LoadGruBytes(const std::string& data, const std::string& path, std::string* error) {
  size_t off = 8;
  auto get = [&](void* dst, size_t bytes) {
    if (off > data.size() || bytes > data.size() - off) return false;
    std::memcpy(dst, data.data() + off, bytes);
    off += bytes;
    return true;
  };
  Gru g;
  uint32_t dims[3];
  /* V > 1: id 1 is <unk>. The counts are checked against the bytes that are
   * there before anything is allocated (a damaged file asked for gigabytes). */
  if (!get(dims, 12) || dims[0] < 2 || dims[1] == 0 || dims[2] == 0 || dims[2] > 4096 ||
      dims[0] > (data.size() - off) / 4) {
    if (error) *error = "bad BiGRU punctuation model: " + path;
    return false;
  }
  g.V = dims[0];
  g.E = dims[1];
  g.H = 0;
  const size_t H = dims[2];
  std::vector<uint32_t> cps(g.V);
  if (!get(cps.data(), 4 * cps.size()) || !get(g.params, sizeof(g.params))) {
    if (error) *error = "truncated BiGRU punctuation model: " + path;
    return false;
  }
  for (uint32_t i = 0; i < g.V; ++i)
    if (cps[i]) g.stoi.emplace_back(static_cast<char32_t>(cps[i]), static_cast<int32_t>(i));
  std::sort(g.stoi.begin(), g.stoi.end());
  auto half = [&](std::vector<float>* v, uint64_t count) {
    if (count > (data.size() - off) / 2) return false;
    std::vector<uint16_t> h(static_cast<size_t>(count));
    if (!get(h.data(), 2 * count)) return false;
    v->resize(count);
    for (size_t i = 0; i < count; ++i) (*v)[i] = FromHalf(h[i]);
    return true;
  };
  if (!half(&g.emb, static_cast<uint64_t>(g.V) * g.E) || !half(&g.W, uint64_t{6} * H * g.E) || !half(&g.R, 2 * 3 * H * H) ||
      !half(&g.B, 2 * 6 * H) || !half(&g.iw, 2 * H * kInner) || !half(&g.ib, kInner) || !half(&g.ew, H * kEnd) ||
      !half(&g.eb, kEnd)) {
    if (error) *error = "truncated BiGRU punctuation model: " + path;
    return false;
  }
  ToColumns(&g.W, 2, 3 * H, g.E); /* column-major for AddMatVec */
  ToColumns(&g.R, 2, 3 * H, H);
  g.H = static_cast<uint32_t>(H);
  gru_ = std::move(g);
  loaded_ = true;
  return true;
}

bool LogLinearPunct::Load(const std::string& path, std::string* error) {
  std::string data;
  if (!ReadModelFile(path, &data, error)) return false;
  return LoadBytes(data, path, error);
}

bool LogLinearPunct::LoadBytes(const std::string& data, const std::string& path, std::string* error) {
  if (data.compare(0, 8, "PUNCTGR1") == 0) return LoadGruBytes(data, path, error);
  std::istringstream in(data, std::ios::binary);
  char magic[8] = {0};
  uint32_t b = 0;
  if (!in || !in.read(magic, 8) || std::memcmp(magic, "PUNCTLL1", 8) != 0 ||
      !in.read(reinterpret_cast<char*>(&b), 4) || b == 0 || (b & (b - 1)) != 0 ||
      b > data.size() / (2 * (kInner + kEnd))) {
    if (error) *error = "not a loglinear punctuation model: " + path;
    return false;
  }
  std::vector<uint16_t> hi(static_cast<size_t>(b) * kInner), he(static_cast<size_t>(b) * kEnd);
  if (!in.read(reinterpret_cast<char*>(hi.data()), static_cast<std::streamsize>(hi.size() * 2)) ||
      !in.read(reinterpret_cast<char*>(he.data()), static_cast<std::streamsize>(he.size() * 2))) {
    if (error) *error = "truncated punctuation model: " + path;
    return false;
  }
  buckets_ = b;
  inner_.resize(hi.size());
  end_.resize(he.size());
  for (size_t i = 0; i < hi.size(); ++i) inner_[i] = FromHalf(hi[i]);
  for (size_t i = 0; i < he.size(); ++i) end_[i] = FromHalf(he[i]);
  loaded_ = true;
  return true;
}

bool LogLinearPunct::Save(const std::string& path) const {
  std::ofstream out(FsPath(path), std::ios::binary);
  if (!out) return false;
  out.write("PUNCTLL1", 8);
  out.write(reinterpret_cast<const char*>(&buckets_), 4);
  for (float x : inner_) {
    const uint16_t h = ToHalf(x);
    out.write(reinterpret_cast<const char*>(&h), 2);
  }
  for (float x : end_) {
    const uint16_t h = ToHalf(x);
    out.write(reinterpret_cast<const char*>(&h), 2);
  }
  return static_cast<bool>(out);
}

void LogLinearPunct::Train(const std::vector<std::u32string>& texts, const TrainOptions& opt) {
  struct Ex {
    std::u32string plain;
    std::vector<int> labels;
  };
  std::vector<Ex> data;
  data.reserve(texts.size());
  for (const auto& t : texts) {
    Ex e;
    Boundaries(t, &e.plain, &e.labels);
    if (e.plain.size() >= 2) data.push_back(std::move(e));
  }
  /* feature counts → only frequent buckets are trained */
  buckets_ = opt.buckets;
  const uint32_t kBuckets = buckets_;
  std::vector<uint32_t> ci(kBuckets, 0), ce(kBuckets, 0);
  std::vector<uint32_t> f;
  for (const auto& e : data) {
    const size_t n = e.plain.size();
    for (size_t i = 0; i + 1 < n; ++i) {
      InnerFeatures(e.plain, i, &f);
      for (uint32_t h : f) ++ci[h];
      EndFeatures(e.plain.substr(0, i + 1), &f);
      for (uint32_t h : f) ++ce[h];
    }
    EndFeatures(e.plain, &f);
    for (uint32_t h : f) ++ce[h];
  }
  std::vector<float> wi(static_cast<size_t>(kBuckets) * kInner, 0.f), gi(wi.size(), 0.f);
  std::vector<float> we(static_cast<size_t>(kBuckets) * kEnd, 0.f), ge(we.size(), 0.f);
  const uint32_t mc = static_cast<uint32_t>(std::max(1, opt.min_count));
  auto step = [&](const std::vector<uint32_t>& feats, int y, int K, std::vector<float>& w,
                  std::vector<float>& g, const std::vector<uint32_t>& cnt) {
    float z[4] = {0, 0, 0, 0};
    for (uint32_t h : feats)
      if (cnt[h] >= mc)
        for (int k = 0; k < K; ++k) z[k] += w[static_cast<size_t>(h) * K + k];
    double lp[4];
    Softmax(z, K, lp);
    for (int k = 0; k < K; ++k) {
      const double grad = std::exp(lp[k]) - (k == y ? 1.0 : 0.0);
      for (uint32_t h : feats) {
        if (cnt[h] < mc) continue;
        const size_t idx = static_cast<size_t>(h) * K + k;
        const double gg = grad + opt.l2 * w[idx];
        g[idx] += static_cast<float>(gg * gg);
        w[idx] -= static_cast<float>(opt.lr * gg / std::sqrt(g[idx] + 1e-8));
      }
    }
  };
  std::vector<size_t> order(data.size());
  for (size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::mt19937_64 rng(opt.seed);
  for (int ep = 0; ep < opt.epochs; ++ep) {
    std::shuffle(order.begin(), order.end(), rng);
    for (size_t oi : order) {
      const auto& e = data[oi];
      const size_t n = e.plain.size();
      for (size_t i = 0; i + 1 < n; ++i) {
        InnerFeatures(e.plain, i, &f);
        step(f, e.labels[i], kInner, wi, gi, ci);
        const int ye = e.labels[i] == 2 ? 0 : (e.labels[i] == 3 ? 1 : 2);
        EndFeatures(e.plain.substr(0, i + 1), &f);
        step(f, ye, kEnd, we, ge, ce);
      }
      const int lf = e.labels[n - 1];
      if (lf == 2 || lf == 3) {
        EndFeatures(e.plain, &f);
        step(f, lf == 2 ? 0 : 1, kEnd, we, ge, ce);
      }
    }
  }
  /* untrained (rare) buckets stay 0 */
  for (uint32_t h = 0; h < kBuckets; ++h) {
    if (ci[h] < mc)
      for (int k = 0; k < kInner; ++k) wi[static_cast<size_t>(h) * kInner + k] = 0.f;
    if (ce[h] < mc)
      for (int k = 0; k < kEnd; ++k) we[static_cast<size_t>(h) * kEnd + k] = 0.f;
  }
  inner_ = std::move(wi);
  end_ = std::move(we);
  loaded_ = true;
}

}  // namespace sherpa_embed_asr
