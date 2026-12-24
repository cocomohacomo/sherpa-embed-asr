/**
 * @file swoosh_fusion.cpp
 */
#include "swoosh_fusion.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "path_util.hpp"

#if SHERPA_EMBED_ASR_HAS_TRUNK
#include "onnxruntime_c_api.h"
#endif

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#define SEA_X64 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#define SEA_AVX2
#else
#define SEA_AVX2 __attribute__((target("avx2,fma")))
#endif
#endif

namespace sherpa_embed_asr {
namespace {

/* ---- the arithmetic (polynomials of the Cephes library's expf / logf) ---- */

constexpr float kExpP[] = {1.9875691500e-4f, 1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f,
                           1.6666665459e-1f, 5.0000001201e-1f, 1.f, 1.f};
constexpr float kLogP[] = {7.0376836292e-2f,  -1.1514610310e-1f, 1.1676998740e-1f, -1.2420140846e-1f, 1.4249322787e-1f,
                           -1.6668057665e-1f, 2.0000714765e-1f,  -2.4999993993e-1f, 3.3333331174e-1f};
constexpr float kLog2e = 1.44269504088896341f, kLn2Hi = 0.693359375f, kLn2Lo = -2.12194440e-4f;
constexpr float kExpMin = -87.f; /* exp of less is 0 for our sums */

/* exp(v), v <= 0 */
inline float ExpNeg(float v) {
  v = v < kExpMin ? kExpMin : v;
  const int32_t n = static_cast<int32_t>(v * kLog2e - 0.5f); /* v <= 0: rounds to nearest */
  const float nf = static_cast<float>(n);
  const float r = (v - nf * kLn2Hi) - nf * kLn2Lo;
  float p = kExpP[0];
  for (int k = 1; k < 8; ++k) p = p * r + kExpP[k];
  int32_t bits;
  std::memcpy(&bits, &p, 4);
  bits += n * (1 << 23);
  std::memcpy(&p, &bits, 4);
  return p;
}

/* log(1 + e), 0 <= e <= 1 */
inline float Log1pUnit(float e) {
  const bool big = e > 0.41421356f; /* 1 + e = 2 (1 + f) */
  const float f = big ? (e - 1.f) * 0.5f : e;
  float q = kLogP[0];
  for (int k = 1; k < 9; ++k) q = q * f + kLogP[k];
  const float f2 = f * f;
  return (q * f * f2 + (f - 0.5f * f2)) + (big ? 0.693147180559945f : 0.f);
}

void SwooshPortable(const float* x, float* y, size_t n, const SwooshParams& p) {
  for (size_t i = 0; i < n; ++i) {
    const float v = x[i], t = v - p.off;
    y[i] = ((Log1pUnit(ExpNeg(-std::fabs(t))) + (t > 0.f ? t : 0.f)) - p.slope * v) - p.c;
  }
}

float SumExpPortable(const float* x, size_t n, float m) {
  double s = 0.0;
  for (size_t i = 0; i < n; ++i) s += ExpNeg(x[i] - m);
  return static_cast<float>(s);
}

#if defined(SEA_X64)
bool HasAvx2() {
#if defined(_MSC_VER)
  static const bool yes = [] {
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuid(r, 1);
    const bool fma = (r[2] & (1 << 12)) != 0, osxsave = (r[2] & (1 << 27)) != 0;
    if (!fma || !osxsave || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(r, 7, 0);
    return (r[1] & (1 << 5)) != 0;
  }();
#else
  static const bool yes = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
  return yes;
}

SEA_AVX2 inline __m256 ExpNeg8(__m256 v) {
  v = _mm256_max_ps(v, _mm256_set1_ps(kExpMin));
  const __m256 n = _mm256_round_ps(_mm256_mul_ps(v, _mm256_set1_ps(kLog2e)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(kLn2Hi), v);
  r = _mm256_fnmadd_ps(n, _mm256_set1_ps(kLn2Lo), r);
  __m256 p = _mm256_set1_ps(kExpP[0]);
  for (int k = 1; k < 8; ++k) p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(kExpP[k]));
  return _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(p), _mm256_slli_epi32(_mm256_cvtps_epi32(n), 23)));
}

SEA_AVX2 void SwooshAvx2(const float* x, float* y, size_t n, const SwooshParams& p) {
  const __m256 off = _mm256_set1_ps(p.off), slope = _mm256_set1_ps(p.slope), c = _mm256_set1_ps(p.c);
  const __m256 sign = _mm256_set1_ps(-0.f), one = _mm256_set1_ps(1.f), half = _mm256_set1_ps(0.5f);
  const __m256 ln2 = _mm256_set1_ps(0.693147180559945f), split = _mm256_set1_ps(0.41421356f);
  auto eight = [&](__m256 v) SEA_AVX2 {
    const __m256 t = _mm256_sub_ps(v, off);
    const __m256 e = ExpNeg8(_mm256_or_ps(t, sign));
    const __m256 big = _mm256_cmp_ps(e, split, _CMP_GT_OQ);
    const __m256 f = _mm256_blendv_ps(e, _mm256_mul_ps(_mm256_sub_ps(e, one), half), big);
    __m256 q = _mm256_set1_ps(kLogP[0]);
    for (int k = 1; k < 9; ++k) q = _mm256_fmadd_ps(q, f, _mm256_set1_ps(kLogP[k]));
    const __m256 f2 = _mm256_mul_ps(f, f);
    __m256 l = _mm256_fmadd_ps(_mm256_mul_ps(q, f), f2, _mm256_fnmadd_ps(half, f2, f));
    l = _mm256_add_ps(l, _mm256_and_ps(big, ln2));
    l = _mm256_add_ps(l, _mm256_max_ps(t, _mm256_setzero_ps()));
    return _mm256_sub_ps(_mm256_fnmadd_ps(slope, v, l), c);
  };
  size_t i = 0;
  for (; i + 8 <= n; i += 8) _mm256_storeu_ps(y + i, eight(_mm256_loadu_ps(x + i)));
  if (i < n) { /* the same arithmetic for the rest: a value does not depend on its place */
    alignas(32) float in[8] = {}, out[8];
    std::memcpy(in, x + i, (n - i) * sizeof(float));
    _mm256_store_ps(out, eight(_mm256_load_ps(in)));
    std::memcpy(y + i, out, (n - i) * sizeof(float));
  }
}

SEA_AVX2 float MaxAvx2(const float* x, size_t n) {
  __m256 m0 = _mm256_set1_ps(-std::numeric_limits<float>::infinity()), m1 = m0;
  size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    m0 = _mm256_max_ps(m0, _mm256_loadu_ps(x + i));
    m1 = _mm256_max_ps(m1, _mm256_loadu_ps(x + i + 8));
  }
  alignas(32) float v[8];
  _mm256_store_ps(v, _mm256_max_ps(m0, m1));
  float m = *std::max_element(v, v + 8);
  for (; i < n; ++i) m = std::max(m, x[i]);
  return m;
}

SEA_AVX2 size_t NextAboveAvx2(const float* x, size_t i, size_t n, float limit) {
  const __m256 l = _mm256_set1_ps(limit);
  for (; i + 8 <= n; i += 8)
    if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(x + i), l, _CMP_GT_OQ))) break;
  while (i < n && !(x[i] > limit)) ++i;
  return i;
}

SEA_AVX2 float SumExpAvx2(const float* x, size_t n, float m) {
  const __m256 mm = _mm256_set1_ps(m);
  __m256 s0 = _mm256_setzero_ps(), s1 = s0;
  size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    s0 = _mm256_add_ps(s0, ExpNeg8(_mm256_sub_ps(_mm256_loadu_ps(x + i), mm)));
    s1 = _mm256_add_ps(s1, ExpNeg8(_mm256_sub_ps(_mm256_loadu_ps(x + i + 8), mm)));
  }
  alignas(32) float v[8];
  _mm256_store_ps(v, _mm256_add_ps(s0, s1));
  double s = 0.0;
  for (float f : v) s += f;
  for (; i < n; ++i) s += ExpNeg(x[i] - m);
  return static_cast<float>(s);
}
#endif

/* ---- the ONNX graph, read as protobuf wire format ---- */

struct Field {
  uint32_t no = 0;
  uint32_t wire = 0;
  size_t begin = 0; /* the tag */
  size_t data = 0;  /* length-delimited: the payload */
  size_t end = 0;
  uint64_t value = 0; /* varint / fixed */
};

class Reader {
 public:
  Reader(const uint8_t* p, size_t begin, size_t end) : p_(p), at_(begin), end_(end) {}
  bool Next(Field* f) {
    if (at_ >= end_ || bad_) return false;
    f->begin = at_;
    uint64_t tag = 0;
    if (!Varint(&tag)) return Fail();
    f->no = static_cast<uint32_t>(tag >> 3);
    f->wire = static_cast<uint32_t>(tag & 7);
    f->value = 0;
    f->data = at_;
    if (f->wire == 0) {
      if (!Varint(&f->value)) return Fail();
    } else if (f->wire == 1 || f->wire == 5) {
      const size_t n = f->wire == 1 ? 8 : 4;
      if (end_ - at_ < n) return Fail();
      std::memcpy(&f->value, p_ + at_, n);
      at_ += n;
    } else if (f->wire == 2) {
      uint64_t len = 0;
      if (!Varint(&len) || len > end_ - at_) return Fail();
      f->data = at_;
      at_ += static_cast<size_t>(len);
    } else {
      return Fail();
    }
    f->end = at_;
    return true;
  }
  bool ok() const { return !bad_; }

 private:
  bool Fail() {
    bad_ = true;
    return false;
  }
  bool Varint(uint64_t* v) {
    *v = 0;
    for (int shift = 0; shift < 64 && at_ < end_; shift += 7) {
      const uint8_t b = p_[at_++];
      *v |= static_cast<uint64_t>(b & 0x7f) << shift;
      if (!(b & 0x80)) return true;
    }
    return false;
  }
  const uint8_t* p_;
  size_t at_, end_;
  bool bad_ = false;
};

using View = std::string_view;

struct Node {
  size_t begin = 0, end = 0; /* the whole field in the model */
  View op;
  std::vector<View> in, out;
  bool has_value = false; /* a scalar float Constant */
  float value = 0.f;
};

/* a TensorProto with one float */
bool ScalarTensor(const uint8_t* p, size_t a, size_t b, View* name, float* v) {
  Reader r(p, a, b);
  Field f;
  uint64_t type = 0, count = 1;
  bool have = false;
  while (r.Next(&f)) {
    if (f.no == 1) {
      if (f.wire == 0) {
        count *= f.value;
      } else { /* packed */
        for (size_t i = f.data; i < f.end; ++i) count *= p[i]; /* 1 = one byte; anything else is not a scalar */
      }
    } else if (f.no == 2) {
      type = f.value;
    } else if (f.no == 4 && f.end - f.data == 4) { /* float_data, packed or not */
      std::memcpy(v, p + f.data, 4);
      have = true;
    } else if (f.no == 9 && f.end - f.data == 4) {
      std::memcpy(v, p + f.data, 4);
      have = true;
    } else if (f.no == 8 && name) {
      *name = View(reinterpret_cast<const char*>(p) + f.data, f.end - f.data);
    }
  }
  return r.ok() && have && type == 1 && count == 1;
}

/* names a subgraph (If / Loop bodies) reads: they must stay */
void SubgraphInputs(const uint8_t* p, size_t a, size_t b, int depth, std::unordered_set<View>* used) {
  if (depth > 8) return;
  Reader r(p, a, b);
  Field node, f, at;
  while (r.Next(&node)) {
    if (node.wire != 2) continue;
    if (node.no == 12) { /* a graph output can be an outer name */
      Reader o(p, node.data, node.end);
      while (o.Next(&f))
        if (f.no == 1 && f.wire == 2) used->insert(View(reinterpret_cast<const char*>(p) + f.data, f.end - f.data));
    }
    if (node.no != 1) continue;
    Reader n(p, node.data, node.end);
    while (n.Next(&f)) {
      if (f.no == 1 && f.wire == 2) used->insert(View(reinterpret_cast<const char*>(p) + f.data, f.end - f.data));
      if (f.no != 5 || f.wire != 2) continue;
      Reader x(p, f.data, f.end);
      while (x.Next(&at))
        if ((at.no == 6 || at.no == 11) && at.wire == 2) SubgraphInputs(p, at.data, at.end, depth + 1, used);
    }
  }
}

void PutVarint(std::string* s, uint64_t v) {
  while (v >= 0x80) {
    s->push_back(static_cast<char>(v | 0x80));
    v >>= 7;
  }
  s->push_back(static_cast<char>(v));
}

void PutBytes(std::string* s, uint32_t field, View v) {
  PutVarint(s, (field << 3) | 2);
  PutVarint(s, v.size());
  s->append(v);
}

/* a varint of exactly `width` bytes (longer than needed is allowed) */
bool WriteVarint(uint8_t* p, size_t width, uint64_t v) {
  for (size_t i = 0; i < width; ++i) {
    p[i] = static_cast<uint8_t>((v & 0x7f) | (i + 1 < width ? 0x80 : 0));
    v >>= 7;
  }
  return v == 0;
}

constexpr char kDomain[] = "sherpa_embed_asr";
constexpr char kOp[] = "Swoosh";

std::string FloatAttribute(View name, float v) {
  std::string a;
  PutBytes(&a, 1, name);
  a.push_back(static_cast<char>((2 << 3) | 5)); /* f */
  a.append(reinterpret_cast<const char*>(&v), 4);
  PutVarint(&a, 20 << 3); /* type = FLOAT */
  PutVarint(&a, 1);
  return a;
}

std::string SwooshNode(View in, View out, const SwooshParams& p) {
  std::string n;
  PutBytes(&n, 1, in);
  PutBytes(&n, 2, out);
  PutBytes(&n, 3, std::string(out) + "/swoosh");
  PutBytes(&n, 4, kOp);
  PutBytes(&n, 5, FloatAttribute("off", p.off));
  PutBytes(&n, 5, FloatAttribute("slope", p.slope));
  PutBytes(&n, 5, FloatAttribute("c", p.c));
  PutBytes(&n, 7, kDomain);
  std::string field;
  PutBytes(&field, 1, n);
  return field;
}

struct Graph {
  std::vector<Node> nodes;
  std::unordered_map<View, int> made_by;
  std::unordered_map<View, std::vector<int>> readers;
  std::unordered_map<View, float> scalars;
  std::unordered_set<View> kept; /* graph outputs, names subgraphs read */

  int By(View name) const {
    auto it = made_by.find(name);
    return it == made_by.end() ? -1 : it->second;
  }
  /* that kind, with an input and an output (a damaged file can have neither) */
  bool Is(int n, View op) const {
    if (n < 0) return false;
    const Node& x = nodes[static_cast<size_t>(n)];
    return x.op == op && !x.in.empty() && !x.out.empty();
  }
  bool Const(View name, float* v) const {
    if (auto it = scalars.find(name); it != scalars.end()) {
      *v = it->second;
      return true;
    }
    const int n = By(name);
    if (n < 0 || !nodes[static_cast<size_t>(n)].has_value) return false;
    *v = nodes[static_cast<size_t>(n)].value;
    return true;
  }
  /* n = a (op) b with b constant (either side when commutes): the other input */
  bool WithConst(int n, View op, bool commutes, View* x, float* v) const {
    if (!Is(n, op) || nodes[static_cast<size_t>(n)].in.size() != 2) return false;
    const auto& in = nodes[static_cast<size_t>(n)].in;
    if (Const(in[1], v)) {
      *x = in[0];
      return true;
    }
    if (!commutes || !Const(in[0], v)) return false;
    *x = in[1];
    return true;
  }
  View Out(int n) const { return nodes[static_cast<size_t>(n)].out[0]; }
  /* the only reader of n's output, of that kind */
  int Only(int n, View op) const {
    auto it = readers.find(Out(n));
    if (it == readers.end() || it->second.size() != 1 || !Is(it->second[0], op)) return -1;
    return it->second[0];
  }
};

struct Match {
  View x;
  SwooshParams p;
  int last = -1; /* the node whose output is y */
};

/* `log` = Log(1 + Exp(...)): the Swoosh around it, in the two ways PyTorch exports logaddexp(0, t) */
bool MatchSwoosh(const Graph& g, int log, Match* m) {
  float v = 0.f;
  View e, neg_abs, t;
  const int add = g.By(g.nodes[static_cast<size_t>(log)].in[0]);
  if (!g.WithConst(add, "Add", true, &e, &v) || v != 1.f) return false;
  const int exp = g.By(e);
  if (!g.Is(exp, "Exp")) return false;
  t = g.nodes[static_cast<size_t>(exp)].in[0];
  int soft = -1; /* the node that gives log(1 + exp(t)) */
  if (const int neg = g.By(t); g.Is(neg, "Neg")) {
    /* max(0, t) + log(1 + exp(-|0 - t|)) */
    const int abs = g.By(g.nodes[static_cast<size_t>(neg)].in[0]);
    if (!g.Is(abs, "Abs")) return false;
    const int diff = g.By(g.nodes[static_cast<size_t>(abs)].in[0]);
    if (!g.Is(diff, "Sub")) return false;
    const auto& d = g.nodes[static_cast<size_t>(diff)].in;
    if (d.size() != 2 || !g.Const(d[0], &v) || v != 0.f) return false;
    t = d[1];
    soft = g.Only(log, "Add");
    if (soft < 0) return false;
    const auto& in = g.nodes[static_cast<size_t>(soft)].in;
    if (in.size() != 2) return false;
    const int max = g.By(in[0] == g.Out(log) ? in[1] : in[0]);
    if (!g.Is(max, "Max") || g.nodes[static_cast<size_t>(max)].in.size() != 2) return false;
    const auto& mi = g.nodes[static_cast<size_t>(max)].in;
    const bool first = g.Const(mi[0], &v);
    if (!first && !g.Const(mi[1], &v)) return false;
    if (v != 0.f || mi[first ? 1 : 0] != t) return false;
  } else {
    /* where(log(1 + exp(t)) == inf, t, log(1 + exp(t))), a Cast to float in between or not */
    int src = log;
    if (const int cast = g.Only(log, "Cast"); cast >= 0) src = cast;
    auto it = g.readers.find(g.Out(src));
    if (it == g.readers.end() || it->second.size() != 2) return false;
    int eq = -1;
    for (int r : it->second) {
      if (g.Is(r, "Equal")) eq = r;
      if (g.Is(r, "Where")) soft = r;
    }
    View same;
    if (eq < 0 || soft < 0 || !g.WithConst(eq, "Equal", true, &same, &v) || v != std::numeric_limits<float>::infinity())
      return false;
    const auto& w = g.nodes[static_cast<size_t>(soft)].in;
    if (w.size() != 3 || w[0] != g.Out(eq) || w[1] != t || w[2] != g.Out(src)) return false;
  }
  if (!g.WithConst(g.By(t), "Sub", false, &m->x, &m->p.off)) return false;
  const int minus = g.Only(soft, "Sub");
  if (minus < 0 || g.nodes[static_cast<size_t>(minus)].in.size() != 2 || g.nodes[static_cast<size_t>(minus)].in[0] != g.Out(soft)) return false;
  View mx;
  if (!g.WithConst(g.By(g.nodes[static_cast<size_t>(minus)].in[1]), "Mul", true, &mx, &m->p.slope) || mx != m->x) return false;
  m->last = g.Only(minus, "Sub");
  return m->last >= 0 && g.WithConst(m->last, "Sub", false, &mx, &m->p.c) && mx == g.Out(minus);
}

}  // namespace

void Swoosh(const float* x, float* y, size_t n, const SwooshParams& p) {
#if defined(SEA_X64)
  if (HasAvx2()) return SwooshAvx2(x, y, n, p);
#endif
  SwooshPortable(x, y, n, p);
}

float LogSumExp(const float* x, size_t n) {
  if (!n) return -std::numeric_limits<float>::infinity();
#if defined(SEA_X64)
  if (HasAvx2()) {
    const float m = MaxAvx2(x, n);
    return m + std::log(SumExpAvx2(x, n, m));
  }
#endif
  const float m = *std::max_element(x, x + n);
  return m + std::log(SumExpPortable(x, n, m));
}

size_t NextAbove(const float* x, size_t i, size_t n, float limit) {
#if defined(SEA_X64)
  if (HasAvx2()) return NextAboveAvx2(x, i, n, limit);
#endif
  while (i < n && !(x[i] > limit)) ++i;
  return i;
}

int FuseSwoosh(uint8_t* model, size_t size) {
  /* ModelProto: 7 graph; GraphProto: 1 node, 5 initializer, 12 output */
  Reader top(model, 0, size);
  Field f, graph;
  int graphs = 0;
  while (top.Next(&f))
    if (f.no == 7 && f.wire == 2) {
      graph = f;
      ++graphs;
    }
  if (!top.ok() || graphs != 1) return 0;
  Graph g;
  auto text = [&](const Field& x) { return View(reinterpret_cast<const char*>(model) + x.data, x.end - x.data); };
  size_t nodes_begin = 0, nodes_end = 0;
  Reader r(model, graph.data, graph.end);
  while (r.Next(&f)) {
    if (f.no == 1 && f.wire == 2) {
      if (nodes_end && nodes_end != f.begin) return 0; /* the nodes are one run in every writer we know */
      if (!nodes_end) nodes_begin = f.begin;
      nodes_end = f.end;
      Node n;
      n.begin = f.begin;
      n.end = f.end;
      Reader nr(model, f.data, f.end);
      Field a, b;
      while (nr.Next(&a)) {
        if (a.wire != 2) continue;
        if (a.no == 1) n.in.push_back(text(a));
        if (a.no == 2) n.out.push_back(text(a));
        if (a.no == 4) n.op = text(a);
        if (a.no != 5) continue;
        Reader ar(model, a.data, a.end);
        while (ar.Next(&b)) {
          if (b.no == 5 && b.wire == 2) n.has_value = ScalarTensor(model, b.data, b.end, nullptr, &n.value);
          if ((b.no == 6 || b.no == 11) && b.wire == 2) SubgraphInputs(model, b.data, b.end, 0, &g.kept);
        }
      }
      if (!nr.ok()) return 0;
      n.has_value = n.has_value && n.op == "Constant";
      const int id = static_cast<int>(g.nodes.size());
      for (View i : n.in) g.readers[i].push_back(id);
      for (View o : n.out) g.made_by[o] = id;
      g.nodes.push_back(std::move(n));
    } else if (f.no == 5 && f.wire == 2 && f.end - f.data < 1024) {
      View name;
      float v = 0.f;
      if (ScalarTensor(model, f.data, f.end, &name, &v)) g.scalars[name] = v;
    } else if (f.no == 12 && f.wire == 2) {
      Reader o(model, f.data, f.end);
      Field a;
      while (o.Next(&a))
        if (a.no == 1 && a.wire == 2) g.kept.insert(text(a));
    }
  }
  if (!r.ok() || g.nodes.empty()) return 0;

  std::unordered_map<int, Match> fused; /* by the last node */
  for (size_t i = 0; i < g.nodes.size(); ++i) {
    if (!g.Is(static_cast<int>(i), "Log")) continue;
    Match m;
    if (MatchSwoosh(g, static_cast<int>(i), &m)) fused[m.last] = m;
  }
  if (fused.empty()) return 0;

  /* drop what only the fused groups read, back to their inputs */
  std::vector<char> dropped(g.nodes.size(), 0);
  std::vector<int> open;
  for (const auto& [last, m] : fused)
    for (View i : g.nodes[static_cast<size_t>(last)].in) open.push_back(g.By(i));
  auto gone = [&](int n) { return dropped[static_cast<size_t>(n)] || fused.count(n) != 0; };
  while (!open.empty()) {
    const int n = open.back();
    open.pop_back();
    if (n < 0 || gone(n)) continue;
    const Node& node = g.nodes[static_cast<size_t>(n)];
    bool needed = false;
    for (View o : node.out) {
      if (g.kept.count(o)) needed = true;
      auto it = g.readers.find(o);
      if (it == g.readers.end()) continue;
      for (int reader : it->second) {
        if (!gone(reader)) needed = true;
        auto fu = fused.find(reader);
        if (fu != fused.end() && fu->second.x == o) needed = true;
      }
    }
    /* the fused operators read x: never drop its maker */
    for (const auto& [last, m] : fused)
      for (View o : node.out)
        if (m.x == o) needed = true;
    if (needed) continue;
    dropped[static_cast<size_t>(n)] = 1;
    for (View i : node.in) open.push_back(g.By(i));
  }

  std::string nodes;
  nodes.reserve(nodes_end - nodes_begin);
  for (size_t i = 0; i < g.nodes.size(); ++i) {
    if (dropped[i]) continue;
    if (auto it = fused.find(static_cast<int>(i)); it != fused.end())
      nodes += SwooshNode(it->second.x, g.Out(static_cast<int>(i)), it->second.p);
    else
      nodes.append(reinterpret_cast<const char*>(model) + g.nodes[i].begin, g.nodes[i].end - g.nodes[i].begin);
  }

  /* In place: the graph becomes two fields that protobuf merges, [head, nodes] and [tail] (the
   * weights, not moved); between them the operator's domain and a comment that fills the gap. */
  std::string opset; /* OperatorSetIdProto: 1 domain, 2 version */
  {
    std::string id;
    PutBytes(&id, 1, kDomain);
    PutVarint(&id, 2 << 3);
    PutVarint(&id, 1);
    PutBytes(&opset, 8, id);
  }
  std::string tail;
  PutVarint(&tail, (7 << 3) | 2);
  PutVarint(&tail, graph.end - nodes_end);
  const size_t len_width = graph.data - graph.begin - 1; /* field 7: a one-byte tag */
  const size_t room = nodes_end - nodes_begin;
  constexpr size_t kFillHead = 6; /* tag + a 5-byte length */
  if (nodes.size() + opset.size() + tail.size() + kFillHead > room) return 0;
  const size_t fill = room - nodes.size() - opset.size() - tail.size() - kFillHead;
  if (!WriteVarint(model + graph.begin + 1, len_width, nodes_begin - graph.data + nodes.size())) return 0;
  uint8_t* p = model + nodes_begin;
  auto put = [&p](const std::string& s) {
    std::memcpy(p, s.data(), s.size());
    p += s.size();
  };
  put(nodes);
  put(opset);
  *p++ = (6 << 3) | 2; /* ModelProto.doc_string */
  WriteVarint(p, 5, fill);
  p += 5;
  std::memset(p, ' ', fill);
  p += fill;
  put(tail);
  return static_cast<int>(fused.size());
}

MappedModel::~MappedModel() {
  if (!data_) return;
#if defined(_WIN32)
  UnmapViewOfFile(data_);
#else
  munmap(data_, size_);
#endif
}

bool MappedModel::Open(const std::string& path) {
#if defined(_WIN32)
  const HANDLE file = CreateFileW(FsPath(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
  if (file == INVALID_HANDLE_VALUE) return false;
  LARGE_INTEGER n{};
  HANDLE map = nullptr;
  if (GetFileSizeEx(file, &n) && n.QuadPart > 0) map = CreateFileMappingW(file, nullptr, PAGE_WRITECOPY, 0, 0, nullptr);
  CloseHandle(file);
  if (!map) return false;
  data_ = static_cast<uint8_t*>(MapViewOfFile(map, FILE_MAP_COPY, 0, 0, 0));
  CloseHandle(map);
  size_ = data_ ? static_cast<size_t>(n.QuadPart) : 0;
#else
  const int fd = open(FsPath(path).c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return false;
  struct stat st {};
  if (fstat(fd, &st) == 0 && st.st_size > 0) {
    void* p = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    if (p != MAP_FAILED) {
      data_ = static_cast<uint8_t*>(p);
      size_ = static_cast<size_t>(st.st_size);
    }
  }
  close(fd);
#endif
  return data_ != nullptr;
}

#if SHERPA_EMBED_ASR_HAS_TRUNK
namespace {

struct SwooshKernel {
  const OrtApi* api;
  SwooshParams p;
};

struct SwooshJob {
  const float* x;
  float* y;
  size_t n;
  const SwooshParams* p;
};
constexpr size_t kSwooshPart = 16384;

void ORT_API_CALL SwooshPartRun(void* job, size_t i) {
  const auto& j = *static_cast<const SwooshJob*>(job);
  const size_t a = i * kSwooshPart;
  Swoosh(j.x + a, j.y + a, std::min(kSwooshPart, j.n - a), *j.p);
}

OrtStatusPtr ORT_API_CALL SwooshCompute(void* kernel, OrtKernelContext* ctx) {
  const auto& k = *static_cast<const SwooshKernel*>(kernel);
  const OrtApi* api = k.api;
  const OrtValue* in = nullptr;
  if (OrtStatus* s = api->KernelContext_GetInput(ctx, 0, &in)) return s;
  OrtTensorTypeAndShapeInfo* info = nullptr;
  if (OrtStatus* s = api->GetTensorTypeAndShape(in, &info)) return s;
  size_t rank = 0, n = 0;
  int64_t dims[8];
  OrtStatus* s = api->GetDimensionsCount(info, &rank);
  if (!s && rank > 8) s = api->CreateStatus(ORT_INVALID_ARGUMENT, "Swoosh: more than 8 dimensions");
  if (!s) s = api->GetDimensions(info, dims, rank);
  if (!s) s = api->GetTensorShapeElementCount(info, &n);
  api->ReleaseTensorTypeAndShapeInfo(info);
  if (s) return s;
  OrtValue* out = nullptr;
  void *x = nullptr, *y = nullptr;
  if ((s = api->KernelContext_GetOutput(ctx, 0, dims, rank, &out))) return s;
  if (n == 0) return nullptr;
  if ((s = api->GetTensorMutableData(const_cast<OrtValue*>(in), &x))) return s;
  if ((s = api->GetTensorMutableData(out, &y))) return s;
  SwooshJob job{static_cast<const float*>(x), static_cast<float*>(y), n, &k.p};
  const size_t parts = (n + kSwooshPart - 1) / kSwooshPart;
  if (parts > 1) return api->KernelContext_ParallelFor(ctx, SwooshPartRun, parts, 0, &job);
  SwooshPartRun(&job, 0);
  return nullptr;
}

OrtStatusPtr ORT_API_CALL SwooshCreate(const OrtCustomOp*, const OrtApi* api, const OrtKernelInfo* info, void** kernel) {
  SwooshKernel k{api, {}};
  if (OrtStatus* s = api->KernelInfoGetAttribute_float(info, "off", &k.p.off)) return s;
  if (OrtStatus* s = api->KernelInfoGetAttribute_float(info, "slope", &k.p.slope)) return s;
  if (OrtStatus* s = api->KernelInfoGetAttribute_float(info, "c", &k.p.c)) return s;
  *kernel = new SwooshKernel(k);
  return nullptr;
}

const OrtCustomOp* SwooshOp() {
  static const OrtCustomOp op = [] {
    OrtCustomOp o{};
    o.version = 17; /* the oldest onnxruntime SherpaOrtApi accepts */
    o.CreateKernelV2 = SwooshCreate;
    o.KernelComputeV2 = SwooshCompute;
    o.KernelDestroy = [](void* k) { delete static_cast<SwooshKernel*>(k); };
    o.GetName = [](const OrtCustomOp*) { return kOp; };
    o.GetExecutionProviderType = [](const OrtCustomOp*) -> const char* { return nullptr; };
    o.GetInputType = [](const OrtCustomOp*, size_t) { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; };
    o.GetInputTypeCount = [](const OrtCustomOp*) -> size_t { return 1; };
    o.GetOutputType = o.GetInputType;
    o.GetOutputTypeCount = o.GetInputTypeCount;
    o.GetInputCharacteristic = [](const OrtCustomOp*, size_t) { return INPUT_OUTPUT_REQUIRED; };
    o.GetOutputCharacteristic = o.GetInputCharacteristic;
    o.GetInputMemoryType = [](const OrtCustomOp*, size_t) { return OrtMemTypeDefault; };
    o.GetVariadicInputMinArity = [](const OrtCustomOp*) { return 1; };
    o.GetVariadicInputHomogeneity = [](const OrtCustomOp*) { return 1; };
    o.GetVariadicOutputMinArity = o.GetVariadicInputMinArity;
    o.GetVariadicOutputHomogeneity = o.GetVariadicInputHomogeneity;
    o.GetStartVersion = [](const OrtCustomOp*) { return 1; };
    o.GetEndVersion = [](const OrtCustomOp*) { return std::numeric_limits<int>::max(); };
    o.GetMayInplace = [](int**, int**) -> size_t { return 0; };
    o.ReleaseMayInplace = [](int*, int*) {};
    o.GetAliasMap = [](int**, int**) -> size_t { return 0; };
    o.ReleaseAliasMap = [](int*, int*) {};
    return o;
  }();
  return &op;
}

}  // namespace

OrtStatus* RegisterSwoosh(const OrtApi* api, OrtSessionOptions* options, OrtCustomOpDomain** domain) {
  *domain = nullptr;
  if (OrtStatus* s = api->CreateCustomOpDomain(kDomain, domain)) return s;
  if (OrtStatus* s = api->CustomOpDomain_Add(*domain, SwooshOp())) return s;
  return api->AddCustomOpDomain(options, *domain);
}
#endif

}  // namespace sherpa_embed_asr
