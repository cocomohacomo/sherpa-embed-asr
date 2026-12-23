/**
 * @file segmentation.cpp
 * @brief NumPy-equivalent pyannote segmentation-3.0 forward pass.
 */
#include "sherpa_embed_asr/segmentation.hpp"
#include "dense.hpp"
#include "file_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace sherpa_embed_asr {
namespace {

constexpr float kLeaky = 0.01f;
constexpr float kEps = 1e-5f;
constexpr int32_t kHidden = 128;

/* 8 independent accumulators → vectorisable without -ffast-math. */
inline float DotF(const float* a, const float* b, int32_t n) {
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  int32_t i = 0;
  for (; i + 8 <= n; i += 8)
    for (int k = 0; k < 8; ++k) acc[k] += a[i + k] * b[i + k];
  float s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
  for (; i < n; ++i) s += a[i] * b[i];
  return s;
}

struct Reader {
  const uint8_t* p;
  const uint8_t* end;
  bool ok = true;
  uint64_t Varint() {
    uint64_t out = 0;
    int shift = 0;
    while (p < end && shift < 64) { /* 10 bytes at most: a longer one is malformed */
      const uint8_t b = *p++;
      out |= static_cast<uint64_t>(b & 0x7F) << shift;
      if (b < 0x80) return out;
      shift += 7;
    }
    ok = false;
    return 0;
  }
};

/* Iterate fields; callback(num, wire, value(varint), ptr, len). */
template <typename F>
bool ForFields(const uint8_t* p, const uint8_t* end, F&& f) {
  Reader r{p, end};
  while (r.p < r.end && r.ok) {
    const uint64_t key = r.Varint();
    const int num = static_cast<int>(key >> 3);
    const int wire = static_cast<int>(key & 7);
    if (wire == 0) {
      f(num, wire, r.Varint(), nullptr, 0);
    } else if (wire == 1) {
      if (r.end - r.p < 8) return false;
      f(num, wire, 0, r.p, 8);
      r.p += 8;
    } else if (wire == 2) {
      const uint64_t len = r.Varint();
      if (static_cast<uint64_t>(r.end - r.p) < len) return false;
      f(num, wire, 0, r.p, static_cast<size_t>(len));
      r.p += len;
    } else if (wire == 5) {
      if (r.end - r.p < 4) return false;
      f(num, wire, 0, r.p, 4);
      r.p += 4;
    } else {
      return false;
    }
  }
  return r.ok;
}

bool ParseTensor(const uint8_t* p, size_t n, std::string* name, Tensor* t) {
  int32_t dtype = 1;
  std::vector<float> floats;
  const uint8_t* raw = nullptr;
  size_t raw_len = 0;
  const bool ok = ForFields(p, p + n, [&](int num, int wire, uint64_t v,
                                          const uint8_t* q, size_t len) {
    if (num == 1) {
      if (wire == 2) {
        Reader r{q, q + len};
        while (r.p < r.end && r.ok) t->dims.push_back(static_cast<int64_t>(r.Varint()));
      } else {
        t->dims.push_back(static_cast<int64_t>(v));
      }
    } else if (num == 2) {
      dtype = static_cast<int32_t>(v);
    } else if (num == 4) {
      if (wire != 2 && wire != 5) return; /* float_data: packed, or one float */
      const size_t cnt = wire == 2 ? len / 4 : 1;
      const size_t base = floats.size();
      floats.resize(base + cnt);
      if (cnt) std::memcpy(floats.data() + base, q, cnt * 4);
    } else if (num == 8 && wire == 2) {
      name->assign(reinterpret_cast<const char*>(q), len);
    } else if (num == 9 && wire == 2) {
      raw = q;
      raw_len = len;
    }
  });
  if (!ok || dtype != 1) return false;
  if (raw && raw_len >= 4) {
    t->data.resize(raw_len / 4);
    std::memcpy(t->data.data(), raw, (raw_len / 4) * 4);
  } else {
    t->data = std::move(floats);
  }
  return !t->data.empty();
}

int64_t Suffix(const std::string& k) {
  const auto pos = k.rfind('_');
  return pos == std::string::npos ? 0 : std::atoll(k.c_str() + pos + 1);
}

/* x: (C, T) row-major; per-channel normalisation over time (population var). */
void InstanceNorm(std::vector<float>* x, int32_t c, int32_t t,
                  const float* w, const float* b) {
  for (int32_t i = 0; i < c; ++i) {
    float* row = x->data() + static_cast<size_t>(i) * t;
    double mean = 0.0;
    for (int32_t j = 0; j < t; ++j) mean += row[j];
    mean /= t;
    double var = 0.0;
    for (int32_t j = 0; j < t; ++j) {
      const double d = row[j] - mean;
      var += d * d;
    }
    var /= t;
    const float inv = static_cast<float>(1.0 / std::sqrt(var + kEps));
    const float m = static_cast<float>(mean);
    for (int32_t j = 0; j < t; ++j) row[j] = (row[j] - m) * inv * w[i] + b[i];
  }
}

void Leaky(std::vector<float>* x) {
  for (float& v : *x) v = v >= 0.f ? v : kLeaky * v;
}

std::vector<float> MaxPool3(const std::vector<float>& x, int32_t c, int32_t t,
                            int32_t* t_out) {
  const int32_t to = t / 3;
  std::vector<float> out(static_cast<size_t>(c) * to);
  for (int32_t i = 0; i < c; ++i) {
    const float* row = x.data() + static_cast<size_t>(i) * t;
    float* o = out.data() + static_cast<size_t>(i) * to;
    for (int32_t j = 0; j < to; ++j)
      o[j] = std::max(row[3 * j], std::max(row[3 * j + 1], row[3 * j + 2]));
  }
  *t_out = to;
  return out;
}

/* x: (Cin, T), w: (Cout, Cin, K) → (Cout, T') valid conv. */
std::vector<float> Conv1d(const std::vector<float>& x, int32_t cin, int32_t t,
                          const std::vector<float>& w, int32_t cout, int32_t k,
                          const float* bias, int32_t stride, int32_t* t_out) {
  const int32_t to = (t - k) / stride + 1;
  std::vector<float> out(static_cast<size_t>(cout) * to, 0.f);
  for (int32_t o = 0; o < cout; ++o) {
    float* dst = out.data() + static_cast<size_t>(o) * to;
    for (int32_t ci = 0; ci < cin; ++ci) {
      const float* src = x.data() + static_cast<size_t>(ci) * t;
      const float* wk = w.data() + (static_cast<size_t>(o) * cin + ci) * k;
      for (int32_t j = 0; j < to; ++j) {
        dst[j] += DotF(src + static_cast<size_t>(j) * stride, wk, k);
      }
    }
    if (bias) {
      for (int32_t j = 0; j < to; ++j) dst[j] += bias[o];
    }
  }
  *t_out = to;
  return out;
}

inline float Sigmoid(float x) { return 0.5f * (1.f + std::tanh(0.5f * x)); }


}  // namespace

int32_t PowersetSize(int32_t c) { return c == 0 ? 0 : (c <= 3 ? 1 : 2); }
bool PowersetHas(int32_t c, int32_t s) {
  switch (c) {
    case 1: return s == 0;
    case 2: return s == 1;
    case 3: return s == 2;
    case 4: return s == 0 || s == 1;
    case 5: return s == 0 || s == 2;
    case 6: return s == 1 || s == 2;
    default: return false;
  }
}
int32_t PowersetSingle(int32_t c) { return (c >= 1 && c <= 3) ? c - 1 : -1; }

bool ReadOnnxInitializers(const std::string& path,
                          std::vector<std::pair<std::string, Tensor>>* out,
                          std::string* error) {
  std::string buf;
  if (!ReadModelFile(path, &buf, error)) return false;
  const uint8_t* p = reinterpret_cast<const uint8_t*>(buf.data());
  const bool ok = ForFields(p, p + buf.size(), [&](int num, int wire, uint64_t,
                                                   const uint8_t* q, size_t len) {
    if (num != 7 || wire != 2) return; /* ModelProto.graph */
    ForFields(q, q + len, [&](int gnum, int gw, uint64_t, const uint8_t* tq,
                              size_t tlen) {
      if (gnum != 5 || gw != 2) return; /* GraphProto.initializer */
      std::string name;
      Tensor t;
      if (ParseTensor(tq, tlen, &name, &t)) out->emplace_back(name, std::move(t));
    });
  });
  if (!ok && error) *error = "malformed ONNX protobuf: " + path;
  return ok;
}

bool PyannoteSegmenter::Load(const std::string& model_path, std::string* error) {
  loaded_ = false;
  std::vector<std::pair<std::string, Tensor>> init;
  if (!ReadOnnxInitializers(model_path, &init, error)) return false;
  auto find = [&](const std::string& n) -> const Tensor* {
    for (auto& kv : init)
      if (kv.first == n) return &kv.second;
    return nullptr;
  };
  const Tensor* sinc = find("/sincnet/conv1d.0/Concat_2_output_0");
  if (!sinc) {
    if (error) *error = model_path + ": not a pyannote segmentation-3.0 model";
    return false;
  }
  auto unexpected = [&] {
    if (error) *error = model_path + ": unexpected segmentation graph";
    return false;
  };
  sinc_ = sinc->data;
  for (int i = 0; i < 2; ++i) {
    const Tensor* w = find("sincnet.conv1d." + std::to_string(i + 1) + ".weight");
    const Tensor* b = find("sincnet.conv1d." + std::to_string(i + 1) + ".bias");
    if (!w || !b) return unexpected();
    conv_w_[i] = w->data;
    conv_b_[i] = b->data;
  }
  for (int i = 0; i < 3; ++i) {
    const Tensor* w = find("sincnet.norm1d." + std::to_string(i) + ".weight");
    const Tensor* b = find("sincnet.norm1d." + std::to_string(i) + ".bias");
    if (!w || !b) return unexpected();
    norm_w_[i] = w->data;
    norm_b_[i] = b->data;
  }
  std::vector<std::pair<int64_t, const Tensor*>> lstm, mats;
  std::vector<const Tensor*> scalars, cls_bias;
  for (auto& kv : init) {
    if (kv.first.rfind("onnx::LSTM_", 0) == 0) lstm.emplace_back(Suffix(kv.first), &kv.second);
    if (kv.first.rfind("onnx::MatMul_", 0) == 0) mats.emplace_back(Suffix(kv.first), &kv.second);
    if (kv.second.data.size() == 1 && kv.second.dims.size() == 1) scalars.push_back(&kv.second);
    if (kv.second.data.size() == 7 && kv.second.dims.size() == 1) cls_bias.push_back(&kv.second);
  }
  std::sort(lstm.begin(), lstm.end());
  std::sort(mats.begin(), mats.end());
  if (lstm.size() != 12 || mats.size() != 3 || cls_bias.empty()) return unexpected();
  for (int l = 0; l < 4; ++l)
    if (lstm[3 * l + 1].second->dims.size() != 3) return unexpected();
  for (const auto& m : mats)
    if (m.second->dims.size() != 2) return unexpected();
  for (int l = 0; l < 4; ++l) {
    lstm_[l].b = lstm[3 * l].second->data;      /* (2, 1024) */
    lstm_[l].w = lstm[3 * l + 1].second->data;  /* (2, 512, in) */
    lstm_[l].r = lstm[3 * l + 2].second->data;  /* (2, 512, 128) */
    lstm_[l].in = static_cast<int32_t>(lstm[3 * l + 1].second->dims[2]);
  }
  for (int i = 0; i < 2; ++i) {
    lin_w_[i] = mats[i].second->data;
    lin_in_[i] = static_cast<int32_t>(mats[i].second->dims[0]);
    lin_out_[i] = static_cast<int32_t>(mats[i].second->dims[1]);
  }
  lin_b_[0] = find("linear.0.bias") ? find("linear.0.bias")->data : std::vector<float>();
  lin_b_[1] = find("linear.1.bias") ? find("linear.1.bias")->data : std::vector<float>();
  cls_w_ = mats[2].second->data;
  cls_in_ = static_cast<int32_t>(mats[2].second->dims[0]);
  cls_b_ = cls_bias[0]->data;
  if (scalars.size() >= 2) {
    wav_w_ = scalars[0]->data[0];
    wav_b_ = scalars[1]->data[0];
  }
  /* every shape the forward pass indexes by (a damaged or other model would
   * be read past its end) */
  const auto is = [](const std::vector<float>& v, int64_t n) { return n > 0 && static_cast<int64_t>(v.size()) == n; };
  bool ok = is(sinc_, 80 * 251) && is(conv_w_[0], 60 * 80 * 5) && is(conv_b_[0], 60) &&
            is(conv_w_[1], 60 * 60 * 5) && is(conv_b_[1], 60);
  for (int i = 0; i < 3; ++i) ok = ok && is(norm_w_[i], i ? 60 : 80) && is(norm_b_[i], i ? 60 : 80);
  int64_t width = 60;
  for (const Lstm& l : lstm_) {
    ok = ok && l.in == width && is(l.b, 2 * 8 * kHidden) && is(l.w, 2 * 4 * kHidden * width) &&
         is(l.r, 2 * 4 * kHidden * kHidden);
    width = 2 * kHidden;
  }
  for (int i = 0; i < 2; ++i) {
    ok = ok && lin_in_[i] == width && lin_out_[i] > 0 && is(lin_w_[i], width * lin_out_[i]) && is(lin_b_[i], lin_out_[i]);
    width = lin_out_[i];
  }
  ok = ok && cls_in_ == width && is(cls_w_, width * 7) && is(cls_b_, 7);
  if (!ok) return unexpected();
  loaded_ = true;
  return true;
}

std::vector<float> PyannoteSegmenter::LogProbs(const float* audio, int32_t n,
                                               int32_t* frames) const {
  int32_t t = std::max(n, kSegFrameSize);
  std::vector<float> x(static_cast<size_t>(t), 0.f);
  std::copy(audio, audio + n, x.begin());
  const float one_w = wav_w_, one_b = wav_b_;
  InstanceNorm(&x, 1, t, &one_w, &one_b);
  int32_t t1 = 0;
  std::vector<float> h = Conv1d(x, 1, t, sinc_, 80, 251, nullptr, 10, &t1);
  for (float& v : h) v = std::fabs(v);
  int32_t tp = 0;
  h = MaxPool3(h, 80, t1, &tp);
  InstanceNorm(&h, 80, tp, norm_w_[0].data(), norm_b_[0].data());
  Leaky(&h);
  int32_t c = 80;
  for (int i = 0; i < 2; ++i) {
    int32_t tc = 0;
    h = Conv1d(h, c, tp, conv_w_[i], 60, 5, conv_b_[i].data(), 1, &tc);
    c = 60;
    h = MaxPool3(h, c, tc, &tp);
    InstanceNorm(&h, c, tp, norm_w_[i + 1].data(), norm_b_[i + 1].data());
    Leaky(&h);
  }
  const int32_t steps = tp;
  /* (C, T) → (T, C) */
  std::vector<float> seq(static_cast<size_t>(steps) * c);
  for (int32_t j = 0; j < steps; ++j)
    for (int32_t ci = 0; ci < c; ++ci) seq[static_cast<size_t>(j) * c + ci] = h[static_cast<size_t>(ci) * steps + j];
  int32_t width = c;
  const int32_t four_h = 4 * kHidden;
  for (const Lstm& layer : lstm_) {
    std::vector<float> out(static_cast<size_t>(steps) * 2 * kHidden);
    std::vector<float> xw(static_cast<size_t>(steps) * four_h);
    for (int d = 0; d < 2; ++d) {
      const float* W = layer.w.data() + static_cast<size_t>(d) * four_h * layer.in;
      const float* R = layer.r.data() + static_cast<size_t>(d) * four_h * kHidden;
      const float* B = layer.b.data() + static_cast<size_t>(d) * 2 * four_h;
      for (int32_t j = 0; j < steps; ++j) {
        const float* xi = seq.data() + static_cast<size_t>(j) * width;
        float* dst = xw.data() + static_cast<size_t>(j) * four_h;
        for (int32_t g = 0; g < four_h; ++g) {
          dst[g] = B[g] + B[four_h + g] + DotF(xi, W + static_cast<size_t>(g) * layer.in, layer.in);
        }
      }
      std::vector<float> hs(kHidden, 0.f), cs(kHidden, 0.f), g(four_h);
      for (int32_t s = 0; s < steps; ++s) {
        const int32_t j = d == 0 ? s : steps - 1 - s;
        const float* xr = xw.data() + static_cast<size_t>(j) * four_h;
        for (int32_t q = 0; q < four_h; ++q) {
          g[q] = xr[q] + DotF(hs.data(), R + static_cast<size_t>(q) * kHidden, kHidden);
        }
        /* ONNX gate order: i, o, f, c */
        for (int32_t k = 0; k < kHidden; ++k) {
          const float ig = Sigmoid(g[k]);
          const float og = Sigmoid(g[kHidden + k]);
          const float fg = Sigmoid(g[2 * kHidden + k]);
          const float cand = std::tanh(g[3 * kHidden + k]);
          cs[k] = fg * cs[k] + ig * cand;
          hs[k] = og * std::tanh(cs[k]);
          out[static_cast<size_t>(j) * 2 * kHidden + d * kHidden + k] = hs[k];
        }
      }
    }
    seq.swap(out);
    width = 2 * kHidden;
  }
  for (int i = 0; i < 2; ++i) {
    std::vector<float> o(static_cast<size_t>(steps) * lin_out_[i]);
    for (int32_t j = 0; j < steps; ++j) {
      const float* xi = seq.data() + static_cast<size_t>(j) * width;
      float* row = o.data() + static_cast<size_t>(j) * lin_out_[i];
      std::copy(lin_b_[i].begin(), lin_b_[i].end(), row);
      AddMatVec(lin_w_[i].data(), static_cast<size_t>(lin_out_[i]), xi, static_cast<size_t>(lin_in_[i]), row);
    }
    Leaky(&o);
    seq.swap(o);
    width = lin_out_[i];
  }
  std::vector<float> lp(static_cast<size_t>(steps) * 7);
  for (int32_t j = 0; j < steps; ++j) {
    const float* xi = seq.data() + static_cast<size_t>(j) * width;
    float* row = lp.data() + static_cast<size_t>(j) * 7;
    std::copy(cls_b_.begin(), cls_b_.end(), row);
    AddMatVec(cls_w_.data(), 7, xi, static_cast<size_t>(cls_in_), row);
    float mx = -1e30f;
    for (int32_t q = 0; q < 7; ++q) mx = std::max(mx, row[q]);
    double sum = 0.0;
    for (int32_t q = 0; q < 7; ++q) sum += std::exp(static_cast<double>(row[q] - mx));
    const float lse = static_cast<float>(std::log(sum));
    for (int32_t q = 0; q < 7; ++q) row[q] = row[q] - mx - lse;
  }
  *frames = steps;
  return lp;
}

std::vector<int32_t> PyannoteSegmenter::Frames(const float* audio, int32_t n) const {
  std::vector<int32_t> cls;
  if (!loaded_ || n <= 0) return cls;
  if (n <= kSegWindow) {
    int32_t f = 0;
    const std::vector<float> lp = LogProbs(audio, n, &f);
    cls.resize(f);
    for (int32_t j = 0; j < f; ++j) {
      const float* r = lp.data() + static_cast<size_t>(j) * 7;
      cls[j] = static_cast<int32_t>(std::max_element(r, r + 7) - r);
    }
    return cls;
  }
  const int32_t n_frames = n / kSegFrameShift + 1;
  std::vector<double> acc(static_cast<size_t>(n_frames) * 7, 0.0);
  std::vector<double> cnt(n_frames, 0.0);
  const int32_t hop = kSegWindow / 2;
  std::vector<int32_t> starts;
  for (int32_t s = 0; s + kSegWindow <= n; s += hop) starts.push_back(s);
  if (starts.back() + kSegWindow < n) starts.push_back(n - kSegWindow);
  for (int32_t s : starts) {
    int32_t f = 0;
    const std::vector<float> lp = LogProbs(audio + s, kSegWindow, &f);
    const int32_t f0 = s / kSegFrameShift;
    const int32_t f1 = std::min(n_frames, f0 + f);
    for (int32_t j = f0; j < f1; ++j) {
      for (int32_t q = 0; q < 7; ++q)
        acc[static_cast<size_t>(j) * 7 + q] += std::exp(static_cast<double>(lp[static_cast<size_t>(j - f0) * 7 + q]));
      cnt[j] += 1.0;
    }
  }
  cls.resize(n_frames);
  for (int32_t j = 0; j < n_frames; ++j) {
    const double c = cnt[j] > 0 ? cnt[j] : 1.0;
    int32_t best = 0;
    for (int32_t q = 1; q < 7; ++q)
      if (acc[static_cast<size_t>(j) * 7 + q] / c > acc[static_cast<size_t>(j) * 7 + best] / c) best = q;
    cls[j] = best;
  }
  return cls;
}

}  // namespace sherpa_embed_asr
