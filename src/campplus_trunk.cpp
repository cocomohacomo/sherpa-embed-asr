/**
 * @file campplus_trunk.cpp
 * @brief CAM++ trunk/head embedder: fbank.hpp + sherpa's onnxruntime (ort_session.hpp).
 */
#include "sherpa_embed_asr/campplus_trunk.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "fbank.hpp"
#include "ort_session.hpp"
#include "sherpa_runtime.hpp"

namespace sherpa_embed_asr {

#if SHERPA_EMBED_ASR_HAS_TRUNK
namespace {

constexpr int32_t kBins = Fbank::kBins;

void L2NormalizeLocal(std::vector<float>* v) {
  double n2 = 0.0;
  for (float x : *v) n2 += static_cast<double>(x) * x;
  const double n = std::sqrt(n2);
  if (n <= 1e-12) {
    std::fill(v->begin(), v->end(), 0.f);
    if (!v->empty()) (*v)[0] = 1.f;
    return;
  }
  for (float& x : *v) x = static_cast<float>(x / n);
}

/* 10 ms frame shift; both edges framed: ~duration / shift frames. */
int32_t SampleToFrame(int32_t sample, int32_t sr) {
  return static_cast<int32_t>(static_cast<int64_t>(sample) * 100 / sr); /* past 22 min an int32 overflows */
}

}  // namespace

struct CampplusTrunkEmbedder::Impl {
  const OrtApi* api = nullptr;
  OrtHandle<OrtEnv> env; /* before the models: they go first */
  OrtModel trunk, head;
  std::unique_ptr<const Fbank> fbank;
  CampplusTrunkOptions opt;

  /* fbank less its mean over time (CAM++ / 3D-Speaker training convention) */
  std::vector<float> Features(const float* samples, int32_t n, int32_t* frames) const {
    std::vector<float> x = fbank->Compute(samples, n, frames);
    for (size_t d = 0; d < kBins && !x.empty(); ++d) {
      double sum = 0.0;
      for (size_t i = d; i < x.size(); i += kBins) sum += x[i];
      const float mean = static_cast<float>(sum / *frames);
      for (size_t i = d; i < x.size(); i += kBins) x[i] -= mean;
    }
    return x;
  }

  OrtHandle<OrtValue> Trunk(const float* x, int32_t frames) const {
    OrtTensors io(api);
    return trunk.Run(io.Of(x, {1, frames, kBins}));
  }

  std::vector<float> Head(const OrtValue* feat) const {
    const OrtHandle<OrtValue> out = head.Run(feat);
    const OrtView v = ViewOf(api, out.get());
    const float* data = static_cast<const float*>(v.data);
    std::vector<float> emb(data, data + v.count);
    L2NormalizeLocal(&emb);
    return emb;
  }

  /* trunk + head on `frames` rows of features; {}: onnxruntime failed */
  std::vector<float> Run(const float* x, int32_t frames) const {
    try {
      return Head(Trunk(x, frames).get());
    } catch (const std::exception&) {
      return {};
    }
  }
};

CampplusTrunkEmbedder::CampplusTrunkEmbedder() : impl_(std::make_unique<Impl>()) {}
CampplusTrunkEmbedder::~CampplusTrunkEmbedder() = default;

bool CampplusTrunkEmbedder::Load(const CampplusTrunkOptions& opt, std::string* err) {
  impl_ = std::make_unique<Impl>();
  auto m = std::make_unique<Impl>();
  m->api = SherpaOrtApi();
  if (!m->api) {
    if (err) *err = "no usable onnxruntime (1.17 or later) next to sherpa-onnx";
    return false;
  }
  m->opt = opt;
  std::string file;
  try {
    OrtCheck(m->api, m->api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "campplus_trunk", m->env.Out(m->api)));
    const auto options = OrtOptions(m->api, opt.num_threads);
    for (auto [model, path] : {std::pair{&m->trunk, &opt.trunk_model}, std::pair{&m->head, &opt.head_model}}) {
      file = *path + ": ";
      model->Open(m->api, m->env.get(), *path, options.get());
      if (model->in().size() != 1 || model->out().size() != 1) throw std::runtime_error("not one input and one output");
    }
    file.clear();
    m->fbank = std::make_unique<const Fbank>(opt.sample_rate);
  } catch (const std::exception& e) {
    if (err) *err = file + e.what();
    return false;
  }
  impl_ = std::move(m);
  return true;
}

bool CampplusTrunkEmbedder::Loaded() const { return impl_->fbank != nullptr; }

std::vector<float> CampplusTrunkEmbedder::Embed(const float* samples, int32_t n) const {
  if (!Loaded() || !samples || n <= 0) return {};
  int32_t nf = 0;
  const std::vector<float> x = impl_->Features(samples, n, &nf);
  return nf > 0 ? impl_->Run(x.data(), nf) : std::vector<float>{};
}

std::vector<std::vector<float>> CampplusTrunkEmbedder::EmbedWindowsPerTrunk(
    const float* audio, int32_t n, const std::vector<int32_t>& starts, int32_t win) const {
  std::vector<std::vector<float>> out(starts.size());
  if (!Loaded() || !audio || n <= 0 || win <= 0 || starts.empty()) return out;
  int32_t nf = 0;
  const std::vector<float> x = impl_->Features(audio, n, &nf);
  const int32_t sr = impl_->opt.sample_rate;
  for (size_t i = 0; i < starts.size(); ++i) {
    const int32_t s = starts[i];
    if (s < 0 || s + win > n) continue;
    const int32_t f0 = SampleToFrame(s, sr);
    const int32_t f1 = SampleToFrame(s + win, sr);
    if (f1 > nf || f1 <= f0) continue;
    out[i] = impl_->Run(x.data() + static_cast<size_t>(f0) * kBins, f1 - f0);
  }
  return out;
}

std::vector<std::vector<float>> CampplusTrunkEmbedder::EmbedWindows(
    const float* audio, int32_t n, const std::vector<int32_t>& starts, int32_t win) const {
  std::vector<std::vector<float>> out(starts.size());
  if (!Loaded() || !audio || n <= 0 || win <= 0 || starts.empty()) return out;
  if (!impl_->opt.share_trunk) {
    for (size_t i = 0; i < starts.size(); ++i)
      if (starts[i] >= 0 && starts[i] + win <= n) out[i] = Embed(audio + starts[i], win);
    return out;
  }

  int32_t nf = 0;
  const std::vector<float> x = impl_->Features(audio, n, &nf);
  if (nf <= 0) return out;
  /* One trunk on the whole utterance: (1, channels, T'). */
  OrtHandle<OrtValue> feat;
  OrtView view;
  try {
    feat = impl_->Trunk(x.data(), nf);
    view = ViewOf(impl_->api, feat.get());
  } catch (const std::exception&) {
    return out;
  }
  if (view.shape.size() != 3 || view.shape[0] != 1 || view.shape[1] <= 0) return out;
  const float* feat_data = static_cast<const float*>(view.data);
  const size_t channels = static_cast<size_t>(view.shape[1]);
  const int32_t t_feat = static_cast<int32_t>(view.shape[2]);
  const int32_t sr = impl_->opt.sample_rate;
  std::vector<float> crop;
  for (size_t i = 0; i < starts.size(); ++i) {
    const int32_t s = starts[i];
    if (s < 0 || s + win > n) continue;
    /* Trunk downsamples time by 2. */
    const int32_t c0 = SampleToFrame(s, sr) / 2;
    const int32_t c1 = std::min(SampleToFrame(s + win, sr) / 2, t_feat);
    if (c1 > c0) {
      const size_t tw = static_cast<size_t>(c1 - c0);
      crop.resize(channels * tw);
      for (size_t c = 0; c < channels; ++c)
        std::memcpy(crop.data() + c * tw, feat_data + c * static_cast<size_t>(t_feat) + c0, tw * sizeof(float));
      try {
        OrtTensors io(impl_->api);
        out[i] = impl_->Head(io.Of(crop.data(), {1, view.shape[1], c1 - c0}));
      } catch (const std::exception&) {
        out[i].clear();
      }
    }
    /* the crop collapsed (edge / short) or failed: the window alone */
    if (out[i].empty()) out[i] = Embed(audio + s, win);
  }
  return out;
}

bool OptimizeOnnxModel(const std::string& src, const std::string& dst, std::string* err) {
  const OrtApi* api = SherpaOrtApi();
  if (!api) {
    if (err) *err = "onnxruntime not available";
    return false;
  }
  try {
    OrtOptimizeFile(api, src, dst);
    return true;
  } catch (const std::exception& e) {
    if (err) *err = e.what();
    return false;
  }
}

#else /* built without onnxruntime access */

struct CampplusTrunkEmbedder::Impl {};
CampplusTrunkEmbedder::CampplusTrunkEmbedder() = default;
CampplusTrunkEmbedder::~CampplusTrunkEmbedder() = default;
bool CampplusTrunkEmbedder::Load(const CampplusTrunkOptions&, std::string* err) {
  if (err) *err = "trunk embedder not built (SHERPA_EMBED_ASR_HAS_TRUNK=0)";
  return false;
}
bool CampplusTrunkEmbedder::Loaded() const { return false; }
std::vector<float> CampplusTrunkEmbedder::Embed(const float*, int32_t) const { return {}; }
std::vector<std::vector<float>> CampplusTrunkEmbedder::EmbedWindows(const float*, int32_t, const std::vector<int32_t>& starts,
                                                                    int32_t) const {
  return std::vector<std::vector<float>>(starts.size());
}
std::vector<std::vector<float>> CampplusTrunkEmbedder::EmbedWindowsPerTrunk(const float*, int32_t,
                                                                            const std::vector<int32_t>& starts, int32_t) const {
  return std::vector<std::vector<float>>(starts.size());
}
bool OptimizeOnnxModel(const std::string&, const std::string&, std::string* err) {
  if (err) *err = "built without onnxruntime access (SHERPA_EMBED_ASR_WITH_TRUNK)";
  return false;
}

#endif

}  // namespace sherpa_embed_asr
