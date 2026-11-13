/**
 * @file campplus_trunk.cpp
 * @brief CAM++ trunk/head embedder: knf fbank + sherpa's ORT.
 */
#include "sherpa_embed_asr/campplus_trunk.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

#ifndef SHERPA_EMBED_ASR_HAS_TRUNK
#define SHERPA_EMBED_ASR_HAS_TRUNK 0
#endif

#if SHERPA_EMBED_ASR_HAS_TRUNK
#include "kaldi-native-fbank/csrc/feature-fbank.h"
#include "kaldi-native-fbank/csrc/online-feature.h"
#include "onnxruntime_c_api.h"
#endif

namespace sherpa_embed_asr {

namespace {

[[maybe_unused]] void L2NormalizeLocal(std::vector<float>* v) {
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

#if SHERPA_EMBED_ASR_HAS_TRUNK

const OrtApi* OrtApiOrNull() {
  const OrtApiBase* base = OrtGetApiBase();
  if (!base || !base->GetApi) return nullptr;
  // Windows product DLL is ORT 1.24 (API 24). Ask for 24 first so GetApi
  // does not log "requested API version [28]" when headers are newer.
  if (const OrtApi* api = base->GetApi(24)) return api;
  return base->GetApi(ORT_API_VERSION);
}

std::string OrtErr(const OrtApi* api, OrtStatus* st) {
  if (!st) return {};
  const char* msg = api->GetErrorMessage(st);
  std::string out = msg ? msg : "ort error";
  api->ReleaseStatus(st);
  return out;
}

/* OrtStatus → bool; a failure status is released (its message kept). */
bool OrtOk(const OrtApi* api, OrtStatus* st, std::string* err = nullptr) {
  if (!st) return true;
  const std::string msg = OrtErr(api, st);
  if (err) *err = msg;
  return false;
}

/* emb_val (released here) → L2-normalised embedding. */
bool TakeEmbedding(const OrtApi* api, OrtValue* emb_val, std::vector<float>* emb,
                   std::string* err) {
  float* data = nullptr;
  OrtTensorTypeAndShapeInfo* info = nullptr;
  size_t count = 0;
  const bool ok = OrtOk(api, api->GetTensorMutableData(emb_val, reinterpret_cast<void**>(&data)), err) &&
                  data && OrtOk(api, api->GetTensorTypeAndShape(emb_val, &info), err) &&
                  OrtOk(api, api->GetTensorShapeElementCount(info, &count), err);
  if (info) api->ReleaseTensorTypeAndShapeInfo(info);
  if (ok) emb->assign(data, data + count);
  else if (err && err->empty()) *err = "null embedding";
  api->ReleaseValue(emb_val);
  if (!ok) return false;
  L2NormalizeLocal(emb);
  return true;
}

struct OrtSessionHolder {
  const OrtApi* api = nullptr;
  OrtSession* session = nullptr;
  ~OrtSessionHolder() {
    if (api && session) api->ReleaseSession(session);
  }
};

bool CreateOrtSession(const OrtApi* api, OrtEnv* env, const std::string& path,
                      int32_t threads, OrtSessionHolder* out, std::string* err) {
  OrtSessionOptions* opts = nullptr;
  OrtStatus* st = api->CreateSessionOptions(&opts);
  if (st) {
    if (err) *err = OrtErr(api, st);
    return false;
  }
  if (!OrtOk(api, api->SetIntraOpNumThreads(opts, threads > 0 ? threads : 1), err) ||
      !OrtOk(api, api->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL), err)) {
    api->ReleaseSessionOptions(opts);
    return false;
  }
  OrtSession* sess = nullptr;
#ifdef _WIN32
  // This ORT build's CreateSession takes a wide path.
  int nchars = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
  std::wstring wpath(nchars > 0 ? static_cast<size_t>(nchars) : 0, L'\0');
  if (nchars > 0) {
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), nchars);
  }
  st = api->CreateSession(env, wpath.c_str(), opts, &sess);
#else
  st = api->CreateSession(env, path.c_str(), opts, &sess);
#endif
  api->ReleaseSessionOptions(opts);
  if (st) {
    if (err) *err = path + ": " + OrtErr(api, st);
    return false;
  }
  out->api = api;
  out->session = sess;
  return true;
}

knf::FbankOptions MakeFbankOpts(int32_t sample_rate) {
  knf::FbankOptions o;
  o.frame_opts.samp_freq = static_cast<float>(sample_rate);
  o.frame_opts.dither = 0.0f;
  o.frame_opts.snip_edges = false;
  o.mel_opts.num_bins = 80;
  o.mel_opts.low_freq = 20.0f;
  /* Negative: Nyquist + high_freq (kaldi); -400 → 7600 Hz at 16 kHz. */
  o.mel_opts.high_freq = -400.0f;
  return o;
}

std::vector<float> ComputeFbank(const float* samples, int32_t n, int32_t sr,
                                int32_t* num_frames) {
  knf::OnlineFbank fbank(MakeFbankOpts(sr));
  fbank.AcceptWaveform(static_cast<float>(sr), samples, n);
  fbank.InputFinished();
  const int32_t nf = fbank.NumFramesReady();
  const int32_t dim = fbank.Dim();
  std::vector<float> frames(static_cast<size_t>(nf) * static_cast<size_t>(dim));
  for (int32_t i = 0; i < nf; ++i) {
    const float* row = fbank.GetFrame(i);
    std::memcpy(frames.data() + static_cast<size_t>(i) * dim, row,
                static_cast<size_t>(dim) * sizeof(float));
  }
  /* Global mean over time (CAM++ / 3D-Speaker training convention). */
  if (nf > 0 && dim > 0) {
    for (int32_t d = 0; d < dim; ++d) {
      double s = 0.0;
      for (int32_t i = 0; i < nf; ++i)
        s += frames[static_cast<size_t>(i) * dim + d];
      const float m = static_cast<float>(s / nf);
      for (int32_t i = 0; i < nf; ++i)
        frames[static_cast<size_t>(i) * dim + d] -= m;
    }
  }
  if (num_frames) *num_frames = nf;
  return frames;
}

bool RunTrunkHead(const OrtApi* api, OrtSession* trunk, OrtSession* head,
                  OrtAllocator* alloc, const float* frames, int32_t nf,
                  std::vector<float>* emb, std::string* err) {
  if (!frames || nf <= 0) return false;
  const int64_t trunk_shape[3] = {1, nf, 80};
  OrtMemoryInfo* mem = nullptr;
  OrtStatus* st =
      api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem);
  if (st) {
    if (err) *err = OrtErr(api, st);
    return false;
  }
  OrtValue* in_tensor = nullptr;
  st = api->CreateTensorWithDataAsOrtValue(
      mem, const_cast<float*>(frames),
      static_cast<size_t>(nf) * 80 * sizeof(float), trunk_shape, 3,
      ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in_tensor);
  api->ReleaseMemoryInfo(mem);
  if (st) {
    if (err) *err = OrtErr(api, st);
    return false;
  }

  const char* trunk_in[] = {"x"};
  char* trunk_out_name = nullptr;
  st = api->SessionGetOutputName(trunk, 0, alloc, &trunk_out_name);
  if (st) {
    api->ReleaseValue(in_tensor);
    if (err) *err = OrtErr(api, st);
    return false;
  }
  const char* trunk_outs[] = {trunk_out_name};
  OrtValue* feat_val = nullptr;
  st = api->Run(trunk, nullptr, trunk_in, &in_tensor, 1, trunk_outs, 1,
                &feat_val);
  api->ReleaseValue(in_tensor);
  if (st) {
    alloc->Free(alloc, trunk_out_name);
    if (err) *err = OrtErr(api, st);
    return false;
  }

  char* head_in_name = nullptr;
  st = api->SessionGetInputName(head, 0, alloc, &head_in_name);
  if (st) {
    api->ReleaseValue(feat_val);
    alloc->Free(alloc, trunk_out_name);
    if (err) *err = OrtErr(api, st);
    return false;
  }
  const char* head_ins[] = {head_in_name};
  const char* head_outs[] = {"embedding"};
  OrtValue* emb_val = nullptr;
  st = api->Run(head, nullptr, head_ins, &feat_val, 1, head_outs, 1, &emb_val);
  api->ReleaseValue(feat_val);
  alloc->Free(alloc, trunk_out_name);
  alloc->Free(alloc, head_in_name);
  if (st) {
    if (err) *err = OrtErr(api, st);
    return false;
  }

  return TakeEmbedding(api, emb_val, emb, err);
}

bool RunHeadOnFeat(const OrtApi* api, OrtSession* head, OrtAllocator* alloc,
                   float* feat, const int64_t* shape, size_t rank,
                   std::vector<float>* emb, std::string* err) {
  OrtMemoryInfo* mem = nullptr;
  OrtStatus* st =
      api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem);
  if (st) {
    if (err) *err = OrtErr(api, st);
    return false;
  }
  size_t nbytes = sizeof(float);
  for (size_t i = 0; i < rank; ++i) nbytes *= static_cast<size_t>(shape[i]);
  OrtValue* in_tensor = nullptr;
  st = api->CreateTensorWithDataAsOrtValue(mem, feat, nbytes, shape, rank,
                                           ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                                           &in_tensor);
  api->ReleaseMemoryInfo(mem);
  if (st) {
    if (err) *err = OrtErr(api, st);
    return false;
  }
  char* head_in_name = nullptr;
  st = api->SessionGetInputName(head, 0, alloc, &head_in_name);
  if (st) {
    api->ReleaseValue(in_tensor);
    if (err) *err = OrtErr(api, st);
    return false;
  }
  const char* head_ins[] = {head_in_name};
  const char* head_outs[] = {"embedding"};
  OrtValue* emb_val = nullptr;
  st = api->Run(head, nullptr, head_ins, &in_tensor, 1, head_outs, 1, &emb_val);
  api->ReleaseValue(in_tensor);
  alloc->Free(alloc, head_in_name);
  if (st) {
    if (err) *err = OrtErr(api, st);
    return false;
  }
  return TakeEmbedding(api, emb_val, emb, err);
}

#endif  /* SHERPA_EMBED_ASR_HAS_TRUNK */

}  // namespace

struct CampplusTrunkEmbedder::Impl {
#if SHERPA_EMBED_ASR_HAS_TRUNK
  const OrtApi* api = nullptr;
  OrtEnv* env = nullptr;
  OrtAllocator* alloc = nullptr;
  OrtSessionHolder trunk;
  OrtSessionHolder head;
  CampplusTrunkOptions opt;
  ~Impl() {
    if (api && env) api->ReleaseEnv(env);
  }
#endif
};

CampplusTrunkEmbedder::CampplusTrunkEmbedder()
    : impl_(std::make_unique<Impl>()) {}

CampplusTrunkEmbedder::~CampplusTrunkEmbedder() = default;

bool CampplusTrunkEmbedder::Load(const CampplusTrunkOptions& opt,
                                 std::string* err) {
#if !SHERPA_EMBED_ASR_HAS_TRUNK
  (void)opt;
  if (err) *err = "trunk embedder not built (SHERPA_EMBED_ASR_HAS_TRUNK=0)";
  return false;
#else
  const OrtApi* api = OrtApiOrNull();
  if (!api) {
    if (err) *err = "OrtGetApiBase failed";
    return false;
  }
  impl_ = std::make_unique<Impl>();
  impl_->api = api;
  impl_->opt = opt;
  OrtStatus* st =
      api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "campplus_trunk", &impl_->env);
  if (st) {
    if (err) *err = OrtErr(api, st);
    return false;
  }
  st = api->GetAllocatorWithDefaultOptions(&impl_->alloc);
  if (st) {
    if (err) *err = OrtErr(api, st);
    return false;
  }
  if (!CreateOrtSession(api, impl_->env, opt.trunk_model, opt.num_threads,
                        &impl_->trunk, err))
    return false;
  if (!CreateOrtSession(api, impl_->env, opt.head_model, opt.num_threads,
                        &impl_->head, err))
    return false;
  return true;
#endif
}

bool CampplusTrunkEmbedder::Loaded() const {
#if SHERPA_EMBED_ASR_HAS_TRUNK
  return impl_ && impl_->trunk.session && impl_->head.session;
#else
  return false;
#endif
}

std::vector<float> CampplusTrunkEmbedder::FbankFrames(const float* samples,
                                                      int32_t n,
                                                      int32_t* num_frames) const {
#if !SHERPA_EMBED_ASR_HAS_TRUNK
  (void)samples;
  (void)n;
  if (num_frames) *num_frames = 0;
  return {};
#else
  if (!Loaded() || !samples || n <= 0) {
    if (num_frames) *num_frames = 0;
    return {};
  }
  return ComputeFbank(samples, n, impl_->opt.sample_rate, num_frames);
#endif
}

std::vector<float> CampplusTrunkEmbedder::Embed(const float* samples,
                                                int32_t n) const {
#if !SHERPA_EMBED_ASR_HAS_TRUNK
  (void)samples;
  (void)n;
  return {};
#else
  if (!Loaded() || !samples || n <= 0) return {};
  int32_t nf = 0;
  std::vector<float> frames =
      ComputeFbank(samples, n, impl_->opt.sample_rate, &nf);
  if (nf <= 0) return {};
  std::vector<float> emb;
  std::string err;
  if (!RunTrunkHead(impl_->api, impl_->trunk.session, impl_->head.session,
                    impl_->alloc, frames.data(), nf, &emb, &err))
    return {};
  return emb;
#endif
}

#if SHERPA_EMBED_ASR_HAS_TRUNK
namespace {

int32_t SampleToFrame(int32_t sample, int32_t sr) {
  /* 10 ms frame shift; snip_edges=false yields ~duration/shift frames. */
  return sample * 100 / sr;
}

}  // namespace
#endif

std::vector<std::vector<float>> CampplusTrunkEmbedder::EmbedWindowsPerTrunk(
    const float* audio, int32_t n, const std::vector<int32_t>& starts,
    int32_t win) const {
  std::vector<std::vector<float>> out(starts.size());
#if !SHERPA_EMBED_ASR_HAS_TRUNK
  (void)audio;
  (void)n;
  (void)win;
  return out;
#else
  if (!Loaded() || !audio || n <= 0 || win <= 0 || starts.empty()) return out;
  int32_t nf = 0;
  std::vector<float> frames =
      ComputeFbank(audio, n, impl_->opt.sample_rate, &nf);
  if (nf <= 0) return out;
  const int32_t sr = impl_->opt.sample_rate;
  for (size_t i = 0; i < starts.size(); ++i) {
    const int32_t s = starts[i];
    if (s < 0 || s + win > n) continue;
    const int32_t f0 = SampleToFrame(s, sr);
    const int32_t f1 = SampleToFrame(s + win, sr);
    if (f0 < 0 || f1 > nf || f1 <= f0) continue;
    const int32_t nw = f1 - f0;
    std::vector<float> slice(static_cast<size_t>(nw) * 80);
    std::memcpy(slice.data(), frames.data() + static_cast<size_t>(f0) * 80,
                slice.size() * sizeof(float));
    std::string err;
    if (!RunTrunkHead(impl_->api, impl_->trunk.session, impl_->head.session,
                      impl_->alloc, slice.data(), nw, &out[i], &err))
      out[i].clear();
  }
  return out;
#endif
}

std::vector<std::vector<float>> CampplusTrunkEmbedder::EmbedWindows(
    const float* audio, int32_t n, const std::vector<int32_t>& starts,
    int32_t win) const {
  std::vector<std::vector<float>> out(starts.size());
#if !SHERPA_EMBED_ASR_HAS_TRUNK
  (void)audio;
  (void)n;
  (void)win;
  return out;
#else
  if (!Loaded() || !audio || n <= 0 || win <= 0 || starts.empty()) return out;

  if (!impl_->opt.share_trunk) {
    for (size_t i = 0; i < starts.size(); ++i) {
      const int32_t s = starts[i];
      if (s < 0 || s + win > n) continue;
      out[i] = Embed(audio + s, win);
    }
    return out;
  }

  int32_t nf = 0;
  std::vector<float> frames =
      ComputeFbank(audio, n, impl_->opt.sample_rate, &nf);
  if (nf <= 0) return out;

  /* One trunk on the whole utterance. */
  const int64_t trunk_shape[3] = {1, nf, 80};
  OrtMemoryInfo* mem = nullptr;
  OrtStatus* st = impl_->api->CreateCpuMemoryInfo(
      OrtArenaAllocator, OrtMemTypeDefault, &mem);
  if (st) {
    impl_->api->ReleaseStatus(st);
    return out;
  }
  OrtValue* in_tensor = nullptr;
  st = impl_->api->CreateTensorWithDataAsOrtValue(
      mem, frames.data(), static_cast<size_t>(nf) * 80 * sizeof(float),
      trunk_shape, 3, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in_tensor);
  impl_->api->ReleaseMemoryInfo(mem);
  if (st) {
    impl_->api->ReleaseStatus(st);
    return out;
  }
  char* trunk_out_name = nullptr;
  st = impl_->api->SessionGetOutputName(impl_->trunk.session, 0, impl_->alloc,
                                        &trunk_out_name);
  if (st) {
    impl_->api->ReleaseValue(in_tensor);
    impl_->api->ReleaseStatus(st);
    return out;
  }
  const char* trunk_in[] = {"x"};
  const char* trunk_outs[] = {trunk_out_name};
  OrtValue* feat_val = nullptr;
  st = impl_->api->Run(impl_->trunk.session, nullptr, trunk_in, &in_tensor, 1,
                       trunk_outs, 1, &feat_val);
  impl_->api->ReleaseValue(in_tensor);
  impl_->alloc->Free(impl_->alloc, trunk_out_name);
  if (st) {
    impl_->api->ReleaseStatus(st);
    return out;
  }

  float* feat_data = nullptr;
  st = impl_->api->GetTensorMutableData(feat_val,
                                        reinterpret_cast<void**>(&feat_data));
  if (st || !feat_data) {
    if (st) impl_->api->ReleaseStatus(st);
    impl_->api->ReleaseValue(feat_val);
    return out;
  }
  OrtTensorTypeAndShapeInfo* info = nullptr;
  OrtStatus* st_info =
      impl_->api->GetTensorTypeAndShape(feat_val, &info);
  if (st_info) {
    impl_->api->ReleaseStatus(st_info);
    impl_->api->ReleaseValue(feat_val);
    return out;
  }
  size_t rank = 0;
  std::vector<int64_t> feat_shape;
  bool shape_ok = OrtOk(impl_->api, impl_->api->GetDimensionsCount(info, &rank));
  if (shape_ok) {
    feat_shape.resize(rank);
    shape_ok = OrtOk(impl_->api, impl_->api->GetDimensions(info, feat_shape.data(), rank));
  }
  impl_->api->ReleaseTensorTypeAndShapeInfo(info);
  if (!shape_ok) {
    impl_->api->ReleaseValue(feat_val);
    return out;
  }
  /* Expected (1, 512, T'). */
  if (rank != 3 || feat_shape[0] != 1 || feat_shape[1] <= 0) {
    impl_->api->ReleaseValue(feat_val);
    return out;
  }
  const int32_t channels = static_cast<int32_t>(feat_shape[1]);
  const int32_t t_feat = static_cast<int32_t>(feat_shape[2]);
  const int32_t sr = impl_->opt.sample_rate;

  for (size_t i = 0; i < starts.size(); ++i) {
    const int32_t s = starts[i];
    if (s < 0 || s + win > n) continue;
    const int32_t f0 = SampleToFrame(s, sr);
    const int32_t f1 = SampleToFrame(s + win, sr);
    /* Trunk downsamples time by 2. */
    int32_t c0 = f0 / 2;
    int32_t c1 = f1 / 2;
    if (c0 < 0) c0 = 0;
    if (c1 > t_feat) c1 = t_feat;
    if (c1 <= c0) {
      /* Crop collapsed (edge/short): match per-window Embed quality. */
      out[i] = Embed(audio + s, win);
      continue;
    }
    const int32_t tw = c1 - c0;
    std::vector<float> crop(static_cast<size_t>(channels) *
                            static_cast<size_t>(tw));
    for (int32_t t = 0; t < tw; ++t) {
      for (int32_t c = 0; c < channels; ++c) {
        crop[static_cast<size_t>(c) * tw + t] =
            feat_data[static_cast<size_t>(c) * t_feat + (c0 + t)];
      }
    }
    const int64_t head_shape[3] = {1, channels, tw};
    std::string e;
    if (!RunHeadOnFeat(impl_->api, impl_->head.session, impl_->alloc,
                       crop.data(), head_shape, 3, &out[i], &e) ||
        out[i].empty()) {
      out[i] = Embed(audio + s, win);
    }
  }
  impl_->api->ReleaseValue(feat_val);
  return out;
#endif
}

bool OptimizeOnnxModel(const std::string& src, const std::string& dst, std::string* err) {
#if SHERPA_EMBED_ASR_HAS_TRUNK
  const OrtApi* api = OrtApiOrNull();
  if (!api) {
    if (err) *err = "onnxruntime not available";
    return false;
  }
  OrtEnv* env = nullptr;
  if (!OrtOk(api, api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "optimize", &env), err)) return false;
  OrtSessionOptions* opts = nullptr;
  bool ok = OrtOk(api, api->CreateSessionOptions(&opts), err);
#ifdef _WIN32
  auto wide = [](const std::string& u8) {
    int n = MultiByteToWideChar(CP_UTF8, 0, u8.c_str(), -1, nullptr, 0);
    std::wstring w(n > 0 ? static_cast<size_t>(n) : 0, L'\0');
    if (n > 0) MultiByteToWideChar(CP_UTF8, 0, u8.c_str(), -1, w.data(), n);
    return w;
  };
  const std::wstring psrc = wide(src), pdst = wide(dst);
#else
  const std::string& psrc = src;
  const std::string& pdst = dst;
#endif
  /* basic: constant folding and redundant-node removal with standard ONNX
   * operators only, so the file runs on any execution provider and CPU
   * (extended adds CPU-provider fused operators: start 0.80 s instead of
   * 0.96 s here, but not portable to the opt-in OpenVINO provider) */
  ok = ok && OrtOk(api, api->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_BASIC), err) &&
       OrtOk(api, api->SetOptimizedModelFilePath(opts, pdst.c_str()), err);
  OrtSession* sess = nullptr;
  if (ok) ok = OrtOk(api, api->CreateSession(env, psrc.c_str(), opts, &sess), err);
  if (sess) api->ReleaseSession(sess);
  if (opts) api->ReleaseSessionOptions(opts);
  api->ReleaseEnv(env);
  return ok;
#else
  (void)src;
  (void)dst;
  if (err) *err = "built without onnxruntime access (SHERPA_EMBED_ASR_WITH_TRUNK)";
  return false;
#endif
}

}  // namespace sherpa_embed_asr
