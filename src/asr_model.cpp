/**
 * @file asr_model.cpp
 * @brief The ASR model's files, recognizers and one decode (asr_model.hpp).
 */
#include "asr_model.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <system_error>

#include "path_util.hpp"
#include "transducer.hpp"

namespace sherpa_embed_asr {
namespace {

bool Exists(const std::string& p) {
  std::error_code ec;
  return !p.empty() && std::filesystem::is_regular_file(FsPath(p), ec);
}

/* 8-bit weights by the usual names: encoder.int8.onnx, encoder.q8.onnx */
bool EightBit(const std::string& name) {
  return name.find(".int8.") != std::string::npos || name.find(".q8.") != std::string::npos;
}

/* the folder's <part>*.onnx, int8 first ("" when there is none) */
std::string FindPart(const std::string& dir, const std::string& part) {
  std::string best;
  std::error_code ec;
  for (const auto& f : std::filesystem::directory_iterator(FsPath(dir), ec)) {
    const std::string name = f.path().filename().u8string();
    if (name.rfind(part, 0) != 0 || f.path().extension() != ".onnx") continue;
    const bool int8 = EightBit(name);
    /* sorted choice: the same file whatever order the folder lists */
    const bool best_int8 = EightBit(best);
    if (best.empty() || (int8 && !best_int8) || (int8 == best_int8 && name < best)) best = name;
  }
  return best.empty() ? std::string() : JoinPath(dir, best);
}

}  // namespace

std::string TransducerFiles::Missing() const {
  std::string m;
  const std::pair<const char*, const std::string*> parts[] = {
      {"encoder", &encoder}, {"decoder", &decoder}, {"joiner", &joiner}, {"tokens", &tokens}};
  for (const auto& [name, path] : parts)
    if (!Exists(*path)) m += (m.empty() ? "" : " ") + std::string(name);
  return m;
}

TransducerFiles FindTransducer(const std::string& dir, const TransducerFiles& wanted) {
  auto in_dir = [&](const std::string& p) {
    if (p.empty()) return p;
    return FsPath(p).is_absolute() ? p : JoinPath(dir, p);
  };
  auto part = [&](const std::string& want, const char* name) {
    const std::string w = in_dir(want);
    return Exists(w) ? w : FindPart(dir, name);
  };
  TransducerFiles f;
  f.dir = dir;
  f.encoder = part(wanted.encoder, "encoder");
  f.decoder = part(wanted.decoder, "decoder");
  f.joiner = part(wanted.joiner, "joiner");
  const std::string tok = in_dir(wanted.tokens);
  f.tokens = Exists(tok) ? tok : JoinPath(dir, "tokens.txt");
  return f;
}

double MeanLogprob(const RawDecode& d, double none) {
  if (d.logprobs.empty()) return none;
  double sum = 0.0;
  for (float v : d.logprobs) sum += v;
  return sum / static_cast<double>(d.logprobs.size());
}

#if SHERPA_EMBED_ASR_HAS_SHERPA
namespace {

const SherpaOnnxOfflineRecognizer* CreateSherpa(const TransducerFiles& files, const DecodeSpec& spec) {
  SherpaOnnxOfflineRecognizerConfig c;
  std::memset(&c, 0, sizeof(c));
  const std::string enc = NativeModelPath(files.encoder), dec = NativeModelPath(files.decoder),
                    joi = NativeModelPath(files.joiner), tok = NativeModelPath(files.tokens);
  c.model_config.transducer.encoder = enc.c_str();
  c.model_config.transducer.decoder = dec.c_str();
  c.model_config.transducer.joiner = joi.c_str();
  c.model_config.tokens = tok.c_str();
  /* Given, sherpa-onnx does not open the encoder an extra time to read the
   * model type from its metadata: recognizer creation 2.3-3.0 s -> 1.1 s. */
  c.model_config.model_type = "transducer";
  c.model_config.num_threads = spec.threads;
  c.model_config.debug = spec.debug ? 1 : 0;
  c.model_config.provider = spec.provider.c_str();
  /* sherpa-onnx cannot switch the decoder of a made recognizer (SetConfig
   * keeps greedy search; checked), so beam search needs its own */
  c.decoding_method = spec.beam ? "modified_beam_search" : "greedy_search";
  c.max_active_paths = spec.max_active_paths;
  c.hotwords_score = spec.hotwords_score;
  c.blank_penalty = spec.blank_penalty;
  c.feat_config.sample_rate = kAsrSampleRate;
  c.feat_config.feature_dim = kAsrFeatureDim;
  return SherpaOnnxCreateOfflineRecognizer(&c);
}

bool DecodeSherpa(const SherpaOnnxOfflineRecognizer* rec, const float* audio, int32_t n, const std::string& hotwords,
                  RawDecode* out) {
  const SherpaOnnxOfflineStream* stream = hotwords.empty()
                                              ? SherpaOnnxCreateOfflineStream(rec)
                                              : SherpaOnnxCreateOfflineStreamWithHotwords(rec, hotwords.c_str());
  if (!stream) return false;
  SherpaOnnxAcceptWaveformOffline(stream, kAsrSampleRate, audio, n);
  SherpaOnnxDecodeOfflineStream(rec, stream);
  const SherpaOnnxOfflineRecognizerResult* r = SherpaOnnxGetOfflineStreamResult(stream);
  if (r) {
    if (r->text) out->text = r->text;
    for (int32_t i = 0; i < r->count; ++i) {
      if (r->tokens_arr) out->tokens.emplace_back(r->tokens_arr[i] ? r->tokens_arr[i] : "");
      if (r->timestamps) out->times.push_back(r->timestamps[i]);
#if defined(SHERPA_EMBED_ASR_HAS_YS_LOG_PROBS)
      if (r->ys_log_probs) out->logprobs.push_back(r->ys_log_probs[i]);
#endif
    }
    SherpaOnnxDestroyOfflineRecognizerResult(r);
  }
  SherpaOnnxDestroyOfflineStream(stream);
  return true;
}

/* the blank penalty is for greedy search only (docs/COVERAGE.md §12) */
DecodeSpec Normal(DecodeSpec s) {
  s.max_active_paths = std::max(1, s.max_active_paths);
  s.blank_penalty = s.beam ? 0.f : std::max(0.f, s.blank_penalty);
  return s;
}

}  // namespace

std::shared_ptr<const AsrRecognizer> AsrRecognizer::Create(const TransducerFiles& files, const DecodeSpec& spec) {
  std::shared_ptr<AsrRecognizer> r(new AsrRecognizer());
  r->spec_ = Normal(spec);
  if (spec.native && spec.provider == "cpu") {
    std::string why;
    r->model_ = Transducer::Load(files, spec.threads, &why);
    if (r->model_) return r;
    if (spec.debug) std::fprintf(stderr, "asr: sherpa-onnx recognizer used (%s)\n", why.c_str());
  }
  r->sherpa_ = CreateSherpa(files, r->spec_);
  return r->sherpa_ ? r : nullptr;
}

AsrRecognizer::~AsrRecognizer() {
  if (sherpa_) SherpaOnnxDestroyOfflineRecognizer(sherpa_);
}

std::shared_ptr<const AsrRecognizer> AsrRecognizer::With(const DecodeSpec& spec) const {
  if (!model_) return nullptr;
  std::shared_ptr<AsrRecognizer> r(new AsrRecognizer());
  r->spec_ = Normal(spec);
  r->model_ = model_;
  return r;
}

void AsrRecognizer::ReleaseMemory() const {
  if (model_) model_->ReleaseMemory();
}

bool AsrRecognizer::Decode(const float* audio, int32_t n, const std::string& hotwords, RawDecode* out, Encoding use) const {
  *out = RawDecode{};
  const auto w0 = std::chrono::steady_clock::now();
  bool ok = true;
  if (model_) model_->Decode(audio, n, spec_, hotwords, out, use);
  else ok = DecodeSherpa(sherpa_, audio, n, hotwords, out);
  out->wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
  return ok;
}
#endif

}  // namespace sherpa_embed_asr
