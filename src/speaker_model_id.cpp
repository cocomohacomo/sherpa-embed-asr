/**
 * @file speaker_model_id.cpp
 * @brief The speaker model's id: its embedding of a fixed sound.
 */
#include "speaker_model_id.hpp"

#include <algorithm>
#include <cmath>

#include "oed/store.hpp"

namespace sherpa_embed_asr {
namespace {
constexpr const char* kPrefix = "emb1:";
/* The same model in another form (split / whole, another CPU): 0.99 and more. Other models: 0.2
 * and less; retrained weights leave it soon (1 % noise on them: 0.97). */
constexpr double kSameModel = 0.98;

bool Decode(const std::string& id, std::vector<int>* v) {
  const std::string prefix = kPrefix;
  if (id.compare(0, prefix.size(), prefix) != 0) return false;
  const std::string hex = id.substr(prefix.size());
  if (hex.empty() || hex.size() % 2) return false;
  auto digit = [](char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1; };
  v->clear();
  for (size_t i = 0; i < hex.size(); i += 2) {
    const int a = digit(hex[i]), b = digit(hex[i + 1]);
    if (a < 0 || b < 0) return false;
    const int x = a * 16 + b;
    v->push_back(x > 127 ? x - 256 : x);
  }
  return true;
}

double Cosine(const std::vector<int>& a, const std::vector<int>& b) {
  if (a.size() != b.size()) return 0.0;
  double ab = 0.0, aa = 0.0, bb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    ab += a[i] * b[i];
    aa += a[i] * a[i];
    bb += b[i] * b[i];
  }
  return aa > 0.0 && bb > 0.0 ? ab / std::sqrt(aa * bb) : 0.0;
}

/* Ids written before the "emb1:" ones: "campplus" (every store), "<file>@<bytes>" (bundles).
 * All from the model shipped until 0.20, whatever ships now. */
bool OldShippedName(const std::string& id) {
  return id.empty() || id == "campplus" || id.find("campplus_sv_zh-cn_16k-common") != std::string::npos;
}
}  // namespace

std::vector<float> SpeakerProbeSound(int32_t sample_rate) {
  /* pulses between 110 and 200 Hz through one resonance, a little noise */
  const int32_t sr = sample_rate > 0 ? sample_rate : 16000;
  std::vector<float> x(static_cast<size_t>(sr) * 3);
  uint32_t seed = 1;
  double phase = 0.0, y1 = 0.0, y2 = 0.0;
  for (size_t i = 0; i < x.size(); ++i) {
    seed = (seed * 1103515245u + 12345u) & 0x7fffffffu;
    const double noise = static_cast<double>(seed >> 15) / 32768.0 - 1.0;
    const double t = static_cast<double>(i % static_cast<size_t>(sr / 2)) / (sr / 2);
    phase += (110.0 + 90.0 * (1.0 - std::fabs(2.0 * t - 1.0))) / sr;
    double e = 0.02 * noise;
    if (phase >= 1.0) {
      phase -= 1.0;
      e += 1.0;
    }
    const double v = e + 1.3 * y1 - 0.7 * y2;
    y2 = y1;
    y1 = v;
    x[i] = static_cast<float>(0.1 * v);
  }
  return x;
}

std::string SpeakerModelId(const std::vector<float>& embedding) {
  float top = 0.f;
  for (float v : embedding) top = std::max(top, std::fabs(v));
  if (!(top > 0.f)) return {};
  std::string id = kPrefix;
  for (float v : embedding) {
    const int q = static_cast<int>(std::lround(v / top * 127.f)) & 0xff;
    id += "0123456789abcdef"[q >> 4];
    id += "0123456789abcdef"[q & 15];
  }
  return id;
}

const std::string& ShippedSpeakerModelId() {
  static const std::string id = std::string(kPrefix) +
      "ac1645fbe84de119f422f7231ef952ed04da7f08e1ab9516e232052e2c5fc9101b150ae3c510e20d2238ae47c903192b"
      "f7f31213ec9617e312cf04f90eefef8dea0e14f5185acd1cc637be28011b3119d9e71c0aebc82727100bd81ff3e1e803"
      "f2c4c3dc20dff73006043a73cd351719292c5a3a040b12321dd9a3ccbf07eac3f5e50d4af11a0af6e4e3f3ad50a0c9b6"
      "40f70511fadfef38183a2025da22e0d42104fac2e72bddcbbdd7ba1e43ded80a0ae1f62a01482337ef0df62aba29e551";
  return id;
}

ModelMatch CompareSpeakerModels(const std::string& stored, const std::string& current) {
  std::vector<int> a, b;
  if (!Decode(current, &b)) return ModelMatch::kUnknown;
  if (!Decode(stored, &a)) {
    if (OldShippedName(stored)) return CompareSpeakerModels(ShippedSpeakerModelId(), current);
    /* another model's file name while the shipped one runs */
    if (stored.find(".onnx") != std::string::npos &&
        CompareSpeakerModels(ShippedSpeakerModelId(), current) == ModelMatch::kSame)
      return ModelMatch::kOther;
    return ModelMatch::kUnknown;
  }
  return Cosine(a, b) >= kSameModel ? ModelMatch::kSame : ModelMatch::kOther;
}

bool AdmitSpeakerModel(oed::Store* store, const std::string& current, std::string* err, std::string* note) {
  if (current.empty()) return true;
  if (store->Profiles().empty()) {
    store->SetModelId(current);
    return true;
  }
  switch (CompareSpeakerModels(store->ModelId(), current)) {
    case ModelMatch::kSame:
      /* a marked store keeps its mark: it must not drift */
      if (store->ModelId().compare(0, std::string(kPrefix).size(), kPrefix) != 0) store->SetModelId(current);
      return true;
    case ModelMatch::kUnknown:
      if (note) *note = "cannot tell which speaker model made the voiceprints (" + store->ModelId() + ")";
      return true;
    case ModelMatch::kOther: break;
  }
  if (err)
    *err = "the voiceprints were made with another speaker model and cannot be compared; "
           "enroll again with this one (a new store, or after deleting them)";
  return false;
}

}  // namespace sherpa_embed_asr
