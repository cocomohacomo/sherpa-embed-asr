/**
 * @file voiceprint_bundle.cpp
 * @brief OEDBNDL1 loader. Isolated TU so oed::Identifier (identify.hpp)
 *        does not clash with oed::Decision in decision.hpp.
 */
#include "sherpa_embed_asr/voiceprint.hpp"

#include "oed/identify.hpp"

#include <cstdint>
#include <sstream>

#include "file_io.hpp"

namespace sherpa_embed_asr {

bool LoadVoiceprintBundle(const std::string& path, VoiceprintBundle* out,
                          std::string* err) {
  if (!out) {
    if (err) *err = "null bundle";
    return false;
  }
  /* read once, the library's way (wide path on Windows; oed's own reader took a narrow one) */
  std::string data;
  if (!ReadModelFile(path, &data, err)) return false;
  oed::Identifier id;
  {
    std::istringstream in(data, std::ios::binary);
    if (!id.Load(in, err)) return false;
  }
  out->model_id = id.ModelId();
  out->speakers.clear();
  for (const auto& s : id.Speakers()) {
    VoiceprintSpeaker p;
    p.id = s.id;
    p.name = s.name;
    p.quality = s.quality;
    p.centroid = s.centroid;
    out->speakers.push_back(std::move(p));
  }
  /* Identifier keeps beta/policy private; re-read the OEDBNDL1 header. */
  std::istringstream f(data, std::ios::binary);
  char magic[8];
  uint32_t dim = 0, n = 0;
  if (!f.read(magic, 8) || !f.read(reinterpret_cast<char*>(&dim), 4) ||
      !f.read(reinterpret_cast<char*>(&n), 4)) {
    if (err) *err = "truncated OEDBNDL1 header";
    return false;
  }
  (void)dim;
  (void)n;
  for (double& b : out->beta) {
    if (!f.read(reinterpret_cast<char*>(&b), sizeof(double))) {
      if (err) *err = "truncated OEDBNDL1 beta";
      return false;
    }
  }
  if (!f.read(reinterpret_cast<char*>(&out->prior_unknown), sizeof(double))) {
    if (err) *err = "truncated OEDBNDL1 prior";
    return false;
  }
  double pol[6];
  for (double& p : pol) {
    if (!f.read(reinterpret_cast<char*>(&p), sizeof(double))) {
      if (err) *err = "truncated OEDBNDL1 policy";
      return false;
    }
  }
  out->accept = pol[0];
  out->unknown = pol[1];
  out->margin = pol[2];
  out->min_dur = pol[3];
  out->min_snr = pol[4];
  out->min_profile_quality = pol[5];
  return true;
}

bool VoiceprintBackendOn(const std::string& backend) {
  return backend == "native" || backend == "oed";
}

}  // namespace sherpa_embed_asr
