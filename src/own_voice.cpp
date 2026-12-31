/**
 * @file own_voice.cpp
 * @brief OwnVoiceDetector (see own_voice.hpp).
 */
#include "own_voice.hpp"

#include <algorithm>
#include <cmath>

namespace sherpa_embed_asr {

void OwnVoiceDetector::Init(int32_t channels, int32_t env_frames, int32_t frames_per_sec) {
  C_ = channels;
  env_ = std::max(1, env_frames);
  fps_ = std::max(1, frames_per_sec);
  frames_ = 0;
  const size_t C = static_cast<size_t>(std::max(0, C_));
  recent_.assign(C, std::vector<float>(static_cast<size_t>(env_), -120.f));
  recent_max_.assign(C, -120.f);
  floor_hist_.assign(C, {});
  floor_.assign(C, 0.f);
  leak_.assign(C, std::vector<float>(C, -9.f)); /* before learning: about a fixed 3 dB window */
  leak_samples_.assign(C, std::vector<std::vector<float>>(C));
  leak_pos_.assign(C, std::vector<size_t>(C, 0));
}

void OwnVoiceDetector::Update(const float* raw_db, float margin_db, uint8_t* own, uint8_t* explained,
                              uint8_t* quiet) {
  const size_t C = static_cast<size_t>(C_);
  const size_t floor_len = static_cast<size_t>(fps_) * 10;
  /* the noise floor from the raw levels; the decisions on the levels above it
   * (power minus the floor's power): in a room with fans / air conditioning
   * the raw level of quiet speech is mostly noise */
  std::vector<float>& db = clean_;
  db.resize(C);
  for (size_t k = 0; k < C; ++k) {
    auto& fh = floor_hist_[k];
    if (fh.size() < floor_len) fh.push_back(raw_db[k]);
    else fh[static_cast<size_t>(frames_ % static_cast<int64_t>(floor_len))] = raw_db[k];
    if (frames_ % 25 == 0 || fh.size() < 25) {
      std::vector<float> v = fh;
      std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() / 10), v.end());
      floor_[k] = v[v.size() / 10];
    }
    const double excess = std::pow(10.0, raw_db[k] / 10.0) - std::pow(10.0, floor_[k] / 10.0);
    db[k] = static_cast<float>(10.0 * std::log10(std::max(excess, 1e-12)));
    recent_[k][static_cast<size_t>(frames_ % env_)] = db[k];
    recent_max_[k] = *std::max_element(recent_[k].begin(), recent_[k].end());
  }
  /* leak learning: the loudest channel, clearly speaking -> what the others hear of it */
  constexpr size_t kLeakHist = 2000;
  size_t top = 0;
  for (size_t k = 1; k < C; ++k)
    if (db[k] > db[top]) top = k;
  if (db[top] > floor_[top] + kLearnDb) {
    for (size_t k = 0; k < C; ++k) {
      if (k == top) continue;
      auto& v = leak_samples_[k][top];
      /* a leak buried in channel k's noise is at most its floor: learned as
       * such, the gate then asks k's own voice to stand out of its noise */
      const float heard = db[k] > floor_[k] + 3.f ? db[k] : floor_[k];
      const float d = std::min(0.f, heard - db[top]);
      bool renew = false; /* the quantile, every 20 samples (0.2 s of speech) */
      if (v.size() < kLeakHist) {
        v.push_back(d);
        renew = v.size() >= 100 && v.size() % 20 == 0;
      } else {
        v[leak_pos_[k][top]] = d;
        leak_pos_[k][top] = (leak_pos_[k][top] + 1) % kLeakHist;
        renew = leak_pos_[k][top] % 20 == 0;
      }
      if (renew) {
        std::vector<float> m = v;
        const size_t q = m.size() / 5;
        std::nth_element(m.begin(), m.begin() + static_cast<std::ptrdiff_t>(q), m.end());
        leak_[k][top] = std::max(-40.f, m[q]);
      }
    }
  }
  for (size_t k = 0; k < C; ++k) {
    float expect = -120.f; /* the others' voices as heard in channel k */
    for (size_t j = 0; j < C; ++j)
      if (j != k) expect = std::max(expect, recent_max_[j] + leak_[k][j]);
    own[k] = (db[k] >= expect + margin_db && db[k] > floor_[k] + kOwnDb) ? 1 : 0;
    /* nothing of the others heard above k's noise (a far or unused
     * microphone): a filter learned there turns noise into a gain, and the
     * others' voices came out of it louder than they went in */
    const bool heard = recent_max_[k] > floor_[k];
    if (explained) explained[k] = db[k] <= expect + 3.f && heard ? 1 : 0;
    if (quiet) quiet[k] = heard ? 0 : 1;
  }
  ++frames_;
}

}  // namespace sherpa_embed_asr
