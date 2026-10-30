/**
 * @file engine.hpp
 * @brief Internal C++ engine: Silero VAD + JA Zipformer simulate-streaming.
 */
#ifndef ASR_SHERPA_LFM_ENGINE_HPP_
#define ASR_SHERPA_LFM_ENGINE_HPP_

#include "asr_sherpa_lfm/asr_c_api.h"
#include "asr_sherpa_lfm/diarization.hpp"
#include "asr_sherpa_lfm/polish.hpp"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace asr_sherpa_lfm {

struct EngineStats {
  double audio_sec_total = 0.0;
  double wall_sec_total = 0.0;
  int64_t segment_count = 0;
  double last_rtf = 0.0;
  std::string provider_used;
  bool fell_back_to_cpu = false;
};

class Engine {
 public:
  Engine() = default;
  ~Engine();

  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  bool Init(const AsrConfig& config);
  void SetCallback(AsrEventCallback callback, void* user_data);
  bool PushPcm(const float* samples, int32_t num_samples);
  bool Flush();
  bool Reset();

  void SetDiarizationSoftCap(int32_t max_prototypes);
  int32_t DiarizationSpeakerCount() const;

  bool RequestPolish(AsrPolishLevel level,
                     const char* text,
                     double t0_sec,
                     double t1_sec);
  void EmitPolished(AsrPolishLevel level,
                    const std::string& text,
                    const std::string& original,
                    double t0_sec,
                    double t1_sec,
                    const std::string& error);

  const char* LastError() const { return last_error_.c_str(); }
  const EngineStats& Stats() const { return stats_; }
  double Rtf() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  std::string last_error_;
  EngineStats stats_;
  AsrEventCallback callback_ = nullptr;
  void* user_data_ = nullptr;
  std::mutex emit_mu_;
  std::unique_ptr<OnlineSpeakerClusterer> diarizer_;
  std::unique_ptr<PolishRuntime> polish_;
  std::string last_spk_id_;
  std::string last_polish_text_;  /* backing store for async event text */

  void Emit(const AsrEvent& event);
  void DecodeBuffer(const std::vector<float>& pcm,
                    double t0,
                    double t1,
                    bool is_final);
};

}  // namespace asr_sherpa_lfm

#endif  /* ASR_SHERPA_LFM_ENGINE_HPP_ */
