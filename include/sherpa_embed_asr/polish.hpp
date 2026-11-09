/**
 * @file polish.hpp
 * @brief Async LLM polish (llama-server) — off Zipformer hot path.
 */
#ifndef SHERPA_EMBED_ASR_POLISH_HPP_
#define SHERPA_EMBED_ASR_POLISH_HPP_

#include "sherpa_embed_asr/asr_c_api.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>

namespace sherpa_embed_asr {

class Engine;

/** choices[0].message.content of an OpenAI-style chat response ("" if absent). */
std::string ChatContentFromResponse(const std::string& response);

/** True when GGUF + llama-server binary are discoverable. */
bool PolishAssetsAvailable();

/**
 * Per-engine async polish worker (keba / filler / normalize / summarize).
 * Never blocks ASR decode; emits ASR_EVENT_POLISHED from a background thread.
 */
class PolishRuntime {
 public:
  PolishRuntime() = default;
  ~PolishRuntime();

  PolishRuntime(const PolishRuntime&) = delete;
  PolishRuntime& operator=(const PolishRuntime&) = delete;

  /* lazy_unload: stop the llama-server after idle_unload_sec without a
   * request (python PolishWorker._maybe_unload_idle); it restarts on the
   * next request. */
  bool Init(Engine* engine, bool lazy_unload = true, double idle_unload_sec = 45.0);
  void Shutdown();

  bool Available() const { return assets_ok_; }
  bool Enqueue(AsrPolishLevel level,
               const std::string& text,
               double t0_sec,
               double t1_sec);

 private:
  struct Job {
    AsrPolishLevel level = ASR_POLISH_KEBA;
    std::string text;
    double t0 = 0.0;
    double t1 = 0.0;
  };

  void WorkerMain();
  bool EnsureServerLocked();
  void StopServerLocked();
  bool WaitServerReady(int port, int timeout_ms);
  std::string ChatComplete(int port,
                           const std::string& system,
                           const std::string& user,
                           int max_tokens);

  Engine* engine_ = nullptr;
  bool assets_ok_ = false;
  std::string server_bin_;
  std::string gguf_path_;
  std::string work_dir_;

  /* mu_: queue + idle clock only (Enqueue is called from the ASR threads and
   * must never wait for llama-server). server_mu_: process / port state; it
   * may be held for the whole server start (up to 120 s). */
  std::mutex mu_;
  std::mutex server_mu_;
  std::condition_variable cv_;
  std::deque<Job> queue_;
  std::thread worker_;
  std::atomic<bool> stop_{false};

#if defined(_WIN32)
  void* process_handle_ = nullptr;  /* HANDLE */
  void* thread_handle_ = nullptr;
#endif
  int server_port_ = 0;
  bool lazy_unload_ = true;
  double idle_unload_sec_ = 45.0;
  std::chrono::steady_clock::time_point last_used_{};
  bool used_ = false;
  int n_threads_ = 2;
  int n_ctx_ = 2048;
};

const char* PolishStageName(AsrPolishLevel level);
const char* PolishSystemPrompt(AsrPolishLevel level);

}  // namespace sherpa_embed_asr

#endif  /* SHERPA_EMBED_ASR_POLISH_HPP_ */
