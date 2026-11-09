/**
 * @file llm_worker.hpp
 * @brief Background LLM worker shared by polish and correction suggestions
 *        (REFACTOR C1): a serial job queue in front of a local llama-server
 *        process that starts on first use and stops after an idle period.
 *
 * Off the ASR path: Enqueue only locks the queue; the server start (up to
 * 120 s) and every HTTP request run on the worker thread. Windows and POSIX
 * (process spawn + plain HTTP/1.1 over a loopback socket).
 */
#ifndef SHERPA_EMBED_ASR_LLM_WORKER_HPP_
#define SHERPA_EMBED_ASR_LLM_WORKER_HPP_

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

namespace sherpa_embed_asr {

/** choices[0].message.content of an OpenAI-style chat response ("" if absent). */
std::string ChatContentFromResponse(const std::string& response);

/** JSON string escape (quotes, backslash, control characters). */
std::string JsonEscapeString(const std::string& s);

/** UTF-8 install root ($SHERPA_EMBED_ASR_ROOT, $WDS_INSTALL_ROOT, else "."). */
std::string LlmInstallRoot();
/** $ASR_LLAMA_SERVER, else <root>/tools/llama.cpp/llama-server(.exe); "" if missing. */
std::string FindLlamaServer(const std::string& root);

struct LlmWorkerOptions {
  std::string server_bin;  /* llama-server executable */
  std::string model;       /* GGUF */
  int n_threads = 2;
  int n_ctx = 2048;
  bool lazy_unload = true; /* stop the server after idle_unload_sec */
  double idle_unload_sec = 45.0;
  int start_timeout_ms = 120000;
};

class LlmWorker {
 public:
  /** out = model text ("" on failure), err = reason ("" on success). */
  using Done = std::function<void(const std::string& out, const std::string& err)>;

  LlmWorker() = default;
  ~LlmWorker() { Shutdown(); }
  LlmWorker(const LlmWorker&) = delete;
  LlmWorker& operator=(const LlmWorker&) = delete;

  /** false when the server binary or the model is missing. */
  bool Init(LlmWorkerOptions opt);
  void Shutdown();
  bool Available() const { return started_; }
  /** One chat completion; done runs on the worker thread. */
  bool Enqueue(std::string system, std::string user, int max_tokens, Done done);

 private:
  struct Job {
    std::string system, user;
    int max_tokens = 256;
    Done done;
  };
  void Main();
  bool EnsureServer();
  void StopServer();
  std::string Chat(const std::string& system, const std::string& user, int max_tokens, std::string* err);

  LlmWorkerOptions opt_;
  bool started_ = false;
  std::mutex mu_; /* queue + idle clock */
  std::condition_variable cv_;
  std::deque<Job> queue_;
  std::thread thread_;
  std::atomic<bool> stop_{false};
  std::chrono::steady_clock::time_point last_used_{};
  bool used_ = false;
  /* server state: worker thread only */
  int port_ = 0;
#if defined(_WIN32)
  void* process_ = nullptr; /* HANDLE */
#else
  long pid_ = 0;
#endif
};

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_LLM_WORKER_HPP_ */
