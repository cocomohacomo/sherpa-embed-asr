/**
 * @file finalize_queue.hpp
 * @brief Asynchronous finalization (parallel_workers != 1; python
 *        _ParallelFinalizer): an ASR pool decodes queued utterances ahead
 *        and one ordered worker processes them in stream order (REFACTOR A2).
 *
 * The queue knows nothing about ASR or speakers: Configure() gives it the
 * decode step (pool threads) and the process step (ordered worker). Up to
 * max_pending utterances wait (Submit blocks beyond that; nothing is
 * dropped). The first failure is sticky until ClearError().
 */
#ifndef SHERPA_EMBED_ASR_FINALIZE_QUEUE_HPP_
#define SHERPA_EMBED_ASR_FINALIZE_QUEUE_HPP_

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "sherpa_embed_asr/decoded.hpp"

namespace sherpa_embed_asr {

/* Whole-utterance decode started by the pool when the job was queued. */
struct PreDecode {
  std::shared_ptr<const std::vector<float>> audio;
  bool cut_start = false; /* the audio starts at a commit cut (in speech) */
  bool faint = false;     /* FinalJob::faint */
  std::shared_ptr<const std::vector<float>> before; /* audio just before (asr_speaker_split_sec) */
  DecodedUtterance whole;
  std::exception_ptr error;
  bool done = false;
  std::mutex mu;
  std::condition_variable cv;
  /** The result (rethrows the decode's exception). */
  const DecodedUtterance& Wait() {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&] { return done; });
    if (error) std::rethrow_exception(error);
    return whole;
  }
};

struct FinalJob {
  std::shared_ptr<const std::vector<float>> audio;
  double audio_t0 = 0, speech_t0 = 0, speech_t1 = 0;
  bool cut_end = false;
  /* starts right at an early / sentence commit cut, without pre-roll: the
   * decoder drops a first phrase that starts at once (asr_cut_lead_sec) */
  bool cut_start = false;
  bool faint = false; /* found by the second look (Engine::FaintVoice): only clear text counts */
  double time_offset = 0.0; /* session time of the stream's sample 0 */
  int32_t channel = -1;
  double lost_head_sec = 0.0; /* the utterance's start the ring no longer held */      /* input_mode=separate: the channel (speaker); -1 = single */
  /* up to 10 s of audio just before ``audio`` (speaker changes are heard
   * with context; asr_speaker_split_sec) */
  std::shared_ptr<const std::vector<float>> before;
  /* null: the process step decodes itself */
  std::shared_ptr<PreDecode> pre;
};

class FinalizeQueue {
 public:
  using DecodeFn = std::function<void(PreDecode&)>;  /* fills whole; may throw */
  using ProcessFn = std::function<void(FinalJob&)>;  /* ordered; may throw */

  FinalizeQueue() = default;
  ~FinalizeQueue() { Stop(); }
  FinalizeQueue(const FinalizeQueue&) = delete;
  FinalizeQueue& operator=(const FinalizeQueue&) = delete;

  /** pool_size 0: no pool (Submit never pre-decodes). Not while another
   *  thread may Submit (it replaces the callbacks); Stop may run any time. */
  void Configure(int32_t pool_size, int32_t max_pending, DecodeFn decode, ProcessFn process);
  /** Queue a job (blocks while max_pending jobs wait). Throws if Stop begins
   *  while this call is waiting for capacity. predecode starts whole decode
   *  on the pool now (ignored without a pool). */
  void Submit(FinalJob job, bool predecode);
  /** Wait until every submitted job is processed (returns at once on the
   *  ordered worker's own thread). */
  void WaitIdle();
  /** First failure since ClearError (false: none). */
  bool Failed(std::string* error) const;
  void ClearError();
  /** Audio samples submitted and not yet processed. */
  int64_t PendingSamples() const;
  int32_t PoolSize() const { return pool_size_; }
  /** Stop the threads after the queued jobs (Submit restarts them). */
  void Stop();

 private:
  void StartLocked();
  void WorkerMain();
  void PoolMain();

  int32_t pool_size_ = 0;
  int32_t max_pending_ = 32;
  DecodeFn decode_;
  ProcessFn process_;
  mutable std::mutex mu_;
  std::condition_variable cv_;      /* jobs_ / inflight_ / stop_ */
  std::condition_variable pool_cv_; /* pool_q_ / stop_ */
  std::deque<FinalJob> jobs_;
  std::deque<std::shared_ptr<PreDecode>> pool_q_;
  int32_t inflight_ = 0; /* queued + running */
  int64_t inflight_samples_ = 0;
  bool stop_ = false;
  std::string error_;
  std::thread worker_;
  std::thread::id worker_id_;  /* the running worker (WaitIdle from its own callback returns) */
  int32_t stopping_ = 0;       /* Stops joining threads they took */
  std::vector<std::thread> pool_;
};

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_FINALIZE_QUEUE_HPP_ */
