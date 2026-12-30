/**
 * @file finalize_queue.cpp
 * @brief FinalizeQueue (moved out of Engine; behaviour unchanged).
 */
#include "sherpa_embed_asr/finalize_queue.hpp"

#include <stdexcept>
#include <system_error>
#ifdef SHERPA_EMBED_ASR_QUEUE_METRICS
#include <atomic>
#include <chrono>
extern std::atomic<uint64_t> g_queue_submit_mutex_wait_ns;
extern std::atomic<uint64_t> g_queue_submit_capacity_wait_ns;
#endif
#include <utility>

namespace sherpa_embed_asr {

void FinalizeQueue::Configure(int32_t pool_size, int32_t max_pending, DecodeFn decode, ProcessFn process) {
  Stop();
  std::lock_guard<std::mutex> lk(mu_);
  pool_size_ = pool_size < 0 ? 0 : pool_size;
  max_pending_ = max_pending < 1 ? 1 : max_pending;
  decode_ = std::move(decode);
  process_ = std::move(process);
}

void FinalizeQueue::StartLocked() {
  if (worker_.joinable()) return;
  /* a Stop on another thread is still joining the threads it took */
  if (stopping_ > 0) throw std::runtime_error("finalization queue is stopping");
  pool_.reserve(static_cast<size_t>(pool_size_)); /* may throw: nothing started yet */
  stop_ = false;
  worker_ = std::thread(&FinalizeQueue::WorkerMain, this); /* throws before anything started */
  worker_id_ = worker_.get_id();
  try {
    for (int32_t i = 0; i < pool_size_; ++i) pool_.emplace_back(&FinalizeQueue::PoolMain, this);
  } catch (...) {
    /* out of threads or memory: run with the pool threads that did start
     * (none = no pre-decoding); the queue stays consistent and Stop joins
     * them all */
  }
}

void FinalizeQueue::Submit(FinalJob job, bool predecode) {
#ifdef SHERPA_EMBED_ASR_QUEUE_METRICS
  const auto lock_begin = std::chrono::steady_clock::now();
#endif
  std::unique_lock<std::mutex> lk(mu_);
#ifdef SHERPA_EMBED_ASR_QUEUE_METRICS
  g_queue_submit_mutex_wait_ns.fetch_add(
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - lock_begin).count(),
      std::memory_order_relaxed);
#endif
  StartLocked();
  /* Stop wakes blocked submitters. Never enqueue behind a worker that is
   * already exiting; callers may retry after Stop has joined the worker. */
#ifdef SHERPA_EMBED_ASR_QUEUE_METRICS
  const auto capacity_begin = std::chrono::steady_clock::now();
#endif
  cv_.wait(lk, [&] { return stop_ || inflight_ < max_pending_; });
#ifdef SHERPA_EMBED_ASR_QUEUE_METRICS
  g_queue_submit_capacity_wait_ns.fetch_add(
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - capacity_begin).count(),
      std::memory_order_relaxed);
#endif
  if (stop_) throw std::runtime_error("finalization queue is stopping");
  /* back-pressure (python max_pending = 32): bounded RAM, nothing dropped.
   * Everything that allocates comes first, so an allocation failure (thrown
   * to the caller) leaves the counters and both queues as they were. */
  std::shared_ptr<PreDecode> pre;
  if (predecode && !pool_.empty() && job.audio) {
    pre = std::make_shared<PreDecode>();
    pre->audio = job.audio;
    pre->cut_start = job.cut_start;
    pre->faint = job.faint;
    pre->before = job.before;
  }
  const int64_t samples = job.audio ? static_cast<int64_t>(job.audio->size()) : 0;
  job.pre = pre;
  jobs_.push_back(std::move(job));
  if (pre) {
    try {
      pool_q_.push_back(pre);
    } catch (...) { /* the job stays, decoded by the final worker itself */
      jobs_.back().pre.reset();
      pre.reset();
    }
  }
  ++inflight_;
  inflight_samples_ += samples;
  if (pre) pool_cv_.notify_one();
  cv_.notify_all();
}

void FinalizeQueue::PoolMain() {
  for (;;) {
    std::shared_ptr<PreDecode> p;
    {
      std::unique_lock<std::mutex> lk(mu_);
      pool_cv_.wait(lk, [&] { return stop_ || !pool_q_.empty(); });
      if (pool_q_.empty()) return; /* stop_ and nothing left */
      p = std::move(pool_q_.front());
      pool_q_.pop_front();
    }
    try {
      decode_(*p);
    } catch (...) {
      p->error = std::current_exception();
    }
    {
      std::lock_guard<std::mutex> lk(p->mu);
      p->done = true;
    }
    p->cv.notify_all();
  }
}

void FinalizeQueue::WorkerMain() {
  for (;;) {
    FinalJob job;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_.wait(lk, [&] { return stop_ || !jobs_.empty(); });
      if (jobs_.empty()) return; /* stop_ and nothing left */
      job = std::move(jobs_.front());
      jobs_.pop_front();
    }
    std::string err;
    try {
      process_(job);
    } catch (const std::exception& e) {
      err = std::string("async finalization: ") + e.what();
    } catch (...) {
      err = "async finalization: unknown exception";
    }
    std::lock_guard<std::mutex> lk(mu_);
    if (!err.empty() && error_.empty()) error_ = err;
    --inflight_;
    inflight_samples_ -= job.audio ? static_cast<int64_t>(job.audio->size()) : 0;
    cv_.notify_all();
  }
}

void FinalizeQueue::WaitIdle() {
  std::unique_lock<std::mutex> lk(mu_);
  /* a host callback on the worker thread must not wait for itself */
  if (worker_id_ == std::this_thread::get_id()) return;
  cv_.wait(lk, [&] { return inflight_ == 0; });
}

bool FinalizeQueue::Failed(std::string* error) const {
  std::lock_guard<std::mutex> lk(mu_);
  if (error_.empty()) return false;
  if (error) *error = error_;
  return true;
}

void FinalizeQueue::ClearError() {
  std::lock_guard<std::mutex> lk(mu_);
  error_.clear();
}

int64_t FinalizeQueue::PendingSamples() const {
  std::lock_guard<std::mutex> lk(mu_);
  return inflight_samples_;
}

void FinalizeQueue::Stop() {
  /* the threads are taken under the lock and joined outside it: two Stops
   * never join one thread, and a Submit meanwhile throws (stopping_) rather
   * than start threads beside the ones being joined */
  std::thread worker;
  std::vector<std::thread> pool;
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_ = true;
    ++stopping_;
    worker = std::move(worker_);
    pool = std::move(pool_);
    pool_.clear();
    cv_.notify_all();
    pool_cv_.notify_all();
  }
  if (worker.joinable()) {
    if (worker.get_id() == std::this_thread::get_id()) worker.detach();
    else worker.join();
  }
  /* the pool exits once its queue is empty (the worker waited for all of it) */
  for (auto& t : pool)
    if (t.joinable()) t.join();
  std::lock_guard<std::mutex> lk(mu_);
  --stopping_;
  worker_id_ = std::thread::id();
}

}  // namespace sherpa_embed_asr
