// Queue-level allocation/copy/backpressure benchmark for Stage 6.
// Build with -Wl,--wrap=memcpy -Wl,--wrap=memmove to count C library copies.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <new>
#include <thread>
#include <vector>
#include "sherpa_embed_asr/finalize_queue.hpp"

using namespace sherpa_embed_asr;
using Clock = std::chrono::steady_clock;

static std::atomic<uint64_t> g_alloc_calls{0}, g_alloc_bytes{0};
static std::atomic<uint64_t> g_copy_calls{0}, g_copy_bytes{0};
std::atomic<uint64_t> g_queue_submit_mutex_wait_ns{0};
std::atomic<uint64_t> g_queue_submit_capacity_wait_ns{0};
extern "C" void* __real_memcpy(void*, const void*, size_t);
extern "C" void* __real_memmove(void*, const void*, size_t);
extern "C" void* __wrap_memcpy(void* d, const void* s, size_t n) {
  g_copy_calls.fetch_add(1, std::memory_order_relaxed);
  g_copy_bytes.fetch_add(n, std::memory_order_relaxed);
  return __real_memcpy(d, s, n);
}
extern "C" void* __wrap_memmove(void* d, const void* s, size_t n) {
  g_copy_calls.fetch_add(1, std::memory_order_relaxed);
  g_copy_bytes.fetch_add(n, std::memory_order_relaxed);
  return __real_memmove(d, s, n);
}
void* operator new(std::size_t n) {
  g_alloc_calls.fetch_add(1, std::memory_order_relaxed);
  g_alloc_bytes.fetch_add(n, std::memory_order_relaxed);
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void* operator new[](std::size_t n) {
  g_alloc_calls.fetch_add(1, std::memory_order_relaxed);
  g_alloc_bytes.fetch_add(n, std::memory_order_relaxed);
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

int main(int argc, char** argv) {
  const int jobs = argc > 1 ? std::max(100, std::atoi(argv[1])) : 4000;
  const int producers = argc > 2 ? std::max(1, std::atoi(argv[2])) : 4;
  const int max_pending = argc > 3 ? std::max(1, std::atoi(argv[3])) : 64;
  constexpr size_t samples_per_job = 16000;
  using Ns = std::chrono::nanoseconds;
  auto ns = [](Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration_cast<Ns>(b-a).count();
  };

  std::vector<std::shared_ptr<const std::vector<float>>> audio;
  audio.reserve(jobs);
  for (int i=0;i<jobs;++i)
    audio.emplace_back(std::make_shared<const std::vector<float>>(samples_per_job, 0.01f));
  auto submitted = std::make_unique<std::atomic<int64_t>[]>(jobs);
  auto started = std::make_unique<std::atomic<int64_t>[]>(jobs);
  for (int i=0;i<jobs;++i) { submitted[i]=0; started[i]=0; }

  FinalizeQueue q;
  q.Configure(0, max_pending, [](PreDecode&) {}, [&](FinalJob& j) {
    const int id = static_cast<int>(j.speech_t0);
    started[id].store(std::chrono::duration_cast<Ns>(Clock::now().time_since_epoch()).count(),
                      std::memory_order_relaxed);
    std::this_thread::sleep_for(std::chrono::microseconds(40));
  });

  g_alloc_calls=0; g_alloc_bytes=0; g_copy_calls=0; g_copy_bytes=0;
  g_queue_submit_mutex_wait_ns=0; g_queue_submit_capacity_wait_ns=0;
  std::atomic<int> next{0};
  std::atomic<int64_t> submit_ns{0}, dwell_ns{0};
  std::atomic<int64_t> max_inflight_samples{0};
  const auto wall_start=Clock::now();
  std::vector<std::thread> threads;
  for (int p=0;p<producers;++p) threads.emplace_back([&] {
    for (;;) {
      const int id=next.fetch_add(1);
      if (id>=jobs) break;
      const auto before=Clock::now();
      submitted[id].store(std::chrono::duration_cast<Ns>(before.time_since_epoch()).count(),
                          std::memory_order_relaxed);
      FinalJob j; j.audio=audio[id]; j.speech_t0=id;
      q.Submit(std::move(j), false);
      const auto after=Clock::now();
      submit_ns.fetch_add(ns(before,after), std::memory_order_relaxed);
      const auto pending=q.PendingSamples();
      auto old=max_inflight_samples.load(std::memory_order_relaxed);
      while (pending>old && !max_inflight_samples.compare_exchange_weak(old,pending)) {}
    }
  });
  for (auto& t:threads) t.join();
  q.WaitIdle();
  const auto wall_end=Clock::now();
  q.Stop();

  int64_t total_dwell=0, max_dwell=0;
  for(int i=0;i<jobs;++i) {
    const int64_t a=submitted[i].load(), b=started[i].load();
    if (!a || !b) { std::cerr << "missing timing sample " << i << "\n"; return 2; }
    const int64_t d=b-a; total_dwell+=d; if(d>max_dwell) max_dwell=d;
  }
  const double wall=std::chrono::duration<double>(wall_end-wall_start).count();
  std::cout << "jobs=" << jobs << "\nproducers=" << producers
            << "\nmax_pending=" << max_pending
            << "\nwall_sec=" << wall
            << "\njobs_per_sec=" << jobs/wall
            << "\nalloc_calls=" << g_alloc_calls.load()
            << "\nalloc_bytes=" << g_alloc_bytes.load()
            << "\nmemcpy_memmove_calls=" << g_copy_calls.load()
            << "\nmemcpy_memmove_bytes=" << g_copy_bytes.load()
            << "\nsubmit_call_total_ns=" << submit_ns.load()
            << "\nsubmit_call_avg_ns=" << submit_ns.load()/jobs
            << "\nqueue_dwell_avg_ns=" << total_dwell/jobs
            << "\nqueue_dwell_max_ns=" << max_dwell
            << "\nmax_inflight_samples=" << max_inflight_samples.load()
            << "\nmax_inflight_jobs_est=" << max_inflight_samples.load()/samples_per_job
            << "\nsubmit_mutex_wait_total_ns="
            << "\nduplicate_inference=not_measured_by_queue_harness\n";
  std::cout << "submit_mutex_wait_total_ns=" << g_queue_submit_mutex_wait_ns.load() << "\n";
  std::cout << "submit_capacity_wait_total_ns=" << g_queue_submit_capacity_wait_ns.load() << "\n";
  return 0;
}
