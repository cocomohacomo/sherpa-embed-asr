/**
 * @file event_sink.hpp
 * @brief Host event callback: registration, serialised delivery and the
 *        re-entry guard (REFACTOR_PLAN R2). Internal.
 *
 * Events come from push_pcm's caller, the finalization worker and the polish
 * worker; one mutex serialises them (and set_callback). While a callback
 * runs, InCallback() is true on that thread so the C ABI can refuse calls
 * that would deadlock on this mutex or re-enter the stream state.
 */
#ifndef SHERPA_EMBED_ASR_EVENT_SINK_HPP_
#define SHERPA_EMBED_ASR_EVENT_SINK_HPP_

#include <mutex>

#include "sherpa_embed_asr/asr_c_api.h"

namespace sherpa_embed_asr {

class EventSink {
 public:
  void Set(AsrEventCallback callback, void* user_data) {
    std::lock_guard<std::mutex> lock(mu_);
    callback_ = callback;
    user_data_ = user_data;
  }
  /** Deliver one event (no-op without a callback). */
  void Emit(const AsrEvent& event) {
    Batch([&](const Deliver& deliver) { deliver(event); });
  }
  /** Deliver several events under one lock: body(deliver), where
   *  deliver(const AsrEvent&) calls the host. Skipped without a callback. */
  template <class F>
  void Batch(F&& body) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!callback_) return;
    Scope scope(this);
    const Deliver deliver{this};
    body(deliver);
  }
  /** True on the thread that is inside this sink's callback. */
  bool InCallback() const { return Current() == this; }

  struct Deliver {
    EventSink* sink;
    void operator()(const AsrEvent& event) const { sink->callback_(&event, sink->user_data_); }
  };

 private:
  static const EventSink*& Current() {
    thread_local const EventSink* current = nullptr;
    return current;
  }
  struct Scope {
    const EventSink* prev;
    explicit Scope(const EventSink* s) : prev(Current()) { Current() = s; }
    ~Scope() { Current() = prev; }
  };
  std::mutex mu_;
  AsrEventCallback callback_ = nullptr;
  void* user_data_ = nullptr;
};

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_EVENT_SINK_HPP_ */
