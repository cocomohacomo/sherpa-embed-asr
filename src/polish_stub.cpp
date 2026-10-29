/**
 * @file polish_stub.cpp
 * @brief Phase 4 hook: LFM2.5 polish levels a/b/c (async, non-hot-path).
 */
#include "asr_sherpa_lfm/asr_c_api.h"

extern "C" {

/** Returns 1 when LFM polish backend is linked (Phase 4+). */
ASR_API int asr_polish_available(void) { return 0; }

/**
 * Request polish for the last final text. MVP no-op; returns -1.
 * Future: enqueue async job; emit ASR_EVENT_POLISHED.
 */
ASR_API int asr_polish_request(AsrEngine* /*engine*/,
                               AsrPolishLevel /*level*/,
                               const char* /*text*/) {
  return -1;
}

}  /* extern "C" */
