/**
 * @file polish_stub.cpp
 * @brief Phase 4 hook: LFM3 async stages (keba/filler/normalize/summarize).
 *
 * ASR realtime path emits partial/final without waiting here.
 * Backend target: LiquidAI/LFM3-1.7B (GGUF Q4 preferred). See
 * docs/PHASE4_LFM3_POLISH.md — LFM2.5 is not used for new polish work.
 */
#include "asr_sherpa_lfm/asr_c_api.h"

extern "C" {

/** Returns 1 when LFM3 polish backend is linked (Phase 4+). */
ASR_API int asr_polish_available(void) { return 0; }

/**
 * Request polish for the last final text. MVP no-op; returns -1.
 * Future: enqueue async LFM3 job; emit ASR_EVENT_POLISHED.
 */
ASR_API int asr_polish_request(AsrEngine* /*engine*/,
                               AsrPolishLevel /*level*/,
                               const char* /*text*/) {
  return -1;
}

}  /* extern "C" */
