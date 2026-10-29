/**
 * @file diarization_stub.cpp
 * @brief Phase 3 hook: unbounded online clustering (anonymous spk_N).
 *
 * MVP does not run embedding/clustering. Call sites may query capability.
 */
#include "asr_sherpa_lfm/asr_c_api.h"

#include <stddef.h>

extern "C" {

/** Returns 1 when online diarization is implemented (Phase 3+). */
ASR_API int asr_diarization_available(void) { return 0; }

/**
 * Soft cap for speaker prototypes (memory guard). 0 = use library default.
 * Implemented in Phase 3; MVP stores nothing.
 */
ASR_API void asr_diarization_set_soft_cap(AsrEngine* /*engine*/,
                                          int32_t /*max_prototypes*/) {}

}  /* extern "C" */
