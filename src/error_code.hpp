/**
 * @file error_code.hpp
 * @brief The AsrErrorCode of a failure (asr_c_api.h), carried beside the
 *        error text. Internal.
 *
 * Code is noted where a failure is final (the storage layer, the engine's own
 * checks) on the calling thread; Engine::SetLastError takes it with the text.
 * Every C API entry clears it, so a code from an earlier, handled failure
 * never names a later one (that one reports ASR_ERR_FAILED).
 */
#ifndef SHERPA_EMBED_ASR_ERROR_CODE_HPP_
#define SHERPA_EMBED_ASR_ERROR_CODE_HPP_

#include <cstdint>

#include "sherpa_embed_asr/asr_c_api.h"

namespace sherpa_embed_asr {

namespace detail {
inline int32_t& ThreadErrorCode() {
  thread_local int32_t code = ASR_OK;
  return code;
}
}  // namespace detail

inline void NoteErrorCode(int32_t code) { detail::ThreadErrorCode() = code; }
inline void ClearErrorCode() { detail::ThreadErrorCode() = ASR_OK; }
/* the noted code (ASR_ERR_FAILED when none was noted), cleared */
inline int32_t TakeErrorCode() {
  const int32_t c = detail::ThreadErrorCode();
  detail::ThreadErrorCode() = ASR_OK;
  return c == ASR_OK ? ASR_ERR_FAILED : c;
}

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_ERROR_CODE_HPP_ */
