/**
 * @file sherpa_runtime.hpp
 * @brief The sherpa-onnx / onnxruntime DLLs this library runs on. Internal header (not installed).
 *
 * On Windows a DLL name is resolved once per process, and C:\Windows\System32 has an old
 * onnxruntime.dll (Windows ML). A host that finds this library through PATH got that one, and
 * sherpa-onnx crashed the process. The DLLs next to this library are loaded by full path first
 * (sherpa-onnx-c-api.dll is delay-loaded with MSVC); an older onnxruntime.dll the host already
 * has is an error message, not a crash.
 */
#ifndef SHERPA_EMBED_ASR_SHERPA_RUNTIME_HPP_
#define SHERPA_EMBED_ASR_SHERPA_RUNTIME_HPP_

#include <string>

struct OrtApi;

namespace sherpa_embed_asr {

/** Load them (once per process). Call before the first sherpa-onnx function; false: *err says why. */
bool PrepareSherpaRuntime(std::string* err);

/** The onnxruntime sherpa-onnx uses, at the API version it has; nullptr when there is none. */
const OrtApi* SherpaOrtApi();

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_SHERPA_RUNTIME_HPP_ */
