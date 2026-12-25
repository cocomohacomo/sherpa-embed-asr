/**
 * @file ort_session.hpp
 * @brief onnxruntime's C API with owners: sessions, tensors, options. Internal header.
 *
 * Every failure is a std::runtime_error; everything taken from onnxruntime is given back by a
 * destructor. Used by the recognizer (transducer.cpp) and the CAM++ speaker model
 * (campplus_trunk.cpp). Only in builds with onnxruntime access.
 */
#ifndef SHERPA_EMBED_ASR_ORT_SESSION_HPP_
#define SHERPA_EMBED_ASR_ORT_SESSION_HPP_

#if SHERPA_EMBED_ASR_HAS_TRUNK
#include <cstdint>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

#include "onnxruntime_c_api.h"

namespace sherpa_embed_asr {

/** Throws std::runtime_error with onnxruntime's message when s is a failure (s is released). */
void OrtCheck(const OrtApi* api, OrtStatus* s);

inline void OrtRelease(const OrtApi* api, OrtEnv* p) { api->ReleaseEnv(p); }
inline void OrtRelease(const OrtApi* api, OrtSession* p) { api->ReleaseSession(p); }
inline void OrtRelease(const OrtApi* api, OrtSessionOptions* p) { api->ReleaseSessionOptions(p); }
inline void OrtRelease(const OrtApi* api, OrtCustomOpDomain* p) { api->ReleaseCustomOpDomain(p); }
inline void OrtRelease(const OrtApi* api, OrtRunOptions* p) { api->ReleaseRunOptions(p); }
inline void OrtRelease(const OrtApi* api, OrtMemoryInfo* p) { api->ReleaseMemoryInfo(p); }
inline void OrtRelease(const OrtApi* api, OrtValue* p) { api->ReleaseValue(p); }
inline void OrtRelease(const OrtApi* api, OrtTypeInfo* p) { api->ReleaseTypeInfo(p); }
inline void OrtRelease(const OrtApi* api, OrtTensorTypeAndShapeInfo* p) { api->ReleaseTensorTypeAndShapeInfo(p); }
inline void OrtRelease(const OrtApi* api, OrtModelMetadata* p) { api->ReleaseModelMetadata(p); }

/** The owner of one onnxruntime object. */
template <typename T>
class OrtHandle {
 public:
  OrtHandle() = default;
  ~OrtHandle() { Reset(); }
  OrtHandle(OrtHandle&& o) noexcept : api_(o.api_), p_(std::exchange(o.p_, nullptr)) {}
  OrtHandle& operator=(OrtHandle&& o) noexcept {
    if (this != &o) {
      Reset();
      api_ = o.api_;
      p_ = std::exchange(o.p_, nullptr);
    }
    return *this;
  }
  OrtHandle(const OrtHandle&) = delete;
  OrtHandle& operator=(const OrtHandle&) = delete;

  /** Where a Create function writes the new object. */
  T** Out(const OrtApi* api) {
    Reset();
    api_ = api;
    return &p_;
  }
  T* get() const { return p_; }
  explicit operator bool() const { return p_ != nullptr; }

 private:
  void Reset() {
    if (p_) OrtRelease(api_, p_);
    p_ = nullptr;
  }
  const OrtApi* api_ = nullptr;
  T* p_ = nullptr;
};

/** How this library runs a model: `threads` for one operator, one operator at a time. */
OrtHandle<OrtSessionOptions> OrtOptions(const OrtApi* api, int32_t threads);

/** Write the model at src, optimized (graph level "basic"), to dst. */
void OrtOptimizeFile(const OrtApi* api, const std::string& src, const std::string& dst);

/** Tensors over the caller's memory, released together. */
class OrtTensors {
 public:
  explicit OrtTensors(const OrtApi* api) : api_(api) {
    OrtCheck(api, api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, mem_.Out(api)));
  }
  OrtValue* Of(const float* data, std::initializer_list<int64_t> shape) {
    return Make(data, sizeof(float), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, shape);
  }
  OrtValue* Of(const int64_t* data, std::initializer_list<int64_t> shape) {
    return Make(data, sizeof(int64_t), ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, shape);
  }

 private:
  OrtValue* Make(const void* data, size_t size, ONNXTensorElementDataType type, std::initializer_list<int64_t> shape);
  const OrtApi* api_;
  OrtHandle<OrtMemoryInfo> mem_;
  std::vector<OrtHandle<OrtValue>> values_;
};

/** What a tensor onnxruntime made holds. */
struct OrtView {
  const void* data = nullptr;
  std::vector<int64_t> shape;
  size_t count = 0;
};
OrtView ViewOf(const OrtApi* api, OrtValue* v);

/** One model: the session and its input / output names (read once). */
class OrtModel {
 public:
  void Open(const OrtApi* api, OrtEnv* env, const std::string& utf8_path, const OrtSessionOptions* options);
  /** From memory; false: this onnxruntime does not take the bytes. */
  bool TryOpen(const OrtApi* api, OrtEnv* env, const void* bytes, size_t size, const OrtSessionOptions* options);
  explicit operator bool() const { return static_cast<bool>(session_); }

  const std::vector<std::string>& in() const { return in_; }
  const std::vector<std::string>& out() const { return out_; }

  /** "f3" = a float tensor of rank 3, "i1" = int64 of rank 1, "" = something else; *last = its last dimension. */
  std::string Type(bool input, size_t i, int64_t* last = nullptr) const;
  /** A whole number of the model's metadata; 0: none. */
  int64_t MetaInt(const char* key) const;

  /** All inputs → all outputs, in the model's order. An output that is nullptr is made by
   * onnxruntime and is the caller's. Any number of threads at once.
   * free_arena: after the run the session gives the memory it does not use back to the system
   * (it keeps the most its runs ever needed otherwise). */
  void Run(const OrtValue* const* inputs, OrtValue** outputs, bool free_arena = false) const;
  /** The same for a model with one input and one output. */
  OrtHandle<OrtValue> Run(const OrtValue* input) const;

 private:
  void ReadNames();
  const OrtApi* api_ = nullptr;
  OrtHandle<OrtSession> session_;
  std::vector<std::string> in_, out_;
  std::vector<const char*> in_ptr_, out_ptr_;
};

}  // namespace sherpa_embed_asr
#endif

#endif /* SHERPA_EMBED_ASR_ORT_SESSION_HPP_ */
