/**
 * @file ort_session.cpp
 */
#include "ort_session.hpp"

#if SHERPA_EMBED_ASR_HAS_TRUNK
#include <algorithm>
#include <charconv>
#include <cstring>
#include <stdexcept>

#include "path_util.hpp"

namespace sherpa_embed_asr {
namespace {

/* a path as onnxruntime takes it: wide on Windows */
#if defined(_WIN32)
std::wstring OrtPath(const std::string& utf8) { return FsPath(utf8).wstring(); }
#else
const std::string& OrtPath(const std::string& utf8) { return utf8; }
#endif

OrtAllocator* Allocator(const OrtApi* api) {
  OrtAllocator* a = nullptr;
  OrtCheck(api, api->GetAllocatorWithDefaultOptions(&a));
  return a;
}

}  // namespace

void OrtCheck(const OrtApi* api, OrtStatus* s) {
  if (!s) return;
  const std::string msg = api->GetErrorMessage(s);
  api->ReleaseStatus(s);
  throw std::runtime_error("onnxruntime: " + msg);
}

OrtHandle<OrtSessionOptions> OrtOptions(const OrtApi* api, int32_t threads) {
  OrtHandle<OrtSessionOptions> o;
  OrtCheck(api, api->CreateSessionOptions(o.Out(api)));
  OrtCheck(api, api->SetIntraOpNumThreads(o.get(), std::max(1, threads)));
  OrtCheck(api, api->SetInterOpNumThreads(o.get(), 1));
  OrtCheck(api, api->SetSessionGraphOptimizationLevel(o.get(), ORT_ENABLE_ALL));
  /* The pool's threads spin between two operators, not on after the run: this decode's search and
   * the other decodes need the cores. A shorter spin (spin_duration_us) is faster on a file and
   * slower for live partials: measured, left alone (docs/ASR_SEARCH.md). */
  /* onnxruntime keeps a memory plan for every input length it has seen and asks the arena for one
   * block per plan. Utterances rarely have the same length: 55-70 MB more, and no faster. */
  OrtCheck(api, api->DisableMemPattern(o.get()));
  if (threads > 1) OrtCheck(api, api->AddSessionConfigEntry(o.get(), "session.force_spinning_stop", "1"));
  return o;
}

void OrtOptimizeFile(const OrtApi* api, const std::string& src, const std::string& dst) {
  OrtHandle<OrtEnv> env;
  OrtCheck(api, api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "optimize", env.Out(api)));
  OrtHandle<OrtSessionOptions> o;
  OrtCheck(api, api->CreateSessionOptions(o.Out(api)));
  /* basic: constant folding and redundant-node removal with standard ONNX
   * operators only, so the file runs on any execution provider and CPU
   * (extended adds CPU-provider fused operators: start 0.80 s instead of
   * 0.96 s here, but not portable to the opt-in OpenVINO provider) */
  OrtCheck(api, api->SetSessionGraphOptimizationLevel(o.get(), ORT_ENABLE_BASIC));
  OrtCheck(api, api->SetOptimizedModelFilePath(o.get(), OrtPath(dst).c_str()));
  OrtHandle<OrtSession> session;
  OrtCheck(api, api->CreateSession(env.get(), OrtPath(src).c_str(), o.get(), session.Out(api)));
}

OrtValue* OrtTensors::Make(const void* data, size_t size, ONNXTensorElementDataType type,
                           std::initializer_list<int64_t> shape) {
  for (int64_t d : shape) size *= static_cast<size_t>(d);
  values_.emplace_back();
  OrtCheck(api_, api_->CreateTensorWithDataAsOrtValue(mem_.get(), const_cast<void*>(data), size, shape.begin(), shape.size(),
                                                      type, values_.back().Out(api_)));
  return values_.back().get();
}

OrtView ViewOf(const OrtApi* api, OrtValue* v) {
  OrtView r;
  void* data = nullptr;
  OrtCheck(api, api->GetTensorMutableData(v, &data));
  r.data = data;
  OrtHandle<OrtTensorTypeAndShapeInfo> info;
  OrtCheck(api, api->GetTensorTypeAndShape(v, info.Out(api)));
  size_t rank = 0;
  OrtCheck(api, api->GetDimensionsCount(info.get(), &rank));
  r.shape.resize(rank);
  OrtCheck(api, api->GetDimensions(info.get(), r.shape.data(), rank));
  OrtCheck(api, api->GetTensorShapeElementCount(info.get(), &r.count));
  return r;
}

void OrtModel::Open(const OrtApi* api, OrtEnv* env, const std::string& utf8_path, const OrtSessionOptions* options) {
  api_ = api;
  OrtCheck(api, api->CreateSession(env, OrtPath(utf8_path).c_str(), options, session_.Out(api)));
  ReadNames();
}

bool OrtModel::TryOpen(const OrtApi* api, OrtEnv* env, const void* bytes, size_t size, const OrtSessionOptions* options) {
  api_ = api;
  if (OrtStatus* s = api->CreateSessionFromArray(env, bytes, size, options, session_.Out(api))) {
    api->ReleaseStatus(s);
    session_ = {};
    return false;
  }
  ReadNames();
  return true;
}

void OrtModel::ReadNames() {
  OrtAllocator* alloc = Allocator(api_);
  auto read = [&](auto count, auto name_of, std::vector<std::string>* names, std::vector<const char*>* ptrs) {
    size_t n = 0;
    OrtCheck(api_, count(session_.get(), &n));
    names->clear();
    for (size_t i = 0; i < n; ++i) {
      char* name = nullptr;
      OrtCheck(api_, name_of(session_.get(), i, alloc, &name));
      names->emplace_back(name);
      alloc->Free(alloc, name);
    }
    ptrs->clear();
    for (const std::string& s : *names) ptrs->push_back(s.c_str());
  };
  read(api_->SessionGetInputCount, api_->SessionGetInputName, &in_, &in_ptr_);
  read(api_->SessionGetOutputCount, api_->SessionGetOutputName, &out_, &out_ptr_);
}

std::string OrtModel::Type(bool input, size_t i, int64_t* last) const {
  OrtHandle<OrtTypeInfo> ti;
  OrtCheck(api_, input ? api_->SessionGetInputTypeInfo(session_.get(), i, ti.Out(api_))
                       : api_->SessionGetOutputTypeInfo(session_.get(), i, ti.Out(api_)));
  const OrtTensorTypeAndShapeInfo* tensor = nullptr;
  OrtCheck(api_, api_->CastTypeInfoToTensorInfo(ti.get(), &tensor));
  if (!tensor) return {};
  ONNXTensorElementDataType e = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  size_t rank = 0;
  OrtCheck(api_, api_->GetTensorElementType(tensor, &e));
  OrtCheck(api_, api_->GetDimensionsCount(tensor, &rank));
  std::vector<int64_t> dims(rank);
  OrtCheck(api_, api_->GetDimensions(tensor, dims.data(), rank));
  if (last && rank > 0) *last = dims.back();
  if (e == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) return "f" + std::to_string(rank);
  if (e == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) return "i" + std::to_string(rank);
  return {};
}

int64_t OrtModel::MetaInt(const char* key) const {
  OrtAllocator* alloc = Allocator(api_);
  OrtHandle<OrtModelMetadata> meta;
  OrtCheck(api_, api_->SessionGetModelMetadata(session_.get(), meta.Out(api_)));
  char* v = nullptr;
  OrtCheck(api_, api_->ModelMetadataLookupCustomMetadataMap(meta.get(), alloc, key, &v));
  if (!v) return 0;
  int64_t n = 0;
  const char* end = v + std::strlen(v);
  const auto r = std::from_chars(v, end, n);
  if (r.ec != std::errc() || r.ptr != end) n = 0;
  alloc->Free(alloc, v);
  return n;
}

void OrtModel::Run(const OrtValue* const* inputs, OrtValue** outputs, bool free_arena) const {
  OrtHandle<OrtRunOptions> options;
  if (free_arena) {
    OrtCheck(api_, api_->CreateRunOptions(options.Out(api_)));
    OrtCheck(api_, api_->AddRunConfigEntry(options.get(), "memory.enable_memory_arena_shrinkage", "cpu:0"));
  }
  OrtCheck(api_, api_->Run(session_.get(), options.get(), in_ptr_.data(), inputs, in_ptr_.size(), out_ptr_.data(), out_ptr_.size(),
                           outputs));
}

OrtHandle<OrtValue> OrtModel::Run(const OrtValue* input) const {
  if (in_.size() != 1 || out_.size() != 1) throw std::runtime_error("onnxruntime: not one input and one output");
  OrtHandle<OrtValue> r;
  Run(&input, r.Out(api_));
  return r;
}

}  // namespace sherpa_embed_asr
#endif
