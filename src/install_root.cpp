/**
 * @file install_root.cpp
 */
#include "sherpa_embed_asr/install_root.hpp"

#include <cstdlib>
#include <fstream>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#include <limits.h>
#include <unistd.h>
#endif

namespace sherpa_embed_asr {
namespace {

bool IsSep(char c) { return c == '/' || c == '\\'; }

std::string Parent(const std::string& p) {
  size_t end = p.size();
  while (end > 0 && IsSep(p[end - 1])) --end;
  while (end > 0 && !IsSep(p[end - 1])) --end;
  while (end > 1 && IsSep(p[end - 1])) --end;
  return p.substr(0, end);
}

std::string Join(const std::string& a, const std::string& b) {
  if (a.empty()) return b;
#if defined(_WIN32)
  const char sep = '\\';
#else
  const char sep = '/';
#endif
  return IsSep(a.back()) ? a + b : a + sep + b;
}

bool IsAbsolute(const std::string& p) {
  if (p.empty()) return false;
  if (IsSep(p[0])) return true;
  return p.size() > 1 && p[1] == ':'; /* C:\ */
}

std::string LibraryDir() {
#if defined(_WIN32)
  HMODULE mod = nullptr;
  if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                              GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                          reinterpret_cast<LPCSTR>(&LibraryDir), &mod))
    return {};
  char buf[MAX_PATH];
  const DWORD n = GetModuleFileNameA(mod, buf, MAX_PATH);
  return n ? Parent(std::string(buf, n)) : std::string();
#else
  Dl_info info{};
  if (!dladdr(reinterpret_cast<void*>(&LibraryDir), &info) || !info.dli_fname) return {};
  char real[PATH_MAX];
  const char* p = realpath(info.dli_fname, real) ? real : info.dli_fname;
  return Parent(p);
#endif
}

bool LooksLikeRoot(const std::string& dir) {
  return !dir.empty() && (PathExists(Join(dir, "sherpa_embed_asr_manifest.json")) ||
                          PathExists(Join(dir, "models/silero_vad.int8.onnx")));
}

}  // namespace

bool PathExists(const std::string& path) {
  std::ifstream f(path.c_str());
  return f.good();
}

std::string ResolveUnder(const std::string& root, const std::string& rel) {
  if (rel.empty() || IsAbsolute(rel) || root.empty()) return rel;
  return Join(root, rel);
}

std::string DiscoverInstallRoot(const std::string& explicit_root) {
  if (!explicit_root.empty()) return explicit_root;
  if (const char* env = std::getenv("SHERPA_EMBED_ASR_ROOT")) {
    if (*env) return env;
  }
  const std::string lib = LibraryDir();
  for (const std::string& cand : {lib, Parent(lib)})
    if (LooksLikeRoot(cand)) return cand;
  return {}; /* empty → paths stay relative to cwd (dev checkout) */
}

const std::vector<std::string>& BundleRequiredFiles() {
  static const std::vector<std::string> k = {
      "models/silero_vad.int8.onnx",
      "models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/encoder-epoch-99-avg-1.int8.onnx",
      "models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/decoder-epoch-99-avg-1.onnx",
      "models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/joiner-epoch-99-avg-1.int8.onnx",
      "models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/tokens.txt",
      "models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx",
      "models/sherpa-onnx-pyannote-segmentation-3-0/model.onnx",
      "configs/punct_ja_conv.bin",
  };
  return k;
}

}  // namespace sherpa_embed_asr
