/**
 * @file install_root.cpp
 */
#include "sherpa_embed_asr/install_root.hpp"
#include "path_util.hpp"

#include <cstdlib>
#include <fstream>
#include <string>

#if defined(_WIN32)
#include <windows.h>
#if SHERPA_EMBED_ASR_HAS_SHERPA
#include "sherpa-onnx/c-api/c-api.h"
#endif
#else
#include <dlfcn.h>
#include <limits.h>
#include <unistd.h>
#endif

namespace sherpa_embed_asr {
namespace {

#if defined(_WIN32)
/* Wide Win32 string (module path, environment) → UTF-8. */
std::string Utf8FromWide(const wchar_t* w, int len = -1) {
  if (!w) return {};
  const int n = WideCharToMultiByte(CP_UTF8, 0, w, len, nullptr, 0, nullptr, nullptr);
  if (n <= 0) return {};
  std::string out(static_cast<size_t>(n), '\0');
  WideCharToMultiByte(CP_UTF8, 0, w, len, &out[0], n, nullptr, nullptr);
  if (len < 0 && !out.empty() && out.back() == '\0') out.pop_back();
  return out;
}
#endif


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
  /* Wide API + UTF-8: the A variants return the ANSI code page, which
   * breaks every path under an install folder with non-ASCII names. */
  HMODULE mod = nullptr;
  if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                              GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                          reinterpret_cast<LPCWSTR>(&LibraryDir), &mod))
    return {};
  std::wstring buf(32768, L'\0');
  const DWORD n = GetModuleFileNameW(mod, &buf[0], static_cast<DWORD>(buf.size()));
  return (n && n < buf.size()) ? Parent(Utf8FromWide(buf.data(), static_cast<int>(n))) : std::string();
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
  std::ifstream f(FsPath(path));
  return f.good();
}

std::string ResolveUnder(const std::string& root, const std::string& rel) {
  if (rel.empty() || IsAbsolute(rel) || root.empty()) return rel;
  return Join(root, rel);
}

std::string DiscoverInstallRoot(const std::string& explicit_root) {
  if (!explicit_root.empty()) return explicit_root;
#if defined(_WIN32)
  if (const wchar_t* env = _wgetenv(L"SHERPA_EMBED_ASR_ROOT")) {
    if (*env) return Utf8FromWide(env);
  }
#else
  if (const char* env = std::getenv("SHERPA_EMBED_ASR_ROOT")) {
    if (*env) return env;
  }
#endif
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
      /* speaker embedding: the split CAM++ (product default) or the whole model */
#if SHERPA_EMBED_ASR_HAS_TRUNK
      "models/campplus_split/campplus_trunk.onnx|models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx",
#else /* this build cannot run the split model */
      "models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx",
#endif
      "models/sherpa-onnx-pyannote-segmentation-3-0/model.onnx",
  };
  return k;
}

#if defined(_WIN32)
namespace {

bool IsAscii(const std::string& s) {
  for (unsigned char c : s)
    if (c >= 0x80) return false;
  return true;
}

/* sherpa-onnx 2.x opens UTF-8 paths itself */
bool SherpaTakesUtf8() {
#if SHERPA_EMBED_ASR_HAS_SHERPA
  static const bool yes = std::atoi(SherpaOnnxGetVersionStr()) >= 2;
  return yes;
#else
  return true;
#endif
}

/* the 8.3 name; empty when the volume has none (usual on drives other than C:) */
std::string ShortPath(const std::wstring& w) {
  const DWORD m = GetShortPathNameW(w.c_str(), nullptr, 0);
  if (m == 0) return {};
  std::wstring s(m, L'\0');
  const DWORD got = GetShortPathNameW(w.c_str(), &s[0], m);
  if (got == 0 || got >= m) return {};
  s.resize(got);
  const std::string out = Utf8FromWide(s.c_str(), static_cast<int>(s.size()));
  return IsAscii(out) ? out : std::string();
}

/* in the process' ANSI code page; empty when it lacks a character */
std::string AnsiPath(const std::wstring& w) {
  if (GetACP() == CP_UTF8) return Utf8FromWide(w.c_str());
  BOOL lost = FALSE;
  const int n = WideCharToMultiByte(CP_ACP, WC_NO_BEST_FIT_CHARS, w.c_str(), -1, nullptr, 0, nullptr, &lost);
  if (n <= 0 || lost) return {};
  std::string out(static_cast<size_t>(n), '\0');
  WideCharToMultiByte(CP_ACP, WC_NO_BEST_FIT_CHARS, w.c_str(), -1, &out[0], n, nullptr, nullptr);
  out.pop_back();
  return out;
}

/* what sherpa-onnx can open; empty = nothing it can */
std::string OpenablePath(const std::string& utf8) {
  if (IsAscii(utf8) || SherpaTakesUtf8()) return utf8;
  const int n = MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), -1, nullptr, 0);
  if (n <= 0) return {};
  std::wstring w(static_cast<size_t>(n), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), -1, &w[0], n);
  const std::string s = ShortPath(w);
  return s.empty() ? AnsiPath(w) : s;
}

}  // namespace

std::string NativeModelPath(const std::string& utf8) {
  const std::string p = OpenablePath(utf8);
  return p.empty() ? utf8 : p; /* the error then names it */
}

std::string ModelPathHint(const std::string& utf8) {
  if (!OpenablePath(utf8).empty()) return {};
  return " (this sherpa-onnx 1.x cannot open the folder's name on this Windows: move it to a folder with an ASCII "
         "name, or use sherpa-onnx 2.x)";
}
#else
std::string NativeModelPath(const std::string& utf8) { return utf8; }
std::string ModelPathHint(const std::string&) { return {}; }
#endif

}  // namespace sherpa_embed_asr
