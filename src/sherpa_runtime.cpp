/**
 * @file sherpa_runtime.cpp
 */
#include "sherpa_runtime.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>

#if SHERPA_EMBED_ASR_HAS_TRUNK
#include "onnxruntime_c_api.h"
#endif

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#if defined(_MSC_VER) && SHERPA_EMBED_ASR_HAS_SHERPA
#include <delayimp.h>
#endif
#endif

namespace sherpa_embed_asr {
namespace {

#if defined(_WIN32) && SHERPA_EMBED_ASR_HAS_SHERPA

constexpr wchar_t kSherpaDll[] = L"sherpa-onnx-c-api.dll";
constexpr wchar_t kOrtDll[] = L"onnxruntime.dll";

std::wstring ModulePath(HMODULE mod) {
  std::wstring buf(32768, L'\0');
  const DWORD n = GetModuleFileNameW(mod, &buf[0], static_cast<DWORD>(buf.size()));
  buf.resize(n < buf.size() ? n : 0);
  return buf;
}

/* this library's folder, with its last separator */
std::wstring OwnDir() {
  HMODULE mod = nullptr;
  if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                          reinterpret_cast<LPCWSTR>(&OwnDir), &mod))
    return {};
  const std::wstring p = ModulePath(mod);
  const size_t cut = p.find_last_of(L"\\/");
  return cut == std::wstring::npos ? std::wstring() : p.substr(0, cut + 1);
}

bool IsFile(const std::wstring& p) {
  const DWORD a = GetFileAttributesW(p.c_str());
  return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
}

std::string Utf8(const std::wstring& w) {
  const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
  std::string out(static_cast<size_t>(std::max(n, 0)), '\0');
  if (n > 0) WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), &out[0], n, nullptr, nullptr);
  return out;
}

/* major * 1000 + minor of the file's version resource; 0 = unknown */
int FileVersion(const std::wstring& path) {
  DWORD ignored = 0;
  const DWORD n = GetFileVersionInfoSizeW(path.c_str(), &ignored);
  if (!n) return 0;
  std::string data(n, '\0');
  VS_FIXEDFILEINFO* info = nullptr;
  UINT len = 0;
  if (!GetFileVersionInfoW(path.c_str(), 0, n, &data[0]) ||
      !VerQueryValueW(data.data(), L"\\", reinterpret_cast<void**>(&info), &len) || !info)
    return 0;
  return HIWORD(info->dwFileVersionMS) * 1000 + LOWORD(info->dwFileVersionMS);
}

std::string VersionText(int v) { return std::to_string(v / 1000) + "." + std::to_string(v % 1000); }

struct Loaded {
  HMODULE sherpa = nullptr;
  std::string error;
};

Loaded LoadRuntime() {
  Loaded r;
  const std::wstring dir = OwnDir(), ort = dir + kOrtDll, own = dir + kSherpaDll;
  if (IsFile(ort)) {
    if (HMODULE there = GetModuleHandleW(kOrtDll)) {
      const std::wstring path = ModulePath(there);
      const int have = FileVersion(path), need = FileVersion(ort);
      if (_wcsicmp(path.c_str(), ort.c_str()) != 0 && have && need && have < need) {
        r.error = "this process already uses an older onnxruntime.dll (" + VersionText(have) + ", " + Utf8(path) +
                  "); " + VersionText(need) + " is needed: load sherpa_embed_asr.dll before it";
        return r;
      }
    } else {
      LoadLibraryExW(ort.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    }
  }
  r.sherpa = IsFile(own) ? LoadLibraryExW(own.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH) : LoadLibraryW(kSherpaDll);
  if (!r.sherpa)
    r.error = "sherpa-onnx-c-api.dll did not load (Windows error " + std::to_string(GetLastError()) +
              "): it and onnxruntime.dll belong next to sherpa_embed_asr.dll";
  return r;
}

const Loaded& Runtime() {
  static const Loaded r = LoadRuntime(); /* kept for the life of the process */
  return r;
}

#endif

}  // namespace

#if defined(_WIN32) && defined(_MSC_VER) && SHERPA_EMBED_ASR_HAS_SHERPA
FARPROC WINAPI SherpaDelayLoadHook(unsigned event, PDelayLoadInfo info) {
  if (event == dliNotePreLoadLibrary && info && info->szDll && _stricmp(info->szDll, "sherpa-onnx-c-api.dll") == 0)
    return reinterpret_cast<FARPROC>(Runtime().sherpa);
  return nullptr;
}
#endif

bool PrepareSherpaRuntime([[maybe_unused]] std::string* err) {
#if defined(_WIN32) && SHERPA_EMBED_ASR_HAS_SHERPA
  if (!Runtime().sherpa) {
    if (err) *err = Runtime().error;
    return false;
  }
#endif
  return true;
}

const OrtApi* SherpaOrtApi() {
#if SHERPA_EMBED_ASR_HAS_TRUNK
#if defined(_WIN32)
  /* from the DLL itself: sherpa-onnx's Windows archives may lack onnxruntime.lib */
  if (!PrepareSherpaRuntime(nullptr)) return nullptr;
  const HMODULE ort = GetModuleHandleW(kOrtDll);
  using GetBase = const OrtApiBase*(ORT_API_CALL*)();
  const auto get = ort ? reinterpret_cast<GetBase>(reinterpret_cast<void*>(GetProcAddress(ort, "OrtGetApiBase"))) : nullptr;
  const OrtApiBase* base = get ? get() : nullptr;
#else
  const OrtApiBase* base = OrtGetApiBase();
#endif
  if (!base || !base->GetApi || !base->GetVersionString) return nullptr;
  /* "1.23.2" has API 23. The table only grows; what this library calls is in 17 and later. */
  const char* dot = std::strchr(base->GetVersionString(), '.');
  const int minor = dot ? std::atoi(dot + 1) : 0;
  return minor >= 17 ? base->GetApi(static_cast<uint32_t>(std::min(minor, ORT_API_VERSION))) : nullptr;
#else
  return nullptr;
#endif
}

}  // namespace sherpa_embed_asr

#if defined(_WIN32) && defined(_MSC_VER) && SHERPA_EMBED_ASR_HAS_SHERPA
extern "C" const PfnDliHook __pfnDliNotifyHook2 = sherpa_embed_asr::SherpaDelayLoadHook;
#endif
