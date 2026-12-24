/**
 * @file utf8_args.hpp
 * @brief The command line as UTF-8 (the C ABI's paths and options). On Windows argv is in the ANSI
 * code page: a character outside it arrives as '?', the others are not UTF-8.
 */
#ifndef SHERPA_EMBED_ASR_APPS_UTF8_ARGS_HPP_
#define SHERPA_EMBED_ASR_APPS_UTF8_ARGS_HPP_

#include <filesystem>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#if defined(_MSC_VER)
#pragma comment(lib, "shell32")
#endif
#endif

/** argc / argv replaced for the life of the object. */
class Utf8Args {
 public:
  Utf8Args(int* argc, char*** argv) {
#if defined(_WIN32)
    int n = 0;
    wchar_t** w = CommandLineToArgvW(GetCommandLineW(), &n);
    if (!w) return;
    for (int i = 0; i < n; ++i) {
      const int len = WideCharToMultiByte(CP_UTF8, 0, w[i], -1, nullptr, 0, nullptr, nullptr);
      std::string s(static_cast<size_t>(len > 0 ? len : 1), '\0');
      if (len > 0) WideCharToMultiByte(CP_UTF8, 0, w[i], -1, &s[0], len, nullptr, nullptr);
      text_.push_back(std::move(s));
    }
    LocalFree(w);
    for (auto& s : text_) ptr_.push_back(&s[0]);
    ptr_.push_back(nullptr);
    *argc = n;
    *argv = ptr_.data();
#else
    (void)argc;
    (void)argv;
#endif
  }

 private:
  std::vector<std::string> text_;
  std::vector<char*> ptr_;
};

inline std::filesystem::path Utf8Path(const std::string& s) { return std::filesystem::u8path(s); }

#endif /* SHERPA_EMBED_ASR_APPS_UTF8_ARGS_HPP_ */
