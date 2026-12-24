/**
 * @file path_util.hpp
 * @brief UTF-8 paths (the C ABI contract, asr_c_api.h) → file system paths.
 *
 * On Windows a narrow std::string path is read in the ANSI code page
 * (cp932 on Japanese Windows), so std::ifstream(utf8_path) could not open
 * any file whose path has non-ASCII characters (user folders, "会議" …).
 * std::filesystem::u8path converts UTF-8 to the native wide path there and
 * is the identity on POSIX. Internal header (not installed).
 */
#ifndef SHERPA_EMBED_ASR_PATH_UTIL_HPP_
#define SHERPA_EMBED_ASR_PATH_UTIL_HPP_

#include <filesystem>
#include <string>

namespace sherpa_embed_asr {

inline std::filesystem::path FsPath(const std::string& utf8) {
  try {
    return std::filesystem::u8path(utf8);
  } catch (...) { /* not valid UTF-8: keep the bytes as given */
    return std::filesystem::path(utf8);
  }
}

/**
 * A model path for sherpa-onnx's C API. sherpa-onnx 2.x takes UTF-8 paths;
 * 1.x opens files with narrow (ANSI code page) paths on Windows: a UTF-8
 * path with non-ASCII characters (a Japanese user name, "C:/モデル/...")
 * would not open there. For 1.x on Windows such a path is returned as its
 * 8.3 short form (ASCII) when the volume has short names, else in the ANSI
 * code page when that has every character (cp932: Japanese). Otherwise, and
 * on every other platform, it is returned unchanged. Defined in
 * install_root.cpp.
 */
std::string NativeModelPath(const std::string& utf8);

/* For an error message: why such a path did not open ("" when it can). */
std::string ModelPathHint(const std::string& utf8);

/* dir + separator + name (name alone when dir is empty) */
inline std::string JoinPath(const std::string& dir, const std::string& name) {
  if (dir.empty()) return name;
  if (dir.back() == '/' || dir.back() == '\\') return dir + name;
#if defined(_WIN32)
  return dir + "\\" + name;
#else
  return dir + "/" + name;
#endif
}

}  // namespace sherpa_embed_asr

#endif  /* SHERPA_EMBED_ASR_PATH_UTIL_HPP_ */
