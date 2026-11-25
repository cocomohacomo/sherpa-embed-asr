/**
 * @file user_dir.cpp
 * @brief The user data folder (user_dir.hpp).
 */
#include "user_dir.hpp"

#include <cstdlib>
#include <cstring>
#include <filesystem>

#include "path_util.hpp"

#if defined(_WIN32)
#include <cwchar>
#endif

namespace sherpa_embed_asr {
namespace {

constexpr const char* kApp = "sherpa-embed-asr";

std::string Env(const char* name) {
#if defined(_WIN32)
  /* wide: a Japanese user name in %LOCALAPPDATA% */
  std::wstring w(name, name + std::strlen(name));
  const wchar_t* v = _wgetenv(w.c_str());
  return v && *v ? std::filesystem::path(v).u8string() : std::string();
#else
  const char* v = std::getenv(name);
  return v && *v ? std::string(v) : std::string();
#endif
}

std::string Home() {
#if defined(_WIN32)
  return Env("USERPROFILE");
#else
  return Env("HOME");
#endif
}

}  // namespace

std::string UserDir(const std::string& configured) {
  if (!configured.empty()) return configured;
  const std::string over = Env("SHERPA_EMBED_ASR_USER_DIR");
  if (!over.empty()) return over;
#if defined(_WIN32)
  std::string base = Env("LOCALAPPDATA");
  if (base.empty()) base = Env("APPDATA");
  if (base.empty()) base = JoinPath(JoinPath(Home(), "AppData"), "Local");
#elif defined(__APPLE__)
  const std::string base = JoinPath(JoinPath(Home(), "Library"), "Application Support");
#else
  std::string base = Env("XDG_DATA_HOME");
  if (base.empty()) base = JoinPath(JoinPath(Home(), ".local"), "share");
#endif
  return JoinPath(base, kApp);
}

std::string UserPath(const std::string& user_dir, const std::string& p) {
  if (p.empty() || FsPath(p).is_absolute()) return p;
  return JoinPath(UserDir(user_dir), p);
}

std::string DeviceKeyFile(const std::string& user_dir) {
  return JoinPath(JoinPath(UserDir(user_dir), "keys"), "device.key");
}

}  // namespace sherpa_embed_asr
