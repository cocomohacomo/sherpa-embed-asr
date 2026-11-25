/**
 * @file user_dir.hpp
 * @brief Where the library keeps the user's data (docs/STORAGE.md). Internal.
 *
 * The folder: option `user_dir` > env SHERPA_EMBED_ASR_USER_DIR >
 *   Windows  %LOCALAPPDATA%\sherpa-embed-asr
 *   macOS    ~/Library/Application Support/sherpa-embed-asr
 *   others   $XDG_DATA_HOME/sherpa-embed-asr (~/.local/share/sherpa-embed-asr)
 * (the same rule as the Python package, sherpa_embed_asr.storage). A relative
 * path the host gives for user data (voiceprint store, settings pack, saved
 * session) is under this folder; an absolute path is used as it is.
 */
#ifndef SHERPA_EMBED_ASR_USER_DIR_HPP_
#define SHERPA_EMBED_ASR_USER_DIR_HPP_

#include <string>

namespace sherpa_embed_asr {

/* the folder for `configured` ("" = env / platform default); not created */
std::string UserDir(const std::string& configured = "");

/* p under the user folder when relative ("" stays "") */
std::string UserPath(const std::string& user_dir, const std::string& p);

/* the device key file of archives on systems without DPAPI: <user dir>/keys/device.key */
std::string DeviceKeyFile(const std::string& user_dir);

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_USER_DIR_HPP_ */
