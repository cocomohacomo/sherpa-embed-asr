/**
 * @file settings_pack.hpp
 * @brief SEASET01 user-settings archive (docs/SETTINGS_PACK.md).
 */
#ifndef SHERPA_EMBED_ASR_SETTINGS_PACK_HPP_
#define SHERPA_EMBED_ASR_SETTINGS_PACK_HPP_

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace sherpa_embed_asr {

class Engine;

enum AsrSettingsFlags : int32_t {
  kSettingsOptions = 1,
  kSettingsDictionary = 2,
  kSettingsHotwords = 4,
  kSettingsHomophone = 8,
  kSettingsSpeakers = 16,
  kSettingsVoiceprints = 32,
  kSettingsAll = 63,
};

struct SettingsEntry {
  std::string name;
  std::string data;
};

/** Build / parse the SEASET01 byte container. */
bool WriteSettingsPack(const std::string& path, const std::vector<SettingsEntry>& entries, std::string* err);
bool ReadSettingsPack(const std::string& path, std::vector<SettingsEntry>* entries, std::string* err);

/** Snapshot the engine into path. flags = AsrSettingsFlags bitmask. */
bool ExportSettings(Engine* engine, const std::string& path, int32_t flags, std::string* err);
/** Apply path onto the live engine. */
bool ImportSettings(Engine* engine, const std::string& path, int32_t flags, std::string* err);

}  // namespace sherpa_embed_asr

#endif  /* SHERPA_EMBED_ASR_SETTINGS_PACK_HPP_ */
