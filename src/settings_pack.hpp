/**
 * @file settings_pack.hpp
 * @brief SEASET01 user-settings archive (docs/SETTINGS_PACK.md, docs/STORAGE.md).
 */
#ifndef SHERPA_EMBED_ASR_SETTINGS_PACK_HPP_
#define SHERPA_EMBED_ASR_SETTINGS_PACK_HPP_

#include <cstdint>
#include <string>
#include <vector>

#include "archive.hpp"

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
  /* how the file is written (ASR_STORE_*): plain even with voiceprints /
   * sealed with the device key even without them */
  kStorePlain = 1 << 16,
  kStoreSeal = 1 << 17,
};

/** The engine's settings as entries (manifest not included); *components = their names. */
bool CollectSettings(Engine* engine, int32_t flags, std::vector<ArchiveEntry>* entries,
                     std::vector<std::string>* components, std::string* err);
/** Check every requested entry (apply=false) or apply them (apply=true; after a check). */
bool ApplySettings(Engine* engine, const std::vector<ArchiveEntry>& entries, int32_t flags, bool apply,
                   std::string* warn, std::string* err);
/** "name1","name2" -> ["name1","name2"] */
std::string JsonStringArray(const std::vector<std::string>& items);

/** Snapshot the engine into path. flags = AsrSettingsFlags bitmask. A
 *  non-empty passphrase seals the file so that it opens anywhere with it. */
bool ExportSettings(Engine* engine, const std::string& path, int32_t flags, const std::string& passphrase,
                    std::string* err);
/** Apply path onto the live engine. */
bool ImportSettings(Engine* engine, const std::string& path, int32_t flags, const std::string& passphrase,
                    std::string* err);

}  // namespace sherpa_embed_asr

#endif  /* SHERPA_EMBED_ASR_SETTINGS_PACK_HPP_ */
