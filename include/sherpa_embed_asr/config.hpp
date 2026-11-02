/**
 * @file config.hpp
 * @brief Engine settings from configs/*.json via the shared schema
 *        (python/sherpa_embed_asr/config_schema.json, embedded at build time).
 */
#ifndef SHERPA_EMBED_ASR_CONFIG_HPP_
#define SHERPA_EMBED_ASR_CONFIG_HPP_

#include <map>
#include <string>
#include <vector>

namespace sherpa_embed_asr {

struct SchemaEntry {
  std::string key;                /* canonical name (Python field) */
  std::vector<std::string> json;  /* dotted paths in configs/*.json */
  std::string native;             /* C++ option name ("" = not in C++) */
  std::string structf;            /* AsrConfig field ("" = none) */
};

/** The embedded schema (parsed once). */
const std::vector<SchemaEntry>& ConfigSchema();

/** C++ option name for a canonical or native key ("" when unknown). */
std::string NativeOptionName(const std::string& key);

/** Read a config JSON: native options "k=v;..." (in schema order) plus
 *  AsrConfig field values (struct name → text). Bare model file names
 *  (encoder etc.) are joined with asr.model_dir like the Python harness. */
bool LoadConfigJson(const std::string& path, std::string* native_options,
                    std::map<std::string, std::string>* struct_fields, std::string* error);

}  // namespace sherpa_embed_asr

#endif  /* SHERPA_EMBED_ASR_CONFIG_HPP_ */
