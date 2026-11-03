/**
 * @file config.hpp
 * @brief Engine settings from configs/<name>.json via the shared schema
 *        (python/sherpa_embed_asr/config_schema.json, embedded at build time).
 */
#ifndef SHERPA_EMBED_ASR_CONFIG_HPP_
#define SHERPA_EMBED_ASR_CONFIG_HPP_

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace sherpa_embed_asr {

struct SchemaEntry {
  std::string key;                /* canonical name (Python field) */
  std::vector<std::string> json;  /* dotted paths in configs/<name>.json */
  std::string native;             /* C++ option name ("" = not in C++) */
  std::string structf;            /* AsrConfig field ("" = none) */
  std::string def;                /* product default as option text */
  bool has_default = false;
};

/** The embedded schema (parsed once). */
const std::vector<SchemaEntry>& ConfigSchema();

/** C++ option name for a canonical or native key ("" when unknown). */
std::string NativeOptionName(const std::string& key);

/** Product default of a setting (canonical key or native option name) as
 *  option text ("1"/"0" for booleans, "none" for null). The one source of
 *  defaults for the engine and its components; throws std::logic_error for
 *  an unknown name (a programming error caught by the tests). */
const std::string& SchemaDefault(const std::string& name);
double SchemaDouble(const std::string& name);
inline float SchemaFloat(const std::string& name) { return static_cast<float>(SchemaDouble(name)); }
inline int32_t SchemaInt(const std::string& name) { return static_cast<int32_t>(SchemaDouble(name)); }
bool SchemaBool(const std::string& name);

/** Every native option with its default, "k=v;..." (engine start values). */
const std::string& SchemaDefaultOptions();

/** Read a config JSON: native options "k=v;..." (in schema order) plus
 *  AsrConfig field values (struct name → text). Bare model file names
 *  (encoder etc.) are joined with asr.model_dir like the Python harness. */
bool LoadConfigJson(const std::string& path, std::string* native_options,
                    std::map<std::string, std::string>* struct_fields, std::string* error);

}  // namespace sherpa_embed_asr

#endif  /* SHERPA_EMBED_ASR_CONFIG_HPP_ */
