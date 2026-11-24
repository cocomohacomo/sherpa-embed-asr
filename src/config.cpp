/**
 * @file config.cpp
 * @brief configs/<name>.json → engine options through the shared schema
 *        (same rules as python AsrHarnessConfig.from_dict).
 */
#include "sherpa_embed_asr/config.hpp"
#include "text_format.hpp"
#include "path_util.hpp"

#include <cstdlib>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>

#include "sherpa_embed_asr/json_lite.hpp"

namespace sherpa_embed_asr {
namespace {
#include "config_schema_data.inc"

const json::JsonValue* Lookup(const json::JsonValue& root, const std::string& path) {
  const json::JsonValue* node = &root;
  size_t pos = 0;
  while (pos <= path.size()) {
    const size_t dot = path.find('.', pos);
    const std::string part = path.substr(pos, dot == std::string::npos ? std::string::npos : dot - pos);
    if (node->kind != json::JsonValue::kObject) return nullptr;
    node = node->Get(part);
    if (!node) return nullptr;
    if (dot == std::string::npos) break;
    pos = dot + 1;
  }
  return node;
}

std::string ValueText(const json::JsonValue& v) {
  switch (v.kind) {
    case json::JsonValue::kNull:
      return "none";
    case json::JsonValue::kBool:
      return v.str == "true" ? "1" : "0";
    default:
      return v.str;
  }
}

bool IsBareFileName(const std::string& p) { return p.find('/') == std::string::npos && p.find('\\') == std::string::npos; }

}  // namespace

const std::vector<SchemaEntry>& ConfigSchema() {
  static std::vector<SchemaEntry> schema;
  static std::once_flag once;
  std::call_once(once, [] {
    json::JsonValue root;
    std::string err;
    if (!json::JsonReader(kConfigSchemaJson).Parse(&root, &err)) return;
    const json::JsonValue* list = root.Get("entries");
    if (!list || list->kind != json::JsonValue::kArray) return;
    for (const auto& e : list->items) {
      SchemaEntry s;
      if (const auto* k = e.Get("key")) s.key = k->str;
      if (const auto* j = e.Get("json")) {
        for (const auto& p : j->items) s.json.push_back(p.str);
      }
      if (const auto* n = e.Get("native")) s.native = n->str;
      if (const auto* f = e.Get("struct")) s.structf = f->str;
      if (const auto* d = e.Get("default")) {
        s.def = ValueText(*d);
        s.has_default = true;
      }
      schema.push_back(s);
    }
  });
  return schema;
}

const std::string& SchemaDefault(const std::string& name) {
  const SchemaEntry* hit = nullptr;
  for (const auto& e : ConfigSchema()) {
    if (e.key == name) {
      hit = &e;
      break;
    }
  }
  if (!hit) {
    for (const auto& e : ConfigSchema()) {
      if (!e.native.empty() && e.native == name) {
        hit = &e;
        break;
      }
    }
  }
  if (!hit || !hit->has_default) throw std::logic_error("config_schema.json: no default for '" + name + "'");
  return hit->def;
}

double SchemaDouble(const std::string& name) { return ParseLeadingDouble(SchemaDefault(name)); }

bool SchemaBool(const std::string& name) { return SchemaDefault(name) == "1"; }

const std::string& SchemaDefaultOptions() {
  static const std::string text = [] {
    std::string t;
    for (const auto& e : ConfigSchema()) {
      if (!e.native.empty() && e.has_default) t += e.native + "=" + e.def + ";";
    }
    return t;
  }();
  return text;
}

std::string NativeOptionName(const std::string& key) {
  for (const auto& e : ConfigSchema()) {
    if (e.key == key || (!e.native.empty() && e.native == key)) return e.native;
  }
  return std::string();
}

bool LoadConfigJson(const std::string& path, std::string* native_options,
                    std::map<std::string, std::string>* struct_fields, std::string* error) {
  std::ifstream in(FsPath(path), std::ios::binary);
  if (!in) {
    *error = "config not found: " + path;
    return false;
  }
  std::stringstream ss;
  ss << in.rdbuf();
  std::string text = ss.str();
  if (text.size() >= 3 && static_cast<unsigned char>(text[0]) == 0xEF) text = text.substr(3); /* BOM */
  json::JsonValue root;
  std::string err;
  if (!json::JsonReader(text).Parse(&root, &err) || root.kind != json::JsonValue::kObject) {
    *error = path + ": " + (err.empty() ? std::string("top level must be an object") : err);
    return false;
  }
  native_options->clear();
  for (const auto& e : ConfigSchema()) {
    const json::JsonValue* v = nullptr;
    for (const auto& p : e.json) {
      if ((v = Lookup(root, p)) != nullptr) break;
    }
    if (!v || v->kind == json::JsonValue::kArray || v->kind == json::JsonValue::kObject) continue;
    const std::string value = ValueText(*v);
    if (!e.native.empty()) {
      if (value.find(';') != std::string::npos || value.find('\n') != std::string::npos) {
        *error = path + ": '" + e.key + "' must not contain ';' or newlines";
        return false;
      }
      *native_options += e.native + "=" + value + ";";
    }
    if (!e.structf.empty()) (*struct_fields)[e.structf] = value;
  }
  /* python AsrHarnessConfig.resolve: bare model file names live in model_dir */
  const auto md = struct_fields->find("model_dir");
  const std::string model_dir = md != struct_fields->end() ? md->second : SchemaDefault("model_dir");
  for (const char* f : {"encoder_path", "decoder_path", "joiner_path", "tokens_path"}) {
    auto it = struct_fields->find(f);
    if (it != struct_fields->end() && IsBareFileName(it->second)) it->second = model_dir + "/" + it->second;
  }
  return true;
}

}  // namespace sherpa_embed_asr
