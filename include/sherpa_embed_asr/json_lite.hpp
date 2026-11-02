/**
 * @file json_lite.hpp
 * @brief Minimal JSON reader (objects, arrays, strings, numbers kept as text)
 *        shared by the term dictionary and the config loader. Internal.
 */
#ifndef SHERPA_EMBED_ASR_JSON_LITE_HPP_
#define SHERPA_EMBED_ASR_JSON_LITE_HPP_

#include <cctype>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "sherpa_embed_asr/textpost.hpp"

namespace sherpa_embed_asr {
namespace json {

struct JsonValue {
  enum Kind { kNull, kBool, kNumber, kString, kArray, kObject } kind = kNull;
  std::string str;
  std::vector<JsonValue> items;
  std::vector<std::pair<std::string, JsonValue>> members;
  const JsonValue* Get(const std::string& k) const {
    for (const auto& m : members)
      if (m.first == k) return &m.second;
    return nullptr;
  }
};

class JsonReader {
 public:
  explicit JsonReader(const std::string& s) : s_(s) {}
  bool Parse(JsonValue* v, std::string* err) {
    if (!Value(v)) {
      *err = "invalid JSON at byte " + std::to_string(pos_);
      return false;
    }
    Ws();
    if (pos_ != s_.size()) {
      *err = "trailing data at byte " + std::to_string(pos_);
      return false;
    }
    return true;
  }

 private:
  const std::string& s_;
  size_t pos_ = 0;
  int depth_ = 0;
  void Ws() {
    while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r'))
      ++pos_;
  }
  bool Lit(const char* w) {
    const size_t n = std::char_traits<char>::length(w);
    if (s_.compare(pos_, n, w) != 0) return false;
    pos_ += n;
    return true;
  }
  static void PutUtf8(uint32_t cp, std::string* out) { *out += U32ToUtf8(std::u32string(1, cp)); }
  bool Hex4(uint32_t* v) {
    if (pos_ + 4 > s_.size()) return false;
    *v = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = s_[pos_++];
      *v <<= 4;
      if (c >= '0' && c <= '9') *v |= c - '0';
      else if (c >= 'a' && c <= 'f') *v |= c - 'a' + 10;
      else if (c >= 'A' && c <= 'F') *v |= c - 'A' + 10;
      else return false;
    }
    return true;
  }
  bool String(std::string* out) {
    if (pos_ >= s_.size() || s_[pos_] != '"') return false;
    ++pos_;
    while (pos_ < s_.size()) {
      const char c = s_[pos_++];
      if (c == '"') return true;
      if (c != '\\') {
        out->push_back(c);
        continue;
      }
      if (pos_ >= s_.size()) return false;
      const char e = s_[pos_++];
      switch (e) {
        case '"': out->push_back('"'); break;
        case '\\': out->push_back('\\'); break;
        case '/': out->push_back('/'); break;
        case 'b': out->push_back('\b'); break;
        case 'f': out->push_back('\f'); break;
        case 'n': out->push_back('\n'); break;
        case 'r': out->push_back('\r'); break;
        case 't': out->push_back('\t'); break;
        case 'u': {
          uint32_t cp = 0;
          if (!Hex4(&cp)) return false;
          if (cp >= 0xD800 && cp <= 0xDBFF && s_.compare(pos_, 2, "\\u") == 0) {
            pos_ += 2;
            uint32_t lo = 0;
            if (!Hex4(&lo)) return false;
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
          }
          PutUtf8(cp, out);
          break;
        }
        default: return false;
      }
    }
    return false;
  }
  bool Value(JsonValue* v) {
    if (++depth_ > 64) return false;
    Ws();
    bool ok = false;
    if (pos_ >= s_.size()) {
      ok = false;
    } else if (s_[pos_] == '"') {
      v->kind = JsonValue::kString;
      ok = String(&v->str);
    } else if (s_[pos_] == '[') {
      v->kind = JsonValue::kArray;
      ++pos_;
      Ws();
      if (pos_ < s_.size() && s_[pos_] == ']') {
        ++pos_;
        ok = true;
      } else {
        while (true) {
          v->items.emplace_back();
          if (!Value(&v->items.back())) break;
          Ws();
          if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
          if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; ok = true; }
          break;
        }
      }
    } else if (s_[pos_] == '{') {
      v->kind = JsonValue::kObject;
      ++pos_;
      Ws();
      if (pos_ < s_.size() && s_[pos_] == '}') {
        ++pos_;
        ok = true;
      } else {
        while (true) {
          Ws();
          std::string key;
          if (!String(&key)) break;
          Ws();
          if (pos_ >= s_.size() || s_[pos_] != ':') break;
          ++pos_;
          JsonValue val;
          if (!Value(&val)) break;
          v->members.emplace_back(std::move(key), std::move(val));
          Ws();
          if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
          if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; ok = true; }
          break;
        }
      }
    } else if (Lit("true")) {
      v->kind = JsonValue::kBool;
      v->str = "true";
      ok = true;
    } else if (Lit("false")) {
      v->kind = JsonValue::kBool;
      v->str = "false";
      ok = true;
    } else if (Lit("null")) {
      v->kind = JsonValue::kNull;
      ok = true;
    } else {
      const size_t p0 = pos_;
      while (pos_ < s_.size() && (std::isdigit(static_cast<unsigned char>(s_[pos_])) || s_[pos_] == '-' ||
                                  s_[pos_] == '+' || s_[pos_] == '.' || s_[pos_] == 'e' || s_[pos_] == 'E'))
        ++pos_;
      v->kind = JsonValue::kNumber;
      v->str = s_.substr(p0, pos_ - p0);
      ok = pos_ > p0;
    }
    --depth_;
    return ok;
  }
};

}  // namespace json
}  // namespace sherpa_embed_asr

#endif  /* SHERPA_EMBED_ASR_JSON_LITE_HPP_ */
