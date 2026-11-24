/**
 * @file text_format.hpp
 * @brief JSON strings and numbers, and number parsing, independent of the
 *        host's C locale. Internal; not installed.
 *
 * snprintf("%f") / atof / strtod follow LC_NUMERIC: a host that sets a
 * locale with a ',' decimal point (setlocale(LC_ALL, "") on de_DE, fr_FR ...)
 * would get "0,250" in JSON events and read "0.3" in the schema defaults or a
 * TSV as 0. Everything here goes through std::to_chars / std::from_chars,
 * which never look at the locale. One JSON string escaper for the library.
 */
#ifndef SHERPA_EMBED_ASR_TEXT_FORMAT_HPP_
#define SHERPA_EMBED_ASR_TEXT_FORMAT_HPP_

#include <charconv>
#include <cmath>
#include <cstdio>
#include <string>
#include <string_view>
#include <system_error>

namespace sherpa_embed_asr {

/* JSON string body: quote, backslash and control characters escaped */
inline std::string JsonEscape(std::string_view s) {
  std::string o;
  o.reserve(s.size() + 8);
  for (const char ch : s) {
    const unsigned char c = static_cast<unsigned char>(ch);
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      default:
        if (c < 0x20) {
          char b[8];
          std::snprintf(b, sizeof(b), "\\u%04x", static_cast<unsigned>(c)); /* integer: no locale */
          o += b;
        } else {
          o.push_back(ch);
        }
    }
  }
  return o;
}

/* a JSON string: "body" */
inline std::string JsonQuote(std::string_view s) { return "\"" + JsonEscape(s) + "\""; }

/* v with `digits` decimals ("%.*f"); NaN / inf -> "null" (not a JSON number) */
inline std::string FormatFixed(double v, int digits) {
  if (!std::isfinite(v)) return "null";
  char b[64];
  const auto r = std::to_chars(b, b + sizeof(b), v, std::chars_format::fixed, digits);
  return r.ec == std::errc() ? std::string(b, r.ptr) : std::string("0");
}

/* v with `sig` significant digits ("%.*g"); NaN / inf -> "null" */
inline std::string FormatGeneral(double v, int sig) {
  if (!std::isfinite(v)) return "null";
  char b[64];
  const auto r = std::to_chars(b, b + sizeof(b), v, std::chars_format::general, sig);
  return r.ec == std::errc() ? std::string(b, r.ptr) : std::string("0");
}

/* the leading number of s (spaces and a '+' skipped), like atof but with '.'
 * always; `fallback` when there is none */
inline double ParseLeadingDouble(std::string_view s, double fallback = 0.0) {
  size_t i = 0;
  while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i;
  if (i < s.size() && s[i] == '+') ++i;
  double v = 0.0;
  const auto r = std::from_chars(s.data() + i, s.data() + s.size(), v);
  return r.ec == std::errc() ? v : fallback;
}

/* the whole of s is one finite number (strict: "0.3x" and "" fail) */
inline bool ParseWholeDouble(std::string_view s, double* out) {
  size_t a = 0, b = s.size();
  while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
  while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
  if (a < b && s[a] == '+') ++a;
  double v = 0.0;
  const auto r = std::from_chars(s.data() + a, s.data() + b, v);
  if (r.ec != std::errc() || r.ptr != s.data() + b || !std::isfinite(v)) return false;
  *out = v;
  return true;
}

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_TEXT_FORMAT_HPP_ */
