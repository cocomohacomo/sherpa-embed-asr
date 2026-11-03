/**
 * @file llm_context.cpp
 * @brief llm_session / llm_context JSON (python sherpa_embed_asr.llm_context).
 */
#include "llm_context.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>

namespace sherpa_embed_asr {
namespace {

const char* kSchema = "sherpa-embed-asr.llm-context/1";

std::string Str(const std::string& s) {
  std::string o = "\"";
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') {
      o.push_back('\\');
      o.push_back(static_cast<char>(c));
    } else if (c < 0x20) {
      char b[8];
      std::snprintf(b, sizeof(b), "\\u%04x", c);
      o += b;
    } else {
      o.push_back(static_cast<char>(c));
    }
  }
  return o + "\"";
}

std::string Num(double v) {
  char b[40];
  std::snprintf(b, sizeof(b), "%.17g", v);
  return b;
}

/* python round(v, digits) as a JSON number */
std::string Fixed(double v, int digits) {
  char b[40];
  std::snprintf(b, sizeof(b), "%.*f", digits, v);
  return b;
}

std::string Bool(bool b) { return b ? "true" : "false"; }

std::u32string Strip(const std::u32string& s) {
  auto sp = [](char32_t c) { return c == U' ' || c == U'\t' || c == U'\n' || c == U'\r' || c == 0x3000 || c == 0xA0; };
  size_t a = 0, b = s.size();
  while (a < b && sp(s[a])) ++a;
  while (b > a && sp(s[b - 1])) --b;
  return s.substr(a, b - a);
}

}  // namespace

std::string LlmSessionJson(const std::string& language, const std::string& asr_model,
                           const TermDictionaryNative* dictionary, int32_t sample_rate) {
  std::string o = "{\"type\":\"llm_session\",\"schema\":" + Str(kSchema) + ",\"language\":" + Str(language) +
                  ",\"asr_model\":" + Str(asr_model) + ",\"sample_rate\":" + std::to_string(sample_rate) +
                  ",\"dictionary\":[";
  if (dictionary && dictionary->Loaded()) {
    bool first = true;
    for (const auto& e : dictionary->Entries()) {
      if (!first) o += ",";
      first = false;
      o += "{\"term\":" + Str(U32ToUtf8(e.term)) + ",\"reading\":" +
           (e.reading.empty() ? std::string("null") : Str(U32ToUtf8(e.reading))) + ",\"aliases\":[";
      for (size_t i = 0; i < e.aliases.size(); ++i) o += (i ? "," : "") + Str(U32ToUtf8(e.aliases[i]));
      o += "],\"boost\":" + (e.has_boost ? Num(e.boost) : std::string("null")) + "}";
    }
  }
  return o + "]}";
}

std::string LlmContextJson(const LlmFinal& f) {
  std::string o = "{\"type\":\"llm_context\",\"schema\":" + Str(kSchema) + ",\"id\":" + std::to_string(f.id);
  o += ",\"t0\":" + Num(f.t0) + ",\"t1\":" + Num(f.t1) + ",\"speech_t0\":" + Num(f.speech_t0) +
       ",\"speech_t1\":" + Num(f.speech_t1);
  o += ",\"speaker\":" + (f.speaker ? Str(*f.speaker) : std::string("null"));
  o += ",\"overlapped\":" + Bool(f.overlapped) + ",\"backchannel\":" + Bool(f.backchannel);
  o += ",\"text\":" + Str(f.text) + ",\"raw_text\":" + Str(f.raw_text) + ",\"cut_end\":" + Bool(f.cut_end);
  /* tokens (python token_rows) */
  o += ",\"tokens\":[";
  std::vector<double> lps;
  if (f.tokens) {
    for (size_t i = 0; i < f.tokens->size(); ++i) {
      const AsrToken& t = (*f.tokens)[i];
      o += (i ? "," : "") + std::string("{\"text\":") + Str(t.text) + ",\"t\":" + Fixed(f.token_t0 + t.t, 3) +
           ",\"logprob\":" + (t.has_logprob ? Fixed(t.logprob, 4) : std::string("null")) + "}";
      if (t.has_logprob) lps.push_back(t.logprob);
    }
  }
  o += "]";
  /* confidence (python confidence_summary): ranges index raw_text code points */
  o += ",\"confidence\":{";
  if (lps.empty()) {
    o += "\"mean_logprob\":null,\"min_logprob\":null,\"low\":[]}";
  } else {
    double sum = 0.0, mn = std::numeric_limits<double>::infinity();
    for (double v : lps) {
      sum += v;
      mn = std::min(mn, v);
    }
    o += "\"mean_logprob\":" + Fixed(sum / static_cast<double>(lps.size()), 4) + ",\"min_logprob\":" + Fixed(mn, 4) +
         ",\"low\":[";
    const std::u32string raw = Utf8ToU32(f.raw_text);
    std::vector<std::pair<size_t, size_t>> spans;
    size_t pos = 0;
    for (const AsrToken& t : *f.tokens) {
      const std::u32string piece = Strip(Utf8ToU32(t.text));
      if (piece.empty()) continue;
      const size_t idx = raw.find(piece, pos);
      if (idx == std::u32string::npos) continue;
      const size_t end = idx + piece.size();
      if (t.has_logprob && t.logprob < f.low_logprob) {
        if (!spans.empty() && spans.back().second == idx) spans.back().second = end;
        else spans.emplace_back(idx, end);
      }
      pos = end;
    }
    for (size_t i = 0; i < spans.size(); ++i)
      o += (i ? "," : "") + std::string("[") + std::to_string(spans[i].first) + "," + std::to_string(spans[i].second) + "]";
    o += "]}";
  }
  o += ",\"reading\":null,\"dictionary_edits\":[";
  for (size_t i = 0; i < f.edits.size(); ++i)
    o += (i ? "," : "") + std::string("{\"from\":") + Str(f.edits[i].from) + ",\"to\":" + Str(f.edits[i].to) +
         ",\"kind\":" + Str(f.edits[i].kind) + "}";
  o += "],\"postprocess\":{\"punctuation\":" + Str(f.punctuation) + ",\"numerals\":" + Str(f.numerals) + "}}";
  return o;
}

}  // namespace sherpa_embed_asr
