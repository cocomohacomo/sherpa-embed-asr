/**
 * @file transcript.cpp
 * @brief Transcript export (mirrors python/sherpa_embed_asr/transcript.py).
 */
#include "sherpa_embed_asr/transcript.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace sherpa_embed_asr {
namespace {

/* code points that are not 、。？！ (char times cover those) */
size_t PlainCount(const std::string& s) {
  size_t n = 0;
  for (size_t i = 0; i < s.size();) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    const size_t len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : 4;
    const std::string ch = s.substr(i, len);
    if (ch != "\xe3\x80\x81" && ch != "\xe3\x80\x82" && ch != "\xef\xbc\x9f" && ch != "\xef\xbc\x81" &&
        ch != " ")
      ++n;
    i += len;
  }
  return n;
}

std::string Esc(const std::string& s) {
  std::string out = "\"";
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char b[8];
          std::snprintf(b, sizeof(b), "\\u%04x", c);
          out += b;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  return out + "\"";
}

std::string F3(double x) {
  char b[48];
  std::snprintf(b, sizeof(b), "%.3f", x);
  return b;
}

long long Ms(double t) { return static_cast<long long>(std::floor(std::max(0.0, t) * 1000.0 + 0.5)); }

std::string Clock(double t, char sep) {
  long long ms = Ms(t);
  const long long h = ms / 3600000;
  ms %= 3600000;
  const long long m = ms / 60000;
  ms %= 60000;
  const long long s = ms / 1000;
  ms %= 1000;
  char b[48];
  std::snprintf(b, sizeof(b), "%02lld:%02lld:%02lld%c%03lld", h, m, s, sep, ms);
  return b;
}

std::string Hms(double t) {
  const long long s = static_cast<long long>(std::floor(std::max(0.0, t)));
  char b[48];
  std::snprintf(b, sizeof(b), "%02lld:%02lld:%02lld", s / 3600, s % 3600 / 60, s % 60);
  return b;
}

std::string Trim(const std::string& s) {
  size_t a = 0, b = s.size();
  auto sp = [&](size_t i) { return s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r'; };
  while (a < b && sp(a)) ++a;
  while (b > a && sp(b - 1)) --b;
  return s.substr(a, b - a);
}

}  // namespace

void TranscriptNative::Clear() {
  std::lock_guard<std::mutex> lock(mu_);
  segments_.clear();
  relabel_.clear();
}

void TranscriptNative::AddFinal(TranscriptSegmentNative seg) {
  seg.text = Trim(seg.text);
  if (seg.text.empty()) return;
  std::lock_guard<std::mutex> lock(mu_);
  segments_.push_back(std::move(seg));
}

bool TranscriptNative::ReplaceText(double start, double end, const std::string& original,
                                   const std::string& text) {
  const std::string t = Trim(text), o = Trim(original);
  if (t.empty()) return false;
  std::lock_guard<std::mutex> lock(mu_);
  for (auto it = segments_.rbegin(); it != segments_.rend(); ++it) {
    if (std::fabs(it->start - start) > 1e-6 || std::fabs(it->end - end) > 1e-6 || it->text != o) continue;
    if (it->chars.size() != PlainCount(t)) it->chars.clear();
    it->text = t;
    return true;
  }
  return false;
}

std::string TranscriptNative::SpeakerOf(const TranscriptSegmentNative& s) const {
  std::string best = s.speaker_live;
  double best_ov = 0.0;
  for (const auto& x : relabel_) {
    if (x.from != s.speaker_live) continue;
    const double ov = std::min(s.end, x.t1) - std::max(s.start, x.t0);
    if (ov > best_ov) {
      best = x.to;
      best_ov = ov;
    }
  }
  return best;
}

std::string TranscriptNative::Json() const {
  std::vector<std::string> spks;
  std::string segs;
  for (size_t i = 0; i < segments_.size(); ++i) {
    const auto& s = segments_[i];
    const std::string spk = SpeakerOf(s);
    if (!spk.empty() && std::find(spks.begin(), spks.end(), spk) == spks.end()) spks.push_back(spk);
    std::string chars;
    for (size_t k = 0; k < s.chars.size(); ++k) {
      if (k) chars += ",";
      chars += "{\"c\":" + Esc(s.chars[k].first) + ",\"t\":" + F3(s.chars[k].second) + "}";
    }
    if (i) segs += ",\n";
    segs += "{\"start\":" + F3(s.start) + ",\"end\":" + F3(s.end) + ",\"speaker\":" + Esc(spk) +
            ",\"speaker_live\":" + Esc(s.speaker_live) + ",\"text\":" + Esc(s.text) +
            ",\"overlapped\":" + (s.overlapped ? "true" : "false") +
            ",\"backchannel\":" + (s.backchannel ? "true" : "false") + ",\"chars\":[" + chars + "]}";
  }
  std::string sp;
  for (size_t i = 0; i < spks.size(); ++i) sp += (i ? "," : "") + Esc(spks[i]);
  return "{\"version\":1,\"speakers\":[" + sp + "],\"segments\":[\n" + segs + "\n]}\n";
}

std::string TranscriptNative::Cues(char sep, bool voice) const {
  std::string out;
  for (size_t i = 0; i < segments_.size(); ++i) {
    const auto& s = segments_[i];
    const std::string spk = SpeakerOf(s);
    const std::string times = Clock(s.start, sep) + " --> " + Clock(s.end, sep);
    if (voice) {
      out += times + "\n" + (spk.empty() ? s.text : "<v " + spk + ">" + s.text) + "\n\n";
    } else {
      out += std::to_string(i + 1) + "\n" + times + "\n" + (spk.empty() ? s.text : "[" + spk + "] " + s.text) +
             "\n\n";
    }
  }
  return out;
}

std::string TranscriptNative::Text() const {
  std::string out, cur, body;
  double start = 0.0;
  bool have = false;
  auto para = [&]() {
    out += "[" + Hms(start) + "] " + (cur.empty() ? body : cur + ": " + body) + "\n";
  };
  for (const auto& s : segments_) {
    const std::string spk = SpeakerOf(s);
    if (have && spk == cur) {
      body += s.text;
      continue;
    }
    if (have) para();
    cur = spk;
    start = s.start;
    body = s.text;
    have = true;
  }
  if (have) para();
  return out;
}

bool TranscriptNative::Export(const std::string& fmt, std::string* out) const {
  std::lock_guard<std::mutex> lock(mu_);
  if (fmt == "json") *out = Json();
  else if (fmt == "srt") *out = Cues(',', false);
  else if (fmt == "vtt") *out = "WEBVTT\n\n" + Cues('.', true);
  else if (fmt == "txt" || fmt == "text") *out = Text();
  else return false;
  return true;
}

}  // namespace sherpa_embed_asr
