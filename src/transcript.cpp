/**
 * @file transcript.cpp
 * @brief Transcript export (mirrors python/sherpa_embed_asr/transcript.py).
 */
#include "sherpa_embed_asr/transcript.hpp"
#include "byte_io.hpp"
#include "text_format.hpp"
#include "sherpa_embed_asr/textpost.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string_view>

namespace sherpa_embed_asr {
namespace {

/* the text a reader sees: the 正文 once it arrived, else the final */
const std::string& Shown(const TranscriptSegmentNative& s) { return s.has_normalized ? s.normalized : s.text; }

/* code points that are not 、。？！ (char times cover those) */
size_t PlainCount(const std::string& s) {
  size_t n = 0;
  for (size_t i = 0; i < s.size();) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    const size_t len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : 4;
    const std::string_view ch = std::string_view(s).substr(i, len);
    if (ch != "\xe3\x80\x81" && ch != "\xe3\x80\x82" && ch != "\xef\xbc\x9f" && ch != "\xef\xbc\x81" &&
        ch != " ")
      ++n;
    i += len;
  }
  return n;
}


std::string F3(double x) { return FormatFixed(x, 3); }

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

/* a cue's text: one line (an empty line would end the cue); WebVTT: & < >
 * as entities, or a player reads them as markup */
std::string CueText(const std::string& s, bool vtt) {
  std::string out;
  for (char c : s) {
    if (c == '\r' || c == '\n') {
      if (!out.empty() && out.back() != ' ') out += ' ';
    } else if (vtt && c == '&') {
      out += "&amp;";
    } else if (vtt && c == '<') {
      out += "&lt;";
    } else if (vtt && c == '>') {
      out += "&gt;";
    } else {
      out += c;
    }
  }
  return out;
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
                                   const std::string& text, int32_t channel) {
  const std::string t = Trim(text), o = Trim(original);
  if (t.empty()) return false;
  std::lock_guard<std::mutex> lock(mu_);
  for (auto it = segments_.rbegin(); it != segments_.rend(); ++it) {
    if (std::fabs(it->start - start) > 1e-6 || std::fabs(it->end - end) > 1e-6 || it->text != o ||
        it->channel != channel) continue;
    if (it->chars.size() != PlainCount(t)) it->chars.clear();
    it->text = t;
    return true;
  }
  return false;
}

bool TranscriptNative::EditText(double start, double end, const std::string& text, std::string* before) {
  const std::string t = Trim(text);
  std::lock_guard<std::mutex> lock(mu_);
  TranscriptSegmentNative* best = nullptr;
  double best_ov = 0.0;
  for (auto& s : segments_) {
    const double ov = std::min(end, s.end) - std::max(start, s.start);
    if (ov > best_ov) {
      best_ov = ov;
      best = &s;
    }
  }
  if (!best) return false;
  if (before) *before = best->has_normalized ? best->normalized : best->text;
  if (best->chars.size() != PlainCount(t)) best->chars.clear();
  best->text = t;
  best->normalized = t;
  best->has_normalized = true;
  best->edited = true;
  return true;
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

bool TranscriptNative::SetNormalized(double start, double end, const std::string& text, int32_t channel) {
  const std::string t = Trim(text);
  std::lock_guard<std::mutex> lock(mu_);
  for (auto it = segments_.rbegin(); it != segments_.rend(); ++it) {
    if (std::fabs(it->start - start) > 1e-6 || std::fabs(it->end - end) > 1e-6 || it->channel != channel) continue;
    if (it->edited) return true; /* made from the text before the edit */
    it->normalized = t;
    it->has_normalized = true;
    return true;
  }
  return false;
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
      chars += "{\"c\":" + JsonQuote(U32ToUtf8(std::u32string(1, s.chars[k].c))) + ",\"t\":" + F3(s.chars[k].t) + "}";
    }
    if (i) segs += ",\n";
    segs += "{\"start\":" + F3(s.start) + ",\"end\":" + F3(s.end) + ",\"speaker\":" + JsonQuote(spk) +
            ",\"speaker_live\":" + JsonQuote(s.speaker_live) + ",\"text\":" + JsonQuote(s.text) +
            (s.has_normalized ? ",\"normalized\":" + JsonQuote(s.normalized) : std::string()) +
            ",\"overlapped\":" + (s.overlapped ? "true" : "false") +
            ",\"backchannel\":" + (s.backchannel ? "true" : "false") +
            (s.lost_head_sec > 0 ? ",\"lost_head_sec\":" + F3(s.lost_head_sec) : std::string()) + ",\"chars\":[" + chars + "]}";
  }
  std::string sp;
  for (size_t i = 0; i < spks.size(); ++i) sp += (i ? "," : "") + JsonQuote(spks[i]);
  return "{\"version\":1,\"speakers\":[" + sp + "],\"segments\":[\n" + segs + "\n]}\n";
}

std::string TranscriptNative::Cues(char sep, bool voice) const {
  std::string out;
  size_t cue = 0;
  for (size_t i = 0; i < segments_.size(); ++i) {
    const auto& s = segments_[i];
    if (Shown(s).empty()) continue; /* 正文化 dropped it (only an interjection) */
    ++cue;
    const std::string spk = CueText(SpeakerOf(s), voice), text = CueText(Shown(s), voice);
    const std::string times = Clock(s.start, sep) + " --> " + Clock(s.end, sep);
    if (voice) {
      out += times + "\n" + (spk.empty() ? text : "<v " + spk + ">" + text) + "\n\n";
    } else {
      out += std::to_string(cue) + "\n" + times + "\n" + (spk.empty() ? text : "[" + spk + "] " + text) + "\n\n";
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
    if (Shown(s).empty()) continue;
    const std::string spk = SpeakerOf(s);
    if (have && spk == cur) {
      body += Shown(s);
      continue;
    }
    if (have) para();
    cur = spk;
    start = s.start;
    body = Shown(s);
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

/* ---- saved sessions (docs/STORAGE.md) ---------------------------------- */
namespace sherpa_embed_asr {

std::string TranscriptNative::SaveBytes() const {
  std::lock_guard<std::mutex> lock(mu_);
  ByteWriter w;
  w.U32(1);
  w.U64(segments_.size());
  for (const auto& s : segments_) {
    w.F64(s.start);
    w.F64(s.end);
    w.Str(s.text);
    w.Str(s.normalized);
    w.Str(s.speaker_live);
    w.U8(static_cast<uint8_t>((s.has_normalized ? 1 : 0) | (s.overlapped ? 2 : 0) | (s.backchannel ? 4 : 0)));
    w.U64(s.chars.size());
    for (const auto& c : s.chars) {
      w.Str(U32ToUtf8(std::u32string(1, c.c))); /* the file keeps UTF-8 strings */
      w.F64(c.t);
    }
  }
  w.U64(relabel_.size());
  for (const auto& r : relabel_) {
    w.F64(r.t0);
    w.F64(r.t1);
    w.Str(r.from);
    w.Str(r.to);
  }
  return std::move(w.bytes());
}

bool TranscriptNative::LoadBytes(const std::string& bytes, std::string* err) {
  ByteReader r(bytes);
  if (r.U32() != 1) {
    if (err) *err = "transcript: unsupported version";
    return false;
  }
  std::vector<TranscriptSegmentNative> segs(static_cast<size_t>(r.Count(8 * 6 + 1)));
  for (auto& s : segs) {
    s.start = r.F64();
    s.end = r.F64();
    if (!std::isfinite(s.start) || !std::isfinite(s.end) || s.start < 0.0 || s.end < s.start)
      r.Fail();
    s.text = r.Str();
    s.normalized = r.Str();
    s.speaker_live = r.Str();
    const uint8_t f = r.U8();
    if ((f & ~uint8_t{7}) != 0) r.Fail();
    s.has_normalized = f & 1;
    s.overlapped = f & 2;
    s.backchannel = f & 4;
    const uint64_t nc = r.Count(16);
    s.chars.reserve(static_cast<size_t>(nc));
    bool one_each = true;
    for (uint64_t i = 0; i < nc && r.ok(); ++i) {
      const std::u32string ch = Utf8ToU32(r.Str());
      const double t = r.F64();
      if (!std::isfinite(t)) r.Fail();
      if (ch.size() != 1) one_each = false;
      s.chars.push_back({ch.empty() ? char32_t(0) : ch[0], t});
    }
    if (!one_each) s.chars.clear(); /* not one character each: no positions (as ReplaceText) */
  }
  std::vector<RelabelSegment> rel(static_cast<size_t>(r.Count(32)));
  for (auto& x : rel) {
    x.t0 = r.F64();
    x.t1 = r.F64();
    if (!std::isfinite(x.t0) || !std::isfinite(x.t1) || x.t0 < 0.0 || x.t1 < x.t0)
      r.Fail();
    x.from = r.Str();
    x.to = r.Str();
  }
  if (!r.done()) {
    if (err) *err = "transcript: damaged";
    return false;
  }
  std::lock_guard<std::mutex> lock(mu_);
  segments_ = std::move(segs);
  relabel_ = std::move(rel);
  return true;
}

}  // namespace sherpa_embed_asr
