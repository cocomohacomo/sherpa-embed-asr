/**
 * @file channel_speakers.cpp
 * @brief ChannelSpeakerBook (see channel_speakers.hpp).
 */
#include "channel_speakers.hpp"

#include <algorithm>
#include <cstdio>

namespace sherpa_embed_asr {

void ChannelSpeakerBook::AddFinal(const std::string& id, double t0, double t1) {
  Row& r = book_[id];
  r.sec += t1 - t0;
  r.pieces += 1;
  r.first = std::min(r.first, t0);
  r.last = std::max(r.last, t1);
  r.spans.emplace_back(t0, t1);
}

std::vector<RelabelSegment> ChannelSpeakerBook::Rename(const std::string& id, const std::string& name) {
  Row& r = book_[id];
  r.name = name;
  std::vector<RelabelSegment> segs;
  for (const auto& sp : r.spans) segs.push_back({sp.first, sp.second, id, id});
  return segs;
}

std::string ChannelSpeakerBook::Name(const std::string& id) const {
  const auto it = book_.find(id);
  return it == book_.end() ? std::string() : it->second.name;
}

std::string ChannelSpeakerBook::Json() const {
  std::vector<std::pair<std::string, const Row*>> rows;
  for (const auto& kv : book_)
    if (kv.second.pieces > 0) rows.emplace_back(kv.first, &kv.second);
  std::stable_sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second->sec > b.second->sec; });
  auto esc = [](const std::string& s) {
    std::string o;
    for (char c : s) {
      if (c == '"' || c == '\\') o += '\\';
      if (static_cast<unsigned char>(c) < 0x20) continue;
      o += c;
    }
    return o;
  };
  std::string js = "[";
  char buf[160];
  for (size_t i = 0; i < rows.size(); ++i) {
    const Row& r = *rows[i].second;
    std::snprintf(buf, sizeof(buf), ",\"seconds\":%.2f,\"pieces\":%d,\"first\":%.2f,\"last\":%.2f}", r.sec, r.pieces,
                  r.first, r.last);
    js += (i ? "," : "") + std::string("{\"id\":\"") + esc(rows[i].first) + "\",\"name\":\"" + esc(r.name) + "\"" + buf;
  }
  return js + "]";
}

}  // namespace sherpa_embed_asr
