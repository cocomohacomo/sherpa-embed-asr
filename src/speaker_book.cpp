/**
 * @file speaker_book.cpp
 * @brief SpeakerBook: merged ids, names and pinned pieces (docs/SPEAKER_HOTWORD_PLAN.md §4).
 */
#include "sherpa_embed_asr/speaker_book.hpp"

#include "byte_io.hpp"

#include <cmath>

#include "sherpa_embed_asr/diarization.hpp"

namespace sherpa_embed_asr {

SpeakerBook::Key SpeakerBook::PieceKey(double t0, double t1) {
  return {std::llround(t0 * 1000.0), std::llround(t1 * 1000.0)};
}

void SpeakerBook::Clear() {
  merged_.clear();
  names_.clear();
  user_.clear();
  voiceprint_.clear();
}

std::string SpeakerBook::Resolve(const std::string& id) const {
  std::string cur = id;
  for (int guard = 0; guard < 64; ++guard) {
    const auto it = merged_.find(cur);
    if (it == merged_.end()) break;
    cur = it->second;
  }
  return cur;
}

void SpeakerBook::Merge(const std::string& from, const std::string& into) {
  const std::string a = Resolve(from), b = Resolve(into);
  if (a.empty() || b.empty() || a == b) return;
  merged_[a] = b;
  for (auto& p : user_)
    if (p.second == a) p.second = b;
  if (!names_.count(b) && names_.count(a)) names_[b] = names_[a];
  names_.erase(a);
}

void SpeakerBook::SetName(const std::string& id, const std::string& name) {
  const std::string r = Resolve(id);
  if (r.empty()) return;
  if (name.empty()) names_.erase(r);
  else names_[r] = name;
}

std::string SpeakerBook::Name(const std::string& id) const {
  const auto it = names_.find(Resolve(id));
  return it == names_.end() ? std::string() : it->second;
}

void SpeakerBook::Pin(const Key& k, const std::string& id, Source s) {
  (s == Source::kUser ? user_ : voiceprint_)[k] = id;
}

void SpeakerBook::Unpin(const Key& k, Source s) { (s == Source::kUser ? user_ : voiceprint_).erase(k); }

const std::string* SpeakerBook::Pinned(const Key& k, Source s) const {
  const auto& m = Pins(s);
  const auto it = m.find(k);
  return it == m.end() ? nullptr : &it->second;
}

void SpeakerBook::ApplyVoiceprint(std::vector<RelabelSegment>* rows) const {
  if (!rows || voiceprint_.empty()) return;
  for (auto& r : *rows)
    if (const std::string* p = Pinned(PieceKey(r.t0, r.t1), Source::kVoiceprint)) r.to = *p;
}

void SpeakerBook::ApplyUser(std::vector<RelabelSegment>* rows) const {
  if (!rows || (merged_.empty() && user_.empty())) return;
  for (auto& r : *rows) {
    const std::string* p = Pinned(PieceKey(r.t0, r.t1), Source::kUser);
    r.to = Resolve(p ? *p : r.to);
  }
}

}  // namespace sherpa_embed_asr

/* ---- saved sessions ---------------------------------------------------- */
namespace sherpa_embed_asr {
namespace {

void PutMap(ByteWriter* w, const std::map<std::string, std::string>& m) {
  w->U64(m.size());
  for (const auto& kv : m) {
    w->Str(kv.first);
    w->Str(kv.second);
  }
}
void PutPins(ByteWriter* w, const std::map<SpeakerBook::Key, std::string>& m) {
  w->U64(m.size());
  for (const auto& kv : m) {
    w->I64(kv.first.first);
    w->I64(kv.first.second);
    w->Str(kv.second);
  }
}
bool GetMap(ByteReader* r, std::map<std::string, std::string>* m) {
  const uint64_t n = r->Count(16);
  for (uint64_t i = 0; i < n && r->ok(); ++i) {
    std::string k = r->Str();
    (*m)[k] = r->Str();
  }
  return r->ok();
}
bool GetPins(ByteReader* r, std::map<SpeakerBook::Key, std::string>* m) {
  const uint64_t n = r->Count(24);
  for (uint64_t i = 0; i < n && r->ok(); ++i) {
    const int64_t a = r->I64();
    const int64_t b = r->I64();
    (*m)[{a, b}] = r->Str();
  }
  return r->ok();
}

}  // namespace

std::string SpeakerBook::SaveBytes() const {
  ByteWriter w;
  PutMap(&w, merged_);
  PutMap(&w, names_);
  PutPins(&w, user_);
  PutPins(&w, voiceprint_);
  return std::move(w.bytes());
}

bool SpeakerBook::LoadBytes(const std::string& bytes) {
  ByteReader r(bytes);
  SpeakerBook b;
  if (!GetMap(&r, &b.merged_) || !GetMap(&r, &b.names_) || !GetPins(&r, &b.user_) ||
      !GetPins(&r, &b.voiceprint_) || !r.done())
    return false;
  *this = std::move(b);
  return true;
}

}  // namespace sherpa_embed_asr
