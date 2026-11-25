/**
 * @file speaker_book.hpp
 * @brief What is known about the speakers beyond the voice clusters: merged
 *        ids, display names and pinned pieces, with where each pin came from
 *        (docs/SPEAKER_HOTWORD_PLAN.md §4).
 *
 * The clusterer (voice clusters, relabels) and the voiceprint layer
 * (identification) both read and write it, so one decision order holds
 * everywhere: the user's pins win over voiceprint pins, which win over the
 * clustering; merged ids always resolve to the id they went into.
 */
#ifndef SHERPA_EMBED_ASR_SPEAKER_BOOK_HPP_
#define SHERPA_EMBED_ASR_SPEAKER_BOOK_HPP_

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace sherpa_embed_asr {

struct RelabelSegment;

class SpeakerBook {
 public:
  using Key = std::pair<int64_t, int64_t>; /* a piece: (t0, t1) in ms, session time */
  enum class Source { kUser, kVoiceprint };

  static Key PieceKey(double t0, double t1);

  void Clear();

  /* ids: merge `from` into `into` (resolved); `from` is never used again */
  std::string Resolve(const std::string& id) const;
  void Merge(const std::string& from, const std::string& into);
  bool HasMerges() const { return !merged_.empty(); }

  /* display names (follow merges) */
  void SetName(const std::string& id, const std::string& name);
  std::string Name(const std::string& id) const;

  /* pinned pieces */
  void Pin(const Key& k, const std::string& id, Source s);
  void Unpin(const Key& k, Source s);
  /* the id pinned for the piece by `s`, or nullptr */
  const std::string* Pinned(const Key& k, Source s) const;
  bool HasPins(Source s) const { return !Pins(s).empty(); }
  const std::map<Key, std::string>& Pins(Source s) const { return s == Source::kUser ? user_ : voiceprint_; }

  /* rows' targets: voiceprint pins, then the user's pins, then merges */
  void ApplyVoiceprint(std::vector<RelabelSegment>* rows) const;
  void ApplyUser(std::vector<RelabelSegment>* rows) const;

  /* saved sessions (docs/STORAGE.md): the book as bytes; Load replaces it
   * only when the bytes parse */
  std::string SaveBytes() const;
  bool LoadBytes(const std::string& bytes);

 private:
  std::map<std::string, std::string> merged_;
  std::map<std::string, std::string> names_;
  std::map<Key, std::string> user_;
  std::map<Key, std::string> voiceprint_;
};

}  // namespace sherpa_embed_asr

#endif  /* SHERPA_EMBED_ASR_SPEAKER_BOOK_HPP_ */
