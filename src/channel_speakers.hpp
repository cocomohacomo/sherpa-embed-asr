/**
 * @file channel_speakers.hpp
 * @brief The speakers of input_mode=separate (one microphone per speaker,
 *        docs/MULTICHANNEL_PLAN.md): their finals, the names the user gave
 *        and the speakers_json rows. Not thread-safe (Engine's WorkLock).
 *        Internal; not installed.
 */
#ifndef SHERPA_EMBED_ASR_CHANNEL_SPEAKERS_HPP_
#define SHERPA_EMBED_ASR_CHANNEL_SPEAKERS_HPP_

#include <map>
#include <string>
#include <utility>
#include <vector>

#include "sherpa_embed_asr/diarization.hpp" /* RelabelSegment */

namespace sherpa_embed_asr {

class ChannelSpeakerBook {
 public:
  bool Empty() const { return book_.empty(); }
  bool Has(const std::string& id) const { return book_.count(id) != 0; }
  void Clear() { book_.clear(); }
  /** A final of speaker @p id, session time. */
  void AddFinal(const std::string& id, double t0, double t1);
  /** Known speaker (spoken or listed as a channel): set its display name
   *  ("" clears) and return its finals as unchanged relabel rows. */
  std::vector<RelabelSegment> Rename(const std::string& id, const std::string& name);
  std::string Name(const std::string& id) const;
  /** [{id, name, seconds, pieces, first, last}] by speaking time (the
   *  fields of OnlineSpeakerClusterer::SpeakersJson). */
  std::string Json() const;

 private:
  struct Row {
    std::string name;
    double sec = 0.0, first = 1e300, last = -1e300;
    int pieces = 0;
    std::vector<std::pair<double, double>> spans;
  };
  std::map<std::string, Row> book_;
};

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_CHANNEL_SPEAKERS_HPP_ */
