/**
 * @file settings_apply.hpp
 * @brief Applying a settings pack's components all or nothing.
 *
 * The components an import changes are reached through SettingsTarget (the
 * engine in the library, a fake in the unit tests), so the rollback can be
 * tested by failing any step.
 */
#ifndef SHERPA_EMBED_ASR_SETTINGS_APPLY_HPP_
#define SHERPA_EMBED_ASR_SETTINGS_APPLY_HPP_

#include <cstdint>
#include <string>
#include <vector>

#include "archive.hpp"

namespace sherpa_embed_asr {

class SettingsTarget {
 public:
  virtual ~SettingsTarget() = default;
  /* checks (no change) */
  virtual bool ProbeDictionary(const std::string& json, std::string* err) const = 0;
  virtual bool TextStagesOn() const = 0;
  virtual bool ProbeVoiceprints(const std::string& bytes, std::string* err) const = 0;
  /* the current state (what a failed import puts back) */
  virtual std::string Dictionary() const = 0;
  virtual std::string Hotwords() const = 0;
  virtual std::string Homophone() const = 0;
  virtual std::string Speakers() const = 0;
  /* the store's bytes (an empty store's when nothing is enrolled); false
   * when it cannot be read, so it could not be put back */
  virtual bool Voiceprints(std::string* bytes, std::string* err) const = 0;
  /* changes */
  virtual bool SetDictionary(const std::string& json, std::string* err) = 0;
  virtual bool SetHotwords(const std::string& text, std::string* err) = 0;
  virtual bool SetHomophone(const std::string& tsv, std::string* err) = 0;
  virtual bool SetSpeakers(const std::string& json, std::string* warn) = 0;
  virtual bool SetVoiceprints(const std::string& bytes, std::string* err) = 0;
  virtual bool SetOptions(const std::string& json, std::string* warn) = 0;
};

/* apply == false: only checks. apply == true: changes the target; on any
 * failure every component already changed is put back (a component that
 * could not be put back is named in *err). */
bool ApplySettingsTo(SettingsTarget* target, const std::vector<ArchiveEntry>& entries, int32_t flags, bool apply,
                     std::string* warn, std::string* err);

/* a voiceprint call's failure: off in this engine (UNSUPPORTED), or the bytes */
int32_t VoiceprintCode(const std::string& why);

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_SETTINGS_APPLY_HPP_ */
