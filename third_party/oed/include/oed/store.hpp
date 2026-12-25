/**
 * @file store.hpp
 * @brief Voiceprint store (mirror of python oed.profiles.ProfileStore, identification subset)
 *        with the OEDSTOR2 file format shared with python oed.store_io.
 */
#ifndef OED_STORE_HPP_
#define OED_STORE_HPP_

#include <cstdint>
#include <istream>
#include <ostream>
#include <string>
#include <vector>

namespace oed {

enum class SampleState : uint8_t { kActive = 0, kPending = 1, kExcluded = 2, kNegative = 3 };

struct Sample {
  std::string id, source, condition;
  float duration = 0.f;
  float weight = 1.f;
  SampleState state = SampleState::kActive;
  std::vector<float> emb;  /* L2-normalized */
};

struct Profile {
  std::string id, name, consent_ref;
  bool active = true;
  std::vector<Sample> samples;
};

class Store {
 public:
  Store() = default;
  Store(std::string model_key, std::string model_id) : model_key_(std::move(model_key)), model_id_(std::move(model_id)) {}

  bool Load(const std::string& path, std::string* err = nullptr);
  bool Save(const std::string& path, std::string* err = nullptr) const;
  /** The same OEDSTOR2 bytes in memory (sherpa-embed-asr: the encrypted store wraps them). */
  bool LoadBytes(const std::string& bytes, std::string* err = nullptr);
  std::string SaveBytes() const;

  const std::string& ModelKey() const { return model_key_; }
  const std::string& ModelId() const { return model_id_; }
  /** sherpa-embed-asr: marks the store with the speaker model in use (src/speaker_model_id.hpp). */
  void SetModelId(std::string id) { model_id_ = std::move(id); }
  const std::vector<Profile>& Profiles() const { return profiles_; }
  const Profile* Find(const std::string& id) const;
  uint64_t Revision() const { return rev_; }

  /** python ProfileStore.add_user_sample: creates the profile on first use. Returns the sample id. */
  std::string AddUserSample(const std::string& id, const std::vector<double>& emb, double duration,
                            const std::string& source, double weight, const std::string& condition,
                            const std::string& display_name, const std::string& consent_ref);
  /** python add_negative ("not this speaker"); never part of the centroid. */
  std::string AddNegative(const std::string& id, const std::vector<double>& emb, double duration,
                          const std::string& condition);
  /** python remove_sample; deletes the profile when it becomes empty. */
  void RemoveSample(const std::string& id, const std::string& sample_id);
  bool Delete(const std::string& id);
  bool SetActive(const std::string& id, bool active);
  bool Rename(const std::string& id, const std::string& name);

  /** Weighted centroid of active samples: l2(sum w*min(dur,6)*e) (python ProfileStore._centroid). */
  std::vector<double> Centroid(const Profile& p) const;
  std::vector<std::vector<double>> Negatives(const Profile& p) const;
  double ActiveSpeech(const Profile& p) const;  /* sum duration*weight of active samples */
  bool HasActive(const Profile& p) const;

 private:
  bool Read(std::istream& f, std::string* err);
  bool Write(std::ostream& f, std::string* err) const;
  Profile* FindMut(const std::string& id);
  std::string NewSampleId();
  std::string model_key_, model_id_;
  std::vector<Profile> profiles_;
  uint64_t rev_ = 0, next_sample_ = 0;
};

}  // namespace oed

#endif  // OED_STORE_HPP_
