/**
 * @file voiceprint.hpp
 * @brief Host glue around vendored oed identification / labeling.
 *
 * IdentifyingClusterer is OnlineSpeakerClusterer plus identify-before-cluster,
 * pin / promote / enrolled soft-cap exclusion, and live user labels.
 * Decision math lives in third_party/oed (not copied here).
 */
#ifndef SHERPA_EMBED_ASR_VOICEPRINT_HPP_
#define SHERPA_EMBED_ASR_VOICEPRINT_HPP_

#include "sherpa_embed_asr/diarization.hpp"

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace oed {
class Store;
}

namespace sherpa_embed_asr {

struct VoiceprintOptions {
  std::string backend = "host"; /* host | native | oed */
  std::string bundle;           /* OEDBNDL1 */
  std::string store;            /* OEDSTOR2 */
  std::string calibration;      /* {"beta":[4]} JSON; empty = default/bundle */
  std::string policy = "strict";
  bool pin_identified = true;
  bool link_unverified = true;
  float link_floor = 0.f;       /* link_unverified: only to an enrolled voice at least this close (cosine); 0 = any */
  bool create_store = true;
  bool identify_partner = true;
  float promote_min_sec = 4.f;
  float promote_every_sec = 5.f;
  /* Everyone in the meeting is enrolled: a piece the calibrated test does not
   * identify goes to the closest enrolled speaker (cosine to the adapting
   * centroid) when that is >= closed_floor and ahead of the second by
   * >= closed_margin; otherwise anonymous clustering as before. */
  bool closed_set = false;
  float closed_floor = 0.0f;
  float closed_margin = 0.05f;
  bool closed_center = true; /* compare after removing the mean of the enrolled centroids */
  /* The store on disk is encrypted (docs/VOICEPRINT_ENCRYPTION.md); false only
   * as an explicit opt-out. key_file: non-Windows master key (empty = <store>.key). */
  bool encrypt = true;
  std::string key_file;
};

struct VoiceprintSpeaker {
  std::string id;
  std::string name;
  float quality = 1.f;
  std::vector<float> centroid;
};

/** OEDBNDL1 contents without pulling identify.hpp into this TU. */
struct VoiceprintBundle {
  std::string model_id;
  double beta[4] = {12.0, 0.0, 0.0, -4.0};
  double prior_unknown = 0.25;
  double accept = 0.95;
  double unknown = 0.95;
  double margin = 0.30;
  double min_dur = 0.8;
  double min_snr = 5.0;
  double min_profile_quality = 0.3;
  std::vector<VoiceprintSpeaker> speakers;
};

bool LoadVoiceprintBundle(const std::string& path, VoiceprintBundle* out,
                          std::string* err);

/** native and oed (compat alias) turn identification on. */
bool VoiceprintBackendOn(const std::string& backend);

class IdentifyingClusterer : public OnlineSpeakerClusterer {
 public:
  IdentifyingClusterer(DiarizationOptions dia, VoiceprintOptions vp,
                       std::string* warn);
  ~IdentifyingClusterer() override;

  void Reset() override;
  int32_t SpeakerCount() const override;
  std::vector<RelabelSegment> Relabel(int32_t num_speakers = 0,
                                      bool live = false) override;
  bool MaybeLiveRelabel(double t_now,
                        std::vector<RelabelSegment>* out) override;
  SpeakerIdentity SpeakerInfo(double t0, double t1,
                              const std::string& spk) const override;
  bool VoiceprintEnabled() const override { return true; }
  std::vector<RelabelSegment> LabelSpeaker(double t0, double t1,
                                           const std::string& speaker_id,
                                           const std::string& display_name,
                                           std::string* err) override;
  std::vector<RelabelSegment> RejectSpeaker(double t0, double t1,
                                            const std::string& speaker_id,
                                            std::string* err) override;
  std::vector<RelabelSegment> UnlabelSpeaker(double t0, double t1,
                                             std::string* err) override;
  std::string SuggestJson(int32_t k) const override;
  bool SaveVoiceprint(const std::string& path, std::string* err) override;
  std::string ExportVoiceprintBytes(std::string* err) const override;
  bool ImportVoiceprintBytes(const std::string& bytes, std::string* err) override;
  bool ProbeVoiceprintBytes(const std::string& bytes, std::string* err) const override;
  bool DeleteVoiceprint(const std::string& speaker_id, std::string* err) override;
  std::string ProfilesJson() const override;
  int32_t EnrollSpeaker(const float* samples, int32_t n,
                        const std::string& speaker_id,
                        const std::string& display_name,
                        std::string* err) override;
  bool ReloadVoiceprint(std::string* err) override;

 protected:
  std::string AssignEmbedding(const std::vector<float>& emb, double t0,
                              double t1, bool allow_sticky) override;
  std::string Partner(const std::vector<float>& emb,
                      const std::string& primary) const override;
  void EnforceSoftCap() override;
  /* voiceprints of another speaker model are not compared (docs/VOICEPRINT_DB.md §7) */
  void OnModelsLoaded(std::string* warning) override;
  std::string SaveExtra() const override;
  bool LoadExtra(const std::string& extra, bool apply, std::string* err) override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  VoiceprintOptions vp_;
  std::map<std::string, int32_t> enrolled_uses_;
  std::vector<std::tuple<double, double, std::string, SpeakerIdentity>> infos_;
  double last_promote_ = -1e9;

  void SeedEnrolled();
  std::set<std::string> EnrolledIds() const;
  /* drop the seeded (unused) prototypes of these speakers */
  void ForgetSeeded(const std::set<std::string>& ids);
  /* read the store file again when another holder changed it (and nothing
   * of this session is pending); true when it was read */
  bool SyncStore();
  /* a change written to the store file under its lock (VoiceprintDb::Commit) */
  bool CommitShared(const std::function<bool(oed::Store&, std::string*)>& change, std::string* err,
                    bool keep_unsaved = false, bool* ran = nullptr);
  /* a label / reject / unlabel: with a file, re-read, applied and written
   * inside the store's lock (another holder's change in between is the base,
   * not written over); a failed write stays pending as before */
  bool ApplyLabelOp(const std::function<void()>& op, std::string* err);
  /* write the store after a label / reject / unlabel (when there is a file) */
  void PersistLabels();
  void Remember(double t0, double t1, const std::string& spk,
                SpeakerIdentity info);
  std::vector<RelabelSegment> Pin(std::vector<RelabelSegment> segs) const;
  std::vector<RelabelSegment> Promote(double t_now);
  std::vector<RelabelSegment> ToRows();
  int FindSegment(double t0, double t1, std::string* err) const;
};

}  // namespace sherpa_embed_asr

#endif  /* SHERPA_EMBED_ASR_VOICEPRINT_HPP_ */
