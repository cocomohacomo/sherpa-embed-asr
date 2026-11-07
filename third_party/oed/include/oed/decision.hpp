/**
 * @file decision.hpp
 * @brief Calibration, posteriors and the abstain decision (python oed.scoring).
 */
#ifndef OED_DECISION_HPP_
#define OED_DECISION_HPP_

#include <string>
#include <vector>

namespace oed {

struct Policy {
  double accept = 0.95, unknown = 0.95, margin = 0.30, min_dur = 0.8, min_snr = 5.0, min_profile_quality = 0.3;
  /** python DecisionPolicy.preset: strict | balanced | lenient (unknown name -> strict). */
  static Policy Preset(const std::string& name);
};

struct Calibrator {
  double beta[4] = {12.0, 0.0, 0.0, -4.0};  /* python Calibrator.default_cosine */
  double Llr(double cosine, double dur) const;
};

struct Candidate {
  std::string speaker;   /* "unknown" = open-set hypothesis */
  double llr = 0.0;      /* not meaningful for "unknown" */
  double posterior = 0.0;
};

struct Decision {
  std::string status = "unidentifiable";  /* identified | unknown | unidentifiable */
  std::string speaker;
  double confidence = 0.0;
  double evidence_quality = 0.0;
  std::vector<std::string> reasons;
  std::vector<Candidate> candidates;
};

double EvidenceQuality(double dur, double snr);

/** python oed.scoring.posteriors + decide over ids / llr (quality: 1 usable, 0 weak). */
Decision Decide(const std::vector<std::string>& ids, const std::vector<double>& llr,
                const std::vector<double>& quality, double prior_unknown, double dur, double snr,
                const Policy& policy, bool overlap, size_t top_k);

}  // namespace oed

#endif  // OED_DECISION_HPP_
