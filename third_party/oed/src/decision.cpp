#include "oed/decision.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace oed {

Policy Policy::Preset(const std::string& name) {
  Policy p;
  if (name == "balanced") { p.accept = 0.80; p.unknown = 0.80; p.margin = 0.15; }
  else if (name == "lenient") { p.accept = 0.5; p.unknown = 0.5; p.margin = 0.0; p.min_dur = 0.5; p.min_snr = 0.0; }
  return p;  /* strict = defaults */
}

double Calibrator::Llr(double s, double dur) const {
  const double ld = std::log(std::max(dur, 1e-3));
  return beta[0] * s + beta[1] * s * ld + beta[2] * ld + beta[3];
}

double EvidenceQuality(double dur, double snr) {
  const double qd = 1.0 / (1.0 + std::exp(-3.0 * (std::log(std::max(dur, 1e-3)) - std::log(1.0))));
  const double qs = 1.0 / (1.0 + std::exp(-(snr - 8.0) / 3.0));
  return qd * qs;
}

Decision Decide(const std::vector<std::string>& ids, const std::vector<double>& llr,
                const std::vector<double>& quality, double prior_unknown, double dur, double snr,
                const Policy& policy, bool overlap, size_t top_k) {
  Decision d;
  const size_t n = ids.size();
  std::vector<double> post(n + 1);
  if (n == 0) {
    post[0] = 1.0;
  } else {
    std::vector<double> logit(n + 1);
    for (size_t i = 0; i < n; ++i) logit[i] = llr[i] + std::log((1.0 - prior_unknown) / double(n));
    logit[n] = std::log(prior_unknown);
    const double mx = *std::max_element(logit.begin(), logit.end());
    double z = 0.0;
    for (size_t i = 0; i <= n; ++i) { post[i] = std::exp(logit[i] - mx); z += post[i]; }
    for (double& p : post) p /= z;
  }
  std::vector<size_t> order(n);
  std::iota(order.begin(), order.end(), size_t(0));
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return post[a] > post[b]; });
  for (size_t j = 0; j < std::min(top_k, n); ++j) d.candidates.push_back({ids[order[j]], llr[order[j]], post[order[j]]});
  d.candidates.push_back({"unknown", 0.0, post[n]});

  if (dur < policy.min_dur) d.reasons.push_back("too_short");
  if (snr < policy.min_snr) d.reasons.push_back("low_snr");
  if (overlap) d.reasons.push_back("overlap_contaminated");
  const double p1 = n ? post[order[0]] : 0.0, p2 = n > 1 ? post[order[1]] : 0.0, pu = post[n];
  d.evidence_quality = EvidenceQuality(dur, snr);
  const bool hard = !d.reasons.empty();
  if (!hard && pu >= policy.unknown) { d.status = "unknown"; d.confidence = pu; return d; }
  if (!hard && n && p1 >= policy.accept && p1 - std::max(p2, pu) >= policy.margin) {
    if (!quality.empty() && quality[order[0]] < policy.min_profile_quality) {
      d.reasons.push_back("profile_weak");
    } else {
      d.status = "identified"; d.speaker = ids[order[0]]; d.confidence = p1; return d;
    }
  }
  if (!hard) {
    if (p1 - std::max(p2, pu) < policy.margin) d.reasons.push_back("ambiguous");
    if (std::max(p1, pu) < std::min(policy.accept, policy.unknown)) d.reasons.push_back("low_confidence");
    if (d.reasons.empty()) d.reasons.push_back("low_confidence");
  }
  d.status = "unidentifiable";
  d.confidence = std::max(p1, pu);
  return d;
}

}  // namespace oed
