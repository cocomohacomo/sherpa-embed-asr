/**
 * @file voiceprint.cpp
 * @brief IdentifyingClusterer: oed LabelingSession glued onto the host
 *        clusterer (python IdentifyingSpeakerClusterer).
 */
#include "sherpa_embed_asr/voiceprint.hpp"
#include "text_format.hpp"

#include "oed/labeling.hpp"
#include "oed/store.hpp"
#include "byte_io.hpp"
#include "secure_store.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <map>
#include <set>
#include <sstream>
#include <tuple>

namespace sherpa_embed_asr {
namespace {

std::string Env(const char* key) {
  const char* v = std::getenv(key);
  return (v && *v) ? std::string(v) : std::string();
}

std::pair<int64_t, int64_t> Key(double t0, double t1) {
  return {std::llround(t0 * 1000.0), std::llround(t1 * 1000.0)};
}

bool AnyNonZero(const std::vector<float>& v) {
  for (float x : v)
    if (x != 0.f) return true;
  return false;
}

std::string JsonNum(double x) { return FormatGeneral(x, 6); } /* NaN -> null */

bool LoadBetaJson(const std::string& path, double beta[4], std::string* err) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    if (err) *err = "calibration not found: " + path;
    return false;
  }
  std::string t((std::istreambuf_iterator<char>(in)),
                std::istreambuf_iterator<char>());
  const auto p = t.find("\"beta\"");
  if (p == std::string::npos) {
    if (err) *err = "calibration has no beta";
    return false;
  }
  const char* s = std::strchr(t.c_str() + p, '[');
  double a = 0, b = 0, c = 0, d = 0;
  if (!s || std::sscanf(s, "[%lf ,%lf ,%lf ,%lf", &a, &b, &c, &d) != 4) {
    if (err) *err = "calibration beta is not 4 numbers";
    return false;
  }
  beta[0] = a;
  beta[1] = b;
  beta[2] = c;
  beta[3] = d;
  return true;
}

std::vector<float> ToFloat(const std::vector<double>& v) {
  std::vector<float> out;
  out.reserve(v.size());
  for (double x : v) out.push_back(static_cast<float>(x));
  return out;
}

std::vector<double> ToDouble(const std::vector<float>& v) {
  return std::vector<double>(v.begin(), v.end());
}

}  // namespace

struct IdentifyingClusterer::Impl {
  oed::Store store;
  oed::LabelingConfig cfg;
  std::unique_ptr<oed::LabelingSession> session;
  /* the store file exists but could not be opened (another user / key,
   * altered): never overwrite it with what this session has */
  bool store_locked = false;
  std::string store_error;
};

namespace {
SecureStoreOptions SecureOpts(const VoiceprintOptions& vp) {
  SecureStoreOptions o;
  o.encrypt = vp.encrypt;
  o.key_file = vp.key_file;
  return o;
}
}  // namespace

IdentifyingClusterer::IdentifyingClusterer(DiarizationOptions dia,
                                           VoiceprintOptions vp,
                                           std::string* warn)
    : OnlineSpeakerClusterer(std::move(dia)),
      impl_(std::make_unique<Impl>()),
      vp_(std::move(vp)) {
  impl_->store = oed::Store("campplus", "campplus");
  if (vp_.store.empty()) vp_.store = Env("OED_PROFILES");
  if (vp_.calibration.empty()) vp_.calibration = Env("OED_CALIBRATION");
  impl_->cfg.policy = vp_.policy.empty() ? "strict" : vp_.policy;
  impl_->cfg.cluster = false;
  impl_->cfg.session_id = "session";

  if (!vp_.bundle.empty()) {
    VoiceprintBundle b;
    std::string err;
    if (LoadVoiceprintBundle(vp_.bundle, &b, &err)) {
      for (int i = 0; i < 4; ++i) impl_->cfg.calibrator.beta[i] = b.beta[i];
      impl_->cfg.prior_unknown = b.prior_unknown;
      if (!b.model_id.empty())
        impl_->store = oed::Store("campplus", b.model_id);
      for (const auto& s : b.speakers) {
        /* Bundle quality is either speech seconds or a 0–1 score. */
        const double dur = s.quality >= 0.5f
                               ? static_cast<double>(s.quality)
                               : (s.quality >= 0.3f ? 6.0 : 0.5);
        impl_->store.AddUserSample(s.id, ToDouble(s.centroid), dur, "bundle",
                                   1.0, "enroll", s.name, "");
      }
    } else if (warn) {
      *warn += "voiceprint_bundle: " + err + "; ";
    }
  }

  if (!vp_.store.empty()) {
    std::string err;
    oed::Store loaded;
    switch (LoadSecureStore(vp_.store, SecureOpts(vp_), &loaded, &err)) {
      case StoreLoad::kMissing:
        break;
      case StoreLoad::kLoaded:
        impl_->store = std::move(loaded);
        break;
      case StoreLoad::kLoadedPlain: /* an older unencrypted store: encrypt it in place */
        impl_->store = std::move(loaded);
        if (vp_.encrypt) {
          std::string serr;
          if (!SaveSecureStore(vp_.store, SecureOpts(vp_), impl_->store, &serr) && warn)
            *warn += "voiceprint_store: could not encrypt the existing store: " + serr + "; ";
          else if (warn)
            *warn += "voiceprint_store: encrypted the existing unencrypted store; ";
        }
        break;
      case StoreLoad::kFailed:
        impl_->store_locked = true;
        impl_->store_error = err;
        if (warn) *warn += "voiceprint_store: " + err + " (left as it is; not overwritten); ";
        break;
    }
  }

  if (!vp_.calibration.empty()) {
    std::string err;
    if (!LoadBetaJson(vp_.calibration, impl_->cfg.calibrator.beta, &err) &&
        warn) {
      *warn += "voiceprint_calibration: " + err + "; ";
    }
  }

  impl_->session =
      std::make_unique<oed::LabelingSession>(&impl_->store, impl_->cfg);
  SeedEnrolled();
}

IdentifyingClusterer::~IdentifyingClusterer() = default;

void IdentifyingClusterer::Reset() {
  OnlineSpeakerClusterer::Reset();
  enrolled_uses_.clear();
  infos_.clear();
  last_promote_ = -1e9;
  if (impl_) {
    impl_->session =
        std::make_unique<oed::LabelingSession>(&impl_->store, impl_->cfg);
  }
  SeedEnrolled();
}

int32_t IdentifyingClusterer::SpeakerCount() const {
  const auto enrolled = EnrolledIds();
  int32_t n = 0;
  for (const auto& p : prototypes_)
    if (!enrolled.count(p.spk_id)) ++n;
  return n + static_cast<int32_t>(enrolled_uses_.size());
}

std::set<std::string> IdentifyingClusterer::EnrolledIds() const {
  std::set<std::string> ids;
  if (!impl_) return ids;
  for (const auto& p : impl_->store.Profiles()) ids.insert(p.id);
  return ids;
}

void IdentifyingClusterer::SeedEnrolled() {
  if (!impl_ || !vp_.link_unverified) return;
  const std::set<std::string> enrolled = EnrolledIds();
  prototypes_.erase(
      std::remove_if(prototypes_.begin(), prototypes_.end(),
                     [&](const Prototype& p) {
                       return enrolled.count(p.spk_id) &&
                              !enrolled_uses_.count(p.spk_id);
                     }),
      prototypes_.end());
  std::set<std::string> have;
  for (const auto& p : prototypes_) have.insert(p.spk_id);
  for (const auto& prof : impl_->store.Profiles()) {
    if (!prof.active || !impl_->store.HasActive(prof) || have.count(prof.id))
      continue;
    const std::vector<double> c = impl_->store.Centroid(prof);
    if (c.empty()) continue;
    Prototype p;
    p.spk_id = prof.id;
    p.centroid = ToFloat(c);
    L2Normalize(&p.centroid);
    p.weight = static_cast<float>(
        std::min(impl_->store.ActiveSpeech(prof),
                 static_cast<double>(std::max(1, opt_.speaker_memory))));
    p.last_end = -1e9;
    p.touch = 0;
    p.uses = 0;
    p.retractable = false;
    if (!dim_ && AnyNonZero(p.centroid)) dim_ = p.centroid.size();
    prototypes_.push_back(std::move(p));
  }
}

void IdentifyingClusterer::Remember(double t0, double t1,
                                    const std::string& spk,
                                    SpeakerIdentity info) {
  infos_.emplace_back(t0, t1, spk, std::move(info));
}

SpeakerIdentity IdentifyingClusterer::SpeakerInfo(
    double t0, double t1, const std::string& spk) const {
  const SpeakerIdentity* best = nullptr;
  double key = -1.0;
  for (auto it = infos_.rbegin(); it != infos_.rend(); ++it) {
    const double a = std::get<0>(*it), b = std::get<1>(*it);
    if (!spk.empty() && std::get<2>(*it) != spk) continue;
    const double o = std::min(b, t1) - std::max(a, t0);
    if (o <= 0.0) continue;
    const double k = o / std::max({b - a, t1 - t0, 1e-6});
    if (best == nullptr || k > key + 1e-9) {
      best = &std::get<3>(*it);
      key = k;
    }
  }
  return best ? *best : SpeakerIdentity{};
}

std::string IdentifyingClusterer::AssignEmbedding(const std::vector<float>& in,
                                                  double t0, double t1,
                                                  bool allow_sticky) {
  oed::Decision d;
  bool have = false;
  std::string assignment = "cluster";
  try {
    if (impl_ && impl_->session && !in.empty()) {
      const int sid = impl_->session->Observe(in, t0, t1);
      const oed::Segment& seg = impl_->session->Get(sid);
      d = seg.decision;
      assignment = seg.assignment;
      have = true;
    }
  } catch (const std::exception& exc) {
    (void)exc; /* fail-open to anonymous clustering */
  }
  if (have && d.status == "identified") {
    enrolled_uses_[d.speaker] += 1;
    const int idx = IndexOf(d.speaker);
    std::vector<float> emb = in;
    L2Normalize(&emb);
    const double dur = std::max(0.0, t1 - t0);
    if (idx >= 0) UpdateProto(idx, emb, t1, dur);
    else {
      last_spk_ = d.speaker;
      last_end_ = t1;
      ++touch_;
    }
    book_.Pin(Key(t0, t1), d.speaker, SpeakerBook::Source::kVoiceprint);
    SpeakerIdentity info;
    info.status = d.status;
    info.assignment = assignment.empty() ? "voiceprint" : assignment;
    info.confidence = d.confidence;
    if (const oed::Profile* p = impl_->store.Find(d.speaker))
      info.name = p->name;
    {
      std::string js = "[";
      for (size_t i = 0; i < d.candidates.size(); ++i) {
        const auto& c = d.candidates[i];
        if (i) js += ",";
        js += "{\"speaker\":\"" + JsonEscape(c.speaker) + "\",\"llr\":" +
              JsonNum(c.llr) + ",\"posterior\":" + JsonNum(c.posterior);
        if (const oed::Profile* p = impl_->store.Find(c.speaker))
          js += ",\"name\":\"" + JsonEscape(p->name) + "\"";
        js += "}";
      }
      js += "]";
      info.candidates_json = std::move(js);
    }
    Remember(t0, t1, d.speaker, info);
    return d.speaker;
  }
  const std::set<std::string> enrolled = EnrolledIds();
  if (vp_.closed_set && !enrolled.empty() && !in.empty()) {
    std::vector<float> emb = in;
    L2Normalize(&emb);
    /* the enrolled centroids' mean: what all voices share (language, room,
     * microphone); removing it widens the gap between similar voices
     * (docs/DIAR_SAME_GENDER.md), as the end-of-meeting relabel does */
    std::vector<std::vector<float>> cents;
    std::vector<size_t> where;
    std::vector<float> mean(emb.size(), 0.0f);
    for (size_t i = 0; i < prototypes_.size(); ++i) {
      if (!enrolled.count(prototypes_[i].spk_id) || prototypes_[i].centroid.size() != emb.size()) continue;
      std::vector<float> c = prototypes_[i].centroid;
      L2Normalize(&c);
      for (size_t k = 0; k < c.size(); ++k) mean[k] += c[k];
      cents.push_back(std::move(c));
      where.push_back(i);
    }
    const bool center = vp_.closed_center && cents.size() >= 2;
    std::vector<float> q = emb;
    if (center) {
      for (float& m : mean) m /= static_cast<float>(cents.size());
      for (size_t k = 0; k < q.size(); ++k) q[k] -= mean[k];
      L2Normalize(&q);
    }
    int best = -1;
    double c1 = -2.0, c2 = -2.0;
    for (size_t j = 0; j < cents.size(); ++j) {
      std::vector<float>& c = cents[j];
      if (center) {
        for (size_t k = 0; k < c.size(); ++k) c[k] -= mean[k];
        L2Normalize(&c);
      }
      const size_t i = where[j];
      const double s = Dot(q, c);
      if (s > c1) {
        c2 = c1;
        c1 = s;
        best = static_cast<int>(i);
      } else if (s > c2) {
        c2 = s;
      }
    }
    if (best >= 0 && c1 >= vp_.closed_floor && c1 - c2 >= vp_.closed_margin) {
      const std::string id = prototypes_[best].spk_id;
      enrolled_uses_[id] += 1;
      UpdateProto(best, emb, t1, std::max(0.0, t1 - t0));
      if (vp_.pin_identified) book_.Pin(Key(t0, t1), id, SpeakerBook::Source::kVoiceprint);
      SpeakerIdentity info;
      info.status = "closed_set";
      info.assignment = "voiceprint";
      info.confidence = c1;
      if (const oed::Profile* p = impl_->store.Find(id)) info.name = p->name;
      Remember(t0, t1, id, info);
      return id;
    }
  }
  std::string spk;
  if (vp_.link_unverified) {
    spk = OnlineSpeakerClusterer::AssignEmbedding(in, t0, t1, allow_sticky);
    if (enrolled.count(spk)) {
      enrolled_uses_[spk] += 1;
      if (have && d.status == "unknown") {
        d.status = "unidentifiable";
        d.reasons = {"cluster_conflict"};
      }
    }
  } else {
    std::vector<Prototype> keep;
    std::vector<Prototype> rest;
    for (auto& p : prototypes_) {
      if (enrolled.count(p.spk_id)) keep.push_back(std::move(p));
      else rest.push_back(std::move(p));
    }
    prototypes_ = std::move(rest);
    const std::string last = last_spk_;
    if (enrolled.count(last_spk_)) last_spk_.clear();
    spk = OnlineSpeakerClusterer::AssignEmbedding(in, t0, t1, allow_sticky);
    prototypes_.insert(prototypes_.begin(), keep.begin(), keep.end());
    if (last_spk_.empty()) last_spk_ = last;
  }
  SpeakerIdentity info;
  if (have) {
    info.status = d.status;
    info.assignment = "cluster";
    info.confidence = d.confidence;
    std::string js = "[";
    for (size_t i = 0; i < d.candidates.size(); ++i) {
      const auto& c = d.candidates[i];
      if (i) js += ",";
      js += "{\"speaker\":\"" + JsonEscape(c.speaker) + "\",\"llr\":" + JsonNum(c.llr) +
            ",\"posterior\":" + JsonNum(c.posterior) + "}";
    }
    js += "]";
    info.candidates_json = std::move(js);
  }
  Remember(t0, t1, spk, info);
  return spk;
}

std::string IdentifyingClusterer::Partner(const std::vector<float>& emb,
                                          const std::string& primary) const {
  if (vp_.identify_partner && impl_ && impl_->session && !emb.empty()) {
    try {
      const oed::Decision d = impl_->session->Peek(emb, 1.0);
      if (d.status == "identified" && d.speaker != primary) return d.speaker;
    } catch (...) {
    }
  }
  return OnlineSpeakerClusterer::Partner(emb, primary);
}

void IdentifyingClusterer::EnforceSoftCap() {
  const std::set<std::string> enrolled = EnrolledIds();
  if (enrolled.empty()) {
    OnlineSpeakerClusterer::EnforceSoftCap();
    return;
  }
  std::vector<Prototype> keep;
  std::vector<Prototype> rest;
  for (auto& p : prototypes_) {
    if (enrolled.count(p.spk_id)) keep.push_back(std::move(p));
    else rest.push_back(std::move(p));
  }
  prototypes_ = std::move(rest);
  OnlineSpeakerClusterer::EnforceSoftCap();
  prototypes_.insert(prototypes_.begin(), keep.begin(), keep.end());
}

std::vector<RelabelSegment> IdentifyingClusterer::Pin(
    std::vector<RelabelSegment> segs) const {
  if (vp_.pin_identified) book_.ApplyVoiceprint(&segs);
  return segs;
}

std::vector<RelabelSegment> IdentifyingClusterer::Promote(double t_now) {
  (void)t_now;
  std::vector<RelabelSegment> out;
  if (!impl_ || !impl_->session) return out;
  std::vector<Prototype> left;
  for (auto& p : prototypes_) {
    if (p.spk_id.size() < 4 || p.spk_id.compare(0, 4, "spk_") != 0 ||
        p.weight < vp_.promote_min_sec || !AnyNonZero(p.centroid)) {
      left.push_back(std::move(p));
      continue;
    }
    oed::Decision d;
    try {
      d = impl_->session->Peek(p.centroid, std::min(static_cast<double>(p.weight),
                                                    10.0));
    } catch (...) {
      left.push_back(std::move(p));
      continue;
    }
    if (d.status != "identified") {
      left.push_back(std::move(p));
      continue;
    }
    const std::string target = d.speaker;
    const std::string from_id = p.spk_id;
    enrolled_uses_[target] += p.uses;
    if (last_spk_ == from_id) last_spk_ = target;
    SpeakerIdentity info;
    info.status = "identified";
    info.assignment = "promotion";
    info.confidence = d.confidence;
    if (const oed::Profile* pr = impl_->store.Find(target)) info.name = pr->name;
    for (auto& h : history_) {
      if (h.current != from_id && h.spk != from_id) continue;
      if (book_.Pinned(Key(h.t0, h.t1), SpeakerBook::Source::kUser)) continue; /* the user's call stands */
      const std::string emitted = h.spk;
      h.current = target;
      book_.Pin(Key(h.t0, h.t1), target, SpeakerBook::Source::kVoiceprint);
      Remember(h.t0, h.t1, target, info);
      out.push_back({h.t0, h.t1, emitted, target});
    }
  }
  prototypes_ = std::move(left);
  return out;
}

std::vector<RelabelSegment> IdentifyingClusterer::Relabel(int32_t num_speakers,
                                                          bool live) {
  std::vector<RelabelSegment> segs =
      Pin(OnlineSpeakerClusterer::Relabel(num_speakers, live));
  if (!live) {
    const auto promo = Promote(1e300);
    std::map<std::pair<int64_t, int64_t>, std::string> ch;
    for (const auto& r : promo) ch[Key(r.t0, r.t1)] = r.to;
    for (auto& s : segs) {
      const auto it = ch.find(Key(s.t0, s.t1));
      if (it != ch.end()) s.to = it->second;
    }
  }
  ApplyUserEdits(&segs); /* the user's corrections win over voiceprint pins */
  return segs;
}

bool IdentifyingClusterer::MaybeLiveRelabel(double t_now,
                                            std::vector<RelabelSegment>* out) {
  const bool did = OnlineSpeakerClusterer::MaybeLiveRelabel(t_now, out);
  if (t_now - last_promote_ < vp_.promote_every_sec && did) return true;
  if (t_now - last_promote_ < vp_.promote_every_sec) return did;
  last_promote_ = t_now;
  const auto promo = Promote(t_now);
  if (promo.empty()) return did;
  if (!did || !out) {
    if (out) *out = promo;
    ApplyRelabel(promo);
    return true;
  }
  std::map<std::pair<int64_t, int64_t>, std::string> ch;
  for (const auto& r : promo) ch[Key(r.t0, r.t1)] = r.to;
  for (auto& s : *out) {
    const auto it = ch.find(Key(s.t0, s.t1));
    if (it != ch.end()) s.to = it->second;
  }
  ApplyUserEdits(out);
  ApplyRelabel(*out);
  return true;
}

int IdentifyingClusterer::FindSegment(double t0, double t1,
                                      std::string* err) const {
  if (!impl_ || !impl_->session) {
    if (err) *err = "no voiceprint store attached";
    return -1;
  }
  int best = -1;
  double ov = 0.0;
  for (const auto& s : impl_->session->Segments()) {
    const double o = std::min(s.t1, t1) - std::max(s.t0, t0);
    if (o > ov) {
      best = s.seg_id;
      ov = o;
    }
  }
  if (best < 0) {
    if (err) *err = "no labeled piece overlaps the requested span";
    return -1;
  }
  return best;
}

std::vector<RelabelSegment> IdentifyingClusterer::ToRows() {
  std::vector<RelabelSegment> rows;
  if (!impl_ || !impl_->session) return rows;
  const auto revs = impl_->session->DrainRevisions();
  const std::set<std::string> enrolled = EnrolledIds();
  for (const auto& r : revs) {
    const oed::Segment& seg = impl_->session->Get(r.seg_id);
    HistoryItem* hist = nullptr;
    for (auto& h : history_) {
      if (Key(h.t0, h.t1) == Key(seg.t0, seg.t1)) {
        hist = &h;
        break;
      }
    }
    const std::string cur = hist ? hist->current : std::string();
    const std::string emitted = hist ? hist->spk : std::string();
    std::string neu;
    if (seg.decision.status == "identified") {
      neu = seg.decision.speaker;
      book_.Pin(Key(seg.t0, seg.t1), neu, SpeakerBook::Source::kVoiceprint);
      enrolled_uses_[neu] += 1;
    } else if (enrolled.count(cur)) {
      book_.Unpin(Key(seg.t0, seg.t1), SpeakerBook::Source::kVoiceprint);
      neu = NewSpeaker(ToFloat(seg.emb), seg.t1, seg.Dur());
    } else {
      neu = cur;
    }
    /* the user's correction wins over a voiceprint re-decision (SpeakerBook order) */
    if (const std::string* u = book_.Pinned(Key(seg.t0, seg.t1), SpeakerBook::Source::kUser)) neu = Resolve(*u);
    if (hist) hist->current = neu;
    SpeakerIdentity info;
    info.status = seg.decision.status;
    info.assignment = seg.assignment;
    info.confidence = seg.decision.confidence;
    std::string js = "[";
    for (size_t i = 0; i < seg.decision.candidates.size(); ++i) {
      const auto& c = seg.decision.candidates[i];
      if (i) js += ",";
      js += "{\"speaker\":\"" + JsonEscape(c.speaker) + "\",\"llr\":" + JsonNum(c.llr) +
            ",\"posterior\":" + JsonNum(c.posterior) + "}";
    }
    js += "]";
    info.candidates_json = std::move(js);
    if (seg.decision.status == "identified") {
      if (const oed::Profile* p = impl_->store.Find(neu)) info.name = p->name;
    }
    Remember(seg.t0, seg.t1, neu, info);
    if (hist && neu != emitted)
      rows.push_back({seg.t0, seg.t1, emitted, neu});
  }
  SeedEnrolled();
  return rows;
}

std::vector<RelabelSegment> IdentifyingClusterer::LabelSpeaker(
    double t0, double t1, const std::string& speaker_id,
    const std::string& display_name, std::string* err) {
  const int sid = FindSegment(t0, t1, err);
  if (sid < 0) return {};
  try {
    impl_->session->Label(sid, speaker_id, display_name, "");
  } catch (const std::exception& exc) {
    if (err) *err = exc.what();
    return {};
  }
  return ToRows();
}

std::vector<RelabelSegment> IdentifyingClusterer::RejectSpeaker(
    double t0, double t1, const std::string& speaker_id, std::string* err) {
  const int sid = FindSegment(t0, t1, err);
  if (sid < 0) return {};
  try {
    impl_->session->Reject(sid, speaker_id);
  } catch (const std::exception& exc) {
    if (err) *err = exc.what();
    return {};
  }
  return ToRows();
}

std::vector<RelabelSegment> IdentifyingClusterer::UnlabelSpeaker(
    double t0, double t1, std::string* err) {
  const int sid = FindSegment(t0, t1, err);
  if (sid < 0) return {};
  try {
    impl_->session->Unlabel(sid);
  } catch (const std::exception& exc) {
    if (err) *err = exc.what();
    return {};
  }
  return ToRows();
}

std::string IdentifyingClusterer::SuggestJson(int32_t k) const {
  if (!impl_ || !impl_->session) return "[]";
  const size_t n = k > 0 ? static_cast<size_t>(k) : 3;
  const auto sug = impl_->session->Suggest(n);
  std::string js = "[";
  for (size_t i = 0; i < sug.size(); ++i) {
    const auto& g = sug[i];
    const oed::Segment& seg = impl_->session->Get(g.seg_id);
    std::string spk;
    for (const auto& h : history_) {
      if (Key(h.t0, h.t1) == Key(seg.t0, seg.t1)) {
        spk = h.current;
        break;
      }
    }
    if (i) js += ",";
    js += "{\"t0\":" + JsonNum(seg.t0) + ",\"t1\":" + JsonNum(seg.t1) +
          ",\"speaker\":" +
          (spk.empty() ? std::string("null")
                       : ("\"" + JsonEscape(spk) + "\"")) +
          ",\"why\":\"" + JsonEscape(g.why) + "\",\"score\":" + JsonNum(g.score) + "}";
  }
  js += "]";
  return js;
}

bool IdentifyingClusterer::SaveVoiceprint(const std::string& path,
                                          std::string* err) {
  if (!impl_) {
    if (err) *err = "no voiceprint store";
    return false;
  }
  const std::string dest = path.empty() ? vp_.store : path;
  if (dest.empty()) {
    if (err) *err = "no voiceprint store path";
    return false;
  }
  if (impl_->store_locked && dest == vp_.store) {
    if (err) *err = "the voiceprint store could not be opened (" + impl_->store_error + "); not overwriting it";
    return false;
  }
  return SaveSecureStore(dest, SecureOpts(vp_), impl_->store, err);
}

std::string IdentifyingClusterer::ExportVoiceprintBytes(std::string* err) const {
  if (!impl_) {
    if (err) *err = "no voiceprint store";
    return {};
  }
  if (impl_->store_locked) {
    /* the store on disk could not be opened: what is in memory is not it.
     * Exporting that (empty) list would erase the voiceprints wherever the
     * pack is imported. */
    if (err) *err = "the voiceprint store could not be opened (" + impl_->store_error + "); not exported";
    return {};
  }
  if (impl_->store.Profiles().empty()) return {}; /* nothing enrolled: no entry */
  return impl_->store.SaveBytes();
}

bool IdentifyingClusterer::ProbeVoiceprintBytes(const std::string& bytes, std::string* err) const {
  oed::Store loaded;
  return loaded.LoadBytes(bytes, err);
}

bool IdentifyingClusterer::ImportVoiceprintBytes(const std::string& bytes, std::string* err) {
  if (!impl_) {
    if (err) *err = "no voiceprint store";
    return false;
  }
  if (impl_->store_locked && !vp_.store.empty()) {
    /* the same rule as SaveVoiceprint: a store this engine cannot open (another
     * user's or PC's, or altered) is never overwritten */
    if (err) *err = "the voiceprint store could not be opened (" + impl_->store_error + "); not overwriting it";
    return false;
  }
  oed::Store loaded;
  if (!loaded.LoadBytes(bytes, err)) return false;
  auto ids_of = [](const oed::Store& store) {
    std::set<std::string> ids;
    for (const auto& profile : store.Profiles()) ids.insert(profile.id);
    return ids;
  };
  /* Drop prototypes that belonged to a store we are leaving, unless this
   * session already used them (those pieces keep their name). */
  auto drop = [&](const std::set<std::string>& ids) {
    prototypes_.erase(std::remove_if(prototypes_.begin(), prototypes_.end(),
                                     [&](const Prototype& p) {
                                       return ids.count(p.spk_id) && !enrolled_uses_.count(p.spk_id);
                                     }),
                      prototypes_.end());
  };
  const std::set<std::string> old_ids = ids_of(impl_->store);
  const std::set<std::string> new_ids = ids_of(loaded);
  const bool was_locked = impl_->store_locked;
  oed::Store previous = std::move(impl_->store);
  impl_->store = std::move(loaded);
  impl_->store_locked = false;
  std::set<std::string> gone;
  std::set_difference(old_ids.begin(), old_ids.end(), new_ids.begin(), new_ids.end(),
                      std::inserter(gone, gone.end()));
  drop(gone);
  SeedEnrolled();
  if (vp_.store.empty() || SaveSecureStore(vp_.store, SecureOpts(vp_), impl_->store, err)) return true;
  impl_->store = std::move(previous);
  impl_->store_locked = was_locked;
  std::set<std::string> added;
  std::set_difference(new_ids.begin(), new_ids.end(), old_ids.begin(), old_ids.end(),
                      std::inserter(added, added.end()));
  drop(added);
  SeedEnrolled();
  return false;
}

bool IdentifyingClusterer::DeleteVoiceprint(const std::string& speaker_id, std::string* err) {
  if (!impl_) {
    if (err) *err = "no voiceprint store";
    return false;
  }
  if (!impl_->store.Delete(speaker_id)) {
    if (err) *err = "no enrolled speaker " + speaker_id;
    return false;
  }
  /* the seeded prototype carried its centroid: drop it unless this session
   * already used the speaker (those pieces keep their name) */
  prototypes_.erase(std::remove_if(prototypes_.begin(), prototypes_.end(),
                                   [&](const Prototype& p) {
                                     return p.spk_id == speaker_id && !enrolled_uses_.count(speaker_id);
                                   }),
                    prototypes_.end());
  if (vp_.store.empty()) return true; /* nothing on disk */
  return SaveVoiceprint("", err);     /* erase it from the file now */
}

int32_t IdentifyingClusterer::EnrollSpeaker(const float* samples, int32_t n,
                                            const std::string& speaker_id,
                                            const std::string& display_name,
                                            std::string* err) {
  if (!impl_ || samples == nullptr || n <= 0 || speaker_id.empty()) {
    if (err) *err = "enroll requires pcm and speaker_id";
    return -1;
  }
  const int32_t sr = opt_.sample_rate > 0 ? opt_.sample_rate : 16000;
  const int32_t hop = std::max(1, sr / 100); /* 10 ms */
  const int32_t n_frames = n / hop;
  if (n_frames <= 0) {
    if (err) *err = "speech too short to enroll";
    return -1;
  }
  std::vector<float> rms(static_cast<size_t>(n_frames));
  float peak = 0.f;
  for (int32_t f = 0; f < n_frames; ++f) {
    double acc = 0.0;
    const float* p = samples + static_cast<int64_t>(f) * hop;
    for (int32_t i = 0; i < hop; ++i)
      acc += static_cast<double>(p[i]) * p[i];
    const float v = static_cast<float>(std::sqrt(acc / hop));
    rms[static_cast<size_t>(f)] = v;
    if (v > peak) peak = v;
  }
  const float thr = peak * std::pow(10.f, -30.f / 20.f);
  std::vector<float> speech;
  speech.reserve(static_cast<size_t>(n));
  for (int32_t f = 0; f < n_frames; ++f) {
    if (rms[static_cast<size_t>(f)] < thr) continue;
    const float* p = samples + static_cast<int64_t>(f) * hop;
    speech.insert(speech.end(), p, p + hop);
  }
  const int32_t min_win = std::max(sr / 2, 1); /* 0.5 s */
  const int32_t win = sr * 3;                  /* 3 s */
  if (static_cast<int32_t>(speech.size()) < min_win) {
    if (err) *err = "speech too short to enroll";
    return -1;
  }
  int32_t added = 0;
  int32_t off = 0;
  const int32_t total = static_cast<int32_t>(speech.size());
  while (off + min_win <= total) {
    int32_t take = std::min(win, total - off);
    const int32_t rest = total - off - take;
    if (rest > 0 && rest < min_win) take += rest;
    const std::vector<float> emb = Embed(speech.data() + off, take);
    off += take;
    if (emb.empty() || !AnyNonZero(emb)) continue;
    const double dur = static_cast<double>(take) / static_cast<double>(sr);
    impl_->store.AddUserSample(speaker_id, ToDouble(emb), dur, "enroll", 1.0,
                               "default", display_name, "bench-enroll");
    ++added;
  }
  if (added <= 0) {
    if (err) *err = "no usable embeddings";
    return -1;
  }
  SeedEnrolled();
  return added;
}

std::string IdentifyingClusterer::ProfilesJson() const {
  if (!impl_) return "[]";
  std::string js = "[";
  bool first = true;
  for (const auto& p : impl_->store.Profiles()) {
    int samples = 0;
    double sec = 0.0;
    for (const auto& s : p.samples) {
      if (s.state != oed::SampleState::kActive) continue;
      ++samples;
      sec += static_cast<double>(s.duration) * static_cast<double>(s.weight);
    }
    if (!first) js += ",";
    first = false;
    js += "{\"id\":\"" + JsonEscape(p.id) + "\",\"name\":\"" + JsonEscape(p.name) +
          "\",\"samples\":" + std::to_string(samples) +
          ",\"seconds\":" + JsonNum(sec) + ",\"status\":\"" +
          (p.active ? "active" : "inactive") + "\"}";
  }
  js += "]";
  return js;
}

}  // namespace sherpa_embed_asr

/* ---- saved sessions (docs/STORAGE.md) ----------------------------------
 * The identity overlay and the enrolled speakers' use counts. The labeling
 * session (oed) is not saved: on load its pieces are observed again against
 * the voiceprint store as it is now (the user's labels went into the store). */
namespace sherpa_embed_asr {

std::string IdentifyingClusterer::SaveExtra() const {
  ByteWriter w;
  w.U32(1);
  w.U64(enrolled_uses_.size());
  for (const auto& kv : enrolled_uses_) {
    w.Str(kv.first);
    w.I32(kv.second);
  }
  w.U64(infos_.size());
  for (const auto& t : infos_) {
    const SpeakerIdentity& id = std::get<3>(t);
    w.F64(std::get<0>(t));
    w.F64(std::get<1>(t));
    w.Str(std::get<2>(t));
    w.Str(id.status);
    w.Str(id.assignment);
    w.Str(id.name);
    w.F64(id.confidence);
    w.Str(id.candidates_json);
  }
  w.F64(last_promote_);
  return std::move(w.bytes());
}

bool IdentifyingClusterer::LoadExtra(const std::string& extra, bool apply, std::string* err) {
  std::map<std::string, int32_t> uses;
  std::vector<std::tuple<double, double, std::string, SpeakerIdentity>> infos;
  double last_promote = -1e9;
  if (!extra.empty()) { /* empty: saved without voiceprints */
    ByteReader r(extra);
    if (r.U32() != 1) {
      if (err) *err = "speakers: unsupported voiceprint state";
      return false;
    }
    const uint64_t nu = r.Count(12);
    for (uint64_t i = 0; i < nu && r.ok(); ++i) {
      std::string k = r.Str();
      uses[k] = r.I32();
    }
    const uint64_t ni = r.Count(8 * 8);
    for (uint64_t i = 0; i < ni && r.ok(); ++i) {
      const double t0 = r.F64(), t1 = r.F64();
      std::string spk = r.Str();
      SpeakerIdentity id;
      id.status = r.Str();
      id.assignment = r.Str();
      id.name = r.Str();
      id.confidence = r.F64();
      id.candidates_json = r.Str();
      infos.emplace_back(t0, t1, std::move(spk), std::move(id));
    }
    last_promote = r.F64();
    if (!r.done()) {
      if (err) *err = "speakers: damaged voiceprint state";
      return false;
    }
  }
  if (!apply) return true;
  enrolled_uses_ = std::move(uses);
  infos_ = std::move(infos);
  last_promote_ = last_promote;
  if (impl_) {
    impl_->session = std::make_unique<oed::LabelingSession>(&impl_->store, impl_->cfg);
    try {
      for (const auto& h : history_)
        if (!h.emb.empty()) impl_->session->Observe(ToFloat(h.emb), h.t0, h.t1);
      impl_->session->DrainRevisions(); /* the saved rows already hold the outcome */
    } catch (const std::exception&) {
      /* fail-open like AssignEmbedding: the pieces stay, labels need new pieces */
    }
  }
  return true;
}

}  // namespace sherpa_embed_asr
