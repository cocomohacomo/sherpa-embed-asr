#include "oed/store.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>

namespace oed {
namespace {

template <class T> bool Rd(std::istream& f, T* v) { return bool(f.read(reinterpret_cast<char*>(v), sizeof(T))); }
bool RdStr(std::istream& f, std::string* s) {
  uint32_t n = 0;
  if (!Rd(f, &n) || n > (1u << 24)) return false;
  s->assign(n, '\0');
  return n == 0 || bool(f.read(&(*s)[0], n));
}
template <class T> void Wr(std::ostream& f, T v) { f.write(reinterpret_cast<const char*>(&v), sizeof(T)); }
void WrStr(std::ostream& f, const std::string& s) {
  Wr<uint32_t>(f, static_cast<uint32_t>(s.size()));
  f.write(s.data(), static_cast<std::streamsize>(s.size()));
}
bool Fail(std::string* err, const char* m) { if (err) *err = m; return false; }

std::vector<float> L2f(const std::vector<double>& v) {
  /* python: _l2 -> float32 then divide (float32 arithmetic) */
  std::vector<float> f(v.begin(), v.end());
  float n = 0.f;
  for (float x : f) n += x * x;
  n = std::sqrt(n) + 1e-9f;
  for (float& x : f) x /= n;
  return f;
}

}  // namespace

bool Store::Load(const std::string& path, std::string* err) {
  std::ifstream f(path, std::ios::binary);
  return Read(f, err);
}

bool Store::LoadBytes(const std::string& bytes, std::string* err) {
  std::istringstream f(bytes, std::ios::binary);
  return Read(f, err);
}

bool Store::Read(std::istream& f, std::string* err) {
  char magic[8];
  if (!f.read(magic, 8) || std::memcmp(magic, "OEDSTOR2", 8) != 0) return Fail(err, "not an OEDSTOR2 file");
  uint32_t ver = 0, n = 0;
  if (!Rd(f, &ver) || ver != 2) return Fail(err, "unsupported OEDSTOR2 version");
  if (!RdStr(f, &model_key_) || !RdStr(f, &model_id_) || !Rd(f, &n)) return Fail(err, "truncated header");
  profiles_.clear();
  for (uint32_t i = 0; i < n; ++i) {
    Profile p;
    uint8_t status = 0;
    uint32_t m = 0;
    if (!RdStr(f, &p.id) || !RdStr(f, &p.name) || !RdStr(f, &p.consent_ref) || !Rd(f, &status) || !Rd(f, &m))
      return Fail(err, "truncated profile");
    p.active = status == 0;
    for (uint32_t j = 0; j < m; ++j) {
      Sample s;
      uint8_t st = 0;
      uint32_t dim = 0;
      if (!RdStr(f, &s.id) || !RdStr(f, &s.source) || !RdStr(f, &s.condition) || !Rd(f, &s.duration) ||
          !Rd(f, &s.weight) || !Rd(f, &st) || !Rd(f, &dim) || st > 3 || dim > (1u << 16))
        return Fail(err, "truncated sample");
      s.state = static_cast<SampleState>(st);
      s.emb.resize(dim);
      if (!f.read(reinterpret_cast<char*>(s.emb.data()), sizeof(float) * dim)) return Fail(err, "truncated embedding");
      p.samples.push_back(std::move(s));
    }
    profiles_.push_back(std::move(p));
  }
  /* sherpa-embed-asr: new sample ids continue after the loaded ones ("c<n>"),
   * so a sample added after a load never reuses an id (RemoveSample by id) */
  next_sample_ = 0;
  for (const Profile& p : profiles_)
    for (const Sample& s : p.samples) {
      if (s.id.size() < 2 || s.id[0] != 'c' || s.id.size() > 20) continue;
      uint64_t v = 0;
      bool digits = true;
      for (size_t k = 1; k < s.id.size() && digits; ++k) {
        if (s.id[k] < '0' || s.id[k] > '9') digits = false;
        else v = v * 10 + static_cast<uint64_t>(s.id[k] - '0');
      }
      if (digits && v > next_sample_) next_sample_ = v;
    }
  ++rev_;
  return true;
}

bool Store::Save(const std::string& path, std::string* err) const {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  if (!f) return Fail(err, "cannot open for writing");
  return Write(f, err);
}

std::string Store::SaveBytes() const {
  std::ostringstream f(std::ios::binary);
  Write(f, nullptr);
  return f.str();
}

bool Store::Write(std::ostream& f, std::string* err) const {
  f.write("OEDSTOR2", 8);
  Wr<uint32_t>(f, 2);
  WrStr(f, model_key_);
  WrStr(f, model_id_);
  Wr<uint32_t>(f, static_cast<uint32_t>(profiles_.size()));
  for (const Profile& p : profiles_) {
    WrStr(f, p.id); WrStr(f, p.name); WrStr(f, p.consent_ref);
    Wr<uint8_t>(f, p.active ? 0 : 1);
    Wr<uint32_t>(f, static_cast<uint32_t>(p.samples.size()));
    for (const Sample& s : p.samples) {
      WrStr(f, s.id); WrStr(f, s.source); WrStr(f, s.condition);
      Wr<float>(f, s.duration); Wr<float>(f, s.weight); Wr<uint8_t>(f, static_cast<uint8_t>(s.state));
      Wr<uint32_t>(f, static_cast<uint32_t>(s.emb.size()));
      f.write(reinterpret_cast<const char*>(s.emb.data()), static_cast<std::streamsize>(sizeof(float) * s.emb.size()));
    }
  }
  return f.good() ? true : Fail(err, "write failed");
}

const Profile* Store::Find(const std::string& id) const {
  for (const Profile& p : profiles_) if (p.id == id) return &p;
  return nullptr;
}
Profile* Store::FindMut(const std::string& id) {
  for (Profile& p : profiles_) if (p.id == id) return &p;
  return nullptr;
}
std::string Store::NewSampleId() { return "c" + std::to_string(++next_sample_); }

std::string Store::AddUserSample(const std::string& id, const std::vector<double>& emb, double duration,
                                 const std::string& source, double weight, const std::string& condition,
                                 const std::string& display_name, const std::string& consent_ref) {
  Profile* p = FindMut(id);
  const bool created = p == nullptr;
  if (created) {
    Profile np;
    np.id = id;
    np.name = display_name.empty() ? id : display_name;
    np.consent_ref = consent_ref;
    profiles_.push_back(std::move(np));
    p = &profiles_.back();
  } else if (!display_name.empty() && p->name == p->id) {
    p->name = display_name;
  }
  Sample s;
  s.id = NewSampleId();
  s.source = source;
  s.condition = condition;
  s.duration = static_cast<float>(duration);
  s.weight = static_cast<float>(weight);
  s.emb = L2f(emb);
  p->samples.push_back(std::move(s));
  ++rev_;
  return p->samples.back().id;
}

std::string Store::AddNegative(const std::string& id, const std::vector<double>& emb, double duration,
                               const std::string& condition) {
  Profile* p = FindMut(id);
  if (!p) return "";
  Sample s;
  s.id = NewSampleId();
  s.source = "user_reject";
  s.condition = condition;
  s.duration = static_cast<float>(duration);
  s.state = SampleState::kNegative;
  s.emb = L2f(emb);
  p->samples.push_back(std::move(s));
  ++rev_;
  return p->samples.back().id;
}

void Store::RemoveSample(const std::string& id, const std::string& sample_id) {
  Profile* p = FindMut(id);
  if (!p) return;
  p->samples.erase(std::remove_if(p->samples.begin(), p->samples.end(),
                                  [&](const Sample& s) { return s.id == sample_id; }), p->samples.end());
  if (p->samples.empty()) Delete(id);
  ++rev_;
}

bool Store::Delete(const std::string& id) {
  const size_t n = profiles_.size();
  profiles_.erase(std::remove_if(profiles_.begin(), profiles_.end(), [&](const Profile& p) { return p.id == id; }),
                  profiles_.end());
  ++rev_;
  return profiles_.size() != n;
}
bool Store::SetActive(const std::string& id, bool active) {
  Profile* p = FindMut(id);
  if (!p) return false;
  p->active = active; ++rev_;
  return true;
}
bool Store::Rename(const std::string& id, const std::string& name) {
  Profile* p = FindMut(id);
  if (!p) return false;
  p->name = name; ++rev_;
  return true;
}

bool Store::HasActive(const Profile& p) const {
  for (const Sample& s : p.samples) if (s.state == SampleState::kActive) return true;
  return false;
}

std::vector<double> Store::Centroid(const Profile& p) const {
  /* python: (stack(float32) * w[:,None]).sum(0) in float64 -> _l2 in float32 -> float64 */
  std::vector<double> acc;
  for (const Sample& s : p.samples) {
    if (s.state != SampleState::kActive) continue;
    if (acc.empty()) acc.assign(s.emb.size(), 0.0);
    const double w = double(s.weight) * std::min(double(s.duration), 6.0);
    for (size_t k = 0; k < s.emb.size() && k < acc.size(); ++k) acc[k] += double(s.emb[k]) * w;
  }
  const std::vector<float> f = L2f(acc);
  return std::vector<double>(f.begin(), f.end());
}

std::vector<std::vector<double>> Store::Negatives(const Profile& p) const {
  std::vector<std::vector<double>> out;
  for (const Sample& s : p.samples)
    if (s.state == SampleState::kNegative) out.emplace_back(s.emb.begin(), s.emb.end());
  return out;
}

double Store::ActiveSpeech(const Profile& p) const {
  double t = 0.0;
  for (const Sample& s : p.samples) if (s.state == SampleState::kActive) t += double(s.duration) * double(s.weight);
  return t;
}

}  // namespace oed
