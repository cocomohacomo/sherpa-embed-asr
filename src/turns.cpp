/**
 * @file turns.cpp
 * @brief Turn merger + rule punctuation + backchannel text check.
 */
#include "sherpa_embed_asr/turns.hpp"
#include "file_io.hpp"
#include "text_format.hpp"
#include "path_util.hpp"

#include <cmath>
#include <fstream>
#include <regex>
#include <sstream>

namespace sherpa_embed_asr {
namespace {

std::u32string ToU32(const std::string& s) {
  std::u32string out;
  for (size_t i = 0; i < s.size();) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    char32_t cp = 0;
    int n = 1;
    if (c < 0x80) cp = c;
    else if ((c >> 5) == 6) { cp = c & 0x1F; n = 2; }
    else if ((c >> 4) == 14) { cp = c & 0x0F; n = 3; }
    else { cp = c & 0x07; n = 4; }
    for (int k = 1; k < n && i + k < s.size(); ++k)
      cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
    out.push_back(cp);
    i += n;
  }
  return out;
}

bool IsAsciiAlnum(char32_t c) {
  return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

std::string JoinText(const std::string& l, const std::string& r) {
  const std::string a = TrimAscii(l), b = TrimAscii(r);
  if (a.empty() || b.empty()) return a.empty() ? b : a;
  const std::u32string ua = ToU32(a), ub = ToU32(b);
  if (IsAsciiAlnum(ua.back()) && IsAsciiAlnum(ub.front())) return a + " " + b;
  return a + b;
}

bool EndsWith(const std::string& s, const std::string& suf) {
  return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

std::string ToU8(const std::u32string& u) {
  std::string out;
  for (char32_t c : u) {
    if (c < 0x80) out.push_back(static_cast<char>(c));
    else if (c < 0x800) { out.push_back(static_cast<char>(0xC0 | (c >> 6))); out.push_back(static_cast<char>(0x80 | (c & 0x3F))); }
    else if (c < 0x10000) { out.push_back(static_cast<char>(0xE0 | (c >> 12))); out.push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F))); out.push_back(static_cast<char>(0x80 | (c & 0x3F))); }
    else { out.push_back(static_cast<char>(0xF0 | (c >> 18))); out.push_back(static_cast<char>(0x80 | ((c >> 12) & 0x3F))); out.push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F))); out.push_back(static_cast<char>(0x80 | (c & 0x3F))); }
  }
  return out;
}

const std::u32string& StripSet() {
  static const std::u32string k = U"、。，,．.！!？?「」『』・…　 ";
  return k;
}

bool IsStrip(char32_t c) { return StripSet().find(c) != std::u32string::npos; }

std::u32string Tail(const std::u32string& s, size_t n) {
  return s.size() <= n ? s : s.substr(s.size() - n);
}

}  // namespace

std::vector<float> CharStartTimes(const std::vector<std::string>& tokens,
                                  const std::vector<float>& timestamps) {
  std::vector<float> out;
  for (size_t i = 0; i < tokens.size() && i < timestamps.size(); ++i) {
    for (char32_t c : ToU32(tokens[i])) {
      if (IsStrip(c) || c == ' ' || c == '\t' || c == '\n' || c == '\r') continue;
      out.push_back(timestamps[i]);
    }
  }
  return out;
}

bool PunctModelNative::Load(const std::string& path, std::string* error) {
  std::string data;
  if (!ReadModelFile(path, &data, error)) return false;
  if (data.compare(0, 8, "PUNCTLL1") == 0 || data.compare(0, 8, "PUNCTGR1") == 0) {
    loaded_ = loglinear_.LoadBytes(data, path, error); /* read once */
    loglinear_.ApplyGruParams(&loglinear_params); /* BiGRU: its tuned thresholds */
    return loaded_;
  }
  std::istringstream ifs(std::move(data)); /* the TSV table */
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.empty()) continue;
    std::vector<std::string> f;
    std::stringstream ss(line);
    std::string x;
    while (std::getline(ss, x, '\t')) f.push_back(x);
    if (f.size() >= 4 && f[0] == "#prior") {
      for (int k = 0; k < 3; ++k) prior_[k] = ParseLeadingDouble(f[static_cast<size_t>(k) + 1]);
    } else if (f.size() == 5) {
      table_[f[0] + "\t" + f[1]] = {std::atoi(f[2].c_str()), std::atoi(f[3].c_str()), std::atoi(f[4].c_str())};
    }
  }
  loaded_ = !table_.empty();
  if (!loaded_ && error) *error = "empty punctuation model: " + path;
  return loaded_;
}

const std::array<int32_t, 3>* PunctModelNative::Find(const char* order, const std::string& key) const {
  const auto it = table_.find(std::string(order) + "\t" + key);
  return it == table_.end() ? nullptr : &it->second;
}

void PunctModelNative::Probs(const std::u32string& left, const std::u32string& right, double p[3]) const {
  const std::u32string l2 = left.size() >= 2 ? Tail(left, 2) : U"^" + Tail(left, 1);
  const std::u32string l1 = Tail(left, 1);
  const std::u32string r1 = right.empty() ? std::u32string(U"$") : right.substr(0, 1);
  const std::pair<const char*, std::string> ctx[4] = {
      {"L1", ToU8(l1)}, {"L2", ToU8(l2)}, {"L1R1", ToU8(l1) + "|" + ToU8(r1)}, {"L2R1", ToU8(l2) + "|" + ToU8(r1)}};
  for (int k = 0; k < 3; ++k) p[k] = prior_[k];
  for (const auto& c : ctx) {
    const auto* cnt = Find(c.first, c.second);
    if (!cnt) continue;
    const double n = static_cast<double>((*cnt)[0]) + (*cnt)[1] + (*cnt)[2];
    if (n < min_count) continue;
    for (int k = 0; k < 3; ++k) p[k] = ((*cnt)[k] + alpha * p[k]) / (n + alpha);
  }
}

bool PunctModelNative::LoadNn(const std::string& path, std::string* error) {
  if (!loglinear_.Loaded() || loglinear_.IsGru()) return false;
  LogLinearPunct nn;
  if (!nn.Load(path, error)) return false;
  if (!nn.IsGru()) {
    if (error) *error = "not a BiGRU punctuation model: " + path;
    return false;
  }
  nn_ = std::move(nn);
  nn_.ApplyGruParams(&loglinear_params); /* thresholds tuned for the ensemble */
  loglinear_params.period_min_logodds = -3.0; /* a pause alone does not end a sentence after は */
  return true;
}

namespace {
/* weight * a + (1 - weight) * b, renormalized (python GruPunct._mix) */
void MixLogProbs(const double* a, const double* b, double w, int k, double* out) {
  double m = -1e300;
  for (int i = 0; i < k; ++i) {
    out[i] = w * a[i] + (1.0 - w) * b[i];
    m = std::max(m, out[i]);
  }
  double z = 0.0;
  for (int i = 0; i < k; ++i) z += std::exp(out[i] - m);
  const double ls = m + std::log(z);
  for (int i = 0; i < k; ++i) out[i] -= ls;
}
}  // namespace

double PunctModelNative::EndProb(const std::u32string& left, int32_t* evidence) const {
  /* sentence_commit keeps the log-linear model alone (its thresholds were
   * tuned on it; the ensemble only places the marks) */
  if (loglinear_.Loaded()) {
    if (evidence) *evidence = 1 << 30; /* python LogLinearPunct._end_prob */
    return loglinear_.EndProbability(left);
  }
  double p = end_prior;
  if (evidence) *evidence = 0;
  const std::pair<const char*, size_t> ctx[3] = {{"E1", 1}, {"E2", 2}, {"E3", 3}};
  for (const auto& c : ctx) {
    const auto* cnt = Find(c.first, ToU8(Tail(left, c.second)));
    if (!cnt) continue;
    if (static_cast<double>((*cnt)[0]) + (*cnt)[1] + (*cnt)[2] < min_count) continue;
    const double n = static_cast<double>((*cnt)[0]) + (*cnt)[2];
    p = ((*cnt)[2] + alpha * p) / (n + alpha);
    if (evidence) *evidence = static_cast<int32_t>(n);
  }
  return p;
}

std::string PunctModelNative::Punctuate(const std::string& text, const std::vector<float>& times,
                                        bool cut) const {
  if (loglinear_.Loaded()) {
    std::u32string plain;
    std::vector<int> labels;
    LogLinearPunct::Boundaries(ToU32(text), &plain, &labels);
    if (plain.empty()) return TrimAscii(text);
    if (nn_.IsGru()) {
      std::vector<double> ia, ea, ib, eb;
      loglinear_.Scores(plain, &ia, &ea);
      nn_.Scores(plain, &ib, &eb);
      const size_t n = plain.size();
      std::vector<double> inner(n * LogLinearPunct::kInner);
      for (size_t i = 0; i + 1 < n; ++i)
        MixLogProbs(ia.data() + i * LogLinearPunct::kInner, ib.data() + i * LogLinearPunct::kInner, nn_weight_,
                    LogLinearPunct::kInner, inner.data() + i * LogLinearPunct::kInner);
      double end[LogLinearPunct::kEnd];
      MixLogProbs(ea.data() + (n - 1) * LogLinearPunct::kEnd, eb.data() + (n - 1) * LogLinearPunct::kEnd,
                  nn_weight_, LogLinearPunct::kEnd, end);
      return ToU8(LogLinearPunct::Decide(plain, times, loglinear_params, true, cut, inner, end));
    }
    return ToU8(loglinear_.Punctuate(plain, times, loglinear_params, true, cut));
  }
  std::u32string plain;
  for (char32_t c : ToU32(text))
    if (!IsStrip(c)) plain.push_back(c);
  if (plain.empty()) return TrimAscii(text);
  std::u32string out;
  int last_mark = -10;
  const int n = static_cast<int>(plain.size());
  for (int i = 0; i < n; ++i) {
    out.push_back(plain[static_cast<size_t>(i)]);
    if (i >= n - 1) break;
    if (i < 1 || n - 1 - i < 2 || i - last_mark < 2) continue;
    const std::u32string left = plain.substr(0, static_cast<size_t>(i) + 1);
    const std::u32string right = plain.substr(static_cast<size_t>(i) + 1);
    double p[3];
    Probs(left, right, p);
    double gap = 0.0;
    if (!times.empty() && static_cast<size_t>(i) + 1 < times.size())
      gap = static_cast<double>(times[static_cast<size_t>(i) + 1]) - static_cast<double>(times[static_cast<size_t>(i)]);
    const double lo_c = std::log(std::max(p[1], 1e-6) / std::max(p[0], 1e-6)) + pause_weight * std::max(0.0, gap - pause_floor);
    const double pe = EndProb(left);
    const double lo_p = std::log(std::max(pe, 1e-6) / std::max(1.0 - pe, 1e-6)) +
                        period_pause_weight * std::max(0.0, gap - period_pause_floor);
    if (lo_p > period_threshold) {
      out.push_back(U'。');
      last_mark = i;
    } else if (lo_c > comma_threshold) {
      out.push_back(U'、');
      last_mark = i;
    }
  }
  const std::string result = ToU8(out);
  if (cut) {
    const double pe = EndProb(plain);
    const double lo = std::log(std::max(pe, 1e-6) / std::max(1.0 - pe, 1e-6));
    return lo > cut_end_threshold ? PunctuateRule(result) : result;
  }
  const std::string ruled = PunctuateRule(result);
  if (!final_comma || (ruled.size() >= 3 && ruled.compare(ruled.size() - 3, 3, "？") == 0)) return ruled;
  int32_t ev = 0;
  const double pe = EndProb(plain, &ev);
  const double lo = std::log(std::max(pe, 1e-6) / std::max(1.0 - pe, 1e-6));
  if (ev >= final_min_evidence && lo <= final_period_threshold) return result + "、";
  return ruled;
}

bool IsPunctOrSpace(char32_t c) {
  return IsStrip(c) || c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == 0x0B || c == 0x0C ||
         c == 0x3000 || c == 0xA0;
}

std::u32string PlainChars(const std::string& text) {
  std::u32string out;
  for (char32_t c : ToU32(text))
    if (!IsPunctOrSpace(c)) out.push_back(c);
  return out;
}

std::string TrimAscii(const std::string& s) {
  size_t a = 0, b = s.size();
  while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r')) ++a;
  while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r')) --b;
  return s.substr(a, b - a);
}

int32_t Utf8Length(const std::string& s) {
  int32_t n = 0;
  for (unsigned char c : s)
    if ((c & 0xC0) != 0x80) ++n;
  return n;
}

std::string PunctuateRule(const std::string& text) {
  std::string t = text;
  while (!t.empty() && (t.back() == ' ' || t.back() == '\n' || t.back() == '\t' || t.back() == '\r')) t.pop_back();
  if (t.empty()) return t;
  const std::u32string u = ToU32(t);
  static const std::u32string kEnd = U"。．.！!？?、，,…";
  if (kEnd.find(u.back()) != std::u32string::npos) return t;
  static const char* kQ[] = {"ですか", "ますか", "でしょうか", "ませんか", "でしたか",
                             "ましたか", "かな",   "かしら",     "のか",     "んですか", "か"};
  for (const char* q : kQ)
    if (EndsWith(t, q)) return t + "？";
  return t + "。";
}

bool IsPureBackchannelText(const std::string& text) {
  /* Strip punctuation / whitespace / 長音 like cer.normalize_for_cer. */
  static const std::u32string kPunct = U"、。「」『』・ \t\n,.!?！？…　-ー";
  std::u32string u;
  for (char32_t c : ToU32(text))
    if (kPunct.find(c) == std::u32string::npos) u.push_back(c);
  if (u.empty()) return false;
  /* DP match of cer._BACKCHANNEL_UNIT+ *after* ー removal (as in Python):
   * fixed prefix + optional "one or more" repeat char. Patterns that
   * need ー (えー+, へー+, ほー+, おー+, うーん+, んー+) cannot match. */
  struct Unit {
    std::u32string fixed;
    char32_t plus;  /* 0 = none */
  };
  static const Unit kUnits[] = {
      {U"うん", 0}, {U"はい", 0}, {U"そうだよね", 0}, {U"そうだよ", 0}, {U"そうだね", 0},
      {U"そう", 0}, {U"あっ", 0}, {U"", U'あ'},      {U"え", U'え'},   {U"へ", U'え'},
      {U"ほ", U'お'}, {U"お", U'お'},
  };
  std::vector<char> ok(u.size() + 1, 0);
  ok[0] = 1;
  for (size_t i = 0; i < u.size(); ++i) {
    if (!ok[i]) continue;
    for (const Unit& unit : kUnits) {
      if (u.compare(i, unit.fixed.size(), unit.fixed) != 0) continue;
      size_t j = i + unit.fixed.size();
      if (!unit.plus) {
        if (j > i) ok[j] = 1;
        continue;
      }
      while (j < u.size() && u[j] == unit.plus) ok[++j] = 1;
    }
  }
  return ok[u.size()] != 0;
}

TurnEventNative SpeakerTurnMergerNative::Snap(const char* kind, int32_t idx) const {
  TurnEventNative e;
  e.kind = kind;
  e.index = idx;
  e.turn = turns_[static_cast<size_t>(idx)];
  return e;
}

std::vector<TurnEventNative> SpeakerTurnMergerNative::Add(const SegmentNative& seg) {
  std::vector<TurnEventNative> evs;
  MergedTurnNative* open = open_ >= 0 ? &turns_[static_cast<size_t>(open_)] : nullptr;
  if (open && opt_.absorb_backchannel && seg.speaker != open->speaker &&
      (seg.backchannel || (seg.end - seg.start) <= opt_.backchannel_seconds) &&
      seg.start - open->end <= opt_.max_gap_seconds) {
    MergedTurnNative t{seg.start, seg.end, TrimAscii(seg.text), seg.speaker, seg.overlapped, true};
    turns_.push_back(t);
    const int32_t idx = static_cast<int32_t>(turns_.size()) - 1;
    evs.push_back(Snap("opened", idx));
    evs.push_back(Snap("closed", idx));
    return evs;
  }
  if (open) {
    const bool same = seg.speaker == open->speaker && (!seg.speaker.empty() || opt_.merge_unknown);
    const bool gap_ok = seg.start - open->end <= opt_.max_gap_seconds;
    const bool len_ok = opt_.max_turn_seconds <= 0 ||
                        (std::max(seg.end, open->end) - open->start) <= opt_.max_turn_seconds;
    if (same && gap_ok && len_ok) {
      open->end = std::max(open->end, seg.end);
      open->text = JoinText(open->text, seg.text);
      open->overlapped = open->overlapped || seg.overlapped;
      open->backchannel = false;
      evs.push_back(Snap("updated", open_));
      return evs;
    }
    evs.push_back(Snap("closed", open_));
  }
  turns_.push_back({seg.start, seg.end, TrimAscii(seg.text), seg.speaker, seg.overlapped, seg.backchannel});
  open_ = static_cast<int32_t>(turns_.size()) - 1;
  evs.push_back(Snap("opened", open_));
  return evs;
}

std::vector<TurnEventNative> SpeakerTurnMergerNative::CloseOpen() {
  std::vector<TurnEventNative> evs;
  if (open_ < 0) return evs;
  evs.push_back(Snap("closed", open_));
  open_ = -1;
  return evs;
}

}  // namespace sherpa_embed_asr
