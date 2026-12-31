/**
 * @file engine_options.cpp
 * @brief Native option parsing, config=<json> preparation (shared schema,
 *        python AsrHarnessConfig.from_dict) and the option dump.
 */
#include "engine_options.hpp"
#include "text_format.hpp"

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <locale>
#include <memory>
#include <sstream>
#include <stdexcept>

#include "sherpa_embed_asr/config.hpp"
#include "sherpa_embed_asr/install_root.hpp"
#include "sherpa_embed_asr/textpost.hpp"

namespace sherpa_embed_asr {

EngineOptionsNative::EngineOptionsNative() {
  std::string unknown;
  ParseOptions(SchemaDefaultOptions().c_str(), this, &unknown);
  if (!unknown.empty()) throw std::logic_error("config_schema.json defaults: unknown native options: " + unknown);
}

bool ParseNumber(const std::string& v, double* out) {
  /* locale-independent (a host may set a ',' decimal locale) and strict:
   * "0.3x" or "" is an error, not 0.3 / 0 like atof */
  return ParseWholeDouble(v, out);
}

bool ParseBool(const std::string& v) {
  return v == "1" || v == "true" || v == "yes" || v == "on" || v == "rule";
}

namespace {

std::string Fmt(double v) {
  return FormatGeneral(v, 9);
}
std::string Flag(bool b) { return std::string(b ? "true" : "false"); }

/* Strict number of the current value; a numeric setter that reads a bad
 * value marks the option (ParseOptions then restores and reports it). */
struct NumArg {
  bool ok = false;
  double value = 0.0;
  mutable bool used_bad = false;
  double operator()() const {
    if (!ok) used_bad = true;
    return ok ? value : 0.0;
  }
};

/* Enum options map any other text to their default; say so instead of
 * silently changing behaviour. */
bool KnownEnumValue(const std::string& k, const std::string& v) {
  static const std::map<std::string, std::vector<std::string>> kValues = {
      {"punctuation", {"model", "rule", "on", "off", "0", "1", "true", "false"}},
      {"asr_unit", {"segment", "piece"}},
      {"numerals", {"digits", "kanji", "1"}},
      {"partial_clock", {"wall", "stream"}},
  };
  const auto it = kValues.find(k);
  if (it == kValues.end()) return true;
  for (const auto& x : it->second)
    if (x == v) return true;
  return false;
}

int32_t ToInt32(const NumArg& num) {
  const double v = num();
  if (!(v >= -2147483648.0 && v <= 2147483647.0)) { /* NaN fails too */
    num.used_bad = true;
    return 0;
  }
  return static_cast<int32_t>(v);
}

/* One native option: parse into, and dump from, EngineOptionsNative. The
 * single table replaces the parse if-chain and the dump list (R4). */
struct OptionSpec {
  const char* key;
  void (*set)(EngineOptionsNative* o, const std::string& v, const NumArg& num);
  std::string (*get)(const EngineOptionsNative& o); /* nullptr: not dumped */
  bool runtime = false;                            /* asr_engine_set_options may change it */
};

/* Plain options: one field each, generated from config_schema.json
 * ("cxx" / "cxx_type"; scripts/gen_option_table.py). */
#define SEA_SET_FLOAT(f) [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->f = static_cast<float>(num()); }
#define SEA_SET_DOUBLE(f) [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->f = num(); }
/* the double is checked before the conversion (out of int32 range or not
 * finite is undefined behaviour): such a value is "not a number" here */
#define SEA_SET_INT32(f) [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->f = ToInt32(num); }
#define SEA_SET_BOOL(f) [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->f = ParseBool(v); }
#define SEA_SET_STRING(f) [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->f = v; }
#define SEA_GET_FLOAT(f) [](const EngineOptionsNative& o) -> std::string { return Fmt(o.f); }
#define SEA_GET_DOUBLE(f) SEA_GET_FLOAT(f)
#define SEA_GET_INT32(f) SEA_GET_FLOAT(f)
#define SEA_GET_BOOL(f) [](const EngineOptionsNative& o) -> std::string { return Flag(o.f); }
#define SEA_GET_STRING(f) [](const EngineOptionsNative& o) -> std::string { return o.f; }
#define SEA_OPTION(key, field, T, rt) {key, SEA_SET_##T(field), SEA_GET_##T(field), rt},

const std::vector<OptionSpec>& OptionTable() {
  static const std::vector<OptionSpec> table = {
#include "option_fields.inc"
  /* Options that need parsing logic. */
  {"asr_lead_pad_sec", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->asr_lead_pad_sec = num() < 0.0 ? 0.0 : num(); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.asr_lead_pad_sec); }},
  {"punctuation", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->punctuation = v == "model" ? 2 : (v == "off" || v == "0" ? 0 : 1); },
   [](const EngineOptionsNative& o) -> std::string { return o.punctuation == 2 ? "model" : (o.punctuation == 1 ? "rule" : "off"); }},
  {"root", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->root = v; },
   nullptr},
  {"emit_partials", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->emit_partials = ParseBool(v); },
   [](const EngineOptionsNative& o) -> std::string { return Flag(o.emit_partials); }, true},
  {"partial_interval_sec", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->partial_interval_sec = num(); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.partial_interval_sec); }, true},
  {"partial_clock", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->partial_stream_clock = v == "stream"; },
   [](const EngineOptionsNative& o) -> std::string { return o.partial_stream_clock ? "stream" : "wall"; }, true},
  {"partial_max_duty", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->partial_max_duty = num(); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.partial_max_duty); }, true},
  {"partial_growth", [](EngineOptionsNative* o, const std::string&, const NumArg& num) { o->partial_growth = num(); },
   [](const EngineOptionsNative& o) -> std::string { return Fmt(o.partial_growth); }, true},
  {"short_text_min_logprob", [](EngineOptionsNative* o, const std::string& v, const NumArg& num) { o->short_text_min_logprob = (v == "off" || v == "none") ? 1.0 : num(); },
   [](const EngineOptionsNative& o) -> std::string { return o.short_text_min_logprob >= 0.0 ? "none" : Fmt(o.short_text_min_logprob); }},
  {"asr_unit", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->segment_decode = v == "segment"; },
   [](const EngineOptionsNative& o) -> std::string { return o.segment_decode ? "segment" : "piece"; }},
  {"change_cut", [](EngineOptionsNative* o, const std::string& v, const NumArg&) {
      std::string m;
      for (char ch : v)
      if (ch != ' ' && ch != '\t') m.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
      o->dia.change_cut = m.empty() ? "quietest" : m;
    },
   [](const EngineOptionsNative& o) -> std::string { return o.dia.change_cut; }},
  {"numerals", [](EngineOptionsNative* o, const std::string& v, const NumArg&) { o->numerals_digits = v != "kanji"; },
   [](const EngineOptionsNative& o) -> std::string { return o.numerals_digits ? "digits" : "kanji"; }},
  };
  return table;
}

/* Options of the retired in-process LLM / polish: old configs, option strings
 * and settings packs still name them. Accepted and ignored (no field, not
 * dumped); correction_model stays a field because naming it warns. */
bool RetiredOption(const std::string& key) {
  static const char* const kRetired[] = {"polish_residency", "polish_idle_unload_sec", "correction_lm_surprisal",
                                         "correction_candidates", "correction_comma_delta", "correction_repack"};
  for (const char* k : kRetired)
    if (key == k) return true;
  return false;
}

const OptionSpec* FindOption(const std::string& key) {
  static const std::map<std::string, const OptionSpec*> index = [] {
    std::map<std::string, const OptionSpec*> m;
    for (const auto& spec : OptionTable()) m[spec.key] = &spec;
    return m;
  }();
  const auto it = index.find(key);
  return it == index.end() ? nullptr : it->second;
}

}  // namespace

bool IsRuntimeOption(const std::string& key) {
  const OptionSpec* spec = FindOption(key);
  return spec && spec->runtime;
}

void ParseOptions(const char* text, EngineOptionsNative* o, std::string* unknown) {
  if (!text) return;
  std::string s(text);
  size_t pos = 0;
  while (pos <= s.size()) {
    size_t end = s.find_first_of(";\n", pos);
    if (end == std::string::npos) end = s.size();
    std::string item = TrimAscii(s.substr(pos, end - pos));
    pos = end + 1;
    if (item.empty()) continue;
    const size_t eq = item.find('=');
    if (eq == std::string::npos) {
      *unknown += item + " ";
      continue;
    }
    std::string k = TrimAscii(item.substr(0, eq));
    const std::string v = TrimAscii(item.substr(eq + 1));
    if (k == "config") continue; /* applied by PrepareConfig */
    /* canonical (python) names map to the native option names */
    const std::string nk = NativeOptionName(k);
    if (!nk.empty()) k = nk;
    NumArg num;
    num.ok = ParseNumber(v, &num.value);
    const OptionSpec* spec = FindOption(k);
    if (!spec) {
      if (RetiredOption(k)) continue;
      *unknown += k + " ";
      continue;
    }
    /* copy only when the value is not a number (rare): restored below if a
     * numeric key used it */
    std::unique_ptr<EngineOptionsNative> before;
    if (!num.ok) before = std::make_unique<EngineOptionsNative>(*o);
    spec->set(o, v, num);
    if (!KnownEnumValue(k, v)) *unknown += k + "=" + v + "(unknown value, default used) ";
    const bool bad_number = num.used_bad;
    if (bad_number) {
      *o = *before;
      *unknown += k + "=" + v + "(not a number) ";
    }
  }
}


std::string OptionRangeError(const EngineOptionsNative& o, const AsrConfig& c) {
  std::string bad;
  auto check = [&](const char* key, double v, double lo, double hi) {
    if (!(v >= lo && v <= hi)) bad += std::string(key) + "=" + Fmt(v) + " (allowed " + Fmt(lo) + ".." + Fmt(hi) + ") ";
  };
  check("parallel_workers", o.parallel_workers, -1, 64);
  check("asr_pool_threads", o.asr_pool_threads, -1, 256);
  check("num_threads_asr", c.num_threads_asr, -1, 256);
  check("max_speech_sec", c.max_speech_sec, -1, 600);
  check("speech_pad_sec", o.speech_pad_sec, -10, 10);
  check("early_commit_sec", o.early_commit_sec, -1, 600);
  check("early_commit_force_factor", o.early_commit_force_factor, -1, 100);
  if (o.early_commit_sec > 0.0 && o.early_commit_force_factor > 0.0)
    check("early_commit_sec*early_commit_force_factor", o.early_commit_sec * o.early_commit_force_factor, 0, 600);
  /* 0 (option) = the config's rate; 0 (config) = 16 kHz */
  if (o.input_sample_rate != 0) check("input_sample_rate", o.input_sample_rate, 1000, 768000);
  else if (c.sample_rate != 0) check("sample_rate", c.sample_rate, 1000, 768000);
  size_t langs = o.asr_languages.empty() ? 0 : 1;
  for (char ch : o.asr_languages) langs += ch == ',';
  check("asr_languages(count)", static_cast<double>(langs), 0, 8);
  return bad;
}

std::string OptionValue(const std::string& opts, const std::string& key) {
  std::string found;
  size_t pos = 0;
  while (pos <= opts.size()) {
    size_t end = opts.find_first_of(";\n", pos);
    if (end == std::string::npos) end = opts.size();
    const std::string item = TrimAscii(opts.substr(pos, end - pos));
    const size_t eq = item.find('=');
    if (eq != std::string::npos && TrimAscii(item.substr(0, eq)) == key) found = TrimAscii(item.substr(eq + 1));
    pos = end + 1;
  }
  return found;
}

AsrPolishLevel PolishLevelFromText(const std::string& v) {
  if (v == "keba" || v == "a") return ASR_POLISH_KEBA;
  if (v == "filler" || v == "b") return ASR_POLISH_FILLER;
  if (v == "normalize" || v == "c" || v == "seibun") return ASR_POLISH_NORMALIZE;
  if (v == "summarize" || v == "summary") return ASR_POLISH_SUMMARIZE;
  if (v == "clean") return ASR_POLISH_CLEAN;
  if (v == "formal") return ASR_POLISH_FORMAL;
  return ASR_POLISH_OFF;
}

void ApplyOwnedStrings(const std::map<std::string, std::string>& owned, AsrConfig* c) {
  auto str = [&](const char* name, const char** field) {
    const auto it = owned.find(name);
    if (it != owned.end()) *field = it->second.c_str();
  };
  str("model_dir", &c->model_dir);
  str("vad_model_path", &c->vad_model_path);
  str("encoder_path", &c->encoder_path);
  str("decoder_path", &c->decoder_path);
  str("joiner_path", &c->joiner_path);
  str("tokens_path", &c->tokens_path);
  str("provider", &c->provider);
}

bool PrepareConfig(const AsrConfig& in, const char* options, PreparedConfig* out) {
  out->cfg = in;
  const std::string user = options ? options : "";
  const std::string path = OptionValue(user, "config");
  if (path.empty()) {
    out->options = user;
    return true;
  }
  const std::string root = DiscoverInstallRoot(OptionValue(user, "root"));
  std::string native;
  std::map<std::string, std::string> fields;
  if (!LoadConfigJson(ResolveUnder(root, path), &native, &fields, &out->error)) return false;
  out->options = native + user; /* the caller's options override the file */
  for (const auto& f : fields) {
    const std::string& k = f.first;
    const std::string& v = f.second;
    double d = 0.0;
    if (!ParseNumber(v, &d)) d = 0.0; /* JSON numbers; non-numeric only for string fields */
    /* the int / float fields: a value no int32 / float holds is the file's error */
    if (!(std::fabs(d) <= 2147483647.0)) {
      out->error = path + ": " + k + "=" + v + " is out of range";
      return false;
    }
    if (k == "sample_rate") { /* the host's device before the file: only the host knows what it pushes */
      if (in.sample_rate == 0 || in.sample_rate == 16000) out->cfg.sample_rate = static_cast<int32_t>(d);
    }
    else if (k == "num_threads_asr") out->cfg.num_threads_asr = static_cast<int32_t>(d);
    else if (k == "enable_diarization") out->cfg.enable_diarization = ParseBool(v) ? 1 : 0;
    else if (k == "max_speakers") out->cfg.max_speakers = static_cast<int32_t>(d);
    else if (k == "max_speech_sec") out->cfg.max_speech_sec = static_cast<float>(d);
    else if (k == "rtf_warn_threshold") out->cfg.rtf_warn_threshold = static_cast<float>(d);
    else if (k == "debug") out->cfg.debug = ParseBool(v) ? 1 : 0;
    else if (k == "polish_level") out->cfg.polish_level = PolishLevelFromText(v);
    else out->owned[k] = v; /* string fields (paths, provider) */
  }
  return true;
}


std::map<std::string, std::string> DumpOptions(const EngineOptionsNative& o, const AsrConfig& c) {
  std::map<std::string, std::string> m;
  auto num = [](double v) { return Fmt(v); };
  auto flag = [](bool b) { return Flag(b); };
  for (const auto& spec : OptionTable())
    if (spec.get) m[spec.key] = spec.get(o);
  /* AsrConfig (struct:<field>) */
  auto cs = [](const char* p) { return std::string(p ? p : ""); };
  m["struct:model_dir"] = cs(c.model_dir);
  m["struct:vad_model_path"] = cs(c.vad_model_path);
  m["struct:encoder_path"] = cs(c.encoder_path);
  m["struct:decoder_path"] = cs(c.decoder_path);
  m["struct:joiner_path"] = cs(c.joiner_path);
  m["struct:tokens_path"] = cs(c.tokens_path);
  m["struct:provider"] = cs(c.provider);
  m["struct:sample_rate"] = num(c.sample_rate);
  m["struct:num_threads_asr"] = num(c.num_threads_asr);
  m["struct:enable_diarization"] = flag(c.enable_diarization != 0);
  m["struct:max_speakers"] = num(c.max_speakers);
  m["struct:max_speech_sec"] = num(c.max_speech_sec);
  m["struct:rtf_warn_threshold"] = num(c.rtf_warn_threshold);
  m["struct:debug"] = flag(c.debug != 0);
  static const char* kLevels[] = {"off", "keba", "filler", "normalize", "summarize", "clean", "formal"};
  const int lv = static_cast<int>(c.polish_level);
  m["struct:polish_level"] = (lv >= 0 && lv <= 6) ? kLevels[lv] : "off";
  return m;
}

}  // namespace sherpa_embed_asr
