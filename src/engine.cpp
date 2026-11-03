/**
 * @file engine.cpp
 * @brief Silero VAD + JA Zipformer simulate-streaming core.
 *
 * OpenVINO is attempted first (product default); falls back to CPU ONNX.
 */
#include "sherpa_embed_asr/engine.hpp"
#include "sherpa_embed_asr/install_root.hpp"
#include "sherpa_embed_asr/config.hpp"
#include "sherpa_embed_asr/textpost.hpp"

#ifndef SHERPA_EMBED_ASR_HAS_SHERPA
#define SHERPA_EMBED_ASR_HAS_SHERPA 0
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <utility>

#if SHERPA_EMBED_ASR_HAS_SHERPA
#include "sherpa-onnx/c-api/c-api.h"
#endif

namespace sherpa_embed_asr {
namespace {

constexpr int32_t kSampleRate = 16000;
constexpr int32_t kVadWindow = 512;
constexpr const char* kDefaultProvider = "cpu"; /* OpenVINO is opt-in */

std::string JoinPath(const std::string& dir, const std::string& name) {
  if (dir.empty()) {
    return name;
  }
  if (dir.back() == '/' || dir.back() == '\\') {
    return dir + name;
  }
#if defined(_WIN32)
  return dir + "\\" + name;
#else
  return dir + "/" + name;
#endif
}

bool FileExists(const std::string& path) {
  std::ifstream ifs(path.c_str());
  return ifs.good();
}

#if SHERPA_EMBED_ASR_HAS_SHERPA
std::string ProviderBase(const std::string& provider) {
  const auto pos = provider.find(':');
  if (pos == std::string::npos) {
    return provider;
  }
  return provider.substr(0, pos);
}
#endif

}  // namespace

struct EngineOptionsNative;
namespace {
void ParseOptions(const char* text, EngineOptionsNative* o, std::string* unknown);
}  // namespace

/* Engine options. Every value starts at the product default from
 * config_schema.json (constructor: SchemaDefaultOptions() through
 * ParseOptions), so no default is written here; the comments say what the
 * knob does. */
struct EngineOptionsNative {
  EngineOptionsNative();
  std::string embedding_model{};
  std::string segmentation_model{};
  double early_commit_quiet_db{};
  /* Noise-adaptive pause depth: min(quiet_db, rel * (p90 - p5)); 0 = fixed
   * dB only (python early_commit_quiet_rel, docs/EARLY_COMMIT_NOISE.md). */
  double early_commit_quiet_rel{};
  double early_commit_sec{};
  double early_commit_guard_sec{};
  float vad_threshold{};
  float vad_min_silence{}; /* Phase 15 (was 0.25): fewer mid-sentence cuts */
  double early_commit_force_factor{};
  float vad_min_speech{};
  double speech_pad_sec{};
  /* Zeros prepended to every ASR input: the JA Zipformer drops the first
   * phrase of segments that start right at speech (python asr_lead_pad_sec,
   * docs/ASR_LEAD_PAD.md). Char times are shifted back. 0 = off. */
  double asr_lead_pad_sec{};
  int punctuation{}; /* 0 off, 1 rule, 2 model (falls back to rule) */
  std::string punct_model{}; /* Phase 18 (CC0 alt: punct_ja_cv.tsv) */
  std::string root; /* install root ("" → discover) */
  /* Phase 16: suite-format term dictionary JSON; terms also bias the
   * decoder (hotwords → modified_beam_search) unless hotwords_score <= 0. */
  std::string dictionary;
  /* docs/DICTIONARY.md: 4.0 for >= 3-char terms (scaled by length), beam 8 */
  float hotwords_score{};
  int32_t max_active_paths{};
  bool emit_partials{};
  /* Phase 16: partial cadence + sentence-boundary commit (python
   * AsrHarnessConfig.partial_* / sentence_commit_*). */
  double partial_interval_sec{};
  bool partial_stream_clock{}; /* partial_clock=stream|wall */
  /* wall clock: partial decodes <= this share of wall time (python
   * partial_max_duty); 0 or >= 1 = fixed partial_interval_sec cadence */
  double partial_max_duty{};
  /* python short_text_min_logprob / short_text_max_chars: drop an ASR result
   * of <= max chars whose mean token log-prob is below min (noise heard as
   * 「うん」). Needs ys_log_probs in the sherpa C API; >= 0 = off. */
  double short_text_min_logprob{};
  int32_t short_text_max_chars{};
  bool sentence_commit{}; /* no gain measured (docs/PHASE16) */
  bool turn_commit{};
  /* Phase 17: asr_unit=segment|piece, asr_split_shift_sec */
  /* asr_unit=piece (default): decode every speaker piece; segment = one
   * decode split by char time (late sentence-final stamps moved 「ます」 to
   * the next speaker; docs/SPEAKER_SPLIT_PUNCT.md). */
  bool segment_decode{};
  bool numerals_digits{}; /* numerals=digits|kanji (python convert_numerals) */
  double punct_cut_end_threshold{};
  bool relabel_on_flush{};
  double asr_split_shift_sec{};
  double turn_commit_window_sec{};
  float turn_commit_threshold{};
  float turn_commit_pause_sec{};
  double turn_commit_guard_sec{};
  double sentence_commit_min_sec{};
  double sentence_commit_gap_sec{};
  double sentence_commit_guard_sec{};
  double sentence_commit_logodds{};
  int32_t sentence_commit_min_evidence{};
  /* Diarization / turn knobs: component structs, also schema defaults. */
  DiarizationOptions dia;
  TurnOptionsNative turns;
};

EngineOptionsNative::EngineOptionsNative() {
  std::string unknown;
  ParseOptions(SchemaDefaultOptions().c_str(), this, &unknown);
  if (!unknown.empty()) throw std::logic_error("config_schema.json defaults: unknown native options: " + unknown);
}


namespace {

bool ParseBool(const std::string& v) {
  return v == "1" || v == "true" || v == "yes" || v == "on" || v == "rule";
}

/* key=value;key=value (also newline separated). Unknown keys → *unknown. */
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
    const double d = std::atof(v.c_str());
    if (k == "embedding_model") o->embedding_model = v;
    else if (k == "segmentation_model") o->segmentation_model = v;
    else if (k == "early_commit_sec") o->early_commit_sec = d;
    else if (k == "early_commit_guard_sec") o->early_commit_guard_sec = d;
    else if (k == "early_commit_quiet_db") o->early_commit_quiet_db = d;
    else if (k == "early_commit_quiet_rel") o->early_commit_quiet_rel = d;
    else if (k == "early_commit_force_factor") o->early_commit_force_factor = d;
    else if (k == "pause_change_threshold") o->dia.pause_change_threshold = static_cast<float>(d);
    else if (k == "vad_threshold") o->vad_threshold = static_cast<float>(d);
    else if (k == "vad_min_silence") o->vad_min_silence = static_cast<float>(d);
    else if (k == "vad_min_speech") o->vad_min_speech = static_cast<float>(d);
    else if (k == "speech_pad_sec") o->speech_pad_sec = d;
    else if (k == "asr_lead_pad_sec") o->asr_lead_pad_sec = d < 0.0 ? 0.0 : d;
    else if (k == "punctuation") o->punctuation = v == "model" ? 2 : (v == "off" || v == "0" ? 0 : 1);
    else if (k == "punct_model") o->punct_model = v;
    else if (k == "root") o->root = v;
    else if (k == "dictionary") o->dictionary = v;
    else if (k == "hotwords_score") o->hotwords_score = static_cast<float>(d);
    else if (k == "max_active_paths") o->max_active_paths = static_cast<int32_t>(d);
    else if (k == "emit_partials") o->emit_partials = ParseBool(v);
    else if (k == "partial_interval_sec") o->partial_interval_sec = d;
    else if (k == "partial_clock") o->partial_stream_clock = v == "stream";
    else if (k == "partial_max_duty") o->partial_max_duty = d;
    else if (k == "short_text_min_logprob") o->short_text_min_logprob = (v == "off" || v == "none") ? 1.0 : d;
    else if (k == "short_text_max_chars") o->short_text_max_chars = static_cast<int32_t>(d);
    else if (k == "sentence_commit") o->sentence_commit = ParseBool(v);
    else if (k == "turn_commit") o->turn_commit = ParseBool(v);
    else if (k == "asr_unit") o->segment_decode = v == "segment";
    else if (k == "change_cut") {
      std::string m;
      for (char ch : v)
        if (ch != ' ' && ch != '\t') m.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
      o->dia.change_cut = m.empty() ? "quietest" : m;
    }
    else if (k == "numerals") o->numerals_digits = v != "kanji";
    else if (k == "punct_cut_end_threshold") o->punct_cut_end_threshold = d;
    else if (k == "relabel_on_flush") o->relabel_on_flush = ParseBool(v);
    else if (k == "relabel_threshold") o->dia.relabel_threshold = static_cast<float>(d);
    else if (k == "relabel_center") o->dia.relabel_center = ParseBool(v);
    else if (k == "relabel_center_threshold") o->dia.relabel_center_threshold = static_cast<float>(d);
    else if (k == "live_center") o->dia.live_center = ParseBool(v);
    else if (k == "live_center_threshold") o->dia.live_center_threshold = static_cast<float>(d);
    else if (k == "live_center_sticky") o->dia.live_center_sticky = static_cast<float>(d);
    else if (k == "live_center_min_pieces") o->dia.live_center_min_pieces = static_cast<int32_t>(d);
    else if (k == "relabel_micro_threshold") o->dia.relabel_micro_threshold = static_cast<float>(d);
    else if (k == "relabel_min_cluster_sec") o->dia.relabel_min_cluster_sec = static_cast<float>(d);
    else if (k == "live_relabel_sec") o->dia.live_relabel_sec = static_cast<float>(d);
    else if (k == "asr_split_shift_sec") o->asr_split_shift_sec = d;
    else if (k == "turn_commit_window_sec") o->turn_commit_window_sec = d;
    else if (k == "turn_commit_threshold") o->turn_commit_threshold = static_cast<float>(d);
    else if (k == "turn_commit_pause_sec") o->turn_commit_pause_sec = static_cast<float>(d);
    else if (k == "turn_commit_guard_sec") o->turn_commit_guard_sec = d;
    else if (k == "sentence_commit_min_sec") o->sentence_commit_min_sec = d;
    else if (k == "sentence_commit_gap_sec") o->sentence_commit_gap_sec = d;
    else if (k == "sentence_commit_guard_sec") o->sentence_commit_guard_sec = d;
    else if (k == "sentence_commit_logodds") o->sentence_commit_logodds = d;
    else if (k == "sentence_commit_min_evidence") o->sentence_commit_min_evidence = static_cast<int32_t>(d);
    else if (k == "similarity_threshold") o->dia.similarity_threshold = static_cast<float>(d);
    else if (k == "sticky_similarity") o->dia.sticky_similarity = static_cast<float>(d);
    else if (k == "change_threshold") o->dia.change_threshold = static_cast<float>(d);
    else if (k == "change_detection") o->dia.change_detection = ParseBool(v);
    else if (k == "seg_overlap") o->dia.seg_overlap = ParseBool(v);
    else if (k == "seg_aizuchi") o->dia.seg_aizuchi = ParseBool(v);
    else if (k == "speaker_gap_seconds") o->dia.speaker_gap_seconds = static_cast<float>(d);
    else if (k == "sticky_max_sec") o->dia.sticky_max_sec = static_cast<float>(d);
    else if (k == "trim_silence_db") o->dia.trim_silence_db = static_cast<float>(d);
    else if (k == "soft_cap") o->dia.soft_cap = static_cast<int32_t>(d);
    else if (k == "speaker_memory") o->dia.speaker_memory = static_cast<int32_t>(d);
    else if (k == "change_window_sec") o->dia.change_window_sec = static_cast<float>(d);
    else if (k == "change_hop_sec") o->dia.change_hop_sec = static_cast<float>(d);
    else if (k == "min_piece_sec") o->dia.min_piece_sec = static_cast<float>(d);
    else if (k == "change_snap_pause_sec") o->dia.change_snap_pause_sec = static_cast<float>(d);
    else if (k == "change_snap_db") o->dia.change_snap_db = static_cast<float>(d);
    else if (k == "absorb_backchannel") o->turns.absorb_backchannel = ParseBool(v);
    else if (k == "backchannel_seconds") o->turns.backchannel_seconds = d;
    else if (k == "max_gap_seconds") o->turns.max_gap_seconds = d;
    else if (k == "max_turn_seconds") o->turns.max_turn_seconds = d;
    else *unknown += k + " ";
  }
}

/* Absolute-index PCM ring (python pipeline.PcmRing). */
class PcmRingNative {
 public:
  void SetCapacity(int64_t cap) { cap_ = std::max<int64_t>(1, cap); }
  int64_t Start() const { return start_; }
  int64_t End() const { return start_ + static_cast<int64_t>(buf_.size()); }
  void Clear() {
    buf_.clear();
    start_ = 0;
  }
  void Append(const float* x, int32_t n) {
    buf_.insert(buf_.end(), x, x + n);
    if (static_cast<int64_t>(buf_.size()) > 2 * cap_) {
      const int64_t drop = static_cast<int64_t>(buf_.size()) - cap_;
      buf_.erase(buf_.begin(), buf_.begin() + static_cast<std::ptrdiff_t>(drop));
      start_ += drop;
    }
  }
  std::vector<float> Slice(int64_t a, int64_t b) const {
    const int64_t lo = std::max(a, start_) - start_;
    const int64_t hi = std::min(b, End()) - start_;
    if (hi <= lo) return {};
    return std::vector<float>(buf_.begin() + static_cast<std::ptrdiff_t>(lo),
                              buf_.begin() + static_cast<std::ptrdiff_t>(hi));
  }

 private:
  std::vector<float> buf_;
  int64_t start_ = 0;
  int64_t cap_ = 16000 * 23;
};


/* ---- config=<path.json>: shared schema (python AsrHarnessConfig.from_dict) ---- */
struct PreparedConfig {
  AsrConfig cfg{};
  std::map<std::string, std::string> owned; /* AsrConfig string fields */
  std::string options;                      /* json options first, then the caller's */
  std::string error;
};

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
    const double d = std::atof(v.c_str());
    if (k == "sample_rate") out->cfg.sample_rate = static_cast<int32_t>(d);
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


/* Effective options by native name (asr_options_dump; parity tests). */
std::map<std::string, std::string> DumpOptions(const EngineOptionsNative& o, const AsrConfig& c) {
  std::map<std::string, std::string> m;
  auto num = [](double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.9g", v);
    return std::string(buf);
  };
  auto flag = [](bool b) { return std::string(b ? "true" : "false"); };
  m["embedding_model"] = o.embedding_model;
  m["segmentation_model"] = o.segmentation_model;
  m["early_commit_sec"] = num(o.early_commit_sec);
  m["early_commit_guard_sec"] = num(o.early_commit_guard_sec);
  m["early_commit_quiet_db"] = num(o.early_commit_quiet_db);
  m["early_commit_quiet_rel"] = num(o.early_commit_quiet_rel);
  m["early_commit_force_factor"] = num(o.early_commit_force_factor);
  m["pause_change_threshold"] = num(o.dia.pause_change_threshold);
  m["vad_threshold"] = num(o.vad_threshold);
  m["vad_min_silence"] = num(o.vad_min_silence);
  m["vad_min_speech"] = num(o.vad_min_speech);
  m["speech_pad_sec"] = num(o.speech_pad_sec);
  m["asr_lead_pad_sec"] = num(o.asr_lead_pad_sec);
  m["punctuation"] = o.punctuation == 2 ? "model" : (o.punctuation == 1 ? "rule" : "off");
  m["punct_model"] = o.punct_model;
  m["dictionary"] = o.dictionary;
  m["hotwords_score"] = num(o.hotwords_score);
  m["max_active_paths"] = num(o.max_active_paths);
  m["emit_partials"] = flag(o.emit_partials);
  m["partial_interval_sec"] = num(o.partial_interval_sec);
  m["partial_clock"] = o.partial_stream_clock ? "stream" : "wall";
  m["partial_max_duty"] = num(o.partial_max_duty);
  m["short_text_min_logprob"] = o.short_text_min_logprob >= 0.0 ? "none" : num(o.short_text_min_logprob);
  m["short_text_max_chars"] = num(o.short_text_max_chars);
  m["sentence_commit"] = flag(o.sentence_commit);
  m["turn_commit"] = flag(o.turn_commit);
  m["asr_unit"] = o.segment_decode ? "segment" : "piece";
  m["numerals"] = o.numerals_digits ? "digits" : "kanji";
  m["punct_cut_end_threshold"] = num(o.punct_cut_end_threshold);
  m["relabel_on_flush"] = flag(o.relabel_on_flush);
  m["relabel_threshold"] = num(o.dia.relabel_threshold);
  m["relabel_center"] = flag(o.dia.relabel_center);
  m["relabel_center_threshold"] = num(o.dia.relabel_center_threshold);
  m["live_center"] = flag(o.dia.live_center);
  m["live_center_threshold"] = num(o.dia.live_center_threshold);
  m["live_center_sticky"] = num(o.dia.live_center_sticky);
  m["live_center_min_pieces"] = num(o.dia.live_center_min_pieces);
  m["relabel_micro_threshold"] = num(o.dia.relabel_micro_threshold);
  m["relabel_min_cluster_sec"] = num(o.dia.relabel_min_cluster_sec);
  m["live_relabel_sec"] = num(o.dia.live_relabel_sec);
  m["asr_split_shift_sec"] = num(o.asr_split_shift_sec);
  m["turn_commit_window_sec"] = num(o.turn_commit_window_sec);
  m["turn_commit_threshold"] = num(o.turn_commit_threshold);
  m["turn_commit_pause_sec"] = num(o.turn_commit_pause_sec);
  m["turn_commit_guard_sec"] = num(o.turn_commit_guard_sec);
  m["sentence_commit_min_sec"] = num(o.sentence_commit_min_sec);
  m["sentence_commit_gap_sec"] = num(o.sentence_commit_gap_sec);
  m["sentence_commit_guard_sec"] = num(o.sentence_commit_guard_sec);
  m["sentence_commit_logodds"] = num(o.sentence_commit_logodds);
  m["sentence_commit_min_evidence"] = num(o.sentence_commit_min_evidence);
  m["similarity_threshold"] = num(o.dia.similarity_threshold);
  m["sticky_similarity"] = num(o.dia.sticky_similarity);
  m["change_threshold"] = num(o.dia.change_threshold);
  m["change_detection"] = flag(o.dia.change_detection);
  m["seg_overlap"] = flag(o.dia.seg_overlap);
  m["seg_aizuchi"] = flag(o.dia.seg_aizuchi);
  m["speaker_gap_seconds"] = num(o.dia.speaker_gap_seconds);
  m["sticky_max_sec"] = num(o.dia.sticky_max_sec);
  m["trim_silence_db"] = num(o.dia.trim_silence_db);
  m["soft_cap"] = num(o.dia.soft_cap);
  m["speaker_memory"] = num(o.dia.speaker_memory);
  m["change_window_sec"] = num(o.dia.change_window_sec);
  m["change_hop_sec"] = num(o.dia.change_hop_sec);
  m["min_piece_sec"] = num(o.dia.min_piece_sec);
  m["change_cut"] = o.dia.change_cut;
  m["change_snap_pause_sec"] = num(o.dia.change_snap_pause_sec);
  m["change_snap_db"] = num(o.dia.change_snap_db);
  m["absorb_backchannel"] = flag(o.turns.absorb_backchannel);
  m["backchannel_seconds"] = num(o.turns.backchannel_seconds);
  m["max_gap_seconds"] = num(o.turns.max_gap_seconds);
  m["max_turn_seconds"] = num(o.turns.max_turn_seconds);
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

}  // namespace

struct Engine::Impl {
  /* AsrConfig strings read from config=<json> (config points into these) */
  std::map<std::string, std::string> owned_config;
#if SHERPA_EMBED_ASR_HAS_SHERPA
  const SherpaOnnxVoiceActivityDetector* vad = nullptr;
  const SherpaOnnxOfflineRecognizer* recognizer = nullptr;
#endif
  AsrConfig config{};
  EngineOptionsNative opt;
  std::string root, model_dir, vad_path, encoder, decoder, joiner, tokens, provider, provider_used;
  PcmRingNative ring;
  int64_t buffer_start = 0;
  int64_t vad_fed = 0;
  int64_t committed = 0;
  int64_t last_commit_try = 0;
  int64_t early_commits = 0;
  int64_t sentence_commits = 0;
  int64_t turn_commits = 0;
  int64_t last_turn_try = 0;
  int64_t turn_checked = 0;
  int64_t preroll_from = -1; /* pause start before the last turn cut */
  int64_t last_partial_sample = 0;
  double partial_cost = 0.0; /* wall of the last partial decode */
  /* latest partial decode: origin sample + (char, start sec) */
  int64_t partial_origin = -1;
  std::u32string partial_chars;
  std::vector<float> partial_times;
  bool speech_started = false;
  double partial_t0 = 0.0;
  std::chrono::steady_clock::time_point partial_clock{};
  float rtf_warn = 1.2f;
  SpeakerTurnMergerNative merger;
  PunctModelNative punct;
  TermDictionaryNative dictionary;
  std::string hotwords;
};

Engine::~Engine() {
  if (polish_) {
    polish_->Shutdown();
    polish_.reset();
  }
#if SHERPA_EMBED_ASR_HAS_SHERPA
  if (impl_) {
    if (impl_->vad) SherpaOnnxDestroyVoiceActivityDetector(impl_->vad);
    if (impl_->recognizer) SherpaOnnxDestroyOfflineRecognizer(impl_->recognizer);
  }
#endif
}

void Engine::Emit(const AsrEvent& event) {
  std::lock_guard<std::mutex> lock(emit_mu_);
  if (callback_) callback_(&event, user_data_);
}

double Engine::Rtf() const {
  return stats_.audio_sec_total <= 0.0 ? 0.0 : stats_.wall_sec_total / stats_.audio_sec_total;
}

void Engine::SetCallback(AsrEventCallback callback, void* user_data) {
  callback_ = callback;
  user_data_ = user_data;
}

bool Engine::Init(const AsrConfig& config_in, const char* options_in) {
  impl_ = std::make_unique<Impl>();
  PreparedConfig prep;
  if (!PrepareConfig(config_in, options_in, &prep)) {
    last_error_ = prep.error;
    return false;
  }
  impl_->owned_config = std::move(prep.owned);
  impl_->config = prep.cfg;
  ApplyOwnedStrings(impl_->owned_config, &impl_->config);
  const AsrConfig& config = impl_->config;
  const char* options = prep.options.c_str();
  std::string unknown;
  ParseOptions(options, &impl_->opt, &unknown);
  /* Relative paths resolve against the install root, not the host cwd. */
  impl_->root = DiscoverInstallRoot(impl_->opt.root);
  auto R = [&](const std::string& p) { return ResolveUnder(impl_->root, p); };
  impl_->model_dir = R(config.model_dir ? config.model_dir : SchemaDefault("model_dir").c_str());
  impl_->vad_path = R(config.vad_model_path ? config.vad_model_path : SchemaDefault("vad_model_path").c_str());
  impl_->opt.embedding_model = R(impl_->opt.embedding_model);
  impl_->opt.segmentation_model = R(impl_->opt.segmentation_model);
  impl_->opt.punct_model = R(impl_->opt.punct_model);
  impl_->encoder = config.encoder_path ? R(config.encoder_path)
                                       : JoinPath(impl_->model_dir, SchemaDefault("encoder"));
  impl_->decoder = config.decoder_path ? R(config.decoder_path)
                                       : JoinPath(impl_->model_dir, SchemaDefault("decoder"));
  impl_->joiner = config.joiner_path ? R(config.joiner_path)
                                     : JoinPath(impl_->model_dir, SchemaDefault("joiner"));
  impl_->tokens = config.tokens_path ? R(config.tokens_path) : JoinPath(impl_->model_dir, SchemaDefault("tokens"));
  impl_->provider = (config.provider && config.provider[0] != '\0') ? config.provider : kDefaultProvider;
  impl_->rtf_warn = config.rtf_warn_threshold > 0.f ? config.rtf_warn_threshold : 1.2f;
  const float max_speech = config.max_speech_sec > 0.f ? config.max_speech_sec : 20.f;
  impl_->ring.SetCapacity(static_cast<int64_t>(
      (max_speech + 2.0 * impl_->opt.speech_pad_sec + 2.0) * kSampleRate));
  impl_->merger = SpeakerTurnMergerNative(impl_->opt.turns);

  if (!FileExists(impl_->vad_path)) {
    last_error_ = "VAD model not found: " + impl_->vad_path +
                  " (install root: " + (impl_->root.empty() ? std::string("cwd") : impl_->root) + ")";
    return false;
  }
  if (!FileExists(impl_->encoder) || !FileExists(impl_->decoder) || !FileExists(impl_->joiner) ||
      !FileExists(impl_->tokens)) {
    last_error_ = "ASR model files missing under " + impl_->model_dir +
                  " (run scripts/fetch_models.sh or scripts/windows/fetch_models.ps1)";
    return false;
  }
  std::string warn;
  if (impl_->opt.punctuation == 2) {
    std::string perr;
    if (!impl_->punct.Load(impl_->opt.punct_model, &perr)) warn += "punct_model_missing: " + perr + "; ";
    impl_->punct.cut_end_threshold = impl_->opt.punct_cut_end_threshold;
    impl_->punct.loglinear_params.cut_end_threshold = impl_->opt.punct_cut_end_threshold;
  }
  if (!impl_->opt.dictionary.empty()) {
    std::string derr;
    if (!impl_->dictionary.Load(R(impl_->opt.dictionary), &derr)) {
      warn += "dictionary_failed: " + derr + "; ";
    } else if (impl_->opt.hotwords_score > 0.f) {
      impl_->hotwords = impl_->dictionary.Hotwords(LoadTokenChars(impl_->tokens), impl_->opt.hotwords_score);
    }
  }
  if (config.enable_diarization) {
    DiarizationOptions dopt = impl_->opt.dia;
    dopt.max_speakers = config.max_speakers;
    dopt.sample_rate = kSampleRate;
    dopt.embedding_model = impl_->opt.embedding_model;
    dopt.segmentation_model = impl_->opt.segmentation_model;
    diarizer_ = std::make_unique<OnlineSpeakerClusterer>(dopt);
    diarizer_->LoadModels(&warn);
  } else {
    diarizer_.reset();
  }

#if !SHERPA_EMBED_ASR_HAS_SHERPA
  last_error_ = "Built without sherpa-onnx (SHERPA_EMBED_ASR_HAS_SHERPA=0). "
                "Install sherpa-onnx C API and rebuild, or use the Python harness.";
  return false;
#else
  auto try_create = [&](const std::string& provider) -> bool {
    SherpaOnnxVadModelConfig vad_config;
    memset(&vad_config, 0, sizeof(vad_config));
    vad_config.silero_vad.model = impl_->vad_path.c_str();
    vad_config.silero_vad.threshold = impl_->opt.vad_threshold;
    vad_config.silero_vad.min_silence_duration = impl_->opt.vad_min_silence;
    vad_config.silero_vad.min_speech_duration = impl_->opt.vad_min_speech;
    vad_config.silero_vad.max_speech_duration = max_speech;
    vad_config.silero_vad.window_size = kVadWindow;
    vad_config.sample_rate = kSampleRate;
    vad_config.num_threads = 1;
    vad_config.debug = config.debug ? 1 : 0;
    vad_config.provider = "cpu";
    if (impl_->vad) SherpaOnnxDestroyVoiceActivityDetector(impl_->vad);
    impl_->vad = SherpaOnnxCreateVoiceActivityDetector(
        &vad_config, std::max(30.f, max_speech + 10.f));
    if (!impl_->vad) {
      last_error_ = "Failed to create Silero VAD";
      return false;
    }
    SherpaOnnxOfflineRecognizerConfig asr_config;
    memset(&asr_config, 0, sizeof(asr_config));
    asr_config.model_config.transducer.encoder = impl_->encoder.c_str();
    asr_config.model_config.transducer.decoder = impl_->decoder.c_str();
    asr_config.model_config.transducer.joiner = impl_->joiner.c_str();
    asr_config.model_config.tokens = impl_->tokens.c_str();
    asr_config.model_config.num_threads = config.num_threads_asr > 0 ? config.num_threads_asr : 2;
    asr_config.model_config.debug = config.debug ? 1 : 0;
    asr_config.model_config.provider = provider.c_str();
    asr_config.decoding_method = impl_->hotwords.empty() ? "greedy_search" : "modified_beam_search";
    asr_config.max_active_paths = std::max<int32_t>(1, impl_->opt.max_active_paths);
    asr_config.hotwords_score = impl_->opt.hotwords_score;
    asr_config.feat_config.sample_rate = kSampleRate;
    asr_config.feat_config.feature_dim = 80;
    if (impl_->recognizer) SherpaOnnxDestroyOfflineRecognizer(impl_->recognizer);
    impl_->recognizer = SherpaOnnxCreateOfflineRecognizer(&asr_config);
    if (!impl_->recognizer) {
      last_error_ = "Failed to create OfflineRecognizer with provider=" + provider;
      return false;
    }
    return true;
  };
  const std::string base = ProviderBase(impl_->provider);
  if (!try_create(impl_->provider)) {
    if (base != "openvino") return false;
    stats_.fell_back_to_cpu = true;
    if (!try_create("cpu")) return false;
    impl_->provider_used = "cpu";
    last_error_.clear();
  } else {
    impl_->provider_used = impl_->provider;
  }
  stats_.provider_used = impl_->provider_used;
  if (!unknown.empty()) last_error_ = "unknown options ignored: " + unknown;
  if (!warn.empty()) last_error_ += (last_error_.empty() ? "" : " | ") + warn;

  if (config.polish_level != ASR_POLISH_OFF && PolishAssetsAvailable()) {
    polish_ = std::make_unique<PolishRuntime>();
    if (!polish_->Init(this)) polish_.reset();
  }
  AsrEvent ready{};
  ready.type = ASR_EVENT_METRICS;
  ready.provider_used = impl_->provider_used.c_str();
  ready.fell_back_to_cpu = stats_.fell_back_to_cpu ? 1 : 0;
  ready.text = "engine_ready";
  ready.turn_index = -1;
  ready.speaker_count = diarizer_ ? diarizer_->SpeakerCount() : 0;
  ready.raw_text = warn.c_str();
  Emit(ready);
  return true;
#endif
}

bool Engine::RequestPolish(AsrPolishLevel level,
                           const char* text,
                           double t0_sec,
                           double t1_sec) {
  if (!text || level == ASR_POLISH_OFF) {
    return false;
  }
  if (!polish_) {
    if (!PolishAssetsAvailable()) {
      return false;
    }
    polish_ = std::make_unique<PolishRuntime>();
    if (!polish_->Init(this)) {
      polish_.reset();
      return false;
    }
  }
  return polish_->Enqueue(level, text, t0_sec, t1_sec);
}

void Engine::EmitPolished(AsrPolishLevel level,
                          const std::string& text,
                          const std::string& /*original*/,
                          double t0_sec,
                          double t1_sec,
                          const std::string& error) {
  AsrEvent ev{};
  std::lock_guard<std::mutex> lock(emit_mu_);
  last_polish_text_ = error.empty() ? text : text;
  (void)level;
  ev.type = ASR_EVENT_POLISHED;
  ev.text = last_polish_text_.c_str();
  ev.t0_sec = t0_sec;
  ev.t1_sec = t1_sec;
  ev.turn_index = -1;
  if (callback_) {
    callback_(&ev, user_data_);
  }
}

void Engine::SetDiarizationSoftCap(int32_t max_prototypes) {
  if (!diarizer_) {
    DiarizationOptions dopt;
    dopt.sample_rate = kSampleRate;
    diarizer_ = std::make_unique<OnlineSpeakerClusterer>(dopt);
  }
  diarizer_->SetSoftCap(max_prototypes);
}

int32_t Engine::DiarizationSpeakerCount() const { return diarizer_ ? diarizer_->SpeakerCount() : 0; }

std::string Engine::RunAsr(const float* audio, int32_t n, double* wall_sec,
                           std::vector<float>* char_times) {
#if !SHERPA_EMBED_ASR_HAS_SHERPA
  (void)audio;
  (void)n;
  (void)char_times;
  *wall_sec = 0.0;
  return {};
#else
  /* Zipformer front-end rejects < ~7 fbank frames: pad with silence. */
  const int32_t min_len = static_cast<int32_t>(0.3 * kSampleRate);
  std::vector<float> padded;
  if (n < min_len) {
    padded.assign(audio, audio + n);
    padded.resize(static_cast<size_t>(min_len), 0.f);
    audio = padded.data();
    n = min_len;
  }
  const int32_t lead_n =
      static_cast<int32_t>(impl_->opt.asr_lead_pad_sec * kSampleRate + 0.5);
  const float lead_sec = static_cast<float>(lead_n) / static_cast<float>(kSampleRate);
  std::vector<float> lead_padded;
  if (lead_n > 0) {
    lead_padded.assign(static_cast<size_t>(lead_n), 0.f);
    lead_padded.insert(lead_padded.end(), audio, audio + n);
    audio = lead_padded.data();
    n += lead_n;
  }
  const auto w0 = std::chrono::steady_clock::now();
  const SherpaOnnxOfflineStream* stream =
      impl_->hotwords.empty()
          ? SherpaOnnxCreateOfflineStream(impl_->recognizer)
          : SherpaOnnxCreateOfflineStreamWithHotwords(impl_->recognizer, impl_->hotwords.c_str());
  SherpaOnnxAcceptWaveformOffline(stream, kSampleRate, audio, n);
  SherpaOnnxDecodeOfflineStream(impl_->recognizer, stream);
  const SherpaOnnxOfflineRecognizerResult* r = SherpaOnnxGetOfflineStreamResult(stream);
  std::string text = (r && r->text) ? r->text : "";
  bool dropped = false;
#if defined(SHERPA_EMBED_ASR_HAS_YS_LOG_PROBS)
  if (r && r->ys_log_probs && r->count > 0 && impl_->opt.short_text_min_logprob < 0.0 &&
      static_cast<int32_t>(PlainChars(text).size()) <= impl_->opt.short_text_max_chars &&
      !PlainChars(text).empty()) {
    double sum = 0.0;
    for (int32_t i = 0; i < r->count; ++i) sum += r->ys_log_probs[i];
    if (sum / r->count < impl_->opt.short_text_min_logprob) {
      text.clear(); /* noise heard as a short word */
      dropped = true;
    }
  }
#endif
  if (char_times && !dropped && r && r->timestamps && r->tokens_arr) {
    std::vector<std::string> toks;
    std::vector<float> ts;
    for (int32_t i = 0; i < r->count; ++i) {
      toks.emplace_back(r->tokens_arr[i] ? r->tokens_arr[i] : "");
      ts.push_back(std::max(0.f, r->timestamps[i] - lead_sec));
    }
    *char_times = CharStartTimes(toks, ts);
  }
  SherpaOnnxDestroyOfflineRecognizerResult(r);
  SherpaOnnxDestroyOfflineStream(stream);
  *wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
  return text;
#endif
}

void Engine::DecodePartial(const std::vector<float>& pcm, double t0, double t1, int64_t origin) {
  if (pcm.empty()) return;
  double wall = 0.0;
  std::vector<float> times;
  const std::string text = RunAsr(pcm.data(), static_cast<int32_t>(pcm.size()), &wall, &times);
  /* tokens for sentence commit (python _run_asr_tokens / _set_partial_tokens) */
  std::u32string chars = PlainChars(text);
  if (!times.empty() && chars.size() == times.size()) {
    impl_->partial_origin = origin;
    impl_->partial_chars = std::move(chars);
    impl_->partial_times = std::move(times);
  } else {
    impl_->partial_origin = -1;
  }
  impl_->partial_cost = wall;
  const double audio_sec = static_cast<double>(pcm.size()) / kSampleRate;
  const std::string shown = impl_->opt.numerals_digits ? ConvertNumerals(text) : text;
  AsrEvent ev{};
  ev.type = ASR_EVENT_PARTIAL;
  ev.text = shown.c_str();
  ev.t0_sec = t0;
  ev.t1_sec = t1;
  ev.audio_sec = audio_sec;
  ev.wall_sec = wall;
  ev.rtf = audio_sec > 0 ? wall / audio_sec : 0.0;
  ev.provider_used = impl_->provider_used.c_str();
  ev.turn_index = -1;
  Emit(ev);
}

void Engine::EmitTurns(const std::vector<TurnEventNative>& evs) {
  for (const auto& t : evs) {
    AsrEvent ev{};
    ev.type = ASR_EVENT_TURN;
    ev.text = t.kind.c_str();
    ev.raw_text = t.turn.text.c_str();
    ev.spk_id = t.turn.speaker.c_str();
    ev.t0_sec = ev.speech_t0_sec = t.turn.start;
    ev.t1_sec = ev.speech_t1_sec = t.turn.end;
    ev.turn_index = t.index;
    ev.overlapped = t.turn.overlapped ? 1 : 0;
    ev.backchannel = t.turn.backchannel ? 1 : 0;
    ev.speaker_count = DiarizationSpeakerCount();
    Emit(ev);
  }
}

void Engine::EmitFinal(const float* audio, int32_t n, double t0, double t1, double speech_t0,
                       double speech_t1, const std::string& spk,
                       const std::vector<OverlapRange>& overlaps, double base_t0,
                       int32_t speaker_count, const Decoded* pre, bool cut_end) {
  double wall = 0.0;
  std::vector<float> times;
  std::string raw;
  if (pre) {
    raw = pre->text;
    times = pre->times;
    wall = pre->wall;
  } else {
    raw = RunAsr(audio, n, &wall, &times);
  }
  std::string text;
  /* Same order as python _postprocess_text. */
  const TermDictionaryNative& dict = impl_->dictionary;
  if (impl_->opt.punctuation == 2 && impl_->punct.Loaded()) text = dict.Apply(impl_->punct.Punctuate(raw, times, cut_end));
  else if (impl_->opt.punctuation >= 1 && !cut_end) text = PunctuateRule(dict.Apply(raw));
  else text = dict.Apply(TrimAscii(raw));
  if (impl_->opt.numerals_digits) text = ConvertNumerals(text);
  const double audio_sec = static_cast<double>(n) / kSampleRate;
  stats_.audio_sec_total += audio_sec;
  stats_.wall_sec_total += wall;
  stats_.last_rtf = audio_sec > 0 ? wall / audio_sec : 0.0;
  /* python _emit_final: nothing heard (or noise dropped) → no empty final */
  if (TrimAscii(raw).empty()) return;
  ++stats_.segment_count;

  /* overlap ranges in absolute seconds, clipped to the speech span */
  std::vector<std::pair<double, double>> ov_t;
  std::vector<const OverlapRange*> ov_p;
  for (const auto& o : overlaps) {
    const double a = std::max(base_t0 + static_cast<double>(o.start) / kSampleRate, speech_t0);
    const double b = std::min(base_t0 + static_cast<double>(o.end) / kSampleRate, speech_t1);
    if (b > a) {
      ov_t.emplace_back(a, b);
      ov_p.push_back(&o);
    }
  }
  const double bc_sec = impl_->opt.turns.backchannel_seconds;
  const double sp = speech_t1 - speech_t0;
  const std::string stripped = TrimAscii(text);
  const bool bc = diarizer_ && sp <= 2.0 * bc_sec &&
                  ((!stripped.empty() && IsPureBackchannelText(stripped)) ||
                   (sp <= bc_sec && Utf8Length(stripped) <= 4));

  AsrEvent ev{};
  ev.type = ASR_EVENT_FINAL;
  ev.text = text.c_str();
  ev.raw_text = raw.c_str();
  ev.spk_id = diarizer_ ? spk.c_str() : nullptr;
  ev.t0_sec = t0;
  ev.t1_sec = t1;
  ev.speech_t0_sec = speech_t0;
  ev.speech_t1_sec = speech_t1;
  ev.rtf = stats_.last_rtf;
  ev.audio_sec = audio_sec;
  ev.wall_sec = wall;
  ev.provider_used = impl_->provider_used.c_str();
  ev.fell_back_to_cpu = stats_.fell_back_to_cpu ? 1 : 0;
  ev.turn_index = -1;
  ev.speaker_count = speaker_count;
  ev.overlapped = ov_t.empty() ? 0 : 1;
  ev.backchannel = bc ? 1 : 0;
  /* Phase 19: absolute char times (python _char_stamps) */
  std::vector<double> abs_times;
  TranscriptSegmentNative tseg;
  {
    const std::u32string plain = PlainChars(raw);
    if (!times.empty() && plain.size() == times.size()) {
      abs_times.reserve(times.size());
      for (size_t i = 0; i < times.size(); ++i) {
        abs_times.push_back(t0 + static_cast<double>(times[i]));
        tseg.chars.emplace_back(U32ToUtf8(plain.substr(i, 1)), abs_times.back());
      }
    }
  }
  ev.char_times = abs_times.empty() ? nullptr : abs_times.data();
  ev.char_count = static_cast<int32_t>(abs_times.size());
  tseg.start = speech_t0;
  tseg.end = speech_t1;
  tseg.text = text;
  tseg.speaker_live = diarizer_ ? spk : std::string();
  tseg.overlapped = !ov_t.empty();
  tseg.backchannel = bc;
  transcript_.AddFinal(std::move(tseg));
  Emit(ev);

  if (diarizer_) {
    AsrEvent se = ev;
    se.type = ASR_EVENT_SPEAKER;
    se.t0_sec = speech_t0;
    se.t1_sec = speech_t1;
    se.raw_text = nullptr;
    Emit(se);
    for (size_t i = 0; i < ov_t.size(); ++i) {
      AsrEvent oe{};
      oe.type = ASR_EVENT_OVERLAP;
      oe.spk_id = ov_p[i]->speaker.c_str();
      oe.other_spk_id = spk.c_str();
      oe.t0_sec = oe.speech_t0_sec = ov_t[i].first;
      oe.t1_sec = oe.speech_t1_sec = ov_t[i].second;
      oe.backchannel = (ov_t[i].second - ov_t[i].first) <= bc_sec ? 1 : 0;
      oe.turn_index = -1;
      oe.speaker_count = speaker_count;
      Emit(oe);
    }
    SegmentNative seg{speech_t0, speech_t1, text, spk, !ov_t.empty(), bc};
    EmitTurns(impl_->merger.Add(seg));
  }
  if (impl_->config.polish_level != ASR_POLISH_OFF && !raw.empty())
    RequestPolish(impl_->config.polish_level, text.c_str(), t0, t1);

  AsrEvent m{};
  m.type = ASR_EVENT_METRICS;
  m.rtf = Rtf();
  m.audio_sec = stats_.audio_sec_total;
  m.wall_sec = stats_.wall_sec_total;
  m.provider_used = impl_->provider_used.c_str();
  m.fell_back_to_cpu = stats_.fell_back_to_cpu ? 1 : 0;
  m.text = Rtf() > impl_->rtf_warn ? "rtf_warn" : "rtf_ok";
  m.turn_index = -1;
  m.speaker_count = DiarizationSpeakerCount();
  Emit(m);
}

void Engine::FinalizeAudio(const std::vector<float>& audio, double audio_t0, double speech_t0,
                           double speech_t1, bool cut_end) {
  if (audio.empty()) return;
  const double sr = kSampleRate;
  const int32_t n = static_cast<int32_t>(audio.size());
  int32_t c0 = std::min(n, std::max(0, static_cast<int32_t>(std::lround((speech_t0 - audio_t0) * sr))));
  int32_t c1 = std::min(n, std::max(c0, static_cast<int32_t>(std::lround((speech_t1 - audio_t0) * sr))));
  if (c1 <= c0) {
    c0 = 0;
    c1 = n;
  }
  struct P {
    int32_t lo, hi, s_lo, s_hi;
    std::string spk;
    std::vector<OverlapRange> ovs;
  };
  std::vector<P> pieces;
  int32_t count = 0;
  if (diarizer_) {
    const double t_core = audio_t0 + c0 / sr;
    const auto labeled = diarizer_->LabelSegment(audio.data() + c0, c1 - c0, t_core);
    count = diarizer_->SpeakerCount();
    for (size_t k = 0; k < labeled.size(); ++k) {
      const auto& p = labeled[k];
      int32_t sa = p.speech_start, sb = p.speech_end;
      if (sa < 0 || sb <= sa) {
        sa = p.start;
        sb = p.end;
      }
      P q;
      q.lo = k == 0 ? 0 : c0 + p.start;
      q.hi = k + 1 == labeled.size() ? n : c0 + p.end;
      q.s_lo = c0 + sa;
      q.s_hi = c0 + sb;
      q.spk = p.speaker;
      for (const auto& o : p.overlaps) q.ovs.push_back({c0 + o.start, c0 + o.end, o.speaker});
      pieces.push_back(std::move(q));
    }
  }
  if (pieces.empty()) pieces.push_back({0, n, c0, c1, std::string(), {}});
  /* Phase 17 (python _split_segment): decode the utterance once and give
   * each piece the characters whose start time falls inside it. */
  std::vector<Decoded> split;
  if (impl_->opt.segment_decode && pieces.size() > 1) {
    Decoded whole;
    whole.text = RunAsr(audio.data(), n, &whole.wall, &whole.times);
    if (whole.text.empty() || !whole.times.empty()) {
      split.resize(pieces.size());
      std::vector<std::u32string> texts(pieces.size());
      size_t k = 0, ti = 0;
      for (char32_t ch : Utf8ToU32(whole.text)) {
        if (IsPunctOrSpace(ch)) {
          texts[k].push_back(ch);
          continue;
        }
        const double t = ti < whole.times.size() ? static_cast<double>(whole.times[ti]) : pieces.back().hi / sr;
        ++ti;
        while (k + 1 < pieces.size() && t + impl_->opt.asr_split_shift_sec >= pieces[k].hi / sr) ++k;
        texts[k].push_back(ch);
        split[k].times.push_back(static_cast<float>(t - pieces[k].lo / sr));
      }
      double total = 0.0;
      for (const auto& p : pieces) total += std::max(1, p.hi - p.lo);
      for (size_t i = 0; i < pieces.size(); ++i) {
        std::u32string& u = texts[i];
        size_t a = 0, b = u.size();
        while (a < b && (u[a] == ' ' || u[a] == '\t' || u[a] == '\n' || u[a] == '\r' || u[a] == 0x3000)) ++a;
        while (b > a && (u[b - 1] == ' ' || u[b - 1] == '\t' || u[b - 1] == '\n' || u[b - 1] == '\r' ||
                         u[b - 1] == 0x3000))
          --b;
        split[i].text = U32ToUtf8(u.substr(a, b - a));
        split[i].wall = whole.wall * std::max(1, pieces[i].hi - pieces[i].lo) / total;
      }
    }
  }
  /* Phase 19 (python _label_job): periodic re-clustering → live prototypes */
  std::vector<RelabelSegment> live;
  const bool relabeled = diarizer_ && diarizer_->MaybeLiveRelabel(audio_t0 + c1 / sr, &live);
  for (size_t i = 0; i < pieces.size(); ++i) {
    const auto& p = pieces[i];
    EmitFinal(audio.data() + p.lo, p.hi - p.lo, audio_t0 + p.lo / sr, audio_t0 + p.hi / sr,
              audio_t0 + p.s_lo / sr, audio_t0 + p.s_hi / sr, p.spk, p.ovs, audio_t0, count,
              split.empty() ? nullptr : &split[i], cut_end || i + 1 < pieces.size());
  }
  if (relabeled) EmitRelabel(live, false);
}

void Engine::FinalizeSpan(int64_t core_start, int64_t core_end, int64_t pad_start,
                          int64_t pad_end, const std::vector<float>* fallback, bool cut_end) {
  const double sr = kSampleRate;
  std::vector<float> audio = impl_->ring.Slice(pad_start, pad_end);
  if ((impl_->ring.Start() > core_start || audio.empty()) && fallback) {
    audio = *fallback;
    pad_start = core_start;
    core_end = core_start + static_cast<int64_t>(audio.size());
  } else {
    pad_start = std::max(pad_start, impl_->ring.Start());
  }
  FinalizeAudio(audio, pad_start / sr, core_start / sr,
                std::min(core_end, pad_start + static_cast<int64_t>(audio.size())) / sr, cut_end);
}

void Engine::MaybeEarlyCommit(int64_t end) {
  const double limit = impl_->opt.early_commit_sec;
  if (limit <= 0) return;
  const double sr = kSampleRate;
  const int64_t start = std::max(impl_->buffer_start, impl_->committed);
  if (end - start < static_cast<int64_t>(limit * sr)) return;
  if (end - impl_->last_commit_try < static_cast<int64_t>(0.25 * sr)) return;
  impl_->last_commit_try = end;
  const int64_t guard = static_cast<int64_t>(impl_->opt.early_commit_guard_sec * sr);
  const int64_t lo = start + static_cast<int64_t>(2.0 * sr);
  const int64_t hi = end - guard;
  if (hi - lo < static_cast<int64_t>(0.2 * sr)) return;
  const std::vector<float> audio = impl_->ring.Slice(lo, hi);
  const int32_t frame = static_cast<int32_t>(0.02 * sr);
  const int32_t nf = static_cast<int32_t>(audio.size()) / frame;
  if (nf < 8) return;
  std::vector<double> db(static_cast<size_t>(nf));
  for (int32_t f = 0; f < nf; ++f) {
    double s = 0.0;
    for (int32_t i = 0; i < frame; ++i) {
      const double x = audio[static_cast<size_t>(f) * frame + i];
      s += x * x;
    }
    db[static_cast<size_t>(f)] = 10.0 * std::log10(s / frame + 1e-10);
  }
  /* np.convolve(db, ones(w)/w, "same") */
  const int32_t w = std::max(1, static_cast<int32_t>(std::lround(0.12 / 0.02)));
  std::vector<double> sm(static_cast<size_t>(nf), 0.0);
  /* numpy "same" keeps full-conv indices [(w-1)/2, ...): frame i averages
   * db[i - (w-1-(w-1)/2) .. i + (w-1)/2]. */
  const int32_t off = (w - 1) - (w - 1) / 2;
  for (int32_t i = 0; i < nf; ++i) {
    double acc = 0.0;
    for (int32_t k = 0; k < w; ++k) {
      const int32_t j = i - off + k;
      if (j >= 0 && j < nf) acc += db[static_cast<size_t>(j)];
    }
    sm[static_cast<size_t>(i)] = acc / w;
  }
  const int32_t kmin = static_cast<int32_t>(std::min_element(sm.begin(), sm.end()) - sm.begin());
  std::vector<double> sorted = db;
  std::sort(sorted.begin(), sorted.end());
  /* numpy.percentile (linear interpolation) */
  auto pct = [&](double q) {
    const double ps = q * (nf - 1);
    const size_t i0 = static_cast<size_t>(std::floor(ps));
    const size_t i1 = std::min(sorted.size() - 1, i0 + 1);
    return sorted[i0] + (sorted[i1] - sorted[i0]) * (ps - static_cast<double>(i0));
  };
  const double p90 = pct(0.9);
  double depth = impl_->opt.early_commit_quiet_db;
  if (impl_->opt.early_commit_quiet_rel > 0)
    depth = std::min(depth, impl_->opt.early_commit_quiet_rel * (p90 - pct(0.05)));
  const bool quiet = sm[static_cast<size_t>(kmin)] < p90 - depth;
  const double factor = impl_->opt.early_commit_force_factor;
  const bool forced = factor > 0 && end - start >= static_cast<int64_t>(factor * limit * sr);
  if (!quiet && !forced) return;
  const int64_t cut = lo + static_cast<int64_t>(kmin) * frame + frame / 2;
  FinalizeSpan(start, cut, TakePreroll(start), cut, nullptr, true);
  impl_->committed = cut;
  impl_->buffer_start = cut;
  impl_->partial_t0 = cut / sr;
  ++impl_->early_commits;
}

int64_t Engine::TakePreroll(int64_t start) {
  const int64_t p = impl_->preroll_from;
  impl_->preroll_from = -1;
  return (p >= 0 && p <= start && start == impl_->committed) ? p : start;
}

void Engine::MaybeTurnCommit(int64_t end) {
  if (!impl_->opt.turn_commit || !diarizer_ || !diarizer_->EmbeddingLoaded()) return;
  const double sr = kSampleRate;
  const int64_t start = std::max(impl_->buffer_start, impl_->committed);
  const int64_t win = static_cast<int64_t>(impl_->opt.turn_commit_window_sec * sr);
  const int64_t guard = static_cast<int64_t>(impl_->opt.turn_commit_guard_sec * sr);
  if (end - start < 2 * win + guard) return;
  if (end - impl_->last_turn_try < static_cast<int64_t>(0.25 * sr)) return;
  impl_->last_turn_try = end;
  const std::vector<float> audio = impl_->ring.Slice(start, end);
  const int32_t n = static_cast<int32_t>(audio.size());
  int32_t checked = 0, p_lo = -1, p_hi = -1;
  const int64_t after = impl_->turn_checked - start;
  const int32_t cut = diarizer_->FindTurnCut(
      audio.data(), n, static_cast<int32_t>(win), static_cast<int32_t>(n - win - guard),
      static_cast<int32_t>(win), impl_->opt.turn_commit_threshold, impl_->opt.turn_commit_pause_sec,
      static_cast<int32_t>(std::max<int64_t>(after, std::numeric_limits<int32_t>::min())), &checked, &p_lo, &p_hi);
  impl_->turn_checked = start + checked;
  if (cut < 0) return;
  const int64_t abs_cut = start + cut;
  /* Head pads into the pause; the rest gets the pause as pre-roll. */
  FinalizeSpan(start, abs_cut, TakePreroll(start), std::max(abs_cut, start + p_hi), nullptr, true);
  impl_->preroll_from = std::min(abs_cut, start + p_lo);
  impl_->committed = abs_cut;
  impl_->buffer_start = abs_cut;
  impl_->partial_t0 = abs_cut / sr;
  impl_->partial_origin = -1;
  ++impl_->turn_commits;
}

void Engine::MaybeSentenceCommit(int64_t end) {
  if (!impl_->opt.sentence_commit || !impl_->punct.Loaded() || impl_->opt.punctuation != 2) return;
  if (impl_->partial_origin < 0 || impl_->partial_origin != impl_->buffer_start) return;
  const double sr = kSampleRate;
  const int64_t start = std::max(impl_->buffer_start, impl_->committed);
  if (end - start < static_cast<int64_t>(impl_->opt.sentence_commit_min_sec * sr)) return;
  const int64_t origin = impl_->partial_origin;
  const int64_t guard = static_cast<int64_t>(impl_->opt.sentence_commit_guard_sec * sr);
  const std::u32string& ch = impl_->partial_chars;
  const std::vector<float>& ts = impl_->partial_times;
  std::u32string text;
  int64_t best_lo = -1, best_hi = -1;
  for (size_t i = 0; i + 1 < ch.size(); ++i) {
    text.push_back(ch[i]);
    const double t_i = ts[i], t_n = ts[i + 1];
    if (t_n - t_i < impl_->opt.sentence_commit_gap_sec || text.size() < 4) continue;
    const int64_t lo = origin + static_cast<int64_t>((t_i + 0.10) * sr);
    const int64_t hi = origin + static_cast<int64_t>(t_n * sr);
    if (hi > end - guard || lo <= start) continue;
    int32_t evidence = 0;
    const double pe = impl_->punct.EndProb(text, &evidence);
    const double lo_p = std::log(std::max(pe, 1e-6) / std::max(1.0 - pe, 1e-6));
    if (evidence >= impl_->opt.sentence_commit_min_evidence && lo_p > impl_->opt.sentence_commit_logodds) {
      best_lo = lo;
      best_hi = hi;
    }
  }
  if (best_lo < 0) return;
  const std::vector<float> seg = impl_->ring.Slice(best_lo, best_hi);
  const int32_t frame = static_cast<int32_t>(0.02 * sr);
  int64_t cut = (best_lo + best_hi) / 2;
  if (static_cast<int32_t>(seg.size()) >= frame) {
    const int32_t nf = static_cast<int32_t>(seg.size()) / frame;
    int32_t kmin = 0;
    double emin = 0.0;
    for (int32_t f = 0; f < nf; ++f) {
      double s = 0.0;
      for (int32_t i = 0; i < frame; ++i) {
        const double x = seg[static_cast<size_t>(f) * frame + i];
        s += x * x;
      }
      if (f == 0 || s < emin) {
        emin = s;
        kmin = f;
      }
    }
    cut = best_lo + static_cast<int64_t>(kmin) * frame + frame / 2;
  }
  FinalizeSpan(start, cut, TakePreroll(start), cut, nullptr);
  impl_->committed = cut;
  impl_->buffer_start = cut;
  impl_->partial_t0 = cut / sr;
  impl_->partial_origin = -1;
  ++impl_->sentence_commits;
}

bool Engine::PushPcm(const float* samples, int32_t num_samples) {
  if (!impl_ || !samples || num_samples <= 0) {
    last_error_ = "PushPcm: invalid state or empty input";
    return false;
  }
#if !SHERPA_EMBED_ASR_HAS_SHERPA
  last_error_ = "Built without sherpa-onnx";
  return false;
#else
  if (!impl_->vad || !impl_->recognizer) {
    last_error_ = "Engine not initialized";
    return false;
  }
  const double sr = kSampleRate;
  impl_->ring.Append(samples, num_samples);
  const int64_t end = impl_->ring.End();
  while (impl_->vad_fed + kVadWindow <= end) {
    const std::vector<float> win = impl_->ring.Slice(impl_->vad_fed, impl_->vad_fed + kVadWindow);
    SherpaOnnxVoiceActivityDetectorAcceptWaveform(impl_->vad, win.data(), kVadWindow);
    if (!impl_->speech_started && SherpaOnnxVoiceActivityDetectorDetected(impl_->vad)) {
      impl_->speech_started = true;
      impl_->partial_t0 = impl_->vad_fed / sr;
      impl_->partial_clock = std::chrono::steady_clock::time_point{};
    }
    impl_->vad_fed += kVadWindow;
  }
  if (!impl_->speech_started) {
    const int64_t keep = std::max<int64_t>(10 * kVadWindow,
                                           static_cast<int64_t>((impl_->opt.speech_pad_sec + 0.5) * sr));
    impl_->buffer_start = std::max(impl_->buffer_start, end - keep);
  } else {
    MaybeEarlyCommit(end);
    MaybeTurnCommit(end);
  }
  if (impl_->speech_started && impl_->opt.emit_partials) {
    const auto now = std::chrono::steady_clock::now();
    const double interval = impl_->opt.partial_interval_sec;
    const double duty = impl_->opt.partial_max_duty;
    const double wait = (duty > 0.0 && duty < 1.0)
                            ? std::max(interval, impl_->partial_cost * (1.0 / duty - 1.0))
                            : interval;
    const bool due = impl_->opt.partial_stream_clock
                         ? end - impl_->last_partial_sample >= static_cast<int64_t>(interval * sr)
                         : std::chrono::duration<double>(now - impl_->partial_clock).count() > wait;
    if (due) {
      DecodePartial(impl_->ring.Slice(impl_->buffer_start, end), impl_->partial_t0, end / sr,
                    impl_->buffer_start);
      impl_->partial_clock = std::chrono::steady_clock::now(); /* after the decode */
      impl_->last_partial_sample = end;
    }
    MaybeSentenceCommit(end);
  }
  const int64_t pad = static_cast<int64_t>(impl_->opt.speech_pad_sec * sr);
  while (!SherpaOnnxVoiceActivityDetectorEmpty(impl_->vad)) {
    const SherpaOnnxSpeechSegment* seg = SherpaOnnxVoiceActivityDetectorFront(impl_->vad);
    std::vector<float> raw(seg->samples, seg->samples + seg->n);
    int64_t core_start = seg->start;
    const int64_t core_end = core_start + seg->n;
    SherpaOnnxDestroySpeechSegment(seg);
    SherpaOnnxVoiceActivityDetectorPop(impl_->vad);
    int64_t pad_start = std::max<int64_t>(0, core_start - pad);
    if (impl_->committed > core_start) {
      const int64_t skip = std::min<int64_t>(static_cast<int64_t>(raw.size()), impl_->committed - core_start);
      raw.erase(raw.begin(), raw.begin() + static_cast<std::ptrdiff_t>(skip));
      core_start = impl_->committed;
      pad_start = TakePreroll(core_start);
    }
    impl_->preroll_from = -1;
    if (core_end > core_start) FinalizeSpan(core_start, core_end, pad_start, core_end + pad, &raw);
    impl_->buffer_start = impl_->ring.End();
    impl_->speech_started = false;
  }
  return true;
#endif
}

bool Engine::Flush() {
  if (!impl_) return false;
  const double sr = kSampleRate;
  const int64_t end = impl_->ring.End();
  if (impl_->speech_started && end > impl_->buffer_start) {
    const int64_t pad = static_cast<int64_t>(impl_->opt.speech_pad_sec * sr);
    const int64_t start = impl_->buffer_start;
    const int64_t pad_start = impl_->committed >= start ? start : std::max<int64_t>(0, start - pad);
    FinalizeSpan(start, end, std::max(pad_start, impl_->committed), end, nullptr);
  }
  if (diarizer_) {
    EmitTurns(impl_->merger.CloseOpen());
    if (impl_->opt.relabel_on_flush) Relabel();
  }
  return Reset();
}

int32_t Engine::Relabel() {
  if (!diarizer_) return 0;
  const std::vector<RelabelSegment> segs = diarizer_->Relabel();
  EmitRelabel(segs, true);
  return static_cast<int32_t>(segs.size());
}

bool Engine::ExportTranscript(const std::string& fmt, std::string* out) const {
  return transcript_.Export(fmt, out);
}

void Engine::EmitRelabel(const std::vector<RelabelSegment>& segs, bool final_batch) {
  if (segs.empty()) return;
  transcript_.SetRelabel(segs);
  const char* kind = final_batch ? "final" : "live";
  for (size_t i = 0; i < segs.size(); ++i) {
    AsrEvent ev{};
    ev.type = ASR_EVENT_RELABEL;
    ev.t0_sec = ev.speech_t0_sec = segs[i].t0;
    ev.t1_sec = ev.speech_t1_sec = segs[i].t1;
    ev.spk_id = segs[i].to.c_str();
    ev.other_spk_id = segs[i].from.c_str();
    ev.turn_index = static_cast<int32_t>(i);
    ev.speaker_count = static_cast<int32_t>(segs.size());
    ev.provider_used = impl_->provider_used.c_str();
    ev.text = kind;
    Emit(ev);
  }
}

bool Engine::Reset() {
  if (!impl_) return false;
  impl_->ring.Clear();
  impl_->buffer_start = 0;
  impl_->vad_fed = 0;
  impl_->committed = 0;
  impl_->last_commit_try = 0;
  impl_->speech_started = false;
  impl_->partial_t0 = 0.0;
  impl_->last_partial_sample = 0;
  impl_->partial_cost = 0.0;
  impl_->partial_origin = -1;
  impl_->last_turn_try = 0;
  impl_->turn_checked = 0;
  impl_->preroll_from = -1;
  impl_->merger.Clear();
#if SHERPA_EMBED_ASR_HAS_SHERPA
  if (impl_->vad) SherpaOnnxVoiceActivityDetectorReset(impl_->vad);
#endif
  return true;
}

}  // namespace sherpa_embed_asr

/* ---- C ABI ------------------------------------------------------------- */

using sherpa_embed_asr::Engine;

struct AsrEngine {
  Engine core;
};

namespace {

/* Caller buffer ← NUL-terminated UTF-8 (out_len - 1 bytes at most). A
 * truncated copy never ends inside a multi-byte character (C# / Python
 * decode the buffer as UTF-8). Returns the full length in bytes. */
int CopyOut(const std::string& text, char* out, int32_t out_len) {
  if (out && out_len > 0) {
    size_t n = std::min(text.size(), static_cast<size_t>(out_len - 1));
    if (n < text.size()) {
      while (n > 0 && (static_cast<unsigned char>(text[n]) & 0xC0) == 0x80) --n;
    }
    std::memcpy(out, text.data(), n);
    out[n] = '\0';
  }
  return static_cast<int>(std::min<size_t>(text.size(), static_cast<size_t>(INT32_MAX)));
}

/* No C++ exception may cross the C ABI (it would terminate the host
 * process): run body, map an exception to on_error + last_error. */
template <class R, class F>
R Guarded(AsrEngine* engine, R on_error, F&& body) noexcept {
  try {
    return body();
  } catch (const std::exception& ex) {
    if (engine) {
      try {
        engine->core.SetLastError(std::string("native exception: ") + ex.what());
      } catch (...) {
      }
    }
  } catch (...) {
    if (engine) {
      try {
        engine->core.SetLastError("native exception");
      } catch (...) {
      }
    }
  }
  return on_error;
}

}  // namespace

extern "C" {

#ifndef SHERPA_EMBED_ASR_VERSION_STRING
#define SHERPA_EMBED_ASR_VERSION_STRING "0.13.0-phase19"
#endif
/* Single source: CMake project(VERSION) → asr_version(), package config, .pc */
ASR_API const char* asr_version(void) { return SHERPA_EMBED_ASR_VERSION_STRING; }

ASR_API void asr_config_init_defaults(AsrConfig* config) {
  if (!config) {
    return;
  }
  memset(config, 0, sizeof(*config));
  /* Defaults from config_schema.json (the strings live in the embedded
   * schema for the life of the process). Model file paths stay NULL: the
   * engine joins the schema's file names with model_dir. A broken schema
   * (caught by the tests) leaves the struct zeroed instead of throwing
   * across the C ABI; engine creation then reports the missing model. */
  try {
    using sherpa_embed_asr::SchemaBool;
    using sherpa_embed_asr::SchemaDefault;
    using sherpa_embed_asr::SchemaFloat;
    using sherpa_embed_asr::SchemaInt;
    config->model_dir = SchemaDefault("model_dir").c_str();
    config->vad_model_path = SchemaDefault("vad_model_path").c_str();
    config->provider = SchemaDefault("provider").c_str(); /* OpenVINO opt-in: "openvino:<config>" */
    config->sample_rate = SchemaInt("sample_rate");
    config->num_threads_asr = SchemaInt("num_threads_asr");
    config->enable_diarization = SchemaBool("enable_diarization") ? 1 : 0;
    config->max_speakers = SchemaInt("max_speakers");
    config->polish_level = sherpa_embed_asr::PolishLevelFromText(SchemaDefault("polish_level"));
    config->max_speech_sec = SchemaFloat("max_speech_sec");
    config->rtf_warn_threshold = SchemaFloat("rtf_warn_threshold");
    config->debug = SchemaBool("debug") ? 1 : 0;
  } catch (...) {
    memset(config, 0, sizeof(*config));
  }
}

ASR_API void asr_config_init_low_mem(AsrConfig* config) {
  asr_config_init_defaults(config);
  if (!config) {
    return;
  }
  /* Target: i5-10310U / ~3.8 GB visible RAM. */
  config->num_threads_asr = 1;
  config->enable_diarization = 0;
  config->max_speakers = 0;
  config->polish_level = ASR_POLISH_OFF;
  config->max_speech_sec = 15.f;
}

ASR_API AsrEngine* asr_engine_create_ex(const AsrConfig* config, const char* options) {
  AsrConfig defaults;
  asr_config_init_defaults(&defaults);
  const AsrConfig* use = config ? config : &defaults;
  AsrEngine* engine = nullptr;
  try {
    engine = new AsrEngine();
  } catch (...) {
    return nullptr; /* out of memory: nothing to report last_error on */
  }
  /* A failed Init keeps the object so the caller can read last_error. */
  Guarded(engine, false, [&] { return engine->core.Init(*use, options); });
  return engine;
}

ASR_API int asr_options_dump(const AsrConfig* config, const char* options, char* out, int32_t out_len) {
  return Guarded(static_cast<AsrEngine*>(nullptr), -1, [&]() -> int {
  AsrConfig defaults;
  asr_config_init_defaults(&defaults);
  sherpa_embed_asr::PreparedConfig prep;
  std::string text;
  if (!sherpa_embed_asr::PrepareConfig(config ? *config : defaults, options, &prep)) {
    text = prep.error;
    CopyOut(text, out, out_len);
    return -1;
  }
  sherpa_embed_asr::ApplyOwnedStrings(prep.owned, &prep.cfg);
  sherpa_embed_asr::EngineOptionsNative opt;
  std::string unknown;
  sherpa_embed_asr::ParseOptions(prep.options.c_str(), &opt, &unknown);
  /* JSON string body: quotes, backslashes and control characters escaped
   * (unknown option keys come straight from the caller). */
  auto esc = [](const std::string& in) {
    std::string v;
    for (char ch : in) {
      if (ch == '"' || ch == '\\') {
        v.push_back('\\');
        v.push_back(ch);
      } else if (static_cast<unsigned char>(ch) < 0x20) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(ch)));
        v += buf;
      } else {
        v.push_back(ch);
      }
    }
    return v;
  };
  text = "{";
  bool first = true;
  for (const auto& kv : sherpa_embed_asr::DumpOptions(opt, prep.cfg)) {
    text += (first ? "\"" : ",\"") + esc(kv.first) + "\":\"" + esc(kv.second) + "\"";
    first = false;
  }
  text += ",\"_unknown\":\"" + esc(unknown) + "\"}";
  return CopyOut(text, out, out_len);
  });
}

ASR_API int asr_bundle_check(const char* root, char* missing, int32_t missing_len) {
  return Guarded(static_cast<AsrEngine*>(nullptr), -1, [&]() -> int {
  const std::string r = sherpa_embed_asr::DiscoverInstallRoot(root ? root : "");
  std::string out;
  int count = 0;
  for (const auto& f : sherpa_embed_asr::BundleRequiredFiles()) {
    if (!sherpa_embed_asr::PathExists(sherpa_embed_asr::ResolveUnder(r, f))) {
      ++count;
      out += f + "\n";
    }
  }
  CopyOut(out, missing, missing_len);
  return count;
  });
}

ASR_API int asr_dictionary_apply(const char* dictionary_path, const char* text, char* out,
                                 int32_t out_len) {
  return Guarded(static_cast<AsrEngine*>(nullptr), -1, [&]() -> int {
  sherpa_embed_asr::TermDictionaryNative dict;
  std::string err;
  if (!dictionary_path || !dict.Load(dictionary_path, &err)) {
    CopyOut(err, out, out_len);
    return -1;
  }
  const std::string res = dict.Apply(text ? text : "");
  return CopyOut(res, out, out_len);
  });
}

ASR_API AsrEngine* asr_engine_create(const AsrConfig* config) {
  return asr_engine_create_ex(config, nullptr);
}

ASR_API void asr_engine_destroy(AsrEngine* engine) { delete engine; }

ASR_API void asr_engine_set_callback(AsrEngine* engine,
                                     AsrEventCallback callback,
                                     void* user_data) {
  if (!engine) {
    return;
  }
  Guarded(engine, 0, [&] {
    engine->core.SetCallback(callback, user_data);
    return 0;
  });
}

ASR_API int asr_engine_push_pcm(AsrEngine* engine,
                                const float* samples,
                                int32_t num_samples) {
  if (!engine) {
    return -1;
  }
  return Guarded(engine, -1, [&] { return engine->core.PushPcm(samples, num_samples) ? 0 : -1; });
}

ASR_API int asr_engine_flush(AsrEngine* engine) {
  if (!engine) {
    return -1;
  }
  return Guarded(engine, -1, [&] { return engine->core.Flush() ? 0 : -1; });
}

ASR_API int asr_engine_relabel(AsrEngine* engine) {
  if (!engine) {
    return -1;
  }
  return Guarded(engine, -1, [&]() -> int { return engine->core.Relabel(); });
}

ASR_API int asr_engine_export(AsrEngine* engine, const char* format, char* out, int32_t out_len) {
  if (!engine || !format) return -1;
  return Guarded(engine, -1, [&]() -> int {
    std::string text;
    if (!engine->core.ExportTranscript(format, &text)) return -1;
    return CopyOut(text, out, out_len);
  });
}

ASR_API void asr_engine_transcript_clear(AsrEngine* engine) {
  if (engine) {
    Guarded(engine, 0, [&] {
      engine->core.ClearTranscript();
      return 0;
    });
  }
}

ASR_API int asr_engine_reset(AsrEngine* engine) {
  if (!engine) {
    return -1;
  }
  return Guarded(engine, -1, [&] { return engine->core.Reset() ? 0 : -1; });
}

ASR_API const char* asr_engine_last_error(const AsrEngine* engine) {
  if (!engine) {
    return "null engine";
  }
  return engine->core.LastError();
}

ASR_API const char* asr_engine_provider_used(const AsrEngine* engine) {
  if (!engine) {
    return "";
  }
  return engine->core.Stats().provider_used.c_str();
}

ASR_API int asr_engine_fell_back_to_cpu(const AsrEngine* engine) {
  if (!engine) {
    return 0;
  }
  return engine->core.Stats().fell_back_to_cpu ? 1 : 0;
}

ASR_API double asr_engine_rtf(const AsrEngine* engine) {
  if (!engine) {
    return 0.0;
  }
  return engine->core.Rtf();
}

ASR_API int64_t asr_engine_segment_count(const AsrEngine* engine) {
  if (!engine) {
    return 0;
  }
  return engine->core.Stats().segment_count;
}

/* Built-in online clustering (an embedding model is optional: without it a
 * band-energy fingerprint is used), so always available. Declared in
 * asr_c_api.h but lost in the Phase 14 port: C# DiarizationAvailable threw
 * EntryPointNotFoundException. */
ASR_API int asr_diarization_available(void) { return 1; }

ASR_API void asr_diarization_set_soft_cap(AsrEngine* engine,
                                          int32_t max_prototypes) {
  if (!engine) {
    return;
  }
  Guarded(engine, 0, [&] {
    engine->core.SetDiarizationSoftCap(max_prototypes);
    return 0;
  });
}

ASR_API int32_t asr_diarization_speaker_count(const AsrEngine* engine) {
  if (!engine) {
    return 0;
  }
  return engine->core.DiarizationSpeakerCount();
}

ASR_API int asr_polish_request(AsrEngine* engine,
                               AsrPolishLevel level,
                               const char* text) {
  if (!engine || !text || level == ASR_POLISH_OFF) {
    return -1;
  }
  return Guarded(engine, -1, [&] { return engine->core.RequestPolish(level, text, 0.0, 0.0) ? 0 : -1; });
}

}  /* extern "C" */
