/**
 * @file transducer.cpp
 *
 * The search and the hotword graph follow sherpa-onnx (Apache-2.0, Xiaomi Corporation;
 * licenses/sherpa-onnx.LICENSE.txt): offline-transducer-{greedy,modified-beam}-search-decoder.cc,
 * context-graph.cc.
 */
#include "transducer.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <deque>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "fbank.hpp"
#include "ort_session.hpp"
#include "path_util.hpp"
#include "sherpa_runtime.hpp"
#include "swoosh_fusion.hpp"
#include "text_format.hpp"
#include "sherpa_embed_asr/textpost.hpp"

#if SHERPA_EMBED_ASR_HAS_TRUNK
#include "onnxruntime_c_api.h"
#endif

namespace sherpa_embed_asr {

#if SHERPA_EMBED_ASR_HAS_TRUNK
namespace {

/* ---- hotwords: an Aho-Corasick graph over tokens ---- */

struct HotwordState {
  int32_t token = -1;
  float token_score = 0.f, node_score = 0.f, output_score = 0.f;
  bool is_end = false;
  std::unordered_map<int32_t, HotwordState*> next;
  const HotwordState* fail = nullptr;
  const HotwordState* output = nullptr;
  const HotwordState* Next(int32_t t) const {
    auto it = next.find(t);
    return it == next.end() ? nullptr : it->second;
  }
};

class HotwordGraph {
 public:
  HotwordGraph() { root_ = New(-1); root_->fail = root_; }
  HotwordGraph(const HotwordGraph&) = delete; /* states point at each other */
  HotwordGraph& operator=(const HotwordGraph&) = delete;

  void Add(const std::vector<int32_t>& tokens, float score) {
    HotwordState* node = root_;
    for (size_t j = 0; j < tokens.size(); ++j) {
      const bool last = j + 1 == tokens.size();
      HotwordState*& next = node->next[tokens[j]];
      if (!next) {
        next = New(tokens[j]);
        next->token_score = score;
        next->is_end = last;
      } else {
        next->token_score = std::max(score, next->token_score);
        next->is_end = next->is_end || last;
      }
      next->node_score = node->node_score + next->token_score;
      next->output_score = next->is_end ? next->node_score : 0.f;
      node = next;
    }
  }

  void Finish() {
    std::deque<HotwordState*> queue;
    /* Add() can raise a shared prefix's token_score after descendants were
     * inserted. Rebuild cumulative scores in parent-before-child order so
     * phrase bonuses are independent of hotword insertion order. */
    for (auto& kv : root_->next) {
      kv.second->node_score = kv.second->token_score;
      kv.second->output_score = kv.second->is_end ? kv.second->node_score : 0.f;
      kv.second->fail = root_;
      queue.push_back(kv.second);
    }
    while (!queue.empty()) {
      HotwordState* cur = queue.front();
      queue.pop_front();
      for (auto& kv : cur->next) {
        kv.second->node_score = cur->node_score + kv.second->token_score;
        kv.second->output_score = kv.second->is_end ? kv.second->node_score : 0.f;
        const HotwordState* fail = cur->fail;
        while (fail != root_ && !fail->Next(kv.first)) fail = fail->fail;
        if (const HotwordState* n = fail->Next(kv.first)) fail = n;
        kv.second->fail = fail;
        const HotwordState* out = fail;
        while (out != root_ && !out->is_end) out = out->fail;
        kv.second->output = out == root_ ? nullptr : out;
        if (kv.second->output) kv.second->output_score += kv.second->output->output_score;
        queue.push_back(kv.second);
      }
    }
  }

  const HotwordState* Root() const { return root_; }
  bool Empty() const { return root_->next.empty(); }

  /* the bonus of `token` after `state`, and the state after it */
  float Step(const HotwordState** state, int32_t token) const {
    const HotwordState* from = *state;
    const HotwordState* node = from->Next(token);
    float score;
    if (node) {
      score = node->token_score;
    } else {
      node = from->fail;
      while (node != root_ && !node->Next(token)) node = node->fail;
      if (const HotwordState* n = node->Next(token)) node = n;
      score = node->node_score - from->node_score;
    }
    if (node->output_score != 0.f) { /* a phrase is complete: its bonus stays, start over */
      const float out = node->is_end ? node->node_score : (node->output ? node->output->node_score : node->node_score);
      *state = root_;
      return score + out - node->node_score;
    }
    *state = node;
    return score;
  }

 private:
  HotwordState* New(int32_t token) {
    states_.emplace_back();
    states_.back().token = token;
    return &states_.back();
  }
  std::deque<HotwordState> states_;
  HotwordState* root_;
};

/* ---- tokens.txt ---- */

bool ParseWholeInt(const std::string& s, int64_t* v) {
  const auto r = std::from_chars(s.data(), s.data() + s.size(), *v);
  return r.ec == std::errc() && r.ptr == s.data() + s.size() && !s.empty();
}

struct Tokens {
  std::vector<std::string> text; /* by id, "▁" at the start as a space */
  std::unordered_map<std::string, int32_t> id;
  int32_t unk = -1;
};

bool ReadTokens(const std::string& path, Tokens* t, std::string* why) {
  std::ifstream f(FsPath(path), std::ios::binary);
  if (!f) {
    *why = "cannot open " + path;
    return false;
  }
  std::string line;
  bool all_low = true; /* only code points of byte-level BPE */
  while (std::getline(f, line)) {
    std::istringstream is(line);
    std::string a, b;
    if (!(is >> a)) continue;
    if (!(is >> b)) { /* the token is a space */
      b = a;
      a = " ";
    }
    int64_t n = -1;
    if (!ParseWholeInt(b, &n) || n < 0 || n > 1000000) {
      *why = "tokens.txt: " + line;
      return false;
    }
    if (static_cast<size_t>(n) >= t->text.size()) t->text.resize(static_cast<size_t>(n) + 1);
    if (a == "<0x00>") {
      *why = "tokens with byte fallback";
      return false;
    }
    t->id.emplace(a, static_cast<int32_t>(n));
    std::string s = a;
    const bool word = s.compare(0, 3, "\xe2\x96\x81") == 0;
    for (size_t i = word ? 3 : 0; i < s.size(); ++i)
      if (static_cast<unsigned char>(s[i]) > 0xc6) all_low = false;
    if (word) s.replace(0, 3, " ");
    t->text[static_cast<size_t>(n)] = std::move(s);
  }
  if (t->text.empty()) {
    *why = "tokens.txt is empty";
    return false;
  }
  if (all_low)
    for (const auto& kv : t->id)
      for (char c : kv.first)
        if (static_cast<unsigned char>(c) == 0xc6) {
          *why = "byte-level BPE tokens";
          return false;
        }
  if (auto it = t->id.find("<unk>"); it != t->id.end()) t->unk = it->second;
  return true;
}

bool IsCjk(char32_t c) {
  return (c >= 0x1100 && c <= 0x11FF) || (c >= 0x2E80 && c <= 0xA4CF) || (c >= 0xA840 && c <= 0xD7AF) ||
         (c >= 0xF900 && c <= 0xFAFF) || (c >= 0xFE30 && c <= 0xFE4F) || (c >= 0xFF65 && c <= 0xFFDC) ||
         (c >= 0x20000 && c <= 0x2FFFF);
}
bool IsMark(char32_t c) {
  return (c >= 0x21 && c <= 0x2F) || (c >= 0x3A && c <= 0x40) || (c >= 0x5B && c <= 0x60) || (c >= 0x7B && c <= 0x7E) ||
         (c >= 0x3000 && c <= 0x303F) || (c >= 0xFF01 && c <= 0xFF0F) || (c >= 0xFF1A && c <= 0xFF20) ||
         (c >= 0xFF3B && c <= 0xFF40) || (c >= 0xFF5B && c <= 0xFF65);
}

/* no space between two CJK characters, or before a mark */
std::string JoinCjk(const std::string& text) {
  if (text.find(' ') == std::string::npos) return text;
  const std::u32string u = Utf8ToU32(text);
  std::u32string out;
  for (size_t i = 0; i < u.size(); ++i) {
    if (i > 0 && u[i] == U' ' && i + 1 < u.size() && ((IsCjk(u[i - 1]) && IsCjk(u[i + 1])) || IsMark(u[i + 1]))) continue;
    out.push_back(u[i]);
  }
  return U32ToUtf8(out);
}

}  // namespace

struct Transducer::Impl {
  const OrtApi* api = nullptr;
  /* in this order: the sessions go before the operator domain and the environment they use */
  OrtHandle<OrtEnv> env;
  OrtHandle<OrtCustomOpDomain> domain;
  Tokens tokens;
  OrtModel encoder, decoder, joiner;
  int fused = 0;
  int64_t vocab = 0, context = 0, enc_dim = 0, dec_dim = 0;
  const Fbank fbank{kAsrSampleRate};

  void OpenEncoder(const std::string& path, int32_t threads) {
    MappedModel file;
    if (file.Open(path) && (fused = FuseSwoosh(file.data(), file.size())) > 0) {
      const auto options = OrtOptions(api, threads);
      OrtCheck(api, RegisterSwoosh(api, options.get(), domain.Out(api)));
      if (encoder.TryOpen(api, env.get(), file.data(), file.size(), options.get())) return;
      fused = 0; /* this onnxruntime does not take the edited graph: as exported */
    }
    encoder.Open(api, env.get(), path, OrtOptions(api, threads).get());
  }

  /* the graph of the last list: partials and finals ask for the same one again and again */
  mutable std::mutex hot_mu;
  mutable std::string hot_lines;
  mutable float hot_score = 0.f;
  mutable std::shared_ptr<const HotwordGraph> hot_graph;

  /* The prediction network's output is a function of the last `context` tokens alone, and speech
   * repeats itself: shared by all decodes. Forgotten as a whole when full (2 MB at 512 floats). */
  static constexpr size_t kPredictionsMax = 1024;
  mutable std::mutex predictions_mu;
  mutable std::unordered_map<std::string, std::vector<float>> predictions;

  bool Predicted(const std::string& key, std::vector<float>* out) const {
    std::lock_guard<std::mutex> lock(predictions_mu);
    const auto it = predictions.find(key);
    if (it == predictions.end()) return false;
    *out = it->second;
    return true;
  }
  void KeepPrediction(const std::string& key, const std::vector<float>& value) const {
    std::lock_guard<std::mutex> lock(predictions_mu);
    if (predictions.size() >= kPredictionsMax) predictions.clear();
    predictions.emplace(key, value);
  }

  std::shared_ptr<const HotwordGraph> Hotwords(const std::string& lines, float default_score) const {
    {
      std::lock_guard<std::mutex> lock(hot_mu);
      if (hot_graph && hot_score == default_score && hot_lines == lines) return hot_graph;
    }
    const auto graph = std::make_shared<HotwordGraph>();
    HotwordGraph& g = *graph;
    size_t pos = 0;
    while (pos < lines.size()) {
      size_t end = lines.find_first_of("\n/", pos); /* sherpa-onnx takes both */
      if (end == std::string::npos) end = lines.size();
      std::istringstream is(lines.substr(pos, end - pos));
      pos = end + 1;
      std::string word;
      std::vector<int32_t> ids;
      double score = 0.0;
      bool ok = true;
      while (is >> word) {
        if (word[0] == ':' && word.size() > 1) {
          if (!ParseWholeDouble(std::string_view(word).substr(1), &score)) ok = false;
          continue;
        }
        if (auto it = tokens.id.find(word); it != tokens.id.end()) {
          ids.push_back(it->second);
          continue;
        }
        for (char32_t c : Utf8ToU32(word)) {
          auto ch = tokens.id.find(U32ToUtf8(std::u32string(1, c)));
          if (ch == tokens.id.end()) ok = false;
          else ids.push_back(ch->second);
        }
      }
      if (ok && !ids.empty()) g.Add(ids, score != 0.0 ? static_cast<float>(score) : default_score);
    }
    g.Finish();
    std::lock_guard<std::mutex> lock(hot_mu);
    hot_lines = lines;
    hot_score = default_score;
    hot_graph = graph;
    return graph;
  }

  /* what the encoder made of one piece of audio */
  struct Encoded {
    uint64_t audio = 0; /* HashAudio */
    std::vector<float> data;
    int64_t frames = 0;
  };
  static constexpr size_t kEncodedMax = size_t{4} << 20; /* bytes: about 80 s of speech */
  mutable std::mutex encoded_mu;
  mutable std::deque<std::shared_ptr<const Encoded>> encoded;

  std::shared_ptr<const Encoded> FindEncoded(uint64_t audio) const {
    std::lock_guard<std::mutex> lock(encoded_mu);
    for (const auto& e : encoded)
      if (e->audio == audio) return e;
    return nullptr;
  }
  void KeepEncoded(uint64_t audio, const float* data, int64_t frames) const {
    auto e = std::make_shared<Encoded>();
    e->audio = audio;
    e->data.assign(data, data + frames * enc_dim);
    e->frames = frames;
    std::lock_guard<std::mutex> lock(encoded_mu);
    encoded.push_back(std::move(e));
    size_t bytes = 0;
    for (const auto& x : encoded) bytes += x->data.size() * sizeof(float);
    for (; bytes > kEncodedMax; encoded.pop_front()) bytes -= encoded.front()->data.size() * sizeof(float);
  }

  struct Search;
};

/* one decode's buffers */
struct Transducer::Impl::Search {
  const Impl& m;
  int32_t rows_max;
  OrtTensors tensors;
  std::vector<float> enc, dec, logits;
  std::vector<OrtValue*> enc_in, dec_in, logit_out; /* by the number of rows */
  std::vector<int64_t> ctx;
  std::vector<float> ctx_out;
  OrtValue *ctx_in, *ctx_res;
  std::unordered_map<std::string, std::vector<float>> cache; /* this decode's predictions: their addresses stay */

  Search(const Impl& impl, int32_t rows)
      : m(impl), rows_max(rows), tensors(impl.api), enc(static_cast<size_t>(rows * impl.enc_dim)),
        dec(static_cast<size_t>(rows * impl.dec_dim)), logits(static_cast<size_t>(rows * impl.vocab)),
        ctx(static_cast<size_t>(impl.context)), ctx_out(static_cast<size_t>(impl.dec_dim)) {
    for (int64_t r = 1; r <= rows; ++r) {
      enc_in.push_back(tensors.Of(enc.data(), {r, m.enc_dim}));
      dec_in.push_back(tensors.Of(dec.data(), {r, m.dec_dim}));
      logit_out.push_back(tensors.Of(logits.data(), {r, m.vocab}));
    }
    ctx_in = tensors.Of(ctx.data(), {1, m.context});
    ctx_res = tensors.Of(ctx_out.data(), {1, m.dec_dim});
  }

  const float* Predict(const std::vector<int64_t>& context) {
    const std::string key(reinterpret_cast<const char*>(context.data()), context.size() * sizeof(int64_t));
    auto it = cache.find(key);
    if (it == cache.end()) {
      if (!m.Predicted(key, &ctx_out)) {
        std::copy(context.begin(), context.end(), ctx.begin());
        OrtValue* out = ctx_res;
        m.decoder.Run(&ctx_in, &out);
        m.KeepPrediction(key, ctx_out);
      }
      it = cache.emplace(key, ctx_out).first;
    }
    return it->second.data();
  }

  /* logits of `rows` rows: this frame with each row of dec */
  void Join(const float* frame, int32_t rows) {
    const size_t dim = static_cast<size_t>(m.enc_dim);
    for (int32_t r = 0; r < rows; ++r) std::memcpy(enc.data() + static_cast<size_t>(r) * dim, frame, dim * sizeof(float));
    const OrtValue* in[2] = {enc_in[static_cast<size_t>(rows - 1)], dec_in[static_cast<size_t>(rows - 1)]};
    OrtValue* out = logit_out[static_cast<size_t>(rows - 1)];
    m.joiner.Run(in, &out);
  }
  void SetRow(int32_t row, const float* prediction) {
    std::memcpy(dec.data() + static_cast<size_t>(row) * static_cast<size_t>(m.dec_dim), prediction,
                static_cast<size_t>(m.dec_dim) * sizeof(float));
  }
};

namespace {

/* a path's history: tokens shared by the paths that branch from it */
struct Step {
  int32_t before = -1, token = 0, frame = 0;
  float logprob = 0.f;
};

struct Path {
  std::vector<int64_t> context;
  int32_t last = -1;     /* Step */
  int32_t sequence = 0;  /* equal for equal token sequences */
  int32_t length = 0;    /* tokens */
  double score = 0.0;
  const HotwordState* hot = nullptr;
  const float* prediction = nullptr;
  int32_t row = 0; /* of the joiner's batch: paths that end in the same tokens share one */
};

struct Candidate {
  float score;
  int32_t path, token;
  float logprob;
};

/* FNV-1a over the samples' bits and their number */
uint64_t HashAudio(const float* x, int32_t n) {
  uint64_t h = 14695981039346656037ull ^ static_cast<uint64_t>(n);
  for (int32_t i = 0; i < n; ++i) {
    uint32_t bits;
    std::memcpy(&bits, x + i, 4);
    h = (h ^ bits) * 1099511628211ull;
  }
  return h;
}

double LogAdd(double x, double y) {
  if (x < y) std::swap(x, y);
  const double d = y - x;
  return d >= -36.0436533891171535515240975655615329742431640625 ? x + std::log1p(std::exp(d)) : x;
}

}  // namespace

Transducer::Transducer() : impl_(std::make_unique<Impl>()) {}
Transducer::~Transducer() = default;
int Transducer::FusedActivations() const { return impl_->fused; }

std::shared_ptr<const Transducer> Transducer::Load(const TransducerFiles& files, int32_t threads, std::string* why) {
  std::string ignored;
  if (!why) why = &ignored;
  std::shared_ptr<Transducer> t(new Transducer());
  Impl& m = *t->impl_;
  m.api = SherpaOrtApi();
  if (!m.api) {
    *why = "no onnxruntime next to sherpa-onnx";
    return nullptr;
  }
  try {
    if (!ReadTokens(files.tokens, &m.tokens, why)) return nullptr;
    OrtCheck(m.api, m.api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "sherpa_embed_asr", m.env.Out(m.api)));
    /* the small ones first: an unsupported model is known before the encoder is read */
    const auto small = OrtOptions(m.api, 1);
    m.decoder.Open(m.api, m.env.get(), files.decoder, small.get());
    m.joiner.Open(m.api, m.env.get(), files.joiner, small.get());
    m.vocab = m.decoder.MetaInt("vocab_size");
    m.context = m.decoder.MetaInt("context_size");
    const bool shapes = m.decoder.in().size() == 1 && m.decoder.out().size() == 1 && m.joiner.in().size() == 2 &&
                        m.joiner.out().size() == 1 && m.decoder.Type(true, 0) == "i2" && m.joiner.Type(true, 0, &m.enc_dim) == "f2" &&
                        m.joiner.Type(true, 1, &m.dec_dim) == "f2" && m.joiner.Type(false, 0) == "f2";
    if (!shapes || m.vocab < 2 || m.context < 1 || m.context > 8 || m.enc_dim < 1 || m.dec_dim < 1 ||
        m.tokens.text.size() < static_cast<size_t>(m.vocab)) {
      *why = "not a stateless transducer with the usual inputs";
      return nullptr;
    }
    m.OpenEncoder(files.encoder, threads);
    if (m.encoder.in().size() != 2 || m.encoder.out().size() != 2 || m.encoder.Type(true, 0) != "f3" ||
        m.encoder.Type(true, 1) != "i1" || m.encoder.Type(false, 0) != "f3" || m.encoder.Type(false, 1) != "i1") {
      *why = "not an encoder with (features, lengths)";
      return nullptr;
    }
  } catch (const std::exception& e) {
    *why = e.what();
    return nullptr;
  }
  return t;
}

void Transducer::ReleaseMemory() const {
  const Impl& m = *impl_;
  const int64_t frames = 50;
  const std::vector<float> x(static_cast<size_t>(frames) * kAsrFeatureDim, 0.f);
  try {
    OrtTensors io(m.api);
    const OrtValue* in[2] = {io.Of(x.data(), {1, frames, kAsrFeatureDim}), io.Of(&frames, {1})};
    OrtValue* res[2] = {nullptr, nullptr};
    m.encoder.Run(in, res, true);
    for (OrtValue* v : res) OrtRelease(m.api, v);
  } catch (const std::exception&) {
    /* the memory stays, as before: no decode depends on it */
  }
  std::lock_guard<std::mutex> lock(m.encoded_mu);
  m.encoded.clear();
}

void Transducer::Decode(const float* audio, int32_t n, const DecodeSpec& spec, const std::string& hotwords, RawDecode* out,
                        Encoding use) const {
  const Impl& m = *impl_;
  *out = RawDecode{};
  if (!audio || n <= 0) return;
  const uint64_t key = use == Encoding::kOnce ? 0 : HashAudio(audio, n);
  const std::shared_ptr<const Impl::Encoded> kept = use == Encoding::kReuse ? m.FindEncoded(key) : nullptr;
  OrtHandle<OrtValue> encoded, encoded_length;
  const float* enc = nullptr;
  int64_t T = 0;
  if (kept) {
    enc = kept->data.data();
    T = kept->frames;
  } else {
    int32_t frames = 0;
    const std::vector<float> x = m.fbank.Compute(audio, n, &frames);
    if (frames <= 0) return;
    const int64_t length = frames;
    OrtTensors io(m.api);
    const OrtValue* in[2] = {io.Of(x.data(), {1, frames, kAsrFeatureDim}), io.Of(&length, {1})};
    OrtValue* res[2] = {nullptr, nullptr};
    m.encoder.Run(in, res);
    *encoded.Out(m.api) = res[0];
    *encoded_length.Out(m.api) = res[1];
    const OrtView e = ViewOf(m.api, encoded.get());
    enc = static_cast<const float*>(e.data);
    T = std::max<int64_t>(0, std::min(*static_cast<const int64_t*>(ViewOf(m.api, encoded_length.get()).data),
                                      static_cast<int64_t>(e.count) / m.enc_dim));
    if (use == Encoding::kKeep) m.KeepEncoded(key, enc, T);
  }

  const int32_t rows_max = spec.beam ? std::max(1, spec.max_active_paths) : 1;
  Impl::Search search(m, rows_max);
  const size_t vocab = static_cast<size_t>(m.vocab);
  std::vector<Step> steps;
  std::vector<int64_t> start(static_cast<size_t>(m.context), -1);
  start.back() = 0;
  int32_t best_last = -1;
  auto is_text = [&](int32_t token) { return token != 0 && token != m.tokens.unk; };
  auto push = [](std::vector<int64_t>* c, int32_t token) {
    c->erase(c->begin());
    c->push_back(token);
  };

  if (!spec.beam) {
    search.SetRow(0, search.Predict(start));
    float* logit = search.logits.data();
    for (int32_t t = 0; t < T; ++t) {
      search.Join(enc + static_cast<size_t>(t) * static_cast<size_t>(m.enc_dim), 1);
      logit[0] -= std::max(0.f, spec.blank_penalty);
      const int32_t y = static_cast<int32_t>(std::max_element(logit, logit + vocab) - logit);
      if (!is_text(y)) continue;
      steps.push_back({best_last, y, t, logit[y] - LogSumExp(logit, vocab)});
      best_last = static_cast<int32_t>(steps.size()) - 1;
      push(&start, y);
      search.SetRow(0, search.Predict(start));
    }
  } else {
    const std::shared_ptr<const HotwordGraph> hot_graph = m.Hotwords(hotwords, spec.hotwords_score);
    const HotwordGraph& graph = *hot_graph;
    const bool hot = !graph.Empty();
    std::unordered_map<uint64_t, int32_t> sequences; /* (sequence, token) -> sequence */
    std::vector<Path> cur(1), next;
    cur[0].context = start;
    cur[0].hot = graph.Root();
    cur[0].prediction = search.Predict(start);
    std::vector<Candidate> top;
    std::vector<const float*> batch;
    std::vector<float> offsets;
    const size_t keep = static_cast<size_t>(rows_max);
    for (int32_t t = 0; t < T; ++t) {
      batch.clear(); /* one row per different prediction: a quarter fewer than paths */
      for (Path& p : cur) {
        const auto at = std::find(batch.begin(), batch.end(), p.prediction);
        p.row = static_cast<int32_t>(at - batch.begin());
        if (at != batch.end()) continue;
        search.SetRow(p.row, p.prediction);
        batch.push_back(p.prediction);
      }
      search.Join(enc + static_cast<size_t>(t) * static_cast<size_t>(m.enc_dim), static_cast<int32_t>(batch.size()));
      offsets.resize(batch.size());
      for (size_t r = 0; r < batch.size(); ++r) {
        float* logit = search.logits.data() + r * vocab;
        if (spec.blank_penalty > 0.f) logit[0] -= spec.blank_penalty;
        offsets[r] = LogSumExp(logit, vocab);
      }
      top.clear(); /* the best `keep`, best first */
      for (size_t i = 0; i < cur.size(); ++i) {
        const float* logit = search.logits.data() + static_cast<size_t>(cur[i].row) * vocab;
        const float offset = offsets[static_cast<size_t>(cur[i].row)];
        const float base = static_cast<float>(cur[i].score);
        /* the logit a token of this path needs to get in */
        auto floor = [&] { return top.size() < keep ? -INFINITY : top.back().score - base + offset - 1e-3f; };
        float need = floor();
        for (size_t k = NextAbove(logit, 0, vocab, need); k < vocab; k = NextAbove(logit, k + 1, vocab, need)) {
          const float lp = logit[k] - offset;
          const Candidate c{lp + base, static_cast<int32_t>(i), static_cast<int32_t>(k), lp};
          if (top.size() == keep) {
            if (!(c.score > top.back().score)) continue;
            top.pop_back();
          }
          top.insert(std::upper_bound(top.begin(), top.end(), c, [](const Candidate& a, const Candidate& b) { return a.score > b.score; }), c);
          need = floor();
        }
      }
      if (top.empty()) continue; /* not a number anywhere: nothing to choose from */
      next.clear();
      for (const Candidate& c : top) {
        const Path& from = cur[static_cast<size_t>(c.path)];
        const bool text = is_text(c.token);
        int32_t sequence = from.sequence;
        if (text) {
          const uint64_t key = (static_cast<uint64_t>(from.sequence) << 32) | static_cast<uint32_t>(c.token);
          sequence = sequences.emplace(key, static_cast<int32_t>(sequences.size()) + 1).first->second;
        }
        double score = c.score;
        const HotwordState* state = from.hot;
        if (text && hot) score = static_cast<double>(c.score + graph.Step(&state, c.token));
        auto same = std::find_if(next.begin(), next.end(), [&](const Path& p) { return p.sequence == sequence; });
        if (same != next.end()) {
          same->score = LogAdd(same->score, score);
          continue;
        }
        next.push_back(from);
        Path& p = next.back();
        p.sequence = sequence;
        p.score = score;
        p.hot = state;
        if (text) {
          steps.push_back({from.last, c.token, t, c.logprob});
          p.last = static_cast<int32_t>(steps.size()) - 1;
          ++p.length;
          push(&p.context, c.token);
          p.prediction = search.Predict(p.context);
        }
      }
      cur.swap(next);
    }
    double best = -INFINITY;
    for (const Path& p : cur) {
      /* an unfinished hotword gives its bonus back; the mean per token decides */
      const double score = (p.score - (hot ? p.hot->node_score : 0.f)) / std::pow(static_cast<double>(p.length + m.context), spec.length_norm);
      if (score > best) {
        best = score;
        best_last = p.last;
      }
    }
  }

  std::vector<const Step*> path;
  for (int32_t s = best_last; s >= 0; s = steps[static_cast<size_t>(s)].before) path.push_back(&steps[static_cast<size_t>(s)]);
  std::reverse(path.begin(), path.end());
  const float frame_sec = 10 / 1000. * 4; /* 10 ms frames, the encoder keeps every fourth */
  for (const Step* s : path) {
    const std::string& text = m.tokens.text[static_cast<size_t>(s->token)];
    out->text += text;
    out->tokens.push_back(text);
    out->times.push_back(frame_sec * static_cast<float>(s->frame));
    out->logprobs.push_back(s->logprob);
  }
  out->text = JoinCjk(out->text);
}

#else

struct Transducer::Impl {};
Transducer::Transducer() = default;
Transducer::~Transducer() = default;
int Transducer::FusedActivations() const { return 0; }
void Transducer::ReleaseMemory() const {}
std::shared_ptr<const Transducer> Transducer::Load(const TransducerFiles&, int32_t, std::string* why) {
  if (why) *why = "built without onnxruntime access (SHERPA_EMBED_ASR_WITH_TRUNK)";
  return nullptr;
}
void Transducer::Decode(const float*, int32_t, const DecodeSpec&, const std::string&, RawDecode* out, Encoding) const { *out = RawDecode{}; }

#endif

}  // namespace sherpa_embed_asr
