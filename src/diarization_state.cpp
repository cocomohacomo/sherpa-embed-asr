/**
 * @file diarization_state.cpp
 * @brief The session's speakers as bytes for saved sessions (docs/STORAGE.md):
 *        OnlineSpeakerClusterer::SaveState / LoadState.
 */
#include <filesystem>

#include "byte_io.hpp"
#include "diarization_internal.hpp"
#include "sherpa_embed_asr/diarization.hpp"

namespace sherpa_embed_asr {
namespace {

constexpr uint32_t kStateVersion = 1;

std::string Base(const std::string& p) { return p.empty() ? std::string() : std::filesystem::u8path(p).filename().u8string(); }

}  // namespace

std::string OnlineSpeakerClusterer::ModelTag() const {
  if (UseTrunk()) return "trunk:" + Base(opt_.trunk_model) + "+" + Base(opt_.head_model);
  if (EmbeddingLoaded()) return "model:" + Base(opt_.embedding_model);
  return "fingerprint";
}

std::string OnlineSpeakerClusterer::SaveState() const {
  ByteWriter w;
  w.U32(kStateVersion);
  w.Str(ModelTag());
  w.U64(prototypes_.size());
  for (const auto& p : prototypes_) {
    w.Str(p.spk_id);
    w.F32s(p.centroid);
    w.F32(p.weight);
    w.F64(p.last_end);
    w.I64(p.touch);
    w.I32(p.uses);
    w.U8(p.retractable ? 1 : 0);
  }
  w.U64(history_.size());
  for (const auto& h : history_) {
    w.F64(h.t0);
    w.F64(h.t1);
    w.F64s(h.emb);
    w.Str(h.spk);
    w.I32(h.micro);
    w.Str(h.current);
    w.Str(h.cluster);
  }
  w.U64(micro_.size());
  for (const auto& m : micro_) w.F64s(m);
  w.Str(book_.SaveBytes());
  w.I32(next_id_);
  w.I64(touch_);
  w.Str(last_spk_);
  w.F64(last_end_);
  w.U64(dim_);
  w.F64s(mu_sum_);
  w.F64(mu_w_);
  w.I32(mu_n_);
  w.F64(last_live_relabel_);
  w.Str(SaveExtra());
  return std::move(w.bytes());
}

bool OnlineSpeakerClusterer::LoadState(const std::string& bytes, std::string* err) {
  auto fail = [&](const char* m) {
    if (err) *err = m;
    return false;
  };
  ByteReader r(bytes);
  if (r.U32() != kStateVersion || !r.ok()) return fail("speakers: unsupported state version");
  const std::string tag = r.Str();
  if (!r.ok()) return fail("speakers: truncated state");
  if (tag != ModelTag()) {
    if (err) *err = "speakers: saved with another speaker model (" + tag + ", this engine " + ModelTag() + ")";
    return false;
  }
  std::vector<Prototype> protos(static_cast<size_t>(r.Count(8 + 8 + 4 + 8 + 8 + 4 + 1)));
  for (auto& p : protos) {
    p.spk_id = r.Str();
    p.centroid = r.F32s();
    p.weight = r.F32();
    p.last_end = r.F64();
    p.touch = r.I64();
    p.uses = r.I32();
    p.retractable = r.U8() != 0;
  }
  std::vector<HistoryItem> hist(static_cast<size_t>(r.Count(8 + 8 + 8 + 8 + 4 + 8 + 8)));
  for (auto& h : hist) {
    h.t0 = r.F64();
    h.t1 = r.F64();
    h.emb = r.F64s();
    h.spk = r.Str();
    h.micro = r.I32();
    h.current = r.Str();
    h.cluster = r.Str();
  }
  std::vector<std::vector<double>> micro(static_cast<size_t>(r.Count(8)));
  for (auto& m : micro) m = r.F64s();
  SpeakerBook book;
  const std::string book_bytes = r.Str();
  const int32_t next_id = r.I32();
  const int64_t touch = r.I64();
  const std::string last_spk = r.Str();
  const double last_end = r.F64();
  const uint64_t dim = r.U64();
  std::vector<double> mu_sum = r.F64s();
  const double mu_w = r.F64();
  const int32_t mu_n = r.I32();
  const double last_live = r.F64();
  const std::string extra = r.Str();
  if (!r.done() || !book.LoadBytes(book_bytes)) return fail("speakers: damaged state");
  for (const auto& h : hist) {
    if (h.micro < -1 || h.micro >= static_cast<int32_t>(micro.size())) return fail("speakers: damaged state");
    if (dim && !h.emb.empty() && h.emb.size() != dim) return fail("speakers: damaged state");
  }
  /* the relabel indexes every micro cluster by the embedding size, and counts
   * on each having a member */
  std::vector<char> used(micro.size(), 0);
  for (const auto& h : hist)
    if (h.micro >= 0) used[static_cast<size_t>(h.micro)] = 1;
  for (size_t m = 0; m < micro.size(); ++m)
    if (!used[m] || micro[m].size() != dim) return fail("speakers: damaged state");
  if (dim && !mu_sum.empty() && mu_sum.size() != dim) return fail("speakers: damaged state");
  for (const auto& p : protos)
    if (dim && p.centroid.size() != dim) return fail("speakers: damaged state");
  if (!LoadExtra(extra, false, err)) return false;

  prototypes_ = std::move(protos);
  history_ = std::move(hist);
  micro_ = std::move(micro);
  book_ = std::move(book);
  next_id_ = next_id;
  touch_ = touch;
  last_spk_ = last_spk;
  last_end_ = last_end;
  dim_ = static_cast<size_t>(dim);
  mu_sum_ = std::move(mu_sum);
  mu_w_ = mu_w;
  mu_n_ = mu_n;
  last_live_relabel_ = last_live;
  created_.clear();
  ClearEmbedCache(); /* keyed by stream positions: the next stream starts again */
  return LoadExtra(extra, true, err);
}

}  // namespace sherpa_embed_asr
