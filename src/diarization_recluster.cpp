/**
 * @file diarization_recluster.cpp
 * @brief The session's pieces clustered again as a whole (python relabel()): who is who, after
 *        the fact. Called by Relabel (diarization_relabel.cpp).
 *
 *   Run        micro clusters → clusters (one run, or the consensus of nine) → speaker ids
 *   ClusterOnce   one run: LinkTo… → Assign → AbsorbSmall
 *   Consensus     nine runs → atoms → linkage on how often two atoms were together
 *   Names         clusters → ids: the online ones where they fit, new ones where enough was said
 */
#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "diarization_internal.hpp"

namespace sherpa_embed_asr {
using namespace diar_detail;  // NOLINT

namespace {

using Vec = std::vector<double>;

/* python RELABEL_K_MIN_SEC / RELABEL_K_SHARE */
constexpr double kRelabelKMinSec = 3.0;
constexpr double kRelabelKShare = 0.02;
constexpr size_t kNone = static_cast<size_t>(-1);

/* a += b, sized on first use */
void AddTo(Vec* a, const Vec& b) {
  if (a->empty()) a->assign(b.size(), 0.0);
  for (size_t d = 0; d < b.size() && d < a->size(); ++d) (*a)[d] += b[d];
}

double Dot(const Vec& a, const Vec& b) {
  double s = 0.0;
  for (size_t d = 0; d < a.size() && d < b.size(); ++d) s += a[d] * b[d];
  return s;
}

double Cosine(const Vec& a, const Vec& b) {
  double ab = 0.0, aa = 0.0, bb = 0.0;
  for (size_t d = 0; d < a.size() && d < b.size(); ++d) {
    ab += a[d] * b[d];
    aa += a[d] * a[d];
    bb += b[d] * b[d];
  }
  return ab / (std::sqrt(aa) * std::sqrt(bb) + 1e-12);
}

void Normalize(Vec* v) {
  double nn = 0.0;
  for (double x : *v) nn += x * x;
  nn = std::sqrt(nn) + 1e-12;
  for (double& x : *v) x /= nn;
}

bool Has(const std::vector<size_t>& v, size_t x) { return std::find(v.begin(), v.end(), x) != v.end(); }

struct Matrix { /* n × n */
  explicit Matrix(size_t size) : n(size), v(size * size, 0.0) {}
  double* operator[](size_t row) { return v.data() + row * n; }
  const double* operator[](size_t row) const { return v.data() + row * n; }
  size_t n;
  Vec v;
};

/* Vectors by dimension: [d][i] = component d of vector i. One vector against many is then a loop
 * over i for each d, which vectorizes with every sum still added in the order of d: the same
 * doubles as one product after another. */
class Columns {
 public:
  Columns(size_t dim, size_t capacity) : dim_(dim), cap_(capacity), v_(dim * capacity, 0.0) {}
  double& At(size_t i, size_t d) { return v_[d * cap_ + i]; }
  double At(size_t i, size_t d) const { return v_[d * cap_ + i]; }
  void Add(size_t i, const Vec& x) {
    for (size_t d = 0; d < dim_ && d < x.size(); ++d) At(i, d) += x[d];
  }
  double Norm(size_t i) const {
    double nn = 0.0;
    for (size_t d = 0; d < dim_; ++d) nn += At(i, d) * At(i, d);
    return std::sqrt(nn);
  }
  /* out[i - from] = x . vector i, for from <= i < to; x has dim_ components `stride` apart */
  void Dots(const double* x, size_t stride, size_t from, size_t to, double* out) const {
    const size_t n = to - from;
    std::fill(out, out + n, 0.0);
    size_t d = 0;
    for (; d + 4 <= dim_; d += 4) {
      const double x0 = x[d * stride], x1 = x[(d + 1) * stride], x2 = x[(d + 2) * stride], x3 = x[(d + 3) * stride];
      const double* c0 = &v_[d * cap_ + from];
      const double *c1 = c0 + cap_, *c2 = c1 + cap_, *c3 = c2 + cap_;
      for (size_t i = 0; i < n; ++i) out[i] = out[i] + x0 * c0[i] + x1 * c1[i] + x2 * c2[i] + x3 * c3[i];
    }
    for (; d < dim_; ++d) {
      const double x0 = x[d * stride];
      const double* c0 = &v_[d * cap_ + from];
      for (size_t i = 0; i < n; ++i) out[i] += x0 * c0[i];
    }
  }
  /* every vector with every other */
  Matrix Gram(size_t n) const {
    constexpr size_t kBlock = 128; /* columns of a block stay in the cache */
    Matrix g(n);
    double part[kBlock];
    for (size_t b0 = 0; b0 < n; b0 += kBlock) {
      const size_t b1 = std::min(n, b0 + kBlock);
      for (size_t a = 0; a < b1; ++a) {
        const size_t from = std::max(a, b0);
        Dots(&v_[a], cap_, from, b1, part);
        for (size_t b = from; b < b1; ++b) g[a][b] = g[b][a] = part[b - from];
      }
    }
    return g;
  }

 private:
  size_t dim_, cap_;
  Vec v_;
};

/* Average linkage: sums[a][b] = the sum of the similarities between the members of a and of b,
 * size = how many (or how much) they are. Each row a keeps its best partner b > a (first max, as a
 * full scan finds it); a merge recomputes only the rows it touched, so the pair chosen (ties
 * included) is the full scan's and the cost is O(n^2) a merge at worst, not O(n^2) every merge
 * always (O(n^3): ~4 s at 2 h of pieces, every live_relabel_sec). */
class Linkage {
 public:
  Linkage(Matrix sums, Vec size)
      : sums_(std::move(sums)), size_(std::move(size)), is_alive_(sums_.n, 1), partner_(sums_.n, kNone), best_(sums_.n, kFar) {
    for (size_t a = 0; a < sums_.n; ++a) alive_.push_back(a);
    for (size_t a = 0; a < sums_.n; ++a) Scan(a);
  }
  const std::vector<size_t>& Alive() const { return alive_; } /* ascending */
  double Size(size_t a) const { return size_[a]; }
  double Similarity(size_t a, size_t b) const { return sums_[a][b] / (size_[a] * size_[b]); }

  /* the most similar pair, a < b; false: none */
  bool Closest(double* similarity, size_t* a, size_t* b) const {
    double best = kFar;
    bool found = false;
    for (size_t r : alive_)
      if (partner_[r] != kNone && best_[r] > best) {
        best = best_[r];
        *a = r;
        *b = partner_[r];
        found = true;
      }
    *similarity = best;
    return found;
  }

  /* b joins a (a < b) */
  void Merge(size_t a, size_t b) {
    const size_t n = sums_.n;
    for (size_t q = 0; q < n; ++q) sums_[a][q] += sums_[b][q];
    for (size_t q = 0; q < n; ++q) sums_[q][a] += sums_[q][b];
    size_[a] += size_[b];
    alive_.erase(std::find(alive_.begin(), alive_.end(), b));
    is_alive_[b] = 0;
    partner_[b] = kNone;
    for (size_t r : alive_) {
      if (r == a || partner_[r] == a || partner_[r] == b) {
        Scan(r); /* its best changed or is gone */
      } else if (r < a) {
        const double v = Similarity(r, a); /* only (r, a) changed in this row */
        if (v > best_[r] || (v == best_[r] && a < partner_[r])) {
          best_[r] = v;
          partner_[r] = a;
        }
      }
    }
  }

 private:
  static constexpr double kFar = -9.0; /* below any similarity */
  void Scan(size_t a) {
    partner_[a] = kNone;
    best_[a] = kFar;
    for (size_t b = a + 1; b < sums_.n; ++b) {
      if (!is_alive_[b]) continue;
      const double v = Similarity(a, b);
      if (v > best_[a]) {
        best_[a] = v;
        partner_[a] = b;
      }
    }
  }
  Matrix sums_;
  Vec size_;
  std::vector<char> is_alive_;
  std::vector<size_t> alive_, partner_;
  Vec best_;
};

}  // namespace

struct OnlineSpeakerClusterer::Recluster {
  /* one clustering: each piece's cluster, 0 .. n-1 */
  struct Clusters {
    std::vector<int32_t> of;
    size_t n = 0;
    size_t k = 0; /* the speaker count it was held to; 0 = found by itself */
  };
  /* the long pieces in micro clusters: each piece's (-1: short), the members, and the similarity
   * sums the linkage starts from (they do not depend on the merge threshold) */
  struct MicroSet {
    std::vector<int32_t> of;
    std::vector<std::vector<size_t>> groups;
    Matrix sums{0};
  };

  OnlineSpeakerClusterer& self;
  const DiarizationOptions& opt;
  const std::vector<HistoryItem>& items;
  const size_t speakers; /* 0 = automatic */
  const bool live;
  size_t dim = 0;
  bool center = false;
  std::vector<Vec> centred;

  Recluster(OnlineSpeakerClusterer* c, size_t k, bool is_live)
      : self(*c), opt(c->opt_), items(c->history_), speakers(k), live(is_live) {}

  double Seconds(size_t i) const { return items[i].t1 - items[i].t0; }
  /* a piece's vector: as recorded, or session-centred (python _relabel_vectors) */
  const Vec& Piece(size_t i) const { return center ? centred[i] : items[i].emb; }

  std::vector<RelabelSegment> Run() {
    std::vector<RelabelSegment> out;
    const auto first = std::find_if(items.begin(), items.end(), [](const HistoryItem& h) { return h.micro >= 0; });
    if (first == items.end()) { /* short pieces only: nothing to compare */
      for (const auto& h : items) out.push_back({h.t0, h.t1, h.spk, h.current});
      return out;
    }
    dim = first->emb.size();
    Centre();
    std::vector<int32_t> recorded;
    for (const auto& h : items) recorded.push_back(h.micro);
    const MicroSet base = SetOf(std::move(recorded), self.micro_.size());
    const Clusters c = opt.relabel_consensus && self.micro_.size() > 1 ? Consensus(base) : Cluster(base, Threshold());
    const std::vector<std::string> labels = Names(c, c.k, true);
    for (size_t i = 0; i < items.size(); ++i) out.push_back({items[i].t0, items[i].t1, items[i].spk, labels[i]});
    return out;
  }

  double Threshold() const { return center ? opt.relabel_center_threshold : opt.relabel_threshold; }

  /* centring needs one embedding dimension */
  void Centre() {
    center = opt.relabel_center &&
             std::all_of(items.begin(), items.end(), [&](const HistoryItem& h) { return h.emb.size() == dim; });
    if (!center) return;
    Vec mu(dim, 0.0);
    double wsum = 0.0;
    for (const auto& h : items) {
      if (h.micro < 0) continue;
      const double w = std::max(1e-3, h.t1 - h.t0);
      for (size_t d = 0; d < dim; ++d) mu[d] += w * h.emb[d];
      wsum += w;
    }
    for (double& x : mu) x /= wsum;
    centred.reserve(items.size());
    for (const auto& h : items) {
      Vec v(dim);
      for (size_t d = 0; d < dim; ++d) v[d] = h.emb[d] - mu[d];
      Normalize(&v);
      centred.push_back(std::move(v));
    }
  }

  MicroSet SetOf(std::vector<int32_t> of, size_t n) const {
    MicroSet s;
    s.of = std::move(of);
    s.groups.assign(n, {});
    Columns sum(dim, n);
    for (size_t i = 0; i < items.size(); ++i) {
      if (s.of[i] < 0) continue;
      s.groups[static_cast<size_t>(s.of[i])].push_back(i);
      sum.Add(static_cast<size_t>(s.of[i]), Piece(i));
    }
    s.sums = sum.Gram(n);
    return s;
  }

  /* the micro clusters as Record makes them, at another threshold (same
   * pieces, same order, raw cosine to the running sums) */
  MicroSet MicroAt(double threshold) {
    std::vector<int32_t> of(items.size(), -1);
    const size_t longs =
        static_cast<size_t>(std::count_if(items.begin(), items.end(), [](const HistoryItem& h) { return h.micro >= 0; }));
    Columns sums(dim, std::min(longs, kRelabelMaxMicro));
    Vec norm, dots(std::min(longs, kRelabelMaxMicro));
    for (size_t i = 0; i < items.size(); ++i) {
      if (items[i].micro < 0) continue; /* short (or not recorded as long): not a micro member */
      Vec e = items[i].emb;
      e.resize(dim);
      sums.Dots(e.data(), 1, 0, norm.size(), dots.data());
      double best = -2.0;
      size_t at = kNone;
      for (size_t q = 0; q < norm.size(); ++q)
        if (const double v = dots[q] / norm[q]; v > best) {
          best = v;
          at = q;
        }
      const bool full = norm.size() >= kRelabelMaxMicro;
      if (at == kNone && full) at = 0;
      if (at == kNone || (best < threshold && !full)) {
        at = norm.size();
        norm.push_back(0.0);
      } else if (best < threshold) {
        ++self.consensus_forced_; /* the cap, not the voice, decided */
      }
      sums.Add(at, e);
      norm[at] = sums.Norm(at);
      of[i] = static_cast<int32_t>(at);
    }
    return SetOf(std::move(of), norm.size());
  }

  /* one clustering: automatic, or `speakers` clusters when the automatic
   * result does not already have as many */
  Clusters Cluster(const MicroSet& ms, double threshold) {
    Clusters c = ClusterOnce(ms, threshold, 0);
    if (speakers == 0) return c;
    std::vector<std::string> labels = Names(c, 0, false);
    std::sort(labels.begin(), labels.end());
    labels.erase(std::unique(labels.begin(), labels.end()), labels.end());
    return labels.size() == speakers ? c : ClusterOnce(ms, threshold, speakers);
  }

  Clusters ClusterOnce(const MicroSet& ms, double threshold, size_t k) const {
    Clusters c;
    c.k = k;
    const std::vector<int32_t> slot = k > 0 ? LinkToCount(ms, k, &c.n) : LinkToThreshold(ms, threshold, &c.n);
    std::vector<Vec> centroid(c.n, Vec(dim, 0.0));
    for (size_t g = 0; g < ms.groups.size(); ++g)
      for (size_t i : ms.groups[g]) AddTo(&centroid[static_cast<size_t>(slot[g])], Piece(i));
    for (Vec& v : centroid) Normalize(&v);
    c.of = Assign(ms, slot, centroid);
    /* python relabel_absorb_share: final pass only */
    if (opt.relabel_absorb_share > 0 && k == 0 && !live) AbsorbSmall(centroid, &c);
    return c;
  }

  static Linkage Start(const MicroSet& ms) {
    Vec size;
    for (const auto& g : ms.groups) size.push_back(static_cast<double>(g.size()));
    return Linkage(ms.sums, std::move(size));
  }
  static std::vector<std::vector<size_t>> Singles(size_t n) {
    std::vector<std::vector<size_t>> members(n);
    for (size_t g = 0; g < n; ++g) members[g] = {g};
    return members;
  }
  static void Join(std::vector<std::vector<size_t>>* members, size_t a, size_t b) {
    auto &into = (*members)[a], &from = (*members)[b];
    into.insert(into.end(), from.begin(), from.end());
    from.clear();
  }

  /* merge while the closest two are as similar as the threshold → each micro cluster's cluster */
  std::vector<int32_t> LinkToThreshold(const MicroSet& ms, double threshold, size_t* n) const {
    Linkage link = Start(ms);
    auto members = Singles(ms.groups.size());
    double similarity = 0.0;
    for (size_t a = 0, b = 0; link.Alive().size() > 1 && link.Closest(&similarity, &a, &b) && similarity >= threshold;) {
      link.Merge(a, b);
      Join(&members, a, b);
    }
    std::vector<size_t> alive = link.Alive();
    if (center && opt.relabel_raw_merge > 0.f) MergeSameVoice(ms.groups, &alive, &members);
    std::vector<int32_t> slot(ms.groups.size(), 0);
    for (size_t c = 0; c < alive.size(); ++c)
      for (size_t g : members[alive[c]]) slot[g] = static_cast<int32_t>(c);
    *n = alive.size();
    return slot;
  }

  /* python _relabel_merge_k: with a speaker count, merge (no threshold) until no more than k
   * clusters are big; the k largest keep a slot, the others join the most similar of them */
  std::vector<int32_t> LinkToCount(const MicroSet& ms, size_t k, size_t* n) const {
    const size_t m = ms.groups.size();
    Linkage link = Start(ms);
    auto members = Singles(m);
    Vec seconds(m, 0.0);
    double total = 0.0;
    for (size_t g = 0; g < m; ++g) {
      for (size_t i : ms.groups[g]) seconds[g] += Seconds(i);
      total += seconds[g];
    }
    const double big = std::max(kRelabelKMinSec, kRelabelKShare * total);
    auto too_many = [&] {
      const auto& alive = link.Alive();
      return alive.size() > k &&
             static_cast<size_t>(std::count_if(alive.begin(), alive.end(), [&](size_t a) { return seconds[a] >= big; })) > k;
    };
    double similarity = 0.0;
    for (size_t a = 0, b = 0; too_many() && link.Closest(&similarity, &a, &b);) {
      link.Merge(a, b);
      Join(&members, a, b);
      seconds[a] += seconds[b];
    }
    std::vector<size_t> keep = link.Alive();
    std::sort(keep.begin(), keep.end(), [&](size_t a, size_t b) {
      if (seconds[a] != seconds[b]) return seconds[a] > seconds[b];
      return a < b;
    });
    keep.resize(std::min(keep.size(), k));
    std::sort(keep.begin(), keep.end());
    std::vector<int32_t> slot(m, 0);
    for (size_t a : link.Alive()) {
      size_t at = static_cast<size_t>(std::find(keep.begin(), keep.end(), a) - keep.begin());
      if (at == keep.size()) {
        at = 0;
        double best = -9.0;
        for (size_t c = 0; c < keep.size(); ++c)
          if (const double v = link.Similarity(a, keep[c]); v > best) {
            best = v;
            at = c;
          }
      }
      for (size_t g : members[a]) slot[g] = static_cast<int32_t>(at);
    }
    *n = keep.size();
    return slot;
  }

  /* Clusters whose voices as recorded are plainly the same become one, closest
   * first (python _merge_same_voice). Centring compares voices with the
   * session's mean voice: with one speaker that mean is the speaker, and what
   * is left (mood, distance) would split them. */
  void MergeSameVoice(const std::vector<std::vector<size_t>>& groups, std::vector<size_t>* alive,
                      std::vector<std::vector<size_t>>* members) const {
    std::vector<Vec> voice; /* parallel to *alive */
    for (size_t a : *alive) {
      voice.emplace_back();
      for (size_t g : (*members)[a])
        for (size_t i : groups[g]) AddTo(&voice.back(), items[i].emb);
    }
    const size_t n = alive->size();
    std::vector<Vec> sim(n, Vec(n, -9.0)); /* x < y */
    for (size_t x = 0; x < n; ++x)
      for (size_t y = x + 1; y < n; ++y) sim[x][y] = Cosine(voice[x], voice[y]);
    while (alive->size() > 1) {
      double best = -9.0;
      size_t bx = 0, by = 0;
      for (size_t x = 0; x < alive->size(); ++x)
        for (size_t y = x + 1; y < alive->size(); ++y)
          if (sim[x][y] > best) {
            best = sim[x][y];
            bx = x;
            by = y;
          }
      if (best < opt.relabel_raw_merge) break;
      AddTo(&voice[bx], voice[by]);
      Join(members, (*alive)[bx], (*alive)[by]);
      const auto at = static_cast<std::ptrdiff_t>(by);
      alive->erase(alive->begin() + at);
      voice.erase(voice.begin() + at);
      sim.erase(sim.begin() + at);
      for (auto& r : sim) r.erase(r.begin() + at);
      for (size_t o = 0; o < alive->size(); ++o)
        if (o != bx) sim[std::min(o, bx)][std::max(o, bx)] = Cosine(voice[o], voice[bx]);
    }
  }

  /* Long pieces go with their micro cluster; short ones follow where their live id went (by
   * long-piece speech), else to the nearest centroid. */
  std::vector<int32_t> Assign(const MicroSet& ms, const std::vector<int32_t>& slot, const std::vector<Vec>& centroid) const {
    std::map<std::string, Vec> speech; /* live id -> seconds in each cluster */
    for (size_t i = 0; i < items.size(); ++i) {
      if (ms.of[i] < 0) continue;
      Vec& s = speech[items[i].current];
      if (s.empty()) s.assign(centroid.size(), 0.0);
      s[static_cast<size_t>(slot[static_cast<size_t>(ms.of[i])])] += Seconds(i);
    }
    std::map<std::string, int32_t> follow;
    for (const auto& s : speech) {
      const auto most = std::max_element(s.second.begin(), s.second.end()); /* the first of equals */
      if (most != s.second.end() && *most > 0.0) follow[s.first] = static_cast<int32_t>(most - s.second.begin());
    }
    std::vector<int32_t> of(items.size(), 0);
    for (size_t i = 0; i < items.size(); ++i) {
      if (ms.of[i] >= 0) {
        of[i] = slot[static_cast<size_t>(ms.of[i])];
        continue;
      }
      if (const auto f = follow.find(items[i].current); opt.relabel_short_follow && f != follow.end()) {
        of[i] = f->second;
        continue;
      }
      if (Piece(i).size() != dim) continue;
      double best = -1e300;
      for (size_t c = 0; c < centroid.size(); ++c)
        if (const double v = Dot(centroid[c], Piece(i)); v > best) {
          best = v;
          of[i] = static_cast<int32_t>(c);
        }
    }
    return of;
  }

  /* small clusters go to the nearest large one */
  void AbsorbSmall(const std::vector<Vec>& centroid, Clusters* c) const {
    Vec size(c->n, 0.0);
    for (size_t i = 0; i < items.size(); ++i) size[static_cast<size_t>(c->of[i])] += Seconds(i);
    double all = 0.0;
    for (double v : size) all += v;
    std::vector<size_t> major;
    for (size_t x = 0; x < c->n; ++x)
      if (size[x] >= opt.relabel_absorb_share * all) major.push_back(x);
    if (opt.relabel_alike_share > opt.relabel_absorb_share) {
      /* a smaller cluster that sounds like a large one is that person in another mood */
      const std::vector<Vec> voice = Voices(*c);
      const double large = opt.relabel_alike_share * all;
      const std::vector<size_t> all_major = major;
      major.erase(std::remove_if(major.begin(), major.end(), [&](size_t x) {
        if (size[x] >= large || voice[x].empty()) return false;
        return std::any_of(all_major.begin(), all_major.end(), [&](size_t o) {
          return size[o] >= large && voice[o].size() == voice[x].size() &&
                 Cosine(voice[x], voice[o]) >= opt.relabel_alike_similarity;
        });
      }), major.end());
    }
    if (major.empty()) return;
    std::vector<int32_t> into(c->n);
    for (size_t x = 0; x < c->n; ++x) {
      size_t to = x;
      if (!Has(major, x)) {
        double best = -1e300;
        to = major[0];
        for (size_t o : major) /* ascending: the lowest of equals (python max(key=(sim, -m))) */
          if (const double v = Dot(centroid[x], centroid[o]); v > best) {
            best = v;
            to = o;
          }
      }
      into[x] = static_cast<int32_t>(to);
    }
    for (int32_t& x : c->of) x = into[static_cast<size_t>(x)];
  }

  /* Consensus (docs/DIAR_SAME_GENDER.md §7): the clustering again with the
   * micro threshold and the merge threshold each a step down / up (9
   * runs). A single run flips whole speakers on one borderline merge; the
   * pieces the runs keep together stay together. Atoms = pieces with the
   * same label in every run; atoms are merged by average linkage on the
   * share of runs that put them together (>= 1/2), or down to k. */
  Clusters Consensus(const MicroSet& base) {
    constexpr double kSteps[3] = {-0.05, 0.0, 0.05};
    std::vector<Clusters> runs;
    size_t base_run = 0;
    for (double dm : kSteps) {
      const MicroSet stepped = dm == 0.0 ? MicroSet{} : MicroAt(opt.relabel_micro_threshold + dm);
      for (double dt : kSteps) {
        if (dm == 0.0 && dt == 0.0) base_run = runs.size();
        runs.push_back(Cluster(dm == 0.0 ? base : stepped, Threshold() + dt));
      }
    }
    std::map<std::vector<int32_t>, size_t> atom_of;
    std::vector<size_t> atom(items.size());
    std::vector<std::vector<int32_t>> labels; /* of each atom, by run */
    Vec weight;
    for (size_t i = 0; i < items.size(); ++i) {
      std::vector<int32_t> key;
      for (const Clusters& r : runs) key.push_back(r.of[i]);
      const auto at = atom_of.emplace(key, labels.size());
      if (at.second) {
        labels.push_back(std::move(key));
        weight.push_back(0.0);
      }
      atom[i] = at.first->second;
      weight[atom[i]] += std::max(1e-3, Seconds(i));
    }
    const size_t n = labels.size();
    if (n > kRelabelMaxMicro) {
      /* the n x n matrix below would not be bounded (n can reach the
       * history size: 20000 -> ~3 GB): keep the single run's labels, as
       * relabel_consensus=0 gives (counted in ConsensusSkipped) */
      ++self.consensus_skipped_;
      return std::move(runs[base_run]);
    }
    const size_t k = runs[base_run].k;
    Matrix together(n);
    for (size_t a = 0; a < n; ++a)
      for (size_t b = 0; b < n; ++b) {
        size_t same = 0;
        for (size_t r = 0; r < runs.size(); ++r) same += labels[a][r] == labels[b][r] ? 1 : 0;
        together[a][b] = weight[a] * weight[b] * static_cast<double>(same) / static_cast<double>(runs.size());
      }
    Linkage link(std::move(together), std::move(weight));
    std::vector<size_t> top(n); /* the atom each one joined */
    for (size_t a = 0; a < n; ++a) top[a] = a;
    double share = 0.0;
    for (size_t a = 0, b = 0; link.Alive().size() > std::max<size_t>(1, k) && link.Closest(&share, &a, &b) && (k > 0 || share >= 0.5);) {
      link.Merge(a, b);
      std::replace(top.begin(), top.end(), b, a);
    }
    if (k == 0 && !live && opt.relabel_absorb_share > 0) JoinLeftovers(link, &top);
    std::vector<size_t> ids = top;
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    Clusters c;
    c.k = k;
    c.n = ids.size();
    for (size_t i = 0; i < items.size(); ++i)
      c.of.push_back(static_cast<int32_t>(std::lower_bound(ids.begin(), ids.end(), top[atom[i]]) - ids.begin()));
    return c;
  }

  /* small leftovers (rare label combinations) join the closest large one */
  void JoinLeftovers(const Linkage& link, std::vector<size_t>* top) const {
    double all = 0.0;
    for (size_t a : link.Alive()) all += link.Size(a);
    std::vector<size_t> major;
    for (size_t a : link.Alive())
      if (link.Size(a) >= opt.relabel_absorb_share * all) major.push_back(a);
    if (major.empty()) return;
    for (size_t a : link.Alive()) {
      if (Has(major, a)) continue;
      size_t to = major[0];
      double best = -1.0;
      for (size_t o : major)
        if (const double v = link.Similarity(a, o); v > best) {
          best = v;
          to = o;
        }
      std::replace(top->begin(), top->end(), a, to);
    }
  }

  /* Sum of each cluster's long pieces as recorded, not centred (python _cluster_voices); empty = none. */
  std::vector<Vec> Voices(const Clusters& c) const {
    std::vector<Vec> voice(c.n);
    for (size_t i = 0; i < items.size(); ++i)
      if (items[i].micro >= 0) AddTo(&voice[static_cast<size_t>(c.of[i])], items[i].emb);
    return voice;
  }

  /* python _relabel_names: a label for every piece; commit = false counts
   * only (placeholders for new clusters, no id used up) */
  std::vector<std::string> Names(const Clusters& c, size_t k, bool commit) {
    /* cluster -> id: keep the online id sharing the most speech (one-to-one) */
    std::map<std::pair<int32_t, std::string>, double> shared;
    Vec total(c.n, 0.0);
    for (size_t i = 0; i < items.size(); ++i) {
      shared[{c.of[i], items[i].current}] += Seconds(i);
      total[static_cast<size_t>(c.of[i])] += Seconds(i);
    }
    std::vector<std::pair<std::pair<int32_t, std::string>, double>> share(shared.begin(), shared.end());
    std::stable_sort(share.begin(), share.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    std::vector<std::string> names(c.n), used;
    for (const auto& s : share) {
      std::string& name = names[static_cast<size_t>(s.first.first)];
      if (!name.empty() || std::find(used.begin(), used.end(), s.first.second) != used.end()) continue;
      name = s.first.second;
      used.push_back(name);
    }
    /* a cluster may only introduce a new speaker with enough speech */
    std::vector<char> known(c.n, 0);
    for (size_t x = 0; x < c.n; ++x) known[x] = !names[x].empty() || k > 0 || total[x] >= opt.relabel_min_cluster_sec;
    if (k == 0 && opt.relabel_new_similarity > 0.f) AddDistinctVoices(c, total, &known);
    for (size_t x = 0; x < c.n; ++x)
      if (names[x].empty() && known[x])
        names[x] = commit ? "spk_" + std::to_string(self.next_id_++) : std::string(1, '\0') + "new" + std::to_string(x);
    std::vector<std::string> labels;
    for (size_t i = 0; i < items.size(); ++i) {
      const std::string& name = names[static_cast<size_t>(c.of[i])];
      labels.push_back(name.empty() ? items[i].current : name);
    }
    return labels;
  }

  /* Clusters too small for a new speaker by relabel_min_cluster_sec alone are
   * one all the same with a few seconds of a voice unlike every known cluster's
   * (python _relabel_distinct): a short meeting could otherwise never get back
   * a speaker the live labels had merged. */
  void AddDistinctVoices(const Clusters& c, const Vec& total, std::vector<char>* known) const {
    const std::vector<Vec> voice = Voices(c);
    for (size_t x = 0; x < c.n; ++x) {
      if ((*known)[x] || voice[x].empty() || total[x] < kRelabelKMinSec) continue;
      bool distinct = true;
      for (size_t o = 0; o < c.n && distinct; ++o)
        if ((*known)[o] && !voice[o].empty())
          distinct = voice[o].size() == voice[x].size() && Cosine(voice[x], voice[o]) < opt.relabel_new_similarity;
      if (distinct) (*known)[x] = 1;
    }
  }
};

std::vector<RelabelSegment> OnlineSpeakerClusterer::RelabelAuto(int32_t num_speakers, bool live) {
  if (history_.empty()) return {};
  return Recluster(this, num_speakers > 0 ? static_cast<size_t>(num_speakers) : 0, live).Run();
}

}  // namespace sherpa_embed_asr
