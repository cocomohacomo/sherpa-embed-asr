/**
 * @file term_graph.hpp
 * @brief Session keywords by a co-occurrence graph (TextRank), the light
 *        keyword filter of the context correction (docs/LIGHT_CORRECTION.md).
 *
 * Nodes are the terms of the finals (katakana 3+ / kanji 2+, the ASR sure of
 * them); an edge joins two terms in the same final or in finals close in
 * time. Weighted PageRank, seeded by the counts, ranks the session's topic
 * words: a term that recurs and co-occurs with other recurring terms ranks
 * high, a one-off (often a misrecognition) stays low. No model, a few
 * microseconds per final for a few hundred nodes.
 */
#ifndef SHERPA_EMBED_ASR_TERM_GRAPH_HPP_
#define SHERPA_EMBED_ASR_TERM_GRAPH_HPP_

#include <cstdint>
#include <deque>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace sherpa_embed_asr {

class TermGraph {
 public:
  explicit TermGraph(size_t max_nodes = 300, int32_t window = 3) : max_nodes_(max_nodes), window_(window) {}
  /** The terms of one final (duplicates allowed). */
  void AddFinal(const std::vector<std::string>& terms);
  /** Up to @p k terms seen at least @p min_count times, highest rank first. */
  std::vector<std::string> Top(size_t k, int32_t min_count) const;
  /** PageRank of every node (tests, stats). */
  std::vector<std::pair<std::string, double>> Ranks() const;
  void Clear();
  size_t size() const { return nodes_.size(); }

 private:
  struct Node {
    int32_t count = 0;
    int64_t last = 0; /* final index of the last occurrence */
  };
  void Evict();
  size_t max_nodes_;
  int32_t window_;
  int64_t finals_ = 0;
  std::map<std::string, Node> nodes_;
  std::map<std::pair<std::string, std::string>, double> edges_; /* (a < b) */
  std::deque<std::vector<std::string>> recent_;                 /* terms of the last finals */
};

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_TERM_GRAPH_HPP_ */
