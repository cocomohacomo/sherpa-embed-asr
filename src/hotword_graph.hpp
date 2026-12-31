/**
 * @file hotword_graph.hpp
 * @brief Token-level Aho-Corasick graph used by the native transducer decoder.
 * Internal helper, also directly testable without loading an ONNX model.
 */
#ifndef SHERPA_EMBED_ASR_HOTWORD_GRAPH_HPP_
#define SHERPA_EMBED_ASR_HOTWORD_GRAPH_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <unordered_map>
#include <vector>

namespace sherpa_embed_asr {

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
    for (std::size_t j = 0; j < tokens.size(); ++j) {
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

  /* the bonus of token after state, and the state after it */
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

}  // namespace sherpa_embed_asr

#endif  // SHERPA_EMBED_ASR_HOTWORD_GRAPH_HPP_
