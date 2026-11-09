/**
 * @file unit_tests.cpp
 * @brief Model-free C++ unit tests (no framework; ctest / smoke CI).
 */
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "finalize_split.hpp"
#include "sherpa_embed_asr/diarization.hpp"

using namespace sherpa_embed_asr;

static int g_fail = 0;
#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); \
      ++g_fail;                                                             \
    }                                                                       \
  } while (0)

static void TestSplitTwoPieces() {
  DecodedUtterance w;
  w.text = "あいう、えお";
  w.times = {0.10f, 0.40f, 0.90f, 1.20f, 1.50f}; /* 、 has no time */
  w.wall = 2.0;
  AsrToken t1{"あ", 0.10, false, 0.0}, t2{"え", 1.20, false, 0.0};
  w.tokens = {t1, t2};
  /* pieces: [0, 1.0 s) and [1.0 s, 2.0 s) at 16 kHz */
  const auto s = SplitByPieces(w, {{0, 16000}, {16000, 32000}}, 16000.0, 0.0);
  CHECK(s.size() == 2);
  CHECK(s[0].text == "あいう、");
  CHECK(s[1].text == "えお");
  CHECK(s[0].times.size() == 3 && s[1].times.size() == 2);
  CHECK(std::fabs(s[1].times[0] - 0.20f) < 1e-5);   /* on the piece's clock */
  CHECK(std::fabs(s[0].wall - 1.0) < 1e-9 && std::fabs(s[1].wall - 1.0) < 1e-9);
  CHECK(s[0].tokens.size() == 1 && s[1].tokens.size() == 1);
  CHECK(std::fabs(s[1].tokens[0].t - 0.20) < 1e-9);
}

static void TestSplitShiftMovesBoundaryChar() {
  DecodedUtterance w;
  w.text = "かき";
  w.times = {0.50f, 0.95f};
  /* shift 0.1 s: "き" (0.95 + 0.1 >= 1.0) goes to the second piece */
  const auto s = SplitByPieces(w, {{0, 16000}, {16000, 32000}}, 16000.0, 0.1);
  CHECK(s[0].text == "か");
  CHECK(s[1].text == "き");
}

static void TestSplitEmpty() {
  DecodedUtterance w;
  const auto s = SplitByPieces(w, {{0, 100}, {100, 200}}, 16000.0, 0.0);
  CHECK(s.size() == 2 && s[0].text.empty() && s[1].text.empty());
}

static void TestEmbedCache() {
  EmbedCache c;
  std::vector<float> out;
  CHECK(!c.Find({0, 10}, &out));
  c.Put({0, 10}, {1.f, 2.f}, 2);
  c.Put({5, 10}, {3.f}, 2);
  c.Put({9, 10}, {4.f}, 2); /* cap 2: oldest key (0) evicted */
  CHECK(!c.Find({0, 10}, &out));
  CHECK(c.Find({9, 10}, &out) && out.size() == 1 && out[0] == 4.f);
  c.Prune(15); /* drops windows ending at or before 15: {5,10} */
  CHECK(!c.Find({5, 10}, &out));
  CHECK(c.Calls() == 4 && c.Hits() == 1);
  c.Clear();
  CHECK(c.Size() == 0);
}

int main() {
  TestSplitTwoPieces();
  TestSplitShiftMovesBoundaryChar();
  TestSplitEmpty();
  TestEmbedCache();
  if (g_fail) {
    std::fprintf(stderr, "%d check(s) failed\n", g_fail);
    return 1;
  }
  std::printf("unit_tests: all passed\n");
  return 0;
}
