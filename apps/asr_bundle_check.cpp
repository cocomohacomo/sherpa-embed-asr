/**
 * @file asr_bundle_check.cpp
 * @brief Verify a self-contained distribution (exit 0 = complete).
 *   asr_bundle_check [root]
 */
#include "sherpa_embed_asr/asr_c_api.h"
#include "utf8_args.hpp"

#include <cstdio>

int main(int argc, char** argv) {
  const Utf8Args utf8(&argc, &argv);
  char missing[4096];
  const int n = asr_bundle_check(argc > 1 ? argv[1] : nullptr, missing, sizeof missing);
  std::printf("sherpa-embed-asr %s bundle: %s\n", asr_version(), n == 0 ? "OK" : "INCOMPLETE");
  if (n) std::printf("missing (%d):\n%s", n, missing);
  return n == 0 ? 0 : 1;
}
