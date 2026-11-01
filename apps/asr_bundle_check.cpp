/**
 * @file asr_bundle_check.cpp
 * @brief Verify a self-contained distribution (exit 0 = complete).
 *   asr_bundle_check [root]
 */
#include "asr_sherpa_lfm/asr_c_api.h"

#include <cstdio>

int main(int argc, char** argv) {
  char missing[4096];
  const int n = asr_bundle_check(argc > 1 ? argv[1] : nullptr, missing, sizeof missing);
  std::printf("asr-sherpa-lfm %s bundle: %s\n", asr_version(), n == 0 ? "OK" : "INCOMPLETE");
  if (n) std::printf("missing (%d):\n%s", n, missing);
  return n == 0 ? 0 : 1;
}
