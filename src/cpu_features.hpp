/**
 * @file cpu_features.hpp
 * @brief Which instructions this CPU has (one check, used by the loops with
 *        an AVX2 version).
 */
#ifndef SHERPA_EMBED_ASR_CPU_FEATURES_HPP_
#define SHERPA_EMBED_ASR_CPU_FEATURES_HPP_

#if defined(_MSC_VER) && defined(_M_X64)
#include <immintrin.h>
#include <intrin.h>
#endif

namespace sherpa_embed_asr {

/** AVX2 and FMA, enabled by the system too. */
inline bool CpuHasAvx2() {
#if defined(_MSC_VER) && defined(_M_X64)
  static const bool yes = [] {
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuid(r, 1);
    const bool fma = (r[2] & (1 << 12)) != 0, osxsave = (r[2] & (1 << 27)) != 0;
    if (!fma || !osxsave || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(r, 7, 0);
    return (r[1] & (1 << 5)) != 0;
  }();
  return yes;
#elif defined(__x86_64__)
  static const bool yes = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  return yes;
#else
  return false;
#endif
}

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_CPU_FEATURES_HPP_ */
