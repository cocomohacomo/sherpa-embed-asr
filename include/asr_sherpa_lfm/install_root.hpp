/**
 * @file install_root.hpp
 * @brief Install-root discovery for a self-contained distribution.
 *
 * Relative model / config paths are resolved against the install root, not
 * the host process's working directory (a C# / DX host can start anywhere).
 * Order: explicit root (option "root=") → $ASR_SHERPA_LFM_ROOT → the folder
 * containing this shared library or its parent when that holds the
 * bundle marker (asr_sherpa_lfm_manifest.json) or a models/ folder → cwd.
 */
#ifndef ASR_SHERPA_LFM_INSTALL_ROOT_HPP_
#define ASR_SHERPA_LFM_INSTALL_ROOT_HPP_

#include <string>
#include <vector>

namespace asr_sherpa_lfm {

std::string DiscoverInstallRoot(const std::string& explicit_root);
/** root + rel unless rel is absolute or empty. */
std::string ResolveUnder(const std::string& root, const std::string& rel);
bool PathExists(const std::string& path);
/** Files a complete default bundle must contain (relative to root). */
const std::vector<std::string>& BundleRequiredFiles();

}  // namespace asr_sherpa_lfm

#endif  /* ASR_SHERPA_LFM_INSTALL_ROOT_HPP_ */
