/**
 * @file file_io.hpp
 * @brief The library's file access for user data (UTF-8 paths, wide on
 *        Windows): whole-file reads with a size cap, owner-only atomic writes,
 *        the folders on the way. Internal.
 */
#ifndef SHERPA_EMBED_ASR_FILE_IO_HPP_
#define SHERPA_EMBED_ASR_FILE_IO_HPP_

#include <cstdint>
#include <string>

namespace sherpa_embed_asr {

/* 1 read, 0 missing, -1 error (*err). Larger than max_bytes is an error. */
int ReadFileBytes(const std::string& path, uint64_t max_bytes, std::string* out, std::string* err);

/* <path>.tmp (owner-only), flushed, renamed over <path>; the folder is
 * created (owner-only) when missing. */
bool WritePrivateFileAtomic(const std::string& path, const std::string& data, std::string* err);

/* the folder (and its parents) exist; new ones are owner-only (0700) */
bool EnsureDirectory(const std::string& dir, std::string* err);

/* overwrite with zeros (OS cleanse where there is one) */
void WipeBytes(void* p, size_t n);
inline void WipeString(std::string* s) {
  if (s && !s->empty()) WipeBytes(&(*s)[0], s->size());
}

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_FILE_IO_HPP_ */
