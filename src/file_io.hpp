/**
 * @file file_io.hpp
 * @brief The library's file access for user data (UTF-8 paths, wide on
 *        Windows): whole-file reads with a size cap, owner-only atomic writes,
 *        the folders on the way. Internal.
 */
#ifndef SHERPA_EMBED_ASR_FILE_IO_HPP_
#define SHERPA_EMBED_ASR_FILE_IO_HPP_

#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>

namespace sherpa_embed_asr {

/* 1 read, 0 missing, -1 error (*err). Larger than max_bytes is an error. */
int ReadFileBytes(const std::string& path, uint64_t max_bytes, std::string* out, std::string* err);

/* A model, dictionary or config file, whole (UTF-8 path, wide on Windows):
 * false + *err "<path>: not found" / "cannot open" / "too large". */
constexpr uint64_t kMaxModelFile = 1ull << 30;
bool ReadModelFile(const std::string& path, std::string* out, std::string* err,
                   uint64_t max_bytes = kMaxModelFile);

/* <path>.<pid>.<n>.tmp (owner-only, unique per writer), flushed, renamed over <path>; the folder is
 * created (owner-only) when missing. */
bool WritePrivateFileAtomic(const std::string& path, const std::string& data, std::string* err);
/* the same, the bytes written in pieces by produce (it returns false, or a
 * write fails: nothing replaces path); for files too large to build in RAM */
using ByteSink = std::function<bool(const char*, size_t)>;
bool WritePrivateFileAtomicStream(const std::string& path, const std::function<bool(const ByteSink&)>& produce,
                                  std::string* err);

/* a new file for writing (truncated), owner-only, UTF-8 path (wide on
 * Windows), the folder created when missing: logs that hold user content */
std::FILE* OpenPrivateFile(const std::string& path, std::string* err);

/* the folder (and its parents) exist; new ones are owner-only (0700) */
bool EnsureDirectory(const std::string& dir, std::string* err);

/* An exclusive lock between processes (and between holders in one process)
 * on <path>.lock, held while the object lives: a read-change-write of a
 * shared file is not interleaved with another one. The OS drops it when the
 * holder dies, so a crash leaves no stale lock; the small .lock file stays.
 * Acquire waits up to timeout_ms, then false + *err ("busy"). */
class FileLock {
 public:
  FileLock() = default;
  FileLock(const FileLock&) = delete;
  FileLock& operator=(const FileLock&) = delete;
  ~FileLock() { Release(); }
  bool Acquire(const std::string& path, int timeout_ms, std::string* err);
  void Release();
  bool Held() const { return held_; }

 private:
  bool held_ = false;
#if defined(_WIN32)
  void* handle_ = nullptr;
#else
  int fd_ = -1;
#endif
};

/* overwrite with zeros (OS cleanse where there is one) */
void WipeBytes(void* p, size_t n);
inline void WipeString(std::string* s) {
  if (s && !s->empty()) WipeBytes(&(*s)[0], s->size());
}

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_FILE_IO_HPP_ */
