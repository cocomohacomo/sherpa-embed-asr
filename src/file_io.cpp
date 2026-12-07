/**
 * @file file_io.cpp
 * @brief User-data file access (file_io.hpp).
 */
#include "file_io.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <filesystem>
#include <chrono>
#include <system_error>
#include <exception>
#include <memory>
#include <thread>

#include "path_util.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#endif
#if defined(SHERPA_EMBED_ASR_HAS_OPENSSL)
#include <openssl/crypto.h>
#endif

namespace sherpa_embed_asr {
namespace {

bool Fail(std::string* err, const std::string& m) {
  if (err) *err = m;
  return false;
}

/* <path>.<pid>.<n>.tmp: unique per writer, so two threads or processes that
 * write the same file never share (and corrupt) one temporary file */
std::string UniqueTmpName(const std::string& path) {
  static std::atomic<unsigned long long> counter{0};
#if defined(_WIN32)
  const unsigned long long pid = GetCurrentProcessId();
#else
  const unsigned long long pid = static_cast<unsigned long long>(::getpid());
#endif
  return path + "." + std::to_string(pid) + "." + std::to_string(counter.fetch_add(1)) + ".tmp";
}

#if defined(_WIN32)
/* " (Windows error N)": a locked file (32), a denied folder (5) ... */
std::string WinErr() {
  const DWORD e = GetLastError();
  char b[48];
  std::snprintf(b, sizeof b, " (Windows error %lu / 0x%08lX)", static_cast<unsigned long>(e),
                static_cast<unsigned long>(e));
  return b;
}
bool IsTransientReplaceError(DWORD error) {
  return error == ERROR_ACCESS_DENIED ||
         error == ERROR_SHARING_VIOLATION ||
         error == ERROR_LOCK_VIOLATION;
}
#endif

}  // namespace

void WipeBytes(void* p, size_t n) {
  if (p == nullptr || n == 0) return;
#if defined(_WIN32)
  SecureZeroMemory(p, n);
#elif defined(SHERPA_EMBED_ASR_HAS_OPENSSL)
  OPENSSL_cleanse(p, n);
#else
  volatile unsigned char* v = static_cast<volatile unsigned char*>(p);
  while (n--) *v++ = 0;
#endif
}

namespace {
struct FileCloser {
  void operator()(FILE* f) const { std::fclose(f); }
};
}  // namespace

int ReadFileBytes(const std::string& path, uint64_t max_bytes, std::string* out, std::string* err) {
#if defined(_WIN32)
  FILE* f = _wfopen(FsPath(path).c_str(), L"rb");
#else
  FILE* f = std::fopen(path.c_str(), "rb");
#endif
  if (!f) {
    if (errno == ENOENT) return 0;
    Fail(err, "cannot open " + path);
    return -1;
  }
  std::unique_ptr<FILE, FileCloser> guard(f); /* closed if append throws */
  out->clear();
  char buf[65536];
  size_t n;
  while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) {
    out->append(buf, n);
    if (out->size() > max_bytes) {
      guard.reset();
      WipeString(out);
      out->clear();
      Fail(err, path + " is too large");
      return -1;
    }
  }
  const bool bad = std::ferror(f) != 0;
  guard.reset();
  if (bad) {
    Fail(err, "read failed: " + path);
    return -1;
  }
  return 1;
}

bool ReadModelFile(const std::string& path, std::string* out, std::string* err, uint64_t max_bytes) {
  std::string why;
  const int r = ReadFileBytes(path, max_bytes, out, &why);
  if (r == 1) return true;
  if (err) *err = r == 0 ? path + ": not found" : why;
  return false;
}

bool EnsureDirectory(const std::string& dir, std::string* err) {
  if (dir.empty()) return true;
  std::error_code ec;
  const std::filesystem::path p = FsPath(dir);
  if (std::filesystem::is_directory(p, ec)) return true;
  /* create the missing parents one by one, each owner-only */
  std::filesystem::path cur;
  for (const auto& part : p) {
    cur /= part;
    if (std::filesystem::exists(cur, ec)) continue;
    if (!std::filesystem::create_directory(cur, ec) && !std::filesystem::is_directory(cur, ec))
      return Fail(err, "cannot create folder " + cur.u8string());
#if !defined(_WIN32)
    ::chmod(cur.c_str(), 0700);
#endif
  }
  return std::filesystem::is_directory(p, ec) ? true : Fail(err, "cannot create folder " + dir);
}

std::FILE* OpenPrivateFile(const std::string& path, std::string* err) {
  const std::filesystem::path parent = FsPath(path).parent_path();
  if (!parent.empty() && !EnsureDirectory(parent.u8string(), err)) return nullptr;
#if defined(_WIN32)
  std::FILE* f = _wfopen(FsPath(path).c_str(), L"wb"); /* the profile's ACL applies */
  if (!f) Fail(err, "cannot write " + path);
  return f;
#else
  const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC
#ifdef O_CLOEXEC
                                          | O_CLOEXEC
#endif
                        , 0600);
  if (fd < 0) {
    Fail(err, "cannot write " + path);
    return nullptr;
  }
  ::fchmod(fd, 0600); /* an existing file keeps its mode otherwise */
  std::FILE* f = ::fdopen(fd, "w");
  if (!f) {
    ::close(fd);
    Fail(err, "cannot write " + path);
  }
  return f;
#endif
}

bool WritePrivateFileAtomic(const std::string& path, const std::string& data, std::string* err) {
  return WritePrivateFileAtomicStream(
      path, [&](const ByteSink& sink) { return sink(data.data(), data.size()); }, err);
}

bool WritePrivateFileAtomicStream(const std::string& path, const std::function<bool(const ByteSink&)>& produce,
                                  std::string* err) {
  const std::filesystem::path parent = FsPath(path).parent_path();
  if (!parent.empty() && !EnsureDirectory(parent.u8string(), err)) return false;
  const std::string tmp = UniqueTmpName(path);
#if defined(_WIN32)
  const std::wstring wtmp = FsPath(tmp).wstring();
  HANDLE h = CreateFileW(wtmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (h == INVALID_HANDLE_VALUE) return Fail(err, "cannot write " + tmp + WinErr());
  /* WriteFile takes a DWORD count: write large data in pieces */
  const ByteSink sink = [&](const char* p, size_t n) {
    size_t off = 0;
    while (off < n) {
      const DWORD chunk = static_cast<DWORD>(std::min<size_t>(n - off, 1u << 30));
      DWORD done = 0;
      if (!WriteFile(h, p + off, chunk, &done, nullptr) || done != chunk) return false;
      off += done;
    }
    return true;
  };
  bool ok = false;
  std::exception_ptr thrown; /* the temp file is removed before it propagates */
  try {
    ok = produce(sink);
  } catch (...) {
    thrown = std::current_exception();
  }
  ok = ok && FlushFileBuffers(h);
  const std::string why = ok ? std::string() : WinErr();
  CloseHandle(h);
  if (!ok) {
    DeleteFileW(wtmp.c_str());
    if (thrown) std::rethrow_exception(thrown);
    return Fail(err, "write failed: " + tmp + why);
  }
  /* Concurrent writers can race while replacing the same destination.
   * Windows may report ACCESS_DENIED / SHARING_VIOLATION for the losing
   * rename even though its unique, closed temporary file is still valid.
   * Retry only these transient replacement errors; never delete the current
   * destination or weaken the atomic replace operation. A persistent ACL,
   * read-only, or other access error still fails after the bounded window. */
  constexpr int kReplaceAttempts = 8;
  const std::wstring wdst = FsPath(path).wstring();
  bool replaced = false;
  DWORD replace_error = ERROR_SUCCESS;
  for (int attempt = 0; attempt < kReplaceAttempts; ++attempt) {
    if (MoveFileExW(wtmp.c_str(), wdst.c_str(),
                    MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
      replaced = true;
      break;
    }
    replace_error = GetLastError();
    if (!IsTransientReplaceError(replace_error)) break;
    if (attempt + 1 < kReplaceAttempts)
      Sleep(static_cast<DWORD>(1u << attempt)); /* 1..64 ms */
  }
  if (!replaced) {
    SetLastError(replace_error);
    const std::string why2 = WinErr();
    DeleteFileW(wtmp.c_str());
    return Fail(err, "cannot replace " + path + why2);
  }
  return true;
#else
  const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL
#ifdef O_CLOEXEC
                                          | O_CLOEXEC
#endif
                        , 0600);
  if (fd < 0) return Fail(err, "cannot write " + tmp);
  ::fchmod(fd, 0600);
  const ByteSink sink = [&](const char* p, size_t n) {
    size_t off = 0;
    while (off < n) {
      const ssize_t w = ::write(fd, p + off, n - off);
      if (w < 0 && errno == EINTR) continue; /* interrupted by a signal: retry */
      if (w <= 0) return false;
      off += static_cast<size_t>(w);
    }
    return true;
  };
  bool ok = false;
  std::exception_ptr thrown; /* the temp file is removed before it propagates */
  try {
    ok = produce(sink);
  } catch (...) {
    thrown = std::current_exception();
  }
  while (ok && ::fsync(fd) != 0) {
    if (errno != EINTR) ok = false;
  }
  ok = (::close(fd) == 0) && ok;
  if (!ok || std::rename(tmp.c_str(), path.c_str()) != 0) {
    ::unlink(tmp.c_str());
    if (thrown) std::rethrow_exception(thrown);
    return Fail(err, "write failed: " + path);
  }
  /* the rename itself survives a power loss only once the directory is synced */
  const std::string dir = parent.empty() ? std::string(".") : parent.string();
  const int dfd = ::open(dir.c_str(), O_RDONLY
#ifdef O_DIRECTORY
                                          | O_DIRECTORY
#endif
#ifdef O_CLOEXEC
                                          | O_CLOEXEC
#endif
  );
  if (dfd >= 0) {
    while (::fsync(dfd) != 0 && errno == EINTR) {
    }
    ::close(dfd);
  }
  return true;
#endif
}

bool FileLock::Acquire(const std::string& path, int timeout_ms, std::string* err) {
  Release();
  const std::string lock_path = path + ".lock";
  const std::filesystem::path parent = FsPath(lock_path).parent_path();
  if (!parent.empty() && !EnsureDirectory(parent.u8string(), err)) return false;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(0, timeout_ms));
#if defined(_WIN32)
  HANDLE h = CreateFileW(FsPath(lock_path).wstring().c_str(), GENERIC_READ | GENERIC_WRITE,
                         FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_ALWAYS,
                         FILE_ATTRIBUTE_NORMAL, nullptr);
  if (h == INVALID_HANDLE_VALUE) return Fail(err, "cannot open " + lock_path + WinErr());
  for (;;) {
    OVERLAPPED ov{};
    if (LockFileEx(h, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &ov)) break;
    if (GetLastError() != ERROR_LOCK_VIOLATION || std::chrono::steady_clock::now() >= deadline) {
      CloseHandle(h);
      return Fail(err, "busy: " + path + " is being written by another program (lock " + lock_path + ")");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  handle_ = h;
#else
  const int fd = ::open(lock_path.c_str(), O_RDWR | O_CREAT
#ifdef O_CLOEXEC
                                               | O_CLOEXEC
#endif
                        , 0600);
  if (fd < 0) return Fail(err, "cannot open " + lock_path);
  for (;;) {
    if (::flock(fd, LOCK_EX | LOCK_NB) == 0) break;
    if ((errno != EWOULDBLOCK && errno != EINTR) || std::chrono::steady_clock::now() >= deadline) {
      ::close(fd);
      return Fail(err, "busy: " + path + " is being written by another program (lock " + lock_path + ")");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  fd_ = fd;
#endif
  held_ = true;
  return true;
}

void FileLock::Release() {
  if (!held_) return;
#if defined(_WIN32)
  HANDLE h = static_cast<HANDLE>(handle_);
  OVERLAPPED ov{};
  UnlockFileEx(h, 0, 1, 0, &ov);
  CloseHandle(h);
  handle_ = nullptr;
#else
  ::flock(fd_, LOCK_UN);
  ::close(fd_);
  fd_ = -1;
#endif
  held_ = false;
}

}  // namespace sherpa_embed_asr
