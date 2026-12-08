/**
 * @file archive.hpp
 * @brief The library's one container for user data files (docs/STORAGE.md):
 *        named entries under an 8-byte magic, plain or sealed. Internal.
 *
 *   plain:  magic[8] | version u32 | n u32 | n x (name_len u16 | name | len u64 | data)
 *   sealed: the plain bytes sealed as SEASEC01 (secure_blob.hpp): with a
 *           passphrase (opens anywhere) or the device key (this user / machine).
 * SEASET01 = settings pack, SEASES01 = saved session, SEAFIL01 = a host file. Readers take both forms;
 * hostile lengths are rejected before any allocation.
 */
#ifndef SHERPA_EMBED_ASR_ARCHIVE_HPP_
#define SHERPA_EMBED_ASR_ARCHIVE_HPP_

#include <cstdint>
#include <string>
#include <vector>

#include "file_io.hpp"
#include <functional>
#include "secure_blob.hpp"

namespace sherpa_embed_asr {

struct ArchiveEntry {
  ArchiveEntry() = default;
  ArchiveEntry(std::string n, std::string d) : name(std::move(n)), data(std::move(d)) {}
  std::string name; /* 1..64 bytes, no control characters or slashes */
  std::string data;
  /* Instead of data: written straight into the archive buffer (no second
   * copy of a large entry). Must append exactly stream_size bytes. */
  uint64_t stream_size = 0;
  std::function<bool(std::string*)> stream;
};

/* Wipes the entries' plaintext when the scope ends, also on an early return
 * or an exception. */
struct WipeEntriesOnExit {
  std::vector<ArchiveEntry>* entries;
  ~WipeEntriesOnExit() {
    if (entries)
      for (auto& e : *entries) WipeString(&e.data);
  }
};

extern const char kSettingsMagic[8]; /* SEASET01 */
extern const char kSessionMagic[8];  /* SEASES01 */
extern const char kSealedMagic[8];   /* SEASEC01 */
extern const char kFileMagic[8];     /* SEAFIL01: a host's file (asr_file_seal) */

bool EncodeArchive(const char magic[8], const std::vector<ArchiveEntry>& entries, std::string* out,
                   std::string* err);
bool DecodeArchive(const char magic[8], const std::string& bytes, std::vector<ArchiveEntry>* entries,
                   std::string* err);

/* seal == nullptr: plain. The file is written owner-only and atomically.
 * The entries are consumed (each wiped and freed once encoded), so a large
 * archive is held about twice at most (encoded + sealed), not three times.
 * max_bytes > 0: refused before anything is written when the file would be
 * larger (what ReadArchive would refuse to read back). */
bool WriteArchive(const std::string& path, const char magic[8], std::vector<ArchiveEntry>* entries,
                  const SealKey* seal, std::string* err, uint64_t max_bytes = 0);
/* key opens a sealed file (unused for a plain one); *sealed = it was sealed */
bool ReadArchive(const std::string& path, const char magic[8], const SealKey& key, uint64_t max_bytes,
                 std::vector<ArchiveEntry>* entries, bool* sealed, std::string* err);

/* the key of a user-data archive: the passphrase when given, else the device
 * key (Windows: DPAPI; elsewhere <user dir>/keys/device.key, made on first use) */
SealKey ArchiveKey(const std::string& user_dir, const std::string& passphrase, const char* label);

const ArchiveEntry* FindEntry(const std::vector<ArchiveEntry>& entries, const char* name);

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_ARCHIVE_HPP_ */
