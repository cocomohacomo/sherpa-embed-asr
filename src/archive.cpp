/**
 * @file archive.cpp
 * @brief Named-entry container, plain or sealed (archive.hpp).
 */
#include "archive.hpp"

#include <cstring>
#include <cstdint>
#include <unordered_set>

#include "byte_io.hpp"
#include "file_io.hpp"
#include "error_code.hpp"
#include "user_dir.hpp"

namespace sherpa_embed_asr {

const char kSettingsMagic[8] = {'S', 'E', 'A', 'S', 'E', 'T', '0', '1'};
const char kSessionMagic[8] = {'S', 'E', 'A', 'S', 'E', 'S', '0', '1'};
const char kSealedMagic[8] = {'S', 'E', 'A', 'S', 'E', 'C', '0', '1'};
const char kFileMagic[8] = {'S', 'E', 'A', 'F', 'I', 'L', '0', '1'};

namespace {

constexpr uint32_t kVersion = 1;

bool Fail(std::string* err, const std::string& m, int32_t code = ASR_ERR_FORMAT) {
  if (err) *err = m;
  NoteErrorCode(code);
  return false;
}

bool EntryNameOk(const std::string& name) {
  if (name.empty() || name.size() > 64) return false;
  for (unsigned char c : name)
    if (c < 0x20 || c == 0x7f || c == '/' || c == '\\') return false;
  return true;
}

std::string Kind(const char magic[8]) { return std::string(magic, 8); }

}  // namespace

SealKey ArchiveKey(const std::string& user_dir, const std::string& passphrase, const char* label) {
  SealKey k;
  k.passphrase = passphrase;
  k.key_file = DeviceKeyFile(user_dir);
  k.label = label ? label : "archive";
  return k;
}

const ArchiveEntry* FindEntry(const std::vector<ArchiveEntry>& entries, const char* name) {
  for (const auto& e : entries)
    if (e.name == name) return &e;
  return nullptr;
}

bool EncodeArchive(const char magic[8], const std::vector<ArchiveEntry>& entries, std::string* out,
                   std::string* err) {
  if (entries.size() > 0xffffffffu) return Fail(err, "too many entries", ASR_ERR_INVALID_ARGUMENT);
  for (const auto& e : entries)
    if (e.stream) return Fail(err, "streamed entry: use WriteArchive", ASR_ERR_INVALID_ARGUMENT);
  ByteWriter w;
  w.Raw(magic, 8);
  w.U32(kVersion);
  w.U32(static_cast<uint32_t>(entries.size()));
  std::unordered_set<std::string> seen;
  for (const auto& e : entries) {
    if (!EntryNameOk(e.name)) return Fail(err, "bad entry name: " + e.name, ASR_ERR_INVALID_ARGUMENT);
    if (!seen.insert(e.name).second) return Fail(err, "duplicate entry: " + e.name, ASR_ERR_INVALID_ARGUMENT);
    w.U16(static_cast<uint16_t>(e.name.size()));
    w.Raw(e.name.data(), e.name.size());
    w.Str(e.data);
  }
  *out = std::move(w.bytes());
  return true;
}

bool DecodeArchive(const char magic[8], const std::string& b, std::vector<ArchiveEntry>* entries,
                   std::string* err) {
  if (!entries) return Fail(err, "entries required", ASR_ERR_INVALID_ARGUMENT);
  if (b.size() < 16 || std::memcmp(b.data(), magic, 8) != 0) return Fail(err, "not a " + Kind(magic) + " file");
  ByteReader r(b, 8);
  if (r.U32() != kVersion) return Fail(err, "unsupported " + Kind(magic) + " version");
  const uint32_t n = r.U32();
  /* each entry is at least 2 + 8 bytes: a huge n must not reserve first */
  if (!r.ok() || static_cast<uint64_t>(n) > r.left() / 10 + 1) return Fail(err, "too many entries");
  std::vector<ArchiveEntry> out;
  out.reserve(n);
  std::unordered_set<std::string> seen;
  for (uint32_t k = 0; k < n; ++k) {
    ArchiveEntry e;
    e.name = r.Bytes(r.U16());
    if (!r.ok()) return Fail(err, "truncated entry name");
    if (!EntryNameOk(e.name)) return Fail(err, "bad entry name");
    if (!seen.insert(e.name).second) return Fail(err, "duplicate entry: " + e.name);
    e.data = r.Str();
    if (!r.ok()) return Fail(err, "truncated entry data");
    out.push_back(std::move(e));
  }
  if (!r.done()) return Fail(err, "trailing data in " + Kind(magic));
  *entries = std::move(out);
  return true;
}

bool WriteArchive(const std::string& path, const char magic[8], std::vector<ArchiveEntry>* entries,
                  const SealKey* seal, std::string* err, uint64_t max_bytes) {
  if (path.empty()) return Fail(err, "path required", ASR_ERR_INVALID_ARGUMENT);
  if (!entries) return Fail(err, "entries required", ASR_ERR_INVALID_ARGUMENT);
  uint64_t size = 16;
  for (const auto& e : *entries) { /* checked: no wrap whatever the sizes */
    const uint64_t add = 10ull + e.name.size();
    const uint64_t n = e.stream ? e.stream_size : e.data.size();
    if (n > UINT64_MAX - add || size > UINT64_MAX - add - n)
      return Fail(err, "too large to save", ASR_ERR_INVALID_ARGUMENT);
    size += add + n;
  }
  if (size > static_cast<uint64_t>(SIZE_MAX)) return Fail(err, "too large to save", ASR_ERR_INVALID_ARGUMENT);
  constexpr uint64_t kSealOverhead = kSealRoom; /* header (wrapped key, nonce), tag */
  const uint64_t overhead = seal ? kSealOverhead : 0;
  if (size > UINT64_MAX - overhead) return Fail(err, "too large to save", ASR_ERR_INVALID_ARGUMENT);
  if (max_bytes > 0 && size + overhead > max_bytes)
    return Fail(err, "too large to save: " + std::to_string(size >> 20) + " MB (at most " +
                         std::to_string(max_bytes >> 20) + " MB)",
                ASR_ERR_INVALID_ARGUMENT);
  std::string plain;
  {
    /* encode one entry at a time, freeing each: never all entries + all bytes + growth */
    ByteWriter w;
    w.bytes().reserve(static_cast<size_t>(size) + (seal ? kSealRoom : 0)); /* sealed where it is */
    w.Raw(magic, 8);
    w.U32(kVersion);
    w.U32(static_cast<uint32_t>(entries->size()));
    std::unordered_set<std::string> seen;
    if (entries->size() > 0xffffffffu) return Fail(err, "too many entries", ASR_ERR_INVALID_ARGUMENT);
    for (auto& e : *entries) {
      if (!EntryNameOk(e.name) || !seen.insert(e.name).second) {
        WipeString(&w.bytes());
        return Fail(err, "bad or duplicate entry: " + e.name, ASR_ERR_INVALID_ARGUMENT);
      }
      w.U16(static_cast<uint16_t>(e.name.size()));
      w.Raw(e.name.data(), e.name.size());
      if (e.stream) {
        w.U64(e.stream_size);
        const size_t at = w.bytes().size();
        bool streamed = false;
        try {
          streamed = e.stream(&w.bytes());
        } catch (...) { /* bad_alloc and the like: no plaintext left in freed memory */
          WipeString(&w.bytes());
          throw;
        }
        if (!streamed || w.bytes().size() - at != e.stream_size) {
          WipeString(&w.bytes());
          return Fail(err, "entry changed while saving: " + e.name, ASR_ERR_IO);
        }
        e.stream = nullptr;
        continue;
      }
      w.Str(e.data);
      WipeString(&e.data);
      std::string().swap(e.data);
    }
    plain = std::move(w.bytes());
  }
  if (!seal) {
    /* owner-only even in plain form (names, speakers' voices) */
    const bool ok = WritePrivateFileAtomic(path, plain, err);
    WipeString(&plain);
    if (!ok) NoteErrorCode(ASR_ERR_IO);
    return ok;
  }
  if (!SealInPlace(kSealedMagic, &plain, *seal, err)) {
    WipeString(&plain);
    if (err && !SealAvailable()) *err = "encryption is not available in this build (Windows CNG / OpenSSL); not saved";
    return false; /* SealInPlace noted the code */
  }
  if (WritePrivateFileAtomic(path, plain, err)) return true;
  NoteErrorCode(ASR_ERR_IO);
  return false;
}

bool ReadArchive(const std::string& path, const char magic[8], const SealKey& key, uint64_t max_bytes,
                 std::vector<ArchiveEntry>* entries, bool* sealed, std::string* err) {
  std::string data;
  const int r = ReadFileBytes(path, max_bytes, &data, err);
  if (r == 0) return Fail(err, "no such file: " + path, ASR_ERR_NOT_FOUND);
  if (r < 0) {
    NoteErrorCode(err && err->find("too large") != std::string::npos ? ASR_ERR_FORMAT : ASR_ERR_IO);
    return false;
  }
  if (sealed) *sealed = false;
  if (!HasMagic(data, kSealedMagic)) return DecodeArchive(magic, data, entries, err);
  if (sealed) *sealed = true;
  std::string plain;
  if (!OpenBytes(kSealedMagic, data, key, &plain, err)) return false;
  const bool ok = DecodeArchive(magic, plain, entries, err);
  WipeString(&plain);
  return ok;
}

}  // namespace sherpa_embed_asr
