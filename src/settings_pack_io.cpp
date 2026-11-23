/**
 * @file settings_pack_io.cpp
 * @brief SEASET01 byte container (no engine). Hostile lengths are rejected
 *        before any allocation that could wrap past the file.
 */
#include "settings_pack.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unordered_set>

#include "path_util.hpp"

namespace sherpa_embed_asr {
namespace {

constexpr char kMagic[8] = {'S', 'E', 'A', 'S', 'E', 'T', '0', '1'};
constexpr uint32_t kVersion = 1;
/* a pack holds text and at most one voiceprint store (oed caps that at 256 MB) */
constexpr uintmax_t kMaxPack = 512ull << 20;

bool Fail(std::string* err, const std::string& m) {
  if (err) *err = m;
  return false;
}

void PutU16(std::string* o, uint16_t v) {
  o->push_back(static_cast<char>(v & 0xff));
  o->push_back(static_cast<char>((v >> 8) & 0xff));
}
void PutU32(std::string* o, uint32_t v) {
  for (int i = 0; i < 4; ++i) o->push_back(static_cast<char>((v >> (8 * i)) & 0xff));
}
void PutU64(std::string* o, uint64_t v) {
  for (int i = 0; i < 8; ++i) o->push_back(static_cast<char>((v >> (8 * i)) & 0xff));
}
bool GetU16(const std::string& b, size_t* i, uint16_t* v) {
  if (*i + 2 > b.size()) return false;
  *v = static_cast<uint8_t>(b[*i]) | (static_cast<uint16_t>(static_cast<uint8_t>(b[*i + 1])) << 8);
  *i += 2;
  return true;
}
bool GetU32(const std::string& b, size_t* i, uint32_t* v) {
  if (*i + 4 > b.size()) return false;
  *v = 0;
  for (int k = 0; k < 4; ++k) *v |= static_cast<uint32_t>(static_cast<uint8_t>(b[*i + k])) << (8 * k);
  *i += 4;
  return true;
}
bool GetU64(const std::string& b, size_t* i, uint64_t* v) {
  if (*i + 8 > b.size()) return false;
  *v = 0;
  for (int k = 0; k < 8; ++k) *v |= static_cast<uint64_t>(static_cast<uint8_t>(b[*i + k])) << (8 * k);
  *i += 8;
  return true;
}

/** True when [i, i+n) lies inside size. n may be larger than size_t. */
bool Room(size_t i, uint64_t n, size_t size) {
  return i <= size && n <= static_cast<uint64_t>(size - i);
}

bool EntryNameOk(const std::string& name) {
  if (name.empty() || name.size() > 64) return false;
  for (unsigned char c : name) {
    if (c < 0x20 || c == 0x7f) return false;
    if (c == '/' || c == '\\') return false;
  }
  return true;
}

}  // namespace

bool WriteSettingsPack(const std::string& path, const std::vector<SettingsEntry>& entries, std::string* err) {
  if (path.empty()) return Fail(err, "path required");
  if (entries.size() > 0xffffffffu) return Fail(err, "too many entries");
  std::string body;
  body.append(kMagic, 8);
  PutU32(&body, kVersion);
  PutU32(&body, static_cast<uint32_t>(entries.size()));
  std::unordered_set<std::string> seen;
  for (const auto& e : entries) {
    if (!EntryNameOk(e.name)) return Fail(err, "bad entry name: " + e.name);
    if (!seen.insert(e.name).second) return Fail(err, "duplicate entry: " + e.name);
    PutU16(&body, static_cast<uint16_t>(e.name.size()));
    body += e.name;
    PutU64(&body, static_cast<uint64_t>(e.data.size()));
    body += e.data;
  }
  const std::filesystem::path dest = FsPath(path);
  const std::filesystem::path tmp = FsPath(path + ".tmp");
  {
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    if (!f) return Fail(err, "cannot write " + path);
    f.write(body.data(), static_cast<std::streamsize>(body.size()));
    f.close();
    if (!f) {
      std::error_code ec;
      std::filesystem::remove(tmp, ec);
      return Fail(err, "write failed: " + path);
    }
  }
  {
    /* voiceprints (biometric) and names travel in plain form: owner-only, like
     * the voiceprint store and its key (on Windows the profile's ACL applies) */
    std::error_code ec;
    std::filesystem::permissions(tmp, std::filesystem::perms::owner_read | std::filesystem::perms::owner_write,
                                 std::filesystem::perm_options::replace, ec);
  }
  std::error_code ec;
  std::filesystem::rename(tmp, dest, ec);
  if (ec) {
    std::filesystem::remove(dest, ec);
    ec.clear();
    std::filesystem::rename(tmp, dest, ec);
    if (ec) {
      std::filesystem::remove(tmp, ec);
      return Fail(err, "cannot replace " + path);
    }
  }
  return true;
}

bool ReadSettingsPack(const std::string& path, std::vector<SettingsEntry>* entries, std::string* err) {
  if (!entries) return Fail(err, "entries required");
  {
    std::error_code ec;
    const uintmax_t size = std::filesystem::file_size(FsPath(path), ec);
    if (!ec && size > kMaxPack) return Fail(err, "settings pack too large");
  }
  std::ifstream f(FsPath(path), std::ios::binary);
  if (!f) return Fail(err, "cannot read " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  const std::string b = ss.str();
  if (b.size() < 16 || std::memcmp(b.data(), kMagic, 8) != 0) return Fail(err, "not a SEASET01 file");
  size_t i = 8;
  uint32_t ver = 0, n = 0;
  if (!GetU32(b, &i, &ver) || ver != kVersion) return Fail(err, "unsupported SEASET01 version");
  if (!GetU32(b, &i, &n)) return Fail(err, "truncated pack");
  /* Each entry is at least 2 + 8 bytes. A huge n must not reserve first. */
  const uint64_t remain = b.size() - i;
  if (static_cast<uint64_t>(n) > remain / 10 + 1) return Fail(err, "too many entries");
  entries->clear();
  entries->reserve(n);
  std::unordered_set<std::string> seen;
  for (uint32_t k = 0; k < n; ++k) {
    uint16_t nl = 0;
    uint64_t dl = 0;
    if (!GetU16(b, &i, &nl) || !Room(i, nl, b.size())) return Fail(err, "truncated pack name");
    SettingsEntry e;
    e.name.assign(b.data() + i, nl);
    i += nl;
    if (!EntryNameOk(e.name)) return Fail(err, "bad entry name");
    if (!seen.insert(e.name).second) return Fail(err, "duplicate entry: " + e.name);
    if (!GetU64(b, &i, &dl) || !Room(i, dl, b.size())) return Fail(err, "truncated pack data");
    e.data.assign(b.data() + i, static_cast<size_t>(dl));
    i += static_cast<size_t>(dl);
    entries->push_back(std::move(e));
  }
  if (i != b.size()) return Fail(err, "trailing data in SEASET01");
  return true;
}

}  // namespace sherpa_embed_asr
