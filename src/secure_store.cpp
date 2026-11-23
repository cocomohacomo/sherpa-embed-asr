/**
 * @file secure_store.cpp
 * @brief Encrypted voiceprint store (see secure_store.hpp).
 */
#include "secure_store.hpp"

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "oed/store.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>
#include <wincrypt.h>
#define SEA_SECURE_BACKEND 1
#elif defined(SHERPA_EMBED_ASR_HAS_OPENSSL)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstdio>
#include <openssl/crypto.h>
#include <openssl/evp.h>
#include <openssl/rand.h>
#define SEA_SECURE_BACKEND 2
#else
#include <cstdio>
#define SEA_SECURE_BACKEND 0
#endif

namespace sherpa_embed_asr {
namespace {

constexpr char kMagic[8] = {'S', 'E', 'A', 'V', 'P', 'E', '0', '1'};
constexpr uint8_t kCipherAesGcm = 1;
constexpr uint8_t kKeyDpapi = 1;
constexpr uint8_t kKeyFile = 2;
constexpr size_t kKey = 32, kNonce = 12, kTag = 16;
constexpr size_t kMaxFile = 256u << 20;

bool Fail(std::string* err, const std::string& m) {
  if (err) *err = m;
  return false;
}

#if defined(_WIN32)
/* " (Windows error N)" for a failed Win32 call: the code tells a locked file
 * (32), a denied folder (5) and a DPAPI profile problem (e.g. 0x8009000B) apart */
std::string WinErr() {
  const DWORD e = GetLastError();
  char b[48];
  std::snprintf(b, sizeof b, " (Windows error %lu / 0x%08lX)", static_cast<unsigned long>(e),
                static_cast<unsigned long>(e));
  return b;
}
#endif

void Wipe(void* p, size_t n) {
  if (p == nullptr || n == 0) return;
#if defined(_WIN32)
  SecureZeroMemory(p, n);
#elif SEA_SECURE_BACKEND == 2
  OPENSSL_cleanse(p, n);
#else
  volatile unsigned char* v = static_cast<volatile unsigned char*>(p);
  while (n--) *v++ = 0;
#endif
}

struct Secret { /* wiped on scope exit */
  std::vector<unsigned char> b;
  explicit Secret(size_t n = 0) : b(n) {}
  ~Secret() { Wipe(b.data(), b.size()); }
  Secret(const Secret&) = delete;
  Secret& operator=(const Secret&) = delete;
};

void PutU16(std::string* s, uint16_t v) { for (int i = 0; i < 2; ++i) s->push_back(static_cast<char>(v >> (8 * i))); }
void PutU32(std::string* s, uint32_t v) { for (int i = 0; i < 4; ++i) s->push_back(static_cast<char>(v >> (8 * i))); }
void PutU64(std::string* s, uint64_t v) { for (int i = 0; i < 8; ++i) s->push_back(static_cast<char>(v >> (8 * i))); }
uint64_t GetLE(const std::string& s, size_t at, int n) {
  uint64_t v = 0;
  for (int i = 0; i < n; ++i) v |= static_cast<uint64_t>(static_cast<unsigned char>(s[at + i])) << (8 * i);
  return v;
}

/* ---- files (UTF-8 paths; wide on Windows for non-ASCII user folders) ---- */
#if defined(_WIN32)
std::wstring Wide(const std::string& u8) {
  const int n = MultiByteToWideChar(CP_UTF8, 0, u8.c_str(), -1, nullptr, 0);
  std::wstring w(n > 0 ? static_cast<size_t>(n) : 0, L'\0');
  if (n > 0) MultiByteToWideChar(CP_UTF8, 0, u8.c_str(), -1, &w[0], n);
  if (!w.empty()) w.pop_back();
  return w;
}
#endif

int ReadFile(const std::string& path, std::string* out, std::string* err) { /* 1 ok, 0 missing, -1 error */
#if defined(_WIN32)
  FILE* f = _wfopen(Wide(path).c_str(), L"rb");
  if (!f) {
    if (errno == ENOENT) return 0;
    Fail(err, "cannot open " + path);
    return -1;
  }
#else
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) {
    if (errno == ENOENT) return 0;
    Fail(err, "cannot open " + path);
    return -1;
  }
#endif
  out->clear();
  char buf[65536];
  size_t n;
  while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) {
    out->append(buf, n);
    if (out->size() > kMaxFile) {
      std::fclose(f);
      Fail(err, "voiceprint store too large");
      return -1;
    }
  }
  const bool bad = std::ferror(f) != 0;
  std::fclose(f);
  if (bad) {
    Fail(err, "read failed: " + path);
    return -1;
  }
  return 1;
}

/* <path>.tmp (owner-only), flushed, renamed over <path>. */
bool WriteFileAtomic(const std::string& path, const std::string& data, std::string* err) {
  const std::string tmp = path + ".tmp";
#if defined(_WIN32)
  const std::wstring wtmp = Wide(tmp);
  HANDLE h = CreateFileW(wtmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (h == INVALID_HANDLE_VALUE) return Fail(err, "cannot write " + tmp + WinErr());
  DWORD done = 0;
  const bool ok = WriteFile(h, data.data(), static_cast<DWORD>(data.size()), &done, nullptr) &&
                  done == data.size() && FlushFileBuffers(h);
  const std::string why = ok ? std::string() : WinErr();
  CloseHandle(h);
  if (!ok) {
    DeleteFileW(wtmp.c_str());
    return Fail(err, "write failed: " + tmp + why);
  }
  if (!MoveFileExW(wtmp.c_str(), Wide(path).c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
    const std::string why2 = WinErr();
    DeleteFileW(wtmp.c_str());
    return Fail(err, "cannot replace " + path + why2);
  }
  return true;
#else
  const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC
#ifdef O_CLOEXEC
                                          | O_CLOEXEC
#endif
                        , 0600);
  if (fd < 0) return Fail(err, "cannot write " + tmp);
  ::fchmod(fd, 0600);
  size_t off = 0;
  bool ok = true;
  while (off < data.size()) {
    const ssize_t w = ::write(fd, data.data() + off, data.size() - off);
    if (w <= 0) {
      ok = false;
      break;
    }
    off += static_cast<size_t>(w);
  }
  ok = ok && ::fsync(fd) == 0;
  ok = (::close(fd) == 0) && ok;
  if (!ok || std::rename(tmp.c_str(), path.c_str()) != 0) {
    ::unlink(tmp.c_str());
    return Fail(err, "write failed: " + path);
  }
  return true;
#endif
}

/* ---- crypto ---------------------------------------------------------- */
#if SEA_SECURE_BACKEND == 1

thread_local char g_cng_step[64];  /* the CNG call that failed last, for the error text */

bool Cng(NTSTATUS st, const char* step) {
  if (BCRYPT_SUCCESS(st)) return true;
  std::snprintf(g_cng_step, sizeof g_cng_step, " (%s NTSTATUS 0x%08lX)", step,
                static_cast<unsigned long>(static_cast<ULONG>(st)));
  return false;
}

std::string CngErr() { return g_cng_step; }

bool Random(unsigned char* p, size_t n) {
  g_cng_step[0] = 0;
  return Cng(BCryptGenRandom(nullptr, p, static_cast<ULONG>(n), BCRYPT_USE_SYSTEM_PREFERRED_RNG), "BCryptGenRandom");
}

bool Gcm(bool enc, const unsigned char* key, const unsigned char* nonce, const std::string& aad,
         const unsigned char* in, size_t n, unsigned char* out, unsigned char* tag) {
  BCRYPT_ALG_HANDLE alg = nullptr;
  BCRYPT_KEY_HANDLE k = nullptr;
  g_cng_step[0] = 0;
  bool ok = Cng(BCryptOpenAlgorithmProvider(&alg, BCRYPT_AES_ALGORITHM, nullptr, 0), "BCryptOpenAlgorithmProvider") &&
            Cng(BCryptSetProperty(alg, BCRYPT_CHAINING_MODE, (PUCHAR)BCRYPT_CHAIN_MODE_GCM,
                                  sizeof(BCRYPT_CHAIN_MODE_GCM), 0), "BCryptSetProperty") &&
            Cng(BCryptGenerateSymmetricKey(alg, &k, nullptr, 0, const_cast<PUCHAR>(key), kKey, 0),
                "BCryptGenerateSymmetricKey");
  if (ok) {
    BCRYPT_AUTHENTICATED_CIPHER_MODE_INFO info;
    BCRYPT_INIT_AUTH_MODE_INFO(info);
    info.pbNonce = const_cast<PUCHAR>(nonce);
    info.cbNonce = kNonce;
    info.pbAuthData = reinterpret_cast<PUCHAR>(const_cast<char*>(aad.data()));
    info.cbAuthData = static_cast<ULONG>(aad.size());
    info.pbTag = tag;
    info.cbTag = kTag;
    ULONG got = 0;
    unsigned char dummy = 0;
    PUCHAR pin = n ? const_cast<PUCHAR>(in) : &dummy;
    PUCHAR pout = n ? out : &dummy;
    const NTSTATUS st = enc ? BCryptEncrypt(k, pin, static_cast<ULONG>(n), &info, nullptr, 0, pout,
                                            static_cast<ULONG>(n), &got, 0)
                            : BCryptDecrypt(k, pin, static_cast<ULONG>(n), &info, nullptr, 0, pout,
                                            static_cast<ULONG>(n), &got, 0);
    ok = Cng(st, enc ? "BCryptEncrypt" : "BCryptDecrypt") && got == n;
  }
  if (k) BCryptDestroyKey(k);
  if (alg) BCryptCloseAlgorithmProvider(alg, 0);
  return ok;
}

const char kEntropy[] = "sherpa-embed-asr voiceprint store v1";

bool WrapKey(const SecureStoreOptions&, const std::string&, const unsigned char* dk, uint8_t* source,
             std::string* wrapped, std::string* err) {
  DATA_BLOB in{static_cast<DWORD>(kKey), const_cast<BYTE*>(dk)};
  DATA_BLOB ent{static_cast<DWORD>(sizeof kEntropy - 1), (BYTE*)kEntropy};
  DATA_BLOB out{0, nullptr};
  if (!CryptProtectData(&in, L"sherpa-embed-asr voiceprint", &ent, nullptr, nullptr, CRYPTPROTECT_UI_FORBIDDEN, &out))
    return Fail(err, "DPAPI CryptProtectData failed" + WinErr());
  wrapped->assign(reinterpret_cast<const char*>(out.pbData), out.cbData);
  LocalFree(out.pbData);
  *source = kKeyDpapi;
  return true;
}

bool UnwrapKey(const SecureStoreOptions&, const std::string&, uint8_t source, const std::string& wrapped,
               unsigned char* dk, std::string* err) {
  if (source != kKeyDpapi) return Fail(err, "voiceprint store was encrypted with a key file (not on Windows)");
  DATA_BLOB in{static_cast<DWORD>(wrapped.size()), (BYTE*)wrapped.data()};
  DATA_BLOB ent{static_cast<DWORD>(sizeof kEntropy - 1), (BYTE*)kEntropy};
  DATA_BLOB out{0, nullptr};
  if (!CryptUnprotectData(&in, nullptr, &ent, nullptr, nullptr, CRYPTPROTECT_UI_FORBIDDEN, &out))
    return Fail(err, "cannot open the voiceprint store: it belongs to another Windows user or PC");
  const bool ok = out.cbData == kKey;
  if (ok) std::memcpy(dk, out.pbData, kKey);
  SecureZeroMemory(out.pbData, out.cbData);
  LocalFree(out.pbData);
  return ok ? true : Fail(err, "voiceprint store key is damaged");
}

#elif SEA_SECURE_BACKEND == 2
bool Random(unsigned char* p, size_t n) { return RAND_bytes(p, static_cast<int>(n)) == 1; }

bool Gcm(bool enc, const unsigned char* key, const unsigned char* nonce, const std::string& aad,
         const unsigned char* in, size_t n, unsigned char* out, unsigned char* tag) {
  EVP_CIPHER_CTX* c = EVP_CIPHER_CTX_new();
  if (!c) return false;
  int len = 0;
  bool ok = (enc ? EVP_EncryptInit_ex(c, EVP_aes_256_gcm(), nullptr, nullptr, nullptr)
                 : EVP_DecryptInit_ex(c, EVP_aes_256_gcm(), nullptr, nullptr, nullptr)) == 1 &&
            EVP_CIPHER_CTX_ctrl(c, EVP_CTRL_GCM_SET_IVLEN, static_cast<int>(kNonce), nullptr) == 1 &&
            (enc ? EVP_EncryptInit_ex(c, nullptr, nullptr, key, nonce)
                 : EVP_DecryptInit_ex(c, nullptr, nullptr, key, nonce)) == 1;
  if (ok && !aad.empty())
    ok = (enc ? EVP_EncryptUpdate(c, nullptr, &len, reinterpret_cast<const unsigned char*>(aad.data()),
                                  static_cast<int>(aad.size()))
              : EVP_DecryptUpdate(c, nullptr, &len, reinterpret_cast<const unsigned char*>(aad.data()),
                                  static_cast<int>(aad.size()))) == 1;
  if (ok && n) ok = (enc ? EVP_EncryptUpdate(c, out, &len, in, static_cast<int>(n))
                         : EVP_DecryptUpdate(c, out, &len, in, static_cast<int>(n))) == 1 &&
                    static_cast<size_t>(len) == n;
  if (ok) {
    if (enc) {
      ok = EVP_EncryptFinal_ex(c, out + n, &len) == 1 &&
           EVP_CIPHER_CTX_ctrl(c, EVP_CTRL_GCM_GET_TAG, static_cast<int>(kTag), tag) == 1;
    } else {
      ok = EVP_CIPHER_CTX_ctrl(c, EVP_CTRL_GCM_SET_TAG, static_cast<int>(kTag), tag) == 1 &&
           EVP_DecryptFinal_ex(c, out + n, &len) == 1; /* tag check */
    }
  }
  EVP_CIPHER_CTX_free(c);
  return ok;
}

std::string KeyPath(const SecureStoreOptions& opt, const std::string& store) {
  return opt.key_file.empty() ? store + ".key" : opt.key_file;
}

/* the 256-bit master key; created (0600, O_EXCL) when create */
bool MasterKey(const std::string& path, bool create, unsigned char* key, std::string* err) {
  struct stat st {};
  if (::stat(path.c_str(), &st) == 0) {
    if ((st.st_mode & 077) != 0) return Fail(err, "voiceprint key file " + path + " is readable by others (chmod 600)");
    if (st.st_uid != ::geteuid()) return Fail(err, "voiceprint key file " + path + " belongs to another user");
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return Fail(err, "cannot open " + path);
    size_t got = 0;
    while (got < kKey) {
      const ssize_t r = ::read(fd, key + got, kKey - got);
      if (r <= 0) break;
      got += static_cast<size_t>(r);
    }
    ::close(fd);
    return got == kKey ? true : Fail(err, "voiceprint key file " + path + " is damaged");
  }
  if (!create) return Fail(err, "voiceprint key file " + path + " is missing");
  if (!Random(key, kKey)) return Fail(err, "no random source");
  const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
  if (fd < 0) return Fail(err, "cannot create " + path);
  const bool ok = ::write(fd, key, kKey) == static_cast<ssize_t>(kKey) && ::fsync(fd) == 0;
  ::close(fd);
  return ok ? true : Fail(err, "cannot write " + path);
}

bool WrapKey(const SecureStoreOptions& opt, const std::string& store, const unsigned char* dk, uint8_t* source,
             std::string* wrapped, std::string* err) {
  Secret mk(kKey);
  if (!MasterKey(KeyPath(opt, store), true, mk.b.data(), err)) return false;
  unsigned char nonce[kNonce], tag[kTag], ct[kKey + 16];
  if (!Random(nonce, kNonce)) return Fail(err, "no random source");
  if (!Gcm(true, mk.b.data(), nonce, "SEAVPE01-key", dk, kKey, ct, tag)) return Fail(err, "key wrap failed");
  wrapped->assign(reinterpret_cast<const char*>(nonce), kNonce);
  wrapped->append(reinterpret_cast<const char*>(ct), kKey);
  wrapped->append(reinterpret_cast<const char*>(tag), kTag);
  *source = kKeyFile;
  return true;
}

bool UnwrapKey(const SecureStoreOptions& opt, const std::string& store, uint8_t source, const std::string& wrapped,
               unsigned char* dk, std::string* err) {
  if (source != kKeyFile) return Fail(err, "voiceprint store was encrypted with Windows DPAPI (open it on that PC)");
  if (wrapped.size() != kNonce + kKey + kTag) return Fail(err, "voiceprint store key is damaged");
  Secret mk(kKey);
  if (!MasterKey(KeyPath(opt, store), false, mk.b.data(), err)) return false;
  const auto* w = reinterpret_cast<const unsigned char*>(wrapped.data());
  unsigned char tag[kTag];
  std::memcpy(tag, w + kNonce + kKey, kTag);
  unsigned char out[kKey + 16];
  if (!Gcm(false, mk.b.data(), w, "SEAVPE01-key", w + kNonce, kKey, out, tag)) {
    Wipe(out, sizeof out);
    return Fail(err, "cannot open the voiceprint store: wrong key file or the file was altered");
  }
  std::memcpy(dk, out, kKey);
  Wipe(out, sizeof out);
  return true;
}
#endif

}  // namespace

bool SecureStoreAvailable() { return SEA_SECURE_BACKEND != 0; }

bool IsEncryptedStoreFile(const std::string& path) {
  std::string data, err;
  return ReadFile(path, &data, &err) == 1 && data.size() >= 8 && std::memcmp(data.data(), kMagic, 8) == 0;
}

StoreLoad LoadSecureStore(const std::string& path, const SecureStoreOptions& opt, oed::Store* store,
                          std::string* err) {
  std::string data;
  const int r = ReadFile(path, &data, err);
  if (r == 0) return StoreLoad::kMissing;
  if (r < 0) return StoreLoad::kFailed;
  if (data.size() >= 8 && std::memcmp(data.data(), "OEDSTOR2", 8) == 0) { /* an older, unencrypted store */
    oed::Store loaded;
    const bool ok = loaded.LoadBytes(data, err);
    Wipe(&data[0], data.size());
    if (!ok) return StoreLoad::kFailed;
    *store = std::move(loaded);
    return StoreLoad::kLoadedPlain;
  }
  if (data.size() < 8 || std::memcmp(data.data(), kMagic, 8) != 0) {
    Fail(err, "not a voiceprint store");
    return StoreLoad::kFailed;
  }
#if SEA_SECURE_BACKEND == 0
  (void)opt;
  Fail(err, "this build cannot decrypt the voiceprint store (no crypto backend)");
  return StoreLoad::kFailed;
#else
  /* magic | source u8 | cipher u8 | reserved u16 | wrap_len u32 | wrap | nonce 12 | n u64 | ct n | tag 16 */
  size_t at = 8;
  if (data.size() < at + 8) return Fail(err, "voiceprint store is truncated"), StoreLoad::kFailed;
  const uint8_t source = static_cast<uint8_t>(data[at]);
  const uint8_t cipher = static_cast<uint8_t>(data[at + 1]);
  const uint32_t wrap_len = static_cast<uint32_t>(GetLE(data, at + 4, 4));
  at += 8;
  if (cipher != kCipherAesGcm) return Fail(err, "unknown voiceprint store cipher"), StoreLoad::kFailed;
  if (wrap_len > 4096 || data.size() < at + wrap_len + kNonce + 8)
    return Fail(err, "voiceprint store is truncated"), StoreLoad::kFailed;
  const std::string wrapped = data.substr(at, wrap_len);
  at += wrap_len;
  const size_t nonce_at = at;
  at += kNonce;
  const uint64_t n = GetLE(data, at, 8);
  at += 8;
  if (n > kMaxFile || data.size() != at + n + kTag) return Fail(err, "voiceprint store is truncated"), StoreLoad::kFailed;
  const std::string aad = data.substr(0, at);
  Secret dk(kKey);
  if (!UnwrapKey(opt, path, source, wrapped, dk.b.data(), err)) return StoreLoad::kFailed;
  Secret plain(static_cast<size_t>(n) + 16);
  unsigned char tag[kTag];
  std::memcpy(tag, data.data() + at + n, kTag);
  if (!Gcm(false, dk.b.data(), reinterpret_cast<const unsigned char*>(data.data() + nonce_at), aad,
           reinterpret_cast<const unsigned char*>(data.data() + at), static_cast<size_t>(n), plain.b.data(), tag)) {
    Fail(err, "cannot open the voiceprint store: it was altered or damaged");
    return StoreLoad::kFailed;
  }
  std::string bytes(reinterpret_cast<const char*>(plain.b.data()), static_cast<size_t>(n));
  oed::Store loaded;
  const bool ok = loaded.LoadBytes(bytes, err);
  if (!bytes.empty()) Wipe(&bytes[0], bytes.size());
  if (!ok) return StoreLoad::kFailed;
  *store = std::move(loaded);
  return StoreLoad::kLoaded;
#endif
}

bool SaveSecureStore(const std::string& path, const SecureStoreOptions& opt, const oed::Store& store,
                     std::string* err) {
  std::string plain = store.SaveBytes();
  if (!opt.encrypt) {
    const bool ok = WriteFileAtomic(path, plain, err);
    if (!plain.empty()) Wipe(&plain[0], plain.size());
    return ok;
  }
#if SEA_SECURE_BACKEND == 0
  Wipe(&plain[0], plain.size());
  return Fail(err, "voiceprint encryption is not available in this build (Windows CNG / OpenSSL); not saved");
#else
  Secret dk(kKey);
  unsigned char nonce[kNonce], tag[kTag];
  if (!Random(dk.b.data(), kKey) || !Random(nonce, kNonce)) {
    Wipe(&plain[0], plain.size());
#if SEA_SECURE_BACKEND == 1
    return Fail(err, "no random source" + CngErr());
#else
    return Fail(err, "no random source");
#endif
  }
  uint8_t source = 0;
  std::string wrapped;
  if (!WrapKey(opt, path, dk.b.data(), &source, &wrapped, err)) {
    Wipe(&plain[0], plain.size());
    return false;
  }
  std::string out(kMagic, 8);
  out.push_back(static_cast<char>(source));
  out.push_back(static_cast<char>(kCipherAesGcm));
  PutU16(&out, 0);
  PutU32(&out, static_cast<uint32_t>(wrapped.size()));
  out += wrapped;
  out.append(reinterpret_cast<const char*>(nonce), kNonce);
  PutU64(&out, plain.size());
  const std::string aad = out;
  const size_t at = out.size();
  out.resize(at + plain.size() + 16);
  const bool ok = Gcm(true, dk.b.data(), nonce, aad, reinterpret_cast<const unsigned char*>(plain.data()), plain.size(),
                      reinterpret_cast<unsigned char*>(&out[at]), tag);
  Wipe(&plain[0], plain.size());
#if SEA_SECURE_BACKEND == 1
  if (!ok) return Fail(err, "voiceprint encryption failed" + CngErr());
#else
  if (!ok) return Fail(err, "voiceprint encryption failed");
#endif
  out.resize(at + plain.size());
  out.append(reinterpret_cast<const char*>(tag), kTag);
  return WriteFileAtomic(path, out, err);
#endif
}

}  // namespace sherpa_embed_asr
