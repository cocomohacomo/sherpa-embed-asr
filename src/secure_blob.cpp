/**
 * @file secure_blob.cpp
 * @brief The sealing format (secure_blob.hpp): AES-256-GCM with a device key
 *        (DPAPI / key file) or a passphrase (PBKDF2-HMAC-SHA256).
 */
#include "secure_blob.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "byte_io.hpp"
#include "error_code.hpp"
#include "file_io.hpp"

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
#include <openssl/evp.h>
#include <openssl/rand.h>
#define SEA_SECURE_BACKEND 2
#else
#define SEA_SECURE_BACKEND 0
#endif

namespace sherpa_embed_asr {
namespace {

constexpr uint8_t kCipherAesGcm = 1;
constexpr uint8_t kKeyDpapi = 1, kKeyFile = 2, kKeyPassphrase = 3;
constexpr size_t kKey = 32, kNonce = 12, kTag = 16, kSalt = 16;
constexpr uint32_t kIterations = 600000;     /* PBKDF2-HMAC-SHA256 (OWASP 2023) */
constexpr uint32_t kMaxIterations = 10000000; /* a hostile file cannot make open hang */
constexpr uint64_t kMaxPlain = 4ull << 30;

bool Fail(std::string* err, const std::string& m, int32_t code = ASR_ERR_FAILED) {
  if (err) *err = m;
  NoteErrorCode(code);
  return false;
}

std::string What(const SealKey& k) { return k.label.empty() ? std::string("file") : k.label; }

struct Secret { /* wiped on scope exit */
  std::vector<unsigned char> b;
  explicit Secret(size_t n = 0) : b(n) {}
  ~Secret() { WipeBytes(b.data(), b.size()); }
  Secret(const Secret&) = delete;
  Secret& operator=(const Secret&) = delete;
};

#if SEA_SECURE_BACKEND == 1
thread_local char g_cng_step[64]; /* the CNG call that failed last, for the error text */

bool Cng(NTSTATUS st, const char* step) {
  if (BCRYPT_SUCCESS(st)) return true;
  std::snprintf(g_cng_step, sizeof g_cng_step, " (%s NTSTATUS 0x%08lX)", step,
                static_cast<unsigned long>(static_cast<ULONG>(st)));
  return false;
}
std::string CngErr() { return g_cng_step; }
std::string WinErr() {
  const DWORD e = GetLastError();
  char b[48];
  std::snprintf(b, sizeof b, " (Windows error %lu / 0x%08lX)", static_cast<unsigned long>(e),
                static_cast<unsigned long>(e));
  return b;
}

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

bool Pbkdf2(const std::string& pass, const unsigned char* salt, uint32_t iters, unsigned char* key) {
  BCRYPT_ALG_HANDLE alg = nullptr;
  bool ok = Cng(BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, BCRYPT_ALG_HANDLE_HMAC_FLAG),
                "BCryptOpenAlgorithmProvider") &&
            Cng(BCryptDeriveKeyPBKDF2(alg, (PUCHAR)pass.data(), static_cast<ULONG>(pass.size()),
                                      const_cast<PUCHAR>(salt), kSalt, iters, key, kKey, 0),
                "BCryptDeriveKeyPBKDF2");
  if (alg) BCryptCloseAlgorithmProvider(alg, 0);
  return ok;
}

/* the entropy of the first (voiceprint store) files: kept so they still open */
const char kEntropy[] = "sherpa-embed-asr voiceprint store v1";

bool WrapDevice(const char*, const SealKey& k, const unsigned char* dk, uint8_t* source, std::string* wrapped,
                std::string* err) {
  DATA_BLOB in{static_cast<DWORD>(kKey), const_cast<BYTE*>(dk)};
  DATA_BLOB ent{static_cast<DWORD>(sizeof kEntropy - 1), (BYTE*)kEntropy};
  DATA_BLOB out{0, nullptr};
  if (!CryptProtectData(&in, L"sherpa-embed-asr", &ent, nullptr, nullptr, CRYPTPROTECT_UI_FORBIDDEN, &out))
    return Fail(err, "DPAPI CryptProtectData failed" + WinErr());
  wrapped->assign(reinterpret_cast<const char*>(out.pbData), out.cbData);
  LocalFree(out.pbData);
  *source = kKeyDpapi;
  (void)k;
  return true;
}

bool UnwrapDevice(const char*, const SealKey& k, uint8_t source, const std::string& wrapped, unsigned char* dk,
                  std::string* err) {
  if (source != kKeyDpapi) return Fail(err, What(k) + " was encrypted with a key file (not on Windows)", ASR_ERR_ACCESS_DENIED);
  DATA_BLOB in{static_cast<DWORD>(wrapped.size()), (BYTE*)wrapped.data()};
  DATA_BLOB ent{static_cast<DWORD>(sizeof kEntropy - 1), (BYTE*)kEntropy};
  DATA_BLOB out{0, nullptr};
  if (!CryptUnprotectData(&in, nullptr, &ent, nullptr, nullptr, CRYPTPROTECT_UI_FORBIDDEN, &out))
    return Fail(err, "cannot open the " + What(k) + ": it belongs to another Windows user or PC", ASR_ERR_ACCESS_DENIED);
  const bool ok = out.cbData == kKey;
  if (ok) std::memcpy(dk, out.pbData, kKey);
  SecureZeroMemory(out.pbData, out.cbData);
  LocalFree(out.pbData);
  return ok ? true : Fail(err, What(k) + " key is damaged", ASR_ERR_FORMAT);
}

#elif SEA_SECURE_BACKEND == 2
std::string CngErr() { return {}; }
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
  /* EVP_*Update takes an int count: large inputs in pieces */
  size_t off = 0;
  while (ok && off < n) {
    const int chunk = static_cast<int>(std::min<size_t>(n - off, 1u << 30));
    ok = (enc ? EVP_EncryptUpdate(c, out + off, &len, in + off, chunk)
              : EVP_DecryptUpdate(c, out + off, &len, in + off, chunk)) == 1 &&
         len == chunk;
    off += static_cast<size_t>(chunk);
  }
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

bool Pbkdf2(const std::string& pass, const unsigned char* salt, uint32_t iters, unsigned char* key) {
  return PKCS5_PBKDF2_HMAC(pass.data(), static_cast<int>(pass.size()), salt, static_cast<int>(kSalt),
                           static_cast<int>(iters), EVP_sha256(), static_cast<int>(kKey), key) == 1;
}

/* 1 read, 0 no such file, -1 refused or damaged (*err) */
int ReadMasterKey(const std::string& path, unsigned char* key, std::string* err) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    if (errno == ENOENT) return 0;
    Fail(err, "cannot open " + path);
    return -1;
  }
  struct stat st {}; /* of the file that is read, not of the name */
  bool ok = false;
  if (::fstat(fd, &st) != 0) {
    Fail(err, "cannot open " + path);
  } else if ((st.st_mode & 077) != 0) {
    Fail(err, "key file " + path + " is readable by others (chmod 600)", ASR_ERR_ACCESS_DENIED);
  } else if (st.st_uid != ::geteuid()) {
    Fail(err, "key file " + path + " belongs to another user", ASR_ERR_ACCESS_DENIED);
  } else {
    size_t got = 0;
    while (got < kKey) {
      const ssize_t r = ::read(fd, key + got, kKey - got);
      if (r < 0 && errno == EINTR) continue;
      if (r <= 0) break;
      got += static_cast<size_t>(r);
    }
    ok = got == kKey;
    if (!ok) Fail(err, "key file " + path + " is damaged", ASR_ERR_FORMAT);
  }
  ::close(fd);
  return ok ? 1 : -1;
}

/* the 256-bit master key; made on the first use when create. The file appears
 * whole or not at all (written aside, then renamed), and under a lock: two
 * programs' first uses end up with the same key */
bool MasterKey(const SealKey& k, bool create, unsigned char* key, std::string* err) {
  const std::string& path = k.key_file;
  if (path.empty()) return Fail(err, "no key file for the " + What(k), ASR_ERR_ACCESS_DENIED);
  int r = ReadMasterKey(path, key, err);
  if (r != 0) return r > 0;
  if (!create) return Fail(err, "key file " + path + " is missing", ASR_ERR_ACCESS_DENIED);
  FileLock lock;
  if (!lock.Acquire(path, 5000, err)) {
    NoteErrorCode(ASR_ERR_IO);
    return false;
  }
  r = ReadMasterKey(path, key, err); /* made by another program meanwhile */
  if (r != 0) return r > 0;
  if (!Random(key, kKey)) return Fail(err, "no random source");
  std::string bytes(reinterpret_cast<const char*>(key), kKey);
  const bool ok = WritePrivateFileAtomic(path, bytes, err);
  WipeString(&bytes);
  if (!ok) NoteErrorCode(ASR_ERR_IO);
  return ok;
}

bool WrapDevice(const char* magic, const SealKey& k, const unsigned char* dk, uint8_t* source,
                std::string* wrapped, std::string* err) {
  Secret mk(kKey);
  if (!MasterKey(k, true, mk.b.data(), err)) return false;
  unsigned char nonce[kNonce], tag[kTag], ct[kKey + 16];
  if (!Random(nonce, kNonce)) return Fail(err, "no random source");
  if (!Gcm(true, mk.b.data(), nonce, std::string(magic, 8) + "-key", dk, kKey, ct, tag))
    return Fail(err, "key wrap failed");
  wrapped->assign(reinterpret_cast<const char*>(nonce), kNonce);
  wrapped->append(reinterpret_cast<const char*>(ct), kKey);
  wrapped->append(reinterpret_cast<const char*>(tag), kTag);
  *source = kKeyFile;
  return true;
}

bool UnwrapDevice(const char* magic, const SealKey& k, uint8_t source, const std::string& wrapped,
                  unsigned char* dk, std::string* err) {
  if (source != kKeyFile) return Fail(err, What(k) + " was encrypted with Windows DPAPI (open it on that PC)", ASR_ERR_ACCESS_DENIED);
  if (wrapped.size() != kNonce + kKey + kTag) return Fail(err, What(k) + " key is damaged", ASR_ERR_FORMAT);
  Secret mk(kKey);
  if (!MasterKey(k, false, mk.b.data(), err)) return false;
  const auto* w = reinterpret_cast<const unsigned char*>(wrapped.data());
  unsigned char tag[kTag];
  std::memcpy(tag, w + kNonce + kKey, kTag);
  unsigned char out[kKey + 16];
  if (!Gcm(false, mk.b.data(), w, std::string(magic, 8) + "-key", w + kNonce, kKey, out, tag)) {
    WipeBytes(out, sizeof out);
    return Fail(err, "cannot open the " + What(k) + ": wrong key file or the file was altered", ASR_ERR_ACCESS_DENIED);
  }
  std::memcpy(dk, out, kKey);
  WipeBytes(out, sizeof out);
  return true;
}
#endif

}  // namespace

bool SealAvailable() { return SEA_SECURE_BACKEND != 0; }

bool HasMagic(const std::string& data, const char magic[8]) {
  return data.size() >= 8 && std::memcmp(data.data(), magic, 8) == 0;
}

int SealSource(const std::string& sealed, const char magic[8]) {
  return HasMagic(sealed, magic) && sealed.size() > 8 ? static_cast<unsigned char>(sealed[8]) : 0;
}

bool SealInPlace(const char magic[8], std::string* buf, const SealKey& key, std::string* err) {
#if SEA_SECURE_BACKEND == 0
  (void)magic;
  (void)buf;
  (void)key;
  return Fail(err, "encryption is not available in this build (Windows CNG / OpenSSL)", ASR_ERR_CRYPTO_UNAVAILABLE);
#else
  if (!buf) return Fail(err, "nothing to seal", ASR_ERR_INVALID_ARGUMENT);
  const size_t n = buf->size();
  if (n > kMaxPlain) return Fail(err, What(key) + " too large");
  Secret dk(kKey);
  unsigned char nonce[kNonce], tag[kTag];
  if (!Random(nonce, kNonce)) return Fail(err, "no random source" + CngErr());
  uint8_t source = 0;
  std::string wrap;
  if (!key.passphrase.empty()) {
    unsigned char salt[kSalt];
    if (!Random(salt, kSalt)) return Fail(err, "no random source" + CngErr());
    if (!Pbkdf2(key.passphrase, salt, kIterations, dk.b.data())) return Fail(err, "key derivation failed" + CngErr());
    ByteWriter w;
    w.Raw(salt, kSalt);
    w.U32(kIterations);
    wrap = w.bytes();
    source = kKeyPassphrase;
  } else {
    if (!Random(dk.b.data(), kKey)) return Fail(err, "no random source" + CngErr());
    if (!WrapDevice(magic, key, dk.b.data(), &source, &wrap, err)) return false;
  }
  ByteWriter w;
  w.Raw(magic, 8);
  w.U8(source);
  w.U8(kCipherAesGcm);
  w.U16(0);
  w.U32(static_cast<uint32_t>(wrap.size()));
  w.Raw(wrap.data(), wrap.size());
  w.Raw(nonce, kNonce);
  w.U64(n);
  const std::string aad = w.bytes();
  const size_t at = aad.size();
  /* the header goes in front of the plaintext, which is encrypted where it
   * is: no second copy of a large archive (room reserved by the caller) */
  if (buf->capacity() < at + n + kTag) { /* grown by hand: the old plaintext is wiped, not just freed */
    std::string t;
    t.reserve(at + n + kTag);
    t.assign(*buf);
    WipeString(buf);
    buf->swap(t);
  }
  buf->insert(0, aad);
  unsigned char* p = reinterpret_cast<unsigned char*>(&(*buf)[at]);
#if SEA_SECURE_BACKEND == 1
  /* CNG: kept on two buffers (in-place use not verified on Windows) */
  std::string src(buf->data() + at, n);
  const bool ok = Gcm(true, dk.b.data(), nonce, aad, reinterpret_cast<const unsigned char*>(src.data()), n, p, tag);
  WipeString(&src);
#else
  const bool ok = Gcm(true, dk.b.data(), nonce, aad, p, n, p, tag);
#endif
  if (!ok) {
    WipeString(buf);
    return Fail(err, "encryption failed" + CngErr());
  }
  buf->append(reinterpret_cast<const char*>(tag), kTag);
  return true;
#endif
}

bool SealBytes(const char magic[8], const std::string& plain, const SealKey& key, std::string* sealed,
               std::string* err) {
  std::string buf;
  buf.reserve(plain.size() + kSealRoom);
  buf.assign(plain);
  if (!SealInPlace(magic, &buf, key, err)) return false;
  *sealed = std::move(buf);
  return true;
}

bool OpenBytes(const char magic[8], const std::string& data, const SealKey& key, std::string* plain,
               std::string* err) {
  if (!HasMagic(data, magic)) return Fail(err, "not an encrypted " + What(key), ASR_ERR_FORMAT);
#if SEA_SECURE_BACKEND == 0
  (void)plain;
  return Fail(err, "this build cannot decrypt the " + What(key) + " (no crypto backend)", ASR_ERR_CRYPTO_UNAVAILABLE);
#else
  ByteReader r(data, 8);
  const uint8_t source = r.U8();
  const uint8_t cipher = r.U8();
  r.U16();
  const uint32_t wrap_len = r.U32();
  if (!r.ok()) return Fail(err, What(key) + " is truncated", ASR_ERR_FORMAT);
  if (cipher != kCipherAesGcm) return Fail(err, "unknown cipher in the " + What(key), ASR_ERR_FORMAT);
  if (wrap_len > 4096) return Fail(err, What(key) + " is damaged", ASR_ERR_FORMAT);
  const std::string wrap = r.Bytes(wrap_len);
  const std::string nonce = r.Bytes(kNonce);
  const uint64_t n = r.U64();
  if (!r.ok() || n > kMaxPlain || r.left() != n + kTag) return Fail(err, What(key) + " is truncated", ASR_ERR_FORMAT);
  const size_t at = r.pos();
  const std::string aad = data.substr(0, at);
  Secret dk(kKey);
  if (source == kKeyPassphrase) {
    if (key.passphrase.empty()) return Fail(err, "the " + What(key) + " needs its passphrase", ASR_ERR_PASSPHRASE_REQUIRED);
    ByteReader wr(wrap);
    const std::string salt = wr.Bytes(kSalt);
    const uint32_t iters = wr.U32();
    if (!wr.done() || iters == 0 || iters > kMaxIterations) return Fail(err, What(key) + " key is damaged", ASR_ERR_FORMAT);
    if (!Pbkdf2(key.passphrase, reinterpret_cast<const unsigned char*>(salt.data()), iters, dk.b.data()))
      return Fail(err, "key derivation failed" + CngErr());
  } else if (!UnwrapDevice(magic, key, source, wrap, dk.b.data(), err)) {
    return false;
  }
  std::string out(static_cast<size_t>(n) + 16, '\0');
  unsigned char tag[kTag];
  std::memcpy(tag, data.data() + at + n, kTag);
  if (!Gcm(false, dk.b.data(), reinterpret_cast<const unsigned char*>(nonce.data()), aad,
           reinterpret_cast<const unsigned char*>(data.data() + at), static_cast<size_t>(n),
           reinterpret_cast<unsigned char*>(&out[0]), tag)) {
    WipeString(&out);
    return Fail(err, source == kKeyPassphrase ? "cannot open the " + What(key) + ": wrong passphrase or the file was altered"
                                              : "cannot open the " + What(key) + ": it was altered or damaged", ASR_ERR_ACCESS_DENIED);
  }
  out.resize(static_cast<size_t>(n));
  *plain = std::move(out);
  return true;
#endif
}

}  // namespace sherpa_embed_asr
