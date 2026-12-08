/**
 * @file secure_blob.hpp
 * @brief Encrypt any bytes for disk: the one sealing format of the library
 *        (the voiceprint store, settings packs, saved sessions). Internal.
 *        docs/STORAGE.md.
 *
 * Layout (all little-endian; everything before the ciphertext is the AAD):
 *   magic[8] | key source u8 | cipher u8 (1 = AES-256-GCM) | 0 u16 |
 *   wrap_len u32 | wrap | nonce[12] | n u64 | ciphertext[n] | tag[16]
 * The voiceprint store's SEAVPE01 is this layout (older stores open as before).
 *
 * Key sources:
 *   1 DPAPI      (Windows): a random data key wrapped for this Windows user;
 *   2 key file   (elsewhere): the data key wrapped by AES-256-GCM under a
 *                256-bit master key file (0600, refused when others can read);
 *   3 passphrase (any OS, portable): key = PBKDF2-HMAC-SHA256(passphrase,
 *                salt[16], iterations); wrap = salt | iterations u32.
 * 1 / 2 bind the file to this user / machine; 3 opens anywhere with the
 * passphrase. Plaintext and keys are wiped after use.
 */
#ifndef SHERPA_EMBED_ASR_SECURE_BLOB_HPP_
#define SHERPA_EMBED_ASR_SECURE_BLOB_HPP_

#include <string>

namespace sherpa_embed_asr {

struct SealKey {
  std::string passphrase; /* non-empty: key source 3 (portable) */
  std::string key_file;   /* key source 2: the master key file (created on the first seal) */
  std::string label;      /* "voiceprint store", "session" ...: for messages */
};

/* An encryption backend is compiled in (Windows CNG + DPAPI, or OpenSSL). */
bool SealAvailable();

bool HasMagic(const std::string& data, const char magic[8]);

bool SealBytes(const char magic[8], const std::string& plain, const SealKey& key, std::string* sealed,
               std::string* err);
/* *buf (plaintext) becomes the sealed blob, encrypted where it is: a large
 * archive is not held twice. Reserve kSealRoom past its size first, or it is
 * grown (the old plaintext wiped). On failure *buf is wiped. */
constexpr size_t kSealRoom = 8192; /* header (with a wrapped key) and tag */
bool SealInPlace(const char magic[8], std::string* buf, const SealKey& key, std::string* err);
/* false: not this magic / wrong user, key file or passphrase / altered (*err) */
bool OpenBytes(const char magic[8], const std::string& sealed, const SealKey& key, std::string* plain,
               std::string* err);
/* the key source of a sealed blob (0 when it is not one) */
int SealSource(const std::string& sealed, const char magic[8]);

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_SECURE_BLOB_HPP_ */
