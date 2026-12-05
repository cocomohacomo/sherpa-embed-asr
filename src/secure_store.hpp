/**
 * @file secure_store.hpp
 * @brief The voiceprint store (OEDSTOR2, biometric data) encrypted on disk.
 *        Internal; not installed. docs/VOICEPRINT_ENCRYPTION.md.
 *
 * File "SEAVPE01": AES-256-GCM (OS crypto: Windows CNG / OpenSSL libcrypto)
 * with a fresh random 256-bit data key and 96-bit nonce per save; the header
 * (magic, key source, cipher, wrapped key, nonce, length) is authenticated.
 * The data key is wrapped by
 *   - Windows: DPAPI, current user (CryptProtectData): only this Windows
 *     account on this PC can open the file;
 *   - elsewhere: AES-256-GCM under a 256-bit master key in a key file
 *     (default <store>.key, created 0600; refused when group/other can read).
 * Written to a unique <store>.<pid>.<n>.tmp, flushed and renamed over the store (atomic).
 * Plaintext buffers and keys are wiped after use.
 */
#ifndef SHERPA_EMBED_ASR_SECURE_STORE_HPP_
#define SHERPA_EMBED_ASR_SECURE_STORE_HPP_

#include <string>

namespace oed {
class Store;
}

namespace sherpa_embed_asr {

struct SecureStoreOptions {
  bool encrypt = true;  /* false: plain OEDSTOR2 (explicit opt-out only) */
  std::string key_file; /* non-Windows; empty = <store>.key */
};

/* Encryption backend compiled in (Windows CNG + DPAPI, or OpenSSL). */
bool SecureStoreAvailable();

enum class StoreLoad { kMissing, kLoaded, kLoadedPlain, kFailed };

/* kLoadedPlain: an older unencrypted OEDSTOR2 (the caller re-saves it
 * encrypted). kFailed: unreadable / wrong user or key / tampered: *err. */
StoreLoad LoadSecureStore(const std::string& path, const SecureStoreOptions& opt, oed::Store* store,
                          std::string* err);
bool SaveSecureStore(const std::string& path, const SecureStoreOptions& opt, const oed::Store& store,
                     std::string* err);

/* For tests: is the file an encrypted store (magic only). */
bool IsEncryptedStoreFile(const std::string& path);

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_SECURE_STORE_HPP_ */
