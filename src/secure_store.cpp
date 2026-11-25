/**
 * @file secure_store.cpp
 * @brief Encrypted voiceprint store (see secure_store.hpp): the OEDSTOR2 bytes
 *        sealed as SEAVPE01 (secure_blob.hpp) and written atomically (file_io.hpp).
 */
#include "secure_store.hpp"

#include <string>

#include "file_io.hpp"
#include "oed/store.hpp"
#include "secure_blob.hpp"

namespace sherpa_embed_asr {
namespace {

constexpr char kMagic[8] = {'S', 'E', 'A', 'V', 'P', 'E', '0', '1'};
constexpr uint64_t kMaxFile = 256u << 20;

SealKey KeyFor(const SecureStoreOptions& opt, const std::string& store) {
  SealKey k;
  k.key_file = opt.key_file.empty() ? store + ".key" : opt.key_file; /* non-Windows */
  k.label = "voiceprint store";
  return k;
}

}  // namespace

bool SecureStoreAvailable() { return SealAvailable(); }

bool IsEncryptedStoreFile(const std::string& path) {
  std::string data, err;
  return ReadFileBytes(path, kMaxFile, &data, &err) == 1 && HasMagic(data, kMagic);
}

StoreLoad LoadSecureStore(const std::string& path, const SecureStoreOptions& opt, oed::Store* store,
                          std::string* err) {
  std::string data;
  const int r = ReadFileBytes(path, kMaxFile, &data, err);
  if (r == 0) return StoreLoad::kMissing;
  if (r < 0) return StoreLoad::kFailed;
  if (HasMagic(data, "OEDSTOR2")) { /* an older, unencrypted store */
    oed::Store loaded;
    const bool ok = loaded.LoadBytes(data, err);
    WipeString(&data);
    if (!ok) return StoreLoad::kFailed;
    *store = std::move(loaded);
    return StoreLoad::kLoadedPlain;
  }
  if (!HasMagic(data, kMagic)) {
    if (err) *err = "not a voiceprint store";
    return StoreLoad::kFailed;
  }
  std::string bytes;
  if (!OpenBytes(kMagic, data, KeyFor(opt, path), &bytes, err)) return StoreLoad::kFailed;
  oed::Store loaded;
  const bool ok = loaded.LoadBytes(bytes, err);
  WipeString(&bytes);
  if (!ok) return StoreLoad::kFailed;
  *store = std::move(loaded);
  return StoreLoad::kLoaded;
}

bool SaveSecureStore(const std::string& path, const SecureStoreOptions& opt, const oed::Store& store,
                     std::string* err) {
  std::string plain = store.SaveBytes();
  if (!opt.encrypt) {
    const bool ok = WritePrivateFileAtomic(path, plain, err);
    WipeString(&plain);
    return ok;
  }
  std::string sealed;
  const bool ok = SealBytes(kMagic, plain, KeyFor(opt, path), &sealed, err);
  WipeString(&plain);
  if (!ok) {
    if (err && !SealAvailable())
      *err = "voiceprint encryption is not available in this build (Windows CNG / OpenSSL); not saved";
    return false;
  }
  return WritePrivateFileAtomic(path, sealed, err);
}

}  // namespace sherpa_embed_asr
