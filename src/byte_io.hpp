/**
 * @file byte_io.hpp
 * @brief Little-endian byte writer / bounds-checked reader for the library's
 *        binary files (archives, sealed blobs, saved engine state). Internal.
 *
 * The reader never allocates more than the bytes it has: a hostile length
 * makes it fail, not reserve.
 */
#ifndef SHERPA_EMBED_ASR_BYTE_IO_HPP_
#define SHERPA_EMBED_ASR_BYTE_IO_HPP_

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace sherpa_embed_asr {

class ByteWriter {
 public:
  std::string& bytes() { return b_; }
  void U8(uint8_t v) { b_.push_back(static_cast<char>(v)); }
  void U16(uint16_t v) { Le(v, 2); }
  void U32(uint32_t v) { Le(v, 4); }
  void U64(uint64_t v) { Le(v, 8); }
  void I32(int32_t v) { Le(static_cast<uint32_t>(v), 4); }
  void I64(int64_t v) { Le(static_cast<uint64_t>(v), 8); }
  void F32(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    U32(u);
  }
  void F64(double v) {
    uint64_t u;
    std::memcpy(&u, &v, 8);
    U64(u);
  }
  void Raw(const void* p, size_t n) { b_.append(static_cast<const char*>(p), n); }
  void Str(const std::string& s) {
    U64(s.size());
    b_ += s;
  }
  void F32s(const std::vector<float>& v) {
    U64(v.size());
    for (float x : v) F32(x);
  }
  void F64s(const std::vector<double>& v) {
    U64(v.size());
    for (double x : v) F64(x);
  }

 private:
  void Le(uint64_t v, int n) {
    for (int i = 0; i < n; ++i) b_.push_back(static_cast<char>((v >> (8 * i)) & 0xff));
  }
  std::string b_;
};

class ByteReader {
 public:
  ByteReader(const std::string& b, size_t at = 0) : b_(b), i_(at) {}
  /* it keeps a reference: a temporary would be gone at the first read */
  ByteReader(std::string&&, size_t = 0) = delete;
  bool ok() const { return ok_; }
  size_t pos() const { return i_; }
  size_t left() const { return ok_ && i_ <= b_.size() ? b_.size() - i_ : 0; }
  bool done() const { return ok_ && i_ == b_.size(); }
  void Fail() { ok_ = false; } /* a value that parsed but makes no sense */

  uint8_t U8() { return static_cast<uint8_t>(Le(1)); }
  uint16_t U16() { return static_cast<uint16_t>(Le(2)); }
  uint32_t U32() { return static_cast<uint32_t>(Le(4)); }
  uint64_t U64() { return Le(8); }
  int32_t I32() { return static_cast<int32_t>(U32()); }
  int64_t I64() { return static_cast<int64_t>(U64()); }
  float F32() {
    const uint32_t u = U32();
    float v;
    std::memcpy(&v, &u, 4);
    return v;
  }
  double F64() {
    const uint64_t u = U64();
    double v;
    std::memcpy(&v, &u, 8);
    return v;
  }
  /* n bytes (n may be any value: checked against what is left) */
  std::string Bytes(uint64_t n) {
    if (!Need(n)) return {};
    std::string s(b_.data() + i_, static_cast<size_t>(n));
    i_ += static_cast<size_t>(n);
    return s;
  }
  std::string Str() { return Bytes(U64()); }
  std::vector<float> F32s() { return Vec<float>(4, [this] { return F32(); }); }
  std::vector<double> F64s() { return Vec<double>(8, [this] { return F64(); }); }
  /* a count of items each at least `min_item` bytes: fails when it cannot fit */
  uint64_t Count(size_t min_item) {
    const uint64_t n = U64();
    if (ok_ && min_item > 0 && n > left() / min_item) ok_ = false;
    return ok_ ? n : 0;
  }

 private:
  bool Need(uint64_t n) {
    if (!ok_ || i_ > b_.size() || n > static_cast<uint64_t>(b_.size() - i_)) ok_ = false;
    return ok_;
  }
  uint64_t Le(int n) {
    if (!Need(static_cast<uint64_t>(n))) return 0;
    uint64_t v = 0;
    for (int k = 0; k < n; ++k) v |= static_cast<uint64_t>(static_cast<unsigned char>(b_[i_ + k])) << (8 * k);
    i_ += static_cast<size_t>(n);
    return v;
  }
  template <typename T, typename F>
  std::vector<T> Vec(size_t width, F get) {
    const uint64_t n = Count(width);
    std::vector<T> v;
    v.reserve(static_cast<size_t>(n));
    for (uint64_t k = 0; k < n && ok_; ++k) v.push_back(get());
    return v;
  }
  const std::string& b_;
  size_t i_;
  bool ok_ = true;
};

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_BYTE_IO_HPP_ */
