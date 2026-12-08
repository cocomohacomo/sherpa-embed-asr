/**
 * @file audio_decode.cpp
 * @brief Audio files to float samples (audio_decode.hpp).
 */
#include "audio_decode.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <system_error>
#include <filesystem>
#include <memory>
#include <cstdio>
#include <vector>

#include "dr_flac.h"
#include "dr_mp3.h"
#include "dr_wav.h"
#define STB_VORBIS_HEADER_ONLY
#define STB_VORBIS_NO_STDIO
#define STB_VORBIS_NO_PUSHDATA_API
#include "stb_vorbis.c"

#include "error_code.hpp"
#include "file_io.hpp"
#include "path_util.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <mfapi.h>
#include <mferror.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#endif

namespace sherpa_embed_asr {
namespace {

constexpr uint64_t kMaxFile = 4ull << 30;
constexpr uint64_t kMaxSamples = 1ull << 31; /* floats (8 GB): beyond is not a meeting recording */
constexpr size_t kChunk = 4096;              /* frames per read */

enum class Kind { kUnknown, kWav, kFlac, kMp3, kOgg, kOpus, kCaf, kOs /* MP4 / ADTS AAC / ASF: the OS decoder */ };

bool Fail(std::string* err, const std::string& m, int32_t code) {
  if (err) *err = m;
  NoteErrorCode(code);
  return false;
}

bool Is(const unsigned char* p, size_t n, size_t at, const char* tag) {
  const size_t k = std::strlen(tag);
  return n >= at + k && std::memcmp(p + at, tag, k) == 0;
}

/* an ID3v2 tag in front (MP3, sometimes FLAC): its length */
size_t Id3Size(const unsigned char* p, size_t n) {
  if (n < 10 || !Is(p, n, 0, "ID3")) return 0;
  const size_t sz = (size_t(p[6] & 0x7f) << 21) | (size_t(p[7] & 0x7f) << 14) | (size_t(p[8] & 0x7f) << 7) | (p[9] & 0x7f);
  return 10 + sz + ((p[5] & 0x10) ? 10 : 0);
}

Kind Detect(const unsigned char* p, size_t n) {
  if (Is(p, n, 0, "RIFF") || Is(p, n, 0, "RIFX") || Is(p, n, 0, "RF64") || Is(p, n, 0, "riff") ||
      (Is(p, n, 0, "FORM") && (Is(p, n, 8, "AIFF") || Is(p, n, 8, "AIFC"))))
    return Kind::kWav;
  if (Is(p, n, 0, "fLaC")) return Kind::kFlac;
  if (Is(p, n, 0, "OggS")) {
    for (size_t i = 0; i + 8 <= std::min<size_t>(n, 256); ++i)
      if (std::memcmp(p + i, "OpusHead", 8) == 0) return Kind::kOpus;
    return Kind::kOgg;
  }
  if (Is(p, n, 0, "caff")) return Kind::kCaf;
  if (Is(p, n, 4, "ftyp")) return Kind::kOs; /* MP4 / M4A */
  static const unsigned char kAsf[4] = {0x30, 0x26, 0xB2, 0x75};
  if (n >= 4 && std::memcmp(p, kAsf, 4) == 0) return Kind::kOs; /* WMA */
  const size_t id3 = Id3Size(p, n);
  if (id3 > 0 && id3 < n) {
    if (Is(p, n, id3, "fLaC")) return Kind::kFlac;
    return Kind::kMp3;
  }
  if (n >= 2 && p[0] == 0xFF && (p[1] & 0xE0) == 0xE0) {
    /* MPEG audio frame sync: layer bits 00 = ADTS AAC, else MP1/2/3 */
    return ((p[1] >> 1) & 3) == 0 ? Kind::kOs : Kind::kMp3;
  }
  return Kind::kUnknown;
}

/* Bytes to decode: a buffer, or an open file read in place (a long file is
 * then never copied into memory whole: only its PCM is held). */
struct Source {
  const unsigned char* mem = nullptr;
  FILE* file = nullptr;
  uint64_t size = 0;
  uint64_t pos = 0;
  bool owns = false; /* a reader's file: closed with it */
  Source() = default;
  Source(const Source&) = delete;
  Source& operator=(const Source&) = delete;
  ~Source() {
    if (owns && file) std::fclose(file);
  }
  size_t Read(void* buf, size_t n) {
    if (mem) {
      const size_t k = static_cast<size_t>(std::min<uint64_t>(n, size - pos));
      std::memcpy(buf, mem + pos, k);
      pos += k;
      return k;
    }
    const size_t k = std::fread(buf, 1, n, file);
    pos += k;
    return k;
  }
  bool Seek(int64_t off, int origin /* 0 set, 1 cur, 2 end */) {
    const int64_t base = origin == 0 ? 0 : (origin == 1 ? static_cast<int64_t>(pos) : static_cast<int64_t>(size));
    const int64_t to = base + off;
    if (to < 0 || static_cast<uint64_t>(to) > size) return false;
    if (file && !SeekFile(to)) return false;
    pos = static_cast<uint64_t>(to);
    return true;
  }
  bool SeekFile(int64_t to) {
#if defined(_WIN32)
    return _fseeki64(file, to, SEEK_SET) == 0;
#else
    return fseeko(file, static_cast<off_t>(to), SEEK_SET) == 0;
#endif
  }
  /* bytes at an absolute offset, the read position kept */
  bool ReadAt(uint64_t at, unsigned char* buf, size_t n) {
    if (at > size || n > size - at) return false;
    if (mem) {
      std::memcpy(buf, mem + at, n);
      return true;
    }
    const uint64_t keep = pos;
    const bool ok = SeekFile(static_cast<int64_t>(at)) && std::fread(buf, 1, n, file) == n;
    return SeekFile(static_cast<int64_t>(keep)) && ok;
  }
};

int Origin(int o_set, int o_cur, int o) { return o == o_set ? 0 : (o == o_cur ? 1 : 2); }

size_t SrcRead(void* u, void* b, size_t n) { return static_cast<Source*>(u)->Read(b, n); }
drwav_bool32 WavSeek(void* u, int off, drwav_seek_origin o) {
  return static_cast<Source*>(u)->Seek(off, Origin(DRWAV_SEEK_SET, DRWAV_SEEK_CUR, o)) ? DRWAV_TRUE : DRWAV_FALSE;
}
drwav_bool32 WavTell(void* u, drwav_int64* c) {
  *c = static_cast<drwav_int64>(static_cast<Source*>(u)->pos);
  return DRWAV_TRUE;
}
drflac_bool32 FlacSeek(void* u, int off, drflac_seek_origin o) {
  return static_cast<Source*>(u)->Seek(off, Origin(DRFLAC_SEEK_SET, DRFLAC_SEEK_CUR, o)) ? DRFLAC_TRUE : DRFLAC_FALSE;
}
drflac_bool32 FlacTell(void* u, drflac_int64* c) {
  *c = static_cast<drflac_int64>(static_cast<Source*>(u)->pos);
  return DRFLAC_TRUE;
}
drmp3_bool32 Mp3Seek(void* u, int off, drmp3_seek_origin o) {
  return static_cast<Source*>(u)->Seek(off, Origin(DRMP3_SEEK_SET, DRMP3_SEEK_CUR, o)) ? DRMP3_TRUE : DRMP3_FALSE;
}
drmp3_bool32 Mp3Tell(void* u, drmp3_int64* c) {
  *c = static_cast<drmp3_int64>(static_cast<Source*>(u)->pos);
  return DRMP3_TRUE;
}

bool Grow(DecodedAudio* out, size_t frames) {
  return out->samples.size() + frames * static_cast<size_t>(out->channels) <= kMaxSamples;
}

/* WAV: the stated length up front, so the samples are not grown (and the
 * slack of growth kept). A header may lie: it is only a hint, capped by what
 * the file's bytes can hold (ADPCM, the densest, ~4 bits a sample). */
void ReserveFrames(DecodedAudio* out, uint64_t frames, size_t file_bytes) {
  if (out->channels <= 0 || frames == 0 || frames > kMaxSamples) return;
  const uint64_t n = frames * static_cast<uint64_t>(out->channels);
  if (n <= kMaxSamples && n <= 4ull * file_bytes) out->samples.reserve(static_cast<size_t>(n));
}

bool Finish(DecodedAudio* out, std::string* err) {
  if (out->channels <= 0 || out->sample_rate <= 0) return Fail(err, "audio: no channels / sample rate", ASR_ERR_FORMAT);
  return true;
}

/* A decoder read frame block by frame block (asr_audio_reader_*; the whole
 * file decode drains one). Read: frames into buf (interleaved), 0 at the end
 * once the end checks passed (a cut-off file fails there), -1 on error
 * (*err, the code noted). The readers own their Source. */
struct Reader {
  virtual ~Reader() = default;
  virtual bool Open(std::string*) { return true; }
  virtual int64_t Read(float* buf, int64_t cap, std::string* err) = 0;
  int32_t channels = 0;
  int32_t sample_rate = 0;
  int64_t frames = -1; /* the stated length; -1 = not known */
  std::string format;
  Source src;
  bool done = false;
};

class WavReader final : public Reader {
 public:
  ~WavReader() override {
    if (open_) drwav_uninit(&w_);
  }
  bool Open(std::string* err) override {
    if (!drwav_init(&w_, SrcRead, WavSeek, WavTell, &src, nullptr))
      return Fail(err, "not a readable WAV / AIFF file", ASR_ERR_FORMAT);
    open_ = true;
    channels = static_cast<int32_t>(w_.channels);
    sample_rate = static_cast<int32_t>(w_.sampleRate);
    switch (w_.container) {
      case drwav_container_w64: format = "W64"; break;
      case drwav_container_rf64: format = "RF64"; break;
      case drwav_container_aiff: format = "AIFF"; break;
      default: format = "WAV";
    }
    if (channels <= 0) return Fail(err, "WAV: no channels", ASR_ERR_FORMAT);
    if (w_.totalPCMFrameCount > 0) frames = static_cast<int64_t>(w_.totalPCMFrameCount);
    return true;
  }
  int64_t Read(float* buf, int64_t cap, std::string* err) override {
    if (done) return 0;
    const drwav_uint64 got = drwav_read_pcm_frames_f32(&w_, static_cast<drwav_uint64>(cap), buf);
    if (got > 0) {
      read_ += got;
      return static_cast<int64_t>(got);
    }
    done = true;
    return End(err) ? 0 : -1;
  }

 private:
  bool End(std::string* err) {
    const uint64_t n = src.size;
    const uint64_t declared = w_.totalPCMFrameCount;
    const uint64_t pos = w_.dataChunkDataPos;
    const bool riff = w_.container == drwav_container_riff || w_.container == drwav_container_rifx;
    const bool be = w_.container == drwav_container_rifx;
    const bool w64 = w_.container == drwav_container_w64;
    /* fewer frames than dr_wav set out to read */
    if (declared > 0 && read_ < declared)
      return Fail(err, "truncated WAV: fewer frames than the header states", ASR_ERR_FORMAT);
    /* dr_wav trims a data chunk that runs past the end of the file to what is
     * there, so its frame count cannot tell a cut-off file: check the size the
     * RIFF data chunk declares against the bytes present (0 and 0xFFFFFFFF are
     * "not known", as a recorder that stopped early writes) */
    unsigned char h[8];
    if (riff && pos >= 8 && pos <= n && src.ReadAt(pos - 8, h, 8)) {
      if (std::memcmp(h, "data", 4) == 0) {
        const uint32_t size = be ? (uint32_t(h[4]) << 24 | uint32_t(h[5]) << 16 | uint32_t(h[6]) << 8 | h[7])
                                 : (uint32_t(h[7]) << 24 | uint32_t(h[6]) << 16 | uint32_t(h[5]) << 8 | h[4]);
        if (size != 0 && size != 0xFFFFFFFFu && size > n - pos) /* no overflow: pos <= n */
          return Fail(err, "truncated WAV: the data chunk runs past the end of the file", ASR_ERR_FORMAT);
      }
    }
    /* W64: the data chunk is a 16-byte GUID and a 64-bit size that counts its
     * own 24-byte header (dr_wav trims it as for RIFF) */
    if (w64 && pos >= 24 && pos <= n && src.ReadAt(pos - 8, h, 8)) {
      uint64_t size = 0;
      for (int i = 7; i >= 0; --i) size = size << 8 | h[i];
      if (size >= 24 && size - 24 > n - pos)
        return Fail(err, "truncated W64: the data chunk runs past the end of the file", ASR_ERR_FORMAT);
    }
    return true;
  }
  drwav w_{};
  bool open_ = false;
  uint64_t read_ = 0;
};

class FlacReader final : public Reader {
 public:
  ~FlacReader() override {
    if (f_) drflac_close(f_);
  }
  bool Open(std::string* err) override {
    f_ = drflac_open(SrcRead, FlacSeek, FlacTell, &src, nullptr);
    if (!f_) return Fail(err, "not a readable FLAC file", ASR_ERR_FORMAT);
    channels = f_->channels;
    sample_rate = static_cast<int32_t>(f_->sampleRate);
    format = "FLAC";
    if (f_->totalPCMFrameCount > 0) frames = static_cast<int64_t>(f_->totalPCMFrameCount);
    return true;
  }
  int64_t Read(float* buf, int64_t cap, std::string* err) override {
    if (done) return 0;
    const drflac_uint64 got = drflac_read_pcm_frames_f32(f_, static_cast<drflac_uint64>(cap), buf);
    if (got > 0) {
      read_ += got;
      return static_cast<int64_t>(got);
    }
    done = true;
    const uint64_t declared = f_->totalPCMFrameCount; /* 0 = not stated in STREAMINFO */
    if (declared > 0 && channels > 0 && read_ < declared)
      return Fail(err, "truncated FLAC: fewer frames than STREAMINFO states", ASR_ERR_FORMAT) ? 0 : -1;
    return 0;
  }

 private:
  drflac* f_ = nullptr;
  uint64_t read_ = 0;
};

class Mp3Reader final : public Reader {
 public:
  ~Mp3Reader() override {
    if (open_) drmp3_uninit(&m_);
  }
  bool Open(std::string* err) override {
    if (!drmp3_init(&m_, SrcRead, Mp3Seek, Mp3Tell, nullptr, &src, nullptr))
      return Fail(err, "not a readable MP3 file", ASR_ERR_FORMAT);
    open_ = true;
    channels = static_cast<int32_t>(m_.channels);
    sample_rate = static_cast<int32_t>(m_.sampleRate);
    format = "MP3";
    return true;
  }
  int64_t Read(float* buf, int64_t cap, std::string* err) override {
    if (done) return 0;
    const drmp3_uint64 got = drmp3_read_pcm_frames_f32(&m_, static_cast<drmp3_uint64>(cap), buf);
    if (got > 0) {
      read_ += got;
      return static_cast<int64_t>(got);
    }
    done = true;
    if (read_ == 0) return Fail(err, "no MP3 frames", ASR_ERR_FORMAT) ? 0 : -1;
    return 0;
  }

 private:
  drmp3 m_{};
  bool open_ = false;
  uint64_t read_ = 0;
};

bool DecodeOgg(const void* d, size_t n, DecodedAudio* out, std::string* err) {
  if (n > static_cast<size_t>(INT32_MAX)) return Fail(err, "Ogg file too large", ASR_ERR_FORMAT);
  /* stb_vorbis allocates from a buffer of ours: its failed opens leave
   * scratch allocations behind with malloc, never with the buffer, which is
   * freed here whatever happens. Too small: retried larger (64 MB at most). */
  int e = 0;
  stb_vorbis* v = nullptr;
  std::vector<char> arena;
  for (size_t cap = size_t{1} << 20; cap <= (size_t{64} << 20); cap *= 4) {
    arena.assign(cap, 0);
    stb_vorbis_alloc a{arena.data(), static_cast<int>(arena.size())};
    v = stb_vorbis_open_memory(static_cast<const unsigned char*>(d), static_cast<int>(n), &e, &a);
    if (v || e != VORBIS_outofmem) break;
  }
  if (!v) return Fail(err, "not a readable Ogg Vorbis file", ASR_ERR_FORMAT);
  const stb_vorbis_info info = stb_vorbis_get_info(v);
  out->channels = info.channels;
  out->sample_rate = static_cast<int32_t>(info.sample_rate);
  out->format = "OGG";
  std::vector<float> buf(kChunk * std::max(1, info.channels));
  bool ok = info.channels > 0;
  while (ok) {
    const int got = stb_vorbis_get_samples_float_interleaved(v, info.channels, buf.data(), static_cast<int>(buf.size()));
    if (got <= 0) break;
    if (!Grow(out, static_cast<size_t>(got))) ok = false;
    else out->samples.append(buf.data(), static_cast<size_t>(got) * info.channels);
  }
  stb_vorbis_close(v);
  return ok ? Finish(out, err) : Fail(err, "audio too long", ASR_ERR_FORMAT);
}

/* CAF with linear PCM (integer 8/16/24/32 or float 32/64, either byte order) */
uint64_t Be(const unsigned char* p, int k) {
  uint64_t v = 0;
  for (int i = 0; i < k; ++i) v = (v << 8) | p[i];
  return v;
}

class CafReader final : public Reader {
 public:
  bool Open(std::string* err) override {
    const uint64_t n = src.size;
    uint64_t at = 8;
    bool have_desc = false, have_data = false;
    uint32_t bpp = 0, ch = 0;
    double rate = 0.0;
    uint64_t data_at = 0, data_n = 0;
    while (at + 12 <= n) {
      unsigned char t[12];
      if (!src.ReadAt(at, t, 12)) return Fail(err, "cannot read the CAF file", ASR_ERR_IO);
      const int64_t size = static_cast<int64_t>(Be(t + 4, 8));
      at += 12;
      const uint64_t left = n - at;
      /* -1: the (last) data chunk runs to the end of the file; any other size
       * past the end is a cut-off file */
      if (size < -1) return Fail(err, "CAF: bad chunk size", ASR_ERR_FORMAT);
      if (size == -1 && std::memcmp(t, "data", 4) != 0)
        return Fail(err, "CAF: only the data chunk may run to the end of the file", ASR_ERR_FORMAT);
      if (size >= 0 && static_cast<uint64_t>(size) > left)
        return Fail(err, "truncated CAF: a chunk runs past the end of the file", ASR_ERR_FORMAT);
      const uint64_t len = size < 0 ? left : static_cast<uint64_t>(size);
      if (std::memcmp(t, "desc", 4) == 0 && len >= 32) {
        unsigned char d[32];
        if (!src.ReadAt(at, d, 32)) return Fail(err, "cannot read the CAF file", ASR_ERR_IO);
        const uint64_t r = Be(d, 8);
        std::memcpy(&rate, &r, 8);
        if (std::memcmp(d + 8, "lpcm", 4) != 0)
          return Fail(err, "CAF: only linear PCM is supported (" + std::string(reinterpret_cast<const char*>(d + 8), 4) + ")",
                      ASR_ERR_UNSUPPORTED);
        const uint32_t flags = static_cast<uint32_t>(Be(d + 12, 4));
        is_float_ = flags & 1;
        little_ = flags & 2;
        bpp = static_cast<uint32_t>(Be(d + 16, 4));
        ch = static_cast<uint32_t>(Be(d + 24, 4));
        bits_ = static_cast<uint32_t>(Be(d + 28, 4));
        have_desc = true;
      } else if (std::memcmp(t, "data", 4) == 0 && len >= 4) {
        data_at = at + 4; /* edit count first */
        data_n = len - 4;
        have_data = true;
      }
      at += len;
    }
    if (at < n) return Fail(err, "truncated CAF: a cut-off chunk header at the end", ASR_ERR_FORMAT);
    if (!have_desc || !have_data) return Fail(err, "not a readable CAF file", ASR_ERR_FORMAT);
    bytes_ = bits_ / 8;
    const bool ok_int = !is_float_ && (bits_ == 8 || bits_ == 16 || bits_ == 24 || bits_ == 32);
    const bool ok_float = is_float_ && (bits_ == 32 || bits_ == 64);
    if (ch == 0 || ch > 64 || !(rate > 0 && rate < 1e7) || (!ok_int && !ok_float) || bpp != bytes_ * ch)
      return Fail(err, "CAF: unsupported PCM layout", ASR_ERR_UNSUPPORTED);
    channels = static_cast<int32_t>(ch);
    sample_rate = static_cast<int32_t>(std::lround(rate));
    format = "CAF";
    if (data_n % bpp != 0) return Fail(err, "truncated CAF: the audio data ends inside a frame", ASR_ERR_FORMAT);
    if (data_n / bytes_ > kMaxSamples) return Fail(err, "audio too long", ASR_ERR_FORMAT);
    left_ = data_n / bpp;
    frames = static_cast<int64_t>(left_);
    if (!src.Seek(static_cast<int64_t>(data_at), 0)) return Fail(err, "cannot read the CAF file", ASR_ERR_IO);
    return true;
  }
  int64_t Read(float* buf, int64_t cap, std::string* err) override {
    if (done) return 0;
    const uint64_t want_frames = std::min<uint64_t>(left_, static_cast<uint64_t>(std::min<int64_t>(cap, kChunk)));
    if (want_frames == 0) {
      done = true;
      return 0;
    }
    const size_t count = static_cast<size_t>(want_frames) * static_cast<size_t>(channels);
    blk_.resize(count * bytes_);
    if (src.Read(blk_.data(), blk_.size()) != blk_.size()) {
      done = true;
      return Fail(err, "cannot read the CAF file", ASR_ERR_IO) ? 0 : -1;
    }
    for (size_t i = 0; i < count; ++i) {
      const unsigned char* s = blk_.data() + i * bytes_;
      uint64_t u = 0;
      for (uint32_t k = 0; k < bytes_; ++k) u |= uint64_t(little_ ? s[k] : s[bytes_ - 1 - k]) << (8 * k);
      float v;
      if (is_float_ && bits_ == 32) {
        const uint32_t w = static_cast<uint32_t>(u);
        std::memcpy(&v, &w, 4);
      } else if (is_float_) {
        double dv;
        std::memcpy(&dv, &u, 8);
        v = static_cast<float>(dv);
      } else if (bits_ == 8) {
        v = static_cast<float>(static_cast<int8_t>(u)) / 128.f; /* CAF 8-bit PCM is signed */
      } else {
        const int shift = 64 - static_cast<int>(bits_);
        const int64_t sv = static_cast<int64_t>(u << shift) >> shift;
        v = static_cast<float>(static_cast<double>(sv) / static_cast<double>(1ull << (bits_ - 1)));
      }
      buf[i] = v;
    }
    left_ -= want_frames;
    return static_cast<int64_t>(want_frames);
  }

 private:
  bool is_float_ = false, little_ = false;
  uint32_t bits_ = 0, bytes_ = 0;
  uint64_t left_ = 0;
  std::vector<unsigned char> blk_;
};

/* a whole decode served in blocks (Ogg Vorbis, the OS decoder) */
class MemReader final : public Reader {
 public:
  explicit MemReader(DecodedAudio&& d) : d_(std::move(d)) {
    channels = d_.channels;
    sample_rate = d_.sample_rate;
    format = d_.format;
    frames = channels > 0 ? static_cast<int64_t>(d_.samples.size() / static_cast<size_t>(channels)) : 0;
  }
  int64_t Read(float* buf, int64_t cap, std::string*) override {
    const size_t ch = static_cast<size_t>(std::max(1, channels));
    const size_t left = (d_.samples.size() - at_) / ch;
    const size_t k = std::min<size_t>(left, static_cast<size_t>(cap));
    if (k == 0) {
      d_.samples = SampleBuffer{}; /* the end: the memory goes back now */
      at_ = 0;
      return 0;
    }
    std::memcpy(buf, d_.samples.data() + at_, k * ch * sizeof(float));
    at_ += k * ch;
    return static_cast<int64_t>(k);
  }

 private:
  DecodedAudio d_;
  size_t at_ = 0;
};

#if defined(_WIN32)
template <typename T>
struct ComPtr {
  T* p = nullptr;
  ~ComPtr() {
    if (p) p->Release();
  }
  T** operator&() { return &p; }
  T* operator->() const { return p; }
};

std::string MfFormat(const GUID& g) {
  if (g == MFAudioFormat_AAC) return "AAC";
  if (g == MFAudioFormat_MP3) return "MP3";
  if (g == MFAudioFormat_WMAudioV8 || g == MFAudioFormat_WMAudioV9 || g == MFAudioFormat_WMAudio_Lossless) return "WMA";
  if (g == MFAudioFormat_ALAC) return "ALAC";
  if (g == MFAudioFormat_FLAC) return "FLAC";
  return "MF";
}

std::string Hr(HRESULT hr) {
  char b[32];
  std::snprintf(b, sizeof b, " (HRESULT 0x%08lX)", static_cast<unsigned long>(hr));
  return b;
}

/* M4A / MP4 / AAC / WMA through Media Foundation (the OS's licensed decoders) */
bool DecodeWithMediaFoundation(const std::string& path, DecodedAudio* out, std::string* err) {
  const HRESULT co = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
  const bool co_owned = SUCCEEDED(co); /* RPC_E_CHANGED_MODE: the host's COM, leave it */
  HRESULT hr = MFStartup(MF_VERSION, MFSTARTUP_LITE);
  if (FAILED(hr)) {
    if (co_owned) CoUninitialize();
    return Fail(err, "Media Foundation is not available" + Hr(hr), ASR_ERR_UNSUPPORTED);
  }
  bool ok = false;
  std::string why;
  int32_t code = ASR_ERR_FORMAT;
  {
    ComPtr<IMFSourceReader> reader;
    const std::wstring w = FsPath(path).wstring();
    hr = MFCreateSourceReaderFromURL(w.c_str(), nullptr, &reader);
    const DWORD audio = static_cast<DWORD>(MF_SOURCE_READER_FIRST_AUDIO_STREAM);
    ComPtr<IMFMediaType> native, want, cur;
    if (FAILED(hr)) {
      why = "Media Foundation cannot open the file" + Hr(hr);
      code = hr == MF_E_UNSUPPORTED_BYTESTREAM_TYPE ? ASR_ERR_UNSUPPORTED : ASR_ERR_FORMAT;
    } else if (FAILED(hr = reader->SetStreamSelection(static_cast<DWORD>(MF_SOURCE_READER_ALL_STREAMS), FALSE)) ||
               FAILED(hr = reader->SetStreamSelection(audio, TRUE)) ||
               FAILED(hr = reader->GetNativeMediaType(audio, 0, &native))) {
      why = "no audio track" + Hr(hr);
    } else if (FAILED(hr = MFCreateMediaType(&want)) || FAILED(hr = want->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Audio)) ||
               FAILED(hr = want->SetGUID(MF_MT_SUBTYPE, MFAudioFormat_Float)) ||
               FAILED(hr = reader->SetCurrentMediaType(audio, nullptr, want.p)) ||
               FAILED(hr = reader->GetCurrentMediaType(audio, &cur))) {
      why = "no decoder for this audio" + Hr(hr);
      code = ASR_ERR_UNSUPPORTED;
    } else {
      GUID sub{};
      native->GetGUID(MF_MT_SUBTYPE, &sub);
      UINT32 ch = 0, rate = 0;
      cur->GetUINT32(MF_MT_AUDIO_NUM_CHANNELS, &ch);
      cur->GetUINT32(MF_MT_AUDIO_SAMPLES_PER_SECOND, &rate);
      out->channels = static_cast<int32_t>(ch);
      out->sample_rate = static_cast<int32_t>(rate);
      out->format = MfFormat(sub);
      ok = ch > 0 && rate > 0;
      /* the time axis follows the samples' timestamps: a gap the decoder
       * reports (stream tick / discontinuity) becomes silence of its length
       * instead of joining the audio on either side (times after it would
       * move earlier). Small jitter (< 50 ms) and the first sample's offset
       * are left as they are. */
      LONGLONG first_ts = -1;
      while (ok) {
        DWORD flags = 0;
        LONGLONG ts = 0; /* 100 ns units */
        ComPtr<IMFSample> sample;
        hr = reader->ReadSample(audio, 0, nullptr, &flags, &ts, &sample);
        if (FAILED(hr)) {
          ok = false;
          why = "decoding failed" + Hr(hr);
          break;
        }
        const bool eos = (flags & MF_SOURCE_READERF_ENDOFSTREAM) != 0;
        if (!sample.p) { /* a stream tick / gap event carries no audio */
          if (eos) break;
          continue;
        }
        /* a sample that cannot be read fails the file: it is never skipped */
        ComPtr<IMFMediaBuffer> buf;
        hr = sample->ConvertToContiguousBuffer(&buf);
        if (FAILED(hr)) {
          ok = false;
          why = "cannot read a decoded sample" + Hr(hr);
          break;
        }
        BYTE* data = nullptr;
        DWORD len = 0;
        hr = buf->Lock(&data, nullptr, &len);
        if (FAILED(hr)) {
          ok = false;
          why = "cannot lock a decoded sample" + Hr(hr);
          break;
        }
        const size_t frame_bytes = sizeof(float) * static_cast<size_t>(ch);
        const size_t n = len / sizeof(float);
        if (first_ts < 0) first_ts = ts;
        const double held_sec = static_cast<double>(out->samples.size() / static_cast<size_t>(ch)) / rate;
        const double gap_sec = static_cast<double>(ts - first_ts) * 1e-7 - held_sec;
        if (len % frame_bytes == 0 && gap_sec >= 0.05) {
          const size_t fill = static_cast<size_t>(gap_sec * rate) * static_cast<size_t>(ch);
          if (out->samples.size() + fill + n <= kMaxSamples) {
            static const std::vector<float> kZeros(1 << 16, 0.f);
            for (size_t done = 0; done < fill;) {
              const size_t k = std::min(fill - done, kZeros.size());
              out->samples.append(kZeros.data(), k);
              done += k;
            }
          }
        }
        if (len % frame_bytes != 0) {
          ok = false;
          why = "decoded sample is not whole frames";
        } else if (out->samples.size() + n > kMaxSamples) {
          ok = false;
          why = "audio too long";
        } else {
          out->samples.append(reinterpret_cast<const float*>(data), n);
        }
        hr = buf->Unlock();
        if (ok && FAILED(hr)) {
          ok = false;
          why = "cannot unlock a decoded sample" + Hr(hr);
        }
        if (!ok || eos) break; /* the last sample can come with the end flag */
      }
      if (!ok && why.empty()) why = "no audio";
    }
  }
  MFShutdown();
  if (co_owned) CoUninitialize();
  return ok ? Finish(out, err) : Fail(err, why, code);
}
#endif

/* the reader for a kind dr_libs / CAF read in place; src is set by the caller */
std::unique_ptr<Reader> NewReader(Kind k) {
  switch (k) {
    case Kind::kWav: return std::make_unique<WavReader>();
    case Kind::kFlac: return std::make_unique<FlacReader>();
    case Kind::kCaf: return std::make_unique<CafReader>();
    case Kind::kMp3: return std::make_unique<Mp3Reader>();
    default: return nullptr;
  }
}

/* a whole decode: the reader drained into out */
bool Drain(Reader& r, DecodedAudio* out, std::string* err) {
  *out = DecodedAudio{};
  out->channels = r.channels;
  out->sample_rate = r.sample_rate;
  out->format = r.format;
  if (out->channels <= 0) return Finish(out, err);
  /* the stated length up front, so the samples are not grown (and the slack
   * of growth kept). A header may lie: it is only a hint, capped by what the
   * file's bytes can hold (ADPCM, the densest, ~4 bits a sample). */
  if (r.frames > 0 && r.format != "FLAC") ReserveFrames(out, static_cast<uint64_t>(r.frames), static_cast<size_t>(r.src.size));
  std::vector<float> buf(kChunk * static_cast<size_t>(out->channels));
  for (;;) {
    const int64_t got = r.Read(buf.data(), static_cast<int64_t>(kChunk), err);
    if (got < 0) return false;
    if (got == 0) break;
    if (!Grow(out, static_cast<size_t>(got))) return Fail(err, "audio too long", ASR_ERR_FORMAT);
    out->samples.append(buf.data(), static_cast<size_t>(got) * static_cast<size_t>(out->channels));
  }
  return Finish(out, err);
}

/* a whole decode of bytes in memory, any kind */
bool DecodeBytes(const unsigned char* p, size_t n, const std::string* path, DecodedAudio* out, std::string* err) {
  *out = DecodedAudio{};
  const Kind k = Detect(p, n);
  if (auto r = NewReader(k)) {
    r->src.mem = p;
    r->src.size = n;
    return r->Open(err) && Drain(*r, out, err);
  }
  switch (k) {
    case Kind::kOgg: return DecodeOgg(p, n, out, err);
    case Kind::kOpus: return Fail(err, "Ogg Opus is not supported (convert to WAV / FLAC / Ogg Vorbis)", ASR_ERR_UNSUPPORTED);
    case Kind::kOs:
#if defined(_WIN32)
      if (path) return DecodeWithMediaFoundation(*path, out, err);
#endif
      (void)path;
      return Fail(err, "M4A / MP4 / AAC / WMA need the OS decoder (Windows); convert to WAV / FLAC / MP3",
                  ASR_ERR_UNSUPPORTED);
    default: break;
  }
  return Fail(err, "not an audio file this library reads (WAV, FLAC, MP3, Ogg Vorbis, AIFF, CAF; M4A / AAC / WMA on Windows)",
              ASR_ERR_FORMAT);
}

/* WAV / FLAC / MP3 / CAF are read from the file in place: the file's bytes
 * are never held whole. nullptr + *err (code noted) when it cannot be;
 * nullptr and an empty *err: another kind, or a file to read whole (the
 * caller reads its bytes, which also gives the not-found / IO errors). */
std::unique_ptr<Reader> OpenFileInPlace(const std::string& path, std::string* err) {
  err->clear();
  std::error_code ec;
  const auto fs_path = FsPath(path);
  const uint64_t size = std::filesystem::file_size(fs_path, ec);
  if (ec || size == 0 || size > kMaxFile) return nullptr;
#if defined(_WIN32)
  FILE* f = _wfopen(fs_path.c_str(), L"rb");
#else
  FILE* f = std::fopen(path.c_str(), "rb");
#endif
  if (!f) return nullptr;
  unsigned char head[256];
  const size_t hn = std::fread(head, 1, sizeof head, f);
  Kind k = Detect(head, hn);
  const size_t id3 = Id3Size(head, hn);
  if (id3 > 0 && id3 < size) { /* the tag can be longer than the head read */
    unsigned char tag[4] = {0, 0, 0, 0};
    Source probe;
    probe.file = f;
    probe.size = size;
    k = probe.ReadAt(id3, tag, 4) && std::memcmp(tag, "fLaC", 4) == 0 ? Kind::kFlac : Kind::kMp3;
  }
  auto r = NewReader(k);
  if (!r) {
    std::fclose(f);
    return nullptr;
  }
  r->src.file = f;
  r->src.owns = true;
  r->src.size = size;
  if (!r->src.SeekFile(0)) {
    Fail(err, "cannot read " + path, ASR_ERR_IO);
    return nullptr;
  }
  if (!r->Open(err)) return nullptr;
  return r;
}

}  // namespace

bool DecodeAudioFile(const std::string& path, DecodedAudio* out, std::string* err) {
  std::string why;
  if (auto r = OpenFileInPlace(path, &why)) return Drain(*r, out, err);
  if (!why.empty()) {
    *out = DecodedAudio{};
    if (err) *err = why;
    return false;
  }
  std::string data;
  const int r = ReadFileBytes(path, kMaxFile, &data, &why);
  if (r == 0) return Fail(err, "no such file: " + path, ASR_ERR_NOT_FOUND);
  if (r < 0) return Fail(err, why, why.find("too large") != std::string::npos ? ASR_ERR_FORMAT : ASR_ERR_IO);
  return DecodeBytes(reinterpret_cast<const unsigned char*>(data.data()), data.size(), &path, out, err);
}

bool DecodeAudioMemory(const void* data, size_t n, DecodedAudio* out, std::string* err) {
  if (!data || n == 0) return Fail(err, "no audio bytes", ASR_ERR_INVALID_ARGUMENT);
  return DecodeBytes(static_cast<const unsigned char*>(data), n, nullptr, out, err);
}

/* ---- block by block (asr_audio_reader_*) ---- */
struct AudioFileReader::Impl {
  std::unique_ptr<Reader> r;
};

AudioFileReader::AudioFileReader() : impl_(new Impl) {}
AudioFileReader::~AudioFileReader() = default;

bool AudioFileReader::Open(const std::string& path, std::string* err) {
  std::string why;
  impl_->r = OpenFileInPlace(path, &why);
  if (impl_->r) return true;
  if (!why.empty()) {
    if (err) *err = why;
    return false;
  }
  /* another kind (Ogg Vorbis, the OS decoder): decoded whole, served in blocks */
  DecodedAudio d;
  if (!DecodeAudioFile(path, &d, err)) return false;
  impl_->r = std::make_unique<MemReader>(std::move(d));
  return true;
}

int32_t AudioFileReader::channels() const { return impl_->r ? impl_->r->channels : 0; }
int32_t AudioFileReader::sample_rate() const { return impl_->r ? impl_->r->sample_rate : 0; }
int64_t AudioFileReader::frames() const { return impl_->r ? impl_->r->frames : -1; }
const std::string& AudioFileReader::format() const {
  static const std::string none;
  return impl_->r ? impl_->r->format : none;
}

int64_t AudioFileReader::Read(float* buf, int64_t max_frames, std::string* err) {
  if (!impl_->r) return Fail(err, "audio reader is not open", ASR_ERR_INVALID_ARGUMENT) ? 0 : -1;
  return impl_->r->Read(buf, max_frames, err);
}

}  // namespace sherpa_embed_asr
