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
constexpr uint64_t kMaxSamples = 1ull << 28; /* interleaved float32 values: hard 1 GiB PCM size/capacity limit */
constexpr size_t kChunk = 4096;              /* frames per read */
constexpr int32_t kMaxChannels = 64;         /* as the engine's input (Engine::kMaxInputChannels) */
constexpr int32_t kMinRate = 1000;           /* Hz: the rates audio is recorded at (telephony 8 kHz ...) */
constexpr int32_t kMaxRate = 768000;         /* ... to 768 kHz (twice DXD) */
constexpr uint64_t kMaxOggBytes = 512ull << 20; /* Ogg is decoded from its bytes held in memory (~9 h at 128 kbit/s) */
constexpr uint64_t kMaxStreamFrames = 1ull << 40; /* a reader's time axis (the whole decode is bounded by kMaxSamples) */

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

/* an ADTS AAC frame: the MPEG audio sync with layer bits 00 (MP1/2/3 have others) */
bool IsAdts(const unsigned char* p) { return p[0] == 0xFF && (p[1] & 0xF6) == 0xF0; }

/* what follows an ID3v2 tag (its first 4 bytes) */
Kind AfterId3(const unsigned char* p) {
  if (std::memcmp(p, "fLaC", 4) == 0) return Kind::kFlac;
  return IsAdts(p) ? Kind::kOs : Kind::kMp3;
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
  if (id3 > 0 && id3 < n) return n - id3 >= 4 ? AfterId3(p + id3) : Kind::kMp3;
  if (n >= 2 && p[0] == 0xFF && (p[1] & 0xE0) == 0xE0) return ((p[1] >> 1) & 3) == 0 ? Kind::kOs : Kind::kMp3;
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
  uint64_t unsized_at = UINT64_MAX; /* a 32-bit size field read as 0xFFFFFFFF (WavReader: a header never completed) */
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
      return Took(buf, k);
    }
    return Took(buf, std::fread(buf, 1, n, file));
  }
  size_t Took(void* buf, size_t k) {
    if (unsized_at != UINT64_MAX)
      for (uint64_t at = unsized_at; at < unsized_at + 4; ++at)
        if (at >= pos && at - pos < k) static_cast<unsigned char*>(buf)[at - pos] = 0xFF;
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
  const size_t limit = static_cast<size_t>(kMaxSamples);
  const size_t held = out->samples.size();
  const size_t channels = static_cast<size_t>(out->channels);
  if (channels == 0 || held > limit || frames > (limit - held) / channels) return false;

  const size_t required = held + frames * channels;
  const size_t capacity = out->samples.capacity();
  if (capacity > limit) return false;
  if (required > capacity) {
    /* SampleBuffer::append grows by 1.5x + 4096. Reserve that growth here,
     * clamped to the PCM limit, so append cannot overshoot it on a final block. */
    const size_t slack = capacity / 2 + 4096;
    const size_t grown = slack > limit - capacity ? limit : capacity + slack;
    out->samples.reserve(std::max(required, grown));
  }
  return true;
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
  uint64_t silence_frames = 0; /* inserted for a gap the decoder reported (the OS decoder) */
};

/* every decoder's format, checked before a frame buffer is sized by it */
bool CheckFormat(const Reader& r, std::string* err) {
  if (r.channels <= 0 || r.channels > kMaxChannels)
    return Fail(err, "audio: " + std::to_string(r.channels) + " channels (1 to " + std::to_string(kMaxChannels) + ")",
                r.channels <= 0 ? ASR_ERR_FORMAT : ASR_ERR_UNSUPPORTED);
  if (r.sample_rate < kMinRate || r.sample_rate > kMaxRate)
    return Fail(err, "audio: sample rate " + std::to_string(r.sample_rate) + " Hz (" + std::to_string(kMinRate) + " to " +
                         std::to_string(kMaxRate) + ")",
                r.sample_rate <= 0 ? ASR_ERR_FORMAT : ASR_ERR_UNSUPPORTED);
  return true;
}

bool OpenChecked(Reader& r, std::string* err) { return r.Open(err) && CheckFormat(r, err); }

class WavReader final : public Reader {
 public:
  ~WavReader() override {
    if (open_) drwav_uninit(&w_);
  }
  bool Open(std::string* err) override {
    if (!drwav_init(&w_, SrcRead, WavSeek, WavTell, &src, nullptr))
      return Fail(err, "not a readable WAV / AIFF file", ASR_ERR_FORMAT);
    open_ = true;
    if (Unfinished()) { /* the audio is there, its length is not: read to the end of the file */
      src.unsized_at = w_.dataChunkDataPos - 4;
      drwav_uninit(&w_);
      open_ = false;
      if (!src.Seek(0, 0) || !drwav_init(&w_, SrcRead, WavSeek, WavTell, &src, nullptr))
        return Fail(err, "not a readable WAV file", ASR_ERR_FORMAT);
      open_ = true;
    }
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
  /* A recorder that died writes no data size (0): what follows is audio, not
   * an empty recording. An empty data chunk is told by what follows it:
   * nothing, or whole chunks up to the end of the file. */
  bool Unfinished() {
    const uint64_t n = src.size;
    const uint64_t pos = w_.dataChunkDataPos;
    const bool riff = w_.container == drwav_container_riff || w_.container == drwav_container_rifx;
    unsigned char h[8];
    if (!riff || w_.totalPCMFrameCount > 0 || pos < 8 || pos >= n || !src.ReadAt(pos - 8, h, 8) ||
        std::memcmp(h, "data\0\0\0\0", 8) != 0)
      return false;
    const bool be = w_.container == drwav_container_rifx;
    uint64_t at = pos;
    while (n - at >= 8) {
      if (!src.ReadAt(at, h, 8)) return false;
      for (int i = 0; i < 4; ++i)
        if (h[i] < 0x20 || h[i] > 0x7E) return true; /* no chunk id */
      uint64_t size = 0;
      for (int i = 0; i < 4; ++i) size = size << 8 | h[be ? 4 + i : 7 - i];
      if (size > n - at - 8) return true;
      at = std::min(n, at + 8 + size + (size & 1));
    }
    return false;
  }
  bool End(std::string* err) {
    const uint64_t n = src.size;
    const uint64_t declared = w_.totalPCMFrameCount;
    const uint64_t pos = w_.dataChunkDataPos;
    const bool riff = w_.container == drwav_container_riff || w_.container == drwav_container_rifx;
    const bool be = w_.container == drwav_container_rifx;
    const bool w64 = w_.container == drwav_container_w64;
    /* fewer frames than dr_wav set out to read */
    if (declared > 0 && read_ < declared)
      return Fail(err, "truncated " + format + ": fewer frames than the header states", ASR_ERR_FORMAT);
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
    const int64_t got = Take(buf, cap);
    if (got < 0) {
      done = true;
      return Fail(err, "MP3: the sample rate changes within the file (convert to WAV / FLAC)", ASR_ERR_UNSUPPORTED) ? 0 : -1;
    }
    if (got > 0) {
      read_ += static_cast<uint64_t>(got);
      return got;
    }
    done = true;
    if (read_ == 0) return Fail(err, "no MP3 frames", ASR_ERR_FORMAT) ? 0 : -1;
    return 0;
  }

 private:
  /* Files joined end to end are one MP3 to a player. dr_mp3 stops where the
   * first one's Xing / Info tag says, and copies a frame as if it had the
   * first frame's channels; so frames are taken one by one here: past that
   * end when more follow, and in the file's channel count. -1: a frame of
   * another sample rate. */
  int64_t Take(float* buf, int64_t cap) {
    int64_t out = 0;
    while (out < cap) {
      const bool in_frame = m_.pcmFramesRemainingInMP3Frame > 0 && m_.currentPCMFrame >= m_.delayInPCMFrames;
      const drmp3_uint64 want =
          in_frame ? std::min<drmp3_uint64>(m_.pcmFramesRemainingInMP3Frame, static_cast<drmp3_uint64>(cap - out)) : 1;
      float* to = buf + out * channels;
      const drmp3_uint64 got = drmp3_read_pcm_frames_f32(&m_, want, to);
      if (got == 0) {
        if (!PastTagEnd()) break;
        continue;
      }
      if (static_cast<int32_t>(m_.mp3FrameSampleRate) != sample_rate) return -1;
      if (static_cast<int32_t>(m_.mp3FrameChannels) != channels) Convert(static_cast<size_t>(got), to);
      out += static_cast<int64_t>(got);
    }
    return out;
  }
  /* at the end the tag states: the padding skipped, does another frame follow? */
  bool PastTagEnd() {
    if (m_.totalPCMFrameCount == DRMP3_UINT64_MAX) return false; /* no tag: the end of the data */
    drmp3_uint64 pad = m_.paddingInPCMFrames;
    m_.totalPCMFrameCount = DRMP3_UINT64_MAX;
    m_.paddingInPCMFrames = 0;
    std::vector<float> skip(static_cast<size_t>(1152) * static_cast<size_t>(channels));
    while (pad > 0) {
      const drmp3_uint64 got = drmp3_read_pcm_frames_f32(&m_, std::min<drmp3_uint64>(pad, 1152), skip.data());
      if (got == 0) return false;
      pad -= got;
    }
    return true;
  }
  /* the got frames just read, from the decoder's frame (16 bit) in its own channel count */
  void Convert(size_t got, float* to) const {
    const size_t c = m_.mp3FrameChannels;
    const drmp3_int16* x = reinterpret_cast<const drmp3_int16*>(m_.pcmFrames) + (m_.pcmFramesConsumedInMP3Frame - got) * c;
    for (size_t i = 0; i < got; ++i, x += c) {
      const float l = static_cast<float>(x[0]) / 32768.f;
      const float r = c > 1 ? static_cast<float>(x[1]) / 32768.f : l;
      if (channels == 1) {
        to[i] = 0.5f * (l + r);
      } else {
        to[2 * i] = l;
        to[2 * i + 1] = r;
      }
    }
  }
  drmp3 m_{};
  bool open_ = false;
  uint64_t read_ = 0;
};

/* Ogg Vorbis, decoded block by block: the compressed bytes are held (a
 * tenth of the PCM or less), the PCM never is. stb_vorbis allocates from a
 * buffer of ours: its failed opens leave scratch allocations behind with
 * malloc, never with the buffer, which is freed with the reader. The end is
 * checked: a decoder error, a last page that is not the stream's end (EOS)
 * or does not end the file, or fewer samples than its granule position
 * states is a damaged / cut-off file, not a short one. A chained file
 * (streams end to end) is decoded and checked link by link. */
class OggReader final : public Reader {
 public:
  ~OggReader() override {
    if (v_) stb_vorbis_close(v_);
  }
  /* the bytes are src.mem (memory) or read here from src.file */
  bool Open(std::string* err) override {
    if (src.size > kMaxOggBytes) /* its bytes are held while it is decoded */
      return Fail(err, "Ogg file larger than " + std::to_string(kMaxOggBytes >> 20) + " MB (convert to FLAC / WAV)",
                  ASR_ERR_UNSUPPORTED);
    const unsigned char* d = src.mem;
    if (!d) {
      bytes_.resize(static_cast<size_t>(src.size));
      if (!src.Seek(0, 0) || src.Read(&bytes_[0], bytes_.size()) != bytes_.size())
        return Fail(err, "cannot read the Ogg file", ASR_ERR_IO);
      d = reinterpret_cast<const unsigned char*>(bytes_.data());
    }
    all_ = d;
    FindLinks();
    if (!OpenLink(0)) return Fail(err, "not a readable Ogg Vorbis file", ASR_ERR_FORMAT);
    const stb_vorbis_info info = stb_vorbis_get_info(v_);
    channels = info.channels;
    sample_rate = static_cast<int32_t>(info.sample_rate);
    format = "OGG";
    return true;
  }
  int64_t Read(float* buf, int64_t cap, std::string* err) override {
    if (done) return 0;
    const int64_t want = std::min<int64_t>(cap, int64_t{1} << 20);
    for (;;) {
      const int got = stb_vorbis_get_samples_float_interleaved(v_, channels, buf, static_cast<int>(want * channels));
      if (got > 0) {
        read_ += static_cast<uint64_t>(got);
        return got;
      }
      if (!End(err)) break;
      if (++link_ + 1 >= links_.size()) {
        done = true;
        return 0;
      }
      if (!OpenLink(link_)) {
        Fail(err, "damaged Ogg Vorbis: a chained stream cannot be read", ASR_ERR_FORMAT);
        break;
      }
      const stb_vorbis_info info = stb_vorbis_get_info(v_);
      if (info.channels != channels || static_cast<int32_t>(info.sample_rate) != sample_rate) {
        Fail(err, "Ogg: the format changes within the file (convert to WAV / FLAC)", ASR_ERR_UNSUPPORTED);
        break;
      }
    }
    done = true;
    return -1;
  }

 private:
  /* where the chained streams start (and the end of the file, last): a page
   * that begins a stream after pages that did not. Bytes that are no page end
   * the walk; they belong to the last stream, whose decode judges them. */
  void FindLinks() {
    const size_t n = static_cast<size_t>(src.size);
    links_.assign(1, 0);
    bool begun = true; /* still at the first pages of a stream */
    for (size_t at = 0; n - at >= 27 && std::memcmp(all_ + at, "OggS", 4) == 0;) {
      const size_t segs = all_[at + 26];
      if (segs > n - at - 27) break;
      size_t len = 27 + segs;
      for (size_t k = 0; k < segs; ++k) len += all_[at + 27 + k];
      const bool bos = (all_[at + 5] & 2) != 0;
      if (bos && !begun) links_.push_back(at);
      begun = bos;
      if (len > n - at) break;
      at += len;
    }
    links_.push_back(n);
  }
  bool OpenLink(size_t i) {
    if (v_) stb_vorbis_close(v_);
    v_ = nullptr;
    read_ = 0;
    data_ = all_ + links_[i];
    size_ = links_[i + 1] - links_[i];
    int e = 0;
    for (size_t cap = size_t{1} << 20; cap <= (size_t{64} << 20); cap *= 4) {
      arena_.assign(cap, 0);
      stb_vorbis_alloc a{arena_.data(), static_cast<int>(arena_.size())};
      v_ = stb_vorbis_open_memory(data_, static_cast<int>(size_), &e, &a);
      if (v_ || e != VORBIS_outofmem) break;
    }
    return v_ != nullptr;
  }
  bool End(std::string* err) {
    const int e = stb_vorbis_get_error(v_);
    if (e != VORBIS__no_error) return Fail(err, "damaged Ogg Vorbis (decoder error " + std::to_string(e) + ")", ASR_ERR_FORMAT);
    if (!LastPageEnds()) return Fail(err, "truncated Ogg: the stream has no end page", ASR_ERR_FORMAT);
    const unsigned int stated = stb_vorbis_stream_length_in_samples(v_);
    if (stated > 0 && read_ != stated)
      return Fail(err, "truncated Ogg: " + std::to_string(read_) + " of " + std::to_string(stated) + " samples",
                  ASR_ERR_FORMAT);
    return true;
  }
  /* the last page carries the end-of-stream flag and ends the stream's bytes */
  bool LastPageEnds() const {
    const size_t n = size_;
    const size_t from = n > (size_t{1} << 17) ? n - (size_t{1} << 17) : 0; /* a page is < 64 KB */
    for (size_t at = n >= 27 ? n - 27 : 0;; --at) {
      if (std::memcmp(data_ + at, "OggS", 4) == 0 && at + 27 <= n) {
        const size_t segs = data_[at + 26];
        if (at + 27 + segs <= n) {
          size_t body = 0;
          for (size_t k = 0; k < segs; ++k) body += data_[at + 27 + k];
          if (at + 27 + segs + body == n) return (data_[at + 5] & 4) != 0;
        }
      }
      if (at == from) return false;
    }
  }
  std::string bytes_;
  const unsigned char* all_ = nullptr;
  std::vector<size_t> links_; /* offsets of the streams, then the file's end */
  size_t link_ = 0;
  const unsigned char* data_ = nullptr; /* the stream being read */
  size_t size_ = 0;
  std::vector<char> arena_;
  stb_vorbis* v_ = nullptr;
  uint64_t read_ = 0;
};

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
    uint32_t bpp = 0, fpp = 0, ch = 0;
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
        /* The CAF spec defines IsFloat (1) and IsLittleEndian (2); writers
         * that copy a Core Audio description also set SignedInteger (4),
         * Packed (8), AlignedHigh (16, meaningless when packed) and
         * NonMixable (64). Read: float, or signed integers (implied by CAF,
         * stated by a Core Audio style description), interleaved and packed
         * (bytes per packet = bytes per sample x channels, checked below).
         * Refused rather than read wrong: non-interleaved (32), any unknown
         * flag, a float said to be a signed integer, and integers a Core
         * Audio style description leaves unsigned. */
        constexpr uint32_t kFloat = 1, kSigned = 4, kNonInterleaved = 32, kAsbd = 4 | 8 | 16 | 64;
        if (flags & kNonInterleaved)
          return Fail(err, "CAF: non-interleaved linear PCM is not supported", ASR_ERR_UNSUPPORTED);
        if (flags & ~(3u | kAsbd))
          return Fail(err, "CAF: unsupported linear PCM flags " + std::to_string(flags), ASR_ERR_UNSUPPORTED);
        if ((flags & kFloat) && (flags & kSigned))
          return Fail(err, "CAF: linear PCM flagged both float and signed integer", ASR_ERR_FORMAT);
        if (!(flags & kFloat) && (flags & kAsbd) && !(flags & kSigned))
          return Fail(err, "CAF: unsigned integer linear PCM is not supported", ASR_ERR_UNSUPPORTED);
        is_float_ = flags & kFloat;
        little_ = flags & 2;
        bpp = static_cast<uint32_t>(Be(d + 16, 4));
        fpp = static_cast<uint32_t>(Be(d + 20, 4));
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
    if (ch == 0 || ch > static_cast<uint32_t>(kMaxChannels) || !(rate >= kMinRate && rate <= kMaxRate) ||
        (!ok_int && !ok_float) || bpp != bytes_ * ch || fpp != 1)
      return Fail(err, "CAF: unsupported PCM layout", ASR_ERR_UNSUPPORTED);
    channels = static_cast<int32_t>(ch);
    sample_rate = static_cast<int32_t>(std::lround(rate));
    format = "CAF";
    if (data_n % bpp != 0) return Fail(err, "truncated CAF: the audio data ends inside a frame", ASR_ERR_FORMAT);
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


#if defined(_WIN32)
template <typename T>
struct ComPtr {
  T* p = nullptr;
  ComPtr() = default;
  ComPtr(const ComPtr&) = delete;
  ComPtr& operator=(const ComPtr&) = delete;
  ~ComPtr() { Reset(); }
  void Reset() {
    if (p) p->Release();
    p = nullptr;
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
/* Media Foundation's start-up and COM for one reader, undone with it. COM
 * is released only on the thread that took it (a reader closed elsewhere
 * leaves that thread's COM as the host has it). */
struct MfRuntime {
  bool co_owned = false;
  bool started = false;
  DWORD thread = 0;
  ~MfRuntime() {
    if (started) MFShutdown();
    if (co_owned && GetCurrentThreadId() == thread) CoUninitialize();
  }
};

/* a locked media buffer, unlocked whatever happens */
struct MfLock {
  IMFMediaBuffer* buf = nullptr;
  BYTE* data = nullptr;
  DWORD len = 0;
  HRESULT Lock(IMFMediaBuffer* b) {
    const HRESULT hr = b->Lock(&data, nullptr, &len);
    if (SUCCEEDED(hr)) buf = b;
    return hr;
  }
  HRESULT Unlock() {
    if (!buf) return S_OK;
    IMFMediaBuffer* b = buf;
    buf = nullptr;
    return b->Unlock();
  }
  ~MfLock() { Unlock(); }
};

/* The Media Foundation DLLs are loaded on first use (/DELAYLOAD): Windows N and Server without the
 * media feature have none, and a delay-loaded call would end the process. */
bool HasMediaFoundation() {
  static const bool found = [] {
    for (const wchar_t* dll : {L"mfplat.dll", L"mfreadwrite.dll"})
      if (!LoadLibraryExW(dll, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32)) return false;
    return true;
  }();
  return found;
}

/* M4A / AAC / WMA through the OS, block by block. The time axis follows the
 * samples' timestamps: a gap the decoder reports (stream tick /
 * discontinuity) becomes silence of its length instead of joining the audio
 * on either side (times after it would move earlier); a gap that cannot be
 * filled fails the file. Small jitter (< 50 ms) and the first sample's
 * offset are left as they are. */
class MfReader final : public Reader {
 public:
  explicit MfReader(std::string path) : path_(std::move(path)) {}
  ~MfReader() override {
    reader_.Reset(); /* before MFShutdown (rt_ goes after) */
  }
  bool Open(std::string* err) override {
    if (!HasMediaFoundation())
      return Fail(err, "this Windows has no Media Foundation (N edition: install the Media Feature Pack)", ASR_ERR_UNSUPPORTED);
    const HRESULT co = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    rt_.co_owned = SUCCEEDED(co); /* RPC_E_CHANGED_MODE: the host's COM, leave it */
    rt_.thread = GetCurrentThreadId();
    HRESULT hr = MFStartup(MF_VERSION, MFSTARTUP_LITE);
    if (FAILED(hr)) return Fail(err, "Media Foundation is not available" + Hr(hr), ASR_ERR_UNSUPPORTED);
    rt_.started = true;
    const std::wstring w = FsPath(path_).wstring();
    hr = MFCreateSourceReaderFromURL(w.c_str(), nullptr, &reader_);
    if (FAILED(hr))
      return Fail(err, "Media Foundation cannot open the file" + Hr(hr),
                  hr == MF_E_UNSUPPORTED_BYTESTREAM_TYPE ? ASR_ERR_UNSUPPORTED : ASR_ERR_FORMAT);
    ComPtr<IMFMediaType> native, want, cur;
    if (FAILED(hr = reader_->SetStreamSelection(static_cast<DWORD>(MF_SOURCE_READER_ALL_STREAMS), FALSE)) ||
        FAILED(hr = reader_->SetStreamSelection(kAudio, TRUE)) ||
        FAILED(hr = reader_->GetNativeMediaType(kAudio, 0, &native)))
      return Fail(err, "no audio track" + Hr(hr), ASR_ERR_FORMAT);
    if (FAILED(hr = MFCreateMediaType(&want)) || FAILED(hr = want->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Audio)) ||
        FAILED(hr = want->SetGUID(MF_MT_SUBTYPE, MFAudioFormat_Float)) ||
        FAILED(hr = reader_->SetCurrentMediaType(kAudio, nullptr, want.p)) ||
        FAILED(hr = reader_->GetCurrentMediaType(kAudio, &cur)))
      return Fail(err, "no decoder for this audio" + Hr(hr), ASR_ERR_UNSUPPORTED);
    GUID sub{};
    native->GetGUID(MF_MT_SUBTYPE, &sub);
    UINT32 ch = 0, rate = 0;
    cur->GetUINT32(MF_MT_AUDIO_NUM_CHANNELS, &ch);
    cur->GetUINT32(MF_MT_AUDIO_SAMPLES_PER_SECOND, &rate);
    channels = static_cast<int32_t>(ch);
    sample_rate = static_cast<int32_t>(rate);
    format = MfFormat(sub);
    /* What the decoder said so far is a guess (16 kHz mono AAC: "32 kHz
     * stereo", in case it is HE-AAC); the real format comes with the first
     * audio. Read that much before the host is told. */
    while (pending_.empty() && !eos_)
      if (!Next(err)) return false;
    return true;
  }
  int64_t Read(float* buf, int64_t cap, std::string* err) override {
    if (done) return 0;
    if (GetCurrentThreadId() != rt_.thread) { /* COM was set up on the opening thread */
      Fail(err, "an M4A / AAC / WMA reader is read on the thread that opened it", ASR_ERR_INVALID_ARGUMENT);
      return -1;
    }
    const size_t ch = static_cast<size_t>(channels);
    for (;;) {
      if (silence_left_ > 0) { /* a gap: its length of silence first */
        const uint64_t k = std::min<uint64_t>(silence_left_, static_cast<uint64_t>(cap));
        std::fill(buf, buf + k * ch, 0.f);
        silence_left_ -= k;
        emitted_ += k;
        return static_cast<int64_t>(k);
      }
      if (at_ < pending_.size()) { /* the decoded sample, block by block */
        const size_t k = std::min<size_t>((pending_.size() - at_) / ch, static_cast<size_t>(cap));
        std::memcpy(buf, pending_.data() + at_, k * ch * sizeof(float));
        at_ += k * ch;
        emitted_ += k;
        return static_cast<int64_t>(k);
      }
      if (eos_) {
        done = true;
        if (emitted_ == 0) return Fail(err, "no audio", ASR_ERR_FORMAT) ? 0 : -1;
        return 0;
      }
      if (!Next(err)) {
        done = true;
        return -1;
      }
    }
  }

 private:
  /* the next decoded sample into pending_ (and the silence before it) */
  bool Next(std::string* err) {
    pending_.clear();
    at_ = 0;
    DWORD flags = 0;
    LONGLONG ts = 0; /* 100 ns units */
    ComPtr<IMFSample> sample;
    HRESULT hr = reader_->ReadSample(kAudio, 0, nullptr, &flags, &ts, &sample);
    if (FAILED(hr)) return Fail(err, "decoding failed" + Hr(hr), ASR_ERR_FORMAT);
    if (flags & MF_SOURCE_READERF_ERROR) return Fail(err, "decoding failed", ASR_ERR_FORMAT);
    if (flags & MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED) { /* holds from this sample on */
      ComPtr<IMFMediaType> cur;
      UINT32 c = 0, rate = 0;
      if (FAILED(hr = reader_->GetCurrentMediaType(kAudio, &cur)) ||
          FAILED(hr = cur->GetUINT32(MF_MT_AUDIO_NUM_CHANNELS, &c)) ||
          FAILED(hr = cur->GetUINT32(MF_MT_AUDIO_SAMPLES_PER_SECOND, &rate)))
        return Fail(err, "cannot read the audio format" + Hr(hr), ASR_ERR_FORMAT);
      const bool same = static_cast<int32_t>(c) == channels && static_cast<int32_t>(rate) == sample_rate;
      if (!same && timed_) /* the host was told the format */
        return Fail(err, "the audio format changes within the file (convert to WAV / FLAC)", ASR_ERR_UNSUPPORTED);
      channels = static_cast<int32_t>(c);
      sample_rate = static_cast<int32_t>(rate);
    }
    eos_ = (flags & MF_SOURCE_READERF_ENDOFSTREAM) != 0; /* the last sample can come with the end flag */
    if (!sample.p) return true; /* a stream tick / gap event carries no audio */
    /* a sample that cannot be read fails the file: it is never skipped */
    ComPtr<IMFMediaBuffer> mb;
    hr = sample->ConvertToContiguousBuffer(&mb);
    if (FAILED(hr)) return Fail(err, "cannot read a decoded sample" + Hr(hr), ASR_ERR_FORMAT);
    if (!CheckFormat(*this, err)) return false; /* sizes the frames below */
    MfLock lock;
    hr = lock.Lock(mb.p);
    if (FAILED(hr)) return Fail(err, "cannot lock a decoded sample" + Hr(hr), ASR_ERR_FORMAT);
    const size_t ch = static_cast<size_t>(channels);
    const size_t frame_bytes = sizeof(float) * ch;
    if (lock.len % frame_bytes != 0) return Fail(err, "decoded sample is not whole frames", ASR_ERR_FORMAT);
    const uint64_t frames_in = lock.len / frame_bytes;
    /* the time axis: timestamps never go back, and a gap is filled only
     * when its length is a sane number of frames (a wild timestamp fails
     * the file instead of overflowing or moving the audio) */
    if (!timed_) first_ts_ = last_ts_ = ts; /* below 0 with an encoder delay before the edit list's start */
    timed_ = true;
    if (ts < last_ts_) return Fail(err, "decoded sample timestamps go backwards", ASR_ERR_FORMAT);
    last_ts_ = ts;
    const uint64_t held = emitted_ + silence_left_; /* frames on the time axis so far */
    const double gap_sec = static_cast<double>(ts - first_ts_) * 1e-7 - static_cast<double>(held) / sample_rate;
    if (!std::isfinite(gap_sec)) return Fail(err, "decoded sample timestamp is not a number", ASR_ERR_FORMAT);
    const uint64_t room = kMaxStreamFrames - std::min(kMaxStreamFrames, held + frames_in);
    uint64_t fill = 0;
    if (gap_sec >= 0.05) {
      const double want = gap_sec * sample_rate;
      if (!(want < static_cast<double>(room)))
        return Fail(err, "decoded sample timestamp jumps past what the time axis can hold", ASR_ERR_FORMAT);
      fill = static_cast<uint64_t>(want);
    }
    if (held + frames_in > kMaxStreamFrames) return Fail(err, "audio too long", ASR_ERR_FORMAT);
    silence_left_ += fill;
    silence_frames += fill;
    pending_.assign(reinterpret_cast<const float*>(lock.data),
                    reinterpret_cast<const float*>(lock.data) + frames_in * ch);
    hr = lock.Unlock();
    if (FAILED(hr)) return Fail(err, "cannot unlock a decoded sample" + Hr(hr), ASR_ERR_FORMAT);
    return true;
  }
  static constexpr DWORD kAudio = static_cast<DWORD>(MF_SOURCE_READER_FIRST_AUDIO_STREAM);
  std::string path_;
  MfRuntime rt_; /* declared before reader_: released after it */
  ComPtr<IMFSourceReader> reader_;
  std::vector<float> pending_;
  size_t at_ = 0;
  uint64_t silence_left_ = 0, emitted_ = 0;
  LONGLONG first_ts_ = 0, last_ts_ = 0;
  bool timed_ = false;
  bool eos_ = false;
};
#endif

/* the reader for a kind; src is set by the caller (the OS decoder opens
 * the path itself, so it needs one). nullptr: a kind with no decoder here. */
std::unique_ptr<Reader> NewReader(Kind k, const std::string* path) {
  switch (k) {
    case Kind::kWav: return std::make_unique<WavReader>();
    case Kind::kFlac: return std::make_unique<FlacReader>();
    case Kind::kCaf: return std::make_unique<CafReader>();
    case Kind::kMp3: return std::make_unique<Mp3Reader>();
    case Kind::kOgg: return std::make_unique<OggReader>();
#if defined(_WIN32)
    case Kind::kOs: return path ? std::make_unique<MfReader>(*path) : nullptr;
#endif
    default: (void)path; return nullptr;
  }
}

/* why a kind with no reader cannot be decoded */
bool NoDecoder(Kind k, std::string* err) {
  switch (k) {
    case Kind::kOpus: return Fail(err, "Ogg Opus is not supported (convert to WAV / FLAC / Ogg Vorbis)", ASR_ERR_UNSUPPORTED);
    case Kind::kOs:
      return Fail(err, "M4A / MP4 / AAC / WMA need the OS decoder (Windows, files only); convert to WAV / FLAC / MP3",
                  ASR_ERR_UNSUPPORTED);
    default: break;
  }
  return Fail(err, "not an audio file this library reads (WAV, FLAC, MP3, Ogg Vorbis, AIFF, CAF; M4A / AAC / WMA on Windows)",
              ASR_ERR_FORMAT);
}

/* a whole decode: the reader (opened and checked) drained into out */
bool Drain(Reader& r, DecodedAudio* out, std::string* err) {
  *out = DecodedAudio{};
  out->channels = r.channels;
  out->sample_rate = r.sample_rate;
  out->format = r.format;
  if (!CheckFormat(r, err)) return false;
  /* the stated length up front, so the samples are not grown (and the slack
   * of growth kept). A header may lie: it is only a hint, capped by what the
   * file's bytes can hold (ADPCM, the densest, ~4 bits a sample). */
  if (r.frames > 0 && r.format != "FLAC") ReserveFrames(out, static_cast<uint64_t>(r.frames), static_cast<size_t>(r.src.size));
  std::vector<float> buf(kChunk * static_cast<size_t>(out->channels));
  for (;;) {
    const int64_t got = r.Read(buf.data(), static_cast<int64_t>(kChunk), err);
    if (got < 0) return false;
    if (got == 0) break;
    if (!Grow(out, static_cast<size_t>(got)))
      return Fail(err, "audio too long to decode whole (over 1 GiB of samples): use asr_audio_reader_*", ASR_ERR_FORMAT);
    out->samples.append(buf.data(), static_cast<size_t>(got) * static_cast<size_t>(out->channels));
  }
  return Finish(out, err);
}

/* a whole decode of bytes in memory, any kind */
bool DecodeBytes(const unsigned char* p, size_t n, const std::string* path, DecodedAudio* out, std::string* err) {
  *out = DecodedAudio{};
  const Kind k = Detect(p, n);
  auto r = NewReader(k, path);
  if (!r) return NoDecoder(k, err);
  r->src.mem = p;
  r->src.size = n;
  return OpenChecked(*r, err) && Drain(*r, out, err);
}

/* Every kind with a decoder is read from the file block by block: WAV /
 * FLAC / MP3 / CAF in place, Ogg Vorbis from its (compressed) bytes, the OS
 * decoder from the path. nullptr + *err (code noted) when it cannot be;
 * nullptr and an empty *err: a file that cannot be opened here (the caller
 * reads its bytes, which gives the not-found / IO / size errors). */
std::unique_ptr<Reader> OpenFileReader(const std::string& path, std::string* err) {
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
    k = probe.ReadAt(id3, tag, 4) ? AfterId3(tag) : Kind::kMp3;
  }
  auto r = NewReader(k, &path);
  if (!r) { /* refused by its first bytes: a video of gigabytes is not read for that */
    std::fclose(f);
    NoDecoder(k, err);
    return nullptr;
  }
  if (k == Kind::kOs) {
    std::fclose(f); /* the OS decoder opens the path */
  } else {
    r->src.file = f;
    r->src.owns = true;
    r->src.size = size;
    if (!r->src.SeekFile(0)) {
      Fail(err, "cannot read " + path, ASR_ERR_IO);
      return nullptr;
    }
  }
  if (!OpenChecked(*r, err)) return nullptr;
  return r;
}

}  // namespace

bool DecodeAudioFile(const std::string& path, DecodedAudio* out, std::string* err) {
  std::string why;
  if (auto r = OpenFileReader(path, &why)) return Drain(*r, out, err);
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
  State state = State::kReading;
  std::string fail; /* kFailed: why, given again on every later read */
  int32_t code = ASR_OK;
  uint64_t frames_read = 0;
};

AudioFileReader::AudioFileReader() : impl_(new Impl) {}
AudioFileReader::~AudioFileReader() = default;

bool AudioFileReader::Open(const std::string& path, std::string* err) {
  impl_.reset(new Impl); /* a reader opened again starts afresh */
  std::string why;
  impl_->r = OpenFileReader(path, &why);
  if (impl_->r) return true;
  if (!why.empty()) {
    if (err) *err = why;
    return false;
  }
  /* not opened (no such file, unreadable, empty, too large): the error is the one the whole decode gives */
  DecodedAudio d;
  if (DecodeAudioFile(path, &d, err)) return Fail(err, "audio reader: cannot open " + path, ASR_ERR_INTERNAL);
  return false;
}

int32_t AudioFileReader::channels() const { return impl_->r ? impl_->r->channels : 0; }
int32_t AudioFileReader::sample_rate() const { return impl_->r ? impl_->r->sample_rate : 0; }
int64_t AudioFileReader::frames() const { return impl_->r ? impl_->r->frames : -1; }
const std::string& AudioFileReader::format() const {
  static const std::string none;
  return impl_->r ? impl_->r->format : none;
}
AudioFileReader::State AudioFileReader::state() const { return impl_->state; }
uint64_t AudioFileReader::frames_read() const { return impl_->frames_read; }
uint64_t AudioFileReader::silence_frames() const { return impl_->r ? impl_->r->silence_frames : 0; }

int64_t AudioFileReader::Read(float* buf, int64_t max_frames, std::string* err) {
  if (!impl_->r) return Fail(err, "audio reader is not open", ASR_ERR_INVALID_ARGUMENT) ? 0 : -1;
  if (impl_->state == State::kFailed) return Fail(err, impl_->fail, impl_->code) ? 0 : -1;
  if (impl_->state == State::kEnded) return 0;
  std::string why;
  int64_t n = -1;
  try {
    n = impl_->r->Read(buf, max_frames, &why);
  } catch (const std::exception& ex) { /* the decoder may have used up input: never read on */
    Fail(&why, std::string("audio decoding failed: ") + ex.what(), ASR_ERR_INTERNAL);
  } catch (...) {
    Fail(&why, "audio decoding failed: unknown error", ASR_ERR_INTERNAL);
  }
  if (n < 0) {
    impl_->state = State::kFailed;
    impl_->fail = why;
    const int32_t c = detail::ThreadErrorCode();
    impl_->code = c == ASR_OK ? ASR_ERR_FAILED : c;
    if (err) *err = why;
    return -1;
  }
  if (n == 0) impl_->state = State::kEnded;
  impl_->frames_read += static_cast<uint64_t>(n);
  return n;
}

}  // namespace sherpa_embed_asr
