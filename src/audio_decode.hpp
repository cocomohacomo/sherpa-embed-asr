/**
 * @file audio_decode.hpp
 * @brief Audio files to float samples (asr_audio_decode_file / _memory). Internal.
 *
 * WAV / W64 / RF64 / AIFF (dr_wav), FLAC (dr_flac), MP3 (dr_mp3), Ogg Vorbis
 * (stb_vorbis), CAF linear PCM (here); M4A / MP4 / AAC / WMA through Windows
 * Media Foundation (files only, Windows only). The kind comes from the bytes,
 * not the file name. No LGPL / GPL code (third_party/audio_decoders/README.md).
 */
#ifndef SHERPA_EMBED_ASR_AUDIO_DECODE_HPP_
#define SHERPA_EMBED_ASR_AUDIO_DECODE_HPP_

#include <cstdint>
#include <string>
#include <vector>

namespace sherpa_embed_asr {

struct DecodedAudio {
  std::vector<float> samples; /* interleaved frames, [-1, 1] */
  int32_t channels = 0;
  int32_t sample_rate = 0;
  std::string format; /* WAV W64 RF64 AIFF FLAC MP3 OGG CAF AAC WMA ... */
};

/* false + *err; the AsrErrorCode is noted (NOT_FOUND, IO, FORMAT, UNSUPPORTED) */
bool DecodeAudioFile(const std::string& path, DecodedAudio* out, std::string* err);
bool DecodeAudioMemory(const void* data, size_t n, DecodedAudio* out, std::string* err);

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_AUDIO_DECODE_HPP_ */
