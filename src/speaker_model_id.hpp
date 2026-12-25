/**
 * @file speaker_model_id.hpp
 * @brief Which speaker model made a voiceprint (docs/VOICEPRINT_DB.md §7). Internal.
 *
 * Voiceprints of different models cannot be compared, and the numbers do not
 * show it (most models give 192 values). The id is the model's own answer to
 * a fixed sound, so it does not depend on a file name, and the split and the
 * whole CAM++ (the same model in two forms) are one model.
 */
#ifndef SHERPA_EMBED_ASR_SPEAKER_MODEL_ID_HPP_
#define SHERPA_EMBED_ASR_SPEAKER_MODEL_ID_HPP_

#include <cstdint>
#include <string>
#include <vector>

namespace oed {
class Store;
}

namespace sherpa_embed_asr {

/* 3 s of a voice-like sound, the same on every machine. */
std::vector<float> SpeakerProbeSound(int32_t sample_rate);

/* "emb1:<hex>" from the model's embedding of the sound; "" for an empty one. */
std::string SpeakerModelId(const std::vector<float>& embedding);

/* The CAM++ the library ships with: what a store from before the ids was made with. */
const std::string& ShippedSpeakerModelId();

enum class ModelMatch { kSame, kOther, kUnknown };
/* stored: a store's model id, also an older free-text one. kUnknown: it cannot be told. */
ModelMatch CompareSpeakerModels(const std::string& stored, const std::string& current);

/* May voiceprints of model `current` be compared with / added to this store?
 * Yes: the store is marked with the model (not when it cannot be told; *note
 * then says so). No: *err. current "" (unknown): yes, nothing is marked. */
bool AdmitSpeakerModel(oed::Store* store, const std::string& current, std::string* err, std::string* note = nullptr);

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_SPEAKER_MODEL_ID_HPP_ */
