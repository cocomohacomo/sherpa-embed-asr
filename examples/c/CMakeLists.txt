# Example consumer of an installed / unpacked sherpa-embed-asr bundle:
#
#   cmake -S examples/c -B build-example -DCMAKE_PREFIX_PATH=/path/to/sherpa-embed-asr
#   cmake --build build-example
#   build-example/transcribe meeting.wav srt > meeting.srt
cmake_minimum_required(VERSION 3.16)
project(sherpa_embed_asr_example C)

find_package(sherpa_embed_asr 0.15 REQUIRED)

add_executable(transcribe transcribe.c)
target_link_libraries(transcribe PRIVATE sherpa_embed_asr::sherpa_embed_asr)
# Find the bundle's lib/ (library + bundled sherpa-onnx / onnxruntime) at run time.
set_target_properties(transcribe PROPERTIES BUILD_RPATH "${sherpa_embed_asr_LIBRARY_DIR}")
