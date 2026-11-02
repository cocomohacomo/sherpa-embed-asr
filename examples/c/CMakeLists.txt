# Example consumer of an installed / unpacked asr-sherpa-lfm bundle:
#
#   cmake -S examples/c -B build-example -DCMAKE_PREFIX_PATH=/path/to/asr-sherpa-lfm
#   cmake --build build-example
#   build-example/transcribe meeting.wav srt > meeting.srt
cmake_minimum_required(VERSION 3.16)
project(asr_sherpa_lfm_example C)

find_package(asr_sherpa_lfm 0.13 REQUIRED)

add_executable(transcribe transcribe.c)
target_link_libraries(transcribe PRIVATE asr_sherpa_lfm::asr_sherpa_lfm)
# Find the bundle's lib/ (library + bundled sherpa-onnx / onnxruntime) at run time.
set_target_properties(transcribe PROPERTIES BUILD_RPATH "${asr_sherpa_lfm_LIBRARY_DIR}")
