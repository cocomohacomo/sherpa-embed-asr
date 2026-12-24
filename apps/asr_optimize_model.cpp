/**
 * @file asr_optimize_model.cpp
 * @brief Packaging: optimize an ONNX model with the shipped onnxruntime
 *        (docs/DOWNSIZING.md §5).  asr_optimize_model <in.onnx> <out.onnx>
 */
#include "sherpa_embed_asr/asr_c_api.h"
#include "utf8_args.hpp"

#include <cstdio>

int main(int argc, char** argv) {
  const Utf8Args utf8(&argc, &argv);
  if (argc != 3) {
    std::fprintf(stderr, "usage: asr_optimize_model <in.onnx> <out.onnx>\n");
    return 2;
  }
  char err[1024] = "";
  if (asr_optimize_model(argv[1], argv[2], err, sizeof err) != 0) {
    std::fprintf(stderr, "asr_optimize_model: %s\n", err);
    return 1;
  }
  std::printf("optimized: %s\n", argv[2]);
  return 0;
}
