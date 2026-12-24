/**
 * A tiny ONNX file with the Swoosh activation, for the tests of swoosh_fusion.hpp.
 */
#ifndef SHERPA_EMBED_ASR_TESTS_ONNX_WRITER_HPP_
#define SHERPA_EMBED_ASR_TESTS_ONNX_WRITER_HPP_

#include <cstdint>
#include <initializer_list>
#include <limits>
#include <string>

namespace onnx_writer {

inline std::string Varint(uint64_t v) {
  std::string s;
  for (; v >= 0x80; v >>= 7) s.push_back(static_cast<char>(v | 0x80));
  s.push_back(static_cast<char>(v));
  return s;
}
inline std::string Field(uint32_t no, const std::string& payload) {
  return Varint((no << 3) | 2) + Varint(payload.size()) + payload;
}
inline std::string Int(uint32_t no, uint64_t v) { return Varint(no << 3) + Varint(v); }
inline std::string Node(const char* op, std::initializer_list<const char*> in, const char* out, const std::string& more = "") {
  std::string n;
  for (const char* i : in) n += Field(1, i);
  return Field(1, n + Field(2, out) + Field(4, op) + more);
}
/* a float scalar: TensorProto fields data_type, raw_data */
inline std::string Scalar(float v) { return Int(2, 1) + Field(9, std::string(reinterpret_cast<const char*>(&v), 4)); }
inline std::string Constant(const char* out, float v) {
  return Node("Constant", {}, out, Field(5, Field(1, "value") + Field(5, Scalar(v)) + Int(20, 4)));
}

/* y = Swoosh(x) as PyTorch exports it: the overflow test, or (max_form) max(0, t) + log(1 + exp(-|t|)) */
inline std::string SwooshModel(bool max_form, const std::string& weights = std::string(4096, 'w')) {
  std::string g = Constant("off", 4.f) + Constant("one", 1.f) + Constant("slope", 0.08f) + Constant("c", 0.035f) +
                  Constant("zero", 0.f) + Constant("inf", std::numeric_limits<float>::infinity()) + Node("Sub", {"x", "off"}, "t");
  if (max_form) {
    g += Node("Max", {"zero", "t"}, "m") + Node("Sub", {"zero", "t"}, "d") + Node("Abs", {"d"}, "a") + Node("Neg", {"a"}, "n") +
         Node("Exp", {"n"}, "e") + Node("Add", {"e", "one"}, "e1") + Node("Log", {"e1"}, "l") + Node("Add", {"m", "l"}, "s");
  } else {
    g += Node("Exp", {"t"}, "e") + Node("Add", {"one", "e"}, "e1") + Node("Log", {"e1"}, "l") + Node("Cast", {"l"}, "lc") +
         Node("Equal", {"lc", "inf"}, "q") + Node("Where", {"q", "t", "lc"}, "s");
  }
  g += Node("Mul", {"slope", "x"}, "k") + Node("Sub", {"s", "k"}, "r") + Node("Sub", {"r", "c"}, "y");
  g += Field(5, weights) + Field(12, Field(1, "y"));
  return Int(1, 8) + Field(7, g) + Field(8, Int(2, 13));
}

}  // namespace onnx_writer

#endif
