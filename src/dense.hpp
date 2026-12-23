/**
 * @file dense.hpp
 * @brief The matrix-vector product of the small dependency-free networks
 *        (BiGRU punctuation, 正文化 ranker, segmentation heads). Internal.
 *
 * y[r] += M[r][0]*x[0] + M[r][1]*x[1] + ... with every y[r] summed in that
 * order: the same floats as the plain row loop, whose strictly ordered sum a
 * compiler may not vectorise. Here the matrix is stored column after column,
 * so the inner loop runs over the rows (independent sums) and does vectorise.
 */
#ifndef SHERPA_EMBED_ASR_DENSE_HPP_
#define SHERPA_EMBED_ASR_DENSE_HPP_

#include <cstddef>
#include <vector>

#if defined(_MSC_VER)
#define SEA_RESTRICT __restrict
#else
#define SEA_RESTRICT __restrict__
#endif

namespace sherpa_embed_asr {

/* y[rows] += M x; cols holds n_cols columns of `rows` values */
inline void AddMatVec(const float* SEA_RESTRICT cols, size_t rows, const float* SEA_RESTRICT x, size_t n_cols,
                      float* SEA_RESTRICT y) {
  size_t c = 0;
  for (; c + 4 <= n_cols; c += 4) { /* four columns a pass: fewer loads / stores of y, the same order of additions */
    const float* SEA_RESTRICT m0 = cols + c * rows;
    const float* SEA_RESTRICT m1 = m0 + rows;
    const float* SEA_RESTRICT m2 = m1 + rows;
    const float* SEA_RESTRICT m3 = m2 + rows;
    const float x0 = x[c], x1 = x[c + 1], x2 = x[c + 2], x3 = x[c + 3];
    for (size_t r = 0; r < rows; ++r) y[r] = (((y[r] + m0[r] * x0) + m1[r] * x1) + m2[r] * x2) + m3[r] * x3;
  }
  for (; c < n_cols; ++c) {
    const float* SEA_RESTRICT m = cols + c * rows;
    const float xc = x[c];
    for (size_t r = 0; r < rows; ++r) y[r] += m[r] * xc;
  }
}

/* m: `blocks` row-major (rows x cols) matrices one after the other -> each column-major */
inline void ToColumns(std::vector<float>* m, size_t blocks, size_t rows, size_t cols) {
  std::vector<float> t(m->size());
  for (size_t b = 0; b < blocks; ++b) {
    const float* s = m->data() + b * rows * cols;
    float* d = t.data() + b * rows * cols;
    for (size_t r = 0; r < rows; ++r)
      for (size_t c = 0; c < cols; ++c) d[c * rows + r] = s[r * cols + c];
  }
  m->swap(t);
}

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_DENSE_HPP_ */
