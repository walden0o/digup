#ifndef DIGUP_CSIMD_MATH_H
#define DIGUP_CSIMD_MATH_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Scores row_count rows of dimension float16 values against query. Returns 1 when a SIMD kernel did the work,
   0 when this CPU or shape needs the caller's portable fallback. */
int digup_scores_half(const uint16_t *rows, size_t row_count, const float *query, float *scores, size_t dimension);

/* Scores up to eight queries against each row and keeps only each row's maximum in scores. scores must already be
   initialized; this lets callers scan the matrix once per small group of queries. Same return contract as above. */
int digup_scores_half_max(const uint16_t *rows, size_t row_count, const float *queries, size_t query_count,
                          float *scores, size_t dimension);

/* Scores up to eight signed six-bit int8 queries against packed signed int8 rows and keeps only each row's maximum
   in scores. Every row is `dimension` quantized bytes followed by its little-endian float32 scale; row_stride is the
   distance between rows. query_scales convert exact integer dots back to approximate vector dot products;
   query_sums removes the +128 row bias used by the unsigned/signed SIMD multiplication. */
int digup_scores_int8_max(const int8_t *rows, size_t row_count, size_t row_stride, const int8_t *queries,
                          size_t query_count, const int32_t *query_sums, const float *query_scales,
                          float *scores, size_t dimension);

/* Quantizes one float16 row into the persistent packed SQ8 layout: dimension signed bytes followed by the row's
   float32 scale. Returns 1 when a SIMD kernel did the work, 0 when the caller needs its portable fallback. */
int digup_quantize_half_row_packed(const void *source, int8_t *destination, size_t dimension);

#ifdef __cplusplus
}
#endif

#endif
