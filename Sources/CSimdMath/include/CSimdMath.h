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

#ifdef __cplusplus
}
#endif

#endif
