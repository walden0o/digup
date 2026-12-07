#include "CSimdMath.h"

#if defined(__x86_64__) || defined(_M_X64)
#define DIGUP_X86_64 1
#include <immintrin.h>
#else
#define DIGUP_X86_64 0
#endif

#if DIGUP_X86_64

#if defined(_MSC_VER)
#include <intrin.h>
static int digup_have_avx2_f16c(void) {
    int info[4] = {0, 0, 0, 0};
    int function_count = 0;
    __cpuid(info, 0);
    function_count = info[0];
    if (function_count < 7) { return 0; }
    __cpuid(info, 1);
    if ((info[2] & (1 << 28)) == 0 || (info[2] & (1 << 29)) == 0) { return 0; }
    if ((info[2] & (1 << 27)) == 0 || (_xgetbv(0) & 0x6) != 0x6) { return 0; }
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) != 0;
}
#define DIGUP_TARGET_AVX2
#else
#if defined(__GNUC__) || defined(__clang__)
#define DIGUP_TARGET_AVX2 __attribute__((target("avx2,f16c")))
#else
#define DIGUP_TARGET_AVX2
#endif
#if defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
static unsigned long long digup_xgetbv0(void) {
    unsigned int eax = 0, edx = 0;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return eax | ((unsigned long long)edx << 32);
}
#endif
static int digup_have_avx2_f16c(void) {
#if defined(__GNUC__) || defined(__clang__)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) { return 0; }
    if ((ecx & bit_AVX) == 0 || (ecx & bit_F16C) == 0) { return 0; }
    if ((ecx & bit_XSAVE) == 0 || (ecx & bit_OSXSAVE) == 0) { return 0; }
    if ((digup_xgetbv0() & 0x6) != 0x6) { return 0; }
    if (__get_cpuid_max(0, NULL) < 7) { return 0; }
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    return (ebx & bit_AVX2) != 0;
#else
    return 0;
#endif
}
#endif

DIGUP_TARGET_AVX2
static void digup_scores_half_avx2(const uint16_t *rows, size_t row_count, const float *query, float *scores,
                                   size_t dimension) {
    for (size_t row = 0; row < row_count; row++) {
        const uint16_t *vector = rows + row * dimension;
        __m256 sum = _mm256_setzero_ps();
        for (size_t at = 0; at < dimension; at += 8) {
            __m128i halves = _mm_loadu_si128((const __m128i *)(const void *)(vector + at));
            __m256 floats = _mm256_cvtph_ps(halves);
            __m256 words = _mm256_loadu_ps(query + at);
            sum = _mm256_add_ps(sum, _mm256_mul_ps(floats, words));
        }
        __m128 pair = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
        pair = _mm_add_ps(pair, _mm_movehl_ps(pair, pair));
        pair = _mm_add_ss(pair, _mm_movehdup_ps(pair));
        scores[row] = _mm_cvtss_f32(pair);
    }
}


DIGUP_TARGET_AVX2
static inline float digup_horizontal_sum256(__m256 sum) {
    __m128 pair = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    pair = _mm_add_ps(pair, _mm_movehl_ps(pair, pair));
    pair = _mm_add_ss(pair, _mm_movehdup_ps(pair));
    return _mm_cvtss_f32(pair);
}

#define DIGUP_MAX_KERNEL(Q) \
DIGUP_TARGET_AVX2 \
static void digup_scores_half_max_avx2_##Q(const uint16_t *rows, size_t row_count, const float *queries, \
                                           float *scores, size_t dimension) { \
    for (size_t row = 0; row < row_count; row++) { \
        const uint16_t *vector = rows + row * dimension; \
        __m256 sums[Q]; \
        for (size_t q = 0; q < Q; q++) { sums[q] = _mm256_setzero_ps(); } \
        for (size_t at = 0; at < dimension; at += 8) { \
            __m128i halves = _mm_loadu_si128((const __m128i *)(const void *)(vector + at)); \
            __m256 floats = _mm256_cvtph_ps(halves); \
            for (size_t q = 0; q < Q; q++) { \
                __m256 words = _mm256_loadu_ps(queries + q * dimension + at); \
                sums[q] = _mm256_add_ps(sums[q], _mm256_mul_ps(floats, words)); \
            } \
        } \
        float best = scores[row]; \
        for (size_t q = 0; q < Q; q++) { \
            float score = digup_horizontal_sum256(sums[q]); \
            if (score > best) { best = score; } \
        } \
        scores[row] = best; \
    } \
}

DIGUP_MAX_KERNEL(2)
DIGUP_MAX_KERNEL(3)
DIGUP_MAX_KERNEL(4)
DIGUP_MAX_KERNEL(5)
DIGUP_MAX_KERNEL(6)
DIGUP_MAX_KERNEL(7)
DIGUP_MAX_KERNEL(8)

#endif

int digup_scores_half(const uint16_t *rows, size_t row_count, const float *query, float *scores, size_t dimension) {
#if DIGUP_X86_64
    if ((dimension % 8) == 0 && digup_have_avx2_f16c()) {
        digup_scores_half_avx2(rows, row_count, query, scores, dimension);
        return 1;
    }
#endif
    (void)rows;
    (void)row_count;
    (void)query;
    (void)scores;
    (void)dimension;
    return 0;
}


int digup_scores_half_max(const uint16_t *rows, size_t row_count, const float *queries, size_t query_count,
                          float *scores, size_t dimension) {
#if DIGUP_X86_64
    if ((dimension % 8) == 0 && query_count >= 2 && query_count <= 8 && digup_have_avx2_f16c()) {
        switch (query_count) {
        case 2: digup_scores_half_max_avx2_2(rows, row_count, queries, scores, dimension); break;
        case 3: digup_scores_half_max_avx2_3(rows, row_count, queries, scores, dimension); break;
        case 4: digup_scores_half_max_avx2_4(rows, row_count, queries, scores, dimension); break;
        case 5: digup_scores_half_max_avx2_5(rows, row_count, queries, scores, dimension); break;
        case 6: digup_scores_half_max_avx2_6(rows, row_count, queries, scores, dimension); break;
        case 7: digup_scores_half_max_avx2_7(rows, row_count, queries, scores, dimension); break;
        default: digup_scores_half_max_avx2_8(rows, row_count, queries, scores, dimension); break;
        }
        return 1;
    }
#endif
    (void)rows;
    (void)row_count;
    (void)queries;
    (void)query_count;
    (void)scores;
    (void)dimension;
    return 0;
}
