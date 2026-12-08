#include "CSimdMath.h"

#include <string.h>

#if defined(__x86_64__) || defined(_M_X64)
#define DIGUP_X86_64 1
#include <immintrin.h>
#else
#define DIGUP_X86_64 0
#endif

#if defined(__aarch64__)
#define DIGUP_ARM64 1
#include <arm_neon.h>
#else
#define DIGUP_ARM64 0
#endif

#if DIGUP_X86_64

/* clang-cl defines both __clang__ and _MSC_VER. It still needs clang's per-function target attribute;
   plain MSVC does not, because MSVC allows these intrinsics in every function and runtime dispatch gates their use. */
#if defined(__clang__) || defined(__GNUC__)
#define DIGUP_TARGET_AVX2 __attribute__((target("avx2,f16c")))
#else
#define DIGUP_TARGET_AVX2
#endif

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
#else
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

DIGUP_TARGET_AVX2
static inline int32_t digup_horizontal_sum_epi32(__m256i sum) {
    __m128i pair = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    pair = _mm_add_epi32(pair, _mm_shuffle_epi32(pair, 0x4e));
    pair = _mm_add_epi32(pair, _mm_shuffle_epi32(pair, 0xb1));
    return _mm_cvtsi128_si32(pair);
}

#define DIGUP_INT8_MAX_KERNEL(Q) \
DIGUP_TARGET_AVX2 \
static void digup_scores_int8_max_avx2_##Q(const int8_t *rows, size_t row_count, size_t row_stride, \
                                           const int8_t *queries, const int32_t *query_sums, \
                                           const float *query_scales, float *scores, size_t dimension) { \
    const __m256i bias = _mm256_set1_epi8((char)0x80); \
    const __m256i ones = _mm256_set1_epi16(1); \
    for (size_t row = 0; row < row_count; row++) { \
        const int8_t *vector = rows + row * row_stride; \
        float row_scale = 0.0f; \
        memcpy(&row_scale, vector + dimension, sizeof(row_scale)); \
        __m256i sums[Q]; \
        for (size_t q = 0; q < Q; q++) { sums[q] = _mm256_setzero_si256(); } \
        for (size_t at = 0; at < dimension; at += 32) { \
            __m256i bytes = _mm256_loadu_si256((const __m256i *)(const void *)(vector + at)); \
            bytes = _mm256_xor_si256(bytes, bias);   /* signed row + 128: the unsigned operand of maddubs */ \
            for (size_t q = 0; q < Q; q++) { \
                __m256i query_bytes = _mm256_loadu_si256((const __m256i *)(const void *)(queries + q * dimension + at)); \
                __m256i pairs = _mm256_maddubs_epi16(bytes, query_bytes); \
                sums[q] = _mm256_add_epi32(sums[q], _mm256_madd_epi16(pairs, ones)); \
            } \
        } \
        float best = scores[row]; \
        for (size_t q = 0; q < Q; q++) { \
            int32_t dot = digup_horizontal_sum_epi32(sums[q]) - 128 * query_sums[q]; \
            float score = (float)dot * row_scale * query_scales[q]; \
            if (score > best) { best = score; } \
        } \
        scores[row] = best; \
    } \
}

DIGUP_INT8_MAX_KERNEL(1)
DIGUP_INT8_MAX_KERNEL(2)
DIGUP_INT8_MAX_KERNEL(3)
DIGUP_INT8_MAX_KERNEL(4)
DIGUP_INT8_MAX_KERNEL(5)
DIGUP_INT8_MAX_KERNEL(6)
DIGUP_INT8_MAX_KERNEL(7)
DIGUP_INT8_MAX_KERNEL(8)

#endif



#if DIGUP_ARM64
static inline int32_t digup_horizontal_sum_neon(int32x4_t sum) {
    return vaddvq_s32(sum);
}

#define DIGUP_INT8_MAX_KERNEL_NEON(Q) \
static void digup_scores_int8_max_neon_##Q(const int8_t *rows, size_t row_count, size_t row_stride, \
                                           const int8_t *queries, const int32_t *query_sums, \
                                           const float *query_scales, float *scores, size_t dimension) { \
    (void)query_sums;   /* NEON multiplies signed rows directly, so there is no unsigned bias to remove. */ \
    for (size_t row = 0; row < row_count; row++) { \
        const int8_t *vector = rows + row * row_stride; \
        float row_scale = 0.0f; \
        memcpy(&row_scale, vector + dimension, sizeof(row_scale)); \
        int32x4_t sums[Q]; \
        for (size_t q = 0; q < Q; q++) { sums[q] = vdupq_n_s32(0); } \
        for (size_t at = 0; at < dimension; at += 16) { \
            int8x16_t bytes = vld1q_s8(vector + at); \
            for (size_t q = 0; q < Q; q++) { \
                int8x16_t query_bytes = vld1q_s8(queries + q * dimension + at); \
                int16x8_t low = vmull_s8(vget_low_s8(bytes), vget_low_s8(query_bytes)); \
                int16x8_t high = vmull_s8(vget_high_s8(bytes), vget_high_s8(query_bytes)); \
                sums[q] = vaddw_s16(sums[q], vget_low_s16(low)); \
                sums[q] = vaddw_s16(sums[q], vget_high_s16(low)); \
                sums[q] = vaddw_s16(sums[q], vget_low_s16(high)); \
                sums[q] = vaddw_s16(sums[q], vget_high_s16(high)); \
            } \
        } \
        float best = scores[row]; \
        for (size_t q = 0; q < Q; q++) { \
            float score = (float)digup_horizontal_sum_neon(sums[q]) * row_scale * query_scales[q]; \
            if (score > best) { best = score; } \
        } \
        scores[row] = best; \
    } \
}

DIGUP_INT8_MAX_KERNEL_NEON(1)
DIGUP_INT8_MAX_KERNEL_NEON(2)
DIGUP_INT8_MAX_KERNEL_NEON(3)
DIGUP_INT8_MAX_KERNEL_NEON(4)
DIGUP_INT8_MAX_KERNEL_NEON(5)
DIGUP_INT8_MAX_KERNEL_NEON(6)
DIGUP_INT8_MAX_KERNEL_NEON(7)
DIGUP_INT8_MAX_KERNEL_NEON(8)

static void digup_quantize_half_row_packed_neon(const uint16_t *source, int8_t *destination, size_t dimension) {
    float32x4_t largest4 = vdupq_n_f32(0);
    for (size_t at = 0; at < dimension; at += 8) {
        uint16x8_t halves = vld1q_u16(source + at);
        float32x4_t low = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(halves)));
        float32x4_t high = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(halves)));
        largest4 = vmaxq_f32(largest4, vmaxq_f32(vabsq_f32(low), vabsq_f32(high)));
    }
    float peak = vmaxvq_f32(largest4);
    float scale = peak > 0.0f ? peak / 127.0f : 0.0f;
    if (scale == 0.0f) {
        memset(destination, 0, dimension);
    } else {
        const float32x4_t divisor = vdupq_n_f32(scale);
        const float32x4_t half = vdupq_n_f32(0.5f);
        const float32x4_t negative_zero = vdupq_n_f32(-0.0f);
        for (size_t at = 0; at < dimension; at += 8) {
            uint16x8_t halves = vld1q_u16(source + at);
            float32x4_t parts[2] = {
                vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(halves))),
                vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(halves))),
            };
            for (size_t part = 0; part < 2; part++) {
                float32x4_t scaled = vdivq_f32(parts[part], divisor);
                scaled = vminq_f32(vmaxq_f32(scaled, vdupq_n_f32(-127.0f)), vdupq_n_f32(127.0f));
                uint32x4_t direction = vandq_u32(vreinterpretq_u32_f32(scaled),
                                                 vreinterpretq_u32_f32(negative_zero));
                float32x4_t adjustment = vreinterpretq_f32_u32(vorrq_u32(direction, vreinterpretq_u32_f32(half)));
                float32x4_t away = vaddq_f32(scaled, adjustment);
                int32x4_t integers = vcvtq_s32_f32(away);
                int32_t lanes[4];
                vst1q_s32(lanes, integers);
                for (size_t lane = 0; lane < 4; lane++) { destination[at + part * 4 + lane] = (int8_t)lanes[lane]; }
            }
        }
    }
    uint32_t scale_bits;
    memcpy(&scale_bits, &scale, sizeof(scale_bits));
    for (size_t byte = 0; byte < sizeof(scale_bits); byte++) {
        destination[dimension + byte] = (int8_t)((scale_bits >> (byte * 8)) & 0xff);
    }
}
#endif

#if DIGUP_X86_64
DIGUP_TARGET_AVX2
static inline float digup_horizontal_max256(__m256 value) {
    __m128 pair = _mm_max_ps(_mm256_castps256_ps128(value), _mm256_extractf128_ps(value, 1));
    pair = _mm_max_ps(pair, _mm_movehl_ps(pair, pair));
    pair = _mm_max_ss(pair, _mm_movehdup_ps(pair));
    return _mm_cvtss_f32(pair);
}

DIGUP_TARGET_AVX2
static void digup_quantize_half_row_packed_avx2(const uint16_t *source, int8_t *destination, size_t dimension) {
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 low = _mm256_set1_ps(-127.0f);
    const __m256 high = _mm256_set1_ps(127.0f);
    __m256 largest = _mm256_setzero_ps();
    for (size_t at = 0; at < dimension; at += 8) {
        __m128i halves = _mm_loadu_si128((const __m128i *)(const void *)(source + at));
        __m256 floats = _mm256_cvtph_ps(halves);
        largest = _mm256_max_ps(largest, _mm256_and_ps(floats, abs_mask));
    }
    float peak = digup_horizontal_max256(largest);
    float scale = peak > 0.0f ? peak / 127.0f : 0.0f;
    if (scale == 0.0f) {
        memset(destination, 0, dimension);
    } else {
        const __m256 divisor = _mm256_set1_ps(scale);
        for (size_t at = 0; at < dimension; at += 8) {
            __m128i halves = _mm_loadu_si128((const __m128i *)(const void *)(source + at));
            __m256 floats = _mm256_cvtph_ps(halves);
            __m256 scaled = _mm256_div_ps(floats, divisor);
            scaled = _mm256_min_ps(_mm256_max_ps(scaled, low), high);
            __m256 direction = _mm256_and_ps(scaled, sign_mask);
            __m256 away = _mm256_add_ps(scaled, _mm256_or_ps(direction, half));
            __m256 truncated = _mm256_round_ps(away, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
            __m256i integers = _mm256_cvttps_epi32(truncated);
            int32_t lanes[8];
            _mm256_storeu_si256((__m256i *)(void *)lanes, integers);
            for (size_t lane = 0; lane < 8; lane++) { destination[at + lane] = (int8_t)lanes[lane]; }
        }
    }
    uint32_t scale_bits;
    memcpy(&scale_bits, &scale, sizeof(scale_bits));
    for (size_t byte = 0; byte < sizeof(scale_bits); byte++) {
        destination[dimension + byte] = (int8_t)((scale_bits >> (byte * 8)) & 0xff);
    }
}
#endif

int digup_quantize_half_row_packed(const void *source, int8_t *destination, size_t dimension) {
#if DIGUP_X86_64
    if ((dimension % 8) == 0 && digup_have_avx2_f16c()) {
        digup_quantize_half_row_packed_avx2((const uint16_t *)source, destination, dimension);
        return 1;
    }
#endif
#if DIGUP_ARM64
    if ((dimension % 8) == 0) {
        digup_quantize_half_row_packed_neon((const uint16_t *)source, destination, dimension);
        return 1;
    }
#endif
    (void)source;
    (void)destination;
    (void)dimension;
    return 0;
}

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
int digup_scores_int8_max(const int8_t *rows, size_t row_count, size_t row_stride, const int8_t *queries,
                          size_t query_count, const int32_t *query_sums, const float *query_scales,
                          float *scores, size_t dimension) {
#if DIGUP_X86_64
    if ((dimension % 32) == 0 && query_count >= 1 && query_count <= 8 && digup_have_avx2_f16c()) {
        switch (query_count) {
        case 1: digup_scores_int8_max_avx2_1(rows, row_count, row_stride, queries, query_sums, query_scales, scores, dimension); break;
        case 2: digup_scores_int8_max_avx2_2(rows, row_count, row_stride, queries, query_sums, query_scales, scores, dimension); break;
        case 3: digup_scores_int8_max_avx2_3(rows, row_count, row_stride, queries, query_sums, query_scales, scores, dimension); break;
        case 4: digup_scores_int8_max_avx2_4(rows, row_count, row_stride, queries, query_sums, query_scales, scores, dimension); break;
        case 5: digup_scores_int8_max_avx2_5(rows, row_count, row_stride, queries, query_sums, query_scales, scores, dimension); break;
        case 6: digup_scores_int8_max_avx2_6(rows, row_count, row_stride, queries, query_sums, query_scales, scores, dimension); break;
        case 7: digup_scores_int8_max_avx2_7(rows, row_count, row_stride, queries, query_sums, query_scales, scores, dimension); break;
        default: digup_scores_int8_max_avx2_8(rows, row_count, row_stride, queries, query_sums, query_scales, scores, dimension); break;
        }
        return 1;
    }
#endif
#if DIGUP_ARM64
    if ((dimension % 16) == 0 && query_count >= 1 && query_count <= 8) {
        switch (query_count) {
        case 1: digup_scores_int8_max_neon_1(rows, row_count, row_stride, queries, query_sums, query_scales, scores, dimension); break;
        case 2: digup_scores_int8_max_neon_2(rows, row_count, row_stride, queries, query_sums, query_scales, scores, dimension); break;
        case 3: digup_scores_int8_max_neon_3(rows, row_count, row_stride, queries, query_sums, query_scales, scores, dimension); break;
        case 4: digup_scores_int8_max_neon_4(rows, row_count, row_stride, queries, query_sums, query_scales, scores, dimension); break;
        case 5: digup_scores_int8_max_neon_5(rows, row_count, row_stride, queries, query_sums, query_scales, scores, dimension); break;
        case 6: digup_scores_int8_max_neon_6(rows, row_count, row_stride, queries, query_sums, query_scales, scores, dimension); break;
        case 7: digup_scores_int8_max_neon_7(rows, row_count, row_stride, queries, query_sums, query_scales, scores, dimension); break;
        default: digup_scores_int8_max_neon_8(rows, row_count, row_stride, queries, query_sums, query_scales, scores, dimension); break;
        }
        return 1;
    }
#endif
    for (size_t row = 0; row < row_count; row++) {
        const int8_t *vector = rows + row * row_stride;
        float row_scale = 0.0f;
        memcpy(&row_scale, vector + dimension, sizeof(row_scale));
        float best = scores[row];
        for (size_t q = 0; q < query_count; q++) {
            int32_t dot = 0;
            for (size_t at = 0; at < dimension; at++) {
                dot += (int32_t)vector[at] * (int32_t)queries[q * dimension + at];
            }
            float score = (float)dot * row_scale * query_scales[q];
            if (score > best) { best = score; }
        }
        scores[row] = best;
    }
    return 1;
}
