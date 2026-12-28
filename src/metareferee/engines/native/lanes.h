/* W numbers at once, for the engines in shells.c and struts.c.

The wide registers of a processor work on two, four or eight numbers in one go. All programs here use the same few words
for them, so the text of an engine is the same for every processor. */

#ifndef LANES_H
#define LANES_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#if defined(__AVX512F__)
#include <immintrin.h>
#define W 8
#elif defined(__AVX__)
#include <immintrin.h>
#define W 4
#else
#define W 2
#endif

/* W numbers that are treated alike. The third type has the same content, but may begin anywhere in memory. */
typedef double vd __attribute__((vector_size(8 * W)));
typedef int64_t vl __attribute__((vector_size(8 * W)));
typedef double vu __attribute__((vector_size(8 * W), aligned(8), may_alias));

#define FOR(i, n) for (int64_t i = 0; i < (n); i++)
#define FEW(i, n) _Pragma("GCC unroll 8") for (int i = 0; i < (n); i++)
#define LANES for (int l = 0; l < W; l++)
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) < (b) ? (a) : (b))

static inline double dot(const double *a, const double *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

static inline double total(vd a) {
#if W == 8
    return _mm512_reduce_add_pd((__m512d)a);
#else
    double s = 0;
    LANES s += a[l];
    return s;
#endif
}
static inline double least(vd a) {
#if W == 8
    return _mm512_reduce_min_pd((__m512d)a);
#else
    double s = a[0];
    LANES s = MIN(s, a[l]);
    return s;
#endif
}
static inline vd pick(vl m, vd a, vd b) { return (vd)((m & (vl)a) | (~m & (vl)b)); }
static inline int any(vl m) {
#if W == 8
    return _mm512_test_epi64_mask((__m512i)m, (__m512i)m) != 0;
#elif W == 4
    return _mm256_movemask_pd((__m256d)m) != 0;
#else
    return (m[0] | m[1]) != 0;
#endif
}
/* 1 / a and the square root of a. With eight lanes, a rough value and two corrections are much faster than the exact way. */
static inline vd inverse(vd a) {
#if W == 8
    vd r = (vd)_mm512_rcp14_pd((__m512d)a);
    r += r * (1 - a * r);
    return r + r * (1 - a * r);
#else
    return 1 / a;
#endif
}
static inline vd root(vd a) {
#if W == 8
    vd r = (vd)_mm512_rsqrt14_pd((__m512d)a);
    r += 0.5 * r * (1 - a * r * r);
    vd s = a * r;
    s += 0.5 * r * (a - s * s);
    return pick(a > 0, s, a);
#elif W == 4
    return (vd)_mm256_sqrt_pd((__m256d)a);
#else
    LANES a[l] = sqrt(a[l]);
    return a;
#endif
}
static inline vd get(const double *p) { return (vd) * (const vu *)p; }
static inline void put(double *p, vd a) { *(vu *)p = (vu)a; }
static inline vd inner(const vd *a, const vd *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

/* The places of W nodes, whose numbers stand in `node` */
static inline void gather(const double *restrict from, const int32_t *restrict node, vd *restrict x) {
#if W >= 4
    __m256d part[3][W / 4];
    for (int k = 0; k < W / 4; k++, node += 4) {
        __m256d p[4];
        for (int l = 0; l < 4; l++) {
            const double *q = from + 3 * node[l];
            p[l] = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(q)), _mm_load_sd(q + 2), 1);
        }
        const __m256d a = _mm256_unpacklo_pd(p[0], p[1]), b = _mm256_unpacklo_pd(p[2], p[3]);
        const __m256d c = _mm256_unpackhi_pd(p[0], p[1]), d = _mm256_unpackhi_pd(p[2], p[3]);
        part[0][k] = _mm256_permute2f128_pd(a, b, 0x20), part[1][k] = _mm256_permute2f128_pd(c, d, 0x20);
        part[2][k] = _mm256_permute2f128_pd(a, b, 0x31);
    }
#if W == 8
    FEW(i, 3) x[i] = (vd)_mm512_insertf64x4(_mm512_castpd256_pd512(part[i][0]), part[i][1], 1);
#else
    FEW(i, 3) x[i] = (vd)part[i][0];
#endif
#else
    LANES FEW(i, 3) x[i][l] = from[3 * node[l] + i];
#endif
}

#endif
