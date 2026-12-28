/* Crushing of lattices made of thin smooth walls in space, such as the gyroid.

The middle surface of the wall is covered with triangles. A triangle and its three neighbours form a patch. The patch
tells how far the triangle is stretched and how strongly it is bent, so nodes only move and never need to turn (E. Onate
and F. Flores, 2005, call such a shell "rotation-free"). Five layers across the wall carry the stress, and each layer
yields by itself.

Strains are counted as logarithms from the start of the test. So a wall may turn and bend as far as it likes. There is
no stress across the wall, and its solid keeps its volume when it yields.

Walls touch at their true surface: a node of one wall pushes against the triangles of another one. All forces on nodes
are the exact slope of the energy in the layers. Units: the mass density is 1.

The block can repeat in all directions. It can also end at two rigid plates, at the height 0 and at the present height of
the block. There, the wall has edges. They are glued to the plates, or they touch the plates with friction.

The wide registers of the processor work on W triangles at once, as in fast.c. The last block of triangles is filled up
with copies of the first triangle that have no area. */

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
#define LAYERS 5
#define TABLE 2048
#define FLOOR 0.3

typedef struct {
    int64_t nodes, elements, blocks, pairs, rubber, yields, steps, broken, trial, plates, thins;
    double youngs, poisson, shear, c1, c2, table_step, thick;
    double k, friction, damping, reach, plate_k, plate_friction;
    double duration, strain_max, slow_strain, slow_speed, slow_ramp, slow_end;
    double start_x, start_y, start_z, side_mass, side_damping;
    double time, dt, old_x, old_y, old_z, new_x, new_y, new_z, speed_x, speed_y, side_lost, drop, last_out, work;
    double mean_out_x, mean_out_y, mean_out_z, mean_x, mean_y, mean_strain;
    double out_x, out_y, out_z, stored, motion, damped, contact, rubbed, gap, longest;
    double *x, *xo, *v, *f, *stiffness, *inertia, *mass, *held, *load;
    /* triangles, one after the other: six nodes of the patch with their copies */
    int32_t *patch;
    double *shift;
    /* triangles in blocks of W. All arrays: block, entry, lane. The same six nodes with their copies, slopes of the shape
    functions, and the state of the layers. For each block: does it reach into a copy, and is one of its sides glued? */
    int32_t *corner;
    double *offset, *own, *beside, *weight, *turn, *area, *curved, *before, *plastic, *hard, *yield;
    uint8_t *crosses, *glued;
    double *table_stress, *table_slope;
    /* candidates for contact: for each node a list of triangles */
    int32_t *begin, *near;
    double *near_shift;
    /* for each node: how close it may come to the lower and to the upper plate, or less than -1 if it is glued to one.
    For each side of a triangle, in blocks: the direction in which the wall leaves a plate to which it is glued, or zeros */
    double *touch, *mirror;
    /* friction. For each node and each of its two contacts: how far it is stretched, and the direction of the contact.
    For each node and plate: how far it is stretched. */
    double *grip, *plate_grip;
} Shell;

int64_t shell_bytes(void) { return (int64_t)sizeof(Shell); }
int64_t shell_width(void) { return W; }

static inline double dot(const double *a, const double *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

/* ---- W numbers at once ------------------------------------------------------------------------------------------ */

static inline double total(vd a) {
    double s = 0;
    LANES s += a[l];
    return s;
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

/* The inverse hyperbolic tangent of f, divided by f. s is the square of f, at most 0.0295. */
static inline vd series(vd s) {
    vd r = s * (1. / 21) + 1. / 19;
    r = r * s + 1. / 17, r = r * s + 1. / 15, r = r * s + 1. / 13, r = r * s + 1. / 11;
    r = r * s + 1. / 9, r = r * s + 1. / 7, r = r * s + 1. / 5, r = r * s + 1. / 3;
    return r * s + 1;
}

/* The natural logarithm. Each number is split into a power of two and a rest between 0.71 and 1.41. */
static inline vd logarithm(vd a) {
    const vl high = ((vl)a - 0x3fe6a09e667f3bcd) >> 52;
    const vd rest = (vd)((vl)a - (high << 52)), f = (rest - 1) * inverse(rest + 1);
    const vd power = (vd)(high + 0x4338000000000000) - 6755399441055744.0; /* a whole number becomes a decimal one */
    return power * 0.6931471805599453 + 2 * f * series(f * f);
}

/* The stress at which the solid yields after the plastic strain p, and how fast it grows */
static inline void look_up(const Shell *c, vd p, vd *slope, vd *limit) {
    const vd place = p * (1 / c->table_step);
    vd row, stress;
    LANES {
        const int32_t k = (int32_t)MIN(place[l], TABLE - 1);
        row[l] = k, stress[l] = c->table_stress[k], (*slope)[l] = c->table_slope[k];
    }
    *limit = stress + *slope * (p - row * c->table_step);
}

/* ---- the wall --------------------------------------------------------------------------------------------------- */

/* Stress in one layer of W triangles. C: squared stretches (11, 22, 12). S: the stress that belongs to half of C. The
plastic strain is updated. All directions belong to the undeformed triangle. Returns the triangles that are broken. */
static inline vl layer(const Shell *c, const vd *C, double *restrict plastic, double *restrict hard, double *restrict yield, vd *S) {
    const vd sum = C[0] + C[1], off = C[0] - C[1], det = C[0] * C[1] - C[2] * C[2];
    const vl broken = ~((det > 1e-6) & (sum > 0));
    if (c->rubber) { /* the solid keeps its volume, so the wall becomes thinner when it is stretched */
        const vd thin = inverse(det), slope = 2 * (c->c1 + 2 * c->c2 * (sum + thin - 3)), back = slope * thin * thin;
        S[0] = slope - back * C[1], S[1] = slope - back * C[0], S[2] = back * C[2];
        return broken;
    }
    /* strain: half the logarithm of C. If both stretches are nearly alike, a short series is more exact. */
    const vd one = (vd){0} + 1, wide = root(off * off + 4 * C[2] * C[2]), over = inverse(sum), q = wide * over;
    const vl alike = q < 0.17;
    vd beta = 2 * over * series(q * q);
    if (any(~alike)) beta = pick(alike, beta, logarithm((1 + q) * inverse(1 - q)) * inverse(pick(alike, one, wide)));
    const vd alpha = 0.5 * (logarithm(det) - beta * sum);
    const vd e0 = 0.5 * (alpha + beta * C[0]) - get(plastic), e1 = 0.5 * (alpha + beta * C[1]) - get(plastic + W);
    const vd e2 = 0.5 * beta * C[2] - get(plastic + 2 * W);
    vd a = c->youngs / (1 - c->poisson) * (e0 + e1), b = 2 * c->shear * (e0 - e1), t = 2 * c->shear * e2;
    if (c->yields) {
        const vd a2 = 0.25 * a * a, b2 = 0.75 * b * b + 3 * t * t, size2 = a2 + b2;
        vd limit = get(yield), slope = get(yield + W); /* they belong to the plastic strain so far */
        vl open = size2 > limit * limit;
        if (any(open)) {
            /* How much must flow until the stress fits the limit? The first guess would be exact if both parts of the stress
            fell alike. Then follows Newton's method for one unknown. */
            const double ga = c->youngs / (3 * (1 - c->poisson)), gb = 2 * c->shear;
            const vl yields = open;
            const vd p = get(hard), size = root(size2), even = (a2 * ga + b2 * gb) * inverse(size2);
            vd flow = pick(open, (size - limit) * inverse(even * limit + 2. / 3 * slope * size), (vd){0}), more, ia, ib;
            for (int turn = 0;; turn++) {
                const vd wa = 1 + ga * flow, wb = 1 + gb * flow, both = inverse(wa * wb);
                ia = both * wb, ib = both * wa;
                const vd a3 = a2 * ia * ia, b3 = b2 * ib * ib, square = a3 + b3, now = root(square);
                more = 2. / 3 * flow * now;
                look_up(c, p + more, &slope, &limit);
                const vd miss = now - limit;
                open &= (miss > 1e-10 * limit) | (miss < -1e-10 * limit);
                if (turn == 40 || !any(open)) break;
                /* the slope of the miss, times the stress */
                const vd falls = a3 * ia * ga + b3 * ib * gb, grows = 2. / 3 * slope;
                const vd next = flow + miss * now * inverse(falls * (1 - grows * flow) + grows * square);
                flow = pick(open, pick(next > 0, next, (vd){0}), flow);
            }
            a *= ia, b *= ib, t *= ib;
            if (!c->trial) {
                const vd s0 = 0.5 * (a + b), s1 = 0.5 * (a - b);
                put(plastic, get(plastic) + flow * (2 * s0 - s1) / 3);
                put(plastic + W, get(plastic + W) + flow * (2 * s1 - s0) / 3);
                put(plastic + 2 * W, get(plastic + 2 * W) + flow * t);
                put(hard, p + more), put(yield, pick(yields, limit, get(yield))), put(yield + W, pick(yields, slope, get(yield + W)));
            }
        }
    }
    /* from the stress of the logarithm to the stress that belongs to C: the slope of the logarithm of a matrix */
    const vl turned = wide > 1e-14 * sum;
    const vd narrow = inverse(pick(turned, wide, one)), cs = pick(turned, off * narrow, one), sn = pick(turned, 2 * C[2] * narrow, (vd){0});
    const vd tn = 0.5 * (a + b * cs) + t * sn, tt = 0.5 * (a - b * cs) - t * sn, ts = -0.5 * b * sn + t * cs;
    const vd share = 0.5 * inverse(det), sn1 = share * tn * (sum - wide), sn2 = share * tt * (sum + wide), ss = ts * beta;
    const vd mid = 0.5 * (sn1 + sn2), half = 0.5 * (sn1 - sn2);
    S[0] = mid + half * cs - ss * sn, S[1] = mid - half * cs + ss * sn, S[2] = half * sn + ss * cs;
    return broken;
}

static void elements(Shell *c) {
    static const double XI[LAYERS] = {-0.9061798459386640, -0.5384693101056831, 0, 0.5384693101056831, 0.9061798459386640};
    static const double SHARE[LAYERS] = {0.2369268850561891, 0.4786286704993665, 0.5688888888888889, 0.4786286704993665, 0.2369268850561891};
    static const int NEXT[3][3] = {{1, 2, 3}, {2, 0, 4}, {0, 1, 5}};
    const double box[3] = {c->new_x, c->new_y, c->new_z};
    const vd none = {0};
    const double third = 1. / 3;
    vd stored = none, out[3] = {none, none, none};
    vl broken = {0};
    FOR(number, c->blocks) {
        const int32_t *node = c->corner + 6 * W * number;
        const double *own = c->own + 6 * W * number, *beside = c->beside + 18 * W * number, *weight = c->weight + 3 * W * number;
        const double *turn = c->turn + 9 * W * number, *curved = c->curved + 3 * W * number;
        const vd area = get(c->area + W * number);
        vd x[6][3], a[2][3], phi[3][2][3], n0[3], up[3], share[3][3], mirror[3][3];
        vd g[3] = {none, none, none}, chi[3] = {get(curved), get(curved + W), get(curved + 2 * W)};
        vl held[3];
        FEW(j, 6) gather(c->x, node + W * j, x[j]);
        if (c->crosses[number]) {
            const double *offset = c->offset + 18 * W * number;
            FEW(j, 6) FEW(i, 3) x[j][i] += get(offset + W * (3 * j + i)) * box[i];
        }
        if (c->glued[number]) FEW(k, 3) { /* behind a glued side, the wall goes on as its own mirror image, so it cannot turn there */
            const double *m = c->mirror + W * (9 * number + 3 * k);
            vd far = none;
            FEW(i, 3) mirror[k][i] = get(m + W * i), far += (x[k][i] - x[NEXT[k][0]][i]) * mirror[k][i];
            held[k] = (mirror[k][0] != 0) | (mirror[k][1] != 0) | (mirror[k][2] != 0);
            FEW(i, 3) x[3 + k][i] = pick(held[k], x[k][i] - 2 * far * mirror[k][i], x[3 + k][i]);
        }
        FEW(d, 2) FEW(i, 3) a[d][i] = get(own + 3 * W * d) * x[0][i] + get(own + W * (3 * d + 1)) * x[1][i] + get(own + W * (3 * d + 2)) * x[2][i];
        n0[0] = a[0][1] * a[1][2] - a[0][2] * a[1][1];
        n0[1] = a[0][2] * a[1][0] - a[0][0] * a[1][2];
        n0[2] = a[0][0] * a[1][1] - a[0][1] * a[1][0];
        const vd size = root(inner(n0, n0)), unit = inverse(size);
        broken |= ~(size > 0);
        FEW(i, 3) up[i] = n0[i] * unit;
        vd edge[2][3];
        FEW(i, 3) edge[0][i] = x[1][i] - x[0][i], edge[1][i] = x[2][i] - x[0][i];
        const vd aa = inner(edge[0], edge[0]), ab = inner(edge[0], edge[1]), bb = inner(edge[1], edge[1]), whole = inverse(aa * bb - ab * ab);
        FEW(k, 3) {
            const vd w = get(weight + W * k);
            FEW(d, 2) {
                const double *p = beside + W * (6 * k + 3 * d);
                const vd p0 = get(p), p1 = get(p + W), p2 = get(p + 2 * W);
                FEW(i, 3) phi[k][d][i] = (1 - w) * a[d][i] + w * (p0 * x[NEXT[k][0]][i] + p1 * x[NEXT[k][1]][i] + p2 * x[NEXT[k][2]][i]);
            }
            /* how far the outer node of the neighbour lies above the plane of this triangle, and where in this plane */
            vd away[3];
            FEW(i, 3) away[i] = x[3 + k][i] - x[0][i];
            const vd above = inner(away, up), pa = inner(away, edge[0]), pb = inner(away, edge[1]);
            share[k][1] = (bb * pa - ab * pb) * whole, share[k][2] = (aa * pb - ab * pa) * whole;
            share[k][0] = 1 - share[k][1] - share[k][2];
            FEW(i, 3) chi[i] -= get(turn + W * (3 * k + i)) * above;
            g[0] += third * inner(phi[k][0], phi[k][0]), g[1] += third * inner(phi[k][1], phi[k][1]), g[2] += third * inner(phi[k][0], phi[k][1]);
        }
        /* a layer at the height z has the squared stretches g + 2 z chi + z z chi (1/g) chi */
        const vd small = inverse(g[0] * g[1] - g[2] * g[2]);
        /* if asked: the solid keeps its volume, so the layers move together where the wall is stretched */
        const vd thick = c->thins ? c->thick * root(small) : none + c->thick;
        const vd b00 = small * (g[1] * chi[0] - g[2] * chi[2]), b01 = small * (g[1] * chi[2] - g[2] * chi[1]);
        const vd b10 = small * (g[0] * chi[2] - g[2] * chi[0]), b11 = small * (g[0] * chi[1] - g[2] * chi[2]);
        const vd bow[3] = {chi[0] * b00 + chi[2] * b10, chi[2] * b01 + chi[1] * b11, chi[0] * b01 + chi[2] * b11};
        vd sum0[3] = {none, none, none}, sum1[3] = {none, none, none}, sum2[3] = {none, none, none};
        for (int h = 0; h < LAYERS; h++) {
            const double w = 0.5 * c->thick * SHARE[h];
            const vd z = 0.5 * thick * XI[h];
            const vd C[3] = {g[0] + z * (2 * chi[0] + z * bow[0]), g[1] + z * (2 * chi[1] + z * bow[1]), g[2] + z * (2 * chi[2] + z * bow[2])};
            vd S[3];
            const int64_t here = W * (LAYERS * number + h);
            broken |= layer(c, C, c->plastic + 3 * here, c->hard + here, c->yield + 2 * here, S);
            FEW(i, 3) sum0[i] += w * S[i], sum1[i] += w * z * S[i], sum2[i] += w * z * z * S[i];
        }
        /* the slope of the energy for g and for chi */
        const vd t00 = b00 * sum2[0] + b01 * sum2[2], t01 = b00 * sum2[2] + b01 * sum2[1];
        const vd t10 = b10 * sum2[0] + b11 * sum2[2], t11 = b10 * sum2[2] + b11 * sum2[1];
        vd force[3] = {sum0[0] - t00 * b00 - t01 * b01, sum0[1] - t10 * b10 - t11 * b11, sum0[2] - t00 * b10 - t01 * b11};
        const vd moment[3] = {sum1[0] + t00, sum1[1] + t11, sum1[2] + 0.5 * (t01 + t10)};
        if (c->thins) { /* a larger area makes the wall thinner, and this changes the strain of all layers */
            const vd all = small * (sum1[0] * chi[0] + sum1[1] * chi[1] + 2 * sum1[2] * chi[2] + sum2[0] * bow[0] + sum2[1] * bow[1] + 2 * sum2[2] * bow[2]);
            force[0] -= all * g[1], force[1] -= all * g[0], force[2] += all * g[2];
        }
        if (!c->trial) {
            double *old = c->before + 12 * W * number;
            vd gain = none;
            FEW(i, 3) {
                const double twice = i == 2 ? 2 : 1;
                double *old_g = old + W * i, *old_chi = old + W * (3 + i), *old_force = old + W * (6 + i), *old_moment = old + W * (9 + i);
                gain += twice * (0.25 * (force[i] + get(old_force)) * (g[i] - get(old_g)) + 0.5 * (moment[i] + get(old_moment)) * (chi[i] - get(old_chi)));
                put(old_g, g[i]), put(old_chi, chi[i]), put(old_force, force[i]), put(old_moment, moment[i]);
            }
            stored += area * gain;
        }
        /* the slope of the energy: first for the slopes of the surface, then for the nodes */
        vd pull[2][3] = {{none, none, none}, {none, none, none}}, part[6][3];
        FEW(j, 6) FEW(i, 3) part[j][i] = none;
        FEW(k, 3) {
            const vd w = get(weight + W * k);
            const double *r = turn + 3 * W * k;
            const vd lift = -(moment[0] * get(r) + moment[1] * get(r + W) + 2 * moment[2] * get(r + 2 * W));
            FEW(d, 2) {
                const vd na = d ? force[2] : force[0], nb = d ? force[1] : force[2];
                const double *p = beside + W * (6 * k + 3 * d);
                FEW(i, 3) {
                    const vd n = third * (na * phi[k][0][i] + nb * phi[k][1][i]);
                    pull[d][i] += (1 - w) * n;
                    FEW(j, 3) part[NEXT[k][j]][i] += get(p + W * j) * w * n;
                }
            }
            FEW(i, 3) {
                part[3 + k][i] += lift * up[i];
                FEW(j, 3) part[j][i] -= share[k][j] * lift * up[i];
            }
        }
        FEW(d, 2) FEW(i, 3) FEW(j, 3) part[j][i] += get(own + W * (3 * d + j)) * pull[d][i];
        if (c->glued[number]) FEW(k, 3) {
            const vd along = 2 * inner(part[3 + k], mirror[k]);
            FEW(i, 3) {
                const vd gone = pick(held[k], part[3 + k][i], none), turned = pick(held[k], along * mirror[k][i], none);
                part[k][i] += gone - turned, part[NEXT[k][0]][i] += turned, part[3 + k][i] -= gone;
            }
        }
        FEW(j, 6) {
            vd f[3];
            FEW(i, 3) f[i] = -area * part[j][i], out[i] += f[i] * x[j][i];
            LANES {
                double *p = c->f + 3 * node[W * j + l];
                p[0] += f[0][l], p[1] += f[1][l], p[2] += f[2][l];
            }
        }
    }
    if (any(broken)) c->broken = 1;
    c->stored += total(stored);
    c->out_x += total(out[0]) / box[0], c->out_y += total(out[1]) / box[1], c->out_z += total(out[2]) / box[2];
}

/* The point of a triangle that lies closest to p, as shares of the three corners (C. Ericson, 2005) */
static void closest(const double *p, double x[3][3], double *share) {
    double ab[3], ac[3], ap[3], bp[3], cp[3];
    FOR(i, 3) ab[i] = x[1][i] - x[0][i], ac[i] = x[2][i] - x[0][i], ap[i] = p[i] - x[0][i], bp[i] = p[i] - x[1][i], cp[i] = p[i] - x[2][i];
    const double d1 = dot(ab, ap), d2 = dot(ac, ap), d3 = dot(ab, bp), d4 = dot(ac, bp), d5 = dot(ab, cp), d6 = dot(ac, cp);
    double u = 0, w = 0;
    const double vc = d1 * d4 - d3 * d2, vb = d5 * d2 - d1 * d6, va = d3 * d6 - d5 * d4;
    if (d1 <= 0 && d2 <= 0) u = w = 0;
    else if (d3 >= 0 && d4 <= d3) u = 1;
    else if (d6 >= 0 && d5 <= d6) w = 1;
    else if (vc <= 0 && d1 >= 0 && d3 <= 0) u = d1 / (d1 - d3);
    else if (vb <= 0 && d2 >= 0 && d6 <= 0) w = d2 / (d2 - d6);
    else if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) w = (d4 - d3) / ((d4 - d3) + (d5 - d6)), u = 1 - w;
    else u = vb / (va + vb + vc), w = vc / (va + vb + vc);
    share[0] = 1 - u - w, share[1] = u, share[2] = w;
}

/* For pairs of a point and a triangle: how far are they apart? The triangle belongs to the copy that `step` names. */
void shell_distances(int64_t pairs, const int64_t *point, const int64_t *triangle, const double *step, const double *points,
                     const double *corners, const double *size, double *far) {
    FOR(k, pairs) {
        const double *p = points + 3 * point[k], *t = corners + 9 * triangle[k];
        double x[3][3], share[3], r = 0;
        FOR(j, 3) FOR(i, 3) x[j][i] = t[3 * j + i] + step[3 * k + i] * size[i];
        closest(p, x, share);
        FOR(i, 3) {
            const double d = p[i] - share[0] * x[0][i] - share[1] * x[1][i] - share[2] * x[2][i];
            r += d * d;
        }
        far[k] = sqrt(r);
    }
}

/* All pairs of a point and a copy of a triangle that are closer than `far`. For each pair: the point, the triangle, the copy
of the block in which this triangle lies, and the distance. The pairs of a point stand together. Returns the number of
pairs. If it is larger than `room`, the rest was only counted. Returns -1 if the memory is too small, and -2 if a triangle
is several times as large as the whole block, because then the calculation has become unstable.

Space is divided into boxes. The list of a box names the triangles that come close to it, so a point only looks into its
own box. A triangle that is stretched very far stands in many lists, but it does not make the others longer. */
int64_t shell_search(int64_t points, const double *p, int64_t triangles, const double *corners, const double *size, const int64_t *ends,
                     double far, int64_t room, int32_t *point, int32_t *triangle, int32_t *copy, double *distance) {
    const double reach = far * (1 + 1e-9);
    double typical = 0, edge[3];
    int64_t n[3], found = 0;
    double *ball = malloc(sizeof(double) * 4 * (triangles + 1)); /* middle and radius of each triangle */
    if (!ball) return -1;
    FOR(t, triangles) {
        const double *x = corners + 9 * t;
        double most = 0;
        FOR(i, 3) ball[4 * t + i] = (x[i] + x[3 + i] + x[6 + i]) / 3;
        FOR(j, 3) {
            double r = 0;
            FOR(i, 3) r += (x[3 * j + i] - ball[4 * t + i]) * (x[3 * j + i] - ball[4 * t + i]);
            most = MAX(most, r);
        }
        ball[4 * t + 3] = sqrt(most), typical += ball[4 * t + 3] / triangles;
        if (!(most < 9 * (size[0] * size[0] + size[1] * size[1] + size[2] * size[2]))) { free(ball); return -2; }
    }
    double side = 2 * (reach + typical), boxes;
    do { /* no more boxes than triangles, about */
        boxes = 1;
        FOR(i, 3) n[i] = MAX(1, (int64_t)MIN(size[i] / side, 1000)), boxes *= n[i];
        side *= 1.3;
    } while (boxes > 2. * triangles + 64);
    FOR(i, 3) edge[i] = size[i] / n[i];
    int64_t *first = calloc((size_t)(n[0] * n[1] * n[2] + 2), sizeof(int64_t));
    int32_t *who = 0, *wrap = 0;
    if (!first) { free(ball); return -1; }
    for (int fill = 0; fill < 2; fill++) {
        FOR(t, triangles) {
            const double *x = corners + 9 * t;
            int64_t low[3], high[3];
            FOR(i, 3) {
                low[i] = (int64_t)floor((MIN(MIN(x[i], x[3 + i]), x[6 + i]) - reach) / edge[i]);
                high[i] = (int64_t)floor((MAX(MAX(x[i], x[3 + i]), x[6 + i]) + reach) / edge[i]);
                if (ends[i]) low[i] = MIN(MAX(low[i], 0), n[i] - 1), high[i] = MIN(MAX(high[i], 0), n[i] - 1);
            }
            for (int64_t a = low[0]; a <= high[0]; a++) for (int64_t b = low[1]; b <= high[1]; b++) for (int64_t c = low[2]; c <= high[2]; c++) {
                const int64_t at[3] = {a, b, c};
                int64_t turn[3], place = 0;
                FOR(i, 3) turn[i] = at[i] >= 0 ? at[i] / n[i] : -((n[i] - 1 - at[i]) / n[i]), place = place * n[i] + at[i] - turn[i] * n[i];
                if (!fill) first[place + 2]++;
                else {
                    const int64_t k = first[place + 1]++;
                    who[k] = (int32_t)t, wrap[3 * k] = (int32_t)turn[0], wrap[3 * k + 1] = (int32_t)turn[1], wrap[3 * k + 2] = (int32_t)turn[2];
                }
            }
        }
        if (!fill) {
            FOR(k, n[0] * n[1] * n[2]) first[k + 2] += first[k + 1];
            const size_t all = (size_t)first[n[0] * n[1] * n[2] + 1] + 1;
            who = malloc(sizeof(int32_t) * all), wrap = malloc(sizeof(int32_t) * 3 * all);
            if (!who || !wrap) { free(who), free(wrap), free(first), free(ball); return -1; }
        }
    }
    FOR(k, points) {
        const double *q = p + 3 * k;
        int64_t turn[3], place = 0;
        FOR(i, 3) {
            const int64_t at = (int64_t)floor(q[i] / edge[i]);
            turn[i] = ends[i] ? 0 : at >= 0 ? at / n[i] : -((n[i] - 1 - at) / n[i]);
            place = place * n[i] + (ends[i] ? MIN(MAX(at, 0), n[i] - 1) : at - turn[i] * n[i]);
        }
        for (int64_t m = first[place]; m < first[place + 1]; m++) {
            const int32_t t = who[m], *w = wrap + 3 * m;
            double move[3], r = 0, x[3][3], share[3];
            FOR(i, 3) {
                move[i] = (double)(turn[i] - w[i]) * size[i];
                const double d = q[i] - ball[4 * t + i] - move[i];
                r += d * d;
            }
            const double most = reach + ball[4 * t + 3];
            if (r > most * most) continue;
            FOR(j, 3) FOR(i, 3) x[j][i] = corners[9 * t + 3 * j + i] + move[i];
            closest(q, x, share);
            r = 0;
            FOR(i, 3) {
                const double d = q[i] - share[0] * x[0][i] - share[1] * x[1][i] - share[2] * x[2][i];
                r += d * d;
            }
            r = sqrt(r);
            if (!(r < far)) continue;
            if (found < room) {
                point[found] = (int32_t)k, triangle[found] = t, distance[found] = r;
                FOR(i, 3) copy[3 * found + i] = (int32_t)(turn[i] - w[i]);
            }
            found++;
        }
    }
    free(who), free(wrap), free(first), free(ball);
    return found;
}

static void contact(Shell *c) {
    const double box[3] = {c->new_x, c->new_y, c->new_z}, grow[3] = {c->new_x - c->old_x, c->new_y - c->old_y, c->new_z - c->old_z};
    const double reach = c->reach, layer = 0.1 * reach;
    double out[3] = {0, 0, 0}, energy = 0, rubbed = 0;
    FOR(n, c->nodes) {
        const double *p = c->x + 3 * n;
        /* the closest triangle, and the closest one on another side of the node */
        double best[2] = {reach, reach}, share[2][3], away[2][3];
        int64_t which[2] = {-1, -1};
        for (int round = 0; round < 2; round++) {
            for (int64_t k = c->begin[n]; k < c->begin[n + 1]; k++) {
                const int32_t e = c->near[k], *node = c->patch + 6 * e;
                const double *s = c->shift + 18 * e, *m = c->near_shift + 3 * k;
                double x[3][3], part[3], r[3];
                FOR(j, 3) FOR(i, 3) x[j][i] = c->x[3 * node[j] + i] + (s[3 * j + i] + m[i]) * box[i];
                FOR(i, 3) r[i] = p[i] - (x[0][i] + x[1][i] + x[2][i]) / 3;
                if (dot(r, r) > (reach + c->longest) * (reach + c->longest)) continue;
                closest(p, x, part);
                FOR(i, 3) r[i] = p[i] - part[0] * x[0][i] - part[1] * x[1][i] - part[2] * x[2][i];
                const double far = sqrt(dot(r, r));
                if (far >= best[round] || far < 1e-12) continue;
                if (round && dot(r, away[0]) > 0.5 * far) continue; /* the same side as the first one */
                best[round] = far, which[round] = k;
                FOR(i, 3) share[round][i] = part[i], away[round][i] = r[i] / far;
            }
            if (which[round] < 0) break;
        }
        double kept[2][3] = {{0, 0, 0}, {0, 0, 0}}, *memory = c->grip + 12 * n;
        FOR(round, 2) FOR(old, 2) { /* a contact goes on if it keeps its direction, also on the next triangle */
            const double *grip = memory + 6 * old;
            if (which[round] >= 0 && dot(grip + 3, away[round]) > 0.5) FOR(i, 3) kept[round][i] = grip[i];
        }
        FOR(i, 12) memory[i] = 0;
        for (int round = 0; round < 2 && which[round] >= 0; round++) {
            const int32_t e = c->near[which[round]], *node = c->patch + 6 * e;
            const double *s = c->shift + 18 * e, *m = c->near_shift + 3 * which[round], *part = share[round], *normal = away[round];
            const double gap = best[round] - (reach - layer), wide = MAX(gap, FLOOR * layer), stiff = c->k * layer * layer / (wide * wide);
            /* the push grows ever faster when the gap closes, as in the engine for plane cells */
            double push = c->k * (layer - wide) * layer / wide, held = c->k * layer * (layer * log(layer / wide) - (layer - wide));
            if (gap < wide) {
                const double more = wide - gap;
                held += push * more + 0.5 * stiff * more * more;
                push += stiff * more;
            }
            /* friction: a soft spring along the wall that begins to slide when it exceeds its share of the push */
            double slide[3], size = 0;
            FOR(i, 3) {
                slide[i] = kept[round][i] + p[i] - c->xo[3 * n + i];
                FOR(j, 3) slide[i] -= part[j] * (c->x[3 * node[j] + i] - c->xo[3 * node[j] + i] + (s[3 * j + i] + m[i]) * grow[i]);
            }
            const double off = dot(slide, normal), side = c->k, most = c->friction * push;
            FOR(i, 3) slide[i] -= off * normal[i], size += slide[i] * slide[i];
            size = side * sqrt(size);
            const double keep = size > most ? most / size : 1;
            FOR(i, 3) {
                memory[6 * round + i] = keep * slide[i], memory[6 * round + 3 + i] = normal[i];
                const double f = push * normal[i] - side * keep * slide[i];
                c->f[3 * n + i] += f;
                FOR(j, 3) c->f[3 * node[j] + i] -= part[j] * f;
                out[i] += f * best[round] * normal[i];
            }
            c->stiffness[n] += stiff + side;
            FOR(j, 3) c->stiffness[node[j]] += part[j] * (stiff + side);
            energy += held + 0.5 * keep * keep * size * size / side, rubbed += size > most ? most * (size - most) / side : 0;
            c->gap = MIN(c->gap, gap / layer);
        }
    }
    c->contact += energy, c->rubbed += rubbed;
    c->out_x += out[0] / box[0], c->out_y += out[1] / box[1], c->out_z += out[2] / box[2];
}

/* Two rigid plates at the ends of the block. They do not move sideways. */
static void plates(Shell *c) {
    const double layer = 0.05 * c->thick;
    double out[3] = {0, 0, 0}, energy = 0, rubbed = 0;
    FOR(n, c->nodes) FOR(upper, 2) {
        const double *p = c->x + 3 * n, plate = upper ? c->new_z : 0, far = upper ? plate - p[2] : p[2];
        const double gap = far - c->touch[2 * n + upper] + layer;
        double *grip = c->plate_grip + 4 * n + 2 * upper;
        if (c->touch[2 * n + upper] < -1 || gap >= layer) { grip[0] = grip[1] = 0; continue; }
        const double wide = MAX(gap, FLOOR * layer), more = wide - gap, stiff = c->plate_k * layer * layer / (wide * wide);
        double push = c->plate_k * (layer - wide) * layer / wide;
        energy += c->plate_k * layer * (layer * log(layer / wide) - (layer - wide)) + push * more + 0.5 * stiff * more * more;
        push += stiff * more;
        const double slide[2] = {grip[0] + p[0] - c->xo[3 * n], grip[1] + p[1] - c->xo[3 * n + 1]}, side = 0.5 * c->plate_k;
        const double size = side * sqrt(slide[0] * slide[0] + slide[1] * slide[1]), most = c->plate_friction * push;
        const double keep = size > most ? most / size : 1;
        grip[0] = keep * slide[0], grip[1] = keep * slide[1];
        const double f[3] = {-side * grip[0], -side * grip[1], upper ? -push : push};
        FOR(i, 3) c->f[3 * n + i] += f[i];
        out[0] += f[0] * p[0], out[1] += f[1] * p[1], out[2] += f[2] * (p[2] - plate);
        c->stiffness[n] += stiff + side;
        energy += 0.5 * keep * keep * size * size / side, rubbed += size > most ? most * (size - most) / side : 0;
        c->gap = MIN(c->gap, gap / layer);
    }
    c->contact += energy, c->rubbed += rubbed;
    c->out_x += out[0] / c->new_x, c->out_y += out[1] / c->new_y, c->out_z += out[2] / c->new_z;
}

/* Average strain at the time t, as in kernels.py: first a slow part with an even speed, if the lattice needs one */
double shell_loading(const Shell *c, double t) {
    if (t < c->slow_end) {
        double s = MIN(t / c->slow_ramp, 1), begun = c->slow_ramp * s * s * s * (1 - 0.5 * s);
        return c->slow_speed * (begun + MAX(t - c->slow_ramp, 0));
    }
    const double later = t - c->slow_end, rest = c->duration - c->slow_end, s = MIN(MAX(later / rest, 0), 1);
    const double even = c->slow_strain + c->slow_speed * MIN(later, rest), whole = c->slow_strain + c->slow_speed * rest;
    return even + (c->strain_max - whole) * (s * s * s * (10 - 15 * s + 6 * s * s));
}

static void advance(Shell *c) {
    const double dt = c->dt;
    c->work += 0.5 * (c->last_out + c->out_z) * c->drop;
    c->last_out = c->out_z;
    c->mean_out_x += c->out_x, c->mean_out_y += c->out_y, c->mean_out_z += c->out_z;
    c->mean_strain += 1 - c->new_z / c->start_z, c->mean_x += c->new_x, c->mean_y += c->new_y;
    c->steps += 1, c->time += dt;
    const double height = c->start_z * (1 - shell_loading(c, c->time));
    c->old_x = c->new_x, c->old_y = c->new_y, c->old_z = c->new_z;
    if (c->side_mass > 0) {
        const double a = 0.5 * c->side_damping * dt;
        c->speed_x = ((1 - a) * c->speed_x + dt * c->out_x / c->side_mass) / (1 + a);
        c->speed_y = ((1 - a) * c->speed_y + dt * c->out_y / c->side_mass) / (1 + a);
        c->side_lost += c->side_damping * c->side_mass * (c->speed_x * c->speed_x + c->speed_y * c->speed_y) * dt;
        c->new_x += dt * c->speed_x, c->new_y += dt * c->speed_y;
    }
    c->drop = c->new_z - height, c->new_z = height;
    c->out_x = c->out_y = c->out_z = c->contact = c->motion = 0;
}

static void move_nodes(Shell *c) {
    const double dt = c->dt, a = 0.5 * c->damping * dt;
    const double ratio[3] = {c->new_x / c->old_x, c->new_y / c->old_y, c->new_z / c->old_z};
    double motion = 0, lost = 0;
    FOR(n, c->nodes) {
        const double before = c->inertia[n], needed = MAX(c->mass[n], 4 * dt * dt * c->stiffness[n]);
        const double now = MAX(needed, 0.98 * before), keep = before < now ? before / now : 1;
        FOR(i, 3) {
            const int64_t j = 3 * n + i;
            const double begin = c->v[j] * keep, f = c->f[j] + c->load[j];
            const double v = (begin * (1 - a) + f * dt / now) / (1 + a) * (1 - c->held[j]), mid = 0.5 * (begin + v);
            lost += 0.5 * (before * c->v[j] * c->v[j] - now * begin * begin + dt * f * (c->v[j] - begin)) + c->damping * now * mid * mid * dt;
            motion += 0.5 * now * v * v;
            c->v[j] = v;
            c->xo[j] = c->x[j];
            c->x[j] = c->x[j] * ratio[i] + v * (1 + ratio[i]) * (0.5 * dt);
            c->f[j] = 0;
        }
        c->inertia[n] = now, c->stiffness[n] = 0;
    }
    c->motion += motion, c->damped += lost;
}

void shell_forces(Shell *c) {
    elements(c);
    if (c->pairs) contact(c);
    if (c->plates) plates(c);
}

void shell_steps(Shell *c, int64_t count) {
    FOR(i, count) {
        if (c->broken || c->dt <= 0) return;
        advance(c);
        move_nodes(c);
        shell_forces(c);
    }
}
