/* Crushing of thick lattices in space. The solid is filled with small bricks.

A brick has eight corners and eight points at which the stress is known. Most of the change of volume is taken from the
average of the brick, because a solid that flows without changing its volume would lock otherwise. The stress turns with
the material, and it returns to the yield curve in every time step. Rubber follows exactly from its stored energy.

The surface is covered with triangles. A node of the surface pushes against the triangles of another wall, with a
friction that sticks first and slides later. This part, the plates and the free sides are the same as in shells.c.
Units: the mass density is 1.

The block can repeat in all directions. It can also end at two rigid plates, at the height 0 and at the present height
of the block. */

#include <math.h>
#include <stdint.h>

#define FOR(i, n) for (int64_t i = 0; i < (n); i++)
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define POINTS(q) _Pragma("omp simd") for (int q = 0; q < 8; q++)
#define TABLE 2048
#define FLOOR 0.3

typedef struct {
    int64_t nodes, elements, pairs, rubber, yields, steps, broken, plates, threads, skin;
    double lam, shear, c1, c2, bulk, table_step, average, viscosity, guard, guard_start;
    double k, friction, damping, plate_k, plate_friction, plate_reach;
    double duration, strain_max, slow_strain, slow_speed, slow_ramp, slow_end;
    double start_x, start_y, start_z, side_mass, side_damping;
    double time, dt, old_x, old_y, old_z, new_x, new_y, new_z, speed_x, speed_y, side_lost, drop, last_out, work;
    double mean_out_x, mean_out_y, mean_out_z, mean_x, mean_y, mean_strain;
    double out_x, out_y, out_z, stored, motion, damped, contact, rubbed, gap, longest, guarded;
    double *x, *xo, *v, *f, *stiffness, *inertia, *mass, *held, *load;
    /* bricks: eight corners with their copies, and the state of the eight points */
    int32_t *corner;
    double *shift, *volume, *corner0, *length, *force, *hard;
    uint8_t *watch;
    double *stress, *plastic, *limit, *resistance, *begin;
    double *table_stress, *table_slope;
    /* for each node, the places of its forces in the list of all corners */
    int32_t *first, *slot;
    /* the surface: its nodes, and its triangles with their copies. For each of these nodes a list of triangles */
    int32_t *skin_node, *triangle;
    double *triangle_shift;
    int32_t *near_first, *near;
    double *near_shift, *layer; /* layer: at this distance, a node begins to push */
    /* for each node: how close it may come to the lower and to the upper plate, or less than -1 if it is glued to one */
    double *touch, *grip, *plate_grip;
} Solid;

int64_t solid_bytes(void) { return (int64_t)sizeof(Solid); }

/* ---- a brick ------------------------------------------------------------------------------------------------------- */

typedef double Eight[8] __attribute__((aligned(64)));

static const double SIGN[3][8] = {{-1, 1, 1, -1, -1, 1, 1, -1}, {-1, -1, 1, 1, -1, -1, 1, 1}, {-1, -1, -1, -1, 1, 1, 1, 1}};
/* the four edges along each direction, from their begin to their end */
static const int EDGE[3][4][2] = {{{0, 1}, {3, 2}, {4, 5}, {7, 6}}, {{0, 3}, {1, 2}, {4, 7}, {5, 6}}, {{0, 4}, {1, 5}, {2, 6}, {3, 7}}};
/* the three neighbours of each corner, in the order that gives a positive volume */
static const int BESIDE[8][3] = {{1, 3, 4}, {2, 0, 5}, {3, 1, 6}, {0, 2, 7}, {7, 5, 0}, {4, 6, 1}, {5, 7, 2}, {6, 4, 3}};
static double SHARE[3][4][8] __attribute__((aligned(64))); /* how much an edge counts at a point */
static int ready = 0;

static void prepare(void) {
    const double g = 0.5773502691896258;
    FOR(d, 3) FOR(e, 4) FOR(q, 8) {
        const int a = EDGE[d][e][0];
        double w = 0.125;
        FOR(k, 3) if (k != d) w *= 1 + SIGN[k][a] * SIGN[k][q] * g;
        SHARE[d][e][q] = w;
    }
    ready = 1;
}

static inline double dot(const double *a, const double *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static inline void cross(const double *a, const double *b, double *c) {
    c[0] = a[1] * b[2] - a[2] * b[1], c[1] = a[2] * b[0] - a[0] * b[2], c[2] = a[0] * b[1] - a[1] * b[0];
}

/* Slopes of three functions along the three directions of the brick, at all points: out[direction][function] */
static inline void slopes(const double x[3][8], Eight out[3][3]) {
    FOR(d, 3) FOR(i, 3) {
        const double a = x[i][EDGE[d][0][1]] - x[i][EDGE[d][0][0]], b = x[i][EDGE[d][1][1]] - x[i][EDGE[d][1][0]];
        const double e = x[i][EDGE[d][2][1]] - x[i][EDGE[d][2][0]], h = x[i][EDGE[d][3][1]] - x[i][EDGE[d][3][0]];
        POINTS(q) out[d][i][q] = SHARE[d][0][q] * a + SHARE[d][1][q] * b + SHARE[d][2][q] * e + SHARE[d][3][q] * h;
    }
}

/* The opposite way: forces at the corners from values at the points */
static inline void spread(Eight in[3][3], double f[3][8]) {
    FOR(i, 3) FOR(a, 8) f[i][a] = 0;
    FOR(d, 3) FOR(i, 3) FOR(e, 4) {
        double s = 0;
#pragma omp simd reduction(+ : s)
        for (int q = 0; q < 8; q++) s += SHARE[d][e][q] * in[d][i][q];
        f[i][EDGE[d][e][1]] += s, f[i][EDGE[d][e][0]] -= s;
    }
}

/* Cofactors of a matrix at all points. Divided by the determinant, they are the turned inverse. */
static inline void cofactors(Eight a[3][3], Eight out[3][3]) {
    FOR(i, 3) FOR(j, 3) {
        const int m = (i + 1) % 3, n = (i + 2) % 3, r = (j + 1) % 3, s = (j + 2) % 3;
        POINTS(q) out[i][j][q] = a[m][r][q] * a[n][s][q] - a[m][s][q] * a[n][r][q];
    }
}

static inline double total(const double *a) {
    double s = 0;
#pragma omp simd reduction(+ : s)
    for (int q = 0; q < 8; q++) s += a[q];
    return s;
}

static inline void corners(const Solid *c, int64_t e, const double *from, double bx, double by, double bz, double x[3][8]) {
    const int32_t *n = c->corner + 8 * e;
    const double *s = c->shift + 24 * e, box[3] = {bx, by, bz};
    FOR(a, 8) FOR(i, 3) x[i][a] = from[3 * n[a] + i] + s[3 * a + i] * box[i];
}

/* Bring the stress of one point back to the yield curve. The share of the deviator that is kept is returned. */
static double flow(const Solid *c, double *plastic, double *limit, double mises) {
    const double inverse = 1 / c->table_step, g3 = 3 * c->shear, before = *plastic;
    double more = 0, now = 0, slope = 0;
    for (int turn = 0; turn < 40; turn++) {
        const double p = before + more;
        const int32_t row = (int32_t)MIN(p * inverse, TABLE - 1);
        slope = c->table_slope[row], now = c->table_stress[row] + slope * (p - row * c->table_step);
        const double miss = mises - g3 * more - now;
        if (fabs(miss) <= 1e-12 * now) break;
        more = MAX(more + miss / (g3 + slope), 0);
    }
    *plastic = before + more, *limit = now;
    return now / mises;
}

typedef struct {
    double stored, viscous, guarded, out[3];
    int64_t broken;
} Part;

/* A weak extra push keeps the corners of a brick open, along the slope of the energy r - 1 - ln r. */
static void keep_open(const Solid *c, int64_t e, double x[3][8], double f[3][8], Part *p) {
    const double *begin = c->corner0 + 8 * e, weight = c->guard * c->volume[e] * 0.125;
    double hard = 0;
    FOR(k, 8) {
        double side[3][3], cof[3][3];
        FOR(m, 3) FOR(i, 3) side[m][i] = x[i][BESIDE[k][m]] - x[i][k];
        cross(side[1], side[2], cof[0]), cross(side[2], side[0], cof[1]), cross(side[0], side[1], cof[2]);
        const double room = dot(side[0], cof[0]), most = c->guard_start * begin[k], r = room / most;
        if (!(room > 0)) p->broken = 1;
        if (r >= 1) continue;
        const double safe = MAX(r, 1e-6), pull = weight * (1 - 1 / safe) / most;
        FOR(m, 3) {
            FOR(i, 3) f[i][BESIDE[k][m]] += pull * cof[m][i], f[i][k] -= pull * cof[m][i];
            hard = MAX(hard, weight * dot(cof[m], cof[m]) / (safe * safe * most * most));
        }
        p->guarded += weight * (safe - 1 - log(safe));
    }
    c->hard[e] = hard;
}

static void plastic_brick(Solid *c, int64_t e, Part *p) {
    const double g2 = 2 * c->shear, share = c->average, lam = c->lam;
    double xo[3][8], x[3][8], mid[3][8], u[3][8], f[3][8];
    corners(c, e, c->xo, c->old_x, c->old_y, c->old_z, xo);
    corners(c, e, c->x, c->new_x, c->new_y, c->new_z, x);
    FOR(i, 3) FOR(a, 8) mid[i][a] = 0.5 * (xo[i][a] + x[i][a]), u[i][a] = x[i][a] - xo[i][a];
    Eight J[3][3], C[3][3], U[3][3], G[3][3], L[3][3], j, tr;
    slopes(mid, J), slopes(u, U), cofactors(J, C);
    POINTS(q) j[q] = J[0][0][q] * C[0][0][q] + J[0][1][q] * C[0][1][q] + J[0][2][q] * C[0][2][q];
    FOR(k, 3) FOR(d, 3) POINTS(q) G[k][d][q] = C[d][k][q] / j[q];
    FOR(i, 3) FOR(k, 3) POINTS(q) L[i][k][q] = U[0][i][q] * G[k][0][q] + U[1][i][q] * G[k][1][q] + U[2][i][q] * G[k][2][q];
    POINTS(q) tr[q] = L[0][0][q] + L[1][1][q] + L[2][2][q];
    Eight part;
    POINTS(q) part[q] = tr[q] * j[q];
    const double volume = total(j), swelling = total(part) / volume;
    const double viscous = c->viscosity * cbrt(fabs(volume)) * swelling / c->dt;
    double *state = c->stress + 48 * e;
    Eight o[6], n[6], ex[6], push, mises2, gain; /* xx, yy, zz, xy, yz, zx */
    static const int A[6] = {0, 1, 2, 0, 1, 2}, B[6] = {0, 1, 2, 1, 2, 0};
    FOR(k, 6) POINTS(q) o[k][q] = state[8 * k + q];
    FOR(k, 3) POINTS(q) ex[k][q] = L[k][k][q] + share * (swelling - tr[q]) / 3;
    for (int k = 3; k < 6; k++) POINTS(q) ex[k][q] = 0.5 * (L[A[k]][B[k]][q] + L[B[k]][A[k]][q]);
    {   /* turn the old stress with the material (T. J. R. Hughes and J. Winget, 1980) */
        Eight t[3], R[3][3], S[3][3], M[3][3];
        POINTS(q) t[0][q] = 0.25 * (L[2][1][q] - L[1][2][q]), t[1][q] = 0.25 * (L[0][2][q] - L[2][0][q]), t[2][q] = 0.25 * (L[1][0][q] - L[0][1][q]);
        FOR(a, 3) {
            const int b = (a + 1) % 3, d = (a + 2) % 3;
            POINTS(q) {
                const double size = t[0][q] * t[0][q] + t[1][q] * t[1][q] + t[2][q] * t[2][q], w = 2 / (1 + size);
                R[a][a][q] = 1 - w * (t[b][q] * t[b][q] + t[d][q] * t[d][q]);
                R[a][b][q] = w * (t[a][q] * t[b][q] - t[d][q]), R[a][d][q] = w * (t[a][q] * t[d][q] + t[b][q]);
            }
        }
        POINTS(q) S[0][0][q] = o[0][q], S[1][1][q] = o[1][q], S[2][2][q] = o[2][q], S[0][1][q] = S[1][0][q] = o[3][q],
                  S[1][2][q] = S[2][1][q] = o[4][q], S[2][0][q] = S[0][2][q] = o[5][q];
        FOR(a, 3) FOR(b, 3) POINTS(q) M[a][b][q] = R[a][0][q] * S[0][b][q] + R[a][1][q] * S[1][b][q] + R[a][2][q] * S[2][b][q];
        FOR(k, 6) POINTS(q) n[k][q] = M[A[k]][0][q] * R[B[k]][0][q] + M[A[k]][1][q] * R[B[k]][1][q] + M[A[k]][2][q] * R[B[k]][2][q];
    }
    POINTS(q) push[q] = lam * (ex[0][q] + ex[1][q] + ex[2][q]);
    FOR(k, 3) POINTS(q) n[k][q] += push[q] + g2 * ex[k][q];
    for (int k = 3; k < 6; k++) POINTS(q) n[k][q] += g2 * ex[k][q];
    POINTS(q) push[q] = (n[0][q] + n[1][q] + n[2][q]) / 3;
    FOR(k, 3) POINTS(q) n[k][q] -= push[q];
    if (c->yields) {
        double *plastic = c->plastic + 8 * e, *limit = c->limit + 8 * e;
        int many = 0;
        POINTS(q) mises2[q] = 1.5 * (n[0][q] * n[0][q] + n[1][q] * n[1][q] + n[2][q] * n[2][q]) +
                              3 * (n[3][q] * n[3][q] + n[4][q] * n[4][q] + n[5][q] * n[5][q]);
#pragma omp simd reduction(+ : many)
        for (int q = 0; q < 8; q++) many += mises2[q] > limit[q] * limit[q];
        if (many) FOR(q, 8) if (mises2[q] > limit[q] * limit[q]) {
            const double keep = flow(c, plastic + q, limit + q, sqrt(mises2[q]));
            FOR(k, 6) n[k][q] *= keep;
        }
    }
    POINTS(q) gain[q] = 0;
    FOR(k, 3) POINTS(q) gain[q] += (n[k][q] + push[q] + o[k][q]) * ex[k][q];
    for (int k = 3; k < 6; k++) POINTS(q) gain[q] += 2 * (n[k][q] + o[k][q]) * ex[k][q];
    POINTS(q) gain[q] *= 0.5 * j[q];
    p->stored += total(gain);
    FOR(k, 3) POINTS(q) state[8 * k + q] = n[k][q] + push[q];
    for (int k = 3; k < 6; k++) POINTS(q) state[8 * k + q] = n[k][q];
    p->viscous += 0.5 * (c->resistance[e] + viscous) * swelling * volume;
    c->resistance[e] = viscous;
    /* forces in the shape at the end of the step */
    Eight H[3][3], K[3][3], T[3][3], now;
    FOR(i, 3) FOR(k, 3) POINTS(q) H[i][k][q] = (i == k) + 0.5 * L[i][k][q];
    cofactors(H, K);
    POINTS(q) now[q] = j[q] * (H[0][0][q] * K[0][0][q] + H[0][1][q] * K[0][1][q] + H[0][2][q] * K[0][2][q]);
    POINTS(q) part[q] = push[q] * now[q];
    const double even = total(part) / total(now);
    POINTS(q) push[q] = (1 - share) * push[q] + share * even + viscous;
    POINTS(q) T[0][0][q] = n[0][q] + push[q], T[1][1][q] = n[1][q] + push[q], T[2][2][q] = n[2][q] + push[q],
              T[0][1][q] = T[1][0][q] = n[3][q], T[1][2][q] = T[2][1][q] = n[4][q], T[2][0][q] = T[0][2][q] = n[5][q];
    FOR(i, 3) {
        POINTS(q) part[q] = T[i][i][q] * now[q];
        p->out[i] -= total(part);
    }
    Eight P[3][3], W[3][3];
    FOR(i, 3) FOR(k, 3) POINTS(q) P[i][k][q] = j[q] * (T[i][0][q] * K[0][k][q] + T[i][1][q] * K[1][k][q] + T[i][2][q] * K[2][k][q]);
    FOR(d, 3) FOR(i, 3) POINTS(q) W[d][i][q] = P[i][0][q] * G[0][d][q] + P[i][1][q] * G[1][d][q] + P[i][2][q] * G[2][d][q];
    spread(W, f);
    if (c->watch[e]) {
        double extra[3][8] = {{0}};
        keep_open(c, e, x, extra, p);
        FOR(i, 3) FOR(a, 8) f[i][a] += extra[i][a], p->out[i] -= extra[i][a] * x[i][a];
    }
    FOR(i, 3) FOR(a, 8) c->force[24 * e + 3 * a + i] = f[i][a];
}

/* Rubber: energy = c1 (I - 3) + c2 (I - 3)^2 - 2 c1 ln J + bulk/2 (J - 1)^2. I is the sum of the squared stretches and J
the change of volume. Every point is first swollen or shrunk evenly until its J lies close to the average of the brick
(J. C. Simo, R. L. Taylor and K. S. Pister, 1985), so it takes hardly any work to change the volume of a single point.
Without this, bent struts of rubber would be much too stiff. begin: for each point the inverse slopes of the starting
shape (nine numbers) and its volume. */
static void rubber_brick(Solid *c, int64_t e, Part *p) {
    const double share = c->average, c1 = c->c1, c2 = c->c2, bulk = c->bulk, whole = c->volume[e];
    double x[3][8], xo[3][8], f[3][8];
    corners(c, e, c->x, c->new_x, c->new_y, c->new_z, x);
    corners(c, e, c->xo, c->old_x, c->old_y, c->old_z, xo);
    const double *begin = c->begin + 80 * e, *j0 = begin + 72;
    Eight X[3][3], Y[3][3], F[3][3], K[3][3], j, part, push;
    slopes(x, X), slopes(xo, Y);
    FOR(i, 3) FOR(k, 3) POINTS(q) F[i][k][q] = X[0][i][q] * begin[8 * (3 * k) + q] + X[1][i][q] * begin[8 * (3 * k + 1) + q] + X[2][i][q] * begin[8 * (3 * k + 2) + q];
    cofactors(F, K);
    POINTS(q) j[q] = MAX(F[0][0][q] * K[0][0][q] + F[0][1][q] * K[0][1][q] + F[0][2][q] * K[0][2][q], 1e-6);
    POINTS(q) part[q] = j[q] * j0[q];
    const double volume = total(part), mean = volume / whole;
    Eight Q[3][3], old;
    cofactors(Y, Q);
    POINTS(q) old[q] = Y[0][0][q] * Q[0][0][q] + Y[0][1][q] * Q[0][1][q] + Y[0][2][q] * Q[0][2][q];
    const double before = total(old), swelling = 2 * (volume - before) / (volume + before);
    const double viscous = c->viscosity * cbrt(fabs(volume)) * swelling / c->dt;
    /* swell: how much a point swells. inner: the sum of the squared stretches after that. near: its new J */
    Eight swell, near, inner, stiff, energy, pull;
    FOR(q, 8) swell[q] = pow(mean / j[q], share);
    POINTS(q) near[q] = j[q] * swell[q], inner[q] = 0;
    FOR(q, 8) swell[q] = cbrt(swell[q] * swell[q]), energy[q] = -2 * c1 * log(near[q]);
    FOR(i, 3) FOR(k, 3) POINTS(q) inner[q] += F[i][k][q] * F[i][k][q];
    POINTS(q) inner[q] *= swell[q];
    POINTS(q) {
        const double more = inner[q] - 3, way = c1 + 2 * c2 * more, press = -2 * c1 + bulk * (near[q] - 1) * near[q];
        energy[q] = j0[q] * (energy[q] + c1 * more + c2 * more * more + 0.5 * bulk * (near[q] - 1) * (near[q] - 1));
        stiff[q] = 2 * way * swell[q];
        pull[q] = 2 * share / 3 * way * inner[q];
        push[q] = ((1 - share) * press - pull[q]) / j[q];
        part[q] = j0[q] * (pull[q] + share * press);
    }
    const double even = total(part) / volume + viscous;
    POINTS(q) push[q] += even;
    p->stored += total(energy);
    Eight P[3][3], W[3][3];
    FOR(i, 3) FOR(k, 3) POINTS(q) P[i][k][q] = j0[q] * (stiff[q] * F[i][k][q] + push[q] * K[i][k][q]);
    FOR(i, 3) {
        POINTS(q) part[q] = P[i][0][q] * F[i][0][q] + P[i][1][q] * F[i][1][q] + P[i][2][q] * F[i][2][q];
        p->out[i] -= total(part);
    }
    FOR(d, 3) FOR(i, 3) POINTS(q) W[d][i][q] = P[i][0][q] * begin[8 * d + q] + P[i][1][q] * begin[8 * (3 + d) + q] + P[i][2][q] * begin[8 * (6 + d) + q];
    spread(W, f);
    p->viscous += 0.5 * (c->resistance[e] + viscous) * (volume - before);
    c->resistance[e] = viscous;
    if (c->watch[e]) {
        double extra[3][8] = {{0}};
        keep_open(c, e, x, extra, p);
        FOR(i, 3) FOR(a, 8) f[i][a] += extra[i][a], p->out[i] -= extra[i][a] * x[i][a];
    }
    FOR(i, 3) FOR(a, 8) c->force[24 * e + 3 * a + i] = f[i][a];
}

static void elements(Solid *c) {
    double stored = 0, viscous = 0, guarded = 0, ox = 0, oy = 0, oz = 0;
    int64_t broken = 0;
#pragma omp parallel for num_threads(c->threads) if (c->threads > 1) schedule(static) reduction(+ : stored, viscous, guarded, ox, oy, oz, broken)
    FOR(e, c->elements) {
        Part p = {0};
        c->hard[e] = 0;
        if (c->rubber) rubber_brick(c, e, &p);
        else plastic_brick(c, e, &p);
        stored += p.stored, viscous += p.viscous, guarded += p.guarded, broken += p.broken;
        ox += p.out[0], oy += p.out[1], oz += p.out[2];
    }
    if (c->rubber) c->stored = stored;
    else c->stored += stored;
    c->damped += viscous, c->guarded = guarded, c->contact += guarded, c->broken |= broken > 0;
    c->out_x += ox / c->new_x, c->out_y += oy / c->new_y, c->out_z += oz / c->new_z;
#pragma omp parallel for num_threads(c->threads) if (c->threads > 1) schedule(static)
    FOR(n, c->nodes) {
        double fx = 0, fy = 0, fz = 0, k = 0;
        for (int32_t s = c->first[n]; s < c->first[n + 1]; s++) {
            const double *g = c->force + 3 * c->slot[s];
            fx -= g[0], fy -= g[1], fz -= g[2], k += c->hard[c->slot[s] / 8];
        }
        c->f[3 * n] += fx, c->f[3 * n + 1] += fy, c->f[3 * n + 2] += fz, c->stiffness[n] += k;
    }
}

/* For each brick: the length that limits the time step, and whether a corner is nearly closed. Returns the shortest one.
The fastest swing of a brick is the one that changes its volume. For a cube, this length is its edge. */
double solid_measure(Solid *c) {
    double shortest = INFINITY;
    if (!ready) prepare();
#pragma omp parallel for num_threads(c->threads) if (c->threads > 1) schedule(static) reduction(min : shortest)
    FOR(e, c->elements) {
        double x[3][8], f[3][8], sum = 0;
        Eight J[3][3], C[3][3], j;
        corners(c, e, c->x, c->new_x, c->new_y, c->new_z, x);
        slopes(x, J), cofactors(J, C), spread(C, f);
        POINTS(q) j[q] = J[0][0][q] * C[0][0][q] + J[0][1][q] * C[0][1][q] + J[0][2][q] * C[0][2][q];
        FOR(i, 3) FOR(a, 8) sum += f[i][a] * f[i][a];
        c->length[e] = MAX(total(j), 1e-30) * sqrt(1.5 / sum);
        shortest = MIN(shortest, c->length[e]);
        c->watch[e] = 0;
        FOR(k, 8) {
            double side[3][3], cof[3];
            FOR(m, 3) FOR(i, 3) side[m][i] = x[i][BESIDE[k][m]] - x[i][k];
            cross(side[1], side[2], cof);
            c->watch[e] |= !(dot(side[0], cof) > 2 * c->guard_start * c->corner0[8 * e + k]);
        }
    }
    return shortest;
}

/* Bricks that are shorter than the limit get more mass. Returns the added mass. */
double solid_weigh(Solid *c, double limit) {
    double added = 0;
    FOR(n, c->nodes) c->mass[n] = 0;
    FOR(e, c->elements) {
        const double ratio = limit / MAX(c->length[e], 1e-3 * limit), mass = c->volume[e] * MAX(1, ratio * ratio);
        added += mass - c->volume[e];
        FOR(a, 8) c->mass[c->corner[8 * e + a]] += 0.125 * mass;
    }
    return added;
}

/* ---- contact, as in shells.c --------------------------------------------------------------------------------------- */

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

/* Force, stiffness and energy of the push between two surfaces that are closer than `layer` */
static inline void push_away(double gap, double layer, double k, double *out) {
    const double wide = MAX(gap, FLOOR * layer), more = wide - gap, stiff = k * layer * layer / (wide * wide);
    const double push = k * (layer - wide) * layer / wide;
    out[0] = push + stiff * more, out[1] = stiff;
    out[2] = k * layer * (layer * log(layer / wide) - (layer - wide)) + push * more + 0.5 * stiff * more * more;
}

static void contact(Solid *c) {
    const double box[3] = {c->new_x, c->new_y, c->new_z}, grow[3] = {c->new_x - c->old_x, c->new_y - c->old_y, c->new_z - c->old_z};
    double out[3] = {0, 0, 0}, energy = 0, rubbed = 0;
    FOR(s, c->skin) {
        const int32_t n = c->skin_node[s];
        const double reach = c->layer[s], far_away = (reach + c->longest) * (reach + c->longest);
        const double *p = c->x + 3 * n;
        double *memory = c->grip + 12 * s;
        if (c->near_first[s] == c->near_first[s + 1]) { /* nothing is near, so friction forgets everything */
            FOR(i, 12) memory[i] = 0;
            continue;
        }
        /* the closest triangle, and the closest one on another side of the node */
        double best[2] = {reach, reach}, share[2][3], away[2][3];
        int64_t which[2] = {-1, -1};
        for (int round = 0; round < 2; round++) {
            for (int64_t k = c->near_first[s]; k < c->near_first[s + 1]; k++) {
                const int32_t e = c->near[k], *node = c->triangle + 3 * e;
                const double *h = c->triangle_shift + 9 * e, *m = c->near_shift + 3 * k;
                double x[3][3], part[3], r[3];
                FOR(j, 3) FOR(i, 3) x[j][i] = c->x[3 * node[j] + i] + (h[3 * j + i] + m[i]) * box[i];
                FOR(i, 3) r[i] = p[i] - (x[0][i] + x[1][i] + x[2][i]) / 3;
                if (dot(r, r) > far_away) continue;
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
        double kept[2][3] = {{0, 0, 0}, {0, 0, 0}};
        FOR(round, 2) FOR(old, 2) { /* a contact goes on if it keeps its direction, also on the next triangle */
            const double *grip = memory + 6 * old;
            if (which[round] >= 0 && dot(grip + 3, away[round]) > 0.5) FOR(i, 3) kept[round][i] = grip[i];
        }
        FOR(i, 12) memory[i] = 0;
        for (int round = 0; round < 2 && which[round] >= 0; round++) {
            const int32_t e = c->near[which[round]], *node = c->triangle + 3 * e;
            const double *h = c->triangle_shift + 9 * e, *m = c->near_shift + 3 * which[round], *part = share[round], *normal = away[round];
            double press[3], slide[3], size = 0;
            push_away(best[round], reach, c->k, press);
            /* friction: a spring along the wall that begins to slide when it exceeds its share of the push */
            FOR(i, 3) {
                slide[i] = kept[round][i] + p[i] - c->xo[3 * n + i];
                FOR(j, 3) slide[i] -= part[j] * (c->x[3 * node[j] + i] - c->xo[3 * node[j] + i] + (h[3 * j + i] + m[i]) * grow[i]);
            }
            const double off = dot(slide, normal), side = 0.5 * c->k, most = c->friction * press[0];
            FOR(i, 3) slide[i] -= off * normal[i], size += slide[i] * slide[i];
            size = side * sqrt(size);
            const double keep = size > most ? most / size : 1;
            FOR(i, 3) {
                memory[6 * round + i] = keep * slide[i], memory[6 * round + 3 + i] = normal[i];
                const double f = press[0] * normal[i] - side * keep * slide[i];
                c->f[3 * n + i] += f;
                FOR(j, 3) c->f[3 * node[j] + i] -= part[j] * f;
                out[i] += f * best[round] * normal[i];
            }
            c->stiffness[n] += press[1] + side;
            FOR(j, 3) c->stiffness[node[j]] += part[j] * (press[1] + side);
            energy += press[2] + 0.5 * keep * keep * size * size / side, rubbed += size > most ? most * (size - most) / side : 0;
            c->gap = MIN(c->gap, best[round] / reach);
        }
    }
    c->contact += energy, c->rubbed += rubbed;
    c->out_x += out[0] / box[0], c->out_y += out[1] / box[1], c->out_z += out[2] / box[2];
}

/* Two rigid plates at the ends of the block. They do not move sideways. */
static void plates(Solid *c) {
    const double layer = c->plate_reach;
    double out[3] = {0, 0, 0}, energy = 0, rubbed = 0;
    FOR(n, c->nodes) FOR(upper, 2) {
        const double *p = c->x + 3 * n, plate = upper ? c->new_z : 0, far = upper ? plate - p[2] : p[2];
        const double gap = far - c->touch[2 * n + upper] + layer;
        double *grip = c->plate_grip + 4 * n + 2 * upper;
        if (c->touch[2 * n + upper] < -1 || gap >= layer) { grip[0] = grip[1] = 0; continue; }
        double press[3];
        push_away(gap, layer, c->plate_k, press);
        const double slide[2] = {grip[0] + p[0] - c->xo[3 * n], grip[1] + p[1] - c->xo[3 * n + 1]}, side = 0.5 * c->plate_k;
        const double size = side * sqrt(slide[0] * slide[0] + slide[1] * slide[1]), most = c->plate_friction * press[0];
        const double keep = size > most ? most / size : 1;
        grip[0] = keep * slide[0], grip[1] = keep * slide[1];
        const double f[3] = {-side * grip[0], -side * grip[1], upper ? -press[0] : press[0]};
        FOR(i, 3) c->f[3 * n + i] += f[i];
        out[0] += f[0] * p[0], out[1] += f[1] * p[1], out[2] += f[2] * (p[2] - plate);
        c->stiffness[n] += press[1] + side;
        energy += press[2] + 0.5 * keep * keep * size * size / side, rubbed += size > most ? most * (size - most) / side : 0;
        c->gap = MIN(c->gap, gap / layer);
    }
    c->contact += energy, c->rubbed += rubbed;
    c->out_x += out[0] / c->new_x, c->out_y += out[1] / c->new_y, c->out_z += out[2] / c->new_z;
}

/* ---- motion -------------------------------------------------------------------------------------------------------- */

/* Average strain at the time t, as in kernels.py: first a slow part with an even speed, if the lattice needs one */
double solid_loading(const Solid *c, double t) {
    if (t < c->slow_end) {
        double s = MIN(t / c->slow_ramp, 1), begun = c->slow_ramp * s * s * s * (1 - 0.5 * s);
        return c->slow_speed * (begun + MAX(t - c->slow_ramp, 0));
    }
    const double later = t - c->slow_end, rest = c->duration - c->slow_end, s = MIN(MAX(later / rest, 0), 1);
    const double even = c->slow_strain + c->slow_speed * MIN(later, rest), whole = c->slow_strain + c->slow_speed * rest;
    return even + (c->strain_max - whole) * (s * s * s * (10 - 15 * s + 6 * s * s));
}

static void advance(Solid *c) {
    const double dt = c->dt;
    c->work += 0.5 * (c->last_out + c->out_z) * c->drop;
    c->last_out = c->out_z;
    c->mean_out_x += c->out_x, c->mean_out_y += c->out_y, c->mean_out_z += c->out_z;
    c->mean_strain += 1 - c->new_z / c->start_z, c->mean_x += c->new_x, c->mean_y += c->new_y;
    c->steps += 1, c->time += dt;
    const double height = c->start_z * (1 - solid_loading(c, c->time));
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

static void move_nodes(Solid *c) {
    const double dt = c->dt, a = 0.5 * c->damping * dt;
    const double ratio[3] = {c->new_x / c->old_x, c->new_y / c->old_y, c->new_z / c->old_z};
    double motion = 0, lost = 0;
#pragma omp parallel for num_threads(c->threads) if (c->threads > 1) schedule(static) reduction(+ : motion, lost)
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

void solid_forces(Solid *c) {
    if (!ready) prepare();
    elements(c);
    if (c->pairs) contact(c);
    if (c->plates) plates(c);
}

void solid_steps(Solid *c, int64_t count) {
    FOR(i, count) {
        if (c->broken || c->dt <= 0) return;
        advance(c);
        move_nodes(c);
        solid_forces(c);
    }
}
