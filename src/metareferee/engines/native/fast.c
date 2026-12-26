/* The fast version of the own engine for ordinary processors.

It does the same calculation as kernels.py, but for one cell at a time. The wide registers of the processor work on
several elements at once, and nothing is calculated twice. The names are the same as in kernels.py, where each step is
explained. When you change one of the two files, change the other one too: tests/test_fast_engine.py compares them.

All numbers are in double precision. The result does not depend on the number of threads. */

#include <math.h>
#include <stdint.h>

#if defined(__AVX512F__)
#include <immintrin.h>
#define W 8
#elif defined(__AVX__)
#include <immintrin.h>
#define W 4
#else
#define W 2
#endif

/* W numbers that are treated alike. The second type has the same content, but may begin anywhere in memory. */
typedef double vd __attribute__((vector_size(8 * W)));
typedef int64_t vl __attribute__((vector_size(8 * W)));
typedef double vu __attribute__((vector_size(8 * W), aligned(8), may_alias));

#define GAUSS 0.5773502691896258
#define A ((1 + GAUSS) / 4)
#define B ((1 - GAUSS) / 4)
#define FLOOR 0.3
#define CHUNK 128
#define NODES 2048
#define EDGES 256
#define NEAR 48
#define FOR(i, n) for (int64_t i = 0; i < (n); i++)
#define FOUR(i) _Pragma("GCC unroll 4") for (int i = 0; i < 4; i++)
#define LANES for (int l = 0; l < W; l++)
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) < (b) ? (a) : (b))

typedef struct {
    int64_t nodes, quads, edges, rows, rubber, plates, side_free, threads, broken, steps;
    int64_t show; /* 1 in the last step of a round. Only then, somebody looks at the energy that rubber stores. */
    int64_t reduced; /* 1: elements with a single point, only for replicas of published tests */
    double thick, relax, hourglass; /* and their resistance against fast stretching; see one_point_elements */
    double lam, shear, c1, c2, bulk, log_term, average, viscosity, guard, guard_start;
    double distance, k, friction, plate_friction, damping;
    double duration, strain_max, slow_strain, slow_speed, slow_ramp, slow_end, start_x, start_y, side_mass, side_damping;
    double leg_from, leg_to, leg_start, leg_time;
    double time, dt, old_x, old_y, new_x, new_y, side_speed, side_lost, drop, last_out, work;
    double mean_out_x, mean_out_y, mean_width, mean_strain, mean_top, mean_bottom;
    double out_x, out_y, stored, guarded, viscous, motion, damped, contact, rubbed, top, bottom, gap;
    /* nodes */
    double *x, *y, *xo, *yo, *vx, *vy, *fx, *fy, *stiffness, *inertia, *mass, *free_x, *free_y;
    int32_t *side;
    /* elements, in blocks of W */
    int32_t *corner;                          /* block, corner, lane */
    double *offset, *area0, *corner0, *length; /* block, 8 (x of 4 corners, y of 4 corners), lane; and so on */
    uint8_t *crosses;
    double *stress, *plastic, *yield, *base, *slope, *until, *resistance, *begin;
    double *table_strain, *table_stress;
    /* corner forces, and where each node finds its own; only needed for more than one thread */
    double *force;
    int32_t *first, *slot;
    /* contact */
    int32_t *edge_node, *count, *near, *segment, *beside, *partner;
    double *near_shift, *segment_shift, *slip, *plate_slip;
} Cell;

typedef struct {
    vd out_x, out_y, stored, viscous;
    double guarded, guard_x, guard_y;
    int64_t broken;
} Part;

int64_t cell_width(void) { return W; }
int64_t cell_bytes(void) { return (int64_t)sizeof(Cell); }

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
static inline vd root(vd a) {
    LANES a[l] = sqrt(a[l]);
    return a;
}
static inline vd logarithm(vd a) {
    LANES a[l] = log(a[l]);
    return a;
}
static inline vd get(const double *p) { return (vd) * (const vu *)p; }
static inline void put(double *p, vd a) { *(vu *)p = (vu)a; }

/* ---- elements ------------------------------------------------------------------------------------------------- */

/* Corner positions of W elements */
static inline void corners(const Cell *c, int64_t b, const double *px, const double *py, double sx, double sy, vd *x, vd *y) {
    const int32_t *n = c->corner + 4 * W * b;
    FOUR(k) {
        LANES x[k][l] = px[n[k * W + l]];
        LANES y[k][l] = py[n[k * W + l]];
    }
    if (c->crosses[b]) {
        const double *s = c->offset + 8 * W * b;
        FOUR(k) {
            x[k] += get(s + k * W) * sx;
            y[k] += get(s + (k + 4) * W) * sy;
        }
    }
}

/* Slopes of a quantity along the two local directions: at the lower and upper, and at the left and right points */
static inline void slopes(const vd *v, vd *along, vd *across) {
    vd low = v[1] - v[0], high = v[2] - v[3], left = v[3] - v[0], right = v[2] - v[1];
    along[0] = A * low + B * high;
    along[1] = B * low + A * high;
    across[0] = A * left + B * right;
    across[1] = B * left + A * right;
}

/* The opposite way: corner forces from the sums over the points */
static inline void spread(const vd *along, const vd *across, vd *f) {
    vd p = A * along[0] + B * along[1], r = B * along[0] + A * along[1];
    vd s = A * across[0] + B * across[1], t = B * across[0] + A * across[1];
    f[0] = -p - s;
    f[1] = p - t;
    f[2] = r + t;
    f[3] = s - r;
}

/* 1 / a for four numbers with a single division, which is slow */
static inline void invert(const vd *a, vd *out) {
    vd p = a[0] * a[1], r = a[2] * a[3], both = 1 / (p * r);
    out[0] = both * r * a[1], out[1] = both * r * a[0], out[2] = both * p * a[3], out[3] = both * p * a[2];
}

static const int UP[4] = {0, 0, 1, 1}, RIGHT[4] = {0, 1, 1, 0}; /* place of the four points */

/* The barrier against elements that turn inside out, for a single element */
static void guard_element(const Cell *c, int64_t b, int l, const vd *x, const vd *y, vd *fx, vd *fy, double *stiff, Part *p) {
    const double *corner0 = c->corner0 + 4 * W * b, weight = c->guard * c->area0[W * b + l] * 0.25;
    double gx[4] = {0}, gy[4] = {0}, energy = 0, hard = 0, smallest = 1;
    FOUR(k) {
        int n = (k + 1) % 4, m = (k + 3) % 4;
        double ax = x[n][l] - x[k][l], ay = y[n][l] - y[k][l], bx = x[m][l] - x[k][l], by = y[m][l] - y[k][l];
        double area = ax * by - ay * bx, begin = corner0[k * W + l] * c->guard_start, r = area / begin;
        smallest = MIN(smallest, area / corner0[k * W + l]);
        if (r < 1) {
            double safe = MAX(r, 1e-6), pull = weight * (1 - 1 / safe) / begin;
            double d1x = by * pull, d1y = -bx * pull, d2x = -ay * pull, d2y = ax * pull;
            gx[n] += d1x, gy[n] += d1y, gx[m] += d2x, gy[m] += d2y;
            gx[k] -= d1x + d2x, gy[k] -= d1y + d2y;
            energy += weight * (safe - 1 - log(safe));
            hard += weight * MAX(ax * ax + ay * ay, bx * bx + by * by) / (safe * begin * safe * begin);
        }
    }
    p->broken |= smallest <= 0;
    if (c->guard <= 0) return;
    FOUR(k) {
        fx[k][l] += gx[k];
        fy[k][l] += gy[k];
        p->guard_x -= gx[k] * x[k][l] / c->new_x;
        p->guard_y -= gy[k] * y[k][l] / c->new_y;
    }
    stiff[l] = hard;
    p->guarded += energy;
}

/* Watch the corners, and hand the forces over to the nodes */
static inline void finish(Cell *c, int64_t b, const vd *x, const vd *y, vd *fx, vd *fy, Part *p) {
    double stiff[W] = {0};
    const double *corner0 = c->corner0 + 4 * W * b;
    vl low = (vl){0};
    FOUR(k) {
        int n = (k + 1) % 4, m = (k + 3) % 4;
        vd area = (x[n] - x[k]) * (y[m] - y[k]) - (y[n] - y[k]) * (x[m] - x[k]);
        low |= ~(area >= c->guard_start * get(corner0 + k * W)); /* also marks numbers that are not finite */
    }
    int lanes = (int)MIN(W, c->quads - W * b), guarded = any(low);
    if (guarded)
        for (int l = 0; l < lanes; l++)
            if (low[l]) guard_element(c, b, l, x, y, fx, fy, stiff, p);
    if (c->threads > 1) {
        double *f = c->force + 12 * W * b;
        FOUR(k) {
            put(f + k * W, fx[k]);
            put(f + (k + 4) * W, fy[k]);
            LANES f[(k + 8) * W + l] = stiff[l];
        }
        return;
    }
    const int32_t *n = c->corner + 4 * W * b;
    for (int l = 0; l < lanes; l++) /* the same order as in the program for several threads */
        FOUR(k) {
            int32_t i = n[k * W + l];
            c->fx[i] -= fx[k][l];
            c->fy[i] -= fy[k][l];
            if (guarded) c->stiffness[i] += stiff[l];
        }
}

/* Bring the stress of the marked points back to the yield curve. The share that is kept is returned. */
static vd plastic_step(const Cell *c, int64_t b, int q, vl yields, vd mises2) {
    const int64_t at = (4 * b + q) * W;
    const double g3 = 3 * c->shear;
    vd p = get(c->plastic + at), base = get(c->base + at), slope = get(c->slope + at);
    vd mises = root(pick(yields, mises2, mises2 * 0 + 1));
    vd dp = (mises - (base + slope * p)) / (g3 + slope);
    vl far = yields & (p + dp > get(c->until + at)); /* these enter the next row of the table */
    if (any(far)) LANES if (far[l]) {
            const double *strain = c->table_strain, *stress = c->table_stress;
            int64_t last = c->rows - 1, k = 0;
            while (k < last && !(p[l] < strain[k + 1] && mises[l] - g3 * (strain[k + 1] - p[l]) <= stress[k + 1])) k++;
            double rise = k < last ? (stress[k + 1] - stress[k]) / (strain[k + 1] - strain[k]) : 0;
            c->slope[at + l] = slope[l] = rise;
            c->base[at + l] = base[l] = stress[k] - rise * strain[k];
            c->until[at + l] = k < last ? strain[k + 1] : INFINITY;
            dp[l] = (mises[l] - (base[l] + rise * p[l])) / (g3 + rise);
        }
    dp = pick(yields, dp, dp * 0);
    p += dp;
    put(c->plastic + at, p);
    put(c->yield + at, pick(yields, base + slope * p, get(c->yield + at)));
    return 1 - g3 * dp / mises;
}

static void plastic_elements(Cell *c, int64_t b0, int64_t b1, Part *p) {
    const double g2 = 2 * c->shear, share = c->average, lam = c->lam, third = 1.0 / 3;
    for (int64_t b = b0; b < b1; b++) {
        vd xo[4], yo[4], x[4], y[4], mx[4], my[4], ux[4], uy[4], real = (vd){0} + 1;
        corners(c, b, c->xo, c->yo, c->old_x, c->old_y, xo, yo);
        corners(c, b, c->x, c->y, c->new_x, c->new_y, x, y);
        LANES if (W * b + l >= c->quads) real[l] = 0;
        FOUR(k) {
            mx[k] = (xo[k] + x[k]) * 0.5, my[k] = (yo[k] + y[k]) * 0.5;
            ux[k] = x[k] - xo[k], uy[k] = y[k] - yo[k];
        }
        vd mxs[2], mxt[2], mys[2], myt[2], uxs[2], uxt[2], uys[2], uyt[2];
        slopes(mx, mxs, mxt), slopes(my, mys, myt), slopes(ux, uxs, uxt), slopes(uy, uys, uyt);
        vd jac[4], lxx[4], lxy[4], lyx[4], lyy[4], inverse[4], area = (vd){0}, swelling = (vd){0};
        FOUR(q) jac[q] = mxs[UP[q]] * myt[RIGHT[q]] - mys[UP[q]] * mxt[RIGHT[q]];
        invert(jac, inverse);
        FOUR(q) {
            vd a11 = mxs[UP[q]], a12 = mys[UP[q]], a21 = mxt[RIGHT[q]], a22 = myt[RIGHT[q]];
            vd s1 = uxs[UP[q]], t1 = uxt[RIGHT[q]], s2 = uys[UP[q]], t2 = uyt[RIGHT[q]], j = jac[q], r = inverse[q];
            lxx[q] = (s1 * a22 - t1 * a12) * r, lxy[q] = (t1 * a11 - s1 * a21) * r;
            lyx[q] = (s2 * a22 - t2 * a12) * r, lyy[q] = (t2 * a11 - s2 * a21) * r;
            area += j;
            swelling += (lxx[q] + lyy[q]) * j;
        }
        vd dx1 = x[2] - x[0], dy1 = y[2] - y[0], dx2 = x[3] - x[1], dy2 = y[3] - y[1];
        vd twice = dx1 * dy2 - dy1 * dx2, both = 1 / (area * twice); /* twice the area at the end */
        swelling *= both * twice;
        vd viscous = c->viscosity * root(area) * swelling / c->dt;
        vd fxs[2] = {0}, fxt[2] = {0}, fys[2] = {0}, fyt[2] = {0}, work = (vd){0}, push_all = (vd){0}, ox = (vd){0}, oy = (vd){0};
        FOUR(q) {
            double *state = c->stress + (16 * b + 4 * q) * W;
            vd j = jac[q], swap = share * (swelling - (lxx[q] + lyy[q])) * third;
            vd exx = lxx[q] + swap, eyy = lyy[q] + swap, ezz = swap, exy = 0.5 * (lxy[q] + lyx[q]);
            vd s0 = get(state), s1 = get(state + W), s2 = get(state + 2 * W), s3 = get(state + 3 * W);
            /* turn the old stress with the material */
            vd turn = 0.25 * (lxy[q] - lyx[q]), tt = turn * turn, r = 1 - tt + tt * tt;
            if (any(tt > 1e-6)) r = 1 / (1 + tt); /* for small steps, the short sum above is as exact */
            vd co = (1 - tt) * r, si = 2 * turn * r;
            vd mixed = si * si * (s1 - s0) + 2 * co * si * s3;
            vd oxy = (co * co - si * si) * s3 + co * si * (s1 - s0);
            /* elastic step, then return to the yield curve */
            vd pressure = lam * (exx + eyy + ezz);
            vd sxx = s0 + mixed + pressure + g2 * exx, syy = s1 - mixed + pressure + g2 * eyy;
            vd szz = s2 + pressure + g2 * ezz, sxy = oxy + g2 * exy;
            vd mean = (sxx + syy + szz) * third, a = sxx - mean, h = syy - mean, d = szz - mean;
            if (c->rows > 0) {
                vd mises2 = 1.5 * (a * a + h * h + d * d + 2 * sxy * sxy), limit = get(c->yield + (4 * b + q) * W);
                vl yields = mises2 > limit * limit;
                if (any(yields)) {
                    vd keep = pick(yields, plastic_step(c, b, (int)q, yields, mises2), (vd){0} + 1);
                    a *= keep, h *= keep, d *= keep, sxy *= keep;
                }
            }
            vd n0 = a + mean, n1 = h + mean, n2 = d + mean;
            put(state, n0), put(state + W, n1), put(state + 2 * W, n2), put(state + 3 * W, sxy);
            work += 0.5 * j * ((n0 + s0) * exx + (n1 + s1) * eyy + (n2 + s2) * ezz + 2 * (sxy + s3) * exy);
            /* forces in the shape at the end of the step */
            vd hxx = 1 + 0.5 * lxx[q], hyy = 1 + 0.5 * lyy[q], hxy = 0.5 * lxy[q], hyx = 0.5 * lyx[q];
            vd now = j * (hxx * hyy - hxy * hyx), push = mean + viscous, own = push * (1 - share);
            vd p11 = a + own, p22 = h + own;
            vd x1 = hyy * p11 - hxy * sxy, x2 = hxx * sxy - hyx * p11, y1 = hyy * sxy - hxy * p22, y2 = hxx * p22 - hyx * sxy;
            vd a11 = mxs[UP[q]], a12 = mys[UP[q]], a21 = mxt[RIGHT[q]], a22 = myt[RIGHT[q]];
            fxs[UP[q]] += a22 * x1 - a21 * x2, fxt[RIGHT[q]] += a11 * x2 - a12 * x1;
            fys[UP[q]] += a22 * y1 - a21 * y2, fyt[RIGHT[q]] += a11 * y2 - a12 * y1;
            push_all += push * now;
            ox -= (a + push) * now, oy -= (h + push) * now;
        }
        vd fx[4], fy[4], even = share * push_all * (both * area);
        spread(fxs, fxt, fx), spread(fys, fyt, fy);
        fx[0] -= even * dy2, fx[1] += even * dy1, fx[2] += even * dy2, fx[3] -= even * dy1;
        fy[0] += even * dx2, fy[1] -= even * dx1, fy[2] -= even * dx2, fy[3] += even * dx1;
        double *resistance = c->resistance + W * b;
        p->stored += real * work;
        p->viscous += real * 0.5 * (get(resistance) + viscous) * swelling * area;
        p->out_x += real * ox, p->out_y += real * oy;
        put(resistance, viscous);
        finish(c, b, x, y, fx, fy, p);
    }
}

/* The cheap element of many commercial programs, with a single point in its middle. Only replicas of published tests use
it, because it bends too easily when a wall is only two or three elements thick. It has no version in Warp.

The point does not feel when the element bends like an hourglass. A weak spring against this shape prevents wild
patterns (D. P. Flanagan and T. Belytschko, 1981).

Some published tests also give the solid a resistance against fast stretching: an extra stress of `thick` times the
elastic stress that belongs to the present speed of the strain. Taken literally, this would need time steps that are
hundreds of times smaller. Here the extra stress follows the speed with a short delay `relax`, which changes nothing in
a slow test. The unused places of the other three points hold this extra stress and the force of the spring. */
static void one_point_elements(Cell *c, int64_t b0, int64_t b1, Part *p) {
    const double g2 = 2 * c->shear, lam = c->lam, third = 1.0 / 3, half = c->relax > 0 ? 0.5 * c->dt / c->relax : 0;
    const double keep_old = (1 - half) / (1 + half), gain = c->relax > 0 ? c->thick / c->relax / (1 + half) : 0;
    for (int64_t b = b0; b < b1; b++) {
        vd xo[4], yo[4], x[4], y[4], mx[4], my[4], ux[4], uy[4], real = (vd){0} + 1;
        corners(c, b, c->xo, c->yo, c->old_x, c->old_y, xo, yo);
        corners(c, b, c->x, c->y, c->new_x, c->new_y, x, y);
        LANES if (W * b + l >= c->quads) real[l] = 0;
        FOUR(k) {
            mx[k] = (xo[k] + x[k]) * 0.5, my[k] = (yo[k] + y[k]) * 0.5;
            ux[k] = x[k] - xo[k], uy[k] = y[k] - yo[k];
        }
        /* slopes of the corner functions times the area: at half of the step and at its end */
        vd sx[4] = {0.5 * (my[1] - my[3]), 0.5 * (my[2] - my[0]), 0.5 * (my[3] - my[1]), 0.5 * (my[0] - my[2])};
        vd sy[4] = {0.5 * (mx[3] - mx[1]), 0.5 * (mx[0] - mx[2]), 0.5 * (mx[1] - mx[3]), 0.5 * (mx[2] - mx[0])};
        vd ex[4] = {0.5 * (y[1] - y[3]), 0.5 * (y[2] - y[0]), 0.5 * (y[3] - y[1]), 0.5 * (y[0] - y[2])};
        vd ey[4] = {0.5 * (x[3] - x[1]), 0.5 * (x[0] - x[2]), 0.5 * (x[1] - x[3]), 0.5 * (x[2] - x[0])};
        vd area = (vd){0}, now = (vd){0}, lxx = (vd){0}, lxy = (vd){0}, lyx = (vd){0}, lyy = (vd){0}, hx = (vd){0}, hy = (vd){0};
        FOUR(k) {
            area += 0.5 * (sx[k] * mx[k] + sy[k] * my[k]), now += 0.5 * (ex[k] * x[k] + ey[k] * y[k]);
            lxx += sx[k] * ux[k], lxy += sy[k] * ux[k], lyx += sx[k] * uy[k], lyy += sy[k] * uy[k];
            hx += (k % 2 ? -1 : 1) * mx[k], hy += (k % 2 ? -1 : 1) * my[k];
        }
        const vd inv = 1 / area;
        lxx *= inv, lxy *= inv, lyx *= inv, lyy *= inv;
        const vd swelling = lxx + lyy, viscous = c->viscosity * root(area) * swelling / c->dt;
        const vd exx = lxx, eyy = lyy, exy = 0.5 * (lxy + lyx), turn = 0.25 * (lxy - lyx), r = 1 / (1 + turn * turn);
        const vd co = (1 - turn * turn) * r, si = 2 * turn * r;
        double *state = c->stress + 16 * W * b, *slow = state + 4 * W, *spring = state + 8 * W;
        vd s[4], v[4], o[4], w[4], mixed, pressure = lam * (exx + eyy);
        FOUR(k) s[k] = get(state + k * W), v[k] = get(slow + k * W);
        mixed = si * si * (s[1] - s[0]) + 2 * co * si * s[3];
        o[0] = s[0] + mixed + pressure + g2 * exx, o[1] = s[1] - mixed + pressure + g2 * eyy, o[2] = s[2] + pressure;
        o[3] = (co * co - si * si) * s[3] + co * si * (s[1] - s[0]) + g2 * exy;
        mixed = si * si * (v[1] - v[0]) + 2 * co * si * v[3];
        w[0] = keep_old * (v[0] + mixed) + gain * (pressure + g2 * exx), w[1] = keep_old * (v[1] - mixed) + gain * (pressure + g2 * eyy);
        w[2] = keep_old * v[2] + gain * pressure;
        w[3] = keep_old * ((co * co - si * si) * v[3] + co * si * (v[1] - v[0])) + gain * g2 * exy;
        const vd mean = (o[0] + o[1] + o[2]) * third;
        if (c->rows > 0) {
            const vd a = o[0] - mean, h = o[1] - mean, d = o[2] - mean, limit = get(c->yield + 4 * W * b);
            const vd mises2 = 1.5 * (a * a + h * h + d * d + 2 * o[3] * o[3]);
            const vl yields = mises2 > limit * limit;
            if (any(yields)) {
                const vd keep = pick(yields, plastic_step(c, b, 0, yields, mises2), (vd){0} + 1);
                o[0] = a * keep + mean, o[1] = h * keep + mean, o[2] = d * keep + mean, o[3] *= keep;
            }
        }
        FOUR(k) put(state + k * W, o[k]), put(slow + k * W, w[k]);
        p->stored += real * 0.5 * area * ((o[0] + s[0]) * exx + (o[1] + s[1]) * eyy + 2 * (o[3] + s[3]) * exy);
        p->viscous += real * 0.5 * area * ((w[0] + v[0]) * exx + (w[1] + v[1]) * eyy + 2 * (w[3] + v[3]) * exy);
        /* the spring against the hourglass shape */
        vd g[4], qx = (vd){0}, qy = (vd){0}, sum = (vd){0};
        FOUR(k) {
            g[k] = (k % 2 ? -1 : 1) - (hx * sx[k] + hy * sy[k]) * inv;
            qx += g[k] * ux[k], qy += g[k] * uy[k], sum += sx[k] * sx[k] + sy[k] * sy[k];
        }
        const vd stiff = c->hourglass * c->shear * sum * inv, fxo = get(spring), fyo = get(spring + W);
        const vd fxn = fxo + stiff * qx, fyn = fyo + stiff * qy;
        put(spring, fxn), put(spring + W, fyn);
        p->stored += real * 0.5 * ((fxo + fxn) * qx + (fyo + fyn) * qy);
        const vd txx = o[0] + w[0] + viscous, tyy = o[1] + w[1] + viscous, txy = o[3] + w[3];
        vd fx[4], fy[4], ox = -txx * now, oy = -tyy * now;
        FOUR(k) {
            fx[k] = ex[k] * txx + ey[k] * txy + g[k] * fxn, fy[k] = ex[k] * txy + ey[k] * tyy + g[k] * fyn;
            ox -= g[k] * fxn * x[k], oy -= g[k] * fyn * y[k];
        }
        double *resistance = c->resistance + W * b;
        p->viscous += real * 0.5 * (get(resistance) + viscous) * swelling * area;
        p->out_x += real * ox, p->out_y += real * oy;
        put(resistance, viscous);
        finish(c, b, x, y, fx, fy, p);
    }
}

static inline vd volume_energy(vd j, vd logs, double c1, double bulk, double log_term) {
    return -2 * c1 * logs + 0.5 * bulk * (j - 1) * (j - 1) + 0.5 * log_term * logs * logs;
}

/* Rubber. The slopes in the starting shape never change, so they are stored: four numbers and the area per point. */
static void rubber_elements(Cell *c, int64_t b0, int64_t b1, Part *p) {
    const double share = c->average, c1 = c->c1, c2 = c->c2, bulk = c->bulk, lt = c->log_term;
    const int show = c->show != 0, logs = show || lt != 0; /* logarithms are slow */
    for (int64_t b = b0; b < b1; b++) {
        vd xo[4], yo[4], x[4], y[4], real = (vd){0} + 1;
        corners(c, b, c->xo, c->yo, c->old_x, c->old_y, xo, yo);
        corners(c, b, c->x, c->y, c->new_x, c->new_y, x, y);
        LANES if (W * b + l >= c->quads) real[l] = 0;
        vd dx1 = x[2] - x[0], dy1 = y[2] - y[0], dx2 = x[3] - x[1], dy2 = y[3] - y[1];
        vd area = 0.5 * (dx1 * dy2 - dy1 * dx2);
        vd before = 0.5 * ((xo[2] - xo[0]) * (yo[3] - yo[1]) - (yo[2] - yo[0]) * (xo[3] - xo[1]));
        vd swelling = 2 * (area - before) / (area + before), positive = pick(area < 0, -area, area);
        vd viscous = c->viscosity * root(positive) * swelling / c->dt, area0 = get(c->area0 + W * b);
        vd average = area / area0;
        average = pick(average > 1e-6, average, average * 0 + 1e-6);
        vd log_mean = logs ? logarithm(average) : (vd){0}, inverse = 1 / average, energy = (vd){0};
        vd mean_push = share * ((lt * log_mean - 2 * c1) * inverse + bulk * (average - 1)) + viscous;
        if (show) energy = share * area0 * volume_energy(average, log_mean, c1, bulk, lt);
        vd xs[2], xt[2], ys[2], yt[2], fxs[2] = {0}, fxt[2] = {0}, fys[2] = {0}, fyt[2] = {0}, ox = (vd){0}, oy = (vd){0};
        slopes(x, xs, xt), slopes(y, ys, yt);
        FOUR(q) {
            const double *s = c->begin + (20 * b + 5 * q) * W;
            vd i11 = get(s), i12 = get(s + W), i21 = get(s + 2 * W), i22 = get(s + 3 * W), j0 = get(s + 4 * W);
            vd f11 = xs[UP[q]] * i11 + xt[RIGHT[q]] * i21, f12 = xs[UP[q]] * i12 + xt[RIGHT[q]] * i22;
            vd f21 = ys[UP[q]] * i11 + yt[RIGHT[q]] * i21, f22 = ys[UP[q]] * i12 + yt[RIGHT[q]] * i22;
            vd change = f11 * f22 - f12 * f21, stretch = f11 * f11 + f12 * f12 + f21 * f21 + f22 * f22 - 2;
            change = pick(change > 1e-6, change, change * 0 + 1e-6);
            vd log_own = logs ? logarithm(change) : (vd){0}, shape = 2 * (c1 + 2 * c2 * stretch);
            vd push = mean_push + (1 - share) * ((lt * log_own - 2 * c1) / change + bulk * (change - 1));
            vd p11 = shape * f11 + push * f22, p12 = shape * f12 - push * f21;
            vd p21 = shape * f21 - push * f12, p22 = shape * f22 + push * f11;
            fxs[UP[q]] += (i11 * p11 + i12 * p12) * j0, fxt[RIGHT[q]] += (i21 * p11 + i22 * p12) * j0;
            fys[UP[q]] += (i11 * p21 + i12 * p22) * j0, fyt[RIGHT[q]] += (i21 * p21 + i22 * p22) * j0;
            ox -= (p11 * f11 + p12 * f12) * j0, oy -= (p21 * f21 + p22 * f22) * j0;
            if (show) energy += j0 * (c1 * stretch + c2 * stretch * stretch + (1 - share) * volume_energy(change, log_own, c1, bulk, lt));
        }
        vd fx[4], fy[4];
        spread(fxs, fxt, fx), spread(fys, fyt, fy);
        double *resistance = c->resistance + W * b;
        p->stored += real * energy;
        p->viscous += real * 0.5 * (get(resistance) + viscous) * (area - before);
        p->out_x += real * ox, p->out_y += real * oy;
        put(resistance, viscous);
        finish(c, b, x, y, fx, fy, p);
    }
}

static void elements(Cell *c) {
    const int64_t blocks = (c->quads + W - 1) / W, chunks = (blocks + CHUNK - 1) / CHUNK;
    Part parts[chunks];
#pragma omp parallel for num_threads(c->threads) if (c->threads > 1) schedule(static)
    FOR(i, chunks) {
        parts[i] = (Part){0};
        if (c->rubber)
            rubber_elements(c, i * CHUNK, MIN(blocks, (i + 1) * CHUNK), &parts[i]);
        else if (c->reduced)
            one_point_elements(c, i * CHUNK, MIN(blocks, (i + 1) * CHUNK), &parts[i]);
        else
            plastic_elements(c, i * CHUNK, MIN(blocks, (i + 1) * CHUNK), &parts[i]);
    }
    FOR(i, chunks) {
        Part *p = &parts[i];
        c->out_x += total(p->out_x) / c->new_x + p->guard_x;
        c->out_y += total(p->out_y) / c->new_y + p->guard_y;
        c->stored += total(p->stored);
        c->viscous += total(p->viscous);
        c->guarded += p->guarded;
        c->broken |= p->broken;
    }
    if (c->threads > 1) {
#pragma omp parallel for num_threads(c->threads) schedule(static)
        FOR(i, c->nodes) {
            double fx = 0, fy = 0, k = 0;
            for (int32_t j = c->first[i]; j < c->first[i + 1]; j++) {
                const double *f = c->force + c->slot[j];
                fx -= f[0], fy -= f[4 * W], k += f[8 * W];
            }
            c->fx[i] = fx, c->fy[i] = fy, c->stiffness[i] = k;
        }
    }
}

/* Length that limits the time step. Returns the shortest one. */
double cell_measure(Cell *c) {
    const int64_t blocks = (c->quads + W - 1) / W;
    const double even = 2 * (A * A + B * B), mixed = 2 * (A - B) * (A - B);
    double shortest = INFINITY;
#pragma omp parallel for num_threads(c->threads) if (c->threads > 1) reduction(min : shortest)
    FOR(b, blocks) {
        vd x[4], y[4], xs[2], xt[2], ys[2], yt[2], area = (vd){0}, sum = (vd){0};
        corners(c, b, c->x, c->y, c->new_x, c->new_y, x, y);
        slopes(x, xs, xt), slopes(y, ys, yt);
        FOUR(q) {
            vd a11 = xs[UP[q]], a12 = ys[UP[q]], a21 = xt[RIGHT[q]], a22 = yt[RIGHT[q]], j = a11 * a22 - a12 * a21;
            j = pick(j > 1e-30, j, j * 0 + 1e-30);
            double sign = UP[q] == RIGHT[q] ? mixed : -mixed;
            sum += (even * (a11 * a11 + a12 * a12 + a21 * a21 + a22 * a22) - sign * (a22 * a12 + a11 * a21)) / j;
            area += j;
        }
        vd length = root(area / sum);
        put(c->length + W * b, length);
        LANES if (W * b + l < c->quads) shortest = MIN(shortest, length[l]);
    }
    return shortest;
}

/* Elements that are shorter than the limit get more mass. Returns the added mass. */
double cell_weigh(Cell *c, double limit) {
    double added = 0;
    FOR(i, c->nodes) c->mass[i] = 0;
    FOR(e, c->quads) {
        const int32_t *n = c->corner + 4 * W * (e / W) + e % W;
        double ratio = limit / MAX(c->length[e], 1e-3 * limit), mass = c->area0[e] * MAX(1, ratio * ratio);
        added += mass - c->area0[e];
        FOUR(k) c->mass[n[k * W]] += mass;
    }
    FOR(i, c->nodes) c->mass[i] *= 0.25;
    return added;
}

/* ---- contact -------------------------------------------------------------------------------------------------- */

/* What one node on a free edge hands over to itself and to the segments that it touches */
typedef struct {
    int32_t count, pulls, a[4], b[4], to[4];
    double fx[4], fy[4], stiff[4], at[4], pull_x[4], pull_y[4], plate_x, plate_y, plate_stiff;
} Push;

typedef struct {
    double out_x, out_y, contact, rubbed, top, bottom, gap;
} Touched;

static void push_away(double gap, double distance, double k, double *out) {
    out[0] = out[1] = out[2] = 0;
    if (gap >= distance) return;
    double g = MAX(gap, FLOOR * distance);
    double force = k * (distance - g) * distance / g, stiffness = k * distance * distance / (g * g);
    double energy = k * distance * (distance * log(distance / g) - (distance - g));
    if (gap < g) {
        double more = g - gap;
        energy += force * more + 0.5 * stiffness * more * more;
        force += stiffness * more;
    }
    out[0] = force, out[1] = stiffness, out[2] = energy;
}

static double rub(double slip, double most, double kt, double *lost) {
    double drag = kt * slip, size = fabs(drag);
    *lost = 0;
    if (size <= most) return drag;
    *lost = most * (size - most) / kt;
    return drag > 0 ? most : -most;
}

static inline void segment_vector(const Cell *c, int32_t s, double *side) {
    const double *h = c->segment_shift + 4 * s;
    const int32_t a = c->segment[2 * s], b = c->segment[2 * s + 1];
    side[0] = c->x[b] - c->x[a] + (h[2] - h[0]) * c->new_x;
    side[1] = c->y[b] - c->y[a] + (h[3] - h[1]) * c->new_y;
}

static inline void add_outward(const double *side, double *out) {
    double length = sqrt(side[0] * side[0] + side[1] * side[1]);
    if (length > 0) out[0] += side[1] / length, out[1] -= side[0] / length;
}

/* A node and the next segment but one on the same edge. They only touch in a tight fold. The edge between them can be
squeezed until it is shorter than the distance at which surfaces begin to push. Then the push must begin at the length
of this edge, or it would jump on and off while the fold opens and closes, and would create energy. Returns this length,
and 1 or 2 for the end of the segment at which the edge lies. */
static int neighbour(const Cell *c, int32_t i, int32_t t, double px, double py, const double *side, double *length) {
    const int32_t before = c->beside[2 * t], after = c->beside[2 * t + 1];
    double edge[2];
    if (before >= 0 && c->segment[2 * before] == i) {
        segment_vector(c, before, edge);
        if (fabs(edge[0] + px) + fabs(edge[1] + py) < 1e-6 * c->distance) return *length = sqrt(px * px + py * py), 1;
    }
    if (after >= 0 && c->segment[2 * after + 1] == i) {
        const double qx = px - side[0], qy = py - side[1];
        segment_vector(c, after, edge);
        if (fabs(edge[0] - qx) + fabs(edge[1] - qy) < 1e-6 * c->distance) return *length = sqrt(qx * qx + qy * qy), 2;
    }
    return 0;
}

static void touch(Cell *c, int64_t k, Push *push, Touched *s) {
    const int32_t i = c->edge_node[k], *near = c->near + NEAR * k;
    const double d0 = c->distance, kt = 0.5 * c->k, x = c->x[i], y = c->y[i], *shift = c->near_shift + 2 * NEAR * k;
    int found = 0, ids[4], ends[4];
    double gaps[4], ats[4], nx[4], ny[4], far[4];
    int32_t *partner = c->partner + 4 * k;
    push->count = push->pulls = 0;
    push->plate_x = push->plate_y = push->plate_stiff = 0;
    if (c->count[k] == 0) FOUR(m) partner[m] = -1; /* nothing is near, so friction forgets its partners */
    if (c->count[k] == 0 && !c->plates) return;
    for (int j = 0; j < c->count[k]; j++) {
        const int32_t t = near[j];
        const double *h = c->segment_shift + 4 * t;
        const int32_t a = c->segment[2 * t];
        double side[2], direction[2] = {0, 0};
        segment_vector(c, t, side);
        double px = x - (c->x[a] + (h[0] + shift[2 * j]) * c->new_x), py = y - (c->y[a] + (h[1] + shift[2 * j + 1]) * c->new_y);
        double u = (px * side[0] + py * side[1]) / (side[0] * side[0] + side[1] * side[1]);
        const int32_t before = c->beside[2 * t], after = c->beside[2 * t + 1];
        if (u <= 0 && before >= 0) continue;
        u = MIN(MAX(u, 0), 1);
        double rx = px - side[0] * u, ry = py - side[1] * u, g = sqrt(rx * rx + ry * ry);
        if (g >= d0 || found >= 4) continue;
        double reach = d0, edge;
        int end = neighbour(c, i, t, px, py, side, &edge);
        if (end && edge < d0)
            reach = edge;
        else
            end = 0;
        if (g >= reach) continue;
        add_outward(side, direction);
        if (u >= 1 && after >= 0) {
            double next[2];
            segment_vector(c, after, next);
            if (rx * next[0] + ry * next[1] > 0) continue;
            add_outward(next, direction);
        }
        if (rx * direction[0] + ry * direction[1] <= 0) continue;
        ids[found] = j, gaps[found] = g, ats[found] = u, nx[found] = rx / g, ny[found] = ry / g;
        far[found] = reach, ends[found] = end;
        found++;
    }
    int32_t new_partner[4] = {-1, -1, -1, -1};
    double *slip = c->slip + 4 * k, new_slip[4] = {0, 0, 0, 0};
    const double grow_x = c->new_x - c->old_x, grow_y = c->new_y - c->old_y;
    for (int m = 0; m < found; m++) {
        const int32_t t = near[ids[m]], previous = c->beside[2 * t], following = c->beside[2 * t + 1];
        const double *move = shift + 2 * ids[m], *w = c->segment_shift + 4 * t, gap = gaps[m], at = ats[m];
        double weight = 1, press[3], lost;
        for (int q = 0; q < found; q++)
            if (q != m && (gaps[q] < gap || (gaps[q] == gap && q < m))) {
                int32_t other = near[ids[q]];
                if (other == previous || other == following) {
                    double turned = 2 * (1 - nx[m] * nx[q] - ny[m] * ny[q]);
                    weight = MIN(weight, MIN(MAX(turned, 0), 1));
                }
            }
        if (weight <= 0) continue;
        push_away(gap, far[m], c->k, press);
        press[0] *= weight, press[1] *= weight, press[2] *= weight;
        const int32_t ia = c->segment[2 * t], ib = c->segment[2 * t + 1];
        if (ends[m]) { /* the energy also depends on the length of the edge between both, which gives a small pull */
            const int32_t n = ends[m] == 1 ? ia : ib;
            const double *h = w + 2 * (ends[m] - 1);
            const double ex = c->x[n] + (h[0] + move[0]) * c->new_x - x, ey = c->y[n] + (h[1] + move[1]) * c->new_y - y;
            const double pull = (2 * press[2] + press[0] * gap) / (far[m] * far[m]);
            push->pull_x[push->pulls] = pull * ex, push->pull_y[push->pulls] = pull * ey;
            push->to[push->pulls++] = n;
            s->out_x -= pull * ex * ex / c->new_x, s->out_y -= pull * ey * ey / c->new_y;
        }
        double ax = c->x[ia] - c->xo[ia] + (w[0] + move[0]) * grow_x, ay = c->y[ia] - c->yo[ia] + (w[1] + move[1]) * grow_y;
        double bx = c->x[ib] - c->xo[ib] + (w[2] + move[0]) * grow_x, by = c->y[ib] - c->yo[ib] + (w[3] + move[1]) * grow_y;
        double tx = -ny[m], ty = nx[m];
        double moved = (x - c->xo[i] - ax * (1 - at) - bx * at) * tx + (y - c->yo[i] - ay * (1 - at) - by * at) * ty;
        for (int q = 0; q < 4; q++) {
            int32_t earlier = partner[q];
            if (earlier == t || (earlier >= 0 && (earlier == previous || earlier == following))) {
                moved += slip[q];
                partner[q] = -1;
                break;
            }
        }
        double drag = rub(moved, c->friction * press[0], kt, &lost);
        new_partner[m] = t;
        new_slip[m] = drag / kt;
        double fx = nx[m] * press[0] - tx * drag, fy = ny[m] * press[0] - ty * drag;
        int n = push->count++;
        push->a[n] = ia, push->b[n] = ib, push->at[n] = at;
        push->fx[n] = fx, push->fy[n] = fy, push->stiff[n] = press[1] + kt * weight;
        s->out_x += fx * nx[m] * gap / c->new_x, s->out_y += fy * ny[m] * gap / c->new_y;
        s->contact += press[2] + 0.5 * drag * drag / kt;
        s->rubbed += lost;
        s->gap = MIN(s->gap, gap / d0);
    }
    for (int m = 0; m < 4; m++) partner[m] = new_partner[m], slip[m] = new_slip[m];
    if (!c->plates || c->free_y[i] <= 0) return;
    double room = MIN(y, c->new_y - y), stretch = 0;
    if (room < d0) {
        double press[3], lost;
        push_away(room, d0, c->k, press);
        double scrape = rub(c->plate_slip[k] + x - c->xo[i], c->plate_friction * press[0], kt, &lost);
        stretch = scrape / kt;
        push->plate_stiff = press[1] + kt;
        push->plate_x = -scrape;
        s->out_y += press[0] * room / c->new_y;
        if (y < 0.5 * c->new_y)
            push->plate_y = press[0], s->bottom += press[0];
        else
            push->plate_y = -press[0], s->top += press[0];
        s->contact += press[2] + 0.5 * scrape * scrape / kt;
        s->rubbed += lost;
        s->gap = MIN(s->gap, room / d0);
    }
    c->plate_slip[k] = stretch;
}

static void contact(Cell *c) {
    const int64_t chunks = (c->edges + EDGES - 1) / EDGES;
    Touched sums[chunks];
#pragma omp parallel for num_threads(c->threads) if (c->threads > 1) schedule(dynamic) ordered
    FOR(i, chunks) {
        const int64_t k0 = i * EDGES, k1 = MIN(c->edges, k0 + EDGES);
        Push push[EDGES];
        sums[i] = (Touched){.gap = INFINITY};
        for (int64_t k = k0; k < k1; k++) touch(c, k, &push[k - k0], &sums[i]);
#pragma omp ordered
        for (int64_t k = k0; k < k1; k++) {
            const Push *p = &push[k - k0];
            const int32_t n = c->edge_node[k];
            for (int m = 0; m < p->count; m++) {
                const double fx = p->fx[m], fy = p->fy[m], stiff = p->stiff[m], at = p->at[m];
                c->fx[n] += fx, c->fy[n] += fy, c->stiffness[n] += stiff;
                c->fx[p->a[m]] -= fx * (1 - at), c->fy[p->a[m]] -= fy * (1 - at), c->stiffness[p->a[m]] += stiff * (1 - at);
                c->fx[p->b[m]] -= fx * at, c->fy[p->b[m]] -= fy * at, c->stiffness[p->b[m]] += stiff * at;
            }
            for (int m = 0; m < p->pulls; m++) {
                c->fx[n] += p->pull_x[m], c->fy[n] += p->pull_y[m];
                c->fx[p->to[m]] -= p->pull_x[m], c->fy[p->to[m]] -= p->pull_y[m];
            }
            c->fx[n] += p->plate_x, c->fy[n] += p->plate_y, c->stiffness[n] += p->plate_stiff;
        }
    }
    FOR(i, chunks) {
        c->out_x += sums[i].out_x, c->out_y += sums[i].out_y, c->contact += sums[i].contact, c->rubbed += sums[i].rubbed;
        c->top += sums[i].top, c->bottom += sums[i].bottom, c->gap = MIN(c->gap, sums[i].gap);
    }
}

/* ---- motion --------------------------------------------------------------------------------------------------- */

double cell_loading(const Cell *c, double t) {
    if (c->leg_time > 0) {
        const double u = MIN(MAX((t - c->leg_start) / c->leg_time, 0), 1);
        return c->leg_from + (c->leg_to - c->leg_from) * (u * u * u * (10 - 15 * u + 6 * u * u));
    }
    if (t < c->slow_end) {
        double s = MIN(t / c->slow_ramp, 1), begun = c->slow_ramp * s * s * s * (1 - 0.5 * s);
        return c->slow_speed * (begun + MAX(t - c->slow_ramp, 0));
    }
    double later = t - c->slow_end, rest = c->duration - c->slow_end;
    double even = c->slow_strain + c->slow_speed * MIN(later, rest), whole = c->slow_strain + c->slow_speed * rest;
    double s = MIN(MAX(later / rest, 0), 1);
    return even + (c->strain_max - whole) * (s * s * s * (10 - 15 * s + 6 * s * s));
}

static void advance(Cell *c) {
    const double dt = c->dt;
    c->work += 0.5 * (c->last_out + c->out_y) * c->drop;
    c->last_out = c->out_y;
    c->mean_out_x += c->out_x, c->mean_out_y += c->out_y;
    c->mean_strain += 1 - c->new_y / c->start_y;
    c->mean_width += c->new_x;
    c->mean_top += c->top, c->mean_bottom += c->bottom;
    c->steps += 1;
    c->time += dt;
    double height = c->start_y * (1 - cell_loading(c, c->time)), width = c->new_x;
    if (c->side_free) {
        double a = 0.5 * c->side_damping * dt;
        double speed = ((1 - a) * c->side_speed + dt * c->out_x / c->side_mass) / (1 + a);
        c->side_speed = speed;
        c->side_lost += c->side_damping * c->side_mass * speed * speed * dt;
        width += dt * speed;
    }
    c->drop = c->new_y - height;
    c->old_x = c->new_x, c->old_y = c->new_y;
    c->new_x = width, c->new_y = height;
    c->out_x = c->out_y = c->top = c->bottom = c->guarded = c->contact = c->motion = 0;
    if (c->rubber) c->stored = 0;
}

static void move_nodes(Cell *c) {
    const double dt = c->dt, damping = c->damping, a = 0.5 * damping * dt, rx = c->new_x / c->old_x, ry = c->new_y / c->old_y;
    const int64_t chunks = (c->nodes + NODES - 1) / NODES;
    double motions[chunks], losses[chunks];
    if (c->plates) FOR(i, c->nodes) {
            if (c->side[i] == 1) c->top += c->fy[i];
            if (c->side[i] == -1) c->bottom -= c->fy[i];
        }
#pragma omp parallel for num_threads(c->threads) if (c->threads > 1) schedule(static)
    FOR(chunk, chunks) {
        double *restrict x = c->x, *restrict y = c->y, *restrict xo = c->xo, *restrict yo = c->yo;
        double *restrict vx = c->vx, *restrict vy = c->vy, *restrict inertia = c->inertia;
        double *restrict fx = c->fx, *restrict fy = c->fy, *restrict stiffness = c->stiffness;
        const double *restrict mass = c->mass, *restrict free_x = c->free_x, *restrict free_y = c->free_y;
        double motion = 0, lost = 0;
        const int64_t i1 = MIN(c->nodes, (chunk + 1) * NODES);
#pragma omp simd reduction(+ : motion, lost)
        for (int64_t i = chunk * NODES; i < i1; i++) {
            const double before = inertia[i], stiff = 4 * dt * dt * stiffness[i], least = 0.98 * before;
            const double needed = MAX(mass[i], stiff), now = MAX(needed, least), inverse = 1 / now;
            const double keep = before < now ? before * inverse : 1;
            const double bx = vx[i] * keep, by = vy[i] * keep;
            const double sx = (bx * (1 - a) + fx[i] * (dt * inverse)) / (1 + a) * free_x[i];
            const double sy = (by * (1 - a) + fy[i] * (dt * inverse)) / (1 + a) * free_y[i];
            const double mx = 0.5 * (bx + sx), my = 0.5 * (by + sy);
            lost += 0.5 * (before * (vx[i] * vx[i] + vy[i] * vy[i]) - now * (bx * bx + by * by) +
                           dt * (fx[i] * (vx[i] - bx) + fy[i] * (vy[i] - by))) +
                    damping * now * (mx * mx + my * my) * dt;
            motion += 0.5 * now * (sx * sx + sy * sy);
            inertia[i] = now;
            vx[i] = sx, vy[i] = sy;
            xo[i] = x[i], yo[i] = y[i];
            x[i] = x[i] * rx + sx * (1 + rx) * (0.5 * dt);
            y[i] = y[i] * ry + sy * (1 + ry) * (0.5 * dt);
            fx[i] = fy[i] = stiffness[i] = 0;
        }
        motions[chunk] = motion, losses[chunk] = lost;
    }
    FOR(chunk, chunks) c->motion += motions[chunk], c->damped += losses[chunk];
}

/* Go on by a number of time steps, or until an element has turned inside out */
void cell_steps(Cell *c, int64_t count) {
    FOR(i, count) {
        if (c->broken) c->dt = 0;
        if (c->dt <= 0) return;
        c->show = i == count - 1;
        advance(c);
        move_nodes(c);
        elements(c);
        if (c->edges) contact(c);
    }
}
