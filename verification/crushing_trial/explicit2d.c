/* explicit2d.c - trial version of "Engine B" from the MetaReferee build brief.
 *
 * Two-dimensional plane-strain crushing of a cell that repeats sideways.
 * Four-node quads, plasticity with a hardening table, self-contact and friction.
 * It follows the motion in tiny time steps ("explicit" dynamics).
 *
 * This is a small, checked example and not a finished product.
 * Licence: Apache-2.0.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define AVERAGE_SHARE 0.95      /* share of the volume change taken from the element average (avoids locking) */
#define MAX_NEAR 64             /* longest list of nearby edge segments per node */
#define UPDATE_EVERY 50         /* steps between updates of time step and contact lists */

static const double SX[4] = {-1, 1, 1, -1}, SY[4] = {-1, -1, 1, 1};   /* corner signs of a quad */

/* Stress at which the material yields after plastic strain p (straight lines between table rows). */
static double yield_stress(double p, int n, const double *tp, const double *ts)
{
    if (p >= tp[n - 1]) return ts[n - 1];
    int k = 0;
    while (p >= tp[k + 1]) k++;
    return ts[k] + (ts[k + 1] - ts[k]) * (p - tp[k]) / (tp[k + 1] - tp[k]);
}

/* Plastic strain increment that brings the trial stress q back to the yield curve. Exact per table segment. */
static double plastic_increment(double q, double p, double G3, int n, const double *tp, const double *ts)
{
    for (int k = 0; k < n - 1; k++) {
        if (p >= tp[k + 1]) continue;
        double slope = (ts[k + 1] - ts[k]) / (tp[k + 1] - tp[k]);
        double p0 = p > tp[k] ? p : tp[k], s0 = ts[k] + slope * (p0 - tp[k]);
        if (q - G3 * (tp[k + 1] - p) <= ts[k + 1]) return (q - s0 + slope * (p0 - p)) / (G3 + slope);
    }
    return (q - ts[n - 1]) / G3;
}

/* Smooth loading curve from 0 to 1 without a jump in speed at either end. */
static double smooth(double t) { return t <= 0 ? 0 : t >= 1 ? 1 : t * t * t * (10 - 15 * t + 6 * t * t); }

/* Smallest characteristic length of all elements: area divided by the longest side or diagonal. */
static double smallest_length(int ne, const int *el, const double *x)
{
    double best = 1e30;
    for (int e = 0; e < ne; e++) {
        const int *n = el + 4 * e;
        double area = 0, longest = hypot(x[2 * n[0]] - x[2 * n[2]], x[2 * n[0] + 1] - x[2 * n[2] + 1]);
        for (int a = 0; a < 4; a++) {
            int b = (a + 1) % 4;
            area += 0.5 * (x[2 * n[a]] * x[2 * n[b] + 1] - x[2 * n[b]] * x[2 * n[a] + 1]);
            double side = hypot(x[2 * n[a]] - x[2 * n[b]], x[2 * n[a] + 1] - x[2 * n[b] + 1]);
            if (side > longest) longest = side;
        }
        if (area / longest < best) best = area / longest;
    }
    return best;
}

/* Two nodes count as the same point if one is the copy of the other on the opposite side. */
static int same_point(int i, int j, const int *tie)
{
    int a = tie[i] >= 0 ? tie[i] : i, b = tie[j] >= 0 ? tie[j] : j;
    return a == b;
}

/* Returns 0 = completed, 1 = element collapsed, 2 = blew up, 3 = element turned inside out.
 *
 * nn, ne, ns   numbers of nodes, elements and free edge segments
 * X, el, seg   start positions (2 per node), quads (4 nodes, counter-clockwise), segments (2 nodes)
 * tie[i]       partner node on the left side for a node on the right side, otherwise -1
 * fix[i]       0 free, 1 held (bottom plate), 2 moved down (top plate)
 * E, nu        stiffness and Poisson's ratio;  nt, tp, ts = hardening table (nt = 0: purely elastic)
 * speed        peak loading speed divided by the sound speed
 * d0, kc       contact distance, and contact stiffness divided by the side-restrained stiffness (0 = no contact)
 * alpha, b1    velocity damping (1/time) and linear bulk viscosity
 * locking_free 1 = average volume change, 0 = plain full integration (locks, for comparison only)
 * copies       1 = also contact with the shifted copies of the cell left and right
 * out          nout rows: strain, force on the top plate, motion energy, material energy, work done, damping loss
 */
int run(int nn, int ne, const double *X, const int *el, int ns, const int *seg, const int *tie, const unsigned char *fix,
        double E, double nu, int nt, const double *tp, const double *ts, double rho, double speed, double strain, double mu,
        double d0, double kc_rel, double alpha, double b1, double cfl, int locking_free, int copies, int nout,
        double *out, double *xout, double *pout, double *info)
{
    const double la = E * nu / (1 + nu) / (1 - 2 * nu), G = E / 2 / (1 + nu), M = la + 2 * G, c = sqrt(M / rho);
    const double T = 1.875 * strain / (speed * c);              /* the smooth curve peaks at 1.875 / T */
    const double g = 1 / sqrt(3.0), GX[4] = {-g, g, g, -g}, GY[4] = {-g, -g, g, g}, kc = kc_rel * M;
    const double share = locking_free ? AVERAGE_SHARE : 0.0;

    double *x = malloc(sizeof(double) * 2 * nn), *xr = malloc(sizeof(double) * 2 * nn);
    double *v = calloc(2 * nn, 8), *f = calloc(2 * nn, 8), *slip = calloc(2 * nn, 8), *m = calloc(nn, 8);
    double *S = calloc((size_t)ne * 16, 8), *P = calloc((size_t)ne * 4, 8), *fe = calloc((size_t)ne * 8, 8);
    memcpy(x, X, sizeof(double) * 2 * nn);

    /* lumped mass; a copied node gives its mass to its partner */
    double side0 = 1e30;
    for (int e = 0; e < ne; e++) {
        const int *n = el + 4 * e;
        double area = 0;
        for (int a = 0; a < 4; a++) {
            int b = (a + 1) % 4;
            area += 0.5 * (X[2 * n[a]] * X[2 * n[b] + 1] - X[2 * n[b]] * X[2 * n[a] + 1]);
            double side = hypot(X[2 * n[a]] - X[2 * n[b]], X[2 * n[a] + 1] - X[2 * n[b] + 1]);
            if (side < side0) side0 = side;
        }
        for (int a = 0; a < 4; a++) m[n[a]] += rho * area / 4;
    }
    for (int i = 0; i < nn; i++) if (tie[i] >= 0) m[tie[i]] += m[i];

    /* nodes on free edges, and their lists of nearby segments */
    unsigned char *on_edge = calloc(nn, 1);
    for (int s = 0; s < 2 * ns; s++) on_edge[seg[s]] = 1;
    int nb = 0, *edge = malloc(sizeof(int) * (nn > 0 ? nn : 1));
    for (int i = 0; i < nn; i++) if (on_edge[i]) edge[nb++] = i;
    int *near = malloc(sizeof(int) * (size_t)(nb + 1) * MAX_NEAR), *count = calloc(nb + 1, sizeof(int));
    signed char *shift = malloc((size_t)(nb + 1) * MAX_NEAR);

    const double margin = 0.6 * side0;
    double t = 0, dt = 0, IE = 0, work = 0, damped = 0, rubbed = 0, worst = 0;
    int fail = 0, row = 0;
    long step = 0;

    while (row < nout && t < 1.0005 * T) {
        if (step % UPDATE_EVERY == 0) {
            double length = 1.2 * smallest_length(ne, el, x), moved = 0;
            if (!(length > 1e-3 * side0)) { fail = 1; break; }
            dt = cfl * length / c;
            for (int k = 0; k < nb; k++) {
                int i = edge[k];
                double d = hypot(x[2 * i] - xr[2 * i], x[2 * i + 1] - xr[2 * i + 1]);
                if (d > moved) moved = d;
            }
            if (kc > 0 && (step == 0 || moved > 0.35 * margin)) {
                memcpy(xr, x, sizeof(double) * 2 * nn);
                #pragma omp parallel for schedule(dynamic, 16)
                for (int k = 0; k < nb; k++) {
                    int i = edge[k];
                    count[k] = 0;
                    for (int im = -copies; im <= copies; im++)
                        for (int s = 0; s < ns; s++) {
                            int a = seg[2 * s], b = seg[2 * s + 1];
                            if (same_point(i, a, tie) || same_point(i, b, tie)) continue;
                            double ax = x[2 * a] + im, bx = x[2 * b] + im, ay = x[2 * a + 1], by = x[2 * b + 1];
                            double reach = d0 + margin + 0.5 * hypot(bx - ax, by - ay);
                            if (fabs(x[2 * i] - 0.5 * (ax + bx)) > reach || fabs(x[2 * i + 1] - 0.5 * (ay + by)) > reach) continue;
                            if (count[k] < MAX_NEAR) {
                                near[(size_t)k * MAX_NEAR + count[k]] = s;
                                shift[(size_t)k * MAX_NEAR + count[k]++] = (signed char)im;
                            }
                        }
                }
            }
        }

        /* ---- forces inside the material ---- */
        double added = 0;
        int inside_out = 0;
        #pragma omp parallel for reduction(+ : added) reduction(| : inside_out) schedule(static)
        for (int e = 0; e < ne; e++) {
            const int *n = el + 4 * e;
            double dx[4][4], dy[4][4], J[4], V = 0, Bx[4] = {0}, By[4] = {0}, mean = 0, *F = fe + 8 * e;
            for (int q = 0; q < 4; q++) {
                double a11 = 0, a12 = 0, a21 = 0, a22 = 0, nx[4], ny[4];
                for (int a = 0; a < 4; a++) {
                    nx[a] = 0.25 * SX[a] * (1 + SY[a] * GY[q]);
                    ny[a] = 0.25 * SY[a] * (1 + SX[a] * GX[q]);
                    a11 += nx[a] * x[2 * n[a]];     a12 += nx[a] * x[2 * n[a] + 1];
                    a21 += ny[a] * x[2 * n[a]];     a22 += ny[a] * x[2 * n[a] + 1];
                }
                J[q] = a11 * a22 - a12 * a21;
                if (J[q] <= 0) inside_out = 1;
                V += J[q];
                for (int a = 0; a < 4; a++) {
                    dx[q][a] = (a22 * nx[a] - a12 * ny[a]) / J[q];
                    dy[q][a] = (a11 * ny[a] - a21 * nx[a]) / J[q];
                    Bx[a] += dx[q][a] * J[q];
                    By[a] += dy[q][a] * J[q];
                }
            }
            for (int a = 0; a < 4; a++) {
                Bx[a] /= V;
                By[a] /= V;
                mean += Bx[a] * v[2 * n[a]] + By[a] * v[2 * n[a] + 1];
            }
            memset(F, 0, 8 * sizeof(double));
            double viscous = -b1 * rho * c * sqrt(fabs(V)) * mean;
            for (int q = 0; q < 4; q++) {
                double lxx = 0, lxy = 0, lyx = 0, lyy = 0;
                for (int a = 0; a < 4; a++) {
                    lxx += dx[q][a] * v[2 * n[a]];      lxy += dy[q][a] * v[2 * n[a]];
                    lyx += dx[q][a] * v[2 * n[a] + 1];  lyy += dy[q][a] * v[2 * n[a] + 1];
                }
                double fixv = share * (mean - (lxx + lyy)) / 3;     /* swap the point's volume change for the average */
                double exx = (lxx + fixv) * dt, eyy = (lyy + fixv) * dt, ezz = fixv * dt, exy = 0.5 * (lxy + lyx) * dt;
                double turn = 0.5 * (lxy - lyx) * dt, co = cos(turn), si = sin(turn);

                /* turn the old stress with the material, add the elastic step, then return to the yield curve */
                double *s = S + 16 * e + 4 * q, *p = P + 4 * e + q;
                double oxx = co * co * s[0] + 2 * co * si * s[3] + si * si * s[1];
                double oyy = si * si * s[0] - 2 * co * si * s[3] + co * co * s[1];
                double oxy = (co * co - si * si) * s[3] + co * si * (s[1] - s[0]), ozz = s[2];
                double tr = exx + eyy + ezz;
                double sxx = oxx + la * tr + 2 * G * exx, syy = oyy + la * tr + 2 * G * eyy;
                double szz = ozz + la * tr + 2 * G * ezz, sxy = oxy + 2 * G * exy;
                double pr = (sxx + syy + szz) / 3, a = sxx - pr, b = syy - pr, d = szz - pr;
                double qe = sqrt(1.5 * (a * a + b * b + d * d + 2 * sxy * sxy));
                if (nt > 0 && qe > yield_stress(*p, nt, tp, ts)) {
                    double dp = plastic_increment(qe, *p, 3 * G, nt, tp, ts), r = 1 - 3 * G * dp / qe;
                    *p += dp;
                    a *= r;  b *= r;  d *= r;  sxy *= r;
                }
                s[0] = a + pr;  s[1] = b + pr;  s[2] = d + pr;  s[3] = sxy;
                added += 0.5 * J[q] * ((s[0] + oxx) * exx + (s[1] + oyy) * eyy + (s[2] + ozz) * ezz + 2 * (s[3] + oxy) * exy);
                double push = pr - viscous;
                for (int k = 0; k < 4; k++) {
                    double bx = share * Bx[k] + (1 - share) * dx[q][k], by = share * By[k] + (1 - share) * dy[q][k];
                    F[2 * k]     += J[q] * (a * dx[q][k] + sxy * dy[q][k] + push * bx);
                    F[2 * k + 1] += J[q] * (sxy * dx[q][k] + b * dy[q][k] + push * by);
                }
            }
        }
        if (inside_out) { fail = 3; break; }
        IE += added;
        memset(f, 0, sizeof(double) * 2 * nn);
        for (int e = 0; e < ne; e++)
            for (int a = 0; a < 4; a++) {
                f[2 * el[4 * e + a]]     -= fe[8 * e + 2 * a];
                f[2 * el[4 * e + a] + 1] -= fe[8 * e + 2 * a + 1];
            }

        /* ---- contact: every edge node is pushed away from its nearest segment ---- */
        if (kc > 0)
            for (int k = 0; k < nb; k++) {
                int i = edge[k], best = -1;
                double gap = d0, bt = 0, nx = 0, ny = 0;
                for (int j = 0; j < count[k]; j++) {
                    int s = near[(size_t)k * MAX_NEAR + j], a = seg[2 * s], b = seg[2 * s + 1];
                    double ax = x[2 * a] + shift[(size_t)k * MAX_NEAR + j], ay = x[2 * a + 1];
                    double ex = x[2 * b] + shift[(size_t)k * MAX_NEAR + j] - ax, ey = x[2 * b + 1] - ay;
                    double px = x[2 * i] - ax, py = x[2 * i + 1] - ay, u = (px * ex + py * ey) / (ex * ex + ey * ey);
                    u = u < 0 ? 0 : u > 1 ? 1 : u;
                    double rx = px - u * ex, ry = py - u * ey, d = sqrt(rx * rx + ry * ry);
                    if (d < gap) { gap = d;  best = s;  bt = u;  nx = rx / (d + 1e-30);  ny = ry / (d + 1e-30); }
                }
                if (best < 0) { slip[2 * i] = slip[2 * i + 1] = 0;  continue; }
                int a = seg[2 * best], b = seg[2 * best + 1];
                double push = kc * (d0 - gap), fx = push * nx, fy = push * ny;
                if (mu > 0) {                                       /* friction: a spring that slides at mu * push */
                    double vx = v[2 * i] - (1 - bt) * v[2 * a] - bt * v[2 * b];
                    double vy = v[2 * i + 1] - (1 - bt) * v[2 * a + 1] - bt * v[2 * b + 1], vn = vx * nx + vy * ny;
                    slip[2 * i] += (vx - vn * nx) * dt;
                    slip[2 * i + 1] += (vy - vn * ny) * dt;
                    double off = slip[2 * i] * nx + slip[2 * i + 1] * ny, kt = 0.5 * kc;
                    slip[2 * i] -= off * nx;
                    slip[2 * i + 1] -= off * ny;
                    double drag = kt * hypot(slip[2 * i], slip[2 * i + 1]), most = mu * push;
                    if (drag > most) {
                        rubbed += most * (drag - most) / kt;
                        slip[2 * i] *= most / drag;
                        slip[2 * i + 1] *= most / drag;
                    }
                    fx -= kt * slip[2 * i];
                    fy -= kt * slip[2 * i + 1];
                }
                f[2 * i] += fx;                 f[2 * i + 1] += fy;
                f[2 * a] -= (1 - bt) * fx;      f[2 * a + 1] -= (1 - bt) * fy;
                f[2 * b] -= bt * fx;            f[2 * b + 1] -= bt * fy;
            }

        /* ---- motion ---- */
        double top = 0, KE = 0, s0 = strain * smooth(t / T), down = (strain * smooth((t + dt) / T) - s0) / dt;
        for (int i = 0; i < nn; i++) if (tie[i] >= 0) { f[2 * tie[i]] += f[2 * i];  f[2 * tie[i] + 1] += f[2 * i + 1]; }
        for (int i = 0; i < nn; i++) {
            if (tie[i] >= 0) continue;
            if (fix[i] == 1) v[2 * i] = v[2 * i + 1] = 0;
            else if (fix[i] == 2) { top += f[2 * i + 1];  v[2 * i] = 0;  v[2 * i + 1] = -down; }
            else {
                double keep = (1 - 0.5 * alpha * dt) / (1 + 0.5 * alpha * dt), gain = dt / m[i] / (1 + 0.5 * alpha * dt);
                v[2 * i] = keep * v[2 * i] + gain * f[2 * i];
                v[2 * i + 1] = keep * v[2 * i + 1] + gain * f[2 * i + 1];
                double vv = v[2 * i] * v[2 * i] + v[2 * i + 1] * v[2 * i + 1];
                KE += 0.5 * m[i] * vv;
                damped += alpha * m[i] * vv * dt;
            }
        }
        for (int i = 0; i < nn; i++) if (tie[i] >= 0) { v[2 * i] = v[2 * tie[i]];  v[2 * i + 1] = v[2 * tie[i] + 1]; }
        work += top * down * dt;
        while (row < nout && s0 >= strain * row / (nout - 1) - 1e-12) {
            double r[6] = {s0, top, KE, IE, work, damped};
            memcpy(out + 6 * row++, r, sizeof r);
        }
        if (s0 > 0.01 && IE > 0 && KE / IE > worst) worst = KE / IE;
        if (!(KE < 1e12)) { fail = 2; break; }
        for (int i = 0; i < 2 * nn; i++) x[i] += dt * v[i];
        t += dt;
        step++;
    }
    if (!fail)
        while (row < nout) {
            memcpy(out + 6 * row, out + 6 * (row - 1), 6 * sizeof(double));
            out[6 * row++] = strain;
        }
    memcpy(xout, x, sizeof(double) * 2 * nn);
    for (int e = 0; e < ne; e++) pout[e] = 0.25 * (P[4 * e] + P[4 * e + 1] + P[4 * e + 2] + P[4 * e + 3]);
    info[0] = (double)step;  info[1] = worst;  info[2] = rubbed;  info[3] = fail;  info[4] = row;
    free(x); free(xr); free(v); free(f); free(slip); free(m); free(S); free(P); free(fe);
    free(on_edge); free(edge); free(near); free(count); free(shift);
    return fail;
}
