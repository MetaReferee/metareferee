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
the block. There, the wall has edges. They are glued to the plates, or they touch the plates with friction. */

#include <math.h>
#include <stdint.h>

#define FOR(i, n) for (int64_t i = 0; i < (n); i++)
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define LAYERS 5
#define TABLE 2048
#define FLOOR 0.3

typedef struct {
    int64_t nodes, elements, pairs, rubber, yields, steps, broken, trial, plates, thins;
    double youngs, poisson, shear, c1, c2, table_step, thick;
    double k, friction, damping, reach, plate_k, plate_friction;
    double duration, strain_max, slow_strain, slow_speed, slow_ramp, slow_end;
    double start_x, start_y, start_z, side_mass, side_damping;
    double time, dt, old_x, old_y, old_z, new_x, new_y, new_z, speed_x, speed_y, side_lost, drop, last_out, work;
    double mean_out_x, mean_out_y, mean_out_z, mean_x, mean_y, mean_strain;
    double out_x, out_y, out_z, stored, motion, damped, contact, rubbed, gap, longest;
    double *x, *xo, *v, *f, *stiffness, *inertia, *mass, *held, *load;
    /* triangles: six nodes of the patch with their copies, slopes of the shape functions, and the state of the layers */
    int32_t *patch;
    double *shift, *own, *beside, *weight, *turn, *area, *curved, *before, *plastic, *hard;
    double *table_stress, *table_slope;
    /* candidates for contact: for each node a list of triangles */
    int32_t *begin, *near;
    double *near_shift;
    /* for each node: how close it may come to the lower and to the upper plate, or less than -1 if it is glued to one.
    For each side of a triangle: the direction in which the wall leaves a plate to which this side is glued, or zeros */
    double *touch, *mirror;
    /* friction. For each node and each of its two contacts: how far it is stretched, and the direction of the contact.
    For each node and plate: how far it is stretched. */
    double *grip, *plate_grip;
} Shell;

int64_t shell_bytes(void) { return (int64_t)sizeof(Shell); }

static inline double dot(const double *a, const double *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static inline void cross(const double *a, const double *b, double *c) {
    c[0] = a[1] * b[2] - a[2] * b[1], c[1] = a[2] * b[0] - a[0] * b[2], c[2] = a[0] * b[1] - a[1] * b[0];
}

/* Stress in one layer. C: squared stretches (11, 22, 12). Returns the stress S that belongs to half of C, and
updates the plastic strain. All directions belong to the undeformed triangle. */
static inline int layer(const Shell *c, const double *C, double *restrict plastic, double *restrict hard, double *S) {
    const double sum = C[0] + C[1], off = C[0] - C[1], det = C[0] * C[1] - C[2] * C[2];
    if (!(det > 1e-6) || !(sum > 0)) return 1;
    if (c->rubber) { /* the solid keeps its volume, so the wall becomes thinner when it is stretched */
        const double thin = 1 / det, slope = 2 * (c->c1 + 2 * c->c2 * (sum + thin - 3)), back = slope * thin * thin;
        S[0] = slope - back * C[1], S[1] = slope - back * C[0], S[2] = back * C[2];
        return 0;
    }
    /* strain: half the logarithm of C */
    const double wide = sqrt(off * off + 4 * C[2] * C[2]), q = wide / sum, q2 = q * q;
    const double beta = q < 0.1 ? 2 / sum * (1 + q2 * (1. / 3 + q2 * (1. / 5 + q2 * (1. / 7 + q2 / 9)))) : log((1 + q) / (1 - q)) / wide;
    const double alpha = 0.5 * (log(det) - beta * sum);
    const double e0 = 0.5 * (alpha + beta * C[0]) - plastic[0], e1 = 0.5 * (alpha + beta * C[1]) - plastic[1], e2 = 0.5 * beta * C[2] - plastic[2];
    double a = c->youngs / (1 - c->poisson) * (e0 + e1), b = 2 * c->shear * (e0 - e1), t = 2 * c->shear * e2;
    const double size2 = 0.25 * a * a + 0.75 * b * b + 3 * t * t;
    if (c->yields) {
        const double inverse = 1 / c->table_step, p = *hard;
        int32_t row = (int32_t)MIN(p * inverse, TABLE - 1);
        double slope = c->table_slope[row], limit = c->table_stress[row] + slope * (p - row * c->table_step);
        if (size2 > limit * limit) {
            /* how much must flow until the stress fits the limit? Newton's method for one unknown */
            const double ga = c->youngs / (3 * (1 - c->poisson)), gb = 2 * c->shear, a2 = 0.25 * a * a, b2 = 0.75 * b * b + 3 * t * t;
            double flow = 0, now = sqrt(size2), more = 0;
            for (int turn = 0; turn < 40; turn++) {
                const double ia = 1 / (1 + ga * flow), ib = 1 / (1 + gb * flow);
                now = sqrt(a2 * ia * ia + b2 * ib * ib), more = 2. / 3 * flow * now;
                row = (int32_t)MIN((p + more) * inverse, TABLE - 1), slope = c->table_slope[row];
                limit = c->table_stress[row] + slope * (p + more - row * c->table_step);
                const double miss = now - limit;
                if (fabs(miss) <= 1e-10 * limit) break;
                const double falls = -(a2 * ia * ia * ia * ga + b2 * ib * ib * ib * gb) / now;
                flow = MAX(flow - miss / (falls - slope * 2. / 3 * (now + flow * falls)), 0);
            }
            const double ia = 1 / (1 + ga * flow), ib = 1 / (1 + gb * flow);
            a *= ia, b *= ib, t *= ib;
            if (!c->trial) {
                const double s0 = 0.5 * (a + b), s1 = 0.5 * (a - b);
                plastic[0] += flow * (2 * s0 - s1) / 3, plastic[1] += flow * (2 * s1 - s0) / 3, plastic[2] += flow * t;
                *hard = p + more;
            }
        }
    }
    /* from the stress of the logarithm to the stress that belongs to C: the slope of the logarithm of a matrix */
    const double cs = wide > 1e-14 * sum ? off / wide : 1, sn = wide > 1e-14 * sum ? 2 * C[2] / wide : 0;
    const double tn = 0.5 * (a + b * cs) + t * sn, tt = 0.5 * (a - b * cs) - t * sn, ts = -0.5 * b * sn + t * cs;
    const double sn1 = 2 * tn / (sum + wide), sn2 = 2 * tt / (sum - wide), ss = ts * beta;
    const double mid = 0.5 * (sn1 + sn2), half = 0.5 * (sn1 - sn2);
    S[0] = mid + half * cs - ss * sn, S[1] = mid - half * cs + ss * sn, S[2] = half * sn + ss * cs;
    return 0;
}

static void elements(Shell *c) {
    static const double XI[LAYERS] = {-0.9061798459386640, -0.5384693101056831, 0, 0.5384693101056831, 0.9061798459386640};
    static const double SHARE[LAYERS] = {0.2369268850561891, 0.4786286704993665, 0.5688888888888889, 0.4786286704993665, 0.2369268850561891};
    static const int NEXT[3][3] = {{1, 2, 3}, {2, 0, 4}, {0, 1, 5}};
    const double box[3] = {c->new_x, c->new_y, c->new_z};
    double stored = 0, out[3] = {0, 0, 0};
    FOR(e, c->elements) {
        const int32_t *node = c->patch + 6 * e;
        const double *shift = c->shift + 18 * e, *own = c->own + 6 * e, *beside = c->beside + 18 * e, *weight = c->weight + 3 * e;
        const double *turn = c->turn + 9 * e, *curved = c->curved + 3 * e, *mirror = c->mirror + 9 * e;
        double x[6][3], a[2][3], phi[3][2][3], n0[3], g[3] = {0, 0, 0}, chi[3] = {curved[0], curved[1], curved[2]}, share[3][3];
        FOR(j, 6) FOR(i, 3) x[j][i] = c->x[3 * node[j] + i] + shift[3 * j + i] * box[i];
        int glued[3];
        FOR(k, 3) { /* behind a glued side, the wall goes on as its own mirror image, so it cannot turn there */
            const double *m = mirror + 3 * k;
            glued[k] = m[0] != 0 || m[1] != 0 || m[2] != 0;
            if (!glued[k]) continue;
            double out = 0;
            FOR(i, 3) out += (x[k][i] - x[NEXT[k][0]][i]) * m[i];
            FOR(i, 3) x[3 + k][i] = x[k][i] - 2 * out * m[i];
        }
        FOR(d, 2) FOR(i, 3) a[d][i] = own[3 * d] * x[0][i] + own[3 * d + 1] * x[1][i] + own[3 * d + 2] * x[2][i];
        cross(a[0], a[1], n0);
        const double size = sqrt(dot(n0, n0));
        if (!(size > 0)) { c->broken = 1; return; }
        double up[3];
        FOR(i, 3) up[i] = n0[i] / size;
        FOR(k, 3) {
            const double w = weight[k];
            FOR(d, 2) {
                const double *p = beside + 6 * k + 3 * d;
                FOR(i, 3) phi[k][d][i] = (1 - w) * a[d][i] + w * (p[0] * x[NEXT[k][0]][i] + p[1] * x[NEXT[k][1]][i] + p[2] * x[NEXT[k][2]][i]);
            }
            /* how far the outer node of the neighbour lies above the plane of this triangle, and where in this plane */
            double away[3], edge[2][3], in[2];
            FOR(i, 3) away[i] = x[3 + k][i] - x[0][i], edge[0][i] = x[1][i] - x[0][i], edge[1][i] = x[2][i] - x[0][i];
            const double above = dot(away, up), aa = dot(edge[0], edge[0]), ab = dot(edge[0], edge[1]), bb = dot(edge[1], edge[1]);
            const double inverse = 1 / (aa * bb - ab * ab), pa = dot(away, edge[0]), pb = dot(away, edge[1]);
            in[0] = (bb * pa - ab * pb) * inverse, in[1] = (aa * pb - ab * pa) * inverse;
            share[k][0] = 1 - in[0] - in[1], share[k][1] = in[0], share[k][2] = in[1];
            FOR(i, 3) chi[i] -= turn[3 * k + i] * above;
            g[0] += dot(phi[k][0], phi[k][0]) / 3, g[1] += dot(phi[k][1], phi[k][1]) / 3, g[2] += dot(phi[k][0], phi[k][1]) / 3;
        }
        /* a layer at the height z has the squared stretches g + 2 z chi + z z chi (1/g) chi */
        const double small = 1 / (g[0] * g[1] - g[2] * g[2]);
        /* if asked: the solid keeps its volume, so the layers move together where the wall is stretched */
        const double thick = c->thins ? c->thick * sqrt(small) : c->thick;
        const double b00 = small * (g[1] * chi[0] - g[2] * chi[2]), b01 = small * (g[1] * chi[2] - g[2] * chi[1]);
        const double b10 = small * (g[0] * chi[2] - g[2] * chi[0]), b11 = small * (g[0] * chi[1] - g[2] * chi[2]);
        const double bow[3] = {chi[0] * b00 + chi[2] * b10, chi[2] * b01 + chi[1] * b11, chi[0] * b01 + chi[2] * b11};
        double sum0[3] = {0, 0, 0}, sum1[3] = {0, 0, 0}, sum2[3] = {0, 0, 0};
        FOR(l, LAYERS) {
            const double z = 0.5 * thick * XI[l], w = 0.5 * c->thick * SHARE[l];
            const double C[3] = {g[0] + z * (2 * chi[0] + z * bow[0]), g[1] + z * (2 * chi[1] + z * bow[1]), g[2] + z * (2 * chi[2] + z * bow[2])};
            double S[3];
            if (layer(c, C, c->plastic + 3 * (LAYERS * e + l), c->hard + LAYERS * e + l, S)) { c->broken = 1; return; }
            FOR(i, 3) sum0[i] += w * S[i], sum1[i] += w * z * S[i], sum2[i] += w * z * z * S[i];
        }
        /* the slope of the energy for g and for chi */
        const double t00 = b00 * sum2[0] + b01 * sum2[2], t01 = b00 * sum2[2] + b01 * sum2[1];
        const double t10 = b10 * sum2[0] + b11 * sum2[2], t11 = b10 * sum2[2] + b11 * sum2[1];
        double force[3] = {sum0[0] - t00 * b00 - t01 * b01, sum0[1] - t10 * b10 - t11 * b11, sum0[2] - t00 * b10 - t01 * b11};
        const double moment[3] = {sum1[0] + t00, sum1[1] + t11, sum1[2] + 0.5 * (t01 + t10)};
        if (c->thins) { /* a larger area makes the wall thinner, and this changes the strain of all layers */
            const double all = small * (sum1[0] * chi[0] + sum1[1] * chi[1] + 2 * sum1[2] * chi[2] + sum2[0] * bow[0] + sum2[1] * bow[1] + 2 * sum2[2] * bow[2]);
            force[0] -= all * g[1], force[1] -= all * g[0], force[2] += all * g[2];
        }
        const double area = c->area[e];
        if (!c->trial) {
            double *old = c->before + 12 * e, gain = 0;
            FOR(i, 3) {
                const double twice = i == 2 ? 2 : 1;
                gain += twice * (0.25 * (force[i] + old[6 + i]) * (g[i] - old[i]) + 0.5 * (moment[i] + old[9 + i]) * (chi[i] - old[3 + i]));
                old[i] = g[i], old[3 + i] = chi[i], old[6 + i] = force[i], old[9 + i] = moment[i];
            }
            stored += area * gain;
        }
        /* the slope of the energy: first for the slopes of the surface, then for the nodes */
        double pull[2][3] = {{0, 0, 0}, {0, 0, 0}}, part[6][3] = {{0}};
        FOR(k, 3) {
            const double w = weight[k], *r = turn + 3 * k;
            const double lift = -(moment[0] * r[0] + moment[1] * r[1] + 2 * moment[2] * r[2]);
            FOR(d, 2) {
                const double na = d ? force[2] : force[0], nb = d ? force[1] : force[2], *p = beside + 6 * k + 3 * d;
                FOR(i, 3) {
                    const double n = (na * phi[k][0][i] + nb * phi[k][1][i]) / 3;
                    pull[d][i] += (1 - w) * n;
                    FOR(j, 3) part[NEXT[k][j]][i] += p[j] * w * n;
                }
            }
            FOR(i, 3) {
                part[3 + k][i] += lift * up[i];
                FOR(j, 3) part[j][i] -= share[k][j] * lift * up[i];
            }
        }
        FOR(d, 2) FOR(i, 3) FOR(j, 3) part[j][i] += own[3 * d + j] * pull[d][i];
        FOR(k, 3) if (glued[k]) {
            const double *m = mirror + 3 * k, along = 2 * dot(part[3 + k], m);
            FOR(i, 3) part[k][i] += part[3 + k][i] - along * m[i], part[NEXT[k][0]][i] += along * m[i], part[3 + k][i] = 0;
        }
        FOR(j, 6) FOR(i, 3) {
            const double f = -area * part[j][i];
            c->f[3 * node[j] + i] += f, out[i] += f * x[j][i];
        }
    }
    c->stored += stored;
    c->out_x += out[0] / box[0], c->out_y += out[1] / box[1], c->out_z += out[2] / box[2];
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
