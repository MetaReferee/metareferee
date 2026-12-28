/* Crushing of lattices made of round struts in space, and of plane lattices made of walls.

Every strut is a chain of beam elements that may move and turn as far as they like. An element compares its ends with
the straight line between them, so only the change of shape causes forces, never the turning of the whole element
(this is called co-rotational). Two cross-sections per element are divided into fibres. Each fibre carries stress
along the strut and yields by itself, so a strut can yield on one side first and form a plastic hinge.

Struts touch each other at their true surface. The lattice moves in tiny time steps, as in the engine for plane cells.
Near a joint, the struts lie inside of each other. This part counts as rigid: the first element of a strut begins at the
end of a stiff arm that turns with the joint. Real joints still give way a little before they yield, so this first
element may be softer than the others while it is springy: by one share for stretch and twist, and another one for
bending. Shear of the cross-section is left out, so struts should be longer than
about five diameters.

All forces on nodes are the exact slope of the energy in the fibres. Units: the mass density is 1.

The wide registers of the processor work on W elements, or on W fibres of one cross-section, at once (lanes.h). */

#include "lanes.h"

#define FIBRES 24
#define TABLE 2048
#define FLOOR 0.3

typedef struct {
    int64_t nodes, elements, pairs, rubber, yields, twists, plates, steps, broken;
    double youngs, shear, c1, c2, table_step;
    double k, friction, damping, plate_k;
    double duration, strain_max, slow_strain, slow_speed, slow_ramp, slow_end;
    double start_x, start_y, start_z, side_mass, side_damping;
    double time, dt, old_x, old_y, old_z, new_x, new_y, new_z, speed_x, speed_y, side_lost, drop, last_out, work;
    double mean_out_x, mean_out_y, mean_out_z, mean_x, mean_y, mean_strain;
    double out_x, out_y, out_z, stored, motion, damped, contact, rubbed, gap, shortest;
    /* nodes: position, speed, quaternion (w, x, y, z), turning speed, force, torque */
    double *x, *xo, *v, *q, *w, *f, *t, *stiffness, *inertia, *mass, *turning;
    double *held, *load;
    /* elements */
    int32_t *a, *b;
    double *shift, *radius, *area, *polar, *soft, *fibre_y, *fibre_z, *fibre_far, *fibre_area, *stress, *side, *plastic, *before, *twisted;
    double *limit, *slope; /* for each fibre: the stress at which it yields after its plastic strain, and how fast this grows */
    double *table_stress, *table_slope;
    /* elements in blocks of W (block, entry, lane): length; both arms, three axes at the start, and the copy of the end */
    double *blocks, *fixed;
    double *middle; /* of each element, straight from node to node: its middle now, and half of its length */
    /* pairs of elements that may touch */
    int32_t *first, *second;
    double *pair_shift, *pair_distance;
    double *grip; /* how far friction is stretched at every pair */
    /* for each node: how close it may come to the lower and to the upper plate, or less than -1 if it is fixed to one,
    and how far friction is stretched there */
    double *touch, *plate_grip;
} Lattice;

int64_t lattice_bytes(void) { return (int64_t)sizeof(Lattice); }
int64_t lattice_width(void) { return W; }

static inline void cross(const double *a, const double *b, double *c) {
    c[0] = a[1] * b[2] - a[2] * b[1], c[1] = a[2] * b[0] - a[0] * b[2], c[2] = a[0] * b[1] - a[1] * b[0];
}
/* The stress at which a fibre yields after the plastic strain p, and how fast it grows, for the lanes that yield */
static inline void harden(const Lattice *c, vl yields, vd p, double *limit, double *slope) {
    const vd place = p * (1 / c->table_step);
#if W == 8
    const __m512d end = _mm512_set1_pd(TABLE - 1);
    const __m256i row = _mm512_cvttpd_epi32(_mm512_min_pd((__m512d)place, end));
    const vd steep = (vd)_mm512_i32gather_pd(row, c->table_slope, 8), stress = (vd)_mm512_i32gather_pd(row, c->table_stress, 8);
    const vd now = stress + steep * (p - (vd)_mm512_cvtepi32_pd(row) * c->table_step);
    put(slope, pick(yields, steep, get(slope))), put(limit, pick(yields, now, get(limit)));
#else
    LANES if (yields[l]) {
        const int32_t row = (int32_t)MIN(place[l], TABLE - 1);
        slope[l] = c->table_slope[row], limit[l] = c->table_stress[row] + slope[l] * (p[l] - row * c->table_step);
    }
#endif
}

/* Stress update of all fibres of one cross-section. e0, k2, k3: stretch and curvatures now, p: before. twist: angle per
length. Returns the force n, the moments m2 and m3 and the torque that belong to them, and the work of this step per
length. A fibre also slides against its neighbours if the strut is twisted: the further it is from the middle, the more. */
static inline double section(Lattice *c, int64_t s, int64_t e, double e0, double k2, double k3, double twist, double *n,
                             double *m2, double *m3, double *torque) {
    double *restrict stress = c->stress + FIBRES * s, *restrict plastic = c->plastic + FIBRES * s, *before = c->before + 4 * s;
    double *restrict side = c->side + FIBRES * s, *restrict limit = c->limit + FIBRES * s, *restrict slope = c->slope + FIBRES * s;
    const double r = c->radius[e], area = c->area[e], p0 = before[0];
    const double pull = c->youngs * c->soft[2 * e], bend = c->youngs * c->soft[2 * e + 1], middle = 2 * (e0 - p0) / (2 + e0 + p0);
    const double shear = c->twists ? c->shear * c->soft[2 * e] : 0, slide = r * (twist - before[3]);
    const double a0 = 1 + e0, a2 = r * k2, a3 = r * k3, b0 = 1 + p0, b2 = r * before[1], b3 = r * before[2];
    const vd none = {0};
    vd sum = none, sum2 = none, sum3 = none, sum4 = none, work = none, shortest = none + 1;
    for (int i = 0; i < FIBRES; i += W) {
        const vd y = get(c->fibre_y + i), z = get(c->fibre_z + i), da = get(c->fibre_area + i), was = get(stress + i);
        const vd now = a0 - y * a2 - z * a3, old = b0 - y * b2 - z * b3, thin = inverse(now);
        vd nominal;
        shortest = pick(now < shortest, now, shortest);
        if (c->rubber) {
            nominal = 2 * (c->c1 + 2 * c->c2 * (now * now + 2 * thin - 3)) * (now - thin * thin);
            work += 0.5 * da * (nominal + was) * (now - old);
            put(stress + i, nominal);
        } else {
            const vd far = get(c->fibre_far + i), moved = get(side + i), grow = 2 * (now - old) * inverse(now + old);
            vd now_stress, now_side = moved + shear * far * slide, young = none + pull;
            if (pull == bend) now_stress = was + pull * grow;
            else { /* the first and the last element of a strut may be softer against one of both movements */
                const vd change = bend * grow + (pull - bend) * middle, low = none + MIN(pull, bend), high = none + MAX(pull, bend);
                young = change * grow * inverse(grow * grow + 1e-300);
                young = pick(young > low, young, low), young = pick(young < high, young, high);
                now_stress = was + change;
            }
            const vd most = get(limit + i), square = now_stress * now_stress + 3 * now_side * now_side;
            const vl yields = square > most * most;
            if (c->yields && any(yields)) {
                const vd hard = get(slope + i), size = root(square), one = inverse(size + 1e-300);
                const vd a = now_stress * one, b = now_side * one; /* direction of yielding */
                const vd flow = pick(yields, (size - most) * inverse(young * a * a + 9 * shear * b * b + hard), none);
                const vd p = get(plastic + i) + flow;
                now_stress -= young * flow * a, now_side -= 3 * shear * flow * b;
                put(plastic + i, p);
                harden(c, yields, p, limit + i, slope + i);
            }
            nominal = now_stress * thin;
            sum4 += da * far * now_side;
            work += 0.5 * da * ((now_stress + was) * grow + (now_side + moved) * far * slide);
            put(stress + i, now_stress), put(side + i, now_side);
        }
        sum += da * nominal, sum2 -= da * y * nominal, sum3 -= da * z * nominal;
    }
    before[0] = e0, before[1] = k2, before[2] = k3, before[3] = twist;
    const double thinnest = least(shortest);
    c->shortest = MIN(c->shortest, thinnest);
    if (!(thinnest > 0)) c->broken = 1; /* a fibre was turned inside out */
    *n = total(sum) * area, *m2 = total(sum2) * area * r, *m3 = total(sum3) * area * r, *torque = total(sum4) * area * r;
    return total(work) * area;
}

/* The same steps for W vectors at once */
static inline void across(const vd *a, const vd *b, vd *c) {
    c[0] = a[1] * b[2] - a[2] * b[1], c[1] = a[2] * b[0] - a[0] * b[2], c[2] = a[0] * b[1] - a[1] * b[0];
}
static inline void turned(const vd *q, const double *restrict fixed, vd *b) {
    vd a[3], h[3], d[3];
    FEW(i, 3) a[i] = get(fixed + W * i);
    across(q + 1, a, h);
    FEW(i, 3) h[i] += q[0] * a[i];
    across(q + 1, h, d);
    FEW(i, 3) b[i] = a[i] + 2 * d[i];
}

/* W elements at once. What never changes lies in blocks: block, entry, lane. */
static void elements(Lattice *c) {
    static const double XI[2] = {0.21132486540518713, 0.7886751345948129};
    const double box[3] = {c->new_x, c->new_y, c->new_z};
    double stored = 0, out[3] = {0, 0, 0};
    vl fine = ~(vl){0};
    for (int64_t first = 0, block = 0; first < c->elements; first += W, block++) {
        const int64_t last = c->elements - 1;
        int32_t a[W], b[W];
        LANES a[l] = c->a[MIN(first + l, last)], b[l] = c->b[MIN(first + l, last)]; /* the last block is filled up */
        const double *fixed = c->fixed + 18 * W * block;
        const vd l0 = get(c->blocks + W * block), short0 = inverse(l0);
        vd xa[3], xb[3], qa[4], qb[4], whole[3], arm_a[3], arm_b[3], d[3], ta[3][3], tb[3][3], e1[3], e2[3], e3[3], mean[3];
        gather(c->x, a, xa), gather(c->x, b, xb);
        LANES FEW(i, 4) qa[i][l] = c->q[4 * a[l] + i], qb[i][l] = c->q[4 * b[l] + i];
        turned(qa, fixed, arm_a), turned(qb, fixed + 3 * W, arm_b);
        FEW(i, 3) turned(qa, fixed + W * (6 + 3 * i), ta[i]), turned(qb, fixed + W * (6 + 3 * i), tb[i]);
        FEW(i, 3) whole[i] = xb[i] - xa[i] + get(fixed + W * (15 + i)) * box[i]; /* from node to node */
        const vd half_way = 0.5 * root(inner(whole, whole));
        LANES {
            double *middle = c->middle + 4 * MIN(first + l, last);
            FEW(i, 3) middle[i] = xa[i][l] + 0.5 * whole[i][l];
            middle[3] = half_way[l];
        }
        FEW(i, 3) d[i] = whole[i] + arm_b[i] - arm_a[i];
        const vd l = root(inner(d, d)), inv = inverse(l);
        fine &= l > 0;
        FEW(i, 3) e1[i] = d[i] * inv, mean[i] = ta[1][i] + tb[1][i];
        const vd along = inner(mean, e1);
        FEW(i, 3) e2[i] = mean[i] - along * e1[i];
        const vd size = inverse(root(inner(e2, e2)));
        FEW(i, 3) e2[i] *= size;
        across(e1, e2, e3);
        /* slopes of the ends against the straight line */
        const vd pa2 = inner(ta[0], e2), pa3 = inner(ta[0], e3), pb2 = inner(tb[0], e2), pb3 = inner(tb[0], e3);
        const vd ca = inner(ta[0], e1), cb = inner(tb[0], e1);
        const vd e0 = l * short0 - 1 + (2 * (pa2 * pa2 + pa3 * pa3 + pb2 * pb2 + pb3 * pb3) - pa2 * pb2 - pa3 * pb3) * (1. / 30);
        vd u2[3], u3[3], sa2 = {0}, sa3 = {0}, sb2 = {0}, sb3 = {0}, pull = {0}, torque = {0};
        across(ta[1], tb[1], u2), across(ta[2], tb[2], u3);
        const vd psi = 0.5 * (inner(u2, e1) + inner(u3, e1)), twist = psi * short0;
        FEW(g, 2) {
            const double wa = 6 * XI[g] - 4, wb = 6 * XI[g] - 2;
            const vd k2 = (wa * pa2 + wb * pb2) * short0, k3 = (wa * pa3 + wb * pb3) * short0;
            vd n = {0}, m1 = {0}, m2 = {0}, m3 = {0};
            for (int k = 0; k < W && first + k <= last; k++) {
                const int64_t e = first + k;
                double sums[4];
                stored += 0.5 * l0[k] * section(c, 2 * e + g, e, e0[k], k2[k], k3[k], twist[k], sums, sums + 1, sums + 2, sums + 3);
                n[k] = sums[0], m2[k] = sums[1], m3[k] = sums[2], m1[k] = sums[3];
            }
            pull += 0.5 * n, torque += 0.5 * m1;
            sa2 += 0.5 * wa * m2, sa3 += 0.5 * wa * m3, sb2 += 0.5 * wb * m2, sb3 += 0.5 * wb * m3;
        }
        const vd part = pull * l0 * (1. / 30);
        sa2 += part * (4 * pa2 - pb2), sa3 += part * (4 * pa3 - pb3), sb2 += part * (4 * pb2 - pa2), sb3 += part * (4 * pb3 - pa3);
        if (!c->twists) /* rubber, walls and the older rule: the twist stays elastic */
            for (int k = 0; k < W && first + k <= last; k++) {
                const int64_t e = first + k;
                torque[k] = c->shear * c->soft[2 * e] * c->polar[e] / l0[k] * psi[k];
                stored += 0.5 * torque[k] * psi[k] - c->twisted[e];
                c->twisted[e] = 0.5 * torque[k] * psi[k];
            }
        /* forces and torques: the slope of the energy */
        const vd spin = size * (sa2 * pa3 - sa3 * pa2 + sb2 * pb3 - sb3 * pb2); /* the frame turns around the line */
        const vd q2 = (sa2 * ca + sb2 * cb) * inv, q3 = (sa3 * ca + sb3 * cb + spin * along) * inv, half = 0.5 * torque;
        const vd both = inner(u2, e1) + inner(u3, e1), wring = half * inv;
        vd fb[3], xa2[3], xa3[3], xb2[3], xb3[3], ya[3], yb[3], ua[3], ub[3], h[3], k[3];
        FEW(i, 3) fb[i] = -pull * e1[i] + q2 * e2[i] + q3 * e3[i] - wring * (u2[i] + u3[i] - both * e1[i]);
        across(ta[0], e2, xa2), across(ta[0], e3, xa3), across(tb[0], e2, xb2), across(tb[0], e3, xb3);
        across(ta[1], e3, ya), across(tb[1], e3, yb);
        FEW(i, 3) ua[i] = -sa2 * xa2[i] - sa3 * xa3[i] - spin * ya[i], ub[i] = -sb2 * xb2[i] - sb3 * xb3[i] - spin * yb[i];
        for (int j = 1; j < 3; j++) {
            across(tb[j], e1, h), across(ta[j], h, k);
            FEW(i, 3) ua[i] -= half * k[i];
            across(ta[j], e1, h), across(tb[j], h, k);
            FEW(i, 3) ub[i] += half * k[i];
        }
        across(arm_a, fb, h), across(arm_b, fb, k);
        FEW(i, 3) ua[i] -= h[i], ub[i] += k[i];
        for (int k = 0; k < W && first + k <= last; k++) FEW(i, 3) {
            c->f[3 * b[k] + i] += fb[i][k], c->f[3 * a[k] + i] -= fb[i][k];
            c->t[3 * a[k] + i] += ua[i][k], c->t[3 * b[k] + i] += ub[i][k];
            /* force with which the solid pushes the faces of the cell outwards, times its size */
            out[i] += fb[i][k] * whole[i][k];
        }
    }
    if (any(~fine)) c->broken = 1;
    c->stored += stored;
    c->out_x += out[0] / c->new_x, c->out_y += out[1] / c->new_y, c->out_z += out[2] / c->new_z;
}

/* Closest points of two straight pieces p + s d and r + u g, with s and u between 0 and 1 */
static void closest(const double *d, const double *g, const double *w, double *s, double *u) {
    const double a = dot(d, d), b = dot(d, g), e = dot(g, g), p = dot(d, w), q = dot(g, w), det = a * e - b * b;
    double x = det > 1e-12 * a * e ? MIN(MAX((b * q - e * p) / det, 0), 1) : 0.5, y = (b * x + q) / e;
    if (y < 0 || y > 1) {
        y = MIN(MAX(y, 0), 1);
        x = MIN(MAX((b * y - p) / a, 0), 1);
    }
    *s = x, *u = y;
}

static void contact(Lattice *c) {
    const double box[3] = {c->new_x, c->new_y, c->new_z}, grow[3] = {c->new_x - c->old_x, c->new_y - c->old_y, c->new_z - c->old_z};
    double ox = 0, oy = 0, oz = 0, energy = 0, rubbed = 0;
    FOR(n, c->pairs) {
        const int32_t e = c->first[n], h = c->second[n];
        const double *m = c->pair_shift + 3 * n, *p = c->middle + 4 * e, *q = c->middle + 4 * h, reach = c->pair_distance[n];
        /* a quick look first: are the middles near enough? */
        const double way[3] = {p[0] - q[0] - m[0] * box[0], p[1] - q[1] - m[1] * box[1], p[2] - q[2] - m[2] * box[2]};
        const double most = reach + p[3] + q[3];
        double *grip = c->grip + 3 * n;
        if (dot(way, way) > most * most) { grip[0] = grip[1] = grip[2] = 0; continue; }
        const int32_t ea = c->a[e], eb = c->b[e], ha = c->a[h], hb = c->b[h];
        const double *es = c->shift + 3 * e, *hs = c->shift + 3 * h;
        double d[3], g[3], w[3];
        FOR(i, 3) {
            d[i] = c->x[3 * eb + i] - c->x[3 * ea + i] + es[i] * box[i];
            g[i] = c->x[3 * hb + i] - c->x[3 * ha + i] + hs[i] * box[i];
            w[i] = c->x[3 * ea + i] - c->x[3 * ha + i] - m[i] * box[i];
        }
        double s, u, r[3];
        closest(d, g, w, &s, &u);
        FOR(i, 3) r[i] = w[i] + s * d[i] - u * g[i];
        const double distance = sqrt(dot(r, r)), layer = 0.1 * reach, gap = distance - (reach - layer);
        if (gap >= layer || distance < 1e-12) { grip[0] = grip[1] = grip[2] = 0; continue; }
        /* the push grows ever faster when the gap closes, as in the engine for plane cells */
        const double wide = MAX(gap, FLOOR * layer), stiff = c->k * layer * layer / (wide * wide);
        double push = c->k * (layer - wide) * layer / wide, held = c->k * layer * (layer * log(layer / wide) - (layer - wide));
        if (gap < wide) {
            const double more = wide - gap;
            held += push * more + 0.5 * stiff * more * more;
            push += stiff * more;
        }
        /* friction: a soft spring along the surface that begins to slide when it exceeds its share of the push */
        double slide[3], normal[3], part = 0;
        FOR(i, 3) {
            normal[i] = r[i] / distance;
            slide[i] = grip[i] + (c->x[3 * ea + i] - c->xo[3 * ea + i]) * (1 - s) + (c->x[3 * eb + i] - c->xo[3 * eb + i] + es[i] * grow[i]) * s -
                       (c->x[3 * ha + i] - c->xo[3 * ha + i] + m[i] * grow[i]) * (1 - u) -
                       (c->x[3 * hb + i] - c->xo[3 * hb + i] + (hs[i] + m[i]) * grow[i]) * u;
        }
        const double off = dot(slide, normal), side = c->k, most_drag = c->friction * push;
        FOR(i, 3) slide[i] -= off * normal[i], part += slide[i] * slide[i];
        part = side * sqrt(part);
        const double keep = part > most_drag ? most_drag / part : 1;
        FOR(i, 3) {
            grip[i] = keep * slide[i];
            const double f = push * normal[i] - side * grip[i];
            c->f[3 * ea + i] += f * (1 - s), c->f[3 * eb + i] += f * s, c->f[3 * ha + i] -= f * (1 - u), c->f[3 * hb + i] -= f * u;
            (i == 0 ? &ox : i == 1 ? &oy : &oz)[0] += f * r[i];
        }
        const double extra = stiff + side;
        c->stiffness[ea] += extra * (1 - s), c->stiffness[eb] += extra * s, c->stiffness[ha] += extra * (1 - u), c->stiffness[hb] += extra * u;
        energy += held + 0.5 * dot(grip, grip) * side, rubbed += part > most_drag ? most_drag * (part - most_drag) / side : 0;
        c->gap = MIN(c->gap, gap / layer);
    }
    c->contact += energy, c->rubbed += rubbed;
    c->out_x += ox / c->new_x, c->out_y += oy / c->new_y, c->out_z += oz / c->new_z;
}

/* Two rigid plates at the heights 0 and new_z. They do not move sideways. A strut pushes them with its nodes. */
static void plates(Lattice *c) {
    double out[3] = {0, 0, 0}, energy = 0, rubbed = 0;
    FOR(n, c->nodes) FOR(upper, 2) {
        const double reach = c->touch[2 * n + upper], *p = c->x + 3 * n, plate = upper ? c->new_z : 0, layer = 0.1 * reach;
        const double gap = (upper ? plate - p[2] : p[2]) - reach + layer;
        double *grip = c->plate_grip + 4 * n + 2 * upper;
        if (reach <= 0 || gap >= layer) { grip[0] = grip[1] = 0; continue; }
        const double wide = MAX(gap, FLOOR * layer), more = wide - gap, stiff = c->plate_k * layer * layer / (wide * wide);
        double push = c->plate_k * (layer - wide) * layer / wide;
        energy += c->plate_k * layer * (layer * log(layer / wide) - (layer - wide)) + push * more + 0.5 * stiff * more * more;
        push += stiff * more;
        const double slide[2] = {grip[0] + p[0] - c->xo[3 * n], grip[1] + p[1] - c->xo[3 * n + 1]}, side = c->plate_k;
        const double size = side * sqrt(slide[0] * slide[0] + slide[1] * slide[1]), most = c->friction * push;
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
double lattice_loading(const Lattice *c, double t) {
    if (t < c->slow_end) {
        double s = MIN(t / c->slow_ramp, 1), begun = c->slow_ramp * s * s * s * (1 - 0.5 * s);
        return c->slow_speed * (begun + MAX(t - c->slow_ramp, 0));
    }
    const double later = t - c->slow_end, rest = c->duration - c->slow_end, s = MIN(MAX(later / rest, 0), 1);
    const double even = c->slow_strain + c->slow_speed * MIN(later, rest), whole = c->slow_strain + c->slow_speed * rest;
    return even + (c->strain_max - whole) * (s * s * s * (10 - 15 * s + 6 * s * s));
}

static void advance(Lattice *c) {
    const double dt = c->dt;
    c->work += 0.5 * (c->last_out + c->out_z) * c->drop;
    c->last_out = c->out_z;
    c->mean_out_x += c->out_x, c->mean_out_y += c->out_y, c->mean_out_z += c->out_z;
    c->mean_strain += 1 - c->new_z / c->start_z, c->mean_x += c->new_x, c->mean_y += c->new_y;
    c->steps += 1, c->time += dt;
    const double height = c->start_z * (1 - lattice_loading(c, c->time));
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

static void move_nodes(Lattice *c) {
    const double dt = c->dt, a = 0.5 * c->damping * dt;
    const double ratio[3] = {c->new_x / c->old_x, c->new_y / c->old_y, c->new_z / c->old_z};
    double motion = 0, lost = 0;
    FOR(n, c->nodes) {
        const double before = c->inertia[n], needed = MAX(c->mass[n], 4 * dt * dt * c->stiffness[n]);
        const double now = MAX(needed, 0.98 * before), keep = before < now ? before / now : 1, spin = c->turning[n];
        FOR(i, 3) {
            const int64_t j = 3 * n + i;
            const double begin = c->v[j] * keep, f = c->f[j] + c->load[j];
            const double v = (begin * (1 - a) + f * dt / now) / (1 + a) * (1 - c->held[2 * n]), mid = 0.5 * (begin + v);
            lost += 0.5 * (before * c->v[j] * c->v[j] - now * begin * begin + dt * f * (c->v[j] - begin)) + c->damping * now * mid * mid * dt;
            motion += 0.5 * now * v * v;
            c->v[j] = v;
            c->xo[j] = c->x[j];
            c->x[j] = c->x[j] * ratio[i] + v * (1 + ratio[i]) * (0.5 * dt);
            const double old = c->w[j], w = (old * (1 - a) + c->t[j] * dt / spin) / (1 + a) * (1 - c->held[2 * n + 1]);
            lost += c->damping * spin * 0.25 * (old + w) * (old + w) * dt;
            motion += 0.5 * spin * w * w;
            c->w[j] = w;
            c->f[j] = c->t[j] = 0;
        }
        c->inertia[n] = now, c->stiffness[n] = 0;
        /* turn the node by the angle w dt */
        double *q = c->q + 4 * n, *w = c->w + 3 * n;
        const double angle2 = dot(w, w) * dt * dt, half = 0.5 * dt * (1 - angle2 / 24), real = 1 - angle2 / 8 + angle2 * angle2 / 384;
        const double u[3] = {w[0] * half, w[1] * half, w[2] * half};
        double p[4] = {real * q[0] - u[0] * q[1] - u[1] * q[2] - u[2] * q[3], real * q[1] + u[0] * q[0] + u[1] * q[3] - u[2] * q[2],
                       real * q[2] + u[1] * q[0] + u[2] * q[1] - u[0] * q[3], real * q[3] + u[2] * q[0] + u[0] * q[2] - u[1] * q[1]};
        const double norm = 1 / sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2] + p[3] * p[3]);
        FOR(i, 4) q[i] = p[i] * norm;
    }
    c->motion += motion, c->damped += lost;
}

void lattice_forces(Lattice *c) {
    elements(c);
    if (c->pairs) contact(c);
    if (c->plates) plates(c);
}

void lattice_steps(Lattice *c, int64_t count) {
    FOR(i, count) {
        if (c->broken || c->dt <= 0) return;
        advance(c);
        move_nodes(c);
        lattice_forces(c);
    }
}
