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

All forces on nodes are the exact slope of the energy in the fibres. Units: the mass density is 1. */

#include <math.h>
#include <stdint.h>

#define FOR(i, n) for (int64_t i = 0; i < (n); i++)
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) < (b) ? (a) : (b))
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
    double *shift, *arm, *length, *radius, *area, *polar, *soft, *triad, *fibre_y, *fibre_z, *fibre_area, *stress, *side, *plastic, *before, *twisted;
    double *table_stress, *table_slope;
    /* pairs of elements that may touch */
    int32_t *first, *second;
    double *pair_shift, *pair_distance;
    double *grip; /* how far friction is stretched at every pair */
    /* for each node: how close it may come to the lower and to the upper plate, or less than -1 if it is fixed to one,
    and how far friction is stretched there */
    double *touch, *plate_grip;
} Lattice;

int64_t lattice_bytes(void) { return (int64_t)sizeof(Lattice); }

static inline double dot(const double *a, const double *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static inline void cross(const double *a, const double *b, double *c) {
    c[0] = a[1] * b[2] - a[2] * b[1], c[1] = a[2] * b[0] - a[0] * b[2], c[2] = a[0] * b[1] - a[1] * b[0];
}
/* Turn a vector with a quaternion */
static inline void turn(const double *q, const double *a, double *b) {
    double u[3] = {q[1], q[2], q[3]}, c[3], d[3];
    cross(u, a, c);
    FOR(i, 3) c[i] += q[0] * a[i];
    cross(u, c, d);
    FOR(i, 3) b[i] = a[i] + 2 * d[i];
}

/* Stress update of all fibres of one cross-section. e0, k2, k3: stretch and curvatures now, p: before. twist: angle per
length. Returns the force n, the moments m2 and m3 and the torque that belong to them, and the work of this step per
length. A fibre also slides against its neighbours if the strut is twisted: the further it is from the middle, the more. */
static inline double section(Lattice *c, int64_t s, int64_t e, double e0, double k2, double k3, double twist, double *n,
                             double *m2, double *m3, double *torque) {
    double *restrict stress = c->stress + FIBRES * s, *restrict plastic = c->plastic + FIBRES * s, *before = c->before + 4 * s;
    double *restrict side = c->side + FIBRES * s;
    const double *restrict y = c->fibre_y, *restrict z = c->fibre_z, *restrict da = c->fibre_area;
    const double r = c->radius[e], p0 = before[0], p2 = before[1], p3 = before[2];
    const double pull = c->youngs * c->soft[2 * e], bend = c->youngs * c->soft[2 * e + 1], rest = pull - bend, middle = 2 * (e0 - p0) / (2 + e0 + p0);
    const double *restrict ts = c->table_stress, *restrict th = c->table_slope, inverse = 1 / c->table_step, step = c->table_step;
    const double shear = c->twists ? c->shear * c->soft[2 * e] : 0, slide = r * (twist - before[3]);
    double sum = 0, sum2 = 0, sum3 = 0, sum4 = 0, work = 0, shortest = 1;
    if (c->rubber) {
        const double c1 = c->c1, c2 = c->c2;
#pragma omp simd reduction(+ : sum, sum2, sum3, work) reduction(min : shortest)
        for (int i = 0; i < FIBRES; i++) {
            const double now = 1 + e0 - r * (y[i] * k2 + z[i] * k3), old = 1 + p0 - r * (y[i] * p2 + z[i] * p3);
            shortest = MIN(shortest, now);
            const double inv = 1 / now, nominal = 2 * (c1 + 2 * c2 * (now * now + 2 * inv - 3)) * (now - inv * inv);
            sum += da[i] * nominal, sum2 -= da[i] * y[i] * nominal, sum3 -= da[i] * z[i] * nominal;
            work += 0.5 * da[i] * (nominal + stress[i]) * (now - old);
            stress[i] = nominal;
        }
    } else {
#pragma omp simd reduction(+ : sum, sum2, sum3, sum4, work) reduction(min : shortest)
        for (int i = 0; i < FIBRES; i++) {
            const double now = 1 + e0 - r * (y[i] * k2 + z[i] * k3), old = 1 + p0 - r * (y[i] * p2 + z[i] * p3);
            shortest = MIN(shortest, now);
            const double far = sqrt(y[i] * y[i] + z[i] * z[i]);
            const double grow = 2 * (now - old) / (now + old), change = bend * grow + rest * middle;
            const double trial = stress[i] + change; /* true stress */
            const double young = MIN(MAX(change * grow / (grow * grow + 1e-300), MIN(pull, bend)), MAX(pull, bend));
            const double push = side[i] + shear * far * slide, size = sqrt(trial * trial + 3 * push * push);
            const double at = plastic[i] * inverse;
            const int32_t row = (int32_t)MIN(at, TABLE - 1);
            const double limit = ts[row] + th[row] * (plastic[i] - row * step), over = size - limit;
            const double a = trial / (size + 1e-300), b = push / (size + 1e-300); /* direction of yielding */
            const double dp = c->yields && over > 0 ? over / (young * a * a + 9 * shear * b * b + th[row]) : 0;
            const double true_stress = trial - young * dp * a, across = push - 3 * shear * dp * b;
            const double nominal = true_stress / now;
            plastic[i] += dp;
            sum += da[i] * nominal, sum2 -= da[i] * y[i] * nominal, sum3 -= da[i] * z[i] * nominal;
            sum4 += da[i] * far * across;
            work += 0.5 * da[i] * ((true_stress + stress[i]) * grow + (across + side[i]) * far * slide);
            stress[i] = true_stress, side[i] = across;
        }
    }
    const double area = c->area[e];
    before[0] = e0, before[1] = k2, before[2] = k3, before[3] = twist;
    c->shortest = MIN(c->shortest, shortest);
    if (!(shortest > 0)) c->broken = 1; /* a fibre was turned inside out */
    *n = sum * area, *m2 = sum2 * area * r, *m3 = sum3 * area * r, *torque = sum4 * area * r;
    return work * area;
}

static void elements(Lattice *c) {
    static const double XI[2] = {0.21132486540518713, 0.7886751345948129};
    double stored = 0, ox = 0, oy = 0, oz = 0;
    FOR(e, c->elements) {
        const int32_t a = c->a[e], b = c->b[e];
        const double *s = c->shift + 3 * e, *t0 = c->triad + 9 * e, l0 = c->length[e];
        const double whole[3] = {c->x[3 * b] - c->x[3 * a] + s[0] * c->new_x, c->x[3 * b + 1] - c->x[3 * a + 1] + s[1] * c->new_y,
                                 c->x[3 * b + 2] - c->x[3 * a + 2] + s[2] * c->new_z}; /* from node to node */
        double arm_a[3], arm_b[3], d[3];
        turn(c->q + 4 * a, c->arm + 6 * e, arm_a), turn(c->q + 4 * b, c->arm + 6 * e + 3, arm_b);
        FOR(i, 3) d[i] = whole[i] + arm_b[i] - arm_a[i];
        double ta[3][3], tb[3][3], e1[3], e2[3], e3[3], mean[3];
        FOR(i, 3) turn(c->q + 4 * a, t0 + 3 * i, ta[i]), turn(c->q + 4 * b, t0 + 3 * i, tb[i]);
        const double l = sqrt(dot(d, d)), inv = 1 / l;
        FOR(i, 3) e1[i] = d[i] * inv, mean[i] = ta[1][i] + tb[1][i];
        const double along = dot(mean, e1);
        FOR(i, 3) e2[i] = mean[i] - along * e1[i];
        const double size = 1 / sqrt(dot(e2, e2));
        FOR(i, 3) e2[i] *= size;
        cross(e1, e2, e3);
        /* slopes of the ends against the straight line */
        const double pa2 = dot(ta[0], e2), pa3 = dot(ta[0], e3), pb2 = dot(tb[0], e2), pb3 = dot(tb[0], e3);
        const double ca = dot(ta[0], e1), cb = dot(tb[0], e1);
        const double e0 = l / l0 - 1 + (2 * (pa2 * pa2 + pa3 * pa3 + pb2 * pb2 + pb3 * pb3) - pa2 * pb2 - pa3 * pb3) / 30;
        double u2[3], u3[3];
        cross(ta[1], tb[1], u2), cross(ta[2], tb[2], u3);
        const double psi = 0.5 * (dot(u2, e1) + dot(u3, e1)); /* twist */
        double sa2 = 0, sa3 = 0, sb2 = 0, sb3 = 0, pull = 0, torque = 0;
        FOR(g, 2) {
            const double wa = 6 * XI[g] - 4, wb = 6 * XI[g] - 2;
            double n, m2, m3, m1;
            stored += 0.5 * l0 * section(c, 2 * e + g, e, e0, (wa * pa2 + wb * pb2) / l0, (wa * pa3 + wb * pb3) / l0, psi / l0, &n, &m2, &m3, &m1);
            pull += 0.5 * n, torque += 0.5 * m1;
            sa2 += 0.5 * wa * m2, sa3 += 0.5 * wa * m3, sb2 += 0.5 * wb * m2, sb3 += 0.5 * wb * m3;
        }
        sa2 += pull * l0 * (4 * pa2 - pb2) / 30, sa3 += pull * l0 * (4 * pa3 - pb3) / 30;
        sb2 += pull * l0 * (4 * pb2 - pa2) / 30, sb3 += pull * l0 * (4 * pb3 - pa3) / 30;
        if (!c->twists) { /* rubber, walls and the older rule: the twist stays elastic */
            torque = c->shear * c->soft[2 * e] * c->polar[e] / l0 * psi;
            stored += 0.5 * torque * psi - c->twisted[e];
            c->twisted[e] = 0.5 * torque * psi;
        }
        /* forces and torques: the slope of the energy */
        const double spin = size * (sa2 * pa3 - sa3 * pa2 + sb2 * pb3 - sb3 * pb2); /* the frame turns around the line */
        const double q2 = (sa2 * ca + sb2 * cb) * inv, q3 = (sa3 * ca + sb3 * cb + spin * along) * inv;
        double fb[3], xa2[3], xa3[3], xb2[3], xb3[3], ya[3], yb[3], ua[3], ub[3], h[3], k[3];
        const double across = dot(u2, e1) + dot(u3, e1);
        FOR(i, 3) fb[i] = -pull * e1[i] + q2 * e2[i] + q3 * e3[i] - 0.5 * torque * (u2[i] + u3[i] - across * e1[i]) * inv;
        cross(ta[0], e2, xa2), cross(ta[0], e3, xa3), cross(tb[0], e2, xb2), cross(tb[0], e3, xb3);
        cross(ta[1], e3, ya), cross(tb[1], e3, yb);
        FOR(i, 3) ua[i] = -sa2 * xa2[i] - sa3 * xa3[i] - spin * ya[i], ub[i] = -sb2 * xb2[i] - sb3 * xb3[i] - spin * yb[i];
        for (int j = 1; j < 3; j++) {
            cross(tb[j], e1, h), cross(ta[j], h, k);
            FOR(i, 3) ua[i] -= 0.5 * torque * k[i];
            cross(ta[j], e1, h), cross(tb[j], h, k);
            FOR(i, 3) ub[i] += 0.5 * torque * k[i];
        }
        cross(arm_a, fb, h), cross(arm_b, fb, k);
        FOR(i, 3) ua[i] -= h[i], ub[i] += k[i];
        FOR(i, 3) c->f[3 * b + i] += fb[i], c->f[3 * a + i] -= fb[i], c->t[3 * a + i] += ua[i], c->t[3 * b + i] += ub[i];
        /* force with which the solid pushes the faces of the cell outwards, times its size */
        ox += fb[0] * whole[0], oy += fb[1] * whole[1], oz += fb[2] * whole[2];
        if (!(l > 0)) c->broken = 1;
    }
    c->stored += stored;
    c->out_x += ox / c->new_x, c->out_y += oy / c->new_y, c->out_z += oz / c->new_z;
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
    double ox = 0, oy = 0, oz = 0, energy = 0, rubbed = 0;
    FOR(n, c->pairs) {
        const int32_t e = c->first[n], h = c->second[n], ea = c->a[e], eb = c->b[e], ha = c->a[h], hb = c->b[h];
        const double *es = c->shift + 3 * e, *hs = c->shift + 3 * h, *m = c->pair_shift + 3 * n;
        const double box[3] = {c->new_x, c->new_y, c->new_z}, grow[3] = {c->new_x - c->old_x, c->new_y - c->old_y, c->new_z - c->old_z};
        double d[3], g[3], w[3];
        FOR(i, 3) {
            d[i] = c->x[3 * eb + i] - c->x[3 * ea + i] + es[i] * box[i];
            g[i] = c->x[3 * hb + i] - c->x[3 * ha + i] + hs[i] * box[i];
            w[i] = c->x[3 * ea + i] - c->x[3 * ha + i] - m[i] * box[i];
        }
        const double reach = c->pair_distance[n];
        double far = 0; /* a quick look first: are the middles near enough? */
        FOR(i, 3) far += (w[i] + 0.5 * (d[i] - g[i])) * (w[i] + 0.5 * (d[i] - g[i]));
        const double most = reach + 0.5 * (sqrt(dot(d, d)) + sqrt(dot(g, g)));
        if (far > most * most) { FOR(i, 3) c->grip[3 * n + i] = 0; continue; }
        double s, u, r[3];
        closest(d, g, w, &s, &u);
        FOR(i, 3) r[i] = w[i] + s * d[i] - u * g[i];
        const double distance = sqrt(dot(r, r)), layer = 0.1 * reach, gap = distance - (reach - layer);
        if (gap >= layer || distance < 1e-12) { FOR(i, 3) c->grip[3 * n + i] = 0; continue; }
        /* the push grows ever faster when the gap closes, as in the engine for plane cells */
        const double wide = MAX(gap, FLOOR * layer), stiff = c->k * layer * layer / (wide * wide);
        double push = c->k * (layer - wide) * layer / wide, held = c->k * layer * (layer * log(layer / wide) - (layer - wide));
        if (gap < wide) {
            const double more = wide - gap;
            held += push * more + 0.5 * stiff * more * more;
            push += stiff * more;
        }
        /* friction: a soft spring along the surface that begins to slide when it exceeds its share of the push */
        double *grip = c->grip + 3 * n, slide[3], normal[3], part = 0;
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
