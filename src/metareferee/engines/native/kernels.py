"""The small programs that run for every element, node and cell in each time step.

They are written in NVIDIA Warp, so the same code runs on ordinary processors and on graphics cards. All
numbers are in double precision. Compression is negative inside this file, as usual for stress tensors.

Many cells can be simulated at once. Each has its own time, time step and size, and `owner` tells which cell
an element or a node belongs to.
"""

from __future__ import annotations

try:
    import warp as wp
except ImportError:  # for example in a web browser
    from metareferee.engines.native import plain as wp  # type: ignore[no-redef]

wp.set_module_options({"enable_backward": False, "fast_math": False})

f64 = wp.float64
V2 = wp.vec2d
V3 = wp.vec3d
V4 = wp.types.vector(length=4, dtype=wp.float64)
M42 = wp.types.matrix(shape=(4, 2), dtype=wp.float64)
M44 = wp.types.matrix(shape=(4, 4), dtype=wp.float64)
M24 = wp.types.matrix(shape=(2, 4), dtype=wp.float64)
"""Corner positions of an element: the first row holds x and the second row holds y."""

ZERO, ONE, TWO, THREE, HALF = f64(0.0), f64(1.0), f64(2.0), f64(3.0), f64(0.5)
GAUSS = f64(0.5773502691896258)
FLOOR = f64(0.3)
"""Below this share of the contact distance, the push grows in a straight line instead of without limit."""


@wp.struct
class Law:
    """Material constants and the settings that belong to the elements."""

    lam: wp.float64
    shear: wp.float64
    rows: wp.int32  # rows of the hardening table, 0 for a material that never yields
    c1: wp.float64
    c2: wp.float64
    bulk: wp.float64
    log_term: wp.float64
    average: wp.float64  # share of the volume change that is taken from the element average
    viscosity: wp.float64  # linear bulk viscosity times the speed of sound (density 1)
    guard: wp.float64  # stiffness of the guard against elements that turn inside out
    guard_start: wp.float64  # corner area, relative to the start, at which the guard begins to act


@wp.struct
class Sums:
    """Totals per cell. `out` is the force with which the solid pushes the cell faces outwards."""

    out: wp.array(dtype=V2)
    stored: wp.array(dtype=wp.float64)  # stress work: elastic and plastic together
    guard: wp.array(dtype=wp.float64)
    viscous: wp.array(dtype=wp.float64)
    motion: wp.array(dtype=wp.float64)
    damped: wp.array(dtype=wp.float64)
    contact: wp.array(dtype=wp.float64)
    rubbed: wp.array(dtype=wp.float64)
    top: wp.array(dtype=wp.float64)
    bottom: wp.array(dtype=wp.float64)
    gap: wp.array(dtype=wp.float64)  # smallest contact gap so far
    broken: wp.array(dtype=wp.int32)  # 1 as soon as an element has turned inside out


# ---- shape functions ----------------------------------------------------


@wp.func
def slope_x(q: int) -> V4:
    """Derivatives of the four shape functions along the first local direction, at integration point q."""
    t = wp.where(q < 2, -GAUSS, GAUSS)
    a, b = f64(0.25) * (ONE - t), f64(0.25) * (ONE + t)
    return V4(-a, a, b, -b)


@wp.func
def slope_y(q: int) -> V4:
    s = wp.where(q == 0 or q == 3, -GAUSS, GAUSS)
    a, b = f64(0.25) * (ONE - s), f64(0.25) * (ONE + s)
    return V4(-a, -b, b, a)


@wp.func
def cross(a: V2, b: V2) -> wp.float64:
    return a[0] * b[1] - a[1] * b[0]


@wp.func
def corners(
    e: int, quads: wp.array(dtype=wp.vec4i), offset: wp.array(dtype=M42), x: wp.array(dtype=V2), size: V2
) -> M24:
    n, s = quads[e], offset[e]
    a, b, c, d = x[n[0]], x[n[1]], x[n[2]], x[n[3]]
    return M24(
        a[0] + s[0, 0] * size[0],
        b[0] + s[1, 0] * size[0],
        c[0] + s[2, 0] * size[0],
        d[0] + s[3, 0] * size[0],
        a[1] + s[0, 1] * size[1],
        b[1] + s[1, 1] * size[1],
        c[1] + s[2, 1] * size[1],
        d[1] + s[3, 1] * size[1],
    )


@wp.func
def corner(p: M24, k: int) -> V2:
    return V2(p[0, k], p[1, k])


# ---- plastic law --------------------------------------------------------


@wp.func
def yield_stress(
    p: wp.float64, rows: int, strain: wp.array(dtype=wp.float64), stress: wp.array(dtype=wp.float64)
) -> wp.float64:
    """Stress at which the material yields after a plastic strain p. Straight lines between the table rows."""
    if p >= strain[rows - 1]:
        return stress[rows - 1]
    k = int(0)
    while p >= strain[k + 1]:
        k += 1
    return stress[k] + (stress[k + 1] - stress[k]) * (p - strain[k]) / (strain[k + 1] - strain[k])


@wp.func
def plastic_step(
    q: wp.float64,
    p: wp.float64,
    g3: wp.float64,
    rows: int,
    strain: wp.array(dtype=wp.float64),
    stress: wp.array(dtype=wp.float64),
) -> wp.float64:
    """Plastic strain that brings the trial stress q back to the yield curve. Exact, row by row of the table."""
    for k in range(rows - 1):
        if p < strain[k + 1] and q - g3 * (strain[k + 1] - p) <= stress[k + 1]:
            slope = (stress[k + 1] - stress[k]) / (strain[k + 1] - strain[k])
            here = stress[k] + slope * (p - strain[k])  # the straight line of this row, continued to the strain p
            return (q - here) / (g3 + slope)
    return (q - stress[rows - 1]) / g3


# ---- guard against elements that turn inside out ------------------------


@wp.struct
class Guard:
    """What the guard adds to one element."""

    fx: V4
    fy: V4
    energy: wp.float64
    stiffness: wp.float64


@wp.func
def guard_force(p: M24, area0: wp.float64, corner0: V4, law: Law) -> Guard:
    """A barrier on the area of each corner triangle. It is zero until a corner has lost most of its area.

    energy = guard * area/4 * (r - 1 - ln r), where r is the corner area divided by the area at which it starts.
    """
    out = Guard()
    for k in range(4):
        n, b = (k + 1) % 4, (k + 3) % 4
        e1, e2 = corner(p, n) - corner(p, k), corner(p, b) - corner(p, k)
        begin = corner0[k] * law.guard_start
        r = cross(e1, e2) / begin
        if r < ONE:
            weight = law.guard * area0 * f64(0.25)
            safe = wp.max(r, f64(1e-6))
            pull = weight * (ONE - ONE / safe) / begin
            d1, d2 = V2(e2[1], -e2[0]) * pull, V2(-e1[1], e1[0]) * pull
            out.fx[n] += d1[0]
            out.fy[n] += d1[1]
            out.fx[b] += d2[0]
            out.fy[b] += d2[1]
            out.fx[k] -= d1[0] + d2[0]
            out.fy[k] -= d1[1] + d2[1]
            longest = wp.max(wp.dot(e1, e1), wp.dot(e2, e2))
            out.energy += weight * (safe - ONE - wp.log(safe))
            out.stiffness += weight * longest / (safe * begin * safe * begin)
    return out


# ---- elements -----------------------------------------------------------


@wp.kernel
def plastic_elements(
    quads: wp.array(dtype=wp.vec4i), offset: wp.array(dtype=M42), owner: wp.array(dtype=wp.int32), area0: wp.array(dtype=wp.float64),
    corner0: wp.array(dtype=V4), x_old: wp.array(dtype=V2), x_new: wp.array(dtype=V2), size_old: wp.array(dtype=V2),
    size_new: wp.array(dtype=V2), dt: wp.array(dtype=wp.float64), law: Law, table_strain: wp.array(dtype=wp.float64),
    table_stress: wp.array(dtype=wp.float64), stress: wp.array2d(dtype=V4), plastic: wp.array2d(dtype=wp.float64),
    resistance: wp.array(dtype=wp.float64), force: wp.array2d(dtype=V3), sums: Sums,
):  # fmt: skip
    """Stress update and corner forces of one element for elastic and plastic materials.

    The strain of the step is measured in the shape halfway through the step, which makes the result independent
    of rigid turning (T. J. R. Hughes and J. Winget, 1980). The forces belong to the shape at the end of the step.
    With the shape halfway through, they would lag behind, and a stressed wall that swings quickly would gain or lose
    energy from nothing.
    """
    e = wp.tid()
    c = owner[e]
    if dt[c] <= ZERO:
        return
    old, new = corners(e, quads, offset, x_old, size_old[c]), corners(e, quads, offset, x_new, size_new[c])
    mid, du = (old + new) * HALF, new - old
    mx, my, ux, uy = mid[0], mid[1], du[0], du[1]
    bx, by = M44(ZERO), M44(ZERO)
    jac, area = V4(ZERO), ZERO
    mean_x, mean_y = V4(ZERO), V4(ZERO)
    for q in range(4):
        nx, ny = slope_x(q), slope_y(q)
        a11, a12, a21, a22 = wp.dot(nx, mx), wp.dot(nx, my), wp.dot(ny, mx), wp.dot(ny, my)
        j = a11 * a22 - a12 * a21
        gx, gy = (nx * a22 - ny * a12) / j, (ny * a11 - nx * a21) / j
        bx[q] = gx
        by[q] = gy
        jac[q] = j
        area += j
        mean_x += gx * j
        mean_y += gy * j
    mean_x, mean_y = mean_x / area, mean_y / area
    swelling = wp.dot(mean_x, ux) + wp.dot(mean_y, uy)  # change of area of the whole element
    viscous = law.viscosity * wp.sqrt(area) * swelling / dt[c]
    g2, share = TWO * law.shear, law.average
    fx, fy = V4(ZERO), V4(ZERO)
    end_x, end_y = V4(ZERO), V4(ZERO)
    work, end_area, end_push, out = ZERO, ZERO, ZERO, V2(ZERO, ZERO)
    for q in range(4):
        gx, gy, j = bx[q], by[q], jac[q]
        lxx, lxy, lyx, lyy = wp.dot(gx, ux), wp.dot(gy, ux), wp.dot(gx, uy), wp.dot(gy, uy)
        swap = share * (swelling - (lxx + lyy)) / THREE  # exchange the point's own volume change for the average
        exx, eyy, ezz, exy = lxx + swap, lyy + swap, swap, HALF * (lxy + lyx)
        # turn the old stress with the material; the exact angle is 2 atan(turn / 2)
        turn = f64(0.25) * (lxy - lyx)
        co, si = (ONE - turn * turn) / (ONE + turn * turn), TWO * turn / (ONE + turn * turn)
        s = stress[e, q]
        oxx = co * co * s[0] + TWO * co * si * s[3] + si * si * s[1]
        oyy = si * si * s[0] - TWO * co * si * s[3] + co * co * s[1]
        oxy = (co * co - si * si) * s[3] + co * si * (s[1] - s[0])
        ozz = s[2]
        # elastic step, then return to the yield curve
        pressure = law.lam * (exx + eyy + ezz)
        sxx, syy, szz = oxx + pressure + g2 * exx, oyy + pressure + g2 * eyy, ozz + pressure + g2 * ezz
        sxy = oxy + g2 * exy
        mean = (sxx + syy + szz) / THREE
        a, b, d = sxx - mean, syy - mean, szz - mean
        if law.rows > 0:
            mises = wp.sqrt(f64(1.5) * (a * a + b * b + d * d + TWO * sxy * sxy))
            if mises > yield_stress(plastic[e, q], law.rows, table_strain, table_stress):
                dp = plastic_step(mises, plastic[e, q], THREE * law.shear, law.rows, table_strain, table_stress)
                keep = ONE - THREE * law.shear * dp / mises
                plastic[e, q] += dp
                a, b, d, sxy = a * keep, b * keep, d * keep, sxy * keep
        stress[e, q] = V4(a + mean, b + mean, d + mean, sxy)
        work += (
            HALF
            * j
            * ((a + mean + s[0]) * exx + (b + mean + s[1]) * eyy + (d + mean + s[2]) * ezz + TWO * (sxy + s[3]) * exy)
        )
        # slopes and area at the end of the step: the shape changes by half of this step after its middle
        hx = gx * (ONE + HALF * lyy) - gy * (HALF * lyx)
        hy = gy * (ONE + HALF * lxx) - gx * (HALF * lxy)
        now = j * ((ONE + HALF * lxx) * (ONE + HALF * lyy) - HALF * lxy * HALF * lyx)
        push = mean + viscous
        own = push * (ONE - share)
        fx += (hx * (a + own) + hy * sxy) * j
        fy += (hx * sxy + hy * (b + own)) * j
        end_x += hx * j
        end_y += hy * j
        end_area += now
        end_push += push * now
        out -= V2((a + push) * now, (b + push) * now)
    fx += end_x * (share * end_push / end_area)
    fy += end_y * (share * end_push / end_area)
    out = wp.cw_div(out, size_new[c])
    finish_element(e, c, new, fx, fy, out, area0[e], corner0[e], law, size_new[c], force, sums)
    wp.atomic_add(sums.stored, c, work)
    wp.atomic_add(sums.viscous, c, HALF * (resistance[e] + viscous) * swelling * area)
    resistance[e] = viscous


@wp.kernel
def rubber_elements(
    quads: wp.array(dtype=wp.vec4i), offset: wp.array(dtype=M42), owner: wp.array(dtype=wp.int32), area0: wp.array(dtype=wp.float64),
    corner0: wp.array(dtype=V4), x_start: wp.array(dtype=V2), size_start: wp.array(dtype=V2), x_old: wp.array(dtype=V2),
    x_new: wp.array(dtype=V2), size_old: wp.array(dtype=V2), size_new: wp.array(dtype=V2), dt: wp.array(dtype=wp.float64), law: Law,
    resistance: wp.array(dtype=wp.float64), force: wp.array2d(dtype=V3), sums: Sums,
):  # fmt: skip
    """Corner forces of one element for rubber-like materials. They follow exactly from a stored energy.

    energy = c1 (I - 3) + c2 (I - 3)^2 - 2 c1 ln J + bulk/2 (J - 1)^2 + log_term/2 (ln J)^2
    I is the sum of the squared stretches and J the change of volume. Most of the volume part uses the average J
    of the element, which avoids locking.
    """
    e = wp.tid()
    c = owner[e]
    if dt[c] <= ZERO:
        return
    begin, new = corners(e, quads, offset, x_start, size_start[c]), corners(e, quads, offset, x_new, size_new[c])
    old = corners(e, quads, offset, x_old, size_old[c])
    area = HALF * cross(corner(new, 2) - corner(new, 0), corner(new, 3) - corner(new, 1))
    before = HALF * cross(corner(old, 2) - corner(old, 0), corner(old, 3) - corner(old, 1))
    swelling = TWO * (area - before) / (area + before)
    viscous = law.viscosity * wp.sqrt(wp.abs(area)) * swelling / dt[c]
    average = wp.max(area / area0[e], f64(1e-6))
    share = law.average
    mean_push = share * volume_push(average, law) + viscous
    bx, by, x, y = begin[0], begin[1], new[0], new[1]
    fx, fy = V4(ZERO), V4(ZERO)
    energy, out = share * area0[e] * volume_energy(average, law), V2(ZERO, ZERO)
    for q in range(4):
        nx, ny = slope_x(q), slope_y(q)
        a11, a12, a21, a22 = wp.dot(nx, bx), wp.dot(nx, by), wp.dot(ny, bx), wp.dot(ny, by)
        j0 = a11 * a22 - a12 * a21
        gx, gy = (nx * a22 - ny * a12) / j0, (ny * a11 - nx * a21) / j0
        f11, f12, f21, f22 = wp.dot(gx, x), wp.dot(gy, x), wp.dot(gx, y), wp.dot(gy, y)
        change = wp.max(f11 * f22 - f12 * f21, f64(1e-6))
        stretch = f11 * f11 + f12 * f12 + f21 * f21 + f22 * f22 - TWO  # I - 3, with no stretch out of the plane
        shape = TWO * (law.c1 + TWO * law.c2 * stretch)
        push = mean_push + (ONE - share) * volume_push(change, law)
        p11, p12 = shape * f11 + push * f22, shape * f12 - push * f21
        p21, p22 = shape * f21 - push * f12, shape * f22 + push * f11
        fx += (gx * p11 + gy * p12) * j0
        fy += (gx * p21 + gy * p22) * j0
        out -= V2((p11 * f11 + p12 * f12) * j0, (p21 * f21 + p22 * f22) * j0)
        energy += j0 * (law.c1 * stretch + law.c2 * stretch * stretch + (ONE - share) * volume_energy(change, law))
    out = wp.cw_div(out, size_new[c])
    finish_element(e, c, new, fx, fy, out, area0[e], corner0[e], law, size_new[c], force, sums)
    wp.atomic_add(sums.stored, c, energy)
    wp.atomic_add(sums.viscous, c, HALF * (resistance[e] + viscous) * (area - before))
    resistance[e] = viscous


@wp.func
def volume_push(j: wp.float64, law: Law) -> wp.float64:
    """Derivative of the volume part of the energy."""
    return -TWO * law.c1 / j + law.bulk * (j - ONE) + law.log_term * wp.log(j) / j


@wp.func
def volume_energy(j: wp.float64, law: Law) -> wp.float64:
    return (
        -TWO * law.c1 * wp.log(j)
        + HALF * law.bulk * (j - ONE) * (j - ONE)
        + HALF * law.log_term * wp.log(j) * wp.log(j)
    )


@wp.func
def finish_element(
    e: int,
    c: int,
    p: M24,
    fx: V4,
    fy: V4,
    out: V2,
    area0: wp.float64,
    corner0: V4,
    law: Law,
    size: V2,
    force: wp.array2d(dtype=V3),
    sums: Sums,
):
    """Add the guard and store the corner forces together with a stiffness that keeps the motion stable."""
    smallest = f64(1.0)
    for k in range(4):
        area = cross(corner(p, (k + 1) % 4) - corner(p, k), corner(p, (k + 3) % 4) - corner(p, k))
        smallest = wp.min(smallest, area / corner0[k])
    if smallest <= ZERO:
        sums.broken[c] = 1
    stiffness = f64(0.0)
    if law.guard > ZERO and smallest < law.guard_start:
        extra = guard_force(p, area0, corner0, law)
        fx += extra.fx
        fy += extra.fy
        out -= wp.cw_div(V2(wp.dot(extra.fx, p[0]), wp.dot(extra.fy, p[1])), size)
        stiffness = extra.stiffness
        wp.atomic_add(sums.guard, c, extra.energy)
    for k in range(4):
        force[e, k] = V3(fx[k], fy[k], stiffness)
    wp.atomic_add(sums.out, c, out)


@wp.kernel
def element_size(
    quads: wp.array(dtype=wp.vec4i), offset: wp.array(dtype=M42), owner: wp.array(dtype=wp.int32), x: wp.array(dtype=V2),
    size: wp.array(dtype=V2), length: wp.array(dtype=wp.float64), shortest: wp.array(dtype=wp.float64),
):  # fmt: skip
    """A length that limits the time step: sound must not cross it faster than the calculation.

    The highest frequency w of an element obeys w^2 <= 4 c^2 / L^2 with L^2 = area / sum(J |grad N|^2). This bound
    follows from the strain matrix (D. P. Flanagan and T. Belytschko, 1984). Unlike a plain edge length it also
    notices a corner that is nearly flat. For a square with the side h it gives L = 0.61 h.
    """
    e = wp.tid()
    p = corners(e, quads, offset, x, size[owner[e]])
    area, total = f64(0.0), f64(0.0)
    for q in range(4):
        nx, ny = slope_x(q), slope_y(q)
        a11, a12, a21, a22 = wp.dot(nx, p[0]), wp.dot(nx, p[1]), wp.dot(ny, p[0]), wp.dot(ny, p[1])
        j = wp.max(a11 * a22 - a12 * a21, f64(1e-30))
        gx, gy = nx * a22 - ny * a12, ny * a11 - nx * a21
        total += (wp.dot(gx, gx) + wp.dot(gy, gy)) / j
        area += j
    length[e] = wp.sqrt(area / total)
    wp.atomic_min(shortest, owner[e], length[e])


@wp.kernel
def element_mass(area0: wp.array(dtype=wp.float64), owner: wp.array(dtype=wp.int32), length: wp.array(dtype=wp.float64),
                 limit: wp.array(dtype=wp.float64), mass: wp.array(dtype=wp.float64), added: wp.array(dtype=wp.float64)):  # fmt: skip
    """Elements that are shorter than the limit get more mass, so that they do not slow down the whole cell."""
    e = wp.tid()
    c = owner[e]
    ratio = limit[c] / wp.max(length[e], f64(1e-3) * limit[c])
    mass[e] = area0[e] * wp.max(ONE, ratio * ratio)
    wp.atomic_add(added, c, mass[e] - area0[e])


# ---- nodes --------------------------------------------------------------


@wp.kernel
def gather_force(first: wp.array(dtype=wp.int32), corner: wp.array(dtype=wp.int32), force: wp.array2d(dtype=V3),
                 f: wp.array(dtype=V2), stiffness: wp.array(dtype=wp.float64)):  # fmt: skip
    """Add up the corner forces at each node in a fixed order, which makes every run repeatable."""
    i = wp.tid()
    total = V3(ZERO, ZERO, ZERO)
    for k in range(first[i], first[i + 1]):
        total += force[corner[k] // 4, corner[k] % 4]
    f[i] = V2(-total[0], -total[1])
    stiffness[i] = total[2]


@wp.kernel
def gather_mass(first: wp.array(dtype=wp.int32), corner: wp.array(dtype=wp.int32), element: wp.array(dtype=wp.float64),
                mass: wp.array(dtype=wp.float64)):  # fmt: skip
    i = wp.tid()
    total = ZERO
    for k in range(first[i], first[i + 1]):
        total += element[corner[k] // 4]
    mass[i] = total * f64(0.25)


# ---- contact ------------------------------------------------------------


@wp.func
def push_away(gap: wp.float64, distance: wp.float64, k: wp.float64) -> V3:
    """Force, stiffness and energy of the push between two surfaces that are closer than `distance`.

    The push starts at zero and grows ever faster when the gap closes: k (distance - gap) distance / gap.
    """
    if gap >= distance:
        return V3(ZERO, ZERO, ZERO)
    g = wp.max(gap, FLOOR * distance)
    force = k * (distance - g) * distance / g
    stiffness = k * distance * distance / (g * g)
    energy = k * distance * (distance * wp.log(distance / g) - (distance - g))
    if gap < g:
        more = g - gap
        energy += force * more + HALF * stiffness * more * more
        force += stiffness * more
    return V3(force, stiffness, energy)


@wp.struct
class Touch:
    """Settings of the contact."""

    distance: wp.array(dtype=wp.float64)  # per cell
    k: wp.float64
    friction: wp.float64
    plate_friction: wp.float64


@wp.func
def segment_vector(
    s: int, segment: wp.array(dtype=wp.vec2i), shift: wp.array(dtype=wp.vec4d), x: wp.array(dtype=V2), size: V2
) -> V2:
    """From the start to the end of a segment. The solid lies to its left."""
    h = shift[s]
    return x[segment[s][1]] - x[segment[s][0]] + V2((h[2] - h[0]) * size[0], (h[3] - h[1]) * size[1])


@wp.func
def outward(side: V2) -> V2:
    """Unit vector at right angles to a segment that points out of the solid."""
    return wp.normalize(V2(side[1], -side[0]))


@wp.func
def squeezed_edge(
    i: int, s: int, p: V2, side: V2, segment: wp.array(dtype=wp.vec2i), beside: wp.array(dtype=wp.vec2i),
    segment_shift: wp.array(dtype=wp.vec4d), x: wp.array(dtype=V2), size: V2, distance: wp.float64,
) -> V2:  # fmt: skip
    """The length of the edge between a node and the next segment but one, and the end (1 or 2) at which it lies.

    A node and this segment only touch in a tight fold. The edge between them can be squeezed until it is shorter than
    the distance at which surfaces begin to push. Then the push must begin at the length of this edge, or it would jump
    on and off while the fold opens and closes, and would create energy.
    """
    before, after = beside[s][0], beside[s][1]
    if before >= 0 and segment[before][0] == i:
        edge = segment_vector(before, segment, segment_shift, x, size)
        if wp.length(edge + p) < f64(1e-6) * distance:
            return V2(wp.length(p), ONE)
    if after >= 0 and segment[after][1] == i:
        q = p - side
        edge = segment_vector(after, segment, segment_shift, x, size)
        if wp.length(edge - q) < f64(1e-6) * distance:
            return V2(wp.length(q), TWO)
    return V2(distance, ZERO)


@wp.kernel
def contact(
    nodes: wp.array(dtype=wp.int32), owner: wp.array(dtype=wp.int32), count: wp.array(dtype=wp.int32), near: wp.array2d(dtype=wp.int32),
    near_shift: wp.array2d(dtype=V2), segment: wp.array(dtype=wp.vec2i), segment_shift: wp.array(dtype=wp.vec4d),
    segment_beside: wp.array(dtype=wp.vec2i), x_old: wp.array(dtype=V2), x_new: wp.array(dtype=V2), size_old: wp.array(dtype=V2),
    size_new: wp.array(dtype=V2), dt: wp.array(dtype=wp.float64), plates: wp.array(dtype=wp.int32), free: wp.array(dtype=V2), touch: Touch,
    partner: wp.array(dtype=wp.vec4i), slip: wp.array(dtype=V4), plate_slip: wp.array(dtype=wp.float64), f: wp.array(dtype=V2),
    stiffness: wp.array(dtype=wp.float64), sums: Sums,
):  # fmt: skip
    """Every node on a free edge is pushed away from the edge segments nearby, and friction resists sliding.

    A node in a narrow slit touches both sides, so all touching segments push. Along one smooth surface only the
    nearest segment counts: neighbours that point almost the same way are weighted down to zero.
    """
    k = wp.tid()
    i = nodes[k]
    c = owner[i]
    if dt[c] <= ZERO:
        return
    size, d0, x = size_new[c], f64(touch.distance[c]), x_new[i]
    kt = HALF * touch.k
    found = int(0)
    ids, gaps, ats = wp.vec4i(-1, -1, -1, -1), V4(d0, d0, d0, d0), V4(ZERO)
    far, ends = V4(d0, d0, d0, d0), V4(ZERO)
    nx, ny = V4(ZERO), V4(ZERO)
    for j in range(count[k]):
        s, shift = near[k, j], near_shift[k, j]
        h = segment_shift[s]
        a = x_new[segment[s][0]] + V2((h[0] + shift[0]) * size[0], (h[1] + shift[1]) * size[1])
        side = segment_vector(s, segment, segment_shift, x_new, size)
        p = x - a
        u = wp.dot(p, side) / wp.dot(side, side)
        before, after = segment_beside[s][0], segment_beside[s][1]
        if u <= ZERO and before >= 0:
            continue  # the corner belongs to the segment that ends there
        u = wp.clamp(u, ZERO, ONE)
        r = p - side * u
        g = wp.length(r)
        if g >= d0 or found >= 4:
            continue
        edge = squeezed_edge(i, s, p, side, segment, segment_beside, segment_shift, x_new, size, d0)
        if edge[0] >= d0:
            edge = V2(d0, ZERO)
        if g >= edge[0]:
            continue
        # a node behind the surface belongs to the same wall, for example near a sharp edge
        direction = outward(side)
        if u >= ONE and after >= 0:
            next_side = segment_vector(after, segment, segment_shift, x_new, size)
            if wp.dot(r, next_side) > ZERO:
                continue  # it lies above the next segment
            direction = direction + outward(next_side)
        if wp.dot(r, direction) <= ZERO:
            continue
        ids[found] = j
        far[found] = edge[0]
        ends[found] = edge[1]
        gaps[found] = g
        ats[found] = u
        nx[found] = r[0] / g
        ny[found] = r[1] / g
        found += 1
    old_partner, old_slip = partner[k], slip[k]
    new_partner, new_slip = wp.vec4i(-1, -1, -1, -1), V4(ZERO)
    for m in range(found):
        t, move = near[k, ids[m]], near_shift[k, ids[m]]
        gap, at, n = gaps[m], ats[m], V2(nx[m], ny[m])
        previous, following = segment_beside[t][0], segment_beside[t][1]
        weight = f64(1.0)
        for q in range(found):
            if q != m and (gaps[q] < gap or (gaps[q] == gap and q < m)):
                other = near[k, ids[q]]
                if other == previous or other == following:
                    weight = wp.min(weight, wp.clamp(TWO * (ONE - n[0] * nx[q] - n[1] * ny[q]), ZERO, ONE))
        if weight <= ZERO:
            continue
        push = push_away(gap, far[m], touch.k) * weight
        ia, ib = segment[t][0], segment[t][1]
        w = segment_shift[t]
        if ends[m] > ZERO:  # the energy also depends on the length of the edge between both, which gives a small pull
            to, there = ia, V2((w[0] + move[0]) * size[0], (w[1] + move[1]) * size[1])
            if ends[m] > ONE:
                to, there = ib, V2((w[2] + move[0]) * size[0], (w[3] + move[1]) * size[1])
            way = x_new[to] + there - x_new[i]
            pull = way * ((TWO * push[2] + push[0] * gap) / (far[m] * far[m]))
            wp.atomic_add(f, i, pull)
            wp.atomic_sub(f, to, pull)
            wp.atomic_sub(sums.out, c, wp.cw_div(V2(pull[0] * way[0], pull[1] * way[1]), size))
        grow = size - size_old[c]
        da = x_new[ia] - x_old[ia] + V2((w[0] + move[0]) * grow[0], (w[1] + move[1]) * grow[1])
        db = x_new[ib] - x_old[ib] + V2((w[2] + move[0]) * grow[0], (w[3] + move[1]) * grow[1])
        tangent = V2(-n[1], n[0])
        moved = f64(wp.dot(x_new[i] - x_old[i] - da * (ONE - at) - db * at, tangent))
        for q in range(
            4
        ):  # friction remembers how far it was stretched, also when the node slides on to the next segment
            earlier = old_partner[q]
            if earlier == t or (earlier >= 0 and (earlier == previous or earlier == following)):
                moved += old_slip[q]
                old_partner[q] = -1
                break
        rubbing = rub(moved, touch.friction * push[0], kt)
        drag = rubbing[0]
        new_partner[m] = t
        new_slip[m] = drag / kt
        total = n * push[0] - tangent * drag
        stiff = push[1] + kt * weight
        wp.atomic_add(f, i, total)
        wp.atomic_add(stiffness, i, stiff)
        wp.atomic_sub(f, ia, total * (ONE - at))
        wp.atomic_sub(f, ib, total * at)
        wp.atomic_add(stiffness, ia, stiff * (ONE - at))
        wp.atomic_add(stiffness, ib, stiff * at)
        wp.atomic_add(sums.out, c, wp.cw_div(V2(total[0] * n[0], total[1] * n[1]) * gap, size))
        wp.atomic_add(sums.contact, c, push[2] + HALF * drag * drag / kt)
        wp.atomic_add(sums.rubbed, c, rubbing[1])
        wp.atomic_min(sums.gap, c, gap / d0)
    partner[k] = new_partner
    slip[k] = new_slip
    if plates[c] == 1 and free[i][1] > ZERO:
        height = x[1]
        room = wp.min(height, size[1] - height)
        stretch = f64(0.0)
        if room < d0:
            press = push_away(room, d0, touch.k)
            scrape = rub(plate_slip[k] + x_new[i][0] - x_old[i][0], touch.plate_friction * press[0], kt)
            stretch = scrape[0] / kt
            wp.atomic_add(stiffness, i, press[1] + kt)
            wp.atomic_add(sums.out, c, V2(ZERO, press[0] * room / size[1]))
            if height < HALF * size[1]:
                wp.atomic_add(f, i, V2(-scrape[0], press[0]))
                wp.atomic_add(sums.bottom, c, press[0])
            else:
                wp.atomic_add(f, i, V2(-scrape[0], -press[0]))
                wp.atomic_add(sums.top, c, press[0])
            wp.atomic_add(sums.contact, c, press[2] + HALF * scrape[0] * scrape[0] / kt)
            wp.atomic_add(sums.rubbed, c, scrape[1])
            wp.atomic_min(sums.gap, c, room / d0)
        plate_slip[k] = stretch


@wp.func
def rub(slip: wp.float64, most: wp.float64, kt: wp.float64) -> V2:
    """Friction as a spring that begins to slide at `most`. Returns the drag and the energy lost by sliding."""
    drag = kt * slip
    size = wp.abs(drag)
    if size > most:
        return V2(wp.sign(drag) * most, most * (size - most) / kt)
    return V2(drag, ZERO)


# ---- motion -------------------------------------------------------------


@wp.struct
class Clock:
    """State of each cell between two time steps."""

    time: wp.array(dtype=wp.float64)
    duration: wp.array(dtype=wp.float64)
    dt: wp.array(dtype=wp.float64)
    strain_max: wp.array(dtype=wp.float64)
    slow_strain: wp.array(dtype=wp.float64)  # up to this strain, the cell is squeezed slowly
    slow_speed: wp.array(dtype=wp.float64)  # strain per time
    slow_ramp: wp.array(dtype=wp.float64)  # time in which this speed is reached
    slow_end: wp.array(dtype=wp.float64)  # time at which the slow part ends
    # tests with several cycles: after the first loading, each way down or up is one leg
    leg_from: wp.array(dtype=wp.float64)  # strain at which the leg begins
    leg_to: wp.array(dtype=wp.float64)
    leg_start: wp.array(dtype=wp.float64)  # time at which it begins
    leg_time: wp.array(dtype=wp.float64)  # how long it takes; 0 during the first loading
    size_start: wp.array(dtype=V2)
    size_old: wp.array(dtype=V2)
    size_new: wp.array(dtype=V2)
    side_free: wp.array(dtype=wp.int32)
    side_mass: wp.array(dtype=wp.float64)
    side_speed: wp.array(dtype=wp.float64)
    side_damping: wp.array(dtype=wp.float64)
    side_lost: wp.array(dtype=wp.float64)
    drop: wp.array(dtype=wp.float64)  # how far the cell was squeezed in the last step
    last_out: wp.array(dtype=wp.float64)
    work: wp.array(dtype=wp.float64)
    mean_out: wp.array(dtype=V2)  # sums since the last sample, for averages
    mean_width: wp.array(dtype=wp.float64)
    mean_strain: wp.array(dtype=wp.float64)
    mean_top: wp.array(dtype=wp.float64)
    mean_bottom: wp.array(dtype=wp.float64)
    steps: wp.array(dtype=wp.int32)


@wp.func
def smooth(t: wp.float64) -> wp.float64:
    """Rises from 0 to 1 without a jump in speed or acceleration at either end."""
    s = wp.clamp(t, ZERO, ONE)
    return s * s * s * (f64(10.0) - f64(15.0) * s + f64(6.0) * s * s)


@wp.func
def loading_curve(clock: Clock, c: int, t: wp.float64) -> wp.float64:
    """Average strain at the time t. First comes a slow part with an even speed, if the cell needs one."""
    if clock.leg_time[c] > ZERO:
        share = smooth((t - clock.leg_start[c]) / clock.leg_time[c])
        return clock.leg_from[c] + (clock.leg_to[c] - clock.leg_from[c]) * share
    if t < clock.slow_end[c]:
        s = wp.min(t / clock.slow_ramp[c], ONE)
        begun = clock.slow_ramp[c] * s * s * s * (ONE - HALF * s)  # the speed rises like 3 s^2 - 2 s^3
        return clock.slow_speed[c] * (begun + wp.max(t - clock.slow_ramp[c], ZERO))
    later, rest = t - clock.slow_end[c], clock.duration[c] - clock.slow_end[c]
    even = clock.slow_strain[c] + clock.slow_speed[c] * wp.min(later, rest)
    whole = clock.slow_strain[c] + clock.slow_speed[c] * rest
    return even + (clock.strain_max[c] - whole) * smooth(later / rest)


@wp.kernel
def advance_cells(clock: Clock, sums: Sums, rubber: int):
    """Move the walls of each cell: the height follows the loading curve, the width follows the push sideways."""
    c = wp.tid()
    if sums.broken[c] == 1:
        clock.dt[c] = ZERO  # an element has turned inside out, so this cell stays as it is
    dt = clock.dt[c]
    if dt <= ZERO:
        return
    out, size = sums.out[c], clock.size_new[c]
    clock.work[c] += HALF * (clock.last_out[c] + out[1]) * clock.drop[c]
    clock.last_out[c] = out[1]
    clock.mean_out[c] += out
    clock.mean_strain[c] += ONE - size[1] / clock.size_start[c][1]
    clock.mean_width[c] += size[0]
    clock.mean_top[c] += sums.top[c]
    clock.mean_bottom[c] += sums.bottom[c]
    clock.steps[c] += 1
    clock.time[c] += dt
    height = clock.size_start[c][1] * (ONE - loading_curve(clock, c, clock.time[c]))
    width = size[0]
    if clock.side_free[c] == 1:
        a = HALF * clock.side_damping[c] * dt
        speed = ((ONE - a) * clock.side_speed[c] + dt * out[0] / clock.side_mass[c]) / (ONE + a)
        clock.side_speed[c] = speed
        clock.side_lost[c] += clock.side_damping[c] * clock.side_mass[c] * speed * speed * dt
        width += dt * speed
    clock.drop[c] = size[1] - height
    clock.size_old[c] = size
    clock.size_new[c] = V2(width, height)
    # these totals are added up anew in every step
    sums.out[c] = V2(ZERO, ZERO)
    sums.top[c] = ZERO
    sums.bottom[c] = ZERO
    sums.guard[c] = ZERO
    sums.contact[c] = ZERO
    sums.motion[c] = ZERO
    if rubber == 1:
        sums.stored[c] = ZERO


@wp.kernel
def move_nodes(
    owner: wp.array(dtype=wp.int32), free: wp.array(dtype=V2), side: wp.array(dtype=wp.int32), mass: wp.array(dtype=wp.float64),
    stiffness: wp.array(dtype=wp.float64), f: wp.array(dtype=V2), clock: Clock, damping: wp.array(dtype=wp.float64),
    inertia: wp.array(dtype=wp.float64), x_old: wp.array(dtype=V2), x_new: wp.array(dtype=V2), v: wp.array(dtype=V2), sums: Sums,
):  # fmt: skip
    """Every node moves evenly with its cell. On top of that it has its own speed v, which the forces change.

    Contact and guard springs can become stiffer than the time step allows. A node on such a spring gets more
    inertia, which keeps the motion stable and changes nothing when the forces are in balance. When the inertia
    grows, the node keeps its momentum; when it shrinks, the node keeps its speed. Both can only remove energy
    of motion, and the loss is counted as damping. In this account, the force does its work over half of the way
    before the change of speed and half of the way after it.
    """
    i = wp.tid()
    c = owner[i]
    dt = clock.dt[c]
    if dt <= ZERO:
        return
    if side[i] == 1:
        wp.atomic_add(sums.top, c, f[i][1])
    if side[i] == -1:
        wp.atomic_sub(sums.bottom, c, f[i][1])
    before = inertia[i]
    needed = wp.max(mass[i], f64(4.0) * dt * dt * stiffness[i])
    now = wp.max(needed, f64(0.98) * before)  # shrinks slowly, so that a flickering contact costs little
    inertia[i] = now
    a = HALF * damping[c] * dt
    begin = v[i] * wp.min(ONE, before / now)
    speed = wp.cw_mul((begin * (ONE - a) + f[i] * (dt / now)) / (ONE + a), free[i])
    middle = (begin + speed) * HALF
    lost = HALF * (before * wp.dot(v[i], v[i]) - now * wp.dot(begin, begin) + dt * wp.dot(f[i], v[i] - begin))
    lost += damping[c] * now * wp.dot(middle, middle) * dt
    v[i] = speed
    ratio = wp.cw_div(clock.size_new[c], clock.size_old[c])
    x = x_new[i]
    x_old[i] = x
    x_new[i] = wp.cw_mul(x, ratio) + wp.cw_mul(speed, V2(ONE, ONE) + ratio) * (HALF * dt)
    wp.atomic_add(sums.motion, c, HALF * now * wp.dot(speed, speed))
    wp.atomic_add(sums.damped, c, lost)
