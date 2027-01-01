"""The second computation of the paper (Section 7): the statements below, for every I* in [0.250875,0.25088]. The
paper deduces from them that there is only one nonconstant orbit (Proposition 13). Exact arithmetic,
with the intervals of check_critical.py.

    python check_unique.py              the last line is VERIFIED; otherwise the program stops with an error

The program follows the curve Gamma of the paper. This is the unstable curve of the fixed point (C,C,g0) of the map
(c,c',gamma) -> (c',c'',gamma') in (26), on the side of the labels below C; c1 in the program is c'. Coordinates: eta
= C-c', xi = C-c, and gamma/g0 = 1+z with z = (C-1/2)eta/g0 - th. So th is theta/g0 for the theta of (32), and 0 <= th
<= xi eta/g0. The slope is pi = dc/dc'. The start values of eta go from eta_1 to eta_2 of the paper. After 8 steps the
label c is t, and c' is -Q(t).

 (33) The bounds for xi/eta and pi near the fixed point, on the curve up to its first point with eta = eta_2.
      eta_2 is above the image of eta_1, so the start values cover a full period of the curve.
      pi is positive and finite in all the steps. t goes down from above 0.55 to between -4/25 and 4/25. Q > 0.
 (i)  Q(0.378) < 0.378.
 (ii) Q(Q(t)) < t for 4/25 <= t <= 3/10.
 (iii) pi(t) pi(Q(t)) < 1, that is, (Q o Q)'(t) > 1, for 3/10 <= t <= 0.378.
      In (ii) and (iii) Q(t) is in the range of t.
The printed intervals are rounded outwards and the margins down.
"""

from check_critical import C0_HI, C0_LO, F, HALF, HI, I, LO, N, QUARTER, Z, fixed_points, low, need, q, w

MID = q((LO + HI) / 2)  # the middle of the interval for I*
J = q(LO).hull(q(HI)) - MID  # the interval for I*-MID


class T:
    """a function of I*: for every j = I*-MID its value is m' + d' j for some m' in the interval m and some d' in the
    interval d, which may depend on j. In s+o, s-o and s*o a number or an interval o stands for T(o), a function with
    all its values in o"""

    __slots__ = ("m", "d")

    def __init__(s, m, d=0):
        s.m = q(m)
        s.d = q(d)

    def all(s):
        """interval of all the values"""
        return s.m + s.d * J

    def __add__(s, o):
        o = as_T(o)
        return T(s.m + o.m, s.d + o.d)

    def __neg__(s):
        return T(-s.m, -s.d)

    def __sub__(s, o):
        return s + -as_T(o)

    def __rsub__(s, o):
        return -s + o

    def __mul__(s, o):
        """x y = m m' + (d y + m d') j for x = m + d j and y = m' + d' j"""
        o = as_T(o)
        return T(s.m * o.m, s.d * o.all() + s.m * o.d)

    __radd__, __rmul__ = __add__, __mul__

    def inv(s):
        """1/x = 1/m - (d/(m x)) j for x = m + d j"""
        r = s.m.inv()
        return T(r, -(s.d * (r * s.all().inv())))

    def sqrt(s):
        """x^(1/2) = m^(1/2) + (d/(m^(1/2)+x^(1/2))) j for x = m + d j"""
        r = s.m.sqrt()
        return T(r, s.d * (r + s.all().sqrt()).inv())


def as_T(o):
    """o itself if it is a function of I*, or T(o) for a number or an interval o"""
    return o if isinstance(o, T) else T(o)


def constants(x):
    """for I* = x: C, u0 = 1/g0, C_2g0 = C/(2 g0), k = (C-1/2)/g0 and rho2 = rho^2. C_2g0 and k are not computed from
    C and u0 where they are needed, because near_C() works with intervals, and products of intervals would be
    wider."""
    C, s, rho = fixed_points(x)[0]
    u0 = 2 * rho * s.inv()  # g0 = b(C)/rho and b(C) = s/2
    return C, u0, C * u0 * HALF, (C - HALF) * u0, rho * rho


def next_eta(K, xi, eta, z, ga, c1):
    """C-c'' by (26) at the point with C-c = xi, C-c' = eta, c' = c1, gamma/g0 = ga = 1+z. The terms of (26) that do
    not vanish at the fixed point cancel by (25), C+1/2 = C/(2 g0) - (C-1/2) rho^2, and by rho^2 = w(C)/g0^2. This
    leaves
      (1+z)^2 (C-c'') = z ((C+1/2)(2+z) - C/(2 g0)) + eta ((1+z)/(2 g0) + (C-1/2)(C+c')/(4 g0^2)) - xi w(c')/g0^2.
    It is linear in (xi,eta,z) for given ga and c1. The arguments are functions T or intervals."""
    C, u0, C_2g0, _, _ = K
    g = ga.inv()
    return (
        z * ((C + HALF) * (1 + ga) - C_2g0)
        + eta * (ga * u0 * HALF + (C - HALF) * (C + c1) * (u0 * u0) * QUARTER)
        - xi * w(c1) * (u0 * u0)
    ) * (g * g)


def step(K, xi, eta, th):
    """the next eta and th; the next xi is eta. By the same two identities and Lam-C^2 = p0+g0 = g0 (1+rho^2), also in
    (25), the next th is (eta/g0) (C-c'' - (eta/(4 g0) + (C+1/2) z)/(1+z)) + rho^2 th/(1+z)."""
    C, u0, _, k, rho2 = K
    z = k * eta - th
    ga = 1 + z
    g = ga.inv()
    eta1 = next_eta(K, xi, eta, z, ga, C - eta)
    return eta1, eta * u0 * (eta1 - (eta * u0 * QUARTER + (C + HALF) * z) * g) + rho2 * th * g


def slope(c, c1, gamma, pi):
    """the next pi, by (31) and (27), at the point (c,c',gamma) with the slope pi (intervals).
    inv() stops the program if the denominator is not positive, so pi stays positive and finite."""
    u = gamma.inv()
    a = HALF - c
    v = w(c1)
    tau = u * HALF - a * c1 * u * u - 2 * a * a * v * u * u * u
    return (tau - v * u * u * pi).inv()


def near_C(K, eta2):
    """(33): intervals for xi/eta and for pi on the curve up to its first point with eta = eta2. The start intervals
    hold near the fixed point, because lambda > 2, and need() shows that a step keeps them. The constants K are
    intervals."""
    C, u0, _, k, _ = K
    eta = I(0, eta2.r)
    r, pi = I(0, N), I(0, N // 2)  # xi/eta in [0,1] and pi in [0,1/2]
    for _ in range(12):
        xi = r * eta
        z1 = k - I(0, (xi * u0).r)  # z/eta = k - th/eta, where 0 <= th/eta <= xi/g0 by (32)
        ga = 1 + z1 * eta
        c1 = C - eta
        pi = slope(C - xi, c1, ga * u0.inv(), pi)
        # The formula of next_eta() is linear, so (xi/eta, 1, z/eta) gives (C-c'')/eta. Its inverse is the next
        # xi/eta.
        r = next_eta(K, r, 1, z1, ga, c1).inv()
        need(0 < r < 1 and 0 < pi < F(1, 2), "bounds near C")
    need(F("0.17127") < r < F("0.17132") and F("0.17125") < pi < F("0.17134"), "(33)")
    return r, pi


def orbits(x, starts, n):
    """for I* = x: the bounds of near_C(); for each start value of eta: t and Q after n steps; for each cell between
    two of them: intervals for t and pi"""
    K = constants(x)
    C, u0, _, k, _ = K
    g0 = u0.all().inv()
    r, pi = near_C([v.all() for v in K], starts[-1])
    points, ends = [], []
    for e in starts:
        xi, eta, th = T(r * e), T(e), T(I(0, (r * e * e * u0.all()).r))  # 0 <= th <= xi eta/g0, (32)
        row = []
        for _ in range(n):  # intervals for c, c', gamma
            row.append((C.all() - xi.all(), C.all() - eta.all(), (1 + k * eta - th).all() * g0))
            xi, (eta, th) = eta, step(K, xi, eta, th)
        points.append(row)
        ends.append((C - xi, eta - C))
    cells = []
    for i in range(len(starts) - 1):
        p = pi
        for (c, c1, gamma), (d, d1, delta) in zip(points[i], points[i + 1]):
            # In the cell c and c' are between their two end values. gamma is a concave function of c' with the slope
            # 1/2-c: it is at least the smaller end value, and at most (width of c)(width of c') above the larger one.
            c, c1, gamma = c.hull(d), c1.hull(d1), gamma.hull(delta)
            p = slope(c, c1, gamma + I(0, c.r - c.l) * I(0, c1.r - c1.l), p)
        cells.append((ends[i][0].all().hull(ends[i + 1][0].all()), p))
    return ends, cells, r, pi


def test_slope():
    """a test of slope(), not a step of the proof: at I* = MID and in very short cells, pi is (t_0-t_1)/(Q_1-Q_0)"""
    for k in range(10, 60):
        e = q(k, 10**13)
        (a, b), [(t, p)], _, _ = orbits(T(MID), [e, e * q(10001, 10000)], 16)
        d = (a[0] - b[0]).all() * (b[1] - a[1]).all().inv()
        need(p.l <= d.r and d.l <= p.r and 1000 * (p.r - p.l + d.r - d.l) < p.l, "slope() at %s" % t)


def start_values():
    """the start values of eta, from eta_1 to eta_2"""
    starts = [q(152, 10**8)]
    for n, ratio in (215, q(1002, 1000)), (1110, q(10004, 10000)), (460, q(1002, 1000)):  # shorter cells for (iii)
        for _ in range(n):
            starts.append(starts[-1] * ratio)
    return starts


def check():
    """the statements (33) and (i)-(iii)"""
    starts = start_values()
    ends, cells, r, pi = orbits(T(MID, 1), starts, 8)
    need(starts[0] * r.inv() < starts[-1], "full period")
    first, last = ends[0][0].all(), ends[-1][0].all()
    print("xi/eta %s, pi %s near C; t from %s to %s" % (r, pi, last, first))
    need(first > F("0.55") and last < Z and all(t > -Z for t, p in cells) and ends[0][1].all() > 0, "range of t, Q > 0")

    def at(iv):
        """the cells that can contain a point of the interval iv"""
        need(last < iv < first, "cover")
        return [k for k, (t, p) in enumerate(cells) if t.r >= iv.l and t.l <= iv.r]

    def above(x, y):
        """upper bound of Q(x)-y, from Q(x) = Q(t_k) + (t_k-x)/pi in the cell of x"""
        return max((ends[k][1] + (ends[k][0] - x) * cells[k][1].inv() - y).all().r for k in at(x.all()))

    need(above(T(C0_HI), T(C0_HI)) < 0, "(i)")
    margin2 = margin3 = N  # lower bounds of the margins in (ii) and (iii)
    for k, (t, p) in enumerate(cells):
        if t < Z or t > C0_HI:
            continue
        image = ends[k][1].all().hull(ends[k + 1][1].all())
        m = min((1 - p * cells[j][1]).l for j in at(image))  # 1 - pi(t) pi(Q(t))
        if not t < C0_LO:
            need(m > 0, "(iii) at %s" % t)
            margin3 = min(margin3, m)
        if not t > C0_LO:  # Q(Q(t))-t at the larger end of the cell; if m < 0, use (Q o Q)' >= 1-|m| on the cell
            a = -above(ends[k][1], ends[k][0]) - (I(0, max(0, -m)) * I(0, t.r - t.l)).r
            need(a > 0, "(ii) at %s" % t)
            margin2 = min(margin2, a)
    sizes = float(LO), float(HI), len(cells), low(margin2), low(margin3)
    print("I* in [%s,%s], %d cells: margins (ii) %s, (iii) %s" % sizes)
    print("VERIFIED")


if __name__ == "__main__":
    test_slope()
    check()
