"""The first computation of the paper (Section 3, Lemma 8 and Section 12), in exact arithmetic: integers, fractions
and intervals with integer ends. Data: critical.json, written by gen_critical.py.

    python check_critical.py            the last line is VERIFIED; otherwise the program stops with an error

Notation: D(x,u) = Lam - x u - (x-u)/2, where Lam is Lambda = 1+I* or a bound for it, w(t) = (1-t^2)/4, b = w^(1/2).
There are two functions, h_1 of Section 12 and h of Lemma 8. Both are linear between nodes a/2000 and have multiples of
1/10^10 as values there.

 1. A chain with 141 vertices has a value above 0.250875. So I* > 0.250875.
 2. Lam = 1.25088: h_1 > 0 and w(x)/h_1(x) + h_1(u) <= D(x,u) for x, u in [-1,1]. So I* <= 0.25088.
 3. Lam = 1.250875, z = 4/25: the same for h and x, u in [-z,1], and h(u) <= 1/2 + z(1+u) + u/2. This is (13) of the
    paper; with the proof of Lemma 8 it gives g >= h on [-z,1].
 4. Lemma 8: h(t) h(-t) > w(t) for |t| <= z; h^2 > w on [.853,.855]; h^2 > (16/25) w on [.5,.502].
 5. The inequalities between the constants C, rho, p0, g0, ... in the proofs, for every I* in [0.250875,0.25088].
The printed numbers are proved lower bounds: they are rounded down.
"""

import json
from fractions import Fraction as F
from math import isqrt
from pathlib import Path

M, Q, N = 2000, 10**10, 10**30  # denominators of the nodes and values of h, and of the ends of the intervals
LO, HI = F("0.250875"), F("0.25088")  # LO < I* <= HI, (11) of the paper
Z = F(4, 25)  # z_1 of Lemma 8


def need(c, m):
    if not c:
        raise ValueError("FAILED: " + m)


class I:
    """the interval l/N <= value <= r/N; every operation rounds outwards. In s+o, s-o and s*o an integer or a fraction
    stands for itself"""

    __slots__ = ("l", "r")

    def __init__(s, l, r):
        s.l = l
        s.r = r

    def __add__(s, o):
        o = q(o)
        return I(s.l + o.l, s.r + o.r)

    def __neg__(s):
        return I(-s.r, -s.l)

    def __sub__(s, o):
        return s + -q(o)

    def __rsub__(s, o):
        return -s + o

    def __mul__(s, o):
        o = q(o)
        v = (s.l * o.l, s.l * o.r, s.r * o.l, s.r * o.r)
        return I(min(v) // N, -(-max(v) // N))

    __radd__, __rmul__ = __add__, __mul__

    def inv(s):
        need(s.l > 0, "division")
        return I(N * N // s.r, -(-N * N // s.l))

    def sqrt(s):
        need(s.l >= 0, "root")
        return I(isqrt(s.l * N), isqrt(s.r * N) + 1)

    def __lt__(s, o):
        """every value of s is smaller than every value of o"""
        return s.r < q(o).l

    def __gt__(s, o):
        return q(o) < s

    def hull(s, o):
        return I(min(s.l, o.l), max(s.r, o.r))

    def __repr__(s):
        d = N // 10**9
        return "[%.9f,%.9f]" % (s.l // d / 10**9, -(-s.r // d) / 10**9)


def q(a, b=1):
    """a/b as an interval; an interval a stays as it is"""
    if isinstance(a, I):
        return a
    v = F(a, b)  # an error if a is a floating-point number
    return I(v.numerator * N // v.denominator, -(-v.numerator * N // v.denominator))


HALF = q(1, 2)


def low(v):
    """the positive number v/N, rounded down to three digits"""
    d = 10 ** (len(str(v)) - 3)
    return "%.3g" % (v // d * d / N)


def positive(a, b, c):
    """a + b y + c y^2 > 0 for 0 <= y <= 1: at both ends, and at the vertex -b/(2c) if it is a minimum between them"""
    return a > 0 and a + b + c > 0 and not (c > 0 and -2 * c < b < 0 and 4 * a * c <= b * b)


def product_above(W, a0, a1, A0, A1, B0, B1):
    """A B > W (M^2-a^2) for a0 <= a <= a1, where A and B are affine functions of a, from A0 to A1 and from B0 to B1.
    The right side is 4 M^2 W w(a/M)."""
    s, dA, dB = a1 - a0, A1 - A0, B1 - B0  # a = a0 + y s
    return positive(A0 * B0 - W * (M * M - a0 * a0), A0 * dB + B0 * dA + 2 * W * a0 * s, dA * dB + W * s * s)


def value_of_chain(d):
    """part 1: the Rayleigh quotient of the matrix J(c) of Section 3, minus 1. The indices are those of the paper:
    c_0,...,c_m, b(c_1),...,b(c_{m-1}) and y_1,...,y_m."""
    tan, y = d["half_tangents"], [0] + d["vector"]
    m = len(y) - 1
    need(m == 141 and len(tan) == m - 1 and all(type(v) is int for v in tan + y) and min(tan) > 0, "1: form")
    tan = [F(v, 10**6) for v in tan]  # tan(angle/2), so c = cos(angle) and b(c) are rational
    c = [F(1)] + [(1 - v * v) / (1 + v * v) for v in tan] + [F(-1)]
    b = [0] + [v / (1 + v * v) for v in tan]
    diagonal = sum((c[r - 1] * c[r] + (c[r - 1] - c[r]) / 2) * y[r] ** 2 for r in range(1, m + 1))
    beside = sum(b[r] * y[r] * y[r + 1] for r in range(1, m))
    return (diagonal + 2 * beside) / sum(v * v for v in y) - 1


def supersolution(t, h, Lam, first):
    """parts 2 and 3: w(x)/h(x) + h(u) <= D(x,u) for x, u in [first,1], that is, (D(x,u)-h(u)) h(x) >= w(x), for the
    function h with the nodes t and the values h. Between two nodes the left side is affine in u, so the nodes are
    enough for u; in x both factors are affine. In the program x and u are the labels times M."""
    need(
        all(type(v) is int for v in t + h)
        and len(t) == len(h)
        and t[0] == first * M
        and t[-1] == M
        and all(a < b for a, b in zip(t, t[1:]))
        and min(h) > 0,
        "form of h",
    )
    L = int(2 * M * M * Lam)  # an integer; rounding down would only make the inequality stronger
    B = [2 * v for v in h]  # 2 Q h(x)
    for u, hu in zip(t, h):
        A = [Q * (L - 2 * x * u - M * (x - u)) - 2 * M * M * hu for x in t]  # 2 M^2 Q (D(x,u)-h(u))
        cells = zip(t, t[1:], A, A[1:], B, B[1:])  # A B > 4 M^2 Q^2 w(x) between two nodes x
        need(all(product_above(Q * Q, *cell) for cell in cells), "inequality for h, u = %d/%d" % (u, M))


def near_zero(t, h):
    """part 4: Lemma 8 (a) and (b)"""

    def at(a):
        """Q h(a/M)"""
        i = next(j for j in range(len(t) - 1) if t[j] <= a <= t[j + 1])
        return h[i] + F((h[i + 1] - h[i]) * (a - t[i]), t[i + 1] - t[i])

    def above(sign, f, l, r):
        """h(x) h(sign x) > f w(x) for l <= x <= r"""
        P = sorted({l * M, r * M} | {a for v in t for a in (v, -v) if l * M < a < r * M})
        A, B = [at(a) for a in P], [at(sign * a) for a in P]  # Q h(x) and Q h(sign x), affine between two points of P
        cells = zip(P, P[1:], A, A[1:], B, B[1:])  # A B > f Q^2 w(x)
        return all(product_above(f * F(Q * Q, 4 * M * M), *cell) for cell in cells)

    need(above(-1, 1, F(0), Z), "4: near 0")  # both sides are even, so this is enough for |t| <= z
    need(above(1, 1, F("0.853"), F("0.855")), "4: [.853,.855]")
    need(above(1, F(16, 25), F("0.5"), F("0.502")), "4: [.5,.502]")


def fixed_points(x):
    """for I* = x: (t, 2b(t), r) for the three pairs (t,r), t > 0, of Section 4, "Fixed points"; the first one is
    (C, s, rho) of (2). x is an interval, or a function of I* from check_unique.py."""
    root = ((4 * x - 1) * (4 * x + 7)).sqrt()
    out = []
    for t2 in ((5 + 4 * x + root) * q(1, 8), (5 + 4 * x - root) * q(1, 8), x):
        t = t2.sqrt()
        v = 1 - t2
        s = v.sqrt()
        out.append((t, s, (x + v - t * (1 - 2 * x - 2 * v)) * s.inv()))
    return out


def inequalities():
    """part 5: lower bounds, for every I* in the interval, of the quantities that have to be positive"""
    least = {}
    for i in range(16):  # 16 parts of the interval for I*, because short intervals give sharper values
        x = q(LO + (HI - LO) * i / 16).hull(q(LO + (HI - LO) * (i + 1) / 16))
        Lam = 1 + x
        (C, s, rho), (t2, _, r2), (t3, _, r3) = fixed_points(x)
        b = s * HALF
        p0, g0 = rho * b, b * rho.inv()
        d, y = C - HALF, 1 - C
        for k, v in {
            # Section 4: the second and the third fixed point are in the intervals of Lemma 8(b), with r > 1 and r > 5/4
            "t2-.853": t2 - F("0.853"),
            ".855-t2": F("0.855") - t2,
            "r2-1": r2 - 1,
            "t3-.5": t3 - HALF,
            ".502-t3": F("0.502") - t3,
            "r3-5/4": r3 - F(5, 4),
            # Theorem 1, the range of C, and the proof of Lemma 6
            "rho-.9": rho - F("0.9"),
            "1-rho": 1 - rho,
            "C-.87": C - F("0.87"),
            "1-C": 1 - C,
            "1/3-I*": F(1, 3) - x,
            # Lemma 9 (i) and (iii)
            "Lam-2g0-2C(C-1/2)": Lam - 2 * g0 - 2 * C * d,
            "b(z)-rho(g0+(C-1/2)(C-z))": q(1 - Z * Z).sqrt() * HALF - rho * (g0 + d * (C - Z)),
            # Lemma 11, with y = 1-C in phi(1) and phi(-1)
            "phi(1)": p0 - (C + HALF) * y - rho * y * y,
            "phi(-1)": g0 - d * y - y * y * rho.inv(),
            "C^2-s": C * C - s,
            "13/4-rho-1/rho": F(13, 4) - rho - rho.inv(),
            "Lam+C^2-C-2p0-.7": Lam + C * C - C - 2 * p0 - F("0.7"),
            "Lam+C^2+C-2g0": Lam + C * C + C - 2 * g0,
            # Lemma 12 (iii): tau_0 is (23) at (C,C,g0), where w(C)/g0^2 = rho^2
            "tau_0-2-rho^2": (HALF + C * d * g0.inv() - 2 * d * d * rho * rho) * g0.inv() - 2 - rho * rho,
        }.items():
            need(v > 0, "5: " + k)
            least[k] = min(least.get(k, v.l), v.l)
    return least


def main():
    data = json.loads(Path(__file__).with_name("critical.json").read_text())
    v = value_of_chain(data["chain"]) - LO
    need(v > 0, "1: value")
    print("1. I* > 0.250875 (chain: + %s)" % low(int(v * N)))
    t, h = data["upper"]["nodes"], data["upper"]["h"]
    supersolution(t, h, 1 + HI, -1)
    print("2. I* <= 0.25088 (%d nodes)" % len(t))
    t, h = data["lower"]["nodes"], data["lower"]["h"]
    supersolution(t, h, 1 + LO, -Z)
    for a, v in zip(t, h):
        need(F(v, Q) <= F(1, 2) + Z * (1 + F(a, M)) + F(a, 2 * M), "3: h(u) <= 1/2+z(1+u)+u/2")
    print("3. g >= h on [-4/25,1] (%d nodes)" % len(t))
    near_zero(t, h)
    print("4. h(t)h(-t) > w(t) for |t| <= 4/25, and the two false fixed points")
    print("5. lower bounds:", ", ".join("%s: %s" % (k, low(v)) for k, v in inequalities().items()))
    print("VERIFIED")


if __name__ == "__main__":
    main()
