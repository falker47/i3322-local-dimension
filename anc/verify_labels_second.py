"""verify_labels_second.py -- second, independent check of the computer part of Section 9 of the note on I3322
(Theorem 15 and Proposition 16) and of the fourth chain of Section 10.  Standard library only.

Usage:  python verify_labels_second.py label_weights.json [--selftest]
Exit code 0 and last line VERIFIED if everything is proved, exit code 1 and last line REJECTED otherwise.
With --selftest the program has in addition to reject altered data; if it accepts one of them, it ends with REJECTED.

Taken from the text (proved there by hand): Proposition 5.  It gives I3322 <= 1/4 if every label u of Alice has a
number alpha and every label v of Bob a number gamma such that all cells w(u,v) + alpha + gamma, w(u,v) = uv + (u-v)/2,
are at most 5/4, the two numbers of a pair with the parameter a are positive with a product of at least (1-a^2)/4, and
the number of a singleton is at least 1/2 for the label 0 and at least 0 for the labels 1 and -1.

Theorem 15.  The numbers are piecewise polynomials: in (a) those of the text, in (b) the interpolation of the file for
Alice and, for Bob, the minimum gamma of the text as an explicit list of affine pieces.  The conditions above are then
checked directly on all pieces; no inequality from the proofs in the text is used.  On the rectangle of two pieces
f = 5/4 - w - alpha - gamma is quadratic with the Hessian determinant 4*alpha_2*gamma_2 - 1.  If this is <= 0, f is
concave along a line through each point, so f is smallest on the boundary.  There remain polynomials of degree <= 4 in
one variable, proved to be >= 0 by exact Bernstein coefficients with bisection.  Numbers are rational or in Q(sqrt 3).

Chains.  The definition (1) of I3322 is evaluated for the six projectors, written as tridiagonal matrices, in the state
sum_k y_k |k>|k> / |y| with explicit integers y_k >= 0 (found in floating point, which is not part of the proof).  The
value is increasing in the square roots sqrt(1-c_r^2), which are replaced by rational lower bounds.  Z_A and Z_B are
diagonal, and their spectra are the sets of all labels.
"""
import json
import sys
from fractions import Fraction as F
from functools import total_ordering
from math import comb, isqrt

HALF, FOURTH = F(1, 2), F(1, 4)
TEXT = [F(x) for x in ("0.518", "0.7925", "0.8582", "0.0489")]  # a0, x1, x2, mu in the proof of Theorem 15(a)

class Rejected(Exception):
    pass

def need(condition, message):
    if not condition:
        raise Rejected(message)

@total_ordering
class Q3:
    """The number x + y*sqrt(3) with rational x and y; division only by rational numbers."""
    def __init__(self, x, y=0):
        self.x, self.y = F(x), F(y)

    def sign(self):
        if self.x * self.y >= 0:
            return (self.x + self.y > 0) - (self.x + self.y < 0)
        return 1 if (self.x ** 2 > 3 * self.y ** 2) == (self.x > 0) else -1

    __add__ = __radd__ = lambda s, o: Q3(s.x + q3(o).x, s.y + q3(o).y)
    __mul__ = __rmul__ = lambda s, o: Q3(s.x * q3(o).x + 3 * s.y * q3(o).y, s.x * q3(o).y + s.y * q3(o).x)
    __sub__ = lambda s, o: s + -1 * q3(o)
    __rsub__ = lambda s, o: -1 * s + o
    __neg__ = lambda s: -1 * s
    __truediv__ = lambda s, o: s * (1 / F(o))
    __pow__ = lambda s, n: s * s ** (n - 1) if n else Q3(1)
    __eq__ = lambda s, o: (s - o).sign() == 0
    __lt__ = lambda s, o: (s - o).sign() < 0
    __float__ = lambda s: float(s.x) + float(s.y) * 3 ** 0.5

def q3(o):
    return o if isinstance(o, Q3) else Q3(o)

def at(p, x):
    """Value at x of the polynomial with the coefficients p, constant term first."""
    return sum(c * x ** i for i, c in enumerate(p))

def nonneg(p, lo, hi):
    """True only if the polynomial p is >= 0 on [lo, hi]."""
    n = max([1] + [i for i, c in enumerate(p) if c != 0])
    q = [sum(comb(i, j) * p[i] * lo ** (i - j) for i in range(j, n + 1)) * (hi - lo) ** j for j in range(n + 1)]
    todo = [([sum(F(comb(i, j), comb(n, j)) * q[j] for j in range(i + 1)) for i in range(n + 1)], 40)]
    while todo:
        b, depth = todo.pop()  # Bernstein coefficients on a subinterval; b[0] and b[-1] are the values at its ends
        if b[0] < 0 or b[-1] < 0 or depth == 0:
            return False
        if any(x < 0 for x in b):
            first, second = [b[0]], [b[-1]]
            while len(b) > 1:  # de Casteljau
                b = [(x + y) / 2 for x, y in zip(b, b[1:])]
                first, second = first + [b[0]], [b[-1]] + second
            todo += [(first, depth - 1), (second, depth - 1)]
    return True

def envelope(lines, lo, hi):
    """The minimum of the affine functions (c0, c1) on [lo, hi] as a list of pieces (from, to, polynomial)."""
    pieces, x = [], lo
    while x < hi:
        c = min(lines, key=lambda line: (at(line, x), line[1]))
        end = min([hi] + [(d[0] - c[0]) / (c[1] - d[1]) for d in lines if d[1] < c[1]])
        pieces.append((x, end, (c[0], c[1], 0)))
        x = end
    return pieces

# The numbers of a party are a triple (plus, minus, single): the pieces of the number at the label a and of that at the
# label -a, as functions of the parameter a of the pair, and a dictionary {label: number} for the singletons.

def mirror(party):
    """The same numbers at the opposite labels."""
    return party[1], party[0], {-u: number for u, number in party[2].items()}

def check_party(who, party, domain):
    """The conditions on the numbers of one party; domain contains the ends of the intervals of the parameters."""
    plus, minus, single = party
    for pieces in (plus, minus):  # numbers >= 0 with a product >= (1-a^2)/4 > 0 are positive
        need(all(lo < hi and nonneg(p, lo, hi) for lo, hi, p in pieces), f"{who}: negative number")
        gaps = [x for left, right in zip(pieces, pieces[1:]) if left[1] != right[0] for x in (left[1], right[0])]
        need([pieces[0][0]] + gaps + [pieces[-1][1]] == domain, f"{who}: the pieces do not cover the parameters")
    for lo, hi, p in plus:
        for lo2, hi2, q in minus:
            lo2, hi2, star = max(lo, lo2), min(hi, hi2), Q3(0, HALF)
            if lo2 < hi2:
                f = [sum(p[i] * q[j - i] for i in range(3) if 0 <= j - i < 3) for j in range(5)]
                f[0], f[2] = f[0] - FOURTH, f[2] + FOURTH  # the product minus (1-a^2)/4
                cuts = [lo2, star, hi2] if lo2 < star and star < hi2 else [lo2, hi2]  # double zero in (a)
                need(all(nonneg(f, x, y) for x, y in zip(cuts, cuts[1:])), f"{who}: product near {float(lo2):.4f}")
    for u, number in single.items():
        need(number >= (HALF if u == 0 else 0), f"{who}: number of the singleton with the label {u}")

def check_cells(alice, bob):
    """f = 5/4 - w(u,v) - alpha(u) - gamma(v) >= 0 for all labels; returns the number of rectangles."""
    def by_label(party):  # all pieces (from, to, polynomial) in the label itself; a singleton is a piece of length 0
        return (party[0] + [(-hi, -lo, (p[0], -p[1], p[2])) for lo, hi, p in party[1]]
                + [(F(u), F(u), (number, 0, 0)) for u, number in party[2].items()])
    rows, columns = by_label(alice), by_label(bob)
    for u0, u1, p in rows:
        for v0, v1, q in columns:
            need(4 * p[2] * q[2] <= 1, "f need not be smallest on the boundary")
            edges = [((5 * FOURTH - u / 2 - at(p, u) - q[0], HALF - u - q[1], -q[2]), v0, v1) for u in (u0, u1)]
            edges += [((5 * FOURTH + v / 2 - at(q, v) - p[0], -HALF - v - p[1], -p[2]), u0, u1) for v in (v0, v1)]
            need(all(nonneg(*edge) for edge in edges), f"cell too large near ({float(u0):.4f}, {float(v0):.4f})")
    return len(rows) * len(columns)

def theorem_a(a0, x1, x2, mu):
    """Theorem 15(a) for the threshold a0, with the functions alpha_+ and alpha_- of the text."""
    h_plus, h_minus = (Q3(F(5, 8), FOURTH), -HALF, -HALF), (Q3(F(5, 8), -FOURTH), HALF, -HALF)
    t0, t1 = at(h_minus, a0) + mu, at(h_minus, x1) + (x2 - x1) ** 2 / 2
    l0 = (F(5, 8) - a0 ** 2 / 2, a0 - HALF)
    l1, l2 = [(5 * FOURTH - t + c / 2, -c - HALF) for t, c in ((t0, a0), (t1, x1))]  # 5/4 - t - w(a, c)
    slope = (t1 - t0) / (x1 - a0)
    chord, tangent = (t0 - slope * a0, slope, 0), (at(h_minus, x2) - (HALF - x2) * x2, HALF - x2, 0)
    plus = envelope([l0, l1, l2], a0, x2) + [(x2, F(1), h_plus)]
    minus = [(a0, x1, chord), (x1, x2, tangent), (x2, F(1), h_minus)]
    alice = (plus, minus, {1: F(0), -1: F(0)})
    bob = mirror(alice)
    check_party("Alice", alice, [a0, 1])
    check_party("Bob", bob, [a0, 1])
    return f"{len(plus)} and {len(minus)} pieces per party, {check_cells(alice, bob)} rectangles"

def theorem_b(weights):
    """Theorem 15(b) for the numbers of the file, first with the condition on Z_A, then with the condition on Z_B."""
    pieces, points = {"plus": [], "minus": []}, [(F(0), HALF), (F(1), F(0)), (F(-1), F(0))]
    for part in weights:
        for kind, sign in (("plus", 1), ("minus", -1)):
            table = [(F(a), F(number)) for a, number in part[kind]]
            points += [(sign * a, number) for a, number in table]
            for (a, n), (b, m) in zip(table, table[1:]):
                need(a < b, "the points are not in increasing order")
                pieces[kind].append((a, b, (n - (m - n) / (b - a) * a, (m - n) / (b - a), 0)))
    alice = (pieces["plus"], pieces["minus"], dict(points[:3]))
    lines = [(5 * FOURTH - number - u / 2, HALF - u) for u, number in points]  # 5/4 - alpha_i - w(u_i, v)
    plus, minus = envelope(lines, F(0), F(1)), envelope([(c, -d) for c, d in lines], F(0), F(1))
    bob = (plus, minus, {0: at(plus[0][2], 0), 1: at(plus[-1][2], 1), -1: at(minus[-1][2], 1)})
    check_party("Alice", alice, [0, F("0.849"), F("0.909"), 1])
    check_party("Bob", bob, [0, 1])
    count = check_cells(alice, bob) + check_cells(mirror(bob), mirror(alice))
    return f"{len(points) - 3} points, gamma has {len(plus)} + {len(minus)} pieces, {count} rectangles"

def bell(a, b, e):
    """The expression (1) in matrix elements a of (A1,A2,A3), b of (B1,B2,B3) and e of the identity."""
    return (e * (-a[1] - b[0] - 2 * b[1]) + a[0] * b[0] + a[0] * b[1] + a[1] * b[0] + a[1] * b[1]
            - a[0] * b[2] + a[1] * b[2] - a[2] * b[0] + a[2] * b[1])

def top_vector(d, e, z):
    """Floating point: integers close to a multiple of the top eigenvector of the tridiagonal matrix (d, e), by inverse
    iteration with a number z slightly larger than the top eigenvalue."""
    p, x = [z - d[0]], [1.0] * len(d)
    for i in range(1, len(d)):
        p.append(z - d[i] - e[i - 1] ** 2 / p[-1])
    for _ in range(20):
        for i in range(1, len(d)):
            x[i] += e[i - 1] / p[i - 1] * x[i - 1]
        x[-1] /= p[-1]
        for i in range(len(d) - 2, -1, -1):
            x[i] = (x[i] + e[i] * x[i + 1]) / p[i]
        top = max(x)
        x = [t / top for t in x]
    return [round(t * 10 ** 9) for t in x]

# name: (m, the value exceeds 1/4 by more than this, claim on the lists A, B of the absolute values of all labels)
CHAINS = {"both_large": (8011, "4e-8", lambda A, B: min(A + B) >= F("0.517")),
          "lower_end": (208, "1e-5", lambda A, B: max(B) <= F("0.8495")),
          "upper_end": (92, "3e-5", lambda A, B: not any(F("0.848") < b < F("0.9075") for b in B)),
          "one_parameter": (46, "2e-4", lambda A, B: sorted(B) == [0] * 2 + [F("0.868")] * 44)}

def chain(entry, size, excess, claim):
    """The strategy on C^m x C^m with the labels c_1, ..., c_{m-1} of the file (Sections 7 and 9)."""
    c = [F(1)] + [F(x) for x in entry["left"] * entry["repeat"] + entry["middle"] + entry["right"] * entry["repeat"]]
    m = len(c)
    need(m == size and all(abs(x) < 1 for x in c[1:]), "wrong length, or a label outside (-1, 1)")
    s = [F(isqrt(int((1 - x * x) * 10 ** 40)), 10 ** 20) for x in c]  # s[r] <= sqrt(1 - c_r^2)
    u, v = [F(1)] * (m + 1), [F(-1)] * (m + 1)  # labels at the basis vectors 1, ..., m; the singletons keep these
    for r in range(1, m):
        if r % 2:
            v[r], v[r + 1] = c[r], -c[r]  # a pair of Bob
        else:
            u[r], u[r + 1] = -c[r], c[r]  # a pair of Alice
    need(claim([abs(x) for x in u[1:]], [abs(x) for x in v[1:]]), "the labels are not as claimed")
    # W_A exchanges r and r+1 for odd r, W_B for even r; the vectors that are left over are fixed
    a3 = [1 if k == m and m % 2 else HALF for k in range(m + 1)]
    b3 = [1 if k == 1 or (k == m and m % 2 == 0) else HALF for k in range(m + 1)]
    diagonal = [bell([(1 + u[k]) / 2] * 2 + [a3[k]], [(1 + v[k]) / 2] * 2 + [b3[k]], 1) for k in range(1, m + 1)]
    first_two, third = [[-x / 2, x / 2, 0] for x in s], [0, 0, HALF]  # matrix elements between r and r+1
    off = [bell(third, first_two[r], 0) if r % 2 else bell(first_two[r], third, 0) for r in range(1, m)]
    y = top_vector([float(x) for x in diagonal], [float(x) for x in off], 0.25 + 2 * float(excess))
    need(len(y) == m and min(y) >= 0 and min(off) >= 0, "bad test vector")
    value = sum(x * (t * t) for x, t in zip(diagonal, y)) + 2 * sum(x * (t * z) for x, t, z in zip(off, y, y[1:]))
    value = value / sum(t * t for t in y) - FOURTH
    need(value > F(excess), f"value - 1/4 = {float(value):.5g} is not larger than {excess}")
    return f"m = {m}, value > 1/4 + {int(value * 10 ** 11)}e-11 (claimed {excess})"

def prove(data):
    need([F(data["constants"][k]) for k in ("x1", "x2", "mu")] == TEXT[1:], "constants differ from the text")
    print("Theorem 15(a):", theorem_a(*TEXT))
    print("Theorem 15(b):", theorem_b(data["weights"]))
    for name, claim in CHAINS.items():
        print(f"chain {name}:", chain(data["chains"][name], *claim))

def selftest(data):
    """Altered inputs, each of which has to be rejected."""
    cases = [(theorem_a, c, [F(x) for x in c.split()]) for c in (
        "0.5179 0.7925 0.8582 0.0489", "0.518 0.7935 0.8582 0.0489", "0.518 0.7925 0.8581 0.0489",
        "0.518 0.7925 0.8582 0.0488", "0.518 0.7925 0.8582 0.0490")]
    for name, old, new in (("weights", "0.258068", "0.258060"), ("weights", "0.258068", "0.258090"),
                           ("weights", "0.190002", "-0.190002"), ("weights", "0.849", "0.8489"),
                           ("both_large", "0.517", "0.5169"), ("both_large", "0.517", "0.53"),
                           ("lower_end", "0.8495", "0.8496"), ("lower_end", "0.473949", "0.55"),
                           ("upper_end", "0.9075", "0.9074"), ("one_parameter", "0", "0.001")):
        altered, text = json.loads(json.dumps(data).replace(f'"{old}"', f'"{new}"')), f"{name} with {new} for {old}"
        cases.append((theorem_b, text, [altered["weights"]]) if name == "weights" else
                     (chain, text, [altered["chains"][name], *CHAINS[name]]))
    for function, text, arguments in cases:
        try:
            function(*arguments)
        except Rejected as reason:
            print(f"selftest, {function.__name__}, {text}: rejected ({reason})")
        else:
            raise Rejected(f"selftest, {function.__name__}, {text}: accepted")

def main():
    try:
        path, = [x for x in sys.argv[1:] if x != "--selftest"]
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        prove(data)
        if "--selftest" in sys.argv:
            selftest(data)
    except Exception as error:  # whatever goes wrong, nothing is proved
        print(f"{type(error).__name__}: {error}\nREJECTED")
        return 1
    print("VERIFIED")
    return 0

if __name__ == "__main__":
    sys.exit(main())
