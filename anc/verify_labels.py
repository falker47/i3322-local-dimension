"""VERIFIER of label_weights.json: the computations in the proofs of Theorem 15 and Proposition 16 (Section 9).

What is checked.
  constants  Theorem 15(a): the inequalities between numbers in Q(sqrt3) that its proof uses, for the constants a0, x1, x2, mu.
  weights    Theorem 15(b): the conditions (i), (ii), (iii) of its proof, for the weights of the file.
  chains     Proposition 16, and the chain with one parameter for Bob in Section 10: each chain has the labels that are claimed, and its
             matrix T has an eigenvalue above 1/4, even above 1/4 plus the number in CHAINS.
The claims (a0, the intervals, what is asked of the labels) are fixed here; the file cannot change them.

Exact arithmetic only: rational numbers, and numbers x + y sqrt3 with rational x, y.  Python standard library only.
Exit code 0 and the line VERIFIED if every check passes; otherwise exit code 1 and the line REJECTED.

Usage:  python verify_labels.py label_weights.json [--selftest]
"""
import copy
import hashlib
import json
import sys
from fractions import Fraction as F
from math import ceil, floor

HALF, ONE4, FIVE4, FIVE8 = F(1, 2), F(1, 4), F(5, 4), F(5, 8)
A0 = F('0.518')                                                   # Theorem (a): the labels have absolute value at least A0
INTERVALS = [(F(0), F('0.849')), (F('0.909'), F(1))]              # Theorem (b): the parameters of Alice
CHAINS = {   # what is claimed: a condition on |c_r| for odd r (Bob), the same for even r (Alice), a lower bound of the value minus 1/4
    'both_large': (lambda c: c >= F('0.517'), lambda c: c >= F('0.517'), F(4, 10 ** 8)),
    'lower_end': (lambda c: c <= F('0.8495'), lambda c: True, F(1, 10 ** 5)),
    'upper_end': (lambda c: not F('0.848') < c < F('0.9075'), lambda c: True, F(3, 10 ** 5)),
    'one_parameter': (lambda c: c in (0, F('0.868')), lambda c: True, F(2, 10 ** 4)),
}


class Reject(Exception):
    pass


def need(cond, *info):
    if not cond:
        raise Reject(*info)


def w(u, v):
    return u * v + (u - v) / 2


class Q3:
    """x + y sqrt3 with rational x, y"""
    def __init__(self, x, y=0):
        self.x, self.y = F(x), F(y)

    def __add__(self, q):
        q = q if isinstance(q, Q3) else Q3(q)
        return Q3(self.x + q.x, self.y + q.y)

    def __mul__(self, q):
        q = q if isinstance(q, Q3) else Q3(q)
        return Q3(self.x * q.x + 3 * self.y * q.y, self.x * q.y + self.y * q.x)

    __radd__, __rmul__ = __add__, __mul__

    def __neg__(self):
        return Q3(-self.x, -self.y)

    def __sub__(self, q):
        return self + -q

    def __rsub__(self, q):
        return -self + q

    def sign(self):
        """of x + y sqrt3: that of the term with the larger modulus"""
        t = self.x if self.x ** 2 > 3 * self.y ** 2 else self.y
        return (t > 0) - (t < 0)

    def __eq__(self, q): return (self - q).sign() == 0
    def __lt__(self, q): return (self - q).sign() < 0
    def __le__(self, q): return (self - q).sign() <= 0
    def __gt__(self, q): return (self - q).sign() > 0
    def __ge__(self, q): return (self - q).sign() >= 0


def product_ok(f, g, p, q):
    """f(z) g(z) >= (1 - z^2)/4 on [p, q], for affine functions given as (value at 0, slope)"""
    c0, c1, c2 = f[0] * g[0] - ONE4, f[1] * g[0] + f[0] * g[1], f[1] * g[1] + ONE4       # c0 + c1 z + c2 z^2 >= 0
    if not all(c0 + c1 * z + c2 * (z * z) >= 0 for z in (p, q)):
        return False
    inside = c2 > 0 and c1 + 2 * p * c2 < 0 and c1 + 2 * q * c2 > 0                      # the minimum is in (p, q)
    return not inside or 4 * c0 * c2 >= c1 * c1


# ---------------------------------------------------------------- Theorem (a)
def H(a, sign):
    """H+(a) for sign = 1, H-(a) for sign = -1"""
    return Q3(FIVE8 - a * a / 2 - sign * a / 2, F(sign, 4))


def check_constants(data, a0=A0):
    need(type(data) is dict and set(data) == {'x1', 'x2', 'mu'}, 'constants')
    x1, x2, mu = (number(data[s]) for s in ('x1', 'x2', 'mu'))
    at = lambda f, a: f[0] + f[1] * a
    need(HALF < a0 < x1 < x2 < 1 and mu > 0, 'order of the constants')
    need(Q3(1, -HALF) <= a0, 'a0 >= 1 - a*')
    t0, t1 = H(a0, -1) + mu, H(x1, -1) + (x2 - x1) ** 2 / 2
    # affine functions as (value at 0, slope); 5/4 - t - w(a, z) = (5/4 - t + z/2) - (z + 1/2) a
    L0, L1, L2 = (FIVE8 - a0 ** 2 / 2, a0 - HALF), (FIVE4 + a0 / 2 - t0, -a0 - HALF), (FIVE4 + x1 / 2 - t1, -x1 - HALF)
    slope = (t1 - t0) * (1 / (x1 - a0)); T1 = t0 - slope * a0, slope
    T2 = H(x2, -1) + (x2 - HALF) * x2, HALF - x2                  # tangent of H- at x2: slope H-'(x2) = 1/2 - x2
    need(at(T2, x1) == t1, 'T2(x1) = t1')
    need(0 <= 2 * x1 - x2 - a0 and (2 * x1 - x2 - a0) ** 2 <= 2 * mu <= (x2 - a0) ** 2, 'mu')
    need(t0 <= FIVE8, 't0 <= 5/8')
    need(H(x2, 1) <= at(L0, x2), 'H+(x2) <= L0(x2)')
    need(at(L1, x1) <= at(L0, x1) and at(L1, x1) <= at(L2, x1), 'L1(x1) <= L0(x1), L2(x1)')
    need(all(at(f, a) > 0 for f in (L0, L1, L2) for a in (a0, x2)), 'L0, L1, L2 > 0')
    need(slope < 0 and H(F(1), 1) > 0 and H(F(1), -1) > 0, 'T1 decreasing, H+-(1) > 0')
    for f, g, p, q in ((L0, T1, a0, x1), (L1, T1, a0, x1), (L1, T2, x1, x2), (L2, T2, x1, x2)):
        need(product_ok(f, g, p, q), 'products of the weights')


# ---------------------------------------------------------------- Theorem (b)
def pieces(points):
    """the affine functions between consecutive points: (p, q, (value at 0, slope))"""
    for (p, s), (q, t) in zip(points, points[1:]):
        slope = (t - s) / (q - p)
        yield p, q, (s - slope * p, slope)


def check_weights(data):
    need(type(data) is list and len(data) == len(INTERVALS), 'intervals of the weights')
    labels = [(F(0), HALF), (F(1), F(0)), (F(-1), F(0))]          # singletons
    for (lo, hi), part in zip(INTERVALS, data):
        need(type(part) is dict and set(part) == {'minus', 'plus'}, 'weights of -a and of a')
        minus, plus = ([(number(a), number(alpha)) for a, alpha in part[s]] for s in ('minus', 'plus'))
        for points in (minus, plus):
            need(points[0][0] == lo and points[-1][0] == hi and all(p[0] < q[0] for p, q in zip(points, points[1:])), 'points')
            need(all(alpha > 0 for _, alpha in points), 'positive weights')
        for p, q, f in pieces(minus):                             # (i)
            for r, s, g in pieces(plus):
                z0, z1 = max(p, r), min(q, s)
                if z0 < z1:
                    need(product_ok(f, g, z0, z1), '(i)', float(z0))
        labels += [(-a, alpha) for a, alpha in minus] + [(a, alpha) for a, alpha in plus]
    D = [(FIVE4 - alpha - u / 2, HALF - u) for u, alpha in labels]                       # D_i(v) = 5/4 - alpha_i - w(u_i, v)
    need(all(d[0] > abs(d[1]) for d in D), '(ii)')
    for (u, _), d in zip(labels, D):                              # (iii)
        for (v, _), e in zip(labels, D):
            need(product_ok(d, (e[0], -e[1]), F(0), F(1)), '(iii)', float(u), float(v))
    return len(labels)


# ---------------------------------------------------------------- chains
def check_chain(name, data):
    """looks for an index r with delta_1, ..., delta_{r-1} > 0 > delta_r, with 1/4 + margin in place of eta"""
    need(type(data) is dict and set(data) == {'left', 'repeat', 'middle', 'right'} and type(data['repeat']) is int, name)
    left, middle, right = ([number(c, True) for c in data[s]] for s in ('left', 'middle', 'right'))
    c = [F(1)] + left * data['repeat'] + middle + right * data['repeat'] + [F(-1)]
    m, (bob, alice, margin) = len(c) - 1, CHAINS[name]
    need(m >= 2 and all(-1 < v < 1 for v in c[1:-1]), name, 'labels in (-1, 1)')
    # the ends count too: c_0 = 1 is a singleton of Alice, c_m = -1 is one of Alice if m is even and one of Bob if m is odd
    need(all((bob if r % 2 else alice)(abs(v)) for r, v in enumerate(c)), name, 'the labels are not as claimed')
    unit = 1 << 200                                               # low <= delta_r <= high, multiples of 1/unit
    for r in range(1, m + 1):
        rest = FIVE4 + margin - w(c[r - 1], c[r])
        if r == 1:
            low = high = rest
        else:
            q = (1 - c[r - 1] ** 2) / 4
            low, high = rest - q / low, rest - q / high
        low, high = F(floor(low * unit), unit), F(ceil(high * unit), unit)
        if high < 0:
            return m, r, margin
        need(low > 0, name, 'undecided sign')
    raise Reject(name, 'no negative pivot')


# ---------------------------------------------------------------- the file
def number(s, signed=False):
    """a decimal number, written as a string"""
    need(type(s) is str and set(s) <= set('0123456789.-') and (signed or '-' not in s), 'number', s)
    return F(s)


def unique(pairs):
    """a repeated key is refused, because one of its values would be ignored"""
    need(len(dict(pairs)) == len(pairs), 'a key is repeated')
    return dict(pairs)


def verify(cert, log=print):
    need(type(cert) is dict and set(cert) == {'constants', 'weights', 'chains'}, 'parts of the file')
    (_, low), (high, _) = INTERVALS
    check_constants(cert['constants']); log(f'  constants: all labels of both parties of absolute value at least {float(A0)}   ok')
    n = check_weights(cert['weights']); log(f'  weights: no label of Alice of absolute value in ({float(low)}, {float(high)}), {n} points   ok')
    need(set(cert['chains']) == set(CHAINS), 'chains')
    for name in CHAINS:
        m, r, margin = check_chain(name, cert['chains'][name])
        log(f'  chain {name}: m = {m}, value above 1/4 + {float(margin):.0e} (negative pivot at r = {r})   ok')


def selftest(cert):
    """altered data must be refused"""
    def altered(path, value):
        new = copy.deepcopy(cert); place = new
        for key in path[:-1]:
            place = place[key]
        place[path[-1]] = value
        return new
    wrong = [altered(('constants', s), v) for s, v in (('x1', '0.79'), ('x1', '0.795'), ('x2', '0.85'), ('x2', '0.866'), ('mu', '0.048'), ('mu', '0.05'))]
    for i, side, j in ((0, 'minus', 5), (0, 'plus', 9), (0, 'plus', 24), (0, 'minus', 21), (1, 'plus', 0), (1, 'minus', 0)):
        a, alpha = cert['weights'][i][side][j]
        wrong += [altered(('weights', i, side, j), [a, str(round(float(alpha) + d, 6))]) for d in (-0.003, 0.003)]
    wrong += [altered(('chains', 'both_large', 'repeat'), 1000), altered(('chains', 'lower_end', 'left'), ['0.8496', '0.870908']),
              altered(('chains', 'upper_end', 'middle'), ['0.9075']), altered(('chains', 'one_parameter', 'middle', 2), '0.867')]
    longer = cert['chains']['one_parameter']['middle'] + ['-0.868']                      # m is odd: Bob has a singleton with the label -1
    wrong.append(altered(('chains', 'one_parameter', 'middle'), longer))
    bad = 0
    for new in wrong:
        try:
            verify(new, lambda *_: None)
        except Reject:
            bad += 1
    try:
        check_constants(cert['constants'], F('0.517'))
    except Reject:
        bad += 1
    print(f'  selftest: {bad} of {len(wrong) + 1} wrong claims refused')
    return bad == len(wrong) + 1


def main():
    with open(sys.argv[1], 'rb') as f:
        data = f.read()
    print(f'{sys.argv[1]}, sha256 {hashlib.sha256(data).hexdigest()}')
    try:
        cert = json.loads(data, object_pairs_hook=unique)
        verify(cert)
        need('--selftest' not in sys.argv or selftest(cert), 'selftest')
    except Exception as e:                                        # whatever goes wrong, nothing is proved
        print('REJECTED', *e.args); sys.exit(1)
    print('VERIFIED')


if __name__ == '__main__':
    main()
