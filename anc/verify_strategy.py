"""VERIFIER of an explicit I3322 strategy in exact arithmetic over Q(sqrt 3).

Standard library only; shares no code with the program that wrote the strategy files.  It checks that
  * every A[x], B[y] is a real symmetric idempotent matrix (an orthogonal projector),
  * the state is non-zero,
and evaluates, directly from the definition (Eq. (1) of arXiv:2608.29734),

  I3322 = -<A2> - <B1> - 2<B2> + <A1B1> + <A1B2> + <A2B1> + <A2B2>
          - <A1B3> + <A2B3> - <A3B1> + <A3B2>,   <A_x B_y> = <psi|A_x (x) B_y|psi>/<psi|psi>.

The value must coincide with the one written in the file.  The claim that is then checked is
  * I3322 = 1/4                    if the file has no field "claimed_excess_over_quarter",
  * I3322 > 1/4 + that excess      if it has one (a non-negative rational number).

Usage: python verify_strategy.py lower_bound_strategy_d3.json
"""
import json, sys
from fractions import Fraction as Fr


class Q3:
    """p + q*sqrt(3), p and q rational."""
    __slots__ = ('p', 'q')

    def __init__(self, p=0, q=0):
        self.p, self.q = Fr(p), Fr(q)

    def __add__(self, o): return Q3(self.p + o.p, self.q + o.q)
    def __sub__(self, o): return Q3(self.p - o.p, self.q - o.q)
    def __mul__(self, o): return Q3(self.p * o.p + 3 * self.q * o.q, self.p * o.q + self.q * o.p)
    def __eq__(self, o): return self.p == o.p and self.q == o.q
    def scale(self, r): return Q3(self.p * r, self.q * r)
    def __repr__(self): return f"{self.p} + {self.q}*sqrt(3)"

    def positive(self):
        p, q = self.p, self.q
        if p >= 0 and q >= 0:
            return p > 0 or q > 0
        if p <= 0 and q <= 0:
            return False
        return (p * p > 3 * q * q) if p > 0 else (3 * q * q > p * p)     # signs of p and q differ


def parse(m):
    return [[Q3(*e) for e in row] for row in m]


def matmul(A, B):
    n = len(A)
    return [[sum((A[i][k] * B[k][j] for k in range(n)), Q3()) for j in range(n)] for i in range(n)]


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python verify_strategy.py STRATEGY.json")
    with open(sys.argv[1]) as f:
        doc = json.load(f)
    d = doc['local_dimension']
    psi = parse(doc['psi']); A = [parse(m) for m in doc['A']]; B = [parse(m) for m in doc['B']]
    assert len(A) == 3 and len(B) == 3 and len(psi) == d and all(len(r) == d for r in psi)
    ok = True
    for name, ops in (('A', A), ('B', B)):
        for x, P in enumerate(ops):
            assert len(P) == d and all(len(r) == d for r in P)
            sym = all(P[i][j] == P[j][i] for i in range(d) for j in range(d))
            idem = matmul(P, P) == P
            if not (sym and idem):
                print(f"FAIL: {name}{x+1} is not an orthogonal projector"); ok = False
    norm2 = sum((psi[i][j] * psi[i][j] for i in range(d) for j in range(d)), Q3())
    if norm2 == Q3():
        print("FAIL: zero state"); ok = False
    one = [[Q3(1 if i == j else 0) for j in range(d)] for i in range(d)]
    support = [(i, j) for i in range(d) for j in range(d) if not psi[i][j] == Q3()]

    def expval(P, R):       # <psi| P (x) R |psi>, real symmetric data; zero amplitudes are skipped
        tot = Q3()
        for i, j in support:
            for k, l in support:
                tot = tot + psi[i][j] * P[i][k] * R[j][l] * psi[k][l]
        return tot

    cA = [0, -1, 0]; cB = [-1, -2, 0]
    cJ = [[1, 1, -1], [1, 1, 1], [-1, 1, 0]]
    num = Q3()
    for x in range(3):
        num = num + expval(A[x], one).scale(cA[x]) + expval(one, B[x]).scale(cB[x])
        for y in range(3):
            num = num + expval(A[x], B[y]).scale(cJ[x][y])
    # value = num / norm2 ; compare with the claimed value without dividing
    claimed = Q3(*doc['claimed_value'])
    exact = (num == claimed * norm2)
    print(f"local dimension {d}; <psi|psi> = {norm2}; <psi|Bell operator|psi> = {num}")
    print(f"I3322 = ({num}) / ({norm2}); claimed {claimed}: {'EXACT MATCH' if exact else 'MISMATCH'}")
    if 'claimed_excess_over_quarter' in doc:
        excess = Fr(doc['claimed_excess_over_quarter'])
        claim = f"I3322 > 1/4 + {excess}"
        holds = excess >= 0 and (num.scale(4) - norm2.scale(1 + 4 * excess)).positive()
        print(f"{claim}: {holds}")
        if num.q == 0 and norm2.q == 0 and norm2.p != 0:
            print(f"I3322 - 1/4 = {float(num.p / norm2.p - Fr(1, 4)):.6e} (rounded)")
    else:
        claim = "I3322 = 1/4"
        holds = (num.scale(4) == norm2)        # independent of the value written in the file
        print(f"I3322 = 1/4 exactly: {holds}")
    if ok and exact and holds:
        print(f"VERIFIED: {claim}"); sys.exit(0)
    print("NOT VERIFIED"); sys.exit(1)


if __name__ == '__main__':
    main()
