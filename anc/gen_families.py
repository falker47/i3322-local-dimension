"""GENERATOR of families.json, the numbers of the families of Lemma 37 of the paper.  Not part of the proof: the verifiers read only the file.
It began as gen_five_pairs.py.

For each family of the start file, with its classes, nodes and sets, the common slack of the conditions of Lemma 28 (b <= b_1) and
of Lemma 27 (b >= b_1) is made as large as possible (at most MOST), and the sets have to fit again.  Unknowns: beta, Sigma, Theta_0, the
nested numbers, the caps, and the values at the nodes of all functions of z and of b.  Conditions: at the nodes and at the middles of the
cells, near a* also at quarters and eighths of the cells; the first solution takes only those at the nodes, the next ones also those that
were violated.  The slack lowers the elements of D(b) and D(-b); near (a*, a*), where a bound has at most the room 6.4e-5, it counts less
(FLOOR).  Then verify_families.py checks the family; each point that it rejects becomes a condition of the next solution, until it accepts
the family.

The optimiser is IPOPT with the exact derivatives of casadi.  The conditions are written for one point (z, b) and mapped over all points;
the Jacobian and the Hessian are put together from the small ones.  The problem is not convex, and the start matters: a family that ends
without a solution often has one from the numbers of a neighbour; e805@0.2, the one with the least slack, ends without one from its own
numbers.  The first numbers came step by step from those of five_pairs.json: families with a smallest parameter in short intervals, then longer ones.

Usage:  python gen_families.py OUT.json START.json [--family NAME,NAME] [--jobs N]
START.json is a file in the format of the certificate, for example families.json itself.  Every family that is accepted has its own file in
OUT.json.d and is not solved again.  A process needs up to 3 GB.  Needs numpy, scipy and casadi.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import combinations, product

import casadi as ca
import numpy as np
import scipy.sparse as sp

import verify_families as verifier

STAR, UNIT = np.sqrt(3) / 2, verifier.UNIT
CUT, MOST = 600, 1.5e-4                                           # seconds for one solution, and the largest slack
FLOOR = .2                                                        # the factor of the slack at (a*, a*); it is 1 from the distance .036 on
STARTS = 1e-4, 1e-5, 1e-3                                         # of the barrier parameter of IPOPT; after a failure the next one, each at most twice
ROOM = 1.2e-5                                                     # Sigma in the file is larger by this, for the rounding of the caps
NEARLY = 2.5e-4                                                   # a condition with a smaller value counts in the next solution
RAISE = verifier.RAISE[0] / verifier.RAISE[1]

# least and largest value of the unknowns, and the unit in which the optimiser sees them
P12, L12, G12, O12 = (.005, .6, .02), (1e-4, 1, .2), (.01, 1, .02), (.2, 1, .1)
P, LAMBDA, MU = (.005, .6, .006), (1e-3, 1, .2), (0, 3, .1)
COMMON = {'beta': (8, 26, 1), 'slack': (-.5, MOST, 5e-3), 'sigma': (1, 150, 3), 'theta': (.5, 130, 3), 'nest': (.5, 200, 3)}
OF_LABEL = {
    'active': {'phi': (-.1, .5, .01), 'a': (0, 60, 2), 'root': (1e-3, 1, .06), 'o': (1e-3, 1, .1), 'u': (1e-3, 1, .1), 'cap': (1e-3, 25, 1)},
    'passive': {'w': (.05, 1, .02)},
    'singletons': {}, 'b': {},                                    # b: the conditions with b only
}
OF_B = {
    'low': {'Ph': (.05, .8, .015), 'nu': (.05, .95, .06), 'l1': L12, 'l2': L12, 'p1': P12, 'p2': P12, 'g1': G12, 'g2': G12, 'o1': O12, 'o2': O12},
    'mid': {'p': P, 'lambda': LAMBDA, 'l': (1e-5, 1, .2), 'mu': MU, 'delta': (1e-6, .2, .004), 'm': (0, 1, .015), 'ot': (.2, 1, .1)},
    'high': {'p': P, 'lambda': LAMBDA, 'mu': MU},
}


# ---------------------------------------------------------------- the conditions at one point (z, b)
def H(x):
    """H_+"""
    return 5 / 8 + STAR / 2 - x * x / 2 - x / 2


def D(x, w, v):
    return 5 / 4 + RAISE - w - x / 2 - v * (x - 1 / 2)


def loss(l, delta, rho, ot, beta, theta):
    """1 - h_0, the number n with (1 - h_0) L_z = n (o_z - o_t)^2/(beta + o_z Theta_0)^2, as in (50), and the conditions on delta, h_0 and o_t"""
    gt = l * (beta + theta) / (beta + ot * theta) ** 2
    h = 1 - ot ** 2 * gt / (delta * (1 - delta / rho))
    return h, beta ** 2 * gt, [('delta < rho', rho - delta - 1e-4), ('h_0', h - .02), ('o_t', (ot * (theta + 2 * beta) - beta) / 50 - 1e-5)]


def of_b(region, v, beta, theta, nest, b):
    """what the conditions at (z, b) need for this b, with D(b) >= plus and D(-b) >= minus on E_0, and the conditions with b only"""
    k = (1 - b * b) / 4
    if region == 'low':
        Ph, nu, l1, l2, p1, p2, g1, g2, o1, o2 = v
        Nh = k / Ph
        c1, c2, plus, minus = (1 - nu) * Ph, nu * Nh, g1 + nu * Ph, g2 + (1 - nu) * Nh
        (r1, n1, first), (r2, n2, second) = loss(l1, c1 - p1, g1 - p1, o1, beta, theta), loss(l2, c2 - p2, g2 - p2, o2, beta, theta)
        q = {x: y for x, y in locals().items() if x in 'k Ph Nh nu l1 l2 p1 p2 g1 g2 o1 o2 c1 c2 plus minus r1 r2 n1 n2'.split()}
        return q, [('delta > 0', c1 - p1 - 1e-3), ('delta > 0', c2 - p2 - 1e-3)] + first + second
    k0 = ca.fmax(k, 1e-9)
    if region == 'high':
        (p, lam, mu), rest = v, 0
        r, m, more, conditions = p, p + lam / beta, {}, []
    else:
        p, lam, l, mu, delta, m, o_t = v
        rest = 1 - mu ** 2 * p ** 2 / (k0 * lam)
        r, rho = p + delta + lam * rest / (beta * rest + nest), m - p - lam / beta
        h, n, conditions = loss(l, delta, rho, o_t, beta, theta)
        more = {'l': l, 'delta': delta, 'o_t': o_t, 'h': h, 'n': n}
        conditions.append(('lambda + l', 1 - lam - l))
    return ({'k': k0, 'p': p, 'lam': lam, 'mu': mu, 'plus': m, 'minus': k0 / r, 'rest': rest} | more,
            [('mu', k * lam / p ** 2 - mu ** 2 - 1.2e-3 * k)] + conditions)


def active_point(region, q, z, b, beta, slack, sigma, theta, nest, phi, a, root, o, u, cap):
    low = slack * ca.fmin(1, FLOOR + ((z - STAR) ** 2 + (b - STAR) ** 2) / .0016)                # near (a*, a*) the slack counts less
    f, quarter = H(z) - phi, (1 - z * z) / 4
    d, tau, x, eps = beta + a - 1 / f, ca.sqrt(quarter) / f, a + o * (sigma - cap), 1 - root ** 2 / o
    Pz, Nz, qz = D(z, f, b) - low, D(z, f, -b) - low, D(-z, quarter / f, -b) - low
    mz, c = D(-z, quarter / f, b) - low - tau ** 2 / d, 1 / (beta + x)
    hat = (1 - o) * (beta * (1 + o) + x) * c ** 2
    L = lambda ot: ((o - ot) / (beta + o * theta)) ** 2
    if region == 'low':
        k, nu = q['k'], q['nu']
        Pt, Nt = Pz + (1 - q['l1']) * hat, Nz + (1 - q['l2']) * hat
        return [('2 P', q['r1'] * (Pt + q['l1'] * c - q['Ph']) - q['n1'] * L(q['o1'])), ("2 P'", Pt - q['p1'] - nu * q['Ph']),
                ('2 N', q['r2'] * (Nt + q['l2'] * c - q['Nh']) - q['n2'] * L(q['o2'])), ("2 N'", Nt - q['p2'] - (1 - nu) * q['Nh']),
                ('3 q', qz - tau ** 2 / d - q['g2'] - (1 - nu) ** 2 * k / (q['p1'] + (q['c1'] - q['p1']) * eps)),
                ('3 m', mz - q['g1'] - nu ** 2 * k / (q['p2'] + (q['c2'] - q['p2']) * eps))]
    k, p, lam, mu = q['k'], q['p'], q['lam'], q['mu']
    ey = 1 - root ** 2 / u; ez = q['rest'] * ey / (beta * q['rest'] * ey + nest) if region == 'mid' else 0
    pz, part = p + lam * ez + (q['delta'] * eps if region == 'mid' else 0), 1 - beta * ez
    h, e = mu * p * root * part / pz, qz - k / pz
    B = d - (mu * p * root) ** 2 * part * (beta / lam + part / pz) / k
    g = [('1', Pz - p), ('2', Nz + hat - q['minus']), ('3', mz - q['plus']), ('5 q', e), ('5', (e * B - (h - tau) ** 2) * .3)]
    return g + [('4', q['h'] * (Pz - p - q['delta'] + q['l'] * c) - q['n'] * L(q['o_t']))] if region == 'mid' else g


def on_E0(q, b, slack, *labels):
    """D(b) and D(-b) at labels x of E_0 with the weights w"""
    return [('E_0', D(x, w, v) - slack - e) for v, e in ((b, q['plus']), (-b, q['minus'])) for x, w in labels]


@cache
def functions(region, what):
    """names of the conditions, and casadi functions: (unknowns at one point, parameters) -> conditions; conditions and Jacobian; Hessian"""
    common, label, table = (ca.SX.sym(q, len(bounds)) for q, bounds in (('c', COMMON), ('z', OF_LABEL[what]), ('t', OF_B[region])))
    parameters = ca.SX.sym('p', 2)
    (beta, slack, sigma, theta, nest), (z, b) = ca.vertsplit(common), ca.vertsplit(parameters)
    q, only_b = of_b(region, ca.vertsplit(table), beta, theta, nest, b)
    if what == 'b':
        g = only_b
    elif what == 'singletons':
        g = on_E0(q, b, slack, (1, 0), (0, 1 / 2))                                              # the singleton -1 needs less
    elif what == 'passive':
        g = on_E0(q, b, slack, (z, label), (-z, (1 - z * z) / (4 * label)))
    else:
        g = active_point(region, q, z, b, beta, slack, sigma, theta, nest, *ca.vertsplit(label))
    x, y, g_all = ca.vertcat(common, label, table), ca.SX.sym('y', len(g)), ca.vertcat(*(v for _, v in g))
    J, hess = ca.jacobian(g_all, x), ca.hessian(ca.dot(y, g_all), x)[0]
    return ([name for name, _ in g], ca.Function('g', [x, parameters], [g_all]), ca.Function('j', [x, parameters], [g_all, J]),
            ca.Function('h', [x, parameters, y], [hess]))


# ---------------------------------------------------------------- one family
def with_middles(nodes):
    """the nodes and the middles of the cells, near a* also the quarters, and next to it the eighths; and which of them are nodes"""
    distance = np.minimum(abs(nodes[1:] - STAR), abs(nodes[:-1] - STAR))
    parts = np.where(distance < .0051, 8, np.where(distance < .013, 4, 2))                       # of each cell
    points = np.unique(np.concatenate([nodes] + [np.linspace(x, y, n + 1) for x, y, n in zip(nodes, nodes[1:], parts)]))
    return points, np.isin(points, nodes)


to_casadi = lambda A: ca.DM(sp.csc_matrix(A).sorted_indices())                                  # casadi reads the matrices of scipy only with sorted rows


def between(s, sets):
    """s is the middle of two others of the sets (a list of counts for each group): then what they ask of the caps is enough"""
    for i, j in combinations([i for i, n in enumerate(s) if n], 2):
        a, b = list(s), list(s)
        a[i], a[j], b[i], b[j] = s[i] + 1, s[j] - 1, s[i] - 1, s[j] + 1
        if tuple(a) in sets and tuple(b) in sets:
            return True
    return False


class Program:
    """unknowns x with their first values (those of the family), bounds and units, and the points at which the conditions are asked"""
    failures = 0

    def __init__(self, family):
        self.family, self.where, self.groups, self.table = family, {}, [], np.empty((4, 0))      # rows: first value, least, largest, unit
        number = lambda v: np.array(v) / UNIT
        self.classes, self.sets = family['classes'], {tuple(s) for s in family['sets']}
        self.b = {r: number(family[r]['b']) for r in OF_B}
        self.nodes = [number(c['z']) for c in self.classes]
        self.active = [c for c, k in enumerate(self.classes) if k['kind'] == 'active']
        for q, bounds in COMMON.items():
            self.unknown(q, bounds, number([family.get(q, 0)]))                                 # the slack is not in the file
        for c, k in enumerate(self.classes):
            for q, bounds in OF_LABEL[k['kind']].items():
                if q != 'cap':
                    self.unknown((q, c), bounds, number(k[q]))
        self.unknown('caps', OF_LABEL['active']['cap'], number(family['caps']))
        for r in self.b:
            for q, bounds in OF_B[r].items():
                self.unknown((r, q), bounds, number(family[r][q]))
        self.nest()
        self.table[1:3, self.where['high', 'mu'][-2:]] = 0                                      # mu = 0 on the last cell of high
        self.first, self.lo, self.hi, self.unit = self.table
        self.first = np.clip(self.first, self.lo, self.hi)
        self.points()
        self.linear()

    def unknown(self, key, bounds, first):
        self.where[key] = self.table.shape[1] + np.arange(len(first))
        self.table = np.hstack([self.table, np.broadcast_arrays(first, *bounds)])

    def nest(self):
        """a nested number N(n) for each list n of numbers of pairs in the groups that is part of a set, and the rows (n, n less one pair, a, u):
        N(n) >= a + u N(n less one pair) at each node of the classes of this pair; len(parts): no pair is left"""
        parts = sorted({n for s in self.sets for n in product(*(range(t + 1) for t in s)) if any(n)}, key=sum)
        at, N, rows = {n: i for i, n in enumerate(parts)}, np.array([*map(verifier.nested(self.classes), parts)]) / UNIT, []
        for i, n in enumerate(parts):
            for c in self.active:
                g = self.classes[c]['group']
                if n[g]:
                    rows += [(i, at.get(n[:g] + (n[g] - 1,) + n[g + 1:], len(parts)), *t) for t in zip(self.where['a', c], self.where['u', c])]
        whole = [at[s] for s in self.sets]
        self.table[0, self.where['nest']] = N[whole].max()
        self.unknown('nests', (0, 300, 3), N)
        self.nested = np.array(rows), np.array(whole)

    def group(self, region, what, z, b, c=None, first=True):
        """points of one kind: the matrix that takes x to the unknowns at each point, the parameters, and which conditions the next solution
        takes (chosen): those at the points marked in first"""
        n = len(b)

        def interpolate(x, nodes, rows):
            t = np.interp(x, nodes, np.arange(len(nodes)))                                      # 2.25: in the cell after the node 2, at a quarter of it
            i, j = np.floor(t).astype(int), np.ceil(t).astype(int)
            return [(rows[i], 1 - (t - i)), (rows[j], t - i)]
        columns = [[(self.where[q][0], np.ones(n))] for q in COMMON]
        columns += [[(self.where['caps'][self.classes[c]['group']], np.ones(n))] if q == 'cap' else interpolate(z, self.nodes[c], self.where[q, c])
                    for q in OF_LABEL[what]]
        columns += [interpolate(b, self.b[region], self.where[region, q]) for q in OF_B[region]]
        m = len(columns)
        parts = [(np.arange(n) * m + j, np.broadcast_to(col, n), v) for j, column in enumerate(columns) for col, v in column]
        rows, cols, values = (np.concatenate(v) for v in zip(*parts))
        A = sp.csr_matrix((values, (rows, cols)), (n * m, len(self.first)))
        parameters = np.stack(np.broadcast_arrays(0. if z is None else z, b), 1)
        chosen = np.repeat(np.broadcast_to(first, n)[:, None], len(functions(region, what)[0]), 1)
        self.groups.append({'region': region, 'what': what, 'm': m, 'A': A, 'parameters': parameters, 'chosen': chosen})

    def at(self, region, c, z, b, first=True):
        """the points (z, b) of a class (or, for c = None, the points b)"""
        if c is None:
            for what in ['b'] + ['singletons'] * self.family['singletons']:
                self.group(region, what, None, b, first=first)
        else:
            self.group(region, self.classes[c]['kind'], np.clip(z, 1e-6, 1 - 1e-6), b, c, first)

    def points(self):
        for r in self.b:
            b, b_node = with_middles(self.b[r])
            self.at(r, None, None, b, b_node)
            for c, nodes in enumerate(self.nodes):
                z, z_node = with_middles(nodes)
                self.at(r, c, np.tile(z, len(b)), np.repeat(b, len(z)), np.tile(z_node, len(b)) & np.repeat(b_node, len(z)))

    def linear(self):
        """the conditions on the caps, and what kappa <= o, kappa <= u, a <= o cap need at the nodes"""
        cap = self.where['caps']
        rows = np.r_[np.eye(len(cap)), np.array([s for s in self.sets if not between(s, self.sets)])]
        A = sp.lil_matrix((len(rows), len(self.first)))
        A[:, cap], A[:, self.where['sigma'][0]], A[:len(cap), self.where['theta'][0]] = -rows / 10, .1, -.1
        self.sums = A.tocsr()
        at = lambda q: np.concatenate([self.where[q, c] for c in self.active]).tolist()
        self.pairs = at('o'), at('u'), at('root'), at('a'), np.repeat([cap[self.classes[c]['group']] for c in self.active], [len(self.nodes[c]) for c in self.active]).tolist()

    def solve(self, first):
        """the largest slack, with IPOPT, from the numbers first; the unknowns are measured in their units"""
        size, n = self.unit, len(first)
        y, conditions, jacobians, hessian, multipliers = ca.MX.sym('y', n), [], [], ca.MX(n, n), []
        diagonal = lambda row, m: ca.diagcat(*ca.horzsplit(row, m))                             # the matrices of the points, along the diagonal
        for group in self.groups:
            _, _, fj, fh = functions(group['region'], group['what'])
            points = np.nonzero(group['chosen'].any(1))[0]
            if not len(points):
                continue
            N, m, ng, keep = len(points), group['m'], group['chosen'].shape[1], np.nonzero(group['chosen'][points].ravel())[0]
            A = to_casadi(group['A'][(points[:, None] * m + np.arange(m)).ravel()] @ sp.diags(size))
            parameters = ca.DM(group['parameters'][points].T)
            x = ca.reshape(A @ y, m, N)
            g, J = fj.map(N)(x, parameters)
            choose = to_casadi(sp.eye(ng * N, format='csr')[keep])                             # the rows keep of the identity
            lam = ca.MX.sym('l', len(keep))
            h = fh.map(N)(x, parameters, ca.reshape(ca.densify(choose.T @ lam), ng, N))
            conditions.append(choose @ ca.vec(g)), multipliers.append(lam)
            jacobians.append(choose @ (diagonal(J, m) @ A))
            hessian += ca.mtimes([A.T, diagonal(h, m), A])
        A, x, (o, u, root, a, cap) = to_casadi(self.sums @ sp.diags(size)), y * ca.DM(size), self.pairs
        (rows, whole), N = self.nested, ca.vertcat(x[self.where['nests'].tolist()], 0)
        i, less, a_i, u_i = rows.T.tolist()
        last = ca.vertcat(x[o] - x[root] ** 2, x[u] - x[root] ** 2, (x[o] * x[cap] - x[a]) / 10,
                          (N[i] - x[a_i] - x[u_i] * N[less]) / 30, (x[int(self.where['nest'][0])] - N[whole.tolist()]) / 30)
        lam, lam_last, factor = ca.MX.sym('l', A.shape[0]), ca.MX.sym('l', last.shape[0]), ca.MX.sym('f')
        g, J = ca.vertcat(*conditions, A @ y, last), ca.vertcat(*jacobians, ca.MX(A), ca.jacobian(last, y))
        i, p, every = int(self.where['slack'][0]), ca.MX.sym('p', 0, 1), ca.vertcat(*multipliers, lam, lam_last)
        goal = -1000 * x[i] + 5e-4 * ca.sumsqr(to_casadi(self.bends()) @ y)                     # a small weight on the bends keeps the tables smooth
        hessian += ca.hessian(factor * goal + ca.dot(lam_last, last), y)[0]
        options = {'print_time': False, 'ipopt.print_level': 0, 'ipopt.sb': 'yes', 'ipopt.max_wall_time': float(CUT), 'ipopt.max_iter': 400,
                   'ipopt.mumps_mem_percent': 100,                                              # the default reserves 11 times what is needed
                   'ipopt.mu_init': STARTS[self.failures % len(STARTS)],
                   'ipopt.tol': 1e-7, 'ipopt.dual_inf_tol': 1e-4, 'ipopt.compl_inf_tol': 1e-6, 'ipopt.constr_viol_tol': 1e-9,
                   'ipopt.acceptable_tol': 1e-5, 'ipopt.bound_relax_factor': 0., 'ipopt.nlp_scaling_method': 'none',
                   'ipopt.bound_push': 1e-4, 'ipopt.bound_frac': 1e-4, 'ipopt.slack_bound_push': 1e-6, 'ipopt.slack_bound_frac': 1e-6,
                   'jac_g': ca.Function('jac_g', [y, p], [g, J], ['x', 'p'], ['g', 'jac_g_x']),
                   'hess_lag': ca.Function('h', [y, p, factor, every], [ca.triu(hessian)],
                                           ['x', 'p', 'lam_f', 'lam_g'], ['triu_hess_gamma_x_x'])}
        solver = ca.nlpsol('solver', 'ipopt', {'x': y, 'f': goal, 'g': g}, options)
        value, first = ca.Function('g', [y], [g]), first.copy()
        for first[i] in (-1e-4, -3e-4, -1e-3, -3e-3, -1e-2, -3e-2, -.1, -.2, -.4):              # so low that the conditions hold at the start
            if value(first / size).full().min() > -1e-9:
                break
        result, stats = solver(x0=first / size, lbx=self.lo / size, ubx=self.hi / size, lbg=0, ubg=ca.inf), solver.stats()
        x = np.clip(result['x'].full().ravel() * size, self.lo, self.hi)
        solved = value(x / size).full().min() > -1e-8 and x[i] > -5e-7                          # whatever the status: the exact check decides
        self.failures += not solved
        return x, solved, f"{stats['return_status']}, {stats['iter_count']} steps"

    def values(self, x):
        """for each group the values of all its conditions"""
        for group in self.groups:
            n, m = len(group['parameters']), group['m']
            yield group, functions(group['region'], group['what'])[1].map(n)((group['A'] @ x).reshape(n, m).T, group['parameters'].T).full().T

    def least(self, x):
        """the least value of all the conditions, with the slack 0"""
        x = x.copy()
        x[self.where['slack']] = 0
        return min(value.min() for _, value in self.values(x))

    def choose(self, x):
        """ask also for the conditions that are violated or nearly so at x; the least value of all the conditions, and the number of the new ones"""
        least, count = 0, 0
        for group, value in self.values(x):
            more = (value < NEARLY) & ~group['chosen']
            group['chosen'] |= more
            least, count = min(least, value.min()), count + more.sum()
        return least, count

    def bends(self):
        """one row for each inner node of a table: the value there less the one interpolated between its neighbours; the same in all units"""
        out = []
        for key, i in self.where.items():
            if isinstance(key, tuple) and len(i) > 2:
                nodes = self.b[key[0]] if key[0] in self.b else self.nodes[key[1]]
                t = (nodes[1:-1] - nodes[:-2]) / (nodes[2:] - nodes[:-2])
                out.append(sp.diags([t - 1, np.ones(len(t)), -t], i[:3], (len(t), len(self.first))))
        return sp.vstack(out)

    def export(self, x):
        """the family in integers in units 10^-8; the rounding keeps what has to hold exactly at the nodes"""
        units = lambda key: [round(t * UNIT) for t in x[self.where[key]].tolist()]
        up = lambda n, d=UNIT: -(-n // d)                                                       # n/d rounded upwards
        out = self.family | {q: units(q)[0] for q in COMMON if q != 'slack'} | {'classes': []}  # name, singletons, sets, kinds and nodes stay as they are
        out['caps'] = [cap + 100 for cap in units('caps')]
        for c, k in enumerate(self.classes):
            k = k | {q: units((q, c)) for q in OF_LABEL[k['kind']] if q != 'cap'}
            if c in self.active:
                for q in 'ou':
                    k[q] = [min(max(v, up(r * r)), UNIT) for v, r in zip(k[q], k['root'])]
                k['a'] = [max(0, min(a, o * out['caps'][k['group']] // UNIT)) for a, o in zip(k['a'], k['o'])]
            out['classes'].append(k)
        out['sigma'] = max([out['sigma'] + round(ROOM * UNIT)] + [sum(n * cap for n, cap in zip(s, out['caps'])) for s in out['sets']])

        out['nest'] = max(map(verifier.nested(out['classes']), self.sets))
        least = up(out['beta'] * UNIT, out['theta'] + 2 * out['beta'])                          # of o_1, o_2, o_t
        for r in self.b:
            out[r] = out[r] | {q: units((r, q)) for q in OF_B[r]}
            for q in {'o1', 'o2', 'ot'} & out[r].keys():
                out[r][q] = [min(UNIT, max(v, least)) for v in out[r][q]]
        out['mid']['l'] = [min(l, UNIT - v) for l, v in zip(out['mid']['l'], out['mid']['lambda'])]
        return out


def rejected(family):
    """(region, class or None) -> the points (z, b) at which the exact check fails, at most one for each cell"""
    fam, out = verifier.Family(family), {}
    for c, i in fam.zcells:
        for j, (region, _) in enumerate(fam.bcells):
            try:
                verifier.search(fam, c, i, [j])
            except verifier.Reject as e:
                _, _, _, z, _, b, *_ = e.args                                                    # name, region, 'z', number, 'b', number, ...
                out.setdefault((region, c), []).append((z, b))
    return out


def improve(family, rounds=20):
    """solutions and exact checks in turn.  Each solution begins at the start file or at the last solution, where the conditions hold better"""
    began, program, solved = time.time(), Program(family), False
    x = program.first
    for turn in range(rounds):
        if program.failures == 2 * len(STARTS):
            break
        x, solved, message = program.solve(max((program.first, x), key=program.least))
        least, count = program.choose(x if solved else program.first)
        good, out, bad = solved and least > -1e-8, program.export(x), {}
        message = f"{family['name']} round {turn}: {message}, slack {x[program.where['slack']][0]:.2e}, on all points {least:.0e}, {count} conditions more, "
        if good:
            bad = rejected(out)
            message += f'the exact check rejects {sum(map(len, bad.values()))} cells, '
        print(f'{message}{time.time() - began:.0f} s', flush=True)
        if good and not bad:
            return out
        for (region, c), points in bad.items():
            program.at(region, c, *np.array(points).T)
        if solved and not count and not bad:
            break
    raise RuntimeError('no solution')


def one(family, folder):
    """improve one family and write it to its own file; a family that is already there is not done again"""
    path = os.path.join(folder, family['name'] + '.json')
    if not os.path.exists(path):
        try:
            out = improve(family)
        except Exception as e:                                                                  # nothing is lost: the other families go on
            print(family['name'], 'FAILED', repr(e)[:200], flush=True)
            return None
        with open(path, 'w', newline='\n') as file:
            json.dump(out, file, separators=(',', ':'))
        print(family['name'], 'ACCEPTED', flush=True)
    with open(path) as file:
        return json.load(file)


def main(argv):
    option = lambda name, default: argv[argv.index(name) + 1] if name in argv else default
    with open(argv[2]) as file:
        families = json.load(file)['families']
    names = option('--family', ','.join(f['name'] for f in families)).split(',')
    families = [f for f in families if f['name'] in names]
    os.makedirs(argv[1] + '.d', exist_ok=True)
    with ProcessPoolExecutor(int(option('--jobs', 1)), max_tasks_per_child=1) as pool:
        done = [f for f in pool.map(one, families, [argv[1] + '.d'] * len(families)) if f]
    with open(argv[1], 'w', newline='\n') as file:
        json.dump({'families': done}, file, separators=(',', ':'))
    print('written', argv[1], len(done), 'of', len(families), 'families')


if __name__ == '__main__':
    main(sys.argv)
