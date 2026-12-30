"""GENERATOR of five_pairs.json, the numbers of the families of Lemma 31 of the paper.

Not part of the proof: the verifiers read only the file.  For each family of the start file, with its classes, its "from" and the sets of
five classes that fit it, the common slack of the conditions of Lemma 28 (b <= b_1) and of Lemma 27 (b >= b_1) is made as large as possible
(at most 5e-4), and the same sets have to fit again.  Unknowns: beta, Sigma, Theta_0, the caps, and the values at the nodes of all
functions of z and of b.  Conditions: at the nodes and at the middles of the cells, next to a* also at quarters and eighths of the cells,
and on four small circles around (a*, a*); the first solution takes only those at the nodes and on the circles, the next ones also those
that were violated.  The slack e lowers the elements of D(b) and D(-b); on the labels near a* it is multiplied by the square of the
distance from (a*, a*), because at this point there is equality.  Then verify_five_pairs.py checks the family; each point that it
rejects becomes a condition of the next solution, until it accepts the family.

The optimiser is IPOPT with the exact derivatives of casadi.  The conditions are written for one point (z, b) and mapped over all points;
the Jacobian and the Hessian are put together from the small ones.  The problem is not convex.  From numbers for very different
classes IPOPT ends in a worse local optimum or finds nothing; for a parameter between .28 and .5 there are two optima, and the one with
root_z near .8 for that class has no positive slack next to parameters below .861 (in five_pairs.json root_z is at most .433 there).  The
first numbers were found step by step, from families for at most four pairs and single sets of parameters to short intervals and then to
longer ones.  Names as in the file; verify_five_pairs.py says what they are called in the paper.

Usage:  python gen_five_pairs.py OUT.json START.json [--family NAME,NAME] [--jobs N]
START.json is a file in the format of the certificate, for example five_pairs.json itself.  Needs numpy, scipy and casadi.
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import combinations, combinations_with_replacement
from math import floor

import casadi as ca
import numpy as np
import scipy.sparse as sp

import verify_five_pairs as verifier

STAR, UNIT = np.sqrt(3) / 2, verifier.UNIT
MOST_SLACK, ROOM = 5e-4, 1.2e-5                                   # ROOM: Sigma in the file is larger by this, for the rounding of the caps
CIRCLES = (.001, .004, .008, .0119)
NEARLY = 1e-3                                                     # a condition with a smaller value counts in the next solution

# least and largest value of the unknowns, and the unit in which the optimiser sees them
P12, L12, G12, O12 = (.005, .6, .02), (1e-4, 1, .2), (.01, 1, .02), (.2, 1, .1)
P, LAMBDA, MU = (.005, .6, .006), (1e-3, 1, .2), (0, 3, .1)
COMMON = {'beta': (8, 26, 1), 'slack': (-.5, MOST_SLACK, 5e-3), 'sigma': (1, 150, 3), 'theta': (.5, 130, 3)}
OF_LABEL = {
    'active': {'phi': (-.1, .5, .01), 'a': (0, 60, 2), 'root': (1e-3, 1, .06), 'o': (1e-3, 1, .1), 'cap': (1e-3, 25, 1)},
    'passive': {'w': (.05, 1, .02)},
    'b': {},                                                      # the conditions with b only
}
OF_B = {
    'low': {'Ph': (.05, .8, .015), 'nu': (.05, .95, .06), 'l1': L12, 'l2': L12, 'p1': P12, 'p2': P12, 'g1': G12, 'g2': G12, 'o1': O12, 'o2': O12},
    'mid': {'p': P, 'lambda': LAMBDA, 'l': (1e-5, 1, .2), 'mu': MU, 'delta': (1e-6, .2, .004), 'm': (0, 1, .015), 'ot': (.2, 1, .1)},
    'high': {'p': P, 'lambda': LAMBDA, 'mu': MU},
}
form = lambda region: {'zero': 'low', 'star': 'high'}.get(region, region)                  # star, around a*: the numbers (64) have the form of high


# ---------------------------------------------------------------- the conditions at one point (z, b)
def H(x, sign):
    return 5 / 8 + sign * STAR / 2 - x * x / 2 - sign * x / 2


def D(x, w, v):
    return 5 / 4 - w - x / 2 - v * (x - 1 / 2)


def loss(l, delta, rho, ot, beta, theta):
    """1 - h_0, and the number n with (1 - h_0) L_z = n (o_z - o_t)^2/(beta + o_z Theta_0)^2, as in (50)"""
    gt = l * (beta + theta) / (beta + ot * theta) ** 2
    return 1 - ot ** 2 * gt / (delta * (1 - delta / rho)), beta ** 2 * gt


def of_b(region, v, beta, sigma, theta, b):
    """what the conditions at (z, b) need for this b, and the conditions with b only: name, value, 1 if the slack counts"""
    k, single = (1 - b * b) / 4, 3 / 4 - b / 2
    ot = lambda x: ('o_t', (x * (theta + 2 * beta) - beta) / 50 - 1e-5, 0)
    if region == 'low':
        Ph, nu, l1, l2, p1, p2, g1, g2, o1, o2 = v
        Nh = k / Ph
        c1, c2, e1, e2 = (1 - nu) * Ph, nu * Nh, g1 + nu * Ph, g2 + (1 - nu) * Nh
        (r1, n1), (r2, n2) = loss(l1, c1 - p1, g1 - p1, o1, beta, theta), loss(l2, c2 - p2, g2 - p2, o2, beta, theta)
        q = {x: y for x, y in locals().items() if x in 'k Ph Nh nu l1 l2 p1 p2 g1 g2 o1 o2 c1 c2 e1 e2 r1 r2 n1 n2'.split()}
        return q, [('single', single - e1, 1), ('single', single - e2, 1), ('delta < rho', g1 - c1 - 1e-4, 0), ('delta < rho', g2 - c2 - 1e-4, 0),
                   ('delta > 0', c1 - p1 - 1e-3, 0), ('delta > 0', c2 - p2 - 1e-3, 0), ('h_0', r1 - .02, 0), ('h_0', r2 - .02, 0), ot(o1), ot(o2)]
    k0 = ca.fmax(k, 1e-9)
    if region == 'high':
        (p, lam, mu), rest = v, 0
        r, m, more, conditions = p, p + lam / beta, {}, []
    else:
        p, lam, l, mu, delta, m, o_t = v
        rest = 1 - mu ** 2 * p ** 2 / (k0 * lam)
        r, rho = p + delta + lam * rest / (beta * rest + sigma), m - p - lam / beta
        h, n = loss(l, delta, rho, o_t, beta, theta)
        more = {'l': l, 'delta': delta, 'o_t': o_t, 'h': h, 'n': n}
        conditions = [('lambda + l', 1 - lam - l, 0), ('delta < rho', rho - delta - 1e-4, 0), ('h_0', h - .02, 0), ot(o_t)]
    return ({'k': k0, 'p': p, 'lam': lam, 'mu': mu, 'm': m, 'r': r, 'rest': rest} | more,
            [('mu', k * lam / p ** 2 - mu ** 2 - 1.2e-3 * k, 0), ('single', single - m, 1), ('single -b', single - k / r, 1)] + conditions)


def active_point(region, q, z, b, far, room, beta, slack, sigma, theta, phi, a, root, o, cap):
    """far: factor of the slack; room: how much more than needed B_z has to be, on a class with a*"""
    low, f, quarter = slack * far, H(z, 1) - phi, (1 - z * z) / 4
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
    ez = q['rest'] * eps / (beta * q['rest'] * eps + sigma) if region == 'mid' else 0
    pz, part = p + lam * ez + (q['delta'] * eps if region == 'mid' else 0), 1 - beta * ez
    h, e = mu * p * root * part / pz, qz - k / pz
    B = d - room - (mu * p * root) ** 2 * part * (beta / lam + part / pz) / k
    g = [('1', Pz - p), ('2', Nz + hat - k / q['r']), ('3', mz - q['m']), ('5 q', e), ('5', (e * B - (h - tau) ** 2) * .3)]
    return g + [('4', q['h'] * (Pz - p - q['delta'] + q['l'] * c) - q['n'] * L(q['o_t']))] if region == 'mid' else g


def passive_point(region, q, z, b, slack, w):
    plus, minus = (q['e1'], q['e2']) if region == 'low' else (q['m'], q['k'] / q['r'])
    return [('passive', D(x, v, sign * b) - slack - e) for sign, e in ((1, plus), (-1, minus)) for x, v in ((z, w), (-z, (1 - z * z) / (4 * w)))]


@cache
def functions(region, what):
    """names of the conditions, and casadi functions: (unknowns at one point, parameters) -> conditions; conditions and Jacobian; Hessian"""
    common, label, table = (ca.SX.sym(q, len(bounds)) for q, bounds in (('c', COMMON), ('z', OF_LABEL[what]), ('t', OF_B[region])))
    parameters = ca.SX.sym('p', 4)
    (beta, slack, sigma, theta), (z, b, far, room) = ca.vertsplit(common), ca.vertsplit(parameters)
    q, only_b = of_b(region, ca.vertsplit(table), beta, sigma, theta, b)
    if what == 'b':
        g = [(name, x - slack * far * t) for name, x, t in only_b]
    elif what == 'passive':
        g = passive_point(region, q, z, b, slack, label)
    else:
        g = active_point(region, q, z, b, far, room, beta, slack, sigma, theta, *ca.vertsplit(label))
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
    """s is the middle of two others of the sets (a list of counts for each class): then what they ask of the caps is enough"""
    for i, j in combinations([i for i, n in enumerate(s) if n], 2):
        a, b = list(s), list(s)
        a[i], a[j], b[i], b[j] = s[i] + 1, s[j] - 1, s[i] - 1, s[j] + 1
        if tuple(a) in sets and tuple(b) in sets:
            return True
    return False


class Program:
    """unknowns x with their first values (those of the family), bounds and units, and the points at which the conditions are asked"""

    def __init__(self, family):
        self.family, self.where, self.groups, self.table = family, {}, [], np.empty((4, 0))      # rows: first value, least, largest, unit
        number = lambda v: np.array([STAR if x == 'a*' else x / UNIT for x in v])
        self.b = {r: number(family[r]['b']) for r in ('zero', 'low', 'mid', 'high') if r in family}
        self.nodes = [number(c['z']) for c in family['classes']]
        self.active = [c for c, k in enumerate(family['classes']) if k['kind'] == 'active']
        for q, bounds in COMMON.items():
            self.unknown(q, bounds, number([family.get(q, 0)]))                                 # the slack is not in the file
        for c, k in enumerate(family['classes']):
            for q, bounds in OF_LABEL[k['kind']].items():
                self.unknown((q, c), bounds, number([k[q]] if q == 'cap' else k[q]))
            if 'a*' in k['z']:                                                                  # the values that a* asks for
                j = k['z'].index('a*')
                self.table[1:3, self.where['phi', c][j - 1:j + 2]] = 0
                self.table[1:3, [self.where['root', c][j], self.where['o', c][j]]] = 1
        for r in self.b:
            for q, bounds in OF_B[form(r)].items():
                self.unknown((r, q), bounds, number(family[r][q]))
        self.table[1:3, self.where['high', 'mu'][-2:]] = 0                                      # mu = 0 on the last cell of high
        self.first, self.lo, self.hi, self.unit = self.table
        self.first = np.clip(self.first, self.lo, self.hi)
        self.points()
        self.linear()

    def unknown(self, key, bounds, first):
        self.where[key] = self.table.shape[1] + np.arange(len(first))
        self.table = np.hstack([self.table, np.broadcast_arrays(first, *bounds)])

    def group(self, region, what, z, b, c=None, far=1., room=0., keep=lambda name: True, first=True):
        """points of one kind: the matrix that takes x to the unknowns at each point, a constant part, the parameters, which conditions count
        (keep), and which of them the next solution takes (chosen): those at the points marked in first"""
        n = len(b)
        keep = np.stack([np.broadcast_to(keep(name), n) for name in functions(form(region), what)[0]], 1)
        columns = [[(self.where[q][0], np.ones(n))] for q in COMMON]
        constant = np.zeros((n, len(COMMON) + len(OF_LABEL[what]) + len(OF_B[form(region)])))

        def interpolate(x, nodes, rows):
            t = np.interp(x, nodes, np.arange(len(nodes)))                                      # 2.25: in the cell after the node 2, at a quarter of it
            i, j = np.floor(t).astype(int), np.ceil(t).astype(int)
            return [(rows[i], 1 - (t - i)), (rows[j], t - i)]
        for q in OF_LABEL[what]:
            rows = self.where[q, c]
            columns.append([(rows[0], np.ones(n))] if q == 'cap' else interpolate(z, self.nodes[c], rows))
        if region == 'star':
            p = H(b, -1)
            constant[:, -3:] = np.c_[p, np.ones(n), np.where(b < STAR, 1, np.sqrt((1 - b * b) / 4) / p)]
        else:
            columns += [interpolate(b, self.b[region], self.where[region, q]) for q in OF_B[form(region)]]
        m = constant.shape[1]
        parts = [(np.arange(n) * m + j, np.broadcast_to(col, n), v) for j, column in enumerate(columns) for col, v in column]
        rows, cols, values = (np.concatenate(v) for v in zip(*parts))
        A = sp.csr_matrix((values, (rows, cols)), (n * m, len(self.first)))
        parameters = np.stack(np.broadcast_arrays(0. if z is None else z, b, far, room), 1)
        self.groups.append({'region': form(region), 'what': what, 'm': m, 'A': A, 'constant': constant, 'parameters': parameters, 'keep': keep,
                            'chosen': keep & np.broadcast_to(first, n)[:, None]})

    def at(self, region, c, z, b, first=True):
        """the points (z, b) of a class (or, for c = None, the points b)"""
        star = region == 'star'
        if c is None:
            return self.group(region, 'b', None, b, far=0. if star else 1., keep=lambda name: not star or name == 'single', first=first)
        nodes, z = self.nodes[c], np.clip(z, 1e-6, 1 - 1e-6)
        if c not in self.active:
            return self.group(region, 'passive', z, b, c, first=first)
        main = STAR in nodes[1:-1]
        near = main or min(abs(nodes[[0, -1]] - STAR)) < .03
        flat = np.interp(z, nodes, self.hi[self.where['phi', c]]) == 0                              # there phi = 0, and 27(1) holds in the region star by (63)
        self.group(region, 'active', z, b, c, np.minimum(1, ((z - STAR) ** 2 + (b - STAR) ** 2) / .01) if near else 1.,
                   .03 if main else 0., lambda name: name != '1' or ~(star & main & flat), first)

    def points(self):
        left, right = self.b['mid'][-1], self.b['high'][0]
        grids = {r: with_middles(b) for r, b in self.b.items()}
        grids['star'] = np.r_[np.linspace(left, STAR - (STAR - left) / 4, 10), np.linspace(STAR + (right - STAR) / 4, right, 10)], np.ones(20, bool)
        for r, (b, b_node) in grids.items():
            self.at(r, None, None, b, b_node)
            for c, nodes in enumerate(self.nodes):
                z, z_node = with_middles(nodes)
                self.at(r, c, np.tile(z, len(b)), np.repeat(b, len(z)), np.tile(z_node, len(b)) & np.repeat(b_node, len(z)))
        for c in self.active:
            nodes = self.nodes[c]
            if STAR in nodes[1:-1]:
                radius, angle = (v.ravel() for v in np.meshgrid(CIRCLES, np.arange(24) * np.pi / 12))
                z, b = STAR + radius * np.cos(angle), STAR + radius * np.sin(angle)
                inside = (nodes[0] <= z) & (z <= nodes[-1])
                z, b, radius = z[inside], b[inside], radius[inside]
                self.group('star', 'active', z, b, c, radius ** 2 / .01, .08, lambda name: name[0] == '5')

    def linear(self):
        """the conditions on the caps, and kappa <= o, a <= o cap at the nodes"""
        cap = np.array([self.where['cap', c][0] for c in self.active])
        caps = np.array([k.get('cap', 0) for k in self.family['classes']])
        sets = np.array([np.bincount(q, minlength=len(caps)) for q in combinations_with_replacement(range(len(caps)), 5)])
        sets = {tuple(s) for s in sets[sets @ caps <= self.family['sigma']][:, self.active]}         # the sets that fit
        sets = np.array([s for s in sets if not between(s, sets)])
        rows = np.r_[np.eye(len(self.active)), sets]
        A = sp.lil_matrix((len(rows), len(self.first)))
        A[:, cap], A[:, self.where['sigma'][0]], A[:len(self.active), self.where['theta'][0]] = -rows / 10, .1, -.1
        self.sums = A.tocsr()
        at = lambda q: np.concatenate([self.where[q, c] for c in self.active]).tolist()
        free = np.concatenate([self.nodes[c] != STAR for c in self.active])
        self.pairs = at('o'), at('root'), at('a'), np.repeat(cap, [len(self.nodes[c]) for c in self.active]).tolist(), free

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
            x = ca.reshape(A @ y + ca.DM(group['constant'][points].ravel()), m, N)
            g, J = fj.map(N)(x, parameters)
            choose = to_casadi(sp.eye(ng * N, format='csr')[keep])                             # the rows keep of the identity
            lam = ca.MX.sym('l', len(keep))
            h = fh.map(N)(x, parameters, ca.reshape(ca.densify(choose.T @ lam), ng, N))
            conditions.append(choose @ ca.vec(g)), multipliers.append(lam)
            jacobians.append(choose @ (diagonal(J, m) @ A))
            hessian += ca.mtimes([A.T, diagonal(h, m), A])
        A, x, (o, root, a, cap, free) = to_casadi(self.sums @ sp.diags(size)), y * ca.DM(size), self.pairs
        last = ca.vertcat((x[o] - x[root] ** 2)[np.nonzero(free)[0].tolist()], (x[o] * x[cap] - x[a]) / 10)
        lam, lam_last, factor = ca.MX.sym('l', A.shape[0]), ca.MX.sym('l', last.shape[0]), ca.MX.sym('f')
        g, J = ca.vertcat(*conditions, A @ y, last), ca.vertcat(*jacobians, ca.MX(A), ca.jacobian(last, y))
        bends = to_casadi(self.bends())                                                         # a small weight on them keeps the tables smooth
        i, p, every = int(self.where['slack'][0]), ca.MX.sym('p', 0, 1), ca.vertcat(*multipliers, lam, lam_last)
        goal = -1000 * x[i] + 5e-4 * ca.sumsqr(bends @ y)
        hessian += ca.hessian(factor * goal + ca.dot(lam_last, last), y)[0]
        options = {'print_time': False, 'ipopt.print_level': 0, 'ipopt.sb': 'yes', 'ipopt.max_wall_time': 900., 'ipopt.max_iter': 400,
                   'ipopt.mumps_mem_percent': 100,                                              # the default reserves 11 times what is needed
                   'ipopt.mu_init': 1e-5, 'ipopt.tol': 1e-7, 'ipopt.dual_inf_tol': 1e-4, 'ipopt.compl_inf_tol': 1e-6, 'ipopt.constr_viol_tol': 1e-9,
                   'ipopt.acceptable_tol': 1e-5, 'ipopt.bound_relax_factor': 0., 'ipopt.nlp_scaling_method': 'none',
                   'ipopt.bound_push': 1e-4, 'ipopt.bound_frac': 1e-4, 'ipopt.slack_bound_push': 1e-6, 'ipopt.slack_bound_frac': 1e-6,
                   'jac_g': ca.Function('jac_g', [y, p], [g, J], ['x', 'p'], ['g', 'jac_g_x']),
                   'hess_lag': ca.Function('h', [y, p, factor, every], [ca.triu(hessian)],
                                           ['x', 'p', 'lam_f', 'lam_g'], ['triu_hess_gamma_x_x'])}
        solver = ca.nlpsol('solver', 'ipopt', {'x': y, 'f': goal, 'g': g}, options)
        value, first = ca.Function('g', [y], [g]), first.copy()
        for first[i] in (-1e-4, -3e-4, -1e-3, -3e-3, -1e-2):                                    # so low that the conditions hold at the start
            if value(first / size).full().min() > -1e-9:
                break
        result = solver(x0=first / size, lbx=self.lo / size, ubx=self.hi / size, lbg=0, ubg=ca.inf)
        return np.clip(result['x'].full().ravel() * size, self.lo, self.hi), min(0, result['g'].full().min()), solver.stats()

    def values(self, x):
        """for each group the values of all its conditions; 1 for those that do not count"""
        for group in self.groups:
            n, m = len(group['parameters']), group['m']
            local = (group['A'] @ x).reshape(n, m) + group['constant']
            value = functions(group['region'], group['what'])[1].map(n)(local.T, group['parameters'].T).full().T
            yield group, np.where(group['keep'], value, 1)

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
            if len(i) > 2:
                nodes = self.b[key[0]] if key[0] in self.b else self.nodes[key[1]]
                t = (nodes[1:-1] - nodes[:-2]) / (nodes[2:] - nodes[:-2])
                out.append(sp.diags([t - 1, np.ones(len(t)), -t], i[:3], (len(t), len(self.first))))
        return sp.vstack(out)

    def export(self, x):
        """the family in integers in units 10^-8; the rounding keeps what has to hold exactly at the nodes"""
        units = lambda key: [round(t * UNIT) for t in x[self.where[key]].tolist()]
        out = self.family | {q: units(q)[0] for q in ('beta', 'sigma', 'theta')}                # name, from, kinds and nodes stay as they are
        out['sigma'] += round(ROOM * UNIT)
        out['classes'] = [k | {q: units((q, c)) for q in OF_LABEL[k['kind']]} for c, k in enumerate(out['classes'])]
        for c in self.active:
            t = out['classes'][c]
            t['cap'] = t['cap'][0] + 100
            t['o'] = [min(max(o, -(-r * r // UNIT)), UNIT) for o, r in zip(t['o'], t['root'])]
            t['a'] = [max(0, min(a, o * t['cap'] // UNIT)) for a, o in zip(t['a'], t['o'])]
        least = -(-out['beta'] * UNIT // (out['theta'] + 2 * out['beta']))                      # of o_1, o_2, o_t
        for r in self.b:
            out[r] = out[r] | {q: units((r, q)) for q in OF_B[form(r)]}
            for q in {'o1', 'o2', 'ot'} & out[r].keys():
                out[r][q] = [min(UNIT, max(v, least)) for v in out[r][q]]
        out['mid']['l'] = [min(l, UNIT - v) for l, v in zip(out['mid']['l'], out['mid']['lambda'])]
        for r, i in (('mid', -1), ('high', 0)):                                                 # next to a* p may not be larger than H_-(b)
            limit = floor(H(out[r]['b'][i] / UNIT, -1) * UNIT)
            if 0 < out[r]['p'][i] - limit < 150:
                out[r]['p'][i] = limit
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
                out.setdefault(('star' if region in ('left', 'right') else region, c), []).append((z, b))
    return out


def improve(family, rounds=20):
    """solutions and exact checks in turn.  Each solution begins at the start file or at the last solution, where the conditions hold better"""
    began, program = time.time(), Program(family)
    x = program.first
    for turn in range(rounds):
        x, violation, stats = program.solve(max((program.first, x), key=program.least))
        solved = stats['return_status'] in ('Solve_Succeeded', 'Solved_To_Acceptable_Level')
        least, count = program.choose(x if solved else program.first)
        good, out, bad = solved and least > -1e-8, program.export(x), {}
        message = f"{family['name']} round {turn}: {stats['return_status']}, {stats['iter_count']} steps, slack {x[program.where['slack']][0]:.2e}, "
        message += f'violation {violation:.0e}, on all points {least:.0e}, {count} conditions more, '
        if good:
            bad = rejected(out)
            message += f'the exact check rejects {sum(map(len, bad.values()))} cells, '
        print(f'{message}{time.time() - began:.0f} s', flush=True)
        if good and not bad:
            return out
        for (region, c), points in bad.items():
            program.at(region, c, *np.array(points).T)
        if not count and not bad:
            break
    raise RuntimeError(family['name'] + ': no solution')


def main(argv):
    option = lambda name, default: argv[argv.index(name) + 1] if name in argv else default
    with open(argv[2]) as file:
        families = json.load(file)['families']
    names = option('--family', ','.join(f['name'] for f in families)).split(',')
    with ProcessPoolExecutor(int(option('--jobs', 1)), max_tasks_per_child=1) as pool:
        families = list(pool.map(improve, [f for f in families if f['name'] in names]))
    with open(argv[1], 'w', newline='\n') as file:
        json.dump({'families': families}, file, separators=(',', ':'))
    print('written', argv[1], len(families), 'families')


if __name__ == '__main__':
    main(sys.argv)
