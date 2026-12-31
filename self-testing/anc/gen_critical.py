"""Writes critical.json, the data that check_critical.py verifies exactly. Floating point; the proof does not depend
on how the numbers were found. Labels are a/2000, values of h are H/10^10; "e" is 10^6 Lambda, for the reader only.
Needs numpy.
"""

import json
from pathlib import Path
import numpy as np

M, Q = 2000, 10**10


def storage(e, nodes, slack, z=None):
    """the largest h, linear between the nodes, with w(x)/h(x)+h(u) <= D(x,u)-slack at the nodes u and for all x
    from the first node to 1; iteration from above"""
    w = lambda t: (1 - t * t) / 4
    D = lambda x, u: e - x * u - (x - u) / 2
    u = np.array(nodes) / M
    h = np.minimum(D(1, u), D(-1, u))
    cap = 0.5 + z * (1 + u) + u / 2 - slack if z else np.inf
    sub = np.unique(np.concatenate([np.linspace(a, b, 9) for a, b in zip(u[:-1], u[1:])]))
    Dsub = D(sub, u[:, None])  # one row for each node u
    for _ in range(600):
        G = Dsub - w(sub) / np.interp(sub, u, h)  # h(u) must be below this for every x
        best = G.min(1)
        x = sub[G.argmin(1)]
        st = 0.004
        for _ in range(14):  # local search below the grid
            for sg in (-1, 1):
                y = np.clip(x + sg * st, u[0], 1)
                v = D(y, u) - w(y) / np.interp(y, u, h)
                k = v < best
                x[k] = y[k]
                best = np.minimum(best, v)
            st *= 0.5
        n = np.minimum(np.minimum(h, best - slack), cap)
        d = np.abs(n - h).max()
        h = n
        if d < 1e-12:
            break
    return [int(v) for v in np.floor(h * Q)]


def chain(k):
    """the best open chain with k vertices (k odd) and the ends 1 and -1: tangents of the half angles, vector"""
    c = np.concatenate([[1.0], np.repeat([0.88, -0.88], k // 2), [-1.0]])  # the other labels start close to C and -C
    for _ in range(4000):
        b = np.sqrt(1 - c[1:-1] ** 2) / 2
        y = np.abs(
            np.linalg.eigh(np.diag(c[:-1] * c[1:] + (c[:-1] - c[1:]) / 2) + np.diag(b, 1) + np.diag(b, -1))[1][:, -1]
        )
        a = y[:-1] ** 2 * (c[:-2] - 0.5) + y[1:] ** 2 * (c[2:] + 0.5)
        new = a / np.hypot(a, y[:-1] * y[1:])
        d = np.abs(new - c[1:-1]).max()
        c[1:-1] = new
        if d < 1e-13:
            break
    return [int(round(np.tan(np.arccos(t) / 2) * 10**6)) for t in c[1:-1]], [int(round(v * 10**6)) for v in y]


if __name__ == "__main__":
    m, y = chain(141)
    up = [*range(-2000, -1600, 5), *range(-1600, -600, 8), *range(-600, 1000, 16), *range(1000, 2001, 25)]
    low = [*range(-320, 1000, 20), *range(1000, 2001, 10)]
    out = {
        "chain": {"half_tangents": m, "vector": y},
        "upper": {"e": 1250880, "nodes": up, "h": storage(1.25088, up, 1e-7)},
        "lower": {"e": 1250875, "nodes": low, "h": storage(1.250875, low, 1e-7, 0.16)},
    }
    Path(__file__).with_name("critical.json").write_text(json.dumps(out))
    print({k: len(v.get("nodes", v.get("vector"))) for k, v in out.items()})
