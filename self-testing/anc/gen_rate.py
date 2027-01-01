"""Writes rate.json, the data of check_rate.py: the labels t_1, ..., t_151 of an end (Section 10) with many vertices
and with nearly the smallest loss, in units of 10^-15. Floating point; the proof does not depend on how the numbers
were found.

The end has the labels x_0 = 1, x_1, ..., x_m, with x_r = C+t_r, and the next vertex has the label C. The program
computes in turn the best amplitudes z_r for the labels (from the pivots) and the best labels for the amplitudes. The
cut after the label x_m changes the labels near it, so m is larger than 151.
"""

import json
from math import hypot, sqrt
from pathlib import Path

IS = 0.2508753845139765


def D(x, u):
    return 1 + IS - x * u - (x - u) / 2


def labels(m):
    C = sqrt((5 + 4 * IS + sqrt((4 * IS - 1) * (4 * IS + 7))) / 8)
    x = [1.0] + [C + 0.05 * 0.86**r for r in range(m)] + [C]
    for _ in range(100):
        pivot = D(x[0], x[1])
        for r in range(1, m + 1):
            z = sqrt(1 - x[r] ** 2) / 2 / pivot  # z_r/z_{r+1}
            pivot = D(x[r], x[r + 1]) - z * z * pivot
            a = (x[r - 1] - 0.5) * z * z + x[r + 1] + 0.5
            x[r] = a / hypot(a, z)
    return [v - C for v in x[1:]]


if __name__ == "__main__":
    t = [round(v * 10**15) for v in labels(171)[:151]]
    Path(__file__).with_name("rate.json").write_text(json.dumps({"labels": t}))
    print(len(t), "labels, from", t[0], "to", t[-1])
