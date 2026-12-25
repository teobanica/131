"""Among the traps with the same spectrum the symmetric one has the highest first sound, and the sum of 1 / omega_k^2 measures the asymmetry (Section 4).  Units m = mu = 1."""
import numpy as np
from scipy.integrate import quad
from period import wid, dw, traps, modes, T0
ds = {'symmetric': lambda t: 0 * t, 'tilted': lambda t: .5 + 0 * t, 'very tilted': lambda t: .975 * np.sqrt(t)}      # derivative of s
Q = lambda f, a, b: quad(f, a, b, limit=200, epsabs=1e-13, epsrel=1e-12)[0]
l = lambda t: Q(lambda r: 2 * r * (1 - r * r) * dw(r * r), 0, np.sqrt(t))                                          # length of {U < t} in the variable y
M = l(1.); green = lambda a: a * (M - a) / M
def total(name):
    """sum of 1 / omega_k^2 = integral of y (M - y) / M divided by A^3 / 2, for dy = A dz: both branches of the well"""
    s = 0
    for e in (1, -1):
        dz = lambda t: (dw(t) + e * ds[name](t)) / 2                                                               # speed of the end point z+ or -z-
        tail = lambda t: Q(lambda r: 2 * r * r * r * dz(1 - r * r), 0, np.sqrt(1 - t))                             # mass outside, 1 - t = r^2
        s += Q(lambda r: 2 * r * green(tail(r * r)) * 2 / (1 - r * r) ** 2 * dz(r * r), 1e-9, 1 - 1e-7)
    return s
d = lambda name, t: -Q(lambda r: 2 * r ** 3 * ds[name](1 - r * r), 0, np.sqrt(1 - t)) / 2                           # displacement of the center of {U < t}
if __name__ == '__main__':
    x = lambda k: 4 / k / (k + 3); print("harmonic trap: sum of omega_z^2 / omega_k^2 = 22/9 = %.6f, numerically %.6f" % (22 / 9, sum(x(k) for k in range(1, 10 ** 6))))
    ref = total('symmetric')
    for name in traps:
        a = total(name); b = 6 / M * Q(lambda t: l(t) * d(name, t) ** 2 / (1 - t) ** 4, 0, 1 - 1e-5); om = modes(traps[name], n=8000, k=60)[0][1:]
        part = sum(1 / om ** 2) + sum((T0 / np.pi) ** 2 / (k + 1.5) ** 2 for k in range(61, 200000))
        print("%-12s sum of 1 / omega_k^2 = %.6f, from the frequencies %.4f, asymmetry %.6f, formula with the displacements %.6f" % (name, a, part, a - ref, b))
    rng = np.random.default_rng(3); sym = modes(traps['symmetric'], n=2000, k=5)[0]; g = np.sin(np.linspace(0, np.pi / 2, 200001)) ** 2; W = dw(np.maximum(g, 1e-12)); best = np.zeros(5); cnt = 0
    for _ in range(400):
        c = rng.normal(size=6) * rng.random(); r = np.tanh(sum(a * g ** q for a, q in zip(c, (.5, 1, 1.5, 2, 3, 5))) + rng.normal() * .3)
        y = np.concatenate([[0], np.cumsum((r[1:] * W[1:] + r[:-1] * W[:-1]) / 2 * np.diff(g))]); y[1:] -= y[1]
        try: om = modes(lambda u: np.interp(u, g, y), n=2000, k=5)[0]
        except AssertionError: continue
        best = np.maximum(best, om[1:] / sym[1:]); cnt += 1
    print("%d random traps with this spectrum, largest omega_k divided by the one of the symmetric trap, k = 1, ..., 5: %s" % (cnt, ' '.join("%.5f" % b for b in best)))
    print("  for k = 1 the largest one is smaller than 1 by %.1e" % (1 - best[0]))
