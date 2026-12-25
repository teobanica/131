"""Two spectra, for small opposite constant forces F along the axis, give the trap (Section 5).  Units m = mu = 1, for the number of atoms of the gas without force.
With J_F(t) = int (t - U + F z)_+ dz, taken at the same distance from the chemical potential, the derivative of J_F at F = 0 is (s - s0) w / 2."""
import numpy as np
from numpy.polynomial import Polynomial as P
from scipy.optimize import brentq
half = P([0, 1, 0, -.25, 0, .1]) * np.sqrt(2)                                             # w / 2 and s / 2 in terms of x = sqrt(U)
mid = {'symmetric': P([0.]), 'tilted': P([0, 0, .25]), 'very tilted': P([0, 0, 0, .325])}
def J(b, t, F, p):
    """integral of (t - U + F z)^p over the set where it is positive, exact on each side of the well"""
    r = 0
    for e in (1, -1):
        z = e * half + b; Q = P([t, 0, -1]) + F * z; r += (e * z.deriv() * Q ** p).integ()(brentq(Q, 0, 1.01, xtol=1e-15))
    return r
if __name__ == '__main__':
    t = np.linspace(.05, .95, 91); x = np.sqrt(t); y = (np.polynomial.legendre.leggauss(40)[0] + 1) / 2; W = np.polynomial.legendre.leggauss(40)[1] / 2
    for name, b in mid.items():
        N = J(b, 1, 0, 2); s0 = np.sum(W * 2 * y * 2 * b(y) * 2 * half(y)) / np.sum(W * 2 * y * 2 * half(y))
        for h in (2e-3, 1e-3):
            mu = {F: brentq(lambda v: J(b, v, F, 2) - N, .99, 1.01, xtol=1e-15) for F in (h, -h)}
            dJ = np.array([J(b, v + mu[h] - 1, h, 1) - J(b, v + mu[-h] - 1, -h, 1) for v in t]) / 2 / h
            print("%-12s F = %g: s0 = %+.4f, change of mu / F %+.6f, exact %+.6f, largest error of s - s0 for 0.05 < t < 0.95: %.1e" % (name, h, s0, (mu[h] - mu[-h]) / 2 / h, -s0 / 2, abs(dJ / half(x) - (2 * b(x) - s0)).max()))
