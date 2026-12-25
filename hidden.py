"""The time of sound when the small shifts are hidden, D < eps D_0, for convex traps (Section 7)."""
import numpy as np
from scipy.integrate import quad
from period import wid, dw
print("harmonic trap, bounds for the time divided by the true time")
for e in (.2, .1, .05, .02, .01):
    lo = 2 / np.pi * np.arcsin(np.sqrt(1 - e)); hi = lo + 2 / np.pi * np.sqrt(e / (1 - e))
    print("  eps = %-5s %.4f  %.4f   1 + (2 / 3 pi) eps^(3/2) = %.4f" % (e, lo, hi, 1 + 2 / 3 / np.pi * e ** 1.5))
T = np.sqrt(2) * quad(lambda x: 2 * dw(1 - x * x), 0, 1, limit=400)[0]
print("harmonic trap, bounds for the time if the total number of atoms is known too")
for e in (.2, .1, .05, .02, .01):
    a = 1 - e; d = .5 / np.sqrt(a); E = quad(lambda t: (1 - t) * (np.sqrt(t) - np.sqrt(a)), a, 1)[0]; eta = 6 * E / d / e ** 3
    lo = 2 / np.pi * np.arcsin(np.sqrt(1 - e)); D = 2 / np.pi * np.sqrt(e / (1 - e)); print("  eps = %-5s eta = %.4f   %.4f  %.4f" % (e, eta, lo + D * (1 - (1 - eta) ** (1 / 6)), lo + D * eta))
print("the spectrum of Section 3")
for e in (.2, .1, .05, .02, .01):
    lo = np.sqrt(2) * quad(lambda x: 2 * dw(1 - x * x), np.sqrt(e), 1, limit=400)[0]; hi = lo + 2 * np.sqrt(2 * e) * dw(1 - e); print("  eps = %-5s %.4f  %.4f" % (e, lo / T, hi / T))
print("harmonic trap, atoms with D < eps D_0 and the mean shift computed without them, divided by the true one")
for e in (.1, .05):
    I = lambda j: quad(lambda y: y ** (j + 1) * np.sqrt(1 - y), e, 1)[0] / quad(lambda y: y ** (j + 1) * np.sqrt(1 - y), 0, 1)[0]
    print("  eps = %-5s %.4f  %.4f" % (e, 1 - I(0), I(1) / I(0)))
