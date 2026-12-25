"""The spectrum and the speed of sound (Section 2).  Units m = mu = 1, on-axis shift a = 1 - U, and c^2 = a / 2."""
import numpy as np
from fractions import Fraction as F
from scipy.integrate import quad
rng = np.random.default_rng(1)
print("mean of c^2 over the atoms, divided by (3/4) (mean shift), for traps U which are not convex, with several wells")
z = np.linspace(-1, 1, 400001)
for k in range(4):
    U = np.zeros_like(z)
    for j in range(1, 6): U += rng.normal() * np.cos(j * np.pi * z) + rng.normal() * np.sin(j * np.pi * z)
    U = (U - U.min()) / (U.max() - U.min()) * 1.3 + 8 * np.maximum(abs(z) - .9, 0)
    a = np.maximum(1 - U, 0)                        # in a slice the shift D has the density 2 D / a^2 on [0, a], and there are a^2 / 2 atoms
    N = np.trapezoid(a ** 2 / 2, z); D = np.trapezoid(a ** 3 / 3, z) / N; c2 = np.trapezoid(a / 2 * a ** 2 / 2, z) / N
    wells = ((U[1:-1] < U[2:]) & (U[1:-1] < U[:-2]) & (U[1:-1] < 1)).sum()
    M = [np.trapezoid(a ** (j + 2) / (j + 2), z) / N for j in range(0, 60)]
    r = [(j + 3) / (j + 2) * M[j + 1] / M[j] for j in range(59)]
    assert all(np.diff(r) > 0)
    print("  %d wells: %.10f   lower bounds for the largest shift, j = 0, 1, 2, 5, 20, 58: %s, exact %.4f" % (wells, c2 / (.75 * D), ' '.join("%.4f" % r[j] for j in (0, 1, 2, 5, 20, 58)), a.max()))
print("center of the cloud, U = |z|^q: c^2 / (g D_mean / m kappa) = (3 q + 1) / (4 q)")
for q in (F(1), F(3, 2), F(2), F(3), F(4), F(6), F(10)):
    I = lambda j: quad(lambda u: u ** j * (1 - u) ** (1 / float(q)), 0, 1)[0]
    print("  q = %-4s %-6s %.4f   integral %.4f" % (q, (3 * q + 1) / (4 * q), float((3 * q + 1) / (4 * q)), I(1) / I(2) / 2))
print("transverse trap rho^p: quotient (mean of n)^2 / mean of n^2 = (p + 1) / (p + 2):", ' '.join("p=%d %s" % (p, F(p + 1, p + 2)) for p in (1, 2, 4, 6, 10)))
g = np.linspace(-1.5, 1.5, 601); X, Y = np.meshgrid(g, g); lo, hi, cnt = 9, 0, 0
for _ in range(400):
    V = .3 * rng.random() * (X ** 2 + Y ** 2)
    th = rng.random(6) * 2 * np.pi; V = V + np.max([rng.random() * 2 * (X * np.cos(t) + Y * np.sin(t)) + .3 * rng.random() for t in th], axis=0)
    mu = V.min() + rng.random() * .6; n = np.maximum(mu - V, 0)
    if n[0].max() + n[-1].max() + n[:, 0].max() + n[:, -1].max() > 0 or (n > 0).sum() < 4000: continue
    q = n[n > 0].mean() ** 2 / (n[n > 0] ** 2).mean(); lo, hi, cnt = min(lo, q), max(hi, q), cnt + 1
print("random convex transverse traps, %d of them: quotient between %.4f and %.4f, bounds 2/3 and 1" % (cnt, lo, hi))
