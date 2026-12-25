"""The higher sounds of the traps with the same spectrum (Section 4).  Units m = mu = 1.
No trap has the largest omega_k for k > 1, and the best limit trap for k = 2 has a vertical wall on one side."""
import numpy as np
from scipy.linalg import eigh, eigh_tridiagonal
from scipy.optimize import minimize
leg = np.polynomial.legendre
dhar = lambda t: 1 / np.sqrt(t)                                                           # derivative of the width: harmonic trap with ends -1, 1
dcom = lambda t: 2 * np.sqrt(2) * (.5 / np.sqrt(t) - .375 * np.sqrt(t) + .25 * t ** 1.5)  # and the traps of Section 3
def sounds(left, right, cuts, p=20, k=5):
    """frequencies, for the speeds left(t) = -dz_-/dt and right(t) = dz_+/dt of the ends.  Polynomials of degree p in r = sqrt(t) between the cuts, where a speed 0 means a wall"""
    q, w = leg.leggauss(2 * p + 4); x = (q + 1) / 2; w = w / 2; F = [1 - x, x]; G = [-1 + 0 * x, 1 + 0 * x]
    for j in range(1, p): c = np.zeros(j + 2); c[j + 1] = 1; c[j - 1] = -1; F.append(leg.legval(q, c)); G.append(2 * leg.legval(q, leg.legder(c)))
    F = np.array(F); G = np.array(G); r = np.sqrt(np.array(cuts)); el = [(r[i + 1], r[i], left) for i in range(len(r) - 2, -1, -1)] + [(r[i], r[i + 1], right) for i in range(len(r) - 1)]
    el = [(a, b, v((a + (b - a) * x) ** 2) * 2 * (a + (b - a) * x)) for a, b, v in el]; el = [e for e in el if e[2].max() > 0]; n = len(el); m = n + 1 + n * (p - 1); K = np.zeros((m, m)); M = K.copy()
    for i, (a, b, z) in enumerate(el):
        A = 1 - (a + (b - a) * x) ** 2; h = abs(b - a); I = np.r_[i, i + 1, n + 1 + i * (p - 1):n + 1 + (i + 1) * (p - 1)]
        K[np.ix_(I, I)] += (G * (A * A / 2 / z / h * w)) @ G.T; M[np.ix_(I, I)] += (F * (A * z * h * w)) @ F.T
    return np.sqrt(eigh(K, M, eigvals_only=True)[1:k + 1])
def step(d, a, b, p=20):
    """symmetric below a and above b, and only the right end moves between a and b"""
    return sounds(lambda t: d(t) / 2 * ((t < a) | (t > b)), lambda t: d(t) * np.where((t < a) | (t > b), .5, 1), (0, a, b, 1), p)
def general(d, k, N=300, seeds=3):
    """largest omega_k when a free part theta(t) of the growth of the width is at the left, by the method of the gradient"""
    t = np.sin(np.linspace(0, np.pi / 2, N + 1)) ** 2; g, W = leg.leggauss(4); g = (g + 1) / 2; W = W / 2; y = np.sqrt(t[:-1, None] + np.diff(t)[:, None] * g)
    dw = (d(y * y) * W).sum(1) * np.diff(t); dw[0] = (2 * np.sqrt(t[1]) if d is dhar else 2 * np.sqrt(2 * t[1])); A = 1 - y * y
    c = (A ** 2 / 2 * W).sum(1); m0, m1 = (A * (1 - g) * W).sum(1), (A * g * W).sum(1); C = np.r_[c[::-1], c]; m0, m1 = np.r_[m1[::-1], m0], np.r_[m0[::-1], m1]
    def f(th):
        h = np.r_[(th * dw)[::-1], (1 - th) * dw]; K = C / h; D = np.zeros(2 * N + 1); D[:-1] += K; D[1:] += K; M = np.zeros(2 * N + 1); M[:-1] += h * m0; M[1:] += h * m1
        s = 1 / np.sqrt(M); l, v = eigh_tridiagonal(D * s * s, -K * s[:-1] * s[1:], select='i', select_range=(k, k)); u = v[:, 0] * s
        e = -K / h * np.diff(u) ** 2 - l[0] * (m0 * u[:-1] ** 2 + m1 * u[1:] ** 2); return -l[0], -(e[:N][::-1] - e[N:]) * dw
    ref = -f(np.full(N, .5))[0]; best = (0, None); rng = np.random.default_rng(0)
    for _ in range(seeds):
        th = .5 + .45 * np.tanh(sum(rng.normal() * np.cos(i * np.arccos(1 - 2 * t[1:])) for i in range(5)))
        o = minimize(f, th, jac=True, method='L-BFGS-B', bounds=[(1e-4, 1 - 1e-4)] * N, options=dict(maxiter=3000, maxfun=9000))
        if -o.fun > best[0]: best = (-o.fun, o.x)
    return np.sqrt(best[0] / ref), t[1:], best[1]
if __name__ == '__main__':
    h = lambda t: dhar(t) / 2; print("harmonic trap, omega_k / omega_z:", ' '.join("%.6f" % (v / np.sqrt(2)) for v in sounds(h, h, (0, .3, 1))))
    print("small changes of s with the same spectrum, near the energies t = 0.1, ..., 0.8, with both signs: smallest and largest change of omega_k, divided by the square of the size for s = 0, and by the size for s = t / 2")
    eps = .02
    for name, ds, power in (("s = 0", lambda t: 0 * t, 2), ("s = t / 2", lambda t: .5 + 0 * t, 1)):
        for d, nm in ((dcom, "common spectrum"),):
            f0 = sounds(lambda t: (d(t) - ds(t)) / 2, lambda t: (d(t) + ds(t)) / 2, (0, .3, .6, 1), 24); r = []
            for c in np.arange(.1, .85, .05):
                a, b = c - .05, c + .05; y = lambda t: (t - a) / (b - a)
                bump = lambda t: np.where((t > a) & (t < b), 30 * y(t) ** 2 * (1 - y(t)) ** 2 * (1 - 2 * y(t)), 0)      # derivative of a bump of the center of the interval
                for e in (eps, -eps): r.append(sounds(lambda t: (d(t) - ds(t)) / 2 - e * bump(t), lambda t: (d(t) + ds(t)) / 2 + e * bump(t), (0, a, c, b, 1), 24) / f0 - 1)
            r = np.array(r) / eps ** power; print("  %-10s" % name, ', '.join("k = %d: %+.1e %+.1e" % (k + 1, r[:, k].min(), r[:, k].max()) for k in range(4)))
    rng = np.random.default_rng(5); bad = 0                                                # s' >= S' >= 0 should give a lower first sound
    for _ in range(300):
        c, C, e = rng.random((3, 3)); g = lambda t: dcom(t) * (C[0] * t + C[1] * t ** 2 + C[2] * (1 - t)) / 2; G = lambda t: g(t) + (dcom(t) - g(t)) * (c[0] * t + c[1] * t ** 3 + c[2] * (1 - t)) / 2 * e[0]
        x, X = [sounds(lambda t: (dcom(t) - v(t)) / 2, lambda t: (dcom(t) + v(t)) / 2, (0, .3, 1), 12)[0] for v in (G, g)]; bad += x >= X
    print("300 random pairs of traps with the same spectrum and s' >= S' >= 0: the first sound is lower for s, except in %d cases" % bad)
    for name, d in (("harmonic spectrum", dhar), ("spectrum of Section 3", dcom)):
        ref = sounds(lambda t: d(t) / 2, lambda t: d(t) / 2, (0, .3, 1))
        for k in (1, 2, 3):
            v, t, th = general(d, k); w = t[(th < .02) | (th > .98)]
            print("%s, k = %d: largest omega_k in the limit, divided by the symmetric one: %.4f, with a wall for t in %s" % (name, k, v, "no interval" if len(w) < 5 else "[%.2f, %.2f]" % (w.min(), w.max())))
        o = minimize(lambda x: -step(d, *x)[1] / ref[1], (.08, .4), method='Nelder-Mead', options=dict(xatol=1e-7, fatol=1e-12)); a, b = o.x
        print("  traps with one step: best energies %.4f and %.4f, omega_2 divided by the symmetric one %.5f (degree 30: %.5f), omega_1 %.5f, omega_3 %.5f" % (a, b, -o.fun, step(d, a, b, 30)[1] / ref[1], step(d, a, b)[0] / ref[0], step(d, a, b)[2] / ref[2]))
