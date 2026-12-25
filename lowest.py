"""The time of sound from the shape of the spectrum, and the bound for the lowest sound (Sections 3 and 4).  Units m = mu = 1."""
import numpy as np
from scipy.integrate import quad
from period import wid, dw, traps, modes, T0 as TIME
# spectrum f(u) = u w(1 - u), h = f / u, A = limit of h / sqrt(1 - u) at the edge, T omega_z / 2 pi = (2 / pi A) int -h'(u) du / sqrt(u), omega_z = 1 here
T0 = 2 / (np.pi * 2 * np.sqrt(2)) * quad(lambda x: 2 * dw(1 - x * x), 0, 1, limit=400)[0]
T1 = np.sqrt(2) * quad(lambda x: 2 * dw(1 - x * x), 0, 1, limit=400)[0]
print("T omega_z / 2 pi, from the shape of the spectrum %.6f, from the Abel integral %.6f" % (T0, T1 / 2 / np.pi))
def bound(w): return 12 * quad(lambda t: (1 - t) * w(t), 0, 1)[0] / quad(lambda t: w(t) ** 3, 0, 1)[0]
print("harmonic trap: bound for omega_1^2 / omega_z^2 = %.10f" % bound(lambda t: 2 * np.sqrt(2 * t)))
B = np.sqrt(bound(wid)); print("common spectrum of the 3 traps: omega_1 T / pi <= %.4f" % (B * T1 / np.pi))
for name, s in traps.items(): om, tau = modes(s); print("  %-12s omega_1 T / pi = %.4f" % (name, om[1] * TIME / np.pi))
print("traps |z|^q: exact omega_1 T / pi and the bound")
from scipy.sparse import diags; from scipy.sparse.linalg import eigsh
def power(q, n=6000):
    th = np.linspace(0, np.pi, n + 1); z = -np.cos(th); h = np.diff(z); p, W = np.polynomial.legendre.leggauss(4); p = (p + 1) / 2; W = W / 2
    A = 1 - abs(z[:-1, None] + h[:, None] * p) ** q; K = (A ** 2 / 2 * W).sum(1) / h; a, b, c = [(A * f * W).sum(1) * h for f in ((1 - p) ** 2, p * (1 - p), p * p)]
    d = np.zeros(n + 1); d[:-1] += K; d[1:] += K; e = np.zeros(n + 1); e[:-1] += a; e[1:] += c
    lam = eigsh(diags([-K, d, -K], [-1, 0, 1], format='csc'), k=3, M=diags([b, e, b], [-1, 0, 1], format='csc'), sigma=-.01, return_eigenvectors=False)
    T = 2 * quad(lambda s: 2 * s * np.sqrt(2) / np.sqrt(1 - (1 - s * s) ** q), 0, 1)[0]
    return np.sqrt(sorted(lam)[1]) * T / np.pi, np.sqrt(bound(lambda t: 2 * t ** (1 / q))) * T / np.pi, T
for q in (1.5, 2, 3, 4, 6): print("  q = %-3s  %.5f  %.5f   T = %.4f" % ((q,) + power(q)))
