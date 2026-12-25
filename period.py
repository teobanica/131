"""Sound from one end of a cigar to the other takes the period of one atom of energy mu, and the spectrum gives this time but not the trap.
Units m = 1, transverse trap harmonic, energies in units of mu = 1.  Traps are given by the end points z-(t) < 0 < z+(t) of {U < t}."""
import numpy as np
from scipy.integrate import quad
from scipy.linalg import eigh
wid = lambda t: 2 * np.sqrt(2 * t) * (1 - .25 * t + .1 * t * t)              # common width
dw = lambda t: 2 * np.sqrt(2) * (.5 / np.sqrt(t) - .375 * np.sqrt(t) + .25 * t ** 1.5)   # its derivative
T0 = 13 * np.pi / 8                                                          # the exact time of sound for this width
traps = {'symmetric': lambda t: 0 * t, 'tilted': lambda t: .5 * t, 'very tilted': lambda t: .65 * t * np.sqrt(t)}   # s = z+ + z-
def modes(s, n=4000, k=8):
    """axial sounds: (n1 u')' + omega^2 A u = 0, with A = 1 - U, n1 = A^2 / 2, that is speed^2 = A / 2.  Finite elements on a grid graded at the ends"""
    x = np.sin(np.linspace(0, np.pi / 2, 200001)) ** 2; zp = (wid(x) + s(x)) / 2; zm = (s(x) - wid(x)) / 2
    assert (np.diff(zp) > 0).all() and (np.diff(zm) < 0).all()
    U = lambda z: np.where(z > 0, np.interp(z, zp, x), np.interp(-z, -zm, x))
    th = np.linspace(0, np.pi, n + 1); a, b = zm[-1], zp[-1]; z = (a + b) / 2 - (b - a) / 2 * np.cos(th); h = np.diff(z)
    q, w = np.polynomial.legendre.leggauss(4); q = (q + 1) / 2; w = w / 2
    P = z[:-1, None] + h[:, None] * q; A = 1 - U(P); K = (A ** 2 / 2 * w).sum(1) / h
    m00, m01, m11 = [(A * f * w).sum(1) * h for f in ((1 - q) ** 2, q * (1 - q), q * q)]
    from scipy.sparse import diags; from scipy.sparse.linalg import eigsh
    d = np.zeros(n + 1); d[:-1] += K; d[1:] += K; e = np.zeros(n + 1); e[:-1] += m00; e[1:] += m11
    S = diags([-K, d, -K], [-1, 0, 1], format='csc'); M = diags([m01, e, m01], [-1, 0, 1], format='csc')
    lam, vec = eigsh(S, k=k + 1, M=M, sigma=-.01); i = np.argsort(lam)
    tau = (1 / np.sqrt(A / 2) * w).sum(1) @ h
    return np.sqrt(abs(lam[i])), tau
if __name__ == '__main__':
    T = np.sqrt(2) * quad(lambda x: dw(1 - x * x) * 2, 0, 1, limit=400)[0]
    print("period of one atom, from the width only (Abel integral): %.5f, harmonic value %.5f" % (T, 2 * np.pi))
    print("exact value 13 pi / 8 = %.5f, used below" % T0)
    for name, s in traps.items():
        om, tau = modes(s)
        print("%-12s sound time %.5f   modes omega_k tau / pi:" % (name, tau), ' '.join("%.4f" % (o * T0 / np.pi) for o in om[1:]))
    x = np.arange(1, 9); print("harmonic trap, sqrt(k (k + 3)):                ", ' '.join("%.4f" % v for v in np.sqrt(x * (x + 3))))
