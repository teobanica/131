"""Two traps with the same spectra for infinitely many forces (Section 5).  U+ and U- are z^2 + p(z) + q(z) and z^2 + p(z) - q(z), where p and q are
odd functions of period 1 with disjoint supports.  For a force F = n the reflection of z in n / 2, on the support of q, transforms U+ - F z into U- - F z."""
import numpy as np
bump = lambda y, c, r: np.where(abs(y - c) < r, np.exp(1 - 1 / np.maximum(1 - ((y - c) / r) ** 2, 1e-9)), 0)
def odd(z, c, r):
    y = (z + .5) % 1 - .5; return np.sign(y) * bump(abs(y), c, r)
p = lambda z: .005 * odd(z, .13, .08)
q = lambda z: .028 * odd(z, .36, .12)
U = lambda z, e: z * z + p(z) + e * q(z)
n = 2 ** 20
if __name__ == '__main__':
    z = np.linspace(-1.5, 1.5, 200001); print("single wells: U' has the sign of z:", all((np.diff(U(z, e)) * (z[1:] + z[:-1]) > 0).all() for e in (1, -1)))
    def sounds(e, mu=1.44, m=6000):
        """frequencies of the first sounds, by finite elements"""
        from scipy.optimize import brentq; from scipy.sparse import diags; from scipy.sparse.linalg import eigsh
        a, b = [brentq(lambda y: U(np.array([y]), e)[0] - mu, *I) for I in ((-1.5, -1), (1, 1.5))]
        y = (a + b) / 2 - (b - a) / 2 * np.cos(np.linspace(0, np.pi, m + 1)); h = np.diff(y); g, w = np.polynomial.legendre.leggauss(4); g = (g + 1) / 2; w = w / 2
        A = mu - U(y[:-1, None] + h[:, None] * g, e); K = (A ** 2 / 2 * w).sum(1) / h; M = [(A * f * w).sum(1) * h for f in ((1 - g) ** 2, g * (1 - g), g * g)]
        d = np.zeros(m + 1); d[:-1] += K; d[1:] += K; c = np.zeros(m + 1); c[:-1] += M[0]; c[1:] += M[2]
        return np.sqrt(np.sort(eigsh(diags([-K, d, -K], [-1, 0, 1], format='csc'), k=5, M=diags([M[1], c, M[1]], [-1, 0, 1], format='csc'), sigma=-.01, return_eigenvectors=False))[1:])
    for e in (1, -1): print("first sounds of the trap U%s for mu = 1.44:" % "+-"[e < 0], ' '.join("%.5f" % v for v in sounds(e)))
    for F in (0., 1., -1., 2., -2., 3., .5, .35):
        z = F / 2 + (np.arange(n) + .5) / n * 8 - 4                                      # symmetric grid around the bottom of z^2 - F z
        v = [np.sort(U(z, e) - F * z)[:n // 2] for e in (1, -1)]                          # sorted values: the width of the cloud as a function of the energy
        print("F = %+.2f: largest difference between the 2 sorted lists of values of U - F z: %.1e" % (F, abs(v[0] - v[1]).max()))
