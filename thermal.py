"""The thermal sounds in a long harmonic cigar, and the mean shift (Section 7).

First the sound k = 2 alone.
The length of the cloud is multiplied by b. The energy is A b^2 + 4 A b^(-1/2), for the
axial trap and for the transverse motion with the interaction, and the mean shift is
proportional to b^(-1/2). With t = k_B T / A, the mean of b^(-1/2) - 1 has 2 parts of
order t, from the fluctuations and from the change of the length, and they cancel."""
from mpmath import mp, quad, exp, sqrt, mpf
mp.dps = 30
print("frequency of the mode: omega^2 / omega_z^2 = %.2f, and k(k+3)/4 = %.2f" % ((2 + 4 * 0.75) / 2, 2 * 5 / 4))
print("     t     fluctuations / t   change of the length / t   sum / t    sum / t^2")
for t in ("0.1", "0.01", "0.001", "0.0001"):
    t = mpf(t); d = sqrt(t)
    pts = [1 + k * d for k in range(-12, 13) if 1 + k * d > 0.05]
    w = lambda b: exp(-(b * b + 4 / sqrt(b) - 5) / t)
    mean = lambda f: quad(lambda b: f(b) * w(b), pts) / quad(w, pts)
    x = mean(lambda b: b - 1); s = mean(lambda b: 1 / sqrt(b) - 1)
    print("%8.4f %14.5f %22.5f %16.5f %12.5f" % (t, (s + x / 2) / t, -x / 2 / t, s / t, s / t ** 2))

# 3 sounds.  The atoms at x move to Y(x) = b x + c + a (x^2 - 1/7), and the energy is E = X + W, in units of N mu, with X = int p Y^2 and W = int (2/3) (1 - x^2) p Y'^(-1/2)
import numpy as np
gx, gw = np.polynomial.legendre.leggauss(60); p = 15 / 16 * (1 - gx ** 2) ** 2 * gw
print("the sounds k = 1, 2, 3 together: mean value of W against (2/5) (2 <E> - 3 t), and change of the mean shift")
for t in (.005, .0025, .00125):
    v = np.linspace(-1, 1, 201); m2 = np.sum(p * (gx ** 2 - 1 / 7) ** 2); b = 1 + v * 8 * np.sqrt(1.4 * t); a = v * 8 * np.sqrt(t / 2 / m2)
    Yp = b[:, None, None] + 2 * a[None, :, None] * gx; ok = Yp.min(2) > 1e-3; Yp = np.where(Yp > 1e-3, Yp, 1)
    W = np.sum(2 / 3 * (1 - gx ** 2) * p * Yp ** -.5, 2); X = b[:, None] ** 2 / 7 + a[None, :] ** 2 * m2 + t / 2                 # the translation c gives t / 2 exactly
    G = np.where(ok, np.exp(-(X + W - 5 / 7) / t), 0); Z = G.sum(); w, e = (G * W).sum() / Z, (G * (X + W)).sum() / Z
    print("  t = %.5f: <W> = %.8f, (2/5)(2 <E> - 3 t) = %.8f, relative change of the mean shift %+.2e = %.2f t^2" % (t, w, .4 * (2 * e - 3 * t), w / (4 / 7) - 1, (w / (4 / 7) - 1) / t ** 2))
# when does the approximation of small waves fail at the ends of the cloud?
def strain(K, t):
    """typical value of xi' at the end of the cloud, for K sounds with the energy t / 2 for each square, in units of N mu"""
    from scipy.special import eval_jacobi as jac
    r = 0
    for n in range(1, K):                                                                       # Y - x = P_n^(2,2)(x), with the energy int p (h^2 + (1 - x^2) h'^2 / 4)
        x, w = np.polynomial.legendre.leggauss(n + 8); q = 15 / 16 * (1 - x * x) ** 2 * w; h = jac(n, 2, 2, x); d = (n + 5) / 2 * jac(n - 1, 3, 3, x)
        r += ((n + 5) / 2 * jac(n - 1, 3, 3, 1.)) ** 2 * t / 2 / np.sum(q * (h * h + (1 - x * x) * d * d / 4))
    return np.sqrt(r)
print("typical relative stretching of the ends of the cloud, for k_B T / N mu = 2.1e-8:", ', '.join("K = %d: %.4f" % (K, strain(K, 2.1e-8)) for K in (2, 10, 20, 26, 27)))
