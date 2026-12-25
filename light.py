"""The spectra with 3 lights, of rate exp(-lambda z), 1, exp(lambda z), measured with arbitrary units of intensity, give the trap, and 2 lights are not enough (Section 5)."""
import numpy as np
from scipy.optimize import brentq
from period import wid, traps
lam = 1.3; t = np.linspace(.02, .97, 200); D = 1 - t                                      # shift divided by the largest one
sh = lambda x: np.sinh(x) / x
for name, s in traps.items():
    zp, zm = (s(t) + wid(t)) / 2 + .4, (s(t) - wid(t)) / 2 + .4                             # the trap, translated
    f = {k: c * D * ((np.exp(k * zp) - np.exp(k * zm)) / k if k else zp - zm) for k, c in ((0, .7), (lam, 2.1), (-lam, .3))}   # arbitrary normalizations
    b = np.log(f[lam] / f[-lam]) / (2 * lam); h = f[0] / D; q = np.sqrt(f[lam] * f[-lam]) / f[0]
    K = brentq(lambda K: sh(lam * K * h[-1] / 2) / sh(lam * K * h[0] / 2) - q[-1] / q[0], 1e-3, 20)
    print("%-12s error of the width %.1e, error of the center up to a translation %.1e" % (name, abs(K * h - wid(t)).max(), np.ptp(b - s(t) / 2)))
# 2 lights are not enough: for the rates r_1 = 1 and r_2 = exp(z / 2), a trap which is longer by a factor c near its center gives the same shapes
r2 = lambda z: 2 * np.exp(z / 2); L = .6; h = np.linspace(1e-3, L - 1e-3, 400); D = 1 - (h / L) ** 2
for c in (1.1, .9):
    b = np.array([brentq(lambda b: (r2(b + c * v) - r2(b - c * v)) / c - (r2(v) - r2(-v)), -.5, .5, xtol=1e-15) for v in h])                    # intervals [b - c h, b + c h] instead of [-h, h]
    p, q = b + c * h, b - c * h; assert (np.diff(p) > 0).all() and (np.diff(q) < 0).all()
    f, F = [(D * (y - x), D * (r2(y) - r2(x))) for x, y in ((-h, h), (q, p))]; a = [v / w for v, w in zip(F, f)]
    ip = np.polyfit(p, (h / L) ** 2, 6), np.polyfit(q, (h / L) ** 2, 6)
    print("2 lights, intervals longer by the factor %.1f: quotient of the spectra %.6f and %.6f, constant up to %.1e; the center moves by %.4f; smallest second derivative of U %.2f"
          % (c, a[0].mean(), a[1].mean(), max(np.ptp(v) for v in a), abs(b).max(), min(np.polyval(np.polyder(ip[0], 2), p).min(), np.polyval(np.polyder(ip[1], 2), q).min())))
# the second derivative with respect to a force: L''/H - (J'/H)^2 = w^2 / 12 + mu'' J / H, for U = z^2 + z^4
from numpy.polynomial import Polynomial as P
U = P([0, 0, 1, 0, 1]); z = P([0, 1])
def I(t, F, p):
    r = sorted(v.real for v in (t - U + F * z).roots() if abs(v.imag) < 1e-9); g = ((t - U + F * z) ** p).integ(); return (g(r[1]) - g(r[0])) / (1, 1, 2)[p]
h = 2e-3; N = I(1, 0, 2); m = brentq(lambda v: I(v, h, 2) - N, .9, 1.1, xtol=1e-15) - 1; t = np.array([.22, .5, .91])
H, J, L2 = [I(v, 0, 0) for v in t], [I(v, 0, 1) for v in t], [2 * (I(v + m, h, 2) - I(v, 0, 2)) / h ** 2 for v in t]; H, J, L2 = map(np.array, (H, J, L2))
print("second derivative in the force, U = z^2 + z^4: left side", np.round(L2 / H, 5), " w^2 / 12 + mu'' J / w", np.round(H ** 2 / 12 + 2 * m / h ** 2 * J / H, 5))
