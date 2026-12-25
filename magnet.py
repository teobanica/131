"""The magnetic trap V + theta = (alpha^2 rho^2 + (U + theta)^2)^(1/2) (Section 7).  Units m = mu = 1, lambda = mu / (mu + theta)."""
import numpy as np
from scipy.integrate import quad
R = lambda x: (1 - 2 * x / 3) / (1 - x / 2); rho = lambda x: (.5 - x / 3) ** 2 / (1 - x / 2) / (1 / 3 - x / 4)
lam = 1.88 / (1.88 + 35)
for l in (lam, .3, .9):
    H = 1 / l; a = lambda z: 1 - z * z                                                        # harmonic U, the values s = mu - V in a slice have the density H - s
    n1 = lambda z: quad(lambda s: s * (H - s), 0, a(z))[0]; S = lambda z: quad(lambda s: H - s, 0, a(z))[0]; n2 = lambda z: quad(lambda s: s * s * (H - s), 0, a(z))[0]
    for z in (0, .5, .8): assert abs(n1(z) / S(z) - a(z) / 2 * R(a(z) * l)) < 1e-12 and abs((n1(z) / S(z)) / (n2(z) / n1(z)) - rho(a(z) * l)) < 1e-12
    I = lambda f: quad(f, 0, 1)[0]; q = I(lambda z: n1(z) ** 2 / S(z)) / I(n2); T = quad(lambda t: 1 / np.sqrt(R(np.sin(t) ** 2 * l)), 0, np.pi)[0] / np.pi
    print("lambda = %.4f: <c^2> m kappa / (g D_mean) = %.5f, between %.5f and 0.75;  time of sound / period of the atom = %.5f, between 1 and %.5f" % (l, q, rho(l), T, R(l) ** -.5))
# the weight of the atoms: H = mu + theta is replaced by mu + theta - L(z), where L(z) = m g z changes by 1.7 mu from the center to an end of the cloud
H = min((1.88 + 35 - 1.88 * 1.7 * e * z) / (1.88 * (1 - z * z)) for e in (1, -1) for z in np.linspace(-.99, .99, 1999)); print("with the weight of the atoms: largest x = %.4f, time of sound longer than the period by at most %.2f percent, constant at least %.4f" % (1 / H, 100 * (R(1 / H) ** -.5 - 1), rho(1 / H)))
