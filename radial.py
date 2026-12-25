"""A long harmonic cigar where the kinetic energy of the transverse ground state is not neglected (Section 7).  The energies are divided by hbar omega.
For each value d of mu - U we solve (H + u^2) u = d u in the plane, with H the harmonic oscillator, in the basis of the Laguerre functions."""
import numpy as np
from scipy.integrate import quad
from scipy.linalg import eigh
K = 70; x, W = np.polynomial.laguerre.laggauss(170); keep = W > 1e-280; x, W = x[keep], W[keep] * np.exp(x[keep])      # x = rho^2, so rho d rho = dx / 2
def basis():
    """Laguerre functions L_n(x) exp(-x / 2), of norm 1 for dx"""
    L = [np.exp(-x / 2), (1 - x) * np.exp(-x / 2)]
    for n in range(1, K - 1): L.append(((2 * n + 1 - x) * L[n] - n * L[n - 1]) / (n + 1))
    return np.array(L)
B = basis(); E = 2 * np.arange(K) + 1.
def slab(d, c):
    """Newton: the coefficients of u, the density I, its derivative, and the integral of u^4"""
    for _ in range(60):
        u = c @ B; r = (E - d) * c + B @ (W * u ** 3); H = np.diag(E - d) + (B * (3 * W * u * u)) @ B.T; s = np.linalg.solve(H, r); c = c - s
        if abs(s).max() < 1e-13: break
    u = c @ B; assert np.sum(W * u) > 0; v = np.linalg.solve(H, c); return c, np.sum(c * c), 2 * np.sum(c * v), np.sum(W * u ** 4)
def cigar(d0, n=60):
    t, w = np.polynomial.legendre.leggauss(n); th = (t + 1) * np.pi / 4; w = w * np.pi / 4; Z = np.sqrt(d0 - 1); xx = Z * np.sin(th); d = d0 - xx ** 2; o = np.argsort(d); out = np.zeros((n, 3))
    c = None
    for i in o:                                                                          # from the ends of the cloud, where the condensate is a small multiple of the first function
        if c is None or d[i] < 1.5: c = np.zeros(K); c[0] = np.sqrt(2 * (d[i] - 1))
        c, *r = slab(d[i], c); out[i] = r
    I, dI, J = out.T; jac = Z * np.cos(th) * w
    T = np.sqrt(2) / np.pi * np.sum(np.sqrt(dI / I) * jac); R = np.sum(I * I / dI * jac) / np.sum(J * jac)
    y = xx / Z; k = 14; P = [np.polynomial.legendre.Legendre.basis(j) for j in range(k)]; f = []
    for e in (0, 1):                                                                     # the sounds -(I u')' = (omega^2 / 2 omega_z^2) ... in the variable y, even and odd
        q = P[e::2]; D = np.array([p.deriv()(y) / Z for p in q]); F = np.array([p(y) for p in q])
        f += list(np.sqrt(np.abs(eigh((D * I * jac) @ D.T, (F * dI * jac) @ F.T, eigvals_only=True)[:3] / 2)))
    return T, R, sorted(f)[:5]
if __name__ == '__main__':
    print("mu / hbar omega   T omega_z / 2 pi   simple formula   <c^2> m kappa / g D_mean   omega_k / omega_z for k = 1, 2, 3")
    for d0 in (5, 10, 20, 40):
        T, R, f = cigar(d0); T2 = cigar(d0, 90)[0]; r = 1 / d0; y = lambda t: r + (1 - r) * np.cos(t) ** 2
        S = 2 / np.pi * quad(lambda t: np.sqrt(y(t) / (y(t) + r)), 0, np.pi / 2)[0]
        print("%8g %20.5f %17.5f %20.5f %22.5f %.5f %.5f    (change of T with more points %.0e)" % (d0, T, S, R, f[1], f[2], f[3], abs(T - T2)))
    print("neglecting the kinetic energy: 1, 0.75, and 1, %.4f, %.4f;  in the limit of a line of atoms: 1, %.4f, %.4f" % (np.sqrt(2.5), np.sqrt(4.5), np.sqrt(3), np.sqrt(6)))
    for d0 in (10, 20): print("mu = %d hbar omega: time of sound %.1f ms, while 2 pi / omega_z = %.1f ms" % (d0, cigar(d0)[0] * 1e3 / 10.2, 1e3 / 10.2))
    x = np.sqrt(.9); print("mu = 10 hbar omega: the ends of the cloud with mu - U < hbar omega contain %.1f percent of the time of sound, and %.3f percent of the atoms, without kinetic energy" % (100 * 2 / np.pi * np.arcsin(np.sqrt(.1)), 100 * (1 - 15 / 8 * (x - 2 * x ** 3 / 3 + x ** 5 / 5))))
