"""For every known single well, 2 functions Q0 and Q1 of the shift such that int (Q0 f_1 + Q1 f_z) dD hears exactly one sound (Section 6).
Here f_1 is the spectrum, and f_z is the spectrum where each atom is counted with its coordinate z.  Units m = mu = 1, D_0 = 1, the 3 traps of Section 3."""
import numpy as np
from period import wid, dw, traps
from highest import leg
ds = {'symmetric': lambda t: 0 * t, 'tilted': lambda t: .5 + 0 * t, 'very tilted': lambda t: .975 * np.sqrt(t)}
from scipy.linalg import eigh
def solve(name, p=30, k=4):
    """the sounds as functions of r = sign(z) sqrt(U), polynomials on each side, normalized"""
    q, w = leg.leggauss(3 * p); x = (q + 1) / 2; F = [1 - x, x]; G = [-1 + 0 * x, 1 + 0 * x]; f = [lambda x: 1 - x, lambda x: x]
    for j in range(1, p):
        c = np.zeros(j + 2); c[j + 1] = 1; c[j - 1] = -1; F.append(leg.legval(q, c)); G.append(2 * leg.legval(q, leg.legder(c))); f.append(lambda x, c=c: leg.legval(2 * x - 1, c))
    F = np.array(F); G = np.array(G); m = 2 * p + 1; K = np.zeros((m, m)); M = K.copy(); idx = {1: np.r_[0, 1, 3:p + 2], -1: np.r_[0, 2, p + 2:2 * p + 1]}
    for e in (1, -1):
        z = (dw(x * x) + e * ds[name](x * x)) * x; A = 1 - x * x; I = idx[e]; K[np.ix_(I, I)] += (G * (A * A / 2 / z * w / 2)) @ G.T; M[np.ix_(I, I)] += (F * (A * z * w / 2)) @ F.T
    v = eigh(K, M)[1][:, 1:k + 1]; return lambda r, e: np.array([g(r) for g in f]).T @ v[idx[e]]
for name, s in traps.items():
    u = solve(name); n = 200; x, w = leg.leggauss(n); r = (x + 1) / 2; w = w / 2 * 2 * r; D = 1 - r * r                    # int dD = int 2 r dr
    zp, zm = (s(r * r) + wid(r * r)) / 2, (s(r * r) - wid(r * r)) / 2; up, um = u(r, 1), u(r, -1); Q1 = (up - um) / (zp - zm)[:, None]; Q0 = um - zm[:, None] * Q1
    vp, vm = 1 / ((dw(r * r) + ds[name](r * r)) / 2), 1 / ((dw(r * r) - ds[name](r * r)) / 2)                       # |U'| at the 2 ends: the ends move by u / |U'|
    f1 = D[:, None] * (up / vp[:, None] + um / vm[:, None]); fz = D[:, None] * (up * (zp / vp)[:, None] + um * (zm / vm)[:, None])
    R = np.einsum('i,ik,ij->kj', w, Q0, f1) + np.einsum('i,ik,ij->kj', w, Q1, fz); R = R / np.abs(np.diag(R))[:, None]
    print("%-12s response of the filters k = 1, ..., 4 to the sounds 1, ..., 4: diagonal %s, largest other entry %.1e" % (name, np.round(np.diag(R), 6), abs(R - np.diag(np.diag(R))).max()))
    R = np.einsum('i,ik,ij->kj', w, up * 0 + D[:, None] ** np.arange(1, 5), f1); print("             for comparison, the moments M_1, ..., M_4 with uniform light hear the sounds:", [[k + 1 for k in range(4) if abs(R[j, k]) > 1e-9 * abs(R).max()] for j in range(4)])
