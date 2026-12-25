"""The coordinates of the points in the pictures."""
import numpy as np
from period import wid, traps, modes, T0
f = lambda xs, ys: ' '.join("(%.3f,%.3f)" % (a + 0., b + 0.) for a, b in zip(xs, ys))
print("spectrum of the harmonic trap, u sqrt(1 - u)"); u = np.array([0, .1, .2, .3, .4, .5, .6, .7, .8, .87, .93, .97, .99, 1]); print(f(u, u * np.sqrt(1 - u)))
print("(3q+1)/(4q)"); q = np.array([1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]); print(f(q, (3 * q + 1) / 4 / q))
print("world lines: sound -cos(pi t), atom -cos(2 pi t)"); t = np.linspace(0, 1, 25); print(f(t, -np.cos(np.pi * t))); print(f(t, -np.cos(2 * np.pi * t)))
print("deviation of omega_k T / pi from k + 3/2")
k = np.arange(1, 9); print("harmonic", f(k, np.sqrt(k * (k + 3)) - k - 1.5))
for name, s in traps.items(): om, tau = modes(s); print(name, f(k, om[1:] * T0 / np.pi - k - 1.5))
print("change of the spectrum by a force, y ((s - s0) w)' / 2 at t = 1 - y")
y = np.array([.02, .05, .1, .15, .2, .25, .3, .35, .4, .45, .5, .55, .6, .65, .7, .75, .8, .85, .9, .95, .99, .999]); tt = 1 - y; x = np.linspace(0, 1, 200001); d = 1e-5
for name, s in traps.items():
    s0 = np.sum(s(x) * wid(x)) / np.sum(wid(x)); G = lambda r: (s(r) - s0) * wid(r) / 2; print(name, f(y, y * (G(tt + d) - G(tt - np.minimum(d, tt / 2))) / (d + np.minimum(d, tt / 2))))
print("the sounds k = 1, 2, 3, 4, divided by the value at 1"); z = np.linspace(-1, 1, 41); P = [z, 1 - 5 * z ** 2, z - 7 * z ** 3 / 3, 21 * z ** 4 - 14 * z ** 2 + 1]
for i, p in enumerate(P): print(i + 1, f(z, p / p[-1]))
print("spectra during the sound k = 2, with D_0 multiplied by l: y l^(-2) sqrt(1 - y / l)")
for l in (1.12, .88): print(l, f(l * u, l * u * l ** -2 * np.sqrt(1 - u)))
print("first order change of the spectrum, y phi(x) / 2 x with y = 1 - x^2"); y = np.array([0, .05, .1, .15, .2, .25, .3, .35, .4, .45, .5, .55, .6, .65, .7, .75, .8, .84, .88, .91, .94]); x = np.sqrt(1 - y)
print(2, f(y, y * (1 - 5 * x ** 2) / 2 / x)); print(4, f(y, y * (1 - 14 * x ** 2 + 21 * x ** 4) / 2 / x))
print("bounds for the time of sound when the shifts below eps are hidden"); e = np.array([0, .002, .005, .01, .02, .04, .06, .08, .1, .12, .14, .16, .18, .2]); lo = 2 / np.pi * np.arcsin(np.sqrt(1 - e)); print(f(e, lo)); print(f(e, lo + 2 / np.pi * np.sqrt(e / (1 - e))))
print("mu - U as a function of y = int (mu - U) dz, for the 3 traps")
g = np.sin(np.linspace(0, np.pi / 2, 200001)) ** 2; pick = np.array([1, .99, .96, .9, .82, .72, .6, .48, .36, .25, .15, .07, .02, 0])
for name, s in traps.items():
    zp, zm = (wid(g) + s(g)) / 2, (wid(g) - s(g)) / 2; A = 1 - g; F = lambda z: np.concatenate([[0], np.cumsum((A[1:] + A[:-1]) / 2 * np.diff(z))])
    L, Rr = F(zm), F(zp); left = np.interp(pick, g, L[-1] - L); right = L[-1] + np.interp(pick[::-1], g, Rr); print(name, "M = %.4f" % (L[-1] + Rr[-1]), f(np.concatenate([left, right[1:]]), np.concatenate([1 - pick, (1 - pick[::-1])[1:]])))
print("lower bound for the time of sound, when the number of atoms is known"); out = []
for x in e[1:]:
    a = 1 - x; d = .5 / np.sqrt(a); tt = np.linspace(a, 1, 20001); y = (1 - tt) * (np.sqrt(tt) - np.sqrt(a)); E = np.sum((y[1:] + y[:-1]) / 2) * (tt[1] - tt[0]); eta = 6 * E / d / x ** 3
    out.append(2 / np.pi * (np.arcsin(np.sqrt(a)) + np.sqrt(x / a) * (1 - (1 - eta) ** (1 / 6))))
print(f(e, [1] + out))

print("the limit trap with the spectrum of a harmonic trap and the largest omega_2: wall between the energies a and b"); a, b = .0749, .4138; ra, rb = np.sqrt([a, b])
t = np.array([1, .9, .8, .7, .6, .5, b]); print("left", f(np.r_[-ra - np.sqrt(t) + rb, -ra, 0], np.r_[t, a, 0]))
t = np.array([0, a, .1, .15, .2, .25, .3, .35, b]); print("right", f(np.where(t <= a, np.sqrt(t), 2 * np.sqrt(t) - ra), t)); t = np.array([b, .5, .6, .7, .8, .9, 1]); print("right", f(rb - ra + np.sqrt(t), t))
from forces import U
z = np.linspace(-1.2, 1.2, 97); print("2 traps with the same spectra for the forces F = n"); [print("+-"[e < 0], f(z, U(z, e))) for e in (1, -1)]
print("time of sound with the transverse kinetic energy, simple formula, as a function of hbar omega / mu"); r = np.array([0, .002, .005, .01, .02, .03, .04, .05, .07, .1, .13, .16, .2])
th = (np.arange(4000) + .5) / 4000 * np.pi / 2; print(f(r, [np.mean(np.sqrt(y / (y + v))) for v in r for y in [v + (1 - v) * np.cos(th) ** 2]]))
