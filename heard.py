"""Which sounds are heard by the moments of the spectrum (Section 6).  Harmonic cigar, on [-1, 1], with the modes phi_k equal to 1 (k even) or with derivative 1 (k odd) at the center."""
import numpy as np, sympy as sp
x = sp.symbols('x')
def phi(k):
    """the polynomial solution of (1/2)((1 - x^2)^2 u')' + (k (k + 3) / 2) (1 - x^2) u = 0"""
    c = {k % 2: sp.Integer(1)}; j = k % 2
    while j < k: c[j + 2] = c[j] * sp.Rational(j * (j + 3) - k * (k + 3), (j + 1) * (j + 2)); j += 2
    u = sum(c[j] * x ** j for j in c); assert sp.expand(sp.diff((1 - x ** 2) ** 2 * sp.diff(u, x), x) + k * (k + 3) * (1 - x ** 2) * u) == 0
    return u
I = lambda f: sp.integrate(sp.expand(f), (x, -1, 1))
print("the modes:"); [print("  k = %d: %s" % (k, phi(k))) for k in range(7)]
print("relative change of the moment of order j for the sound k = 2 i, divided by the amplitude, exact integrals against the formula")
for j in range(1, 7):
    r = []
    for i in range(1, 7):
        v = (j + 2) * I((1 - x ** 2) ** (j + 1) * phi(2 * i)) / I((1 - x ** 2) ** (j + 2))
        num = sp.Integer(1) * sp.prod([j - l for l in range(i)]); den = sp.prod([sp.Rational(2 * j + 7, 2) + l for l in range(i - 1)]); assert v == num / den; r.append(v)
    print("  j = %d: " % j, ' '.join("%8s" % v for v in r))
print("light with intensity 1 + eta x: the total intensity (j = 0) and the normalized moments, for k = 2 i + 1, divided by the amplitude and by eta")
raw = lambda j, i: (j + 2) * I((1 - x ** 2) ** (j + 1) * x * phi(2 * i + 1)) / I((1 - x ** 2) ** (j + 2))
for j in range(5):
    r = [raw(j, i) - (raw(0, i) if j else 0) for i in range(6)]
    assert [v != 0 for v in r] == ([True] + [False] * 5 if j == 0 else [False] + [i <= j for i in range(1, 6)])
    print("  j = %d: " % j, ' '.join("%8s" % v for v in r))
print("change of the spectrum at the shift D = D_0 (1 - x^2), divided by the spectrum and by the amplitude, against phi(x) / 2 x^2")
z = np.linspace(-1.05, 1.05, 2000001); e = 1e-4
for k in (2, 4, 6):
    p = sp.lambdify(x, phi(k)); er = 0
    for X in np.linspace(.2, .9, 8):
        w = [np.sum(1 - z ** 2 + s * e * p(z) > 1 - X ** 2) * (z[1] - z[0]) for s in (1, -1)]; er = max(er, abs((w[0] - w[1]) / 2 / e / (2 * X) - p(X) / (2 * X * X)))
    print("  k = %d: largest error %.1e, value at x = 0.9: %.3f" % (k, er, p(.9) / 1.62))
print("the statistic with q(1 - x^2) = phi_k(x) (light 1), or phi_k(x) / x (light x): which sounds does it hear?")
u = sp.symbols('u')
for k in range(1, 9):
    q = sum(c * (1 - u) ** (d // 2) for (d,), c in sp.Poly(phi(k), x).terms()); W = x ** (k % 2)
    assert sp.expand(q.subs(u, 1 - x ** 2) * W - phi(k)) == 0
    assert [l for l in range(1, 11) if I((1 - x ** 2) * W * q.subs(u, 1 - x ** 2) * phi(l)) != 0] == [k]
    if k in (2, 3, 4, 5): print("  k = %d: q(u) = %s" % (k, sp.expand(q)))
print("  checked for k = 1, ..., 8: only the sound k")
# every harmonic trap: after a linear change of variables the cloud is the unit ball, and the density is 1 - r^2
y, w = sp.symbols('y w'); r2 = x ** 2 + y ** 2 + w ** 2
def ball(p):
    """integral over the unit ball"""
    s = 0; h = lambda n: sp.gamma(sp.Rational(n + 1, 2))
    for (i, j, l), c in sp.Poly(sp.expand(p), x, y, w).terms():
        if i % 2 == j % 2 == l % 2 == 0: s += c * h(i) * h(j) * h(l) / sp.gamma(sp.Rational(i + j + l + 5, 2))
    return sp.simplify(s)
even = lambda d: [x ** i * y ** j * w ** (d - i - j) for i in range(0, d + 1, 2) for j in range(0, d + 1 - i, 2)]
rng = np.random.default_rng(1)
print("random polynomials of degree 2 i orthogonal to those of smaller degree, on the unit ball: the change of M_j depends only on the value at the center")
for i in (1, 2):
    f = sum(int(rng.integers(-5, 6)) * m for m in even(2 * i)); low = [m for d in range(0, 2 * i, 2) for m in even(d)]; c = sp.symbols('c0:%d' % len(low))
    f = f + sum(a * b for a, b in zip(c, low)); f = sp.expand(f.subs(sp.solve([ball(f * m) for m in low], c))); f0 = f.subs({x: 0, y: 0, w: 0}); assert f0 != 0
    for j in range(1, 5):
        num = sp.Integer(1) * sp.prod([j - l for l in range(i)]); den = sp.prod([sp.Rational(2 * j + 7, 2) + l for l in range(i - 1)])
        assert sp.simplify((j + 1) * ball((1 - r2) ** j * f) / ball((1 - r2) ** (j + 1)) - f0 * num / den) == 0
    print("  degree %d, j = 1, 2, 3, 4: the formula holds exactly" % (2 * i))
