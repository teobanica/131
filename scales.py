"""The hydrogen condensate of the MIT experiment in numbers (Sections 1, 5, 7, 8).  SI units inside."""
from math import pi, sqrt, exp
from mpmath import polylog
hb, kB, m, muB, grav = 1.054571817e-34, 1.380649e-23, 1.6735328e-27, 9.2740100783e-24, 9.81
a11 = 0.0648e-9; n0 = 4.8e21; wz = 2 * pi * 10.2; wr = 2 * pi * 3900; T = 45e-6; theta = 35e-6
g = 4 * pi * hb ** 2 * a11 / m; mu = g * n0; c = sqrt(mu / m); L = sqrt(2 * mu / m) / wz; R = sqrt(2 * mu / m) / wr
N = 8 * pi / 15 * n0 * R ** 2 * L; lam = sqrt(2 * pi) * hb / sqrt(m * kB * T); nT = 2.612375 / lam ** 3
print("mu / kB = %.2f uK, mu / hbar omega = %.1f, mu / theta = %.3f" % (mu / kB * 1e6, mu / hb / wr, mu / kB / theta))
print("length %.1f mm, diameter %.1f um, atoms %.2e" % (2e3 * L, 2e6 * R, N))
print("gas parameter sqrt(n a^3) = %.1e, healing length %.2f um" % (sqrt(n0 * a11 ** 3), 1e6 / sqrt(8 * pi * n0 * a11)))
print("local speed of sound in the center %.1f cm/s, axial speed %.1f cm/s" % (100 * c, 100 * c / sqrt(2)))
print("time of sound: pi L / c = %.1f ms, 2 pi / omega_z = %.1f ms" % (1e3 * pi * L / (c / sqrt(2)), 2e3 * pi / wz))
print("periods of the sounds k = 1, ..., 6 in ms:", ' '.join("%.1f" % (4e3 * pi / wz / sqrt(k * (k + 3))) for k in range(1, 7)))
print("Landau damping of a uniform gas for kB T >> mu, Gamma / omega = %.1e, that is %.0f periods" % (3 * pi / 8 * kB * T * a11 / hb / c, 1 / (2 * pi * 3 * pi / 8 * kB * T * a11 / hb / c)))
print("the line of the condensate extends to 0.9 MHz for the laser, that is D_0 = 1.8 MHz for the atom, which absorbs 2 photons")
for a12 in (-1.4e-9, -2.3e-9):
    for f in (1, 2):
        k = f * 2 * hb * abs(a12 - a11) / m; n = 1.8e6 / k; c0 = sqrt(g * n / 2 / m)
        print("a12 = %.1f nm, shift %s kappa n: density %.1f 10^15 cm^-3, axial speed in the center %.1f cm/s, mean value <c^2>^(1/2) %.1f cm/s" % (a12 * 1e9, "" if f == 1 else "2", n / 1e21, 100 * c0, 100 * c0 * sqrt(6 / 7)))
print("density of the thermal atoms at the center %.1e per cm^3, n_T / n_0 = %.3f, 2 n_T / n_0 = %.3f" % (nT / 1e6, nT / n0, 2 * nT / n0))
k = 2 * hb * (1.4e-9 + a11) / m; print("shift 2 kappa n_T of the thermal atoms outside the condensate: %.3f MHz, that is %.3f of 1.8 MHz" % (2 * k * nT / 1e6, 2 * k * nT / 1.8e6))
x = mu / kB / T; var = 1 - float(polylog(1.5, exp(-x)).real) / 2.612375
print("n_T at the center of the condensate is smaller than at its boundary by %.0f percent, this changes the shift by %.3f of 1.8 MHz" % (100 * var, 2 * k * nT / 1.8e6 * var))
print("a pulse of 0.5 ms resolves %.0f kHz, that is %.4f of the largest shift 1.8 MHz" % (1 / 0.5, 2 / 1800))
print("force: weight of an atom over half of the length, divided by mu: %.1f;  a force F with F L = mu / 30 needs a field gradient of %.1f mG/cm" % (m * grav * L / mu, mu / 30 / L / muB * 1e4 * 1e3 / 100))
print("occupation k_B T / hbar omega_1 of the first sound: %.1e" % (kB * T / hb / wz))
print("k_B T / (N mu) = %.1e" % (kB * T / N / mu))
print("loss of atoms during one period of the sound k = 2, for a rate of 1.6 per second: %.1f percent" % (100 * (1 - exp(-1.6 * 4 * pi / wz / sqrt(10)))))
print("one sweep of 0.94 s contains %.1f periods of the first sound" % (.94 * 10.2))
print("time of sound divided by the period of an atom, for mu proportional to n^gamma: " + ", ".join("%.3f (gamma = %s)" % (sqrt(2 + 2 / v) / 2, s) for v, s in ((1, "1"), (2 / 3, "2/3"), (1 / 2, "1/2"))))
