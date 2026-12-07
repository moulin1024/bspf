"""Nodal (cardinal) property of the BSPF tables with and without orthonormalization.

Section 3.4 quotes the deviation max|B(xi) - I| of the computed cardinal functions at
the GLL nodes when the analytic remainders are column-normalized but not orthonormalized
(about 2e-9 with eight harmonic pairs). The full construction keeps it near 1e-15.
"""
import numpy as np
from scipy.linalg import qr
from scipy.special import spherical_jn

import square_stabilized as s


def coefficients(n, d, m, orthonormalize):
    K = s.kmax(m)
    deg = np.arange(K + 1)
    c = np.zeros((K + 1, n))
    c[:d + 1, :d + 1] = np.diag(np.sqrt(2 * deg[:d + 1] + 1))
    freq = np.arange(1, m + 1) / s.T
    for parity in (0, 1):
        ell = deg[d + 1:][(deg[d + 1:] % 2) == parity][:, None]
        w = (-1.) ** (ell // 2) * np.sqrt(2 * ell + 1) * spherical_jn(ell, np.pi * freq)
        w = w / np.linalg.norm(w, axis=0)
        if orthonormalize:
            w = qr(w, mode="economic")[0]
        cols = d + 1 + parity * m + np.arange(m)
        c[ell[:, 0][:, None], cols[None, :]] = np.sqrt(2 * ell + 1) * w
    return c


def main():
    print("pairs  n  normalized-only  orthonormalized")
    for n in (10, 14, 18, 22, 24):
        m, nodes = (n - 8) // 2, s.gll(n)
        dev = [abs(s.legendre_tables(coefficients(n, 7, m, q), nodes, nodes)[0] - np.eye(n)).max()
               for q in (False, True)]
        print(f"{m:5d} {n:2d}  {dev[0]:15.2e}  {dev[1]:15.2e}")


if __name__ == "__main__":
    main()
