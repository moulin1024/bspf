"""Conditioning of the harmonic remainders in Section 2.3 (d=7, T=3/2, k<=63)."""
import csv
from pathlib import Path

import mpmath as mp
import numpy as np

DATA = Path(__file__).resolve().parent
DEGREE, PERIOD, KMAX = 7, mp.mpf(3) / 2, 63


def gll(n):
    inner = np.polynomial.legendre.Legendre.basis(n - 1).deriv().roots().real
    nodes = [mp.mpf(-1)] + [mp.findroot(lambda s: mp.diff(lambda u: mp.legendre(n - 1, u), s),
                                        mp.mpf(float(x))) for x in np.sort(inner)] + [mp.mpf(1)]
    return [(s + 1) / 2 for s in nodes]


def legendre(k, xi):
    return mp.sqrt(2 * k + 1) * mp.legendre(k, 2 * xi - 1)


def blocks(m):
    """Column-normalized even and odd Legendre tail blocks, rows DEGREE<k<=KMAX."""
    alpha = [mp.pi * j / PERIOD for j in range(1, m + 1)]
    out = []
    for parity in (0, 1):
        rows = [k for k in range(DEGREE + 1, KMAX + 1) if k % 2 == parity]
        a = mp.matrix(len(rows), m)
        for i, k in enumerate(rows):
            for j, x in enumerate(alpha):
                # i^k sqrt(2k+1) j_k(alpha): real part for even k, imaginary for odd k.
                a[i, j] = (-1) ** (k // 2) * mp.sqrt(2 * k + 1) * mp.sqrt(mp.pi / (2 * x)) \
                    * mp.besselj(k + mp.mpf(1) / 2, x)
        for j in range(m):
            norm = mp.norm(a[:, j])
            for i in range(len(rows)):
                a[i, j] /= norm
        out.append((rows, a))
    return out


def condition(matrix):
    sigma = mp.svd_r(matrix, compute_uv=False)
    return max(sigma) / min(sigma)


def nodal_condition(m, parts, orthonormal):
    n = DEGREE + 1 + 2 * m
    nodes = gll(n)
    w = mp.matrix(n, n)
    columns = []
    for rows, a in parts:
        q = mp.qr(a)[0][:, :m] if orthonormal else a
        columns.extend((rows, q, j) for j in range(m))
    for r, x in enumerate(nodes):
        for k in range(DEGREE + 1):
            # Orthonormal L_k, as in examples/swiss/rhs_frequency.py (BSPFTables).
            w[r, k] = legendre(k, x)
        for c, (rows, q, j) in enumerate(columns):
            w[r, DEGREE + 1 + c] = mp.fsum(q[i, j] * legendre(k, x) for i, k in enumerate(rows))
    return condition(w)


def main():
    mp.mp.dps = 60
    result = []
    for m in range(1, 9):
        parts = blocks(m)
        row = (m, DEGREE + 1 + 2 * m, *(float(condition(a)) for _, a in parts),
               float(nodal_condition(m, parts, False)), float(nodal_condition(m, parts, True)))
        print(row, flush=True)
        result.append(row)
    with (DATA / "tail-conditioning.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(("pairs", "n", "kappa_even", "kappa_odd", "kappa_W_normalized",
                         "kappa_W_orthonormal"))
        writer.writerows(result)


if __name__ == "__main__":
    main()
