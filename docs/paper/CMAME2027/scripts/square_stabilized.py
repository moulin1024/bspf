"""Square Dirichlet problem (Section 3.2): SEM, BSPF and stabilized TB variants.

Self-contained: reproduces the sampled data, reconstruction and Galerkin solve of
examples/swiss/square_matched_tb.py, with the nodal tables supplied by each variant.
"""
import csv
import warnings
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import legvander, legder
from scipy.interpolate import BarycentricInterpolator
from scipy.linalg import eigh, qr, solve
from scipy.special import roots_jacobi, roots_legendre, spherical_jn

T, D, ORDER = 1.5, 7, 16


def kmax(m):
    """Legendre cutoff: 63 as in BSPFTables, extended for high frequencies (alpha_m = pi m / T)."""
    return max(63, int(np.ceil(1.3 * np.pi * m / T)) + 40)


def gll(n):
    return np.r_[0, (1 + roots_jacobi(n - 2, 1, 1)[0]) / 2, 1]


def gauss(q):
    t, _ = roots_legendre(q)
    w = 1 / (legvander(t, q - 1) ** 2 @ (2 * np.arange(q) + 1))
    return (1 + t) / 2, w


def reconstruction(nodes, z):
    x = z * (len(nodes) - 1)
    base = np.clip(np.floor(x).astype(int) - (ORDER - 1) // 2, 0, len(nodes) - ORDER)
    pol = BarycentricInterpolator(np.arange(ORDER), np.eye(ORDER), random_state=0)
    ids = base[:, None] + np.arange(ORDER)
    b = np.zeros((len(z), len(nodes)))
    b[np.arange(len(z))[:, None], ids] = pol(x - base)
    return b


def manufactured(xy, quantity):
    x, y = xy[..., 0], xy[..., 1]
    r = np.zeros(x.shape)
    for i, (a, kx, ky, ph) in enumerate([(1, 7, -5, .4), (.43, 18, 14, -.7), (.16, -31, 24, .9), (.09, 46, -19, .2)]):
        t = kx * x + ky * y + ph
        r += a * np.sin(t) * (kx * kx + ky * ky if quantity == "rhs" else 1)
    x, y = x - .77, y - .78
    env = .65 * np.exp(-70 * x * x - 110 * y * y)
    t = 16 * x + 9 * y
    c, s = np.cos(t), np.sin(t)
    hx, hy = -140 * x, -220 * y
    if quantity == "rhs":
        r += env * ((360 + 337 - hx * hx - hy * hy) * c + 2 * (16 * hx + 9 * hy) * s)
    else:
        r += env * c
    return r


@lru_cache(maxsize=4)
def samples(count):
    nodes = np.linspace(0, 1, count)
    xy = np.stack(np.meshgrid(nodes, nodes, indexing="ij"), axis=-1)
    edges = np.stack([xy[0], xy[-1], xy[:, 0], xy[:, -1]])
    return nodes, manufactured(xy, "rhs"), manufactured(edges, "value")


@lru_cache(maxsize=8)
def reference(q):
    z, w = gauss(q)
    return manufactured(np.stack(np.meshgrid(z, z, indexing="ij"), axis=-1), "value"), np.sqrt(np.outer(w, w))


# ---------------------------------------------------------------- nodal tables
def legendre_tables(coeff, nodes, z):
    """Cardinal tables from modal columns given as ordinary Legendre P_k(2x-1) coefficients."""
    size = coeff.shape[0]
    nodal, values = legvander(2 * nodes - 1, size - 1), legvander(2 * z - 1, size - 1)
    deriv = values[:, :-1] @ (2 * legder(np.eye(size)))
    card = coeff @ solve(nodal @ coeff, np.eye(len(nodes)))
    return values @ card, deriv @ card


def analytic_coeff(n, d, m):
    K = kmax(m)
    deg = np.arange(K + 1)
    coeff = np.zeros((K + 1, n))
    coeff[:d + 1, :d + 1] = np.diag(np.sqrt(2 * deg[:d + 1] + 1))
    freq = np.arange(1, m + 1) / T
    for p in (0, 1):
        ell = deg[d + 1:][(deg[d + 1:] % 2) == p][:, None]
        waves = (-1.) ** (ell // 2) * np.sqrt(2 * ell + 1) * spherical_jn(ell, np.pi * freq)
        waves = waves / np.linalg.norm(waves, axis=0)
        waves = qr(waves, mode="economic")[0]
        cols = d + 1 + p * m + np.arange(m)
        coeff[ell[:, 0][:, None], cols[None, :]] = np.sqrt(2 * ell + 1) * waves
    return coeff


def tb_endpoint_tables(n, z, normalize_rows):
    """Bernstein-like TB basis from endpoint jets (shifted monomials, uncentred harmonics)."""
    m = (n - 8) // 2
    om = 2 * np.pi * np.arange(1, m + 1) / T

    def jet(x, k):
        poly = [np.prod(np.arange(j - k + 1, j + 1)) * x ** (j - k) if j >= k else 0. for j in range(8)]
        ph = om * x + k * np.pi / 2
        return np.r_[poly, np.ravel(np.column_stack((om ** k * np.cos(ph), om ** k * np.sin(ph))))]

    def gen(x, deriv=False):
        x = np.asarray(x)
        if deriv:
            poly = np.column_stack([j * x ** (j - 1) if j else 0 * x for j in range(8)])
            h = np.stack((-om * np.sin(np.outer(x, om)), om * np.cos(np.outer(x, om))), axis=-1).reshape(len(x), -1)
        else:
            poly = np.column_stack([x ** j for j in range(8)])
            h = np.stack((np.cos(np.outer(x, om)), np.sin(np.outer(x, om))), axis=-1).reshape(len(x), -1)
        return np.column_stack((poly, h))

    left = [jet(0., k) for k in range(n)]
    right = [jet(1., k) for k in range(n - 1)]
    coords = np.zeros((n, n))
    for i in range(n):
        A = np.array(left[:i + 1] + right[:n - 1 - i])
        t = np.zeros(n); t[i] = 1
        if normalize_rows:
            sc = 1 / np.linalg.norm(A, axis=1)
            A, t = A * sc[:, None], t * sc
        coords[:, i] = solve(A, t)
    nodes = gll(n)
    card = coords @ solve(gen(nodes) @ coords, np.eye(n))
    return gen(z) @ card, gen(z, True) @ card


def restricted_tables(n, z, pairs=1):
    """Keep at most `pairs` harmonic pairs and fill the remaining dimension with polynomials (accurate tables)."""
    m = min(pairs, (n - 8) // 2)
    return legendre_tables(analytic_coeff(n, n - 1 - 2 * m, m), gll(n), z)


VARIANTS = {
    "SEM": lambda n, z: restricted_tables(n, z, 0),
    "BSPF": lambda n, z: legendre_tables(analytic_coeff(n, D, (n - 8) // 2), gll(n), z),
    "tb_rownorm": lambda n, z: tb_endpoint_tables(n, z, True),
    "one_pair": restricted_tables,
}


def measure(tables, n, q, check, count=193):
    nodes, source, edges = samples(count)
    interp = reconstruction(nodes, gll(n))
    boundary = edges @ interp.T
    z, w = gauss(q)
    b, d = tables(n, z)
    mass, stiff = b.T @ (w[:, None] * b), d.T @ (w[:, None] * d)
    inside = slice(1, -1)
    lam, v = eigh(stiff[inside, inside], mass[inside, inside])
    lift = np.zeros((n, n))
    lift[0], lift[-1], lift[:, 0], lift[:, -1] = boundary
    test = b.T @ (w[:, None] * reconstruction(nodes, z))
    rhs = test @ source @ test.T - stiff @ lift @ mass - mass @ lift @ stiff
    lift[inside, inside] = v @ ((v.T @ rhs[inside, inside] @ v) / (lam[:, None] + lam)) @ v.T
    val = tables(n, gauss(check)[0])[0]
    exact, weights = reference(check)
    return np.linalg.norm(weights * (val @ lift @ val.T - exact)) / np.linalg.norm(weights * exact)


def run(dest):
    rows = []
    for name, tables in VARIANTS.items():
        for n in range(8, 59, 2):
            try:
                e, c = measure(tables, n, 144, 192), measure(tables, n, 192, 240)
                status = "verified" if np.isclose(e, c, rtol=.025, atol=8e-15) else "quadrature sensitive"
            except (np.linalg.LinAlgError, ValueError) as err:
                e = c = float("nan"); status = type(err).__name__
            rows.append((name, n, (n - 2) ** 2, e, c, status))
            print(name, n, f"{e:.3e}", f"{c:.3e}", status, flush=True)
    with open(dest, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(("method", "n", "free_dof", "error", "check", "status"))
        wr.writerows(rows)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    run(sys.argv[1] if len(sys.argv) > 1 else "square-stabilized.csv")
