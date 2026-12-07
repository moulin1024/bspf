"""Section 3 same-space control. Run from the checkout with Python, SciPy and mpmath."""
import csv
from pathlib import Path
import sys

from annular_mms import angular_factor, pressure, radial_source

import mpmath as mp
import numpy as np
from numpy.polynomial.legendre import legder, legvander
from scipy.linalg import solve
from scipy.special import roots_legendre

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/swiss"))
from rhs_frequency import BSPFTables


def direct_tables(nodes, points, m):
    freq = np.pi * np.arange(1, m + 1) / 1.5

    def modal(x, derivative):
        phase = (2 * x[:, None] - 1) * freq
        poly = legvander(2 * x - 1, 7)
        if derivative:
            return np.column_stack((2 * poly[:, :7] @ legder(np.eye(8)),
                                    -2 * freq * np.sin(phase), 2 * freq * np.cos(phase)))
        return np.column_stack((poly, np.cos(phase), np.sin(phase)))

    w = modal(nodes, False)
    return tuple(solve(w.T, modal(points, d).T).T for d in (False, True))


def precise_tables(nodes, points, m, shifted, tb=False):
    def row(x, derivative):
        s = 2*x-1
        if shifted:
            poly = [k*x**(k-1) if derivative and k else
                    (0 if derivative else x**k) for k in range(8)]
        else:
            poly = [mp.diff(lambda z: mp.legendre(k, 2*z-1), x)
                    if derivative else mp.legendre(k, s) for k in range(8)]
        for j in range(1, m+1):
            omega = 4*mp.pi*j/3
            arg = omega*(x if shifted else s/2)
            poly.extend((-omega*mp.sin(arg), omega*mp.cos(arg)) if derivative
                        else (mp.cos(arg), mp.sin(arg)))
        return poly

    nodal = mp.matrix([row(x, False) for x in nodes])
    coords = mp.eye(len(nodes))
    if tb:
        # One-span normalized Bernstein basis of the prescribed EC space.
        # Set the leading left derivative to one before partition normalization.
        n = len(nodes)
        def jet(x, k):
            assert shifted
            values = [mp.fac(j)/mp.fac(j-k)*x**(j-k) if j>=k else 0 for j in range(8)]
            for j in range(1,m+1):
                omega = 4*mp.pi*j/3
                phase = omega*x+k*mp.pi/2
                values.extend((omega**k*mp.cos(phase),omega**k*mp.sin(phase)))
            return values
        left = [jet(0,k) for k in range(n)]
        right = [jet(1,k) for k in range(n-1)]
        for i in range(n):
            system = mp.matrix(left[:i+1] + right[:n-1-i])
            target = mp.matrix(n,1)
            target[i] = 1
            coords[:, i] = mp.lu_solve(system, target)
        constant = mp.eye(n)[:,0]
        weights = mp.lu_solve(coords, constant)
        assert min(weights) > 0
        coords = coords*mp.diag(weights)
    inverse = (nodal*coords)**-1
    return tuple((mp.matrix([row(x, d) for x in points])*coords)*inverse
                 for d in (False, True))


def precise_pressure(b, d, z, w):
    # Polar coordinates r=1+s, theta=t. Zero Dirichlet data on all edges.
    b, d = b[:, 1:-1], d[:, 1:-1]
    mass = b.T*mp.diag(w)*b
    stiffness = d.T*mp.diag(w)*d
    l_inv = mp.cholesky(mass)**-1
    eig, vec = mp.eigsy(l_inv*stiffness*l_inv.T)
    v = l_inv.T*vec
    r = [1+x for x in z]
    kr = d.T*mp.diag([a*h for a,h in zip(r,w)])*d
    mr = b.T*mp.diag([h/a for a,h in zip(r,w)])*b
    fr = b.T*mp.matrix([h*a*radial_source(x,mp) for h,a,x in zip(w,r,z)])
    ft = b.T*mp.matrix([h*angular_factor(x,mp) for h,x in zip(w,z)])
    rhs = fr*ft.T*v
    modal = mp.matrix(b.cols)
    for k in range(b.cols):
        modal[:, k] = mp.lu_solve(kr+eig[k]*mr, rhs[:, k])
    return b*modal*v.T*b.T


def double_pressure(b, d, z, w):
    b, d = b[:, 1:-1], d[:, 1:-1]
    r = 1+z
    def gram(a, weight):
        return a.T @ (weight[:, None]*a)
    operator = (np.kron(gram(d,w*r), gram(b,w))
                + np.kron(gram(b,w/r), gram(d,w)))
    load = np.outer(b.T @ (w*r*radial_source(z,np)), b.T @ (w*angular_factor(z,np)))
    u = solve(operator, load.ravel(), assume_a="pos").reshape(load.shape)
    return b @ u @ b.T


def array(matrix):
    return np.array(matrix.tolist(), dtype=float)


def run():
    mp.mp.dps = 80
    z, w = roots_legendre(40)
    z, w = (1+z)/2, w/2
    zm, wm = list(map(mp.mpf,z)), list(map(mp.mpf,w))
    scale = np.sqrt(np.outer(w*(1+z), w))
    exact = pressure(z[:, None], z[None, :])
    rows = []
    for m in (1, 3, 5, 7, 8):
        n = 8+2*m
        tables = BSPFTables(z,n)
        nodes = list(map(mp.mpf,tables.nodes))
        b, d = precise_tables(nodes,zm,m,False)
        p = precise_pressure(b,d,zm,wm)
        alt_b, alt_d = precise_tables(nodes,zm,m,True,tb=(m == 1))
        alt_p = precise_pressure(alt_b,alt_d,zm,wm)
        agreement = float(mp.norm(alt_p-p)/mp.norm(p))
        ref_b, ref_d, ref_p = map(array,(b,d,p))
        for name, (bd, dd) in [
            ("direct", direct_tables(tables.nodes,z,m)),
            ("tail", tables.evaluate(np.arange(1,m+1)/1.5))]:
            pd = double_pressure(bd,dd,z,w)
            def rel(diff, ref):
                return np.linalg.norm(diff)/np.linalg.norm(ref)
            row = (n,m,name,rel(bd-ref_b,ref_b),rel(dd-ref_d,ref_d),
                   rel(scale*(pd-ref_p),scale*ref_p),agreement,
                   rel(scale*(pd-exact),scale*exact))
            rows.append(row)
            print(row, flush=True)
    with Path(__file__).with_name("same-space.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(("n","pairs","basis","B_rel_F","D_rel_F","pressure_rel_L2",
                         "reference_coordinate_rel_F","pressure_vs_mms_rel_L2"))
        writer.writerows(rows)


if __name__ == "__main__":
    run()
