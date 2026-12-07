"""Run with the path to the unmodified ACM CALGO 1020/Matlab/Src directory."""
import argparse
import csv
from pathlib import Path
from matched_tb_tables import calgo

import mpmath as mp
import numpy as np
from numpy.polynomial.legendre import legvander
from scipy.linalg import qr, solve, solve_triangular
from scipy.special import roots_legendre, spherical_jn

from check_same_space import (BSPFTables, array, direct_tables, double_pressure,
                              precise_pressure, precise_tables)

DATA = Path(__file__).resolve().parent


def legendre_tables(tables, freq, stage):
    orders = tables.degrees[:, None]
    coeff = np.zeros((len(orders), len(tables.nodes)))
    coeff[:8, :8] = np.diag(np.sqrt(2*orders[:8, 0]+1))  # orthonormal L_0..L_7, as in BSPFTables
    high = orders[8:]
    amplitudes = ((-1.)**(high//2) * np.sqrt(2*high+1)
                  * spherical_jn(high, np.pi*freq))
    waves = np.zeros((len(high), 2*len(freq)))
    for parity in (0, 1):
        waves[parity::2, parity::2] = amplitudes[parity::2]
    if stage == "projected_qr":
        # Identical parity blocks and truncation, using numerical inner products.
        x,w = roots_legendre(128)
        phase = np.pi*x[:,None]*freq
        polynomials = legvander(x, len(orders)-1)[:,8:] * np.sqrt(2*high.T+1)
        for parity, fn in enumerate((np.cos,np.sin)):
            waves[parity::2,parity::2] = polynomials[:,parity::2].T @ (
                (w/2)[:,None]*fn(phase))
    waves /= np.linalg.norm(waves, axis=0)
    if stage == "projected_qr":
        for parity in (0,1):
            waves[parity::2,parity::2] = qr(waves[parity::2,parity::2],
                                             mode="economic")[0]
    if stage == "joint_qr":
        waves = qr(waves, mode="economic")[0]
    coeff[8:, 8:] = np.sqrt(2*high+1)*waves
    card = solve((tables.nodal @ coeff).T, coeff.T).T
    return tables.values @ card, tables.derivatives @ card


def native_pressure(b,d,z,w):
    # QR of the weighted gradient avoids squaring its condition number
    # when solving in native Bernstein coordinates.
    b,d = b[:,1:-1],d[:,1:-1]
    r = 1+z
    weights = np.outer(w,w)
    g = np.vstack((np.sqrt(weights*r[:,None]).reshape(-1,1)*np.kron(d,b),
                   np.sqrt(weights/r[:,None]).reshape(-1,1)*np.kron(b,d)))
    from annular_mms import radial_source, angular_factor
    load = np.outer(b.T @ (w*r*radial_source(z,np)),b.T @ (w*angular_factor(z,np)))
    R = qr(g,mode="r")[0][:g.shape[1]]
    y = solve_triangular(R.T, load.ravel(), lower=True)
    u = solve_triangular(R, y).reshape(load.shape)
    return b @ u @ b.T


def run(src):
    z,w = roots_legendre(40)
    z,w = (1+z)/2,w/2
    zm,wm = list(map(mp.mpf,z)),list(map(mp.mpf,w))
    scale = np.sqrt(np.outer(w*(1+z),w))
    mp.mp.dps = 80
    rows = []
    for m in (1,3,5,7,8):
        n = 8+2*m
        tables = BSPFTables(z,n)
        freq = np.arange(1,m+1)/1.5
        b,d = precise_tables(list(map(mp.mpf,tables.nodes)),zm,m,False)
        # Independent endpoint-jet TB construction in high precision; also checks
        # positive partition weights. Test agreement before rounding to double.
        ref_tb = precise_tables(list(map(mp.mpf,tables.nodes)),zm,m,True,tb=True)
        coordinate_error = max(mp.norm(x-y)/mp.norm(x) for x,y in zip((b,d),ref_tb))
        assert coordinate_error < mp.mpf("1e-45"), coordinate_error
        print("80-digit TB coordinate check", n, float(coordinate_error), flush=True)
        p = array(precise_pressure(b,d,zm,wm))
        b,d = array(b),array(d)
        wtb,btb,dtb = calgo(src,z,tables.nodes,2*np.pi*freq)
        # Native TB Dirichlet solve uses interior Bernstein coefficients directly.
        native = native_pressure(btb,dtb,z,w)
        variants = dict(raw=direct_tables(tables.nodes,z,m),
                        calgo=(solve(wtb.T,btb.T).T,solve(wtb.T,dtb.T).T),
                        tail_only=legendre_tables(tables,freq,"tail_only"),
                        projected_qr=legendre_tables(tables,freq,"projected_qr"),
                        joint_qr=legendre_tables(tables,freq,"joint_qr"),
                        parity_qr=tables.evaluate(freq))
        def error(a,ref):
            return np.linalg.norm(a-ref)/np.linalg.norm(ref)
        for name,(bv,dv) in variants.items():
            pd = double_pressure(bv,dv,z,w)
            rows.append((n,m,name,error(bv,b),error(dv,d),error(scale*pd,scale*p)))
        rows.append((n,m,"calgo_native","","",error(scale*native,scale*p)))
        print(n, [(r[2],format(r[-1],".3g")) for r in rows[-7:]],flush=True)
    with (DATA/"multifrequency-ablation.csv").open("w") as f:
        writer=csv.writer(f)
        writer.writerow(("n","pairs","method","B_rel_F","D_rel_F","pressure_rel_L2"))
        writer.writerows(rows)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calgo_src",type=Path)
    run(parser.parse_args().calgo_src.resolve())
