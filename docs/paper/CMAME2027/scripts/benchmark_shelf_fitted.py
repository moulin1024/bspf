"""Interleave the three fitted spaces on identical frozen C2 shelf data."""

import argparse
import csv
from pathlib import Path
import sys
from types import SimpleNamespace
from time import perf_counter
from time_shelf_fc import flux_vector, trace_values, TIMES
import numpy as np
from scipy.interpolate import PPoly


def main(calgo_src):
    data = Path(__file__).resolve().parent
    shelf = data.parents[2] / "bspf-fluid/examples/internal_shelf"
    if not shelf.is_dir():
        shelf = data.parents[1] / "release/bspf-fluid/examples/internal_shelf"
    sys.path.insert(0, str(shelf))
    from replay_face_flux import Replay, trace_map

    from matched_tb_tables import matched_tables
    from compare import gll

    def tb(n, z):
        omega = (2*np.pi/1.5)*np.arange(1,(n-8)//2+1)
        return matched_tables(calgo_src, gll(n), z, omega)

    with np.load(data / "shelf-c2-inputs.npz") as a:
        x, s = a["x"], a["s"]
        h = PPoly(a["bed_coeff"], a["knots"])
        trace, omega, ref = a["trace"], a["vorticity"], a["q4"]
        np.testing.assert_array_equal(a["times"], TIMES)
    z = h(x)[:, None] * (s - 1)
    g = SimpleNamespace(
        x=x,
        s=s,
        dx=x[1] - x[0],
        ds=s[1] - s[0],
        h=h,
        z=z,
        zc=np.empty((len(x) - 1, len(s) - 1)),
        ez=4,
    )
    ends = np.array([[trace_values(t, s) for t in pair] for pair in trace])
    rows = []
    for batch in range(3):
        plans = []
        for method, n, period in [
            (m, n, p)
            for n in (10, 12, 14, 16)
            for m, p in (("SEM", None), ("TB", tb), ("BSPF", 1.5))
        ]:
            start = perf_counter()
            plan = Replay(g, 24, 4, n, period, trace_map(g), 3)
            assert plan.dofs == (24 * (n - 1) - 1) * (4 * (n - 1) - 1)
            rows.append(
                (method, 24, 4, n, "setup", batch, "", perf_counter() - start, "")
            )
            plans.append((method, n, plan))
            flux_vector(plan.solve(omega[0], ends[0]))
        for repeat in range(5):
            for j in np.roll(np.arange(4), repeat + batch):
                for i in np.roll(
                    np.arange(len(plans))[
                        :: 1 if (repeat + j + batch) % 2 == 0 else -1
                    ],
                    repeat + j,
                ):
                    method, n, plan = plans[i]
                    start = perf_counter()
                    flux = flux_vector(plan.solve(omega[j], ends[j]))
                    elapsed = perf_counter() - start
                    err = np.linalg.norm(flux - ref[j]) / np.linalg.norm(ref[j])
                    rows.append(
                        (
                            method,
                            24,
                            4,
                            n,
                            "online",
                            batch * 5 + repeat,
                            TIMES[j],
                            elapsed,
                            err,
                        )
                    )
        del plans, plan
    with (data / "shelf-three-methods.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            "method nx nz n phase repeat snapshot_s wall_s relative_flux_error".split()
        )
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calgo_src", type=Path)
    main(parser.parse_args().calgo_src.resolve())
