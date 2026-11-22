"""Forced explicit acoustics to a fixed time: uniform BSPF versus optimized Chebyshev.

Semidiscrete problem (unit sound speed, reflecting walls, consistent mass):
    M p'' + K p = cos(omega t) L,   p(0) = M^-1 (P, phi),   p'(0) = 0,
with exact solution p = P(X) cos(omega t) for a pressure MMS P. L is the weak form of
-Delta P - omega^2 P plus the Neumann flux of P, built exactly as each Poisson solver
builds its load (BSPF from the uniform samples, Chebyshev by Gauss quadrature).

Both methods advance with the same code: packed moment operators for stiffness and mass,
the same preconditioned mass solve, the same in-process Lanczos stability estimate and
the same explicit integrator. Only the Galerkin space differs.

Integrators:
  lf2  leapfrog, stable for dt*sqrt(lambda_max) < 2
  lf4  fourth-order modified-equation leapfrog
         p+ = 2p - p- + dt^2 p'' + dt^4/12 p'''',  p'''' = M^-1(F'' - K p''),
       stable for dt*sqrt(lambda_max) < sqrt(12)
"""
import argparse
import json
import math
import os
import socket
import sys
from time import perf_counter

import cupy as cp
import numpy as np

from pilot import HERE, BOX, Field, coords, transform
from poisson_moments import run as bspf_run, tensor, metric_terms
from compiled_metric_tensor import pack, apply_packed
from metric_tensor_poisson import rank
sys.path.insert(0, str(HERE.parent/'acoustics'))
from acoustic import highest

PRECONDITIONER_TOLERANCE = 1e-7     # tensor-train tail of the 1/det preconditioner
MASS_TOLERANCE = 1e-12               # relative residual of every consistent-mass solve
STABILITY = {'lf2': 2.0, 'lf4': math.sqrt(12.0)}
sync = cp.cuda.get_current_stream().synchronize


def weighted_mass(coeff, tables, tolerance):
    """Packed modal mass with a Chebyshev-expanded weight, truncated to a TT tail tolerance."""
    m = coeff.shape[0]
    u, s, v = np.linalg.svd(coeff.reshape(m, -1), full_matrices=False)
    r = rank(s, tolerance)
    u2, s2, v2 = np.linalg.svd((s[:r, None]*v[:r]).reshape(r*m, m), full_matrices=False)
    t = rank(s2, tolerance)
    cores = (u[:, :r].T, u2[:, :t].reshape(r, m, t).transpose(0, 2, 1), s2[:t, None]*v2[:t])
    table = tables[0, 0]
    n = table.shape[-1]
    factors = tuple((c@table.reshape(m, -1)).reshape(*c.shape[:-1], n, n) for c in cores)
    a, b, c, shape = pack(factors)
    return cp.asarray(a), cp.asarray(b), cp.asarray(c), shape


class Problem:
    def __init__(self, method, n, terms, mass_term, pre_term, load, mass_load, nodal, exact, weights):
        self.method, self.n = method, n
        self.terms, self.mass_term, self.pre_term = terms, mass_term, pre_term
        self.load, self.mass_load = load, mass_load
        self.nodal, self.exact, self.weights = nodal, exact, weights
        self.shape = load.shape
        self.mass_solves = 0
        self.mass_iterations = 0

    def stiffness(self, u):
        return sum(apply_packed(u, t) for t in self.terms)

    def mass(self, u):
        return apply_packed(u, self.mass_term)

    def solve_mass(self, b, x0=None):
        x = cp.zeros_like(b) if x0 is None else x0.copy()
        r = b - self.mass(x) if x0 is not None else b.copy()
        threshold = MASS_TOLERANCE**2*float(cp.vdot(b, b))
        rr = float(cp.vdot(r, r))
        z = apply_packed(r, self.pre_term)
        p = z.copy()
        rz = float(cp.vdot(r, z))
        for it in range(200):
            if rr <= threshold:
                self.mass_solves += 1
                self.mass_iterations += it
                return x
            mp = self.mass(p)
            alpha = rz/float(cp.vdot(p, mp))
            x += alpha*p
            r -= alpha*mp
            rr = float(cp.vdot(r, r))
            z = apply_packed(r, self.pre_term)
            new = float(cp.vdot(r, z))
            p = z + (new/rz)*p
            rz = new
        raise RuntimeError(('mass solve did not converge', rr/threshold))

    invmass = solve_mass          # used by the Lanczos estimator

    def error(self, u, t):
        """Relative nodal RMS against P cos(omega t) after aligning physical means."""
        v = self.nodal(u)
        e = self.exact*math.cos(self.omega*t)
        wsum = self.weights.sum()
        v = v - (self.weights*v).sum()/wsum
        e = e - (self.weights*e).sum()/wsum
        return float(cp.linalg.norm(v - e)/cp.linalg.norm(e))


def bspf_problem(n, field, omega):
    def hook(c):
        V, det, X, inv, left, modal = c['V'], c['det'], c['X'], c['inv'], c['left'], c['modal']
        mass_term, = metric_terms(cp.asnumpy(tensor(det, left)), modal, (-1, -1))
        pre_term = weighted_mass(cp.asnumpy(tensor(1/det, left)), modal, PRECONDITIONER_TOLERANCE)
        P, rhs, grad = Field(name=field+'_mms').values(X)
        Mv, Mf = c['volume_matrix'], c['face_matrix']
        # The forcing samples are -Delta P - omega^2 P; reconstruct them as the Poisson solver does.
        mass_load = tensor(det*P, Mv)
        load = tensor(det*rhs, Mv) - omega**2*mass_load
        for j in range(3):
            for side, idx in ((-1, 0), (1, -1)):
                sl = [slice(None)]*3
                sl[j] = idx
                sl = tuple(sl)
                area = side*det[sl][..., None]*inv[sl][..., j, :]
                load[sl] += Mf@(area*grad[sl]).sum(axis=-1)@Mf.T
        load -= load.sum()/c['volume']*c['mom']
        trap = cp.ones(n)
        trap[[0, -1]] = .5
        weights = det*trap[:, None, None]*trap[None, :, None]*trap[None, None, :]
        return Problem('BSPF', n, c['terms'], mass_term, pre_term, tensor(load, V.T),
                       tensor(mass_load, V.T), lambda u: tensor(u, V), P, weights)
    return bspf_run(n, transient=hook)


def chebyshev_problem(n, field, omega):
    from chebyshev_moments import prepare
    from sweep import axis_for
    s = prepare(n)
    det = s.weights/s.quadrature
    mass_term, = metric_terms(cp.asnumpy(tensor(det, s.projection)), s.tables, (-1, -1))
    pre_term = weighted_mass(cp.asnumpy(tensor(1/det, s.projection)), s.tables, PRECONDITIONER_TOLERANCE)
    f = Field(name=field+'_mms')
    elliptic, _ = f.weak_load(s.z, s.w, s.B)
    q = len(s.z)
    values = cp.empty((q, q, q))
    for j in range(0, q, 6):
        sl = slice(j, j+6)
        X, _, _ = BOX.map(coords(s.z, s.z, s.z[sl], cp), cp)
        values[sl] = f.values(X)[0]
    bt = (s.B.T,)*3
    mass_load = transform(s.weights*values, *bt, cp)
    del values
    load = elliptic - omega**2*mass_load
    load -= load.sum()/s.weights.sum()*transform(s.weights, *bt, cp)
    zu = np.linspace(0, 1, n)
    interp = cp.asarray(axis_for('Chebyshev', n).evaluate(zu, 0)[0])
    zu = cp.asarray(zu)
    Xu, _, detu = BOX.map(coords(zu, zu, zu, cp), cp)
    trap = cp.ones(n)
    trap[[0, -1]] = .5
    weights = detu*trap[:, None, None]*trap[None, :, None]*trap[None, None, :]
    V = s.V
    problem = Problem('Chebyshev', n, s.terms, mass_term, pre_term, tensor(load, V.T),
                      tensor(mass_load, V.T), lambda u: tensor(tensor(u, V), interp),
                      f.values(Xu)[0], weights)
    problem.quadrature_check = quadrature_discrepancy(s, problem)
    return problem


def quadrature_discrepancy(s, problem):
    """Packed Chebyshev stiffness versus the FP64 Gauss-quadrature operator on a smooth field."""
    n = problem.n
    k = cp.arange(n, dtype=float)
    decay = cp.exp(-k/8)
    u = cp.random.RandomState(5).standard_normal((n, n, n))*decay[:, None, None]*decay[None, :, None]*decay[None, None, :]
    bm, dm = s.bm, s.dm
    mats = ((dm, bm, bm), (bm, dm, bm), (bm, bm, dm))
    grad = [transform(u, *m, cp) for m in mats]
    ref = cp.zeros_like(u)
    for indices, m in zip(((0, 1, 2), (1, 3, 4), (2, 4, 5)), mats):
        flux = sum(s.metric[i]*g for i, g in zip(indices, grad))
        ref += transform(flux, *(v.T for v in m), cp)
    return float(cp.linalg.norm(problem.stiffness(u) - ref)/cp.linalg.norm(ref))


def march(problem, integrator, dt, steps, omega):
    """Advance to steps*dt; returns the final state. Forcing enters as cos(omega t) g."""
    g = problem.g
    p0 = problem.p0
    y = problem.solve_mass(problem.stiffness(p0))
    a = g - y                                         # p''(0), cos(0) = 1
    if integrator == 'lf2':
        prev, now = p0, p0 + .5*dt**2*a
        for j in range(1, steps):
            c = math.cos(omega*j*dt)
            y = problem.solve_mass(problem.stiffness(now), y)
            prev, now = now, 2*now - prev + dt**2*(c*g - y)
        return now
    h = problem.h                                     # M^-1 K g
    w = problem.solve_mass(problem.stiffness(y))
    fourth = -omega**2*g - (h - w)                    # p''''(0) = M^-1(F'' - K p'')
    prev, now = p0, p0 + .5*dt**2*a + dt**4/24*fourth
    for j in range(1, steps):
        c = math.cos(omega*j*dt)
        y = problem.solve_mass(problem.stiffness(now), y)
        a = c*g - y
        w = problem.solve_mass(problem.stiffness(y), w)
        fourth = -omega**2*c*g - (c*h - w)
        prev, now = now, 2*now - prev + dt**2*a + dt**4/12*fourth
    return now


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('method', choices=['BSPF', 'Chebyshev'])
    parser.add_argument('n', type=int)
    parser.add_argument('field', choices=['wave', 'gaussian'])
    parser.add_argument('--integrator', choices=['lf2', 'lf4'], default='lf4')
    parser.add_argument('--final-time', type=float, default=.5)
    parser.add_argument('--omega', type=float, default=2*math.pi)
    parser.add_argument('--factor', type=float, default=.9, help='first step as a fraction of the critical step')
    parser.add_argument('--levels', type=int, default=4, help='maximum number of step halvings plus one')
    parser.add_argument('--stop', type=float, default=1e-10, help='stop halving below this error')
    parser.add_argument('--pilot', type=int, default=0, help='only time this many steps')
    parser.add_argument('--operator-cost', type=int, default=0,
                        help='time this many repeats of each operator evaluation and of one lf4 step, then stop')
    parser.add_argument('--output', default=str(HERE/'results'/'acoustic_march'))
    args = parser.parse_args()
    omega, T = args.omega, args.final_time
    if abs(math.cos(omega*T)) < .5:
        raise ValueError('Choose a final time where |cos(omega T)| >= 1/2')

    sync()
    start = perf_counter()
    build = bspf_problem if args.method == 'BSPF' else chebyshev_problem
    problem = build(args.n, args.field, omega)
    problem.omega = omega
    problem.p0 = problem.solve_mass(problem.mass_load)          # L2 projection of P
    problem.g = problem.solve_mass(problem.load)                # M^-1 L
    problem.h = problem.solve_mass(problem.stiffness(problem.g)) if args.integrator == 'lf4' else None
    sync()
    setup = perf_counter() - start

    start = perf_counter()
    lam, residual, lanczos_iterations, _ = highest(problem, 923)
    sync()
    lanczos = perf_counter() - start
    critical = STABILITY[args.integrator]/math.sqrt(lam)

    record = dict(method=args.method, n=args.n, field=args.field, integrator=args.integrator,
                  final_time=T, omega=omega, lambda_max=lam, lanczos_residual=residual,
                  lanczos_iterations=lanczos_iterations, critical_dt=critical,
                  leapfrog_critical_dt=2/math.sqrt(lam), setup_s=setup, lanczos_s=lanczos,
                  initial_error=problem.error(problem.p0, 0.),
                  preconditioner_ranks=[int(problem.pre_term[3][0]), int(problem.pre_term[3][1])],
                  quadrature_check=getattr(problem, 'quadrature_check', None),
                  gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(), node=socket.gethostname(),
                  job=os.environ.get('SLURM_JOB_ID'), trials=[])
    print({k: v for k, v in record.items() if k != 'trials'}, flush=True)

    if args.operator_cost:
        # Per-evaluation cost, matching mfem_poisson/acoustics.cpp: K x, M x, cold consistent-mass solve,
        # and one lf4 step (2 stiffness applies, 2 warm-started mass solves).
        x = problem.p0
        def timed(fn, repeats=args.operator_cost):
            fn(); fn(); sync()
            t0 = perf_counter()
            for _ in range(repeats):
                fn()
            sync()
            return (perf_counter() - t0)/repeats
        kx = problem.stiffness(x)
        problem.mass_solves = problem.mass_iterations = 0
        cost = dict(stiffness_apply_s=timed(lambda: problem.stiffness(x)),
                    mass_apply_s=timed(lambda: problem.mass(x)),
                    consistent_mass_solve_cold_s=timed(lambda: problem.solve_mass(kx)))
        cost['consistent_mass_cold_iterations'] = problem.mass_iterations/max(1, problem.mass_solves)
        problem.mass_solves = problem.mass_iterations = 0
        sync()
        t0 = perf_counter()
        march(problem, 'lf4', .9*STABILITY['lf4']/math.sqrt(lam), args.operator_cost, omega)
        sync()
        cost['lf4_step_consistent_s'] = (perf_counter() - t0)/args.operator_cost
        cost['lf4_consistent_warm_iterations'] = problem.mass_iterations/max(1, problem.mass_solves)
        h = 1/(args.n - 1)
        cost.update(method=args.method, n=args.n, dofs=args.n**3, lambda_max=lam, lambda_h2=lam*h*h,
                    lf2_critical_dt=2/math.sqrt(lam), lf4_critical_dt=math.sqrt(12/lam),
                    lanczos_iterations=lanczos_iterations, gpu=record['gpu'], node=record['node'],
                    job=record['job'], repeats=args.operator_cost)
        folder = os.path.join(args.output, '..', 'operator_cost', args.method)
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, f'{args.n}.json'), 'w') as fh:
            fh.write(json.dumps(cost, indent=2, allow_nan=False)+'\n')
        print(cost, flush=True)
        return

    if args.pilot:
        dt = args.factor*critical
        problem.mass_solves = problem.mass_iterations = 0
        sync()
        t0 = perf_counter()
        march(problem, args.integrator, dt, args.pilot, omega)
        sync()
        seconds = perf_counter() - t0
        print(dict(pilot_steps=args.pilot, seconds_per_step=seconds/args.pilot,
                   mass_iterations_per_solve=problem.mass_iterations/max(1, problem.mass_solves),
                   projected_steps=math.ceil(T/dt)), flush=True)
        return

    steps = math.ceil(T/(args.factor*critical))
    previous = None
    for level in range(args.levels):
        dt = T/steps
        problem.mass_solves = problem.mass_iterations = 0
        sync()
        t0 = perf_counter()
        u = march(problem, args.integrator, dt, steps, omega)
        sync()
        seconds = perf_counter() - t0
        err = problem.error(u, T)
        trial = dict(steps=steps, dt=dt, dt_over_critical=dt/critical, march_s=seconds,
                     seconds_per_step=seconds/steps, relative_rms=err,
                     mass_iterations_per_solve=problem.mass_iterations/max(1, problem.mass_solves))
        record['trials'].append(trial)
        print(trial, flush=True)
        if not math.isfinite(err) or err < args.stop or (previous is not None and err > previous/1.5):
            break
        previous = err
        steps *= 2
    folder = os.path.join(args.output, args.integrator, args.method)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f'{args.n}-{args.field}.json')
    with open(path, 'w') as fh:
        fh.write(json.dumps(record, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
