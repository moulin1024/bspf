"""Full-domain acoustic spectral limit of the uniform degree-nine pressure space."""
import json
import sys

import numpy as np

from poisson_moments import HERE, apply_packed, run

sys.path.insert(0, str(HERE.parent/'acoustics'))
from acoustic import Operator, highest, march_mode


class MomentOperator:
    invmass = Operator.invmass

    def __init__(self, n, terms, mass_term):
        self.shape = (n, n, n)
        self.terms = terms
        self.mass_term = mass_term

    def stiffness(self, u):
        return sum(apply_packed(u, term) for term in self.terms)

    def mass(self, u):
        return apply_packed(u, self.mass_term)


def measure(n, verify=False):
    def probe(terms, mass_term):
        op = MomentOperator(n, terms, mass_term)
        lam, residual, iterations, mode = highest(op, 7109 if verify else 923, corner_start=not verify)
        data = dict(n=n, lambda_max=lam, critical_dt=2/np.sqrt(lam),
                    relative_residual=residual, iterations=iterations)
        if n == 33 and not verify:
            checks = [march_mode(op, mode, lam, factor, steps=120) for factor in (.99, 1.01)]
            if checks[0]['peak_sampled_norm_ratio'] > 1.02 or checks[1]['final_norm_ratio'] < 1e10:
                raise RuntimeError(checks)
            data['time_march'] = checks
        return data

    data = run(n, acoustic_probe=probe)
    comparison = HERE.parent/'acoustics'/'results'/'Chebyshev'/f'{n}.json'
    cheb = json.loads(comparison.read_text())
    data.update(chebyshev_dt=cheb['critical_dt'], dt_ratio=data['critical_dt']/cheb['critical_dt'])
    folder = HERE/'results'/'uniform_acoustics'
    folder.mkdir(exist_ok=True, parents=True)
    suffix = '-check' if verify else ''
    if verify:
        original = json.loads((folder/f'{n}.json').read_text())
        difference = abs(data['critical_dt']/original['critical_dt']-1)
        data['independent_dt_relative_difference'] = difference
        if difference > 2e-6:
            raise RuntimeError((n, 'inconsistent eigenvalue estimates', difference))
    (folder/f'{n}{suffix}.json').write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    print(data, flush=True)


if __name__ == '__main__':
    measure(int(sys.argv[1]), '--verify' in sys.argv[2:])
