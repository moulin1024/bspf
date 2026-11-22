"""Order-six FC-Gram solve and physical pressure audit on a matched grid."""
import json
import os
import sys

from pilot import HERE, Field, audit
from sweep_fc import basis, solve


class FC6Axis:
    def __init__(self, n):
        self.n = n

    def evaluate(self, z, order):
        assert order == 0
        return [basis(self.n, z, d=6)]


def run(n, field):
    os.environ['PRESSURE_MMS'] = field
    u, info = solve(n, d=6)
    exact = Field(name=field + '_mms')
    checks = [audit(u, FC6Axis(n), exact, k) for k in (18, 24)]
    shift = checks[-1][1] / checks[-1][0]
    errors = [float(((s[3] - 2*shift*s[4] + shift**2*s[0])/s[5])**0.5) for s in checks]
    result = dict(n=n, field=field, d=6, c=25, relative_l2=errors[-1],
                  audit_errors=errors, mean_removed=shift, **info)
    folder = HERE / 'results' / 'fc6'
    folder.mkdir(exist_ok=True)
    (folder / f'{n}-{field}.json').write_text(json.dumps(result, allow_nan=False) + '\n')
    print(n, field, errors, flush=True)


if __name__ == '__main__':
    run(int(sys.argv[1]), sys.argv[2])
