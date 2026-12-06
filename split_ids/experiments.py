
from copy import deepcopy
from pathlib import Path
from .runner import run_once


def jobs(base, suite):
    def case(name, mode, count, gamma=None, defence=False, k=50, delta=.5, clients=None):
        c = deepcopy(base)
        c['attack'].update(mode=mode, compromised_clients=count, gamma=base['attack']['gamma'] if gamma is None else gamma)
        c['defence'].update(enabled=defence, k=k, delta=delta)
        c['partition']['clients'] = base['partition']['clients'] if clients is None else clients
        return name, c
    if suite == 'no_attack':
        yield case('no_attack', 'none', 0)
    elif suite == 'main':
        yield case('no_attack', 'none', 0)
        for count in (2, 4, 6, 8):
            yield case(f'clp_c{count}', 'clp', count)
            yield case(f'clp_densout_c{count}', 'clp', count, defence=True)
    elif suite == 'ratio':
        for ratio in (.1, .2, .3):
            for mode in ('rlf', 'clp'):
                yield case(f'{mode}_g{ratio:.1f}_c4', mode, 4, ratio)
    elif suite == 'adaptive':
        yield case('static_c4', 'clp', 4)
        yield case('adaptive_c4', 'adaptive', 4)
        yield case('adaptive_densout_c4', 'adaptive', 4, defence=True)
    elif suite == 'hybrid':
        if base['partition']['mode'] != 'manifest':
            raise ValueError('Hybrid stress test requires the explicit extreme non-IID manifest.')
        yield case('hybrid_c4', 'hybrid', 4)
        yield case('hybrid_densout_c4', 'hybrid', 4, defence=True)
    elif suite == 'sensitivity':
        for k in (25, 50, 75):
            for delta in (.3, .5, .7):
                yield case(f'densout_k{k}_d{delta:.1f}', 'clp', 4, defence=True, k=k, delta=delta)
    elif suite == 'participants':
        for clients in (5, 10, 15, 20):
            yield case(f'no_attack_n{clients}', 'none', 0, clients=clients)
    else:
        raise ValueError(f'Unknown suite {suite!r}.')


def run_suite(cfg, suite, out):
    for name, c in jobs(cfg, suite):
        for seed in c['seeds']:
            destination = Path(out) / c['dataset'] / suite / name / f'seed_{seed}'
            run_once(c, seed, destination)
