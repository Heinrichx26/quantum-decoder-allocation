from argparse import ArgumentParser
import ctypes
from hashlib import sha256
import json
from pathlib import Path
import zlib

import numpy as np
import pandas as pd

from feedback_policy import HOME
from feedback_dispatch import rules


BASELINES = {1: 'prefix', 2: 'queue', 20: 'guard', 21: 'fixed', 22: 'conditional', 24: 'one', 25: 'plain'}
PROPOSED = {30: 'unconditioned', 31: 'fine', 32: 'coarse', 33: 'adaptive', 34: 'always',
            35: 'restricted', 36: 'expanded'}
BUDGETS = (11, 22, 63)
SOURCE = Path(__file__).parent
BINARY = SOURCE / 'vendor' / 'feedback_comparison.dll'
FIT = HOME / 'fit_series' / 'limits.json'


def policies(budget, workers):
    from feedback_policy import compile_policy
    fits = json.loads(FIT.read_text())
    tables = compile_policy(HOME / 'calibrate' / 'observations.npz', budget, 11, workers)[0].copy()
    tables[4] = tables[5]
    tables[5] = 0
    for gap in range(workers):
        tables[0, gap, :4, (gap + 2) * 11:] = 0
        tables[0, gap, 4:, (gap + 1) * 11:] = 0
    for index, key in enumerate(['fixed', 'conditional'], 1):
        limits = fits[f'{workers}:{budget}'][key]
        tables[index] = np.arange(budget + 1)[None, :] < np.array(limits)[:, None]
    if workers == 2:
        reference = rules(budget, fits)
        for key, index in [('guard', 0), ('fixed', 1), ('one', 4)]:
            assert np.array_equal(tables[index], reference[key])
    return tables


def inputs(collection, group, start, size):
    from feedback_other import other, location, prepare
    warm = 'sample_00/' + group.split('/', 1)[1]
    sample = np.arange(start, start + size)
    with np.load(location(warm)) as first, np.load((location if collection == 1 else other)(group)) as data:
        shape, arrays, owners = prepare(first if collection == 2 else data)
        raw = np.ascontiguousarray(np.vstack([first['detection_events'][:64], data['detection_events'][sample]]))
        truth = data['truth'][sample]
    return shape, arrays, owners, raw, truth, sample


def install():
    import feedback_run as native
    driver = ctypes.CDLL(str(BINARY)).comparison
    driver.argtypes = native.DISPATCH.argtypes
    native.DISPATCH = driver
    native.METHODS.update(PROPOSED)
    return native


def evaluate(batch, native, budget, workers, tables, methods, random):
    first = random.permutation(list(methods))
    order = np.r_[first, first[::-1]]
    traces = native.replay(batch, order, budget, 11, workers, tables)
    for subset in (BASELINES, PROPOSED):
        union = np.full((len(batch[4]), 5), -1.)
        for mode, trace in zip(order, traces):
            if mode not in subset:
                continue
            bits = trace[:, 12:15]
            assert np.all((bits[:, 1:] < 0) | (bits[:, :-1] >= 0))
            columns = (0, 2) if mode == 31 else (0, 1, 2)
            for source, dest in enumerate(columns):
                selected = bits[:, source] >= 0
                if mode >= 35 and dest == 2:
                    for code, slot in [(8,3),(9,4)]:
                        mask = trace[:, 4] == code
                        assert (selected[mask]).all()
                        assert ((union[mask, slot] < 0) | (union[mask, slot] == bits[mask, source])).all()
                        union[mask, slot] = bits[mask, source]
                    selected &= trace[:, 4] < 8
                assert ((union[selected, dest] < 0) | (union[selected, dest] == bits[selected, source])).all()
                union[selected, dest] = bits[selected, source]
    for position, (mode, trace) in enumerate(zip(order, traces)):
        summary = native.summary(trace, batch[4], budget)
        state = trace[:, 4]
        if mode >= 30:
            summary.update(resolved=np.isin(state, [1, 3]).sum(), fixed=0)
        assert summary['failed'] == summary['wrong'] + summary['miss']
        yield dict(method=methods[mode], repeat=position // len(first), position=position,
                   correction=(state>=8).sum(), extended=(state==9).sum(), capped=(state==10).sum(),
                   limits=(state == 7).sum(), service99=np.quantile(trace[:, 1]-trace[:, 0], .99),
                   visits=np.maximum(trace[:, 8], 0).sum(), **summary)


def collect(phase):
    from feedback_other import groups
    from series_data import cases
    native = install()
    methods = {**BASELINES, **PROPOSED}
    workers = [2]
    if phase in ('smoke', 'pilot'):
        jobs = [(1, name) for name in cases('smoke' if phase == 'smoke' else 'pilot')]
        start, size = (3500, 1200) if phase == 'smoke' else (30000, 5000)
    else:
        jobs = [(1, name) for name in cases('series')] + [(2, name) for name in groups('series')]
        start, size = 15000, 5000
    directory = HOME / ('walk_' + phase)
    directory.mkdir(parents=True, exist_ok=True)
    tables = {(count, point): policies(point, count) for count in workers for point in BUDGETS}
    np.random.default_rng(158321).shuffle(jobs)
    paths = [Path(__file__), SOURCE / 'feedback_walk.h', SOURCE / 'feedback_refinement.h',
             SOURCE / 'feedback_comparison.cpp', SOURCE / 'feedback.cpp', SOURCE / 'feedback_run.py',
             SOURCE / 'feedback_policy.py', SOURCE / 'path_table.h', BINARY, FIT, HOME / 'calibrate' / 'observations.npz']
    protocol = dict(jobs=jobs, start=start, size=size, methods=methods, budgets=BUDGETS,
                    workers=workers, period=11, hashes={item.name:sha256(item.read_bytes()).hexdigest() for item in paths})
    (directory/'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf8')
    rows = []
    for index, (collection, group) in enumerate(jobs, 1):
        batch = inputs(collection, group, start, size)
        random = np.random.default_rng(26711 + collection + zlib.crc32(group.encode()))
        for which in random.permutation(len(tables)):
            count, budget = list(tables)[which]
            for result in evaluate(batch, native, budget, count, tables[count, budget], methods, random):
                rows.append(dict(collection=collection, group=group, budget=budget, workers=count, **result))
        if index % 5 == 0 or index == len(jobs):
            pd.DataFrame(rows).to_csv(directory/'outcomes.csv', index=False)
            print('Collected', index, 'of', len(jobs), flush=True)
    result = pd.DataFrame(rows)
    print(result.groupby(['collection','workers','budget','method']).failed.sum().unstack().to_string())


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'pilot', 'series'])
    options = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Enable assertions for measurement')
    collect(options.phase)
