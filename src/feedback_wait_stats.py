"""Pair acquisition blocks and share a single simulated memory law across policies."""
from argparse import ArgumentParser

import numpy as np
import pandas as pd

from feedback_stats import weights
from feedback_stall_simulation import DISTANCES, MAX_WAIT, RESULTS


def analyze(phase):
    smoke = phase == 'smoke'
    trials = 300 if smoke else 20000
    records = pd.read_csv(RESULTS / f'branches_{phase}.csv')
    with np.load(RESULTS / f'outcomes_{phase}.npz') as data:
        counts = data['counts']
    assert counts.shape == (len(records), MAX_WAIT + 1, 2)
    assert np.array_equal(counts[:, :, 1].sum(axis=1), records.wrong)
    assert np.array_equal(counts.sum(axis=(1, 2)) + records.erasures, records.requests)
    assert np.array_equal(counts[:, 0].sum(axis=1) + records.misses, records.requests)
    assert not records.duplicated(['collection', 'acquisition', 'basis', 'repeat', 'grace', 'method']).any()
    base = (records.wrong + records.erasures).to_numpy()
    slope = counts[:, :, 0] - counts[:, :, 1]
    target = pd.read_csv(RESULTS / 'target_series.csv')
    rng = np.random.default_rng(930016)
    rows, deviations = [], []
    total = []
    for distance in DISTANCES:
        circuit = target.query('distance == @distance').sort_values('wait')
        np.testing.assert_array_equal(circuit.wait, np.arange(MAX_WAIT + 1))
        risk = circuit.risk.to_numpy()
        shots = circuit.shots.to_numpy()
        simulated = rng.binomial(shots, risk, size=(trials, len(risk))) / shots
        expected = base + slope @ risk
        for collection, group in records.groupby('collection'):
            units = sorted(group.acquisition.unique())
            design = weights(len(units), length=1 if smoke else 4, trials=trials, seed=751120 + collection)
            for grace, setting in group.groupby('grace'):
                profiles = {}
                for method, policy in setting.groupby('method'):
                    assert (policy.groupby('acquisition').size() == 4).all()
                    indices = policy.sort_values('acquisition').index.to_numpy().reshape(len(units), 4)
                    assert policy.requests.nunique() == 1
                    profiles[method] = (base[indices].sum(axis=1), slope[indices].sum(axis=1))
                    total.append(dict(distance=distance, collection=collection, grace=grace, method=method,
                                      requests=policy.requests.sum(), wrong=policy.wrong.sum(),
                                      erasures=policy.erasures.sum(), delay_ms=policy.delay_ticks.sum()/10000,
                                      expected=expected[indices].sum()))
                scale = 1000. / (len(units) * 4 * setting.requests.iloc[0])
                intercept, coeff = profiles['one']
                for method, (reference, other) in profiles.items():
                    if method == 'one':
                        continue
                    fixed = (reference - intercept) * scale
                    linear = (other - coeff) * scale
                    effect = linear.sum(axis=0)
                    point = fixed.sum() + effect @ risk
                    # Smallest gain over a common memory risk in [0, 0.04]
                    # at each wait, without assuming monotonicity in duration.
                    adverse = np.maximum(-effect, 0).sum()
                    worst = fixed.sum() - .04 * adverse
                    # Omit every contiguous four-acquisition block, including wraparound.
                    length = 1 if smoke else 4
                    blocks = (np.arange(len(units))[:, None] + np.arange(length)) % len(units)
                    remaining = fixed.sum() - fixed[blocks].sum(axis=1)
                    signed = effect - linear[blocks].sum(axis=1)
                    stress = remaining + .04 * np.minimum(signed, 0).sum(axis=1)
                    stress *= len(units) / (len(units) - length)
                    low = fixed.sum() + effect @ np.where(effect >= 0, circuit.lower, circuit.upper)
                    high = fixed.sum() + effect @ np.where(effect >= 0, circuit.upper, circuit.lower)
                    assert low <= point + 1e-10 and high >= point - 1e-10
                    # Shared binomial draws preserve cancellation of target errors.
                    sample = design @ fixed + np.einsum('ij,ij->i', design @ linear, simulated)
                    variance = sample.std(ddof=1)
                    deviations.append((sample - point) / variance if variance > 1e-12 else np.zeros(trials))
                    rows.append(dict(collection=collection, grace=grace, distance=distance, reference=method,
                                     gain=point, zero_noise=fixed.sum(), memory_lower=low, memory_upper=high,
                                     adverse_slope=adverse, worst_at_four_percent=worst,
                                     omission_min=stress.min(), se=variance))
    critical = np.quantile(np.max(np.abs(deviations), axis=0), .95)
    comparisons = pd.DataFrame(rows)
    assert len(comparisons) == 2 * 8 * 3 * 7
    comparisons['critical'] = critical
    comparisons['lower'] = comparisons.gain - critical * comparisons.se
    comparisons['upper'] = comparisons.gain + critical * comparisons.se
    comparisons.to_csv(RESULTS / f'contrasts_{phase}.csv', index=False)
    pd.DataFrame(total).to_csv(RESULTS / f'totals_{phase}.csv', index=False)
    print('Critical value', critical)
    print(comparisons.query('distance == 5 and reference == "self"')[
        ['collection', 'grace', 'gain', 'lower', 'upper', 'memory_lower', 'memory_upper']
    ].round(5).to_string(index=False))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'series'])
    analyze(parser.parse_args().phase)
