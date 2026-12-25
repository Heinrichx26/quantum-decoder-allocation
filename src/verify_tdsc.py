from pathlib import Path

import numpy as np
import pandas as pd


RESULTS = Path(__file__).resolve().parents[1] / "results"
CAPACITY = RESULTS / "capacity" / "series"


def receiver_steps():
    curves = {}
    with np.load(CAPACITY / "steps.npz", allow_pickle=False) as archive:
        for method in ("prefix", "region", "last"):
            updates = np.vstack([archive[f"2_{method}_{sample}"] for sample in range(5, 21)])
            changes = pd.DataFrame(updates, columns=["deadline", "miss", "wrong"])
            curves[method] = changes.groupby("deadline").sum().cumsum()
    curve = pd.concat(curves, axis=1).sort_index()
    curve = curve.reindex(curve.index.union([46., 63., 80.])).ffill()
    assert curve.index.min() == 46 and curve.index.max() == 80
    assert curve.notna().all().all()
    return curve.astype(int)


def check_capacity():
    totals = pd.read_csv(CAPACITY / "totals.csv").query("workers == 2 and deadline == 63").set_index("method")
    assert (totals.shots == 3_200_000).all()
    assert (totals.wrong + totals.miss == totals.failed).all()
    selected = totals.loc["region"]
    assert selected[["deferred", "skipped", "certified", "resolved", "capped"]].sum() == selected.shots
    assert totals.loc[["region", "prefix", "disagreement", "last", "always"], "failed"].tolist() == [108831, 112466, 109860, 152016, 342831]
    curve = receiver_steps()
    for method in ("prefix", "region", "last"):
        assert np.array_equal(curve[method].loc[63], totals.loc[method, ["miss", "wrong"]])
    difference = curve.prefix - curve.region
    gain = difference.wrong + difference.miss
    assert (difference.loc[63, "wrong"], difference.loc[63, "miss"]) == (3313, 322)
    assert (gain.min(), (difference.wrong + difference.miss / 2).min()) == (2177, 2223)
    assert (curve["last"].sum(axis=1) - curve.region.sum(axis=1)).min() == 22511
    print(f"63 us: {gain.loc[63]:,} fewer failures; 46-80 us: {gain.min():,} to {gain.max():,}")


def check_blocks():
    samples = pd.read_csv(CAPACITY / "paired_by_experiment.csv")
    selected = samples.query("workers == 2 and reference == 'prefix'").sort_values("experiment")
    values = selected.failed.to_numpy()
    assert np.array_equal(selected.experiment, np.arange(5, 21)) and np.all(values > 0)
    retained = values.sum() - np.convolve(values, np.ones(4), mode="valid")
    starts = np.random.default_rng(83405).integers(16, size=(20000, 4))
    draws = values[(starts[:, :, None] + np.arange(4)) % 16].sum(axis=(1, 2))
    bounds = np.quantile(draws, [.025 / 6, .025, .975])
    assert values.sum() == 3635 and retained.min() == 2504
    assert np.allclose(bounds, [2853, 3048, 4170])
    print(f"Four-sample omission: {retained.min():,.0f}; adjusted quantile: {bounds[0]:,.0f}")


def check_other_tables():
    counts = pd.read_csv(RESULTS / "regions/series/checks.csv").groupby("case").sum(numeric_only=True)
    assert counts.loc[["disconnected", "agree", "differ"], "shots"].tolist() == [1362871, 175088, 62041]
    assert counts.loc["disconnected", "flip"] == 0
    assert (counts.exact.sum(), counts.capped.sum()) == (235187, 1942)
    assert (counts.rescue - counts.spoil).loc[["agree", "differ"]].tolist() == [994, 2995]
    external = pd.read_csv(RESULTS / "external/series/totals.csv").set_index("method")
    assert external.loc[["region", "prefix", "pm_plain", "pm_progressive", "pm_correlated"], "failed"].tolist() == [105519, 109209, 163183, 126138, 787887]
    held = pd.read_csv(RESULTS / "tickets/held/totals.csv").query("deadline == 63")
    prefix = held.query("method == 'prefix'").sort_values("distance")
    region = held.query("method == 'region'").sort_values("distance")
    assert region.workers.tolist() == [2, 4, 8] and region.shots.sum() == 1680000
    assert (prefix.failed.to_numpy() - region.failed.to_numpy()).tolist() == [2992, 408, 1]
    audit = pd.read_csv(RESULTS / "audit/held/comparisons.csv")
    records = audit.query("method == 'bounded17' and regime == 'published predictions'").set_index("reference")
    assert (records.failed == 304396).all() and (records.unique == 2380000).all()
    assert records.loc[["libra", "harmony"], "baseline"].tolist() == [307352, 314014]
    print("Offline checks, separate executable, cross-distance counts and published predictions agree.")


def check_feedback():
    directory = RESULTS / 'feedback'
    hardware = pd.read_csv(directory / 'load_comparison/clocks.csv').query('cutoff == 11')
    assert hardware.trials.sum() == 8000
    assert hardware.controller_late.tolist() == [0, 0, 0, 0, 0, 30, 71, 196]
    assert (hardware.controller_late == hardware.decode_late + hardware.extra).all()
    assert hardware.extra.iloc[-1] == 178
    nine = hardware.loc[hardware['rounds'] == 9, ['trials', 'decode_late', 'controller_late']]
    np.testing.assert_array_equal(nine.to_numpy(), [[1000, 18, 196]])
    keys = [f'initial{x}_flip{y}' for x in (0, 1) for y in (0, 1)]
    assert hardware[keys].sum(axis=1).eq(hardware.trials).all()
    assert hardware.iloc[-1][keys].tolist() == [393, 62, 462, 83]
    assert hardware.iloc[-1][[name + '_changed' for name in keys]].tolist() == [40, 40, 307, 51]
    timed = pd.read_csv(directory / 'communication_series/minimum_gain.csv').query('collection < 3')
    assert (timed.control_failed - timed.ranked_failed).tolist() == [545, 3298]
    assert (timed.wrong_saved + timed.misses_saved).tolist() == [545, 3298]
    experiment = directory / 'stall_simulation'
    target = pd.read_csv(experiment / 'target_series.csv')
    assert len(target) == 195 and target.seed.nunique() == 195 and target.shots.sum() == 9750000
    assert target.shots.eq(50000).all() and target.upper.max() < .04
    branches = pd.read_csv(experiment / 'branches_series.csv')
    with np.load(experiment / 'outcomes_series.npz', allow_pickle=False) as archive:
        counts = archive['counts']
    assert counts.shape == (12800, 65, 2)
    assert np.array_equal(branches.requests, counts.sum(axis=(1, 2)) + branches.erasures)
    assert np.array_equal(branches.wrong, counts[:, :, 1].sum(axis=1))
    contrasts = pd.read_csv(experiment / 'contrasts_series.csv')
    assert len(contrasts) == 336
    for distance, model in target.groupby('distance'):
        p = model.sort_values('wait').risk.to_numpy()
        # Accumulate the joint outcome probabilities directly by issued command.
        branches['expected'] = branches.erasures + counts[:, :, 0] @ p + counts[:, :, 1] @ (1 - p)
        grouped = branches.groupby(['collection', 'grace', 'method'])
        loss = (1000 * grouped.expected.sum() / grouped.requests.sum()).unstack()
        for row in contrasts[contrasts.distance == distance].itertuples():
            setting = loss.loc[(row.collection, row.grace)]
            assert abs(setting[row.reference] - setting['one'] - row.gain) < 1.e-9
    reference = contrasts.query('reference == "conditional"')
    assert len(reference) == 48 and reference.lower.min() > 0
    assert round(reference.gain.min(), 2) == .17 and round(reference.gain.max(), 2) == .64
    assert reference.worst_at_four_percent.min() > .156
    np.testing.assert_allclose(reference.groupby('collection').omission_min.min(), [.466, .118], atol=.0005)
    assert (contrasts.lower > 0).sum() == 303
    assert (contrasts.upper < 0).sum() == 0
    print('Hardware, delivery allowance, 195 target circuits and 336 paired contrasts agree.')


def check_plotted_contrasts():
    folder = RESULTS / 'feedback'
    records = pd.read_csv(folder / 'attribution' / 'series.csv')
    changes = records.groupby('deadline').sum(numeric_only=True)
    wrong = changes.prefix_wrong - changes.region_wrong
    missing = changes.prefix_miss - changes.region_miss
    np.testing.assert_array_equal(changes.gain, wrong + missing)
    np.testing.assert_array_equal(changes.gain, changes.direct - changes.timing)
    assert (changes.loc[[33, 63], 'shots'] == 3_200_000).all()
    assert (wrong.loc[33], missing.loc[33]) == (1164, -3574)
    assert (changes.gain.loc[33], changes.gain.loc[63]) == (-2410, 3635)
    np.testing.assert_array_equal(changes.loc[[37.4, 37.5], 'gain'], [-53, 42])
    for series in ('load', 'series'):
        estimates = pd.read_csv(folder / series / 'intervals.csv')
        totals = pd.read_csv(folder / series / 'totals.csv').set_index(['workers', 'budget', 'method'])
        for row in estimates.query('baseline in ("queue", "prefix", "self")').itertuples():
            control = totals.loc[row.workers, row.budget, row.baseline]
            policy = totals.loc[row.workers, row.budget, row.policy]
            assert control.shots == policy.shots == 640000
            assert control.failed - policy.failed == row.gain
    records = pd.read_csv(folder / 'weighted_series' / 'aggregate.csv')
    totals = records.query('collection < 3 and distance == 5').set_index(
        ['collection', 'budget', 'method'], verify_integrity=True).sort_index()
    pairs = pd.read_csv(folder / 'weighted_series' / 'contrasts.csv').query(
        'length == 4 and collection < 3 and metric == "failed" and comparison in ("combined", "marginal_effect")')
    assert len(pairs) == 12
    for row in pairs.itertuples():
        expected = 'soft' if row.comparison == 'marginal_effect' else 'weighted'
        assert row.method == expected
        control = totals.loc[row.collection, row.budget, row.best]
        policy = totals.loc[row.collection, row.budget, expected]
        assert control.failed == row.baseline and policy.failed == row.proposed
        assert control.shots == policy.shots == row.requests
        assert np.isclose((control.failed - policy.failed) * 1000 / row.requests, row.gain)
    print('Deadline effects at 33 and 63 us: -2,410 and +3,635 failures avoided.')


def check_scheduling_and_delivery():
    directory = RESULTS / 'feedback' / 'reservation_series'
    settings = ['collection', 'period', 'budget']
    gains = pd.read_csv(directory / 'contrasts.csv').query('reference == "one"')
    gains = gains.set_index(settings, verify_integrity=True).sort_index()
    assert len(gains) == 18 and gains.lower.min() > 0
    paired = pd.concat([pd.read_csv(directory / name) for name in ('paired.csv', 'resume.csv')])
    totals = paired.groupby(settings + ['method'])[['failures', 'requests', 'missing']].sum().unstack()
    np.testing.assert_array_equal(totals.requests.one, totals.requests.resume)
    np.testing.assert_array_equal(totals.missing.plain, totals.missing.resume)
    saved = totals.failures.one - totals.failures.resume
    assert saved.equals(gains.saved)
    rates = 1000 * saved / totals.requests.resume
    np.testing.assert_allclose(rates, gains.gain)
    assert (round(rates.min(), 2), round(rates.max(), 2)) == (.16, 2.56)
    sent = pd.read_csv(directory / 'send.csv')
    traffic = sent.groupby(['budget', 'mode'])[['requests', 'revisions']].sum()
    archived = pd.read_csv(directory / 'send_totals.csv', index_col=['budget', 'mode'])
    pd.testing.assert_frame_equal(traffic, archived[traffic.columns].sort_index())
    assert traffic.requests.eq(1_920_000).all()
    messages = traffic.sum(axis=1).unstack()
    assert messages.index.tolist() == [11, 22, 63]
    assert messages['all'].eq(5_760_000).all() and messages.retain.eq(2_074_368).all()
    savings = 100 * (1 - messages.retain / messages['all'])
    assert savings.round(2).eq(63.99).all()
    print(f'{len(rates)} schedules: {rates.min():.2f} to {rates.max():.2f} fewer failures per 1,000.')
    print(f'Messages including first responses: {savings.iloc[0]:.2f}% reduction.')


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python with assertions enabled.")
    check_capacity()
    check_blocks()
    check_other_tables()
    check_feedback()
    check_plotted_contrasts()
    check_scheduling_and_delivery()
