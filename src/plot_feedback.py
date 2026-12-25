"""Plot measured deadline, capacity and worker-assignment contrasts."""
import numpy as np
import pandas as pd

from feedback_figure_style import (HOME, BLUE, ORANGE, GREEN, GREY, SETS, configure_matplotlib,
                                   draw_interval, forest, frame, legend, plt, write_all)
from plot_tdsc_figures import plot_certificate


def crossover():
    data = pd.read_csv(HOME / 'attribution' / 'series.csv').groupby('deadline').sum()
    bounds = pd.read_csv(HOME / 'crossings.csv').query('length == 4').set_index('quantile')
    low, crossing, high = bounds.loc[[.025, .5, .975], 'first']
    np.testing.assert_array_equal(data.direct - data.timing, data.gain)
    if data.index[data.gain > 0].min() != crossing:
        raise ValueError('Crossover does not match observed sign change')
    figure, (left, right) = plt.subplots(1, 2, figsize=(7.08, 2.22))
    frame(left, '(a)  Contributions to the gain', 'Receiver deadline (µs)', 'Failures')
    frame(right, '(b)  Net gain over the matching prefix', 'Receiver deadline (µs)',
          'Failures avoided')
    for axis in [left, right]:
        axis.set_xlim(30, 80)
        axis.set_xticks([30, 40, 50, 60, 70, 80])
    left.set_ylim(0, 6650)
    left.set_yticks([0, 2000, 4000, 6000], ['0', '2,000', '4,000', '6,000'])
    left.plot(data.index, data.direct, color=BLUE, lw=1.5)
    left.plot(data.index, data.timing, color=ORANGE, lw=1.48, ls=(0, (4, 1.7)))
    left.text(56, 4660, 'Direct gain', color=BLUE)
    left.text(50, 1170, 'Timing residual', color=ORANGE)
    right.set_ylim(-5550, 5500)
    right.set_yticks([-4000, -2000, 0, 2000, 4000], ['−4,000', '−2,000', '0', '2,000', '4,000'])
    right.axvspan(low, high, color='#DFE8ED', lw=0, zorder=0)
    right.axvline(crossing, color=GREY, lw=.86, ls=(0, (2, 2)))
    right.axhline(0, color=GREY, lw=.85)
    right.plot(data.index, data.gain, color=BLUE, lw=1.55)
    for point, location in [(33, (44, -3490)), (63, (56, 1270))]:
        value = data.loc[point, 'gain']
        right.plot(point, value, marker='o', ms=5.1, color=BLUE, mec='white', mew=.55)
        label = f'{point} µs   {value:+,}'.replace('-', '−')
        right.annotate(label, xy=(point, value), xytext=location, color=BLUE,
                       arrowprops={'arrowstyle': '-', 'color': BLUE, 'lw': .72, 'shrinkB': 3})
    right.annotate(f'{crossing:.1f} µs', xy=(crossing, data.loc[crossing, 'gain']), xytext=(43, -1250), color=GREY,
                   arrowprops={'arrowstyle': '-', 'color': GREY, 'lw': .65})
    figure.subplots_adjust(left=.092, right=.982, bottom=.205, top=.865, wspace=.33)
    write_all(figure, 'deadline_policy', 'When direct corrections offset the timing residual')


def effects():
    paths = [HOME / folder for folder in ['series', 'load']]
    rows = pd.concat([pd.read_csv(path / 'intervals.csv') for path in paths])
    totals = pd.concat([pd.read_csv(path / 'totals.csv') for path in paths])
    if totals.shots.nunique() != 1:
        raise ValueError('Use per-contrast denominators for samples of different sizes')
    scale = 1000 / totals.shots.iloc[0]
    figure, axes = plt.subplots(1, 3, figsize=(7.1, 2.41), width_ratios=[4, 6, 4])
    styles = [('queue', 'Queue', SETS[0]), ('prefix', 'Matching prefix', SETS[1]),
              ('self', 'Current request only', (GREEN, '^'))]
    scales = [(1, '(a)  One worker', (-37, 188), [0, 50, 100, 150]),
              (2, '(b)  Two workers', (-5, 53), [0, 10, 20, 30, 40, 50]),
              (4, '(c)  Four workers', (-2.7, 5.05), [-2, 0, 2, 4])]
    for axis, (workers, title, extent, ticks) in zip(axes, scales):
        frame(axis, title)
        axis.set_ylim(extent)
        axis.set_yticks(ticks)
        axis.axhline(0, lw=.78, color=GREY)
        deadlines = [11, 22, 33, 46, 63, 80] if workers == 2 else [11, 22, 33, 63]
        axis.set_xlim(-.5, len(deadlines) - .5)
        axis.set_xticks(np.arange(len(deadlines)), deadlines)
        for index, (baseline, _, style) in enumerate(styles):
            block = rows.query('workers == @workers and baseline == @baseline').sort_values('budget')
            np.testing.assert_array_equal(block.budget, deadlines)
            position = np.arange(len(block)) + .235 * (index - 1)
            draw_interval(axis, position, block.gain * scale, block.low * scale, block.high * scale, style)
    axes[0].set_ylabel('Failures avoided per 1,000')
    axes[1].set_xlabel('Decoder budget (µs)')
    figure.subplots_adjust(left=.078, right=.992, bottom=.185, top=.77, wspace=.225)
    legend(figure, [(style, label) for _, label, style in styles], height=.98)
    write_all(figure, 'feedback_effects', 'Eight-request lookahead at three worker counts')


def assignment():
    timed = pd.read_csv(HOME / 'assignment_series' / 'comparisons.csv')
    profiles = pd.read_csv(HOME / 'dispatch_gain.csv')
    figure, (left, right) = plt.subplots(1, 2, figsize=(7.1, 2.4))
    panels = [(left, '(a)  Shared queue vs. cyclic assignment', (-.75, 19), [0, 4, 8, 12, 16]),
              (right, '(b)  Observed vs. fixed release gap', (-1.3, 3.85), [-1, 0, 1, 2, 3])]
    for axis, title, extent, ticks in panels:
        forest(axis, extent, ticks, ['11 µs', '22 µs', '63 µs'] * 2, axis is left)
        axis.set_title(title, loc='left', pad=20)
    comparisons = [(left, timed, 'cyclic_fixed', 'shared_fixed', 0, 'Two thresholds'),
                   (left, timed, 'cyclic_guard', 'shared_blind', 1, 'Fixed-gap lookahead'),
                   (right, timed, 'shared_blind', 'shared_guard', 0, 'Timed replay'),
                   (right, profiles, 'blind', 'guard', 1, 'Fixed profiles')]
    for axis, rows, base, policy, index, name in comparisons:
        block = rows.query('baseline == @base and policy == @policy').sort_values(['collection', 'budget'])
        np.testing.assert_array_equal(block.budget, [11, 22, 63] * 2)
        np.testing.assert_array_equal(block.collection, [1] * 3 + [2] * 3)
        scale = 1000 / block.shots
        draw_interval(axis, np.arange(6) + (index - .5) * .40, block.net * scale,
                      block.low * scale, block.high * scale, SETS[index], horizontal=True, label=name)
    for axis in [left, right]:
        axis.legend(loc='lower left', bbox_to_anchor=(0, 1.037), ncol=2, borderaxespad=0)
    figure.supxlabel('Failures avoided per 1,000 requests', fontsize=8.5, y=.018)
    figure.subplots_adjust(left=.128, right=.992, top=.795, bottom=.185, wspace=.195)
    write_all(figure, 'worker_assignment', 'Queue sharing and release information with two workers')


if __name__ == '__main__':
    configure_matplotlib()
    crossover()
    plot_certificate()
    effects()
    assignment()
