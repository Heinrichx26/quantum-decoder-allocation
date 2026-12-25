"""Plot the saved release-offset profiles and paired timing contrasts."""
import numpy as np
import pandas as pd

from feedback_figure_style import (HOME, GREY, SETS, configure_matplotlib, draw_interval,
                                   frame, plt, write_all)


def draw():
    configure_matplotlib()
    profiles = pd.read_csv(HOME / 'release_series' / 'contrasts.csv')
    points = profiles.query('budget == 11 and baseline == "one" and revised == "phase" and offset != "minimum"')
    timed = pd.read_csv(HOME / 'paired_series' / 'contrasts.csv').query('control == "one"')
    figure, axes = plt.subplots(1, 3, figsize=(7.08, 2.03), width_ratios=[1, 1, 1.33])
    frame(axes[2], '(c)  Timed replay', 'Release pattern')
    axes[2].set_xticks([0, 1, 2], ['Together', 'Uniform', 'Difference'])
    axes[2].set_xlim(-.48, 2.58)
    axes[2].set_ylim(-1.25, 2.94)
    axes[2].set_yticks([-1, 0, 1, 2])
    for group, (color, marker) in enumerate(SETS, 1):
        axis = axes[group - 1]
        frame(axis, '(a)  Set 1' if group == 1 else '(b)  Set 2', 'Release offset (µs)')
        rows = points.loc[points.collection == group]
        offsets = rows.offset.to_numpy(dtype=int)
        np.testing.assert_array_equal(offsets, np.arange(12))
        scale = 1000 / rows.shots.to_numpy()
        axis.fill_between(offsets, rows.low.to_numpy() * scale, rows.high.to_numpy() * scale,
                          color=color, alpha=.18, linewidth=0)
        axis.plot(offsets, rows.saved.to_numpy() * scale, color=color, lw=1.3, marker=marker,
                  ms=3.9, mew=.65, mfc=color if group == 1 else 'white')
        axis.set_xticks([0, 3, 6, 9, 11])
        axis.set_xlim(-.42, 11.45)
        axis.set_ylim(-.10, 1.40)
        axis.set_yticks([0, .4, .8, 1.2])
        block = timed.loc[timed.collection == group].set_index('offset').loc[['0', '11', 'difference']]
        scale = 1000 / block.shots
        draw_interval(axes[2], np.arange(3) + (group - 1.5) * .24, block.saved * scale,
                      block.low * scale, block.high * scale, (color, marker))
    axes[0].set_ylabel('Failures avoided per 1,000')
    for axis in axes:
        axis.axhline(0, color=GREY, lw=.76, zorder=1)
    figure.subplots_adjust(left=.075, right=.986, bottom=.231, top=.855, wspace=.265)
    write_all(figure, 'release_timing', 'Scheduling revisions for two periodic sources')


if __name__ == '__main__':
    draw()
