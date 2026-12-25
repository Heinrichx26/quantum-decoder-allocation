"""Compare waiting limits without repeating the decoder runs."""
import numpy as np
import pandas as pd

from feedback_figure_style import (HOME, GREY, SETS, configure_matplotlib, draw_interval,
                                   frame, legend, plt, write_all)


def draw():
    configure_matplotlib()
    data = pd.read_csv(HOME / 'stall_simulation' / 'contrasts_series.csv').query('distance == 5')
    figure, axes = plt.subplots(1, 2, figsize=(7.08, 2.35))
    panels = [('self', '(a)  Current request only', (-1.1, 5.05), np.arange(-1, 6)),
              ('conditional', '(b)  Twelve thresholds', (-.05, .90), [0, .2, .4, .6, .8])]
    for axis, (reference, title, limits, ticks) in zip(axes, panels):
        frame(axis, title)
        axis.set_ylim(limits)
        axis.set_yticks(ticks)
        axis.axhline(0, color=GREY, lw=.8)
        times = [0, 1, 2, 4, 8, 16, 32, 64]
        axis.set_xticks(np.arange(len(times)), times)
        axis.set_xlim(-.45, 7.45)
        for group, style in enumerate(SETS, 1):
            part = data.query('reference == @reference and collection == @group').sort_values('grace')
            np.testing.assert_array_equal(part.grace, times)
            draw_interval(axis, np.arange(len(times)) + (group - 1.5) * .225,
                          part.gain, part.lower, part.upper, style)
    axes[0].set_ylabel('Failures avoided per 1,000')
    figure.subplots_adjust(bottom=.2, top=.775, left=.068, right=.994, wspace=.18)
    figure.supxlabel('Maximum extra wait (rounds)', fontsize=8.5, y=.02)
    legend(figure, zip(SETS, ['Set 1', 'Set 2']), height=.98)
    write_all(figure, 'bounded_wait', 'Comparison of waiting limits at target distance five')


if __name__ == '__main__':
    draw()
