"""Compare the same load range at three budgets using saved simultaneous bounds."""
import numpy as np
import pandas as pd

from feedback_figure_style import (HOME, GREY, SETS, configure_matplotlib, draw_interval,
                                   frame, legend, plt, write_all)


def main():
    configure_matplotlib()
    data = pd.read_csv(HOME / 'load_comparison' / 'thresholds.csv')
    figure, axes = plt.subplots(1, 3, figsize=(7.08, 2.32), sharey=True)
    for axis, budget, label in zip(axes, [11, 22, 63], 'abc'):
        frame(axis, f'({label})  {budget} µs budget')
        axis.set_ylim(-.6, 1.0)
        axis.set_yticks([-.5, 0, .5, 1])
        axis.axhline(0, color=GREY, lw=.85)
        axis.set_xlim(7.54, 14.46)
        axis.set_xticks(np.arange(8, 15))
        for group, style in enumerate(SETS, 1):
            block = data.query('collection == @group and budget == @budget').sort_values('period')
            np.testing.assert_array_equal(block.period, np.arange(8, 15))
            draw_interval(axis, block.period + (group - 1.5) * .28,
                          block.gain, block.lower, block.upper, style)
    axes[0].set_ylabel('Failures avoided per 1,000')
    axes[1].set_xlabel('Release period (µs)')
    figure.subplots_adjust(left=.078, right=.989, top=.766, bottom=.20, wspace=.12)
    legend(figure, zip(SETS, ['Set 1', 'Set 2']), height=.975)
    write_all(figure, 'load_comparison', 'Lookahead relative to the better fitted threshold policy')


if __name__ == '__main__':
    main()
