"""Rebuild the simultaneous intervals across the two timing windows."""
import numpy as np
import pandas as pd

from feedback_figure_style import (HOME, GREY, SETS, configure_matplotlib, draw_interval,
                                   legend, plt, write_all)


def plot():
    configure_matplotlib()
    data = pd.read_csv(HOME / 'window_series' / 'simultaneous.csv')
    if len(data) != 12 or data.duplicated(['budget', 'collection', 'window']).any():
        raise ValueError('Expected three deadlines, two sets and two windows')
    figure, axes = plt.subplots(1, 3, figsize=(7.08, 2.02), sharey=True)
    figure.subplots_adjust(left=.075, right=.986, bottom=.23, top=.75, wspace=.14)
    for axis, deadline, letter in zip(axes, (11, 22, 63), 'abc'):
        axis.set_title(f'({letter})  {deadline} µs', loc='left')
        axis.spines['left'].set_visible(False)
        axis.set_xlim(-2.45, 13)
        axis.set_xticks([0, 4, 8, 12])
        axis.set_ylim(-.48, 1.48)
        axis.set_yticks([1, 0], ['Set 1', 'Set 2'])
        axis.tick_params(axis='y', length=0, pad=4)
        axis.grid(axis='x')
        axis.axvline(0, color=GREY, lw=.78)
        axis.axhline(.5, color='#A4B3BE', lw=.6)
        for window, shift, style in zip(['early', 'late'], [.155, -.155], SETS):
            block = data.query('budget == @deadline and window == @window').sort_values('collection')
            np.testing.assert_array_equal(block.collection, [1, 2])
            draw_interval(axis, 2 - block.collection + shift, block.gain,
                          block.sim_lower, block.sim_upper, style, horizontal=True)
    legend(figure, zip(SETS, ['First window', 'Second window']), height=.988)
    figure.supxlabel('Failures avoided per 1,000 requests', fontsize=8.5, y=.023)
    write_all(figure, 'timing_windows', 'Ranked estimates in two acquisition windows')


if __name__ == '__main__':
    plot()
