"""Compare ranked sums with the best timed control and a single auxiliary match."""
import numpy as np
import pandas as pd

from feedback_figure_style import (HOME, SETS, configure_matplotlib, draw_interval,
                                   forest, plt, write_all)


def plot_intervals():
    configure_matplotlib()
    data = pd.read_csv(HOME / 'weighted_series' / 'contrasts.csv')
    groups = data.query('metric == "failed" and length == 4 and collection < 3')
    figure, axes = plt.subplots(1, 2, figsize=(3.5, 1.99), width_ratios=[1.15, 1])
    comparisons = [('combined', '(a) Best control', (-1.6, 11.7), [0, 4, 8]),
                   ('marginal_effect', '(b) Single match', (-3.35, 3.98), [-2, 0, 2])]
    for index, (key, title, limits, ticks) in enumerate(comparisons):
        axis = axes[index]
        labels = ['11 µs', '22 µs', '63 µs'] * 2 if index == 0 else [''] * 6
        forest(axis, limits, ticks, labels, index == 0)
        axis.set_title(title, fontsize=8.5, loc='center', pad=5)
        for group, style in enumerate(SETS, 1):
            part = groups.query('comparison == @key and collection == @group').sort_values('budget')
            np.testing.assert_array_equal(part.budget, [11, 22, 63])
            draw_interval(axis, np.arange(3) + (group - 1) * 3, part.gain, part.lower, part.upper,
                          style, horizontal=True)
    figure.subplots_adjust(left=.244, bottom=.215, top=.86, right=.978, wspace=.17)
    figure.supxlabel('Failures avoided per 1,000 requests', fontsize=8.4, y=.014)
    write_all(figure, 'feedback_weighted', 'Paired benefits of ranking and averaging over pairings')


if __name__ == '__main__':
    plot_intervals()
