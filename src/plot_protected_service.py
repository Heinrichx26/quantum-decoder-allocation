"""Rebuild the paired resumption estimates and recorded message fractions."""
import numpy as np
import pandas as pd

from feedback_figure_style import (HOME, BLUE, GREY, SETS, configure_matplotlib, draw_interval,
                                   frame, legend, plt, write_all)


RECORDS = HOME / 'reservation_series'


def plot():
    configure_matplotlib()
    contrasts = pd.read_csv(RECORDS / 'contrasts.csv').query('reference == "one"')
    logs = pd.read_csv(RECORDS / 'receipts.csv').sort_values('budget')
    figure, axes = plt.subplots(1, 4, figsize=(7.12, 2.19), width_ratios=[1, 1, 1, 1.25])
    figure.subplots_adjust(left=.078, right=.99, bottom=.205, top=.755, wspace=.28)
    for index, (deadline, letter) in enumerate(zip([11, 22, 63], 'abc')):
        axis = axes[index]
        frame(axis, f'({letter})  {deadline} µs')
        axis.set_xlim(6.65, 15.35)
        axis.set_xticks([8, 11, 14])
        axis.set_ylim(0, 3.5)
        axis.set_yticks([0, 1, 2, 3])
        axis.tick_params(labelleft=index == 0, left=index == 0)
        if index:
            axis.spines['left'].set_visible(False)
        for group, style in enumerate(SETS, 1):
            block = contrasts.query('collection == @group and budget == @deadline').sort_values('period')
            np.testing.assert_array_equal(block.period, [8, 11, 14])
            draw_interval(axis, block.period + (group - 1.5) * .62,
                          block.gain, block.lower, block.upper, style)
    axes[0].set_ylabel('Failures avoided\nper 1,000 requests')
    axes[1].set_xlabel('Release period (µs)')
    legend(figure, zip(SETS, ['Set 1', 'Set 2']), center=.385, height=.983)
    axis = axes[3]
    frame(axis, '(d)  Revisions kept', 'Deadline (µs)')
    np.testing.assert_array_equal(logs.budget, [11, 22, 33, 46, 63, 80])
    retained = 100 * logs.kept / logs.updates
    np.testing.assert_allclose(100 - retained, logs.saving)
    axis.set_xlim(7, 84)
    axis.set_xticks([11, 33, 63, 80])
    axis.set_ylim(0, 4.05)
    axis.set_yticks(range(5), ['0', '1%', '2%', '3%', '4%'])
    axis.plot(logs.budget, retained, color=BLUE, marker='o', lw=1.35, ms=4.6, mec='white', mew=.5)
    axis.plot(logs.budget, 100 * logs.changes / logs.updates, color=GREY,
              lw=1.1, ls='--', zorder=1)
    axis.text(9, 3.52, 'From first change', color=BLUE, fontsize=8)
    axis.text(81, 1.28, 'Changes only', color=GREY, ha='right', fontsize=8)
    write_all(figure, 'protected_service', 'Resuming interrupted work and retaining timely revisions')


if __name__ == '__main__':
    plot()
