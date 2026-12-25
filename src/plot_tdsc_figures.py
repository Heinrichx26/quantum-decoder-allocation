"""Plot the shares of shots and net corrections from the offline checks."""
import numpy as np
import pandas as pd

from feedback_figure_style import (RESULTS, FIGURES, BLUE, GREY, clean_axis,
                                   configure_matplotlib, plt, write_all)


def plot_certificate():
    rows = pd.read_csv(RESULTS / 'regions' / 'series' / 'checks.csv')
    groups = rows.groupby('case')[['shots', 'net']].sum().loc[['disconnected', 'agree', 'differ']]
    fractions = 100 * groups / groups.sum()
    np.testing.assert_array_equal(groups.sum(), [1600000, 3989])
    figure, axis = plt.subplots(figsize=(3.48, 2.06))
    position = np.arange(3)
    for key, label, offset, color in [('shots', 'Shots', -.175, '#ACBDCA'),
                                      ('net', 'Net corrections', .175, BLUE)]:
        values = fractions[key].to_numpy()
        axis.barh(position + offset, values, height=.29, color=color, label=label)
        for row, value in enumerate(values):
            text = f'{value:.2f}%' if value else '0%'
            inside = value > 80
            axis.text(value + (-2.4 if inside else 2.0), row + offset, text,
                      fontsize=8.1, va='center', ha='right' if inside else 'left',
                      color=BLUE if key == 'net' else '#1D3344')
    axis.set_yticks(position, ['Disconnected', 'Connected,\nagree', 'Connected,\ndiffer'])
    axis.set_ylim(2.50, -.50)
    axis.set_xlim(0, 100)
    axis.set_xticks([0, 25, 50, 75, 100])
    axis.set_xlabel('Share of total (%)')
    axis.tick_params(axis='y', length=0, pad=5)
    axis.grid(axis='x')
    figure.legend(*axis.get_legend_handles_labels(), loc='upper center', ncol=2, borderaxespad=.15)
    figure.subplots_adjust(left=.28, right=.95, bottom=.225, top=.835)
    write_all(figure, 'certificate_decomposition', 'Distribution of shots and net corrections')


def plot_deadline_policy():
    from plot_feedback import crossover, effects, assignment
    from plot_delivery import plot_delivery
    crossover()
    effects()
    assignment()
    plot_delivery()


if __name__ == '__main__':
    configure_matplotlib()
    plot_deadline_policy()
    plot_certificate()
