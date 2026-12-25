from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from feedback_delay import envelope
from plot_tdsc_figures import configure_matplotlib, plt, clean_axis, write_all


HOME = Path(__file__).resolve().parents[1] / 'results' / 'feedback'
BLUE = '#095A84'
ORANGE = '#AC5013'
GREY = '#4F5968'


def plot_delivery():
    hardware = pd.read_csv(HOME / 'hardware.csv')
    margins = pd.read_csv(HOME / 'margins.csv')
    robustness = pd.read_csv(HOME / 'robustness.csv')
    radius = robustness[robustness.deadline == 63].radius.iloc[0]
    overhead = hardware.loc[hardware.rounds == 9, 'overhead_max'].item()
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.03, 2.26))
    for axis in (left, right):
        clean_axis(axis)
    left.set_title('(a) Recorded hardware times', loc='left', fontweight='bold', pad=6)
    left.set_xlabel('Measurement rounds')
    left.set_ylabel('Late responses per 1,000')
    left.set_xticks(hardware.rounds)
    left.set_ylim(-4, 218)
    left.set_xlim(1.57, 9.85)
    left.plot(hardware.rounds, hardware.response_late_11, '-o', color=BLUE, ms=5, mfc='white', lw=1.2)
    left.plot(hardware.rounds, hardware.decoder_late_11, '--s', color=ORANGE, ms=2.1, lw=1.1)
    left.annotate('Full response', xy=(8, 71), xytext=(4.1, 111), fontsize=8, color=BLUE,
                  arrowprops={'arrowstyle':'-', 'lw':.6, 'color':BLUE})
    left.text(9.17, 191, '196', color=BLUE, fontsize=7.4)
    left.text(9.17, 14, '18', color=ORANGE, fontsize=7.4)
    left.text(7.42, 32, 'Decoding only', fontsize=7.4, color=ORANGE)
    right.set_title('(b) Fixed software traces', loc='left', fontweight='bold', pad=6)
    right.set_xlabel(r'Maximum additional delay ($\mu$s)')
    right.set_ylabel('Failures avoided')
    right.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:,.0f}'))
    right.set_xlim(0, 11)
    right.set_ylim(-2200, 9100)
    right.set_xticks([0, 2, 4, 6, 8, 10])
    right.axhline(0, color=GREY, lw=.65)
    right.axvline(overhead, color=GREY, ls=':', lw=.85)
    delays = np.arange(111) / 10
    lower, upper = envelope(margins, 63, delays)
    right.fill_between(delays, lower, upper, step='pre', color='#D7E9F4')
    right.step(delays, upper, where='pre', color=BLUE, lw=1.05)
    right.step(delays, lower, where='pre', color=BLUE, lw=1.05)
    right.text(.22, 7660, 'Maximum\noverhead', color=GREY, fontsize=7.2, va='top')
    right.text(5.4, 3240, 'Attainable range', color=BLUE, fontsize=8)
    floor = lower[delays == radius].item()
    right.plot(radius, floor, 'o', color=ORANGE, ms=3.8)
    right.annotate(f'{radius:.1f} μs', xy=(radius, floor), xytext=(4.8, -1550), fontsize=7.5,
                   color=ORANGE, arrowprops={'arrowstyle':'-', 'lw':.6, 'color':ORANGE})
    fig.subplots_adjust(left=.078, right=.99, wspace=.34, top=.85, bottom=.21)
    write_all(fig, 'delivery_bounds', 'Hardware response times and robustness to additional delay')


if __name__ == '__main__':
    configure_matplotlib()
    plot_delivery()
