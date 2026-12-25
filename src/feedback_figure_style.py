from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
HOME = RESULTS / 'feedback'
FIGURES = (ROOT / 'article' if (ROOT / 'article').is_dir() else ROOT) / 'figures'
BLUE = '#005B86'
ORANGE = '#B74A14'
GREEN = '#007361'
GREY = '#405268'
INK = '#152C3B'
GRID = '#D7E0E6'
SETS = [(BLUE, 'o'), (ORANGE, 's')]


def configure_matplotlib():
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
        'font.size': 8.4, 'text.color': INK, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'svg.fonttype': 'none', 'svg.hashsalt': 'quantum-decoder-allocation',
        'axes.titlesize': 9.1, 'axes.titleweight': 'bold', 'axes.titlepad': 6,
        'axes.labelsize': 8.5, 'axes.labelcolor': INK, 'axes.labelpad': 3,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.linewidth': .6, 'axes.edgecolor': '#728592', 'axes.axisbelow': True,
        'grid.color': GRID, 'grid.linewidth': .48,
        'xtick.labelsize': 8.0, 'ytick.labelsize': 8.0, 'xtick.color': INK, 'ytick.color': INK,
        'xtick.major.width': .55, 'ytick.major.width': .55,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'xtick.major.pad': 2.4, 'ytick.major.pad': 2.4,
        'legend.fontsize': 8.2, 'legend.frameon': False, 'legend.borderpad': 0,
        'legend.handletextpad': .45, 'legend.columnspacing': 1.5, 'legend.handlelength': 1.3,
        'savefig.bbox': 'tight', 'savefig.pad_inches': .035,
    })


def clean_axis(axis):
    axis.grid(axis='y')


def frame(axis, title, xlabel='', ylabel=''):
    clean_axis(axis)
    axis.set_title(title, loc='left')
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)


def forest(axis, limits, ticks, labels, show_groups=True):
    axis.set_xlim(limits)
    axis.set_xticks(ticks)
    axis.set_ylim(5.54, -.54)
    axis.spines['left'].set_visible(False)
    axis.grid(axis='x')
    axis.axvline(0, color=GREY, lw=.85)
    axis.axhline(2.5, color='#A4B3BE', lw=.6)
    axis.set_yticks(range(6), labels)
    axis.tick_params(axis='y', length=0, pad=4)
    if show_groups:
        for middle, name in [(1, 'Set 1'), (4, 'Set 2')]:
            axis.annotate(name, (0, middle), xycoords=axis.get_yaxis_transform(),
                          xytext=(-32, 0), textcoords='offset points', ha='right', va='center',
                          color=GREY, fontweight='bold', fontsize=8.1)


def draw_interval(axis, position, values, low, high, style, horizontal=False, label=None):
    values = np.asarray(values)
    low, high = np.asarray(low), np.asarray(high)
    if not np.isfinite([values, low, high]).all() or np.any(low > values) or np.any(high < values):
        raise ValueError('Invalid interval')
    limits = axis.get_xlim() if horizontal else axis.get_ylim()
    if low.min() < limits[0] or high.max() > limits[1]:
        raise ValueError(f'Interval falls outside {limits}: {low.min()}, {high.max()}')
    color, marker = style
    bounds = [values - low, high - values]
    edges = {'xerr': bounds} if horizontal else {'yerr': bounds}
    coords = (values, position) if horizontal else (position, values)
    return axis.errorbar(*coords, **edges, fmt=marker, ms=4.3, color=color, label=label,
                         capsize=2, elinewidth=1.04, markeredgewidth=.9,
                         markerfacecolor='white' if marker == 's' else color, zorder=4)


def legend(figure, entries, center=.5, height=.995, lines=False):
    handles = [Line2D([], [], color=color, marker=marker, label=label,
                      linestyle=('-' if marker == 'o' else '--') if lines else 'none',
                      markerfacecolor='white' if marker == 's' else color, ms=4.5, lw=1.2)
               for (color, marker), label in entries]
    figure.legend(handles=handles, loc='upper center', bbox_to_anchor=(center, height),
                  borderaxespad=0, ncol=len(handles))


def write_all(figure, name, title):
    FIGURES.mkdir(parents=True, exist_ok=True)
    metadata = {'Title': title, 'Creator': 'Yanhong Lu'}
    figure.savefig(FIGURES / f'{name}.pdf', metadata={**metadata, 'CreationDate': None})
    vector = FIGURES / f'{name}.svg'
    figure.savefig(vector, metadata={**metadata, 'Date': None})
    lines = vector.read_text(encoding='utf-8').splitlines()
    vector.write_text(''.join(line.rstrip() + '\n' for line in lines), encoding='utf-8', newline='\n')
    figure.savefig(FIGURES / f'{name}.png', dpi=600, metadata=metadata)
    plt.close(figure)
