"""Regenerate the ten quantitative figures from archived results."""
from feedback_figure_style import configure_matplotlib
from plot_feedback import assignment, crossover, effects
from plot_feedback_wait import draw as waiting
from plot_feedback_weighted import plot_intervals
from plot_load_comparison import main as loads
from plot_protected_service import plot as protected_service
from plot_release import draw as releases
from plot_tdsc_figures import plot_certificate
from plot_timing_windows import plot as windows


def main():
    configure_matplotlib()
    crossover()
    plot_certificate()
    effects()
    assignment()
    protected_service()
    plot_intervals()
    loads()
    waiting()
    releases()
    windows()


if __name__ == '__main__':
    main()
