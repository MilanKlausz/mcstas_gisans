"""
Command-line options defined in the same way for several tools (mg_fit, mg_plot), so that their meaning and help text
cannot drift apart. Options that share a name but differ in meaning between the tools (e.g. --q_min/--q_max,
--experiment_time, --nxs) are defined by each tool.
"""


def add_plot_range_options(group) -> None:
    """--y_plot_range, --z_plot_range, -m/--intensity_min of the 2D Q maps."""
    group.add_argument('--y_plot_range', nargs=2, type=float,
                       help='Qy axis range [1/nm] of the 2D plots (axis limits only; the bins do not change).')
    group.add_argument('--z_plot_range', nargs=2, type=float,
                       help='Qz axis range [1/nm] of the 2D plots (axis limits only; the bins do not change).')
    group.add_argument('-m', '--intensity_min', default=None, help='Intensity minimum for the 2D q plot colorbar.')


def add_nxs_data_path_option(group) -> None:
    """--nxs_data_path: where the detector image is inside the --nxs file(s)."""
    group.add_argument('--nxs_data_path', type=str, default=None,
                       help='Explicit HDF5 path to the detector data inside the --nxs file(s), e.g. '
                            '"entry0/data1/MultiDetector1_data". Overrides the default paths that are otherwise tried '
                            'automatically.')
