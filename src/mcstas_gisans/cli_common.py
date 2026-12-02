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


def add_q_bins_options(group) -> None:
    """--qy_bins, --qz_bins: an explicit uniform Q grid of time-of-flight data (mg_fit wavelength slices, mg_plot TOF
    events)."""
    group.add_argument('--qy_bins', nargs=3, type=float, metavar=('START', 'STOP', 'NBINS'),
                       help='Qy bins [1/nm] of time-of-flight data (wavelength slices of mg_fit, events of mg_plot), as '
                            'QxBins/QyBins of ESS esssans or MaxQxy/DeltaQ of Mantid Qxy: NBINS equal bins from START '
                            'to STOP, the same for every wavelength slice; data outside are not used. Default: per '
                            'wavelength slice, uniform bins as wide as one detector pixel at the centre wavelength of '
                            'the slice, covering the whole detector at every wavelength of the slice (the same grid in '
                            'mg_fit and mg_plot, for a measurement and a simulation); mg_plot without a slice: as many '
                            'bins as detector pixels over the extent of the events. Bins narrower than the Q width of a '
                            'pixel leave bins without counts. Monochromatic 2D images keep their pixel grid.')
    group.add_argument('--qz_bins', nargs=3, type=float, metavar=('START', 'STOP', 'NBINS'),
                       help='Qz bins [1/nm] of time-of-flight data, as --qy_bins.')


def check_q_bins_options(parser, args) -> None:
    """parser.error unless --qy_bins/--qz_bins have START < STOP and a positive integer NBINS."""
    for name in ('qy_bins', 'qz_bins'):
        bins = getattr(args, name, None)
        if bins and (not bins[0] < bins[1] or bins[2] < 1 or bins[2] != int(bins[2])):
            parser.error(f"--{name} needs START < STOP and a positive integer NBINS, got {' '.join(f'{b:g}' for b in bins)}.")


def q_bin_edges(bins):
    """The edges of --qy_bins/--qz_bins (START, STOP, NBINS) [1/nm], or None."""
    import numpy as np
    return None if not bins else np.linspace(bins[0], bins[1], int(bins[2]) + 1)
