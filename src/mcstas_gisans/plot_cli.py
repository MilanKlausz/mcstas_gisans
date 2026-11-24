
import argparse
from .instrument_defaults import instrument_defaults
from .nexus_reader import NXS_FORMATS


def create_argparser():
    parser = argparse.ArgumentParser(description = 'Plot simulated detector images (.h5 files from mg_run) and measured NeXus data in Q.')
    parser.add_argument('-f', '--filename', nargs = '*', help = 'Input filename[s].')
    parser.add_argument('-l', '--label', nargs = '*', help = 'Label for input[s].')
    parser.add_argument('-s', '--savename', default='qPlot', required=False, help = 'Output image filename.')
    parser.add_argument('--pdf', action='store_true', help = 'Export figure as pdf.')
    parser.add_argument('--png', action='store_true', help = 'Export figure as png.')
    parser.add_argument('-t', '--experiment_time', default=None, type=float, help = 'Experiment time in seconds to scale the results up to. (e.g. 10800). Poisson noise is applied to the upscaled simulation. If a --nxs file reports its own measurement duration, it is compared against this value and a warning (not an error) is printed on a mismatch.')
    parser.add_argument('--background', default=0, type=float, help = 'Add Poisson background to each bin.')
    parser.add_argument('-v', '--verbose', action='store_true', help = 'Verbose output.')
    parser.add_argument('--csv', action='store_true', help = 'Also write each simulated Q histogram in csv format, next to its input file (<input>.csv).')
    # The instrument option was moved to instrumentGroup

    plotParamGroup = parser.add_argument_group('Control plotting', 'Parameters and options for plotting.')
    plotParamGroup.add_argument('--font_size', type=int, default=14, help = 'Global font size for plot elements.')
    plotParamGroup.add_argument('-d', '--dual_plot', default=False, action='store_true', help = 'Create a dual plot in a single figure.')
    plotParamGroup.add_argument('--multi2d', default=False, action='store_true', help = 'Create a figue with multiple subplots for 2D Q plots.')
    plotParamGroup.add_argument('--split_view', default=False, action='store_true', help = 'One 2D Q map of two datasets on a common colour scale: the first dataset for Qy < 0, the second for Qy > 0. The --nxs measurements come first, so with one --nxs file and one simulation the measurement is on the left and the simulation on the right.')
    plotParamGroup.add_argument('-m', '--intensity_min', default=None, help = 'Intensity minimum for the 2D q plot colorbar.')
    plotParamGroup.add_argument('--individual_colorbars', default=False, action='store_true', help = 'Allow different individual colorbars for multiple 2D q plots.')
    plotParamGroup.add_argument('-q', '--q_min', default=0.09, type=float, help = 'Vertical component of the Q values of interest. Used as the minimum of the range if q_max is provided as well.')
    plotParamGroup.add_argument('--q_max', default=0.10, type=float, help = 'Maximum of the vertical component of the Q range of interest.')
    plotParamGroup.add_argument('--y_plot_range', nargs=2, type=float, help = 'Plot y range.')
    plotParamGroup.add_argument('--z_plot_range', nargs=2, type=float, help = 'Plot z range.')
    plotParamGroup.add_argument('--plot_differences', default=0, type=int, help = 'With --overlay, plot a measure of the difference between the second and the first dataset (the first --nxs file, or the first simulation without --nxs): 0 - none, 1 - relative absolute difference, 2 - relative difference, 3 - normalised residuals')

    storedDataParamGroup = parser.add_argument_group('Stored data', 'Use stored data files for plotting or comparison.')
    storedDataParamGroup.add_argument('--nxs', nargs = '*', help = 'Measured NeXus file(s) to plot, each as its own dataset.')
    storedDataParamGroup.add_argument('--nxs_format', type=str, default='auto', choices=list(NXS_FORMATS), help = "Format of the --nxs file(s). image: a 2D detector image [x, y] (e.g. D22, see --nxs_data_path). isis_sans2d: a raw ISIS SANS2D NeXus file, read as event data (the detection events of the rear tube detector) and reduced like simulated TOF events (Q per event, --wavelength_slice); needs a TOF instrument (--instrument sans2d or a sans2d simulation file). auto (default): raw SANS2D files are recognised by raw_data_1/beamline, every other file is read as an image.")
    storedDataParamGroup.add_argument('--nxs2', nargs='*', help='Joint (two-sample) figure: the measured NeXus file(s) of the second sample (summed). The --nxs files are then summed as the first sample, and two simulation files (--filename) are needed, the first for --nxs and the second for --nxs2 (each measurement is interpreted with the instrument configuration of its own simulation file). With --split_view: one split map per sample in the top row and the Qy profiles of the Qz band (--q_min, --q_max) of all four datasets in the bottom row; without it: the measured and the simulated maps of each sample in two rows above the profiles.')
    storedDataParamGroup.add_argument('--sample_labels', nargs=2, default=['Sample 1', 'Sample 2'], help='Joint figure (--nxs2): the names of the two samples (map titles and profile labels).')
    storedDataParamGroup.add_argument('--background2', default=None, type=float, help='Joint figure (--nxs2): the Poisson background of the second simulation (default: --background).')
    storedDataParamGroup.add_argument('--experiment_time2', default=None, type=float, help='Joint figure (--nxs2): the experiment time of the second sample (default: --experiment_time).')
    storedDataParamGroup.add_argument('--nxs_label', nargs = '*', help = 'Label for Nexus input[s]. Must be used together with --nxs if a label is desired. If not provided, the label will be generated from the Nexus file name.')
    storedDataParamGroup.add_argument('--nxs_data_path', type=str, default=None, help='Explicit HDF5 path to the detector data inside the --nxs file(s), e.g. "entry0/data1/MultiDetector1_data". Overrides the default paths that are otherwise tried automatically.')
    storedDataParamGroup.add_argument('--overlay', action='store_true', help = 'Overlay stored data with simulated data.') #TODO isn't it more general than that?
    storedDataParamGroup.add_argument('--normalise_to_nxs', action='store_true', help = 'Normalise the total intensity of each simulated dataset to that of the (first) NeXus file.')
    storedDataParamGroup.add_argument('--sample_orientation', default=None, choices=[0,1,2], type=int, help = 'Orientation of the sample, by the direction of its surface normal (looking along the beam): 1 - horizontal sample, normal up (reflection goes up); 0 - vertical sample, normal pointing right (reflection goes right, towards lower raw detector x index); 2 - vertical sample, normal pointing left (reflection goes left, towards higher raw detector x index).')
    storedDataParamGroup.add_argument('-a', '--alpha', default=None, type=float, help = 'Incident angle on the sample [deg]. Default: the value stored in the simulation file, otherwise 0.')
    storedDataParamGroup.add_argument('--wavelength', type=float, default=None, help = 'Wavelength in Angstrom used for the Q axes (monochromatic instruments) and the TOF binning range. Default: the selected wavelength stored in the simulation file, otherwise 6.0.')

    instrumentGroup = parser.add_argument_group('Instrument overrides', 'Override default parameters for the selected instrument.')
    instrumentGroup.add_argument('-i', '--instrument', default=None, type=str.lower, choices=list(instrument_defaults.keys()), help = 'Instrument (from instrument_defaults.py). Default: the instrument stored in the simulation file, otherwise d22.')
    instrumentGroup.add_argument('--instrument_nominal_source_sample_distance', type=float, help='Override nominal source to sample distance. [m]')
    instrumentGroup.add_argument('--instrument_sample_detector_distance', type=float, help='Override sample to detector distance. [m]')
    instrumentGroup.add_argument('--instrument_detector_size', nargs=2, type=float, help='Override detector dimensions [size_x, size_y] in meters.')
    instrumentGroup.add_argument('--instrument_detector_centre_offset', nargs=2, type=float, help='Detector centre position [offset_x, offset_y] in metres relative to the undeflected nominal beam axis through the sample (NeXus frame: x horizontal, y up). A property of the detector position only (independent of sample orientation and wavelength); determine it with mg_beam_centre_correction.')
    instrumentGroup.add_argument('--instrument_detector_pixels', nargs=2, type=int, help='Override detector pixel counts [pixels_x, pixels_y].')
    instrumentGroup.add_argument('--instrument_detector_resolution', nargs=2, type=float, help='Override detector resolution FWHM [res_x, res_y] in meters.')
    instrumentGroup.add_argument('--instrument_tof_instrument', type=str.lower, choices=['true', 'false'], help='Override whether the instrument is a Time-of-Flight (TOF) instrument.')
    instrumentGroup.add_argument('--instrument_t0_monitor_name', type=str, help='Override t0 monitor name.')
    instrumentGroup.add_argument('--instrument_wfm_t0_monitor_name', type=str, help='Override WFM t0 monitor name.')
    instrumentGroup.add_argument('--instrument_wfm_virtual_source_distance', type=float, help='Override WFM virtual source distance. [m]')
    instrumentGroup.add_argument('--instrument_beam_angle', type=float, help='Override the beam angle. Angle of the incident beam above the nominal beam axis [deg], in the plane of incidence, positive towards the sample surface normal. It must describe the mean direction of the simulated (MCPL) beam at the sample; it cancels in the reduction of measured data. If not provided, defaults to the value stored in the loaded .h5 file\'s metadata (i.e. whatever was actually used by mg_run/mg_fit for that simulation), or 0.0 otherwise.')

    instrumentGroup.add_argument('--instrument_beam_declination_angle', type=float, default=None, help=argparse.SUPPRESS)  # removed, see parse_args
    nxsInstrumentGroup = parser.add_argument_group('NeXus Instrument overrides', 'Override parameters specifically for the NeXus instrument used to parse the measured data.')
    nxsInstrumentGroup.add_argument('--nxs_instrument_name', type=str.lower, choices=list(instrument_defaults.keys()), help='NeXus instrument name. Defaults to the simulated instrument if not provided.')
    nxsInstrumentGroup.add_argument('--nxs_sample_orientation', choices=[0,1,2], type=int, help = 'Orientation of the sample in the NeXus experiment (same codes as --sample_orientation). Defaults to the simulated sample orientation.')
    nxsInstrumentGroup.add_argument('--nxs_instrument_nominal_source_sample_distance', type=float, help='Override NeXus nominal source to sample distance. [m]')
    nxsInstrumentGroup.add_argument('--nxs_instrument_sample_detector_distance', type=float, help='Override NeXus sample to detector distance. [m]')
    nxsInstrumentGroup.add_argument('--nxs_instrument_detector_size', nargs=2, type=float, help='Override NeXus detector dimensions [size_x, size_y] in meters.')
    nxsInstrumentGroup.add_argument('--nxs_instrument_detector_centre_offset', nargs=2, type=float, help='Override NeXus detector centre offset [offset_x, offset_y] in meters.')
    nxsInstrumentGroup.add_argument('--nxs_instrument_detector_pixels', nargs=2, type=int, help='Override NeXus detector pixel counts [pixels_x, pixels_y].')
    nxsInstrumentGroup.add_argument('--nxs_instrument_detector_resolution', nargs=2, type=float, help='Override NeXus detector resolution FWHM [res_x, res_y] in meters.')
    nxsInstrumentGroup.add_argument('--nxs_instrument_tof_instrument', type=str.lower, choices=['true', 'false'], help='Override whether the NeXus instrument is a Time-of-Flight (TOF) instrument.')
    nxsInstrumentGroup.add_argument('--nxs_instrument_t0_monitor_name', type=str, help='Override NeXus t0 monitor name.')
    nxsInstrumentGroup.add_argument('--nxs_instrument_wfm_t0_monitor_name', type=str, help='Override NeXus WFM t0 monitor name.')
    nxsInstrumentGroup.add_argument('--nxs_instrument_wfm_virtual_source_distance', type=float, help='Override NeXus WFM virtual source distance. [m]')
    nxsInstrumentGroup.add_argument('--nxs_instrument_beam_angle', type=float, help='Override the NeXus instrument beam angle [deg].')

    # Data slicing options
    sliceGroup = parser.add_argument_group('Data Slicing', 'Options for slicing event data (e.g. TOF).')
    sliceGroup.add_argument('--wavelength_slice', nargs=2, type=float, metavar=('MIN', 'MAX'), help='Slice TOF event data by wavelength range [angstrom] before plotting.')
    sliceGroup.add_argument('--qy_bins', nargs=3, type=float, metavar=('START', 'STOP', 'NBINS'), help='Qy bins [1/nm] of TOF event data (like QyBins of ESS esssans): NBINS equal bins from START to STOP. Default: with --wavelength_slice the Q edges of the detector pixels at the centre wavelength of the slice (the grid of mg_fit, the same for a measurement and a simulation); without a slice as many bins as detector pixels over the Qy extent of the events. Choose bins no narrower than the Q width of a pixel at the shortest wavelength, else some bins get no events. The 2D image data of monochromatic instruments keep their pixel grid. --y_plot_range only sets the axis limits.')
    sliceGroup.add_argument('--qz_bins', nargs=3, type=float, metavar=('START', 'STOP', 'NBINS'), help='Qz bins [1/nm] of TOF event data, as --qy_bins.')

    return parser

def parse_args(parser):
    args = parser.parse_args()


    if args.instrument_beam_declination_angle is not None:
        parser.error("--instrument_beam_declination_angle was renamed to --instrument_beam_angle, with the OPPOSITE sign "
                     f"(positive = beam rising towards the sample normal): use --instrument_beam_angle {-args.instrument_beam_declination_angle}")

    if args.filename is None and args.nxs is None:
        parser.error('No input file provided! This is only allowed when the --nxs option is used.')

    if args.label and len(args.label) != len(args.filename):
        parser.error(f"The number of labels ({len(args.label)}) doesn't agree with the number of files ({len(args.filename)})")

    if (args.experiment_time is not None) and args.experiment_time <= 0:
        parser.error('The --experiment_time must be positive.')



    if args.nxs_label and args.nxs and len(args.nxs_label) != len(args.nxs):
        parser.error(f"The number of NeXus labels ({len(args.nxs_label)}) doesn't agree with the number of NeXus files ({len(args.nxs)})")

    if args.normalise_to_nxs and not args.nxs:
        parser.error('The --normalise_to_nxs option can only be used when --nxs is also in use.')

    for name in ('qy_bins', 'qz_bins'):
        bins = getattr(args, name)
        if bins and (not bins[0] < bins[1] or bins[2] < 1 or bins[2] != int(bins[2])):
            parser.error(f"--{name} needs START < STOP and a positive integer NBINS, got {' '.join(f'{b:g}' for b in bins)}.")

    if args.nxs2 is not None:
        if not args.nxs or not args.nxs2:
            parser.error('The joint figure (--nxs2) needs the measured NeXus files of both samples (--nxs and --nxs2).')
        if len(args.filename or []) != 2:
            parser.error(f"The joint figure (--nxs2) needs two simulation files (--filename SIM1 SIM2), got {len(args.filename or [])}.")
        conflicting = [name for name in ('multi2d', 'dual_plot', 'overlay', 'normalise_to_nxs') if getattr(args, name)]
        if args.plot_differences:
            conflicting.append('plot_differences')
        if conflicting:
            parser.error(f"--nxs2 (joint figure) cannot be combined with --{', --'.join(conflicting)}.")
        if (args.experiment_time2 is not None) and args.experiment_time2 <= 0:
            parser.error('The --experiment_time2 must be positive.')
    elif args.background2 is not None or args.experiment_time2 is not None:
        parser.error('--background2 and --experiment_time2 are only used with --nxs2 (joint figure).')

    if args.split_view and args.nxs2 is None:
        conflicting = [name for name in ('multi2d', 'dual_plot') if getattr(args, name)]
        if args.plot_differences:
            conflicting.append('plot_differences')
        if conflicting:
            parser.error(f"--split_view cannot be combined with --{', --'.join(conflicting)}.")
        n_datasets = len(args.filename or []) + len(args.nxs or [])
        if n_datasets != 2:
            parser.error(f"--split_view needs exactly two datasets (--nxs files and simulation files), got {n_datasets}.")

    return args