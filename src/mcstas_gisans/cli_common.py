"""
Command-line options defined in the same way for several tools (mg_fit, mg_plot), so that their meaning and help text
cannot drift apart. Options that share a name but differ in meaning or default between the tools (e.g. --qz_band: a default band in
mg_plot, none in mg_fit; --experiment_time, --nxs) are defined by each tool.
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


def read_detector_centre_json(path: str):
    """The content of a JSON file written by mg_beam_centre_correction --json (checked: detector_centre_offset [x, y]
    [m] and the geometry it was found with)."""
    import json
    with open(path) as f:
        content = json.load(f)
    offset = content.get('detector_centre_offset')
    if not (isinstance(offset, list) and len(offset) == 2):
        raise ValueError(f"{path} has no 'detector_centre_offset': [x, y] (written by mg_beam_centre_correction --json).")
    if not isinstance(content.get('geometry'), dict):
        raise ValueError(f"{path} has no 'geometry' (written by mg_beam_centre_correction --json).")
    content['detector_centre_offset'] = [float(offset[0]), float(offset[1])]
    return content


def detector_centre_json_warnings(content: dict, params: dict, sample_orientation=None) -> list:
    """
    The differences between the geometry a detector centre offset was found with (content of the JSON file of
    mg_beam_centre_correction) and the instrument of a run (resolved parameters): the instrument, the beam angle (with
    the sample orientation, which sets the plane it acts in), the sample-detector distance and the detector size and
    pixels. The offset places the measured direct beam with these; with others it is not the right offset.
    """
    geometry = content['geometry']
    run = {'instrument': params.get('name'), 'beam_angle_deg': float(params.get('beam_angle', 0.0) or 0.0),
           'sample_detector_distance_m': params.get('sample_detector_distance'),
           'detector_size_m': list(params.get('detector', {}).get('size', [])),
           'detector_pixels': list(params.get('detector', {}).get('pixels', []))}
    out = []
    for key, value in run.items():
        recorded = geometry.get(key)
        if isinstance(value, str) or recorded is None or np.shape(recorded) != np.shape(value):
            same = recorded == value
        else:
            same = bool(np.allclose(recorded, value, rtol=1e-9, atol=1e-12))
        if not same:
            out.append(f"{key}: {recorded} in the file, {value} in this run")
    if (sample_orientation is not None and geometry.get('beam_angle_deg') and
            geometry.get('sample_orientation') != sample_orientation):
        out.append(f"sample_orientation: {geometry.get('sample_orientation')} in the file, {sample_orientation} in this run "
                   f"(it sets the plane of the beam angle {geometry.get('beam_angle_deg')} deg)")
    return out


import argparse as _argparse

import numpy as np


class DetectorCentreOffsetAction(_argparse.Action):
    """--instrument_detector_centre_offset X Y, or a JSON file of mg_beam_centre_correction --json (review H-06): the
    option then holds the offset read from the file."""

    def __call__(self, parser, namespace, values, option_string=None):
        if len(values) == 1 and str(values[0]).endswith('.json'):
            try:
                content = read_detector_centre_json(values[0])
            except (OSError, ValueError) as error:
                parser.error(f"{option_string}: {error}")
            offset = content['detector_centre_offset']
            # checked against the instrument of the run when its parameters are resolved (instrument_defaults)
            files = dict(getattr(namespace, '_detector_centre_json', None) or {})
            files[self.dest] = (values[0], content)
            setattr(namespace, '_detector_centre_json', files)
        elif len(values) == 2:
            try:
                offset = [float(v) for v in values]
            except ValueError:
                parser.error(f"{option_string} needs two numbers X Y [m] or a .json file of mg_beam_centre_correction --json.")
        else:
            parser.error(f"{option_string} needs two numbers X Y [m] or a .json file of mg_beam_centre_correction --json.")
        setattr(namespace, self.dest, offset)


DETECTOR_CENTRE_JSON_HELP = (" Instead of X Y, the JSON file written by mg_beam_centre_correction --json can be given (its "
                             "detector_centre_offset is used).")
