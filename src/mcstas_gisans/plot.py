#!/usr/bin/env python3

"""
Main plotting script to create 2D/1D Q plots from simulation results
"""

import logging
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional, Any, Dict

from .plotting_utils import plot_q_1d, log_plot_2d, extract_range_to_1d, show_or_save, link_axes
from .experiment_time import upscale_simple
from .exposure import equivalent_experiment_time, has_exposure
from .input_output import load_scipp_file
from .coordinates import resolve_sample_normal

logger = logging.getLogger(__name__)



def default_labels(paths):
    """Plot labels of files without --label/--nxs_label: the file names, or, where two files have the same name, the
    paths relative to their common directory (full paths overlap the subplot titles, review NEW-07)."""
    paths = [str(p) for p in paths]
    names = [os.path.basename(p) for p in paths]
    if len(set(names)) == len(names):
        return names
    labels = list(names)
    for name in set(n for n in names if names.count(n) > 1):
        same = [i for i, n in enumerate(names) if n == name]
        common = os.path.commonpath([os.path.dirname(os.path.abspath(paths[i])) for i in same])
        for i in same:
            labels[i] = os.path.relpath(os.path.abspath(paths[i]), common)
    return labels

def get_plot_ranges(datasets: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]], 
                    y_plot_range: Optional[List[float]], 
                    z_plot_range: Optional[List[float]]) -> Tuple[List[float], List[float], float, float]:
    """
    Get plot ranges. 
    
    Return ranges if provided, otherwise find the minimum and maximum from the datasets.
    
    Parameters
    ----------
    datasets : list of tuple
        List of dataset tuples, each containing (hist, hist_error, y_edges, z_edges, label).
    y_plot_range : list of float, optional
        Predefined Qy plot range [min, max].
    z_plot_range : list of float, optional
        Predefined Qz plot range [min, max].

    Returns
    -------
    tuple
        y_plot_range, z_plot_range, min_value, max_value
    """
    if not y_plot_range:
        y_edge_min = min([y_edges[0] for _, _, y_edges, _, _ in datasets])
        y_edge_max = max([y_edges[-1] for _, _, y_edges, _, _ in datasets])
        y_plot_range = [y_edge_min, y_edge_max]
    if not z_plot_range:
        z_edge_min = min([z_edges[0] for _, _, _, z_edges, _ in datasets])
        z_edge_max = max([z_edges[-1] for _, _, _, z_edges, _ in datasets])
        z_plot_range = [z_edge_min, z_edge_max]
    min_value = min([float(hist.min().min()) for hist, _, _, _, _ in datasets])
    max_value = max([float(hist.max().max()) for hist, _, _, _, _ in datasets])
    return y_plot_range, z_plot_range, min_value, max_value

def get_overlay_plot_axes(column: int = 2) -> Tuple[List[plt.Axes], plt.Axes]:
    """
    Get axes for special subplot layout for dataset comparison. 
    
    Create a grid of subplots, replacing the bottom row with a single larger subplot.
    The Qy and Qz axes of the top row (2D maps) are shared, and the Qy axis of the bottom
    row (1D slice) with them, so that zooming one of them zooms all.

    Parameters
    ----------
    column : int, optional
        Number of columns for the top row, by default 2.

    Returns
    -------
    tuple
        Tuple containing (axes_top, axes_bottom) where axes_top is a list of Axes 
        for the top row and axes_bottom is the single Axes for the bottom row.
    """
    fig, axes = plt.subplots(2, column, figsize=(16, 12), squeeze=False)  # 2D array also for one column

    #Replace the bottom row of the grid with a single new subplot
    gs = axes[1, 0].get_gridspec() #Get GridSpec from the bottom left subplot
    for i in range(column): #Remove all bottom subplots
        axes[1, i].remove()
    axes_bottom = fig.add_subplot(gs[1:, :]) #cover the row with a new subplot

    axes = axes.flatten()
    axes_top = [axes[i] for i in range(column)]
    link_axes(axes_top, axes_bottom)
    return axes_top, axes_bottom

DEFAULT_TOF_Q_BINS = 128  # Q bins per axis of event plots of detectors of banks without --wavelength_slice
PLOT_DEFAULTS = {'instrument': 'd22', 'alpha': 0.0, 'sample_normal': [0.0, 1.0, 0.0], 'wavelength': 6.0}


def _extract_metadata_from_scipp(scipp_dg: Any) -> Dict[str, Any]:
    """
    Extract the instrument configuration stored by mg_run in a Scipp DataGroup.
    Missing entries (older files) are simply absent from the returned dict.
    """
    import json
    import scipp as sc
    metadata: Dict[str, Any] = {}
    if not (isinstance(scipp_dg, sc.DataGroup) and 'instrument' in scipp_dg):
        return metadata
    inst = scipp_dg['instrument']

    def value(key):
        v = inst[key].value
        return v.decode('utf-8') if isinstance(v, bytes) else v

    for key, meta_key in (('name', 'instrument'), ('alpha_inc_deg', 'alpha'), ('sample_orientation', 'sample_orientation'),
                          ('beam_angle', 'beam_angle'), ('no_gravity', 'no_gravity'), ('wfm', 'wfm')):
        if key in inst:
            metadata[meta_key] = value(key)
    if 'sample_normal' in inst:
        metadata['sample_normal'] = [float(v) for v in inst['sample_normal'].value]
    elif metadata.get('sample_orientation') is not None:   # files of release 2.x: the code only
        metadata['sample_normal'] = [float(v) for v in resolve_sample_normal(int(metadata['sample_orientation']))]
    if 'wavelength_selected' in inst and value('wavelength_selected'):
        metadata['wavelength'] = float(value('wavelength_selected'))
    if 'detector_centre_offset_x' in inst and 'detector_centre_offset_y' in inst:
        metadata['detector_centre_offset'] = [float(value('detector_centre_offset_x')), float(value('detector_centre_offset_y'))]
    if 'parameters_json' in inst:
        metadata['parameters'] = json.loads(value('parameters_json'))
    if metadata.get('instrument') == 'unknown':
        del metadata['instrument']
    return metadata


def _cli_or_metadata(args: Any, name: str, metadata: Dict[str, Any], label: str) -> Any:
    """Explicit command line value > value stored in the simulation file > plotting default."""
    cli_value = getattr(args, name, None)
    stored = metadata.get(name)
    if cli_value is not None:
        if stored is not None and not _same(cli_value, stored):
            logger.warning(f"WARNING: --{name} {cli_value} overrides the value stored in {label} ({stored}).")
        return cli_value
    return stored if stored is not None else PLOT_DEFAULTS[name]


def _same(a: Any, b: Any) -> bool:
    try:
        return bool(np.isclose(float(a), float(b)))
    except (TypeError, ValueError):
        return a == b


def build_plot_instrument(args: Any, metadata: Dict[str, Any], label: str = 'the simulation file') -> Tuple[Any, Dict[str, Any], Dict[str, Any]]:
    """
    Build the Instrument for one simulation file from its stored configuration, with
    explicitly given command line values taking precedence.

    Returns (instrument, instrument_parameters, settings) where settings holds alpha,
    sample_orientation, wavelength, no_gravity and wfm.
    """
    from .instrument import Instrument
    from .instrument_defaults import resolve_instrument_parameters

    name = _cli_or_metadata(args, 'instrument', metadata, label)
    stored_params = metadata.get('parameters') if metadata.get('instrument') == name else None
    params = resolve_instrument_parameters(name, args, prefix='instrument_', base=stored_params)
    if stored_params is None and metadata.get('instrument') == name:
        # older files: only the offset and beam angle were stored
        if metadata.get('detector_centre_offset') is not None and getattr(args, 'instrument_detector_centre_offset', None) is None:
            params['detector']['direct_beam_centre_offset'] = list(metadata['detector_centre_offset'])
        if metadata.get('beam_angle') is not None and getattr(args, 'instrument_beam_angle', None) is None:
            params['beam_angle'] = metadata['beam_angle']

    settings = {
        'alpha': float(_cli_or_metadata(args, 'alpha', metadata, label)),
        'sample_normal': [float(v) for v in _cli_or_metadata(args, 'sample_normal', metadata, label)],
        'wavelength': float(_cli_or_metadata(args, 'wavelength', metadata, label)),
        'no_gravity': bool(metadata.get('no_gravity', False)),
        'wfm': bool(metadata.get('wfm', False)),
    }
    instrument = Instrument(params, settings['alpha'], settings['wavelength'], settings['sample_normal'],
                            wfm=settings['wfm'], no_gravity=settings['no_gravity'])
    return instrument, params, settings


def _tof_events_to_q_histogram(args: Any, instrument: Any, scipp_da: Any, y_edges: np.ndarray, z_edges: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    TOF event data (simulated by mg_run, or measured): Q per event (with the wavelength from its TOF and the pixel
    centre), the events of --wavelength_slice, histogrammed in the Q bins of --qy_bins / --qz_bins (as the QxBins /
    QyBins of ESS esssans). Default bins: with --wavelength_slice the grid of the slice in mg_fit
    (tof_slices.slice_q_edges: uniform, covering the slice), so that a measurement and a simulation of the same
    instrument get the same bins; without a slice the numbers of bins of the pixel grid
    (y_edges, z_edges) over the extent of the events. The grid used is printed. The bins never depend on
    --y_plot_range / --z_plot_range, which only set the axis limits: bins narrower than the Q width of a pixel leave
    bins without events (combs/stripes). Returns (hist, hist_error, y_edges, z_edges) in 1/nm.
    """
    import scipp as sc
    scipp_da = instrument.compute_q_scipp(scipp_da)
    if getattr(args, 'wavelength_slice', None) is not None:
        min_w, max_w = args.wavelength_slice
        scipp_da = scipp_da.bin(wavelength=sc.array(dims=['wavelength'], values=[min_w, max_w], unit='angstrom'))
    scipp_da = scipp_da.bins.concat()
    edges = _default_tof_q_edges(args, instrument, scipp_da, y_edges, z_edges)  # [1/nm]
    from .cli_common import q_bin_edges
    for axis, name in ((0, 'qy_bins'), (1, 'qz_bins')):
        if getattr(args, name, None):
            edges[axis] = (q_bin_edges(getattr(args, name)), f"--{name}")
    for (values, origin), axis in zip(edges, ('Qy', 'Qz')):
        logger.info(f"TOF {axis} bins: {len(values) - 1} from {values[0]:.5g} to {values[-1]:.5g} 1/nm ({origin})")
    scipp_binned = scipp_da.bin(
        Qy=sc.array(dims=['Qy'], values=edges[0][0] / 10, unit='1/angstrom'),
        Qz=sc.array(dims=['Qz'], values=edges[1][0] / 10, unit='1/angstrom')
    )
    scipp_hist = scipp_binned.bins.sum().transpose(['Qy', 'Qz'])
    hist = scipp_hist.values
    hist_error = np.sqrt(scipp_hist.variances) if scipp_hist.variances is not None else np.sqrt(hist)
    return hist, hist_error, scipp_hist.coords['Qy'].values * 10.0, scipp_hist.coords['Qz'].values * 10.0


def _default_tof_q_edges(args: Any, instrument: Any, scipp_da: Any, y_edges: np.ndarray, z_edges: np.ndarray) -> List[Tuple[np.ndarray, str]]:
    """
    The default Q edges [1/nm] (Qy, Qz) of _tof_events_to_q_histogram with a description of their origin: the pixel
    grid at the centre wavelength of --wavelength_slice, or (no slice) the numbers of bins of the pixel grid over the
    extent of the events.
    """
    if getattr(args, 'wavelength_slice', None) is not None:
        from .tof_slices import slice_q_edges
        y_grid, z_grid = slice_q_edges(instrument, *args.wavelength_slice)
        origin = "uniform, one pixel wide at the slice centre, covering the slice: the grid of mg_fit"
        return [(y_grid, origin), (z_grid, origin)]
    events = scipp_da.bins.constituents['data']
    event_qy, event_qz = events.coords['Qy'].values * 10.0, events.coords['Qz'].values * 10.0
    pad = lambda lo, hi: (lo - 1e-9 * max(1.0, abs(hi - lo)), hi + 1e-9 * max(1.0, abs(hi - lo)))
    origin = "number of pixel bins over the extent of the events (no --wavelength_slice)"
    if y_edges is None or z_edges is None:   # a detector of banks: no pixel grid in the sample frame
        y_edges = z_edges = np.zeros(DEFAULT_TOF_Q_BINS + 1)
        origin = f"{DEFAULT_TOF_Q_BINS} bins over the extent of the events (no --wavelength_slice; detector of banks)"
    return [(np.linspace(*pad(np.nanmin(event_qy), np.nanmax(event_qy)), len(y_edges)), origin),
            (np.linspace(*pad(np.nanmin(event_qz), np.nanmax(event_qz)), len(z_edges)), origin)]


def _load_nexus_datasets(args: Any, reference: Optional[Tuple[Dict[str, Any], Dict[str, Any]]]) -> Tuple[List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]], float]:
    """
    Load the measured NeXus datasets.

    The measurement is interpreted with the instrument configuration of the first
    simulation file (`reference` = (instrument_parameters, settings)) if one is given,
    otherwise with the command line / default configuration; --nxs_instrument_* and
    --nxs_sample_orientation override it. Measured data always include gravity.
    Raw ISIS SANS2D files (--nxs_format) are read as event data (the detection events) and go through the TOF
    reduction of the simulated events (Q per event, --wavelength_slice); every other file is a 2D detector image.
    """
    from .instrument import Instrument
    from .instrument_defaults import get_nxs_instrument_parameters
    from .nexus_reader import (TOF_NXS_FORMATS, get_nxs_format, read_csns_tof_counts, read_nexus_raw,
                               read_sans2d_events, warn_if_duration_mismatch)

    datasets = []
    nxs_sum = 0.0
    if not args.nxs:
        return datasets, nxs_sum

    if reference is not None:
        base_params, settings = reference
    else:
        _, base_params, settings = build_plot_instrument(args, {})
    nxs_params = get_nxs_instrument_parameters(args, default_instr_name=base_params['name'], base=base_params)
    orientation = int(args.nxs_sample_orientation) if getattr(args, 'nxs_sample_orientation', None) is not None else settings['sample_normal']
    nxs_instrument = Instrument(nxs_params, settings['alpha'], settings['wavelength'], orientation)

    nxs_labels = args.nxs_label if args.nxs_label else default_labels(args.nxs)
    for nxs_filename, nxs_label in zip(args.nxs, nxs_labels):
        nxs_format = get_nxs_format(nxs_filename, getattr(args, 'nxs_format', 'auto'))
        if nxs_format in TOF_NXS_FORMATS:
            if not nxs_instrument.is_tof_instrument:
                sys.exit(f"{nxs_filename} holds TOF data ({nxs_format}): it needs a TOF instrument "
                         f"(--instrument sans2d / csns_vsans, or a simulation file of one).")
            events = _measured_tof_events(nxs_filename, nxs_format, nxs_instrument)
            y_edges, z_edges = (nxs_instrument.get_q_pixel_limits(settings['wavelength'])
                                if nxs_instrument.detector.single_panel else (None, None))
            hist, hist_error, y_edges, z_edges = _tof_events_to_q_histogram(args, nxs_instrument, events, y_edges, z_edges)
        else:
            hist, hist_error, y_edges, z_edges = nxs_instrument.image_in_sample_frame(
                read_nexus_raw(nxs_filename, getattr(args, 'nxs_data_path', None)))
        warn_if_duration_mismatch([nxs_filename], getattr(args, 'experiment_time', None), label=nxs_filename)
        if not datasets:
            nxs_sum = np.sum(hist)  # --normalise_to_nxs uses the first NeXus file
        logger.debug(f"{nxs_filename} sum: {np.sum(hist)}")
        datasets.append((hist, hist_error, y_edges, z_edges, nxs_label))
    return datasets, nxs_sum


def _measured_tof_events(filepath: str, nxs_format: str, instrument: Any) -> Any:
    """
    The measured TOF data of a file in the in-memory event form (event_nexus.tof_events) with the pixel positions of
    the instrument (the readers do not interpret: review C-06): the SANS2D events, or the CSNS histograms as one event
    per non-empty (pixel, TOF bin) at the bin centre with the counts as weight.
    """
    import scipp as sc
    from .event_nexus import tof_events
    from .nexus_reader import read_csns_tof_counts, read_sans2d_events
    detector = instrument.detector
    positions = detector.get_pixel_positions(instrument.sample_detector_distance)
    if nxs_format == 'isis_sans2d':
        events = read_sans2d_events(filepath)
        if events.sizes['detector_number'] != detector.n_pixels:
            raise ValueError(f"{filepath}: {events.sizes['detector_number']} pixels, the instrument detector has {detector.n_pixels}.")
        events.coords['position'] = sc.vectors(dims=['detector_number'], values=positions, unit='m')
        return events
    modules = [bank.name for bank in detector.banks] if len(detector.banks) > 1 else None
    data = read_csns_tof_counts(filepath, modules)
    index, found = detector.flat_index_of(data['detector_number'])
    if not np.all(found):
        raise ValueError(f"{filepath}: pixel numbers that are not pixels of the instrument detector (check -i).")
    pixel, tof_bin = np.nonzero(data['counts'])
    centres = 0.5 * (data['tof_edges'][1:] + data['tof_edges'][:-1])
    order = np.argsort(index[pixel], kind='stable')
    return tof_events(index[pixel][order].astype(np.int32), centres[tof_bin][order],
                      data['counts'][pixel, tof_bin][order].astype(np.float64), positions)


def _load_sim_datasets(args: Any) -> Tuple[List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]], Optional[Tuple[Dict[str, Any], Dict[str, Any]]]]:
    """
    Load simulation datasets from .h5, .nxs (TOF events) and .npz files (Q histograms, e.g. the wavelength slices of mg_fit), each with the instrument
    configuration stored in the file itself. Returns (datasets, reference) where reference
    is the (instrument_parameters, settings) of the first .h5 file (or None).
    """
    import scipp as sc
    datasets = []
    reference = None
    if not args.filename:
        return datasets, reference
    labels = args.label if args.label else default_labels(args.filename)
    for filename, label in zip(args.filename, labels):
        params = None
        if filename.endswith('.h5') or filename.endswith('.nxs'):
            if filename.endswith('.nxs'):
                from .event_nexus import is_tof_events_file, load_tof_events
                if not is_tof_events_file(filename):
                    raise ValueError(f"{filename} is not a TOF event file of mg_run (measured NeXus files go with --nxs).")
                scipp_dg = load_tof_events(filename)
            else:
                scipp_dg = load_scipp_file(filename)
            if not (isinstance(scipp_dg, sc.DataGroup) and 'instrument' in scipp_dg):
                raise ValueError(f"{filename} does not appear to be a valid mcstas_gisans sc.DataGroup output.")
            instrument, params, settings = build_plot_instrument(args, _extract_metadata_from_scipp(scipp_dg), label=filename)
            if reference is None:
                reference = (params, settings)
            scipp_da = scipp_dg['data']
            wavelength = settings['wavelength']

            y_edges, z_edges = (instrument.get_q_pixel_limits(wavelength) if instrument.detector.single_panel
                                else (None, None))
            if scipp_da.bins is not None:
                # TOF / event data: Q per event
                hist, hist_error, y_edges, z_edges = _tof_events_to_q_histogram(args, instrument, scipp_da, y_edges, z_edges)
            else:
                # non-TOF pixel data: keep the exact pixel grid, identical to the NeXus treatment
                shape = (instrument.detector.pixels_x_nexus, instrument.detector.pixels_y_nexus)
                raw_hist = scipp_da.values.reshape(shape)
                raw_err = np.sqrt(scipp_da.variances.reshape(shape)) if scipp_da.variances is not None else np.sqrt(raw_hist)
                hist = instrument.detector.coords.rotate_detector_image(raw_hist)
                hist_error = instrument.detector.coords.rotate_detector_image(raw_err)

        elif filename.endswith('.npz'):
            # Q-histogram files (mg_fit's wavelength slices, best_fit*.npz): hist shape (Qy, Qz[, Qx])
            data = np.load(filename)
            hist = data['hist']
            hist_error = data['error'] if 'error' in data else np.sqrt(hist)
            if hist.ndim == 3:
                hist = np.sum(hist, axis=2)
                hist_error = np.sqrt(np.sum(hist_error**2, axis=2))
            y_edges = data['yEdges']
            z_edges = data['zEdges']
        else:
            sys.exit("Unsupported file extension. Only .h5, .nxs (TOF events) and .npz files are supported.")

        if has_exposure(args):
            # --experiment_time, or its equivalent at the source strength of the model (--proton_charge, --reactor_power)
            experiment_time = equivalent_experiment_time(args, params if params is not None else {'name': getattr(args, 'instrument', None)})
            hist, hist_error = upscale_simple(hist, hist_error, experiment_time, args.background)

        hist_sum = np.sum(hist)
        logger.debug(f"{filename} sum: {hist_sum}")
        datasets.append((hist, hist_error, y_edges, z_edges, label))

        if args.csv:
            csv_filename = f"{filename.rsplit('.', 1)[0]}.csv"
            np.savetxt(csv_filename, hist, delimiter=',')
            logger.info(f"Created {csv_filename}")
    return datasets, reference


def get_datasets(args: Any) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]]:
    """
    Prepare the datasets to be plotted.

    Simulation files (.h5) are interpreted with the instrument configuration stored in
    each file (explicit command line values take precedence, with a warning). Measured
    NeXus data are interpreted with the configuration of the first simulation file
    (unless overridden with the command line or --nxs_instrument_* options), or with the
    command line configuration if no simulation file is given.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command line arguments.

    Returns
    -------
    list
        List of dataset tuples (hist, hist_error, y_edges, z_edges, label), NeXus datasets first.
    """
    sim_datasets, reference = _load_sim_datasets(args)  # first .h5 file = reference configuration
    nxs_datasets, nxs_sum = _load_nexus_datasets(args, reference)
    if args.normalise_to_nxs and nxs_sum > 0:
        # normalise the total intensity of each simulation to the NeXus data (float arithmetic:
        # Poisson-sampled histograms are integer arrays)
        sim_datasets = [(hist * (nxs_sum / np.sum(hist)), err * (nxs_sum / np.sum(hist)), y, z, label)
                        for hist, err, y, z, label in sim_datasets]
    return nxs_datasets + sim_datasets

def reduced_datagroup(datasets: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]], args: Any) -> Any:
    """
    The datasets of mg_plot as a scipp DataGroup of reduced data (review C-04): one DataArray per dataset (its label as
    key) with dims (Qy, Qz), bin-edge coordinates Qy, Qz [1/nm], the values and variances (error^2) as plotted
    (simulations scaled to --experiment_time with Poisson noise if given), and a 'provenance' group: the command line,
    the input files, --wavelength_slice, --experiment_time, --background, the package version.
    """
    import json
    import sys
    import scipp as sc
    from .input_output import file_sha256
    out = {}
    for hist, error, y_edges, z_edges, label in datasets:
        key = str(label)
        while key in out:
            key += "'"
        out[key] = sc.DataArray(
            sc.array(dims=['Qy', 'Qz'], values=np.asarray(hist, dtype=np.float64),
                     variances=np.asarray(error, dtype=np.float64) ** 2, unit='counts'),
            coords={'Qy': sc.array(dims=['Qy'], values=np.asarray(y_edges, dtype=np.float64), unit='1/nm'),
                    'Qz': sc.array(dims=['Qz'], values=np.asarray(z_edges, dtype=np.float64), unit='1/nm')})
    try:
        from importlib.metadata import version
        package_version = version('mcstas_gisans')
    except Exception:
        package_version = 'unknown'
    inputs = list(args.nxs or []) + list(args.filename or [])
    out['provenance'] = sc.DataGroup({
        'cli_command': sc.scalar(' '.join(sys.argv)),
        'input_files_json': sc.scalar(json.dumps({os.path.abspath(f): file_sha256(f) for f in inputs})),
        'wavelength_slice_json': sc.scalar(json.dumps(getattr(args, 'wavelength_slice', None))),
        'experiment_time': sc.scalar(str(getattr(args, 'experiment_time', None))),
        'proton_charge': sc.scalar(str(getattr(args, 'proton_charge', None))),
        'reactor_power': sc.scalar(str(getattr(args, 'reactor_power', None))),
        'source_reference': sc.scalar(str(getattr(args, 'source_reference', None))),
        'background': sc.scalar(str(getattr(args, 'background', None))),
        'mcstas_gisans_version': sc.scalar(package_version),
        'note': sc.scalar("Q maps as plotted by mg_plot: measured data in counts; simulations as rates, or scaled to "
                          "--experiment_time (with Poisson noise and --background) if it was given.")})
    return sc.DataGroup(out)


def save_reduced(path: str, datasets: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]], args: Any) -> None:
    """mg_plot --save_reduced: write reduced_datagroup as scipp HDF5 (load with scipp.io.load_hdf5)."""
    import scipp as sc
    sc.io.save_hdf5(reduced_datagroup(datasets, args), path)
    logger.info(f"Created {path} (reduced Q maps, scipp HDF5)")


def get_joint_samples(args: Any) -> List[Dict[str, Any]]:
    """
    The two samples of a joint figure (--nxs2): the summed measured NeXus files of each sample
    (--nxs, --nxs2) and its simulation (the first and the second --filename), each measurement
    interpreted with the instrument configuration of its own simulation file, each simulation scaled
    with its own experiment time and background (--experiment_time/--background,
    --experiment_time2/--background2). Returns the sample dicts of joint_comparison_figure.
    """
    import copy
    samples = []
    for i, (nxs_files, filename) in enumerate(zip((args.nxs, args.nxs2), args.filename)):
        sample_args = copy.copy(args)
        sample_args.filename, sample_args.label = [filename], None
        sample_args.nxs, sample_args.nxs_label = nxs_files, None
        if i == 1:
            if args.experiment_time2 is not None:
                sample_args.experiment_time = args.experiment_time2
            if args.background2 is not None:
                sample_args.background = args.background2
        (sim,), reference = _load_sim_datasets(sample_args)
        measured, _ = _load_nexus_datasets(sample_args, reference)
        hist = np.sum([d[0] for d in measured], axis=0)
        error = np.sqrt(np.sum([d[1] ** 2 for d in measured], axis=0))
        name = args.sample_labels[i]
        samples.append({'measured': (hist, error, measured[0][2], measured[0][3]), 'simulated': sim[:4],
                        'title': name, 'map_labels': ('measured', 'simulated'),
                        'legend_labels': (f'{name} measured', f'{name} simulated')})
    return samples


def _plot_joint(args: Any) -> None:
    """The joint (two-sample) figure of --nxs2, with or without --split_view."""
    from .plotting_utils import joint_comparison_figure
    samples = get_joint_samples(args)
    if args.intensity_min is not None:
        intensity_min = float(args.intensity_min)
    else:
        intensity_min = 1 if has_exposure(args) else 1e-9
    y_plot_range, z_plot_range, _, _ = get_plot_ranges(
        [s[k] + ('',) for s in samples for k in ('measured', 'simulated')], args.y_plot_range, args.z_plot_range)
    joint_comparison_figure(samples, args.q_min, args.q_max, y_plot_range, z_plot_range,
                            split_view=args.split_view, intensity_min=intensity_min)
    plot_output = '.pdf' if args.pdf else '.png' if args.png else 'show'
    show_or_save(plot_output, args.savename)


def _plot_differences(args: Any, 
                      dataset_index: int, 
                      datasets: List[Any], 
                      all_1d_values: List[np.ndarray], 
                      all_1d_errors: List[np.ndarray], 
                      axes_top: List[plt.Axes], 
                      axes_bottom: plt.Axes, 
                      y_bins: np.ndarray, 
                      y_plot_range: List[float], 
                      z_plot_range: List[float], 
                      line_colors: List[str]) -> None:
    """
    Plot differences between the second and the first dataset (e.g. simulation vs measurement)
    in the extra panel after the dataset panels, and on a secondary axis of the 1D plot.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command line arguments.
    dataset_index : int
        Index of the current dataset.
    datasets : list
        List of all datasets.
    all_1d_values : list of ndarray
        Extracted 1D values for each dataset.
    all_1d_errors : list of ndarray
        Extracted 1D errors for each dataset.
    axes_top : list of Axes
        Axes for the 2D plots.
    axes_bottom : Axes
        Axes for the 1D plots.
    y_bins : ndarray
        Qy bin centers.
    y_plot_range : list of float
        Qy plot range.
    z_plot_range : list of float
        Qz plot range.
    line_colors : list of str
        List of colors for the datasets.
    """
    if args.plot_differences > 0 and dataset_index == 1:
        meas = all_1d_values[0]
        meas_err = all_1d_errors[0]
        sim = all_1d_values[1]
        sim_err = all_1d_errors[1]
        res_err = np.sqrt(meas_err**2 + sim_err**2)

        ax_int = axes_bottom
        ax_rel = ax_int.twinx()

        with np.errstate(divide='ignore', invalid='ignore'):
            if args.plot_differences == 1:
                rel_abs_diff = np.abs(sim - meas) / meas
                ax_rel.plot(y_bins, rel_abs_diff, color='gray', linestyle='dashdot', linewidth=1.5, label='Relative absolute difference')
                ax_rel.set_ylabel("Relative absolute difference")
                ax_rel.set_ylim(0, 1.6)
            if args.plot_differences == 2:
                rel_diff = (sim - meas) / meas
                ax_rel.plot(y_bins, rel_diff, color='gray', linestyle='dashdot', linewidth=1.5, label='Relative difference')
                ax_rel.set_ylabel("Relative difference")
                ax_rel.set_ylim(-1.6, 1.6)
            if args.plot_differences == 3:
                norm_residuals = (sim - meas) / res_err
                ax_rel.plot(y_bins, norm_residuals, color='gray', linestyle='dashdot', linewidth=1.5, label='Normalized residuals')
                ax_rel.set_ylabel("Normalized residuals")
                ax_rel.set_ylim(-20, 20)
        ax_rel.legend(loc='upper right')  # the profile legend is upper left

        plot_2d_axes = axes_top[len(datasets)]  # the extra panel after the dataset panels
        hist_0, hist_error_0, y_edges_0, z_edges_0, _ = datasets[0]
        hist = datasets[1][0]
        hist_error = datasets[1][1]
        y_edges = datasets[1][2]
        z_edges = datasets[1][3]
        if hist.shape != hist_0.shape or not (np.allclose(y_edges, y_edges_0) and np.allclose(z_edges, z_edges_0)):
            sys.exit("--plot_differences: the first two datasets have different Q binning and cannot be compared pixel by pixel.")

        with np.errstate(divide='ignore', invalid='ignore'):
            if args.plot_differences == 1:
                diff2d = np.abs(hist - hist_0) / hist_0
                title_text = 'Relative absolute difference'
            elif args.plot_differences == 2:
                diff2d = (hist - hist_0) / hist_0
                title_text = 'Relative difference'
            elif args.plot_differences == 3:
                res_err_2d = np.sqrt(hist_error**2 + hist_error_0**2)
                diff2d = (hist - hist_0) / res_err_2d
                title_text = 'Normalized residuals'

        cmap = plt.get_cmap('jet')
        cmap.set_bad('k')
        ax = plot_2d_axes
        quadmesh = ax.pcolormesh(y_edges, z_edges, diff2d.T, cmap=cmap)
        fig = ax.figure
        fig.colorbar(quadmesh, ax=ax, orientation='vertical')

        ax.set_xlim(y_plot_range)
        ax.set_ylim(z_plot_range)
        ax.set_xlabel('Qy [1/nm]')
        ax.set_ylabel('Qz [1/nm]')
        ax.set_title(title_text)

def _plot_split_view(args: Any, datasets: List[Any], intensity_min: float, plot_output: str) -> None:
    """
    One 2D map of the first two datasets: the first for Qy < 0, the second for Qy > 0
    (with --nxs: the measurement left, the simulation right), on a common colour scale.
    With --overlay, the 1D Qy slices of both datasets (--q_min..--q_max) below, as wide as the map.
    """
    if len(datasets) != 2:
        sys.exit(f"--split_view needs exactly two datasets, got {len(datasets)}.")
    from .plotting_utils import split_plot_2d
    (hist_left, _, y_edges_left, z_edges_left, label_left), (hist_right, _, y_edges_right, z_edges_right, label_right) = datasets
    y_plot_range, z_plot_range, _, _ = get_plot_ranges(datasets, args.y_plot_range, args.z_plot_range)
    if args.overlay:
        _, (ax, ax_slice) = plt.subplots(2, 1, figsize=(10, 12))
        link_axes([ax], ax_slice)
    else:
        _, ax = plt.subplots(figsize=(10, 8))
    split_plot_2d(hist_left, y_edges_left, z_edges_left, hist_right, y_edges_right, z_edges_right,
                  label_left=label_left, label_right=label_right, ax=ax, intensity_min=intensity_min,
                  y_range=y_plot_range, z_range=z_plot_range, match_horizontal_axes=args.overlay)
    if args.overlay:
        for line_color, (hist, hist_error, y_edges, z_edges, label) in zip(['blue', 'green'], datasets):
            qz_min_index = np.digitize(args.q_min, z_edges) - 1
            qz_max_index = np.digitize(args.q_max, z_edges) - 1
            values, errors, y_bins, z_limits = extract_range_to_1d(hist, hist_error, y_edges, z_edges, [qz_min_index, qz_max_index])
            title_text = f" Qz=[{z_limits[0]:.4f} 1/nm, {z_limits[1]:.4f} 1/nm]"
            plot_q_1d(values, errors, y_bins, 'Qy [1/nm]', color=line_color, title_text=title_text, label=label, ax=ax_slice, limits=y_plot_range, savename=args.savename, output='none')
        for z_limit in z_limits:  # the summed Qz range
            ax.axhline(z_limit, color='magenta', linestyle='--')
        ax_slice.set_ylim(bottom=intensity_min)
        ax_slice.grid()
        ax_slice.legend(loc='upper left')
    plt.tight_layout()
    show_or_save(plot_output, args.savename)

def _setup_main_plot(args: Any, datasets: List[Any]) -> Tuple[Any, Any, Any, Any, str, Any, Any]:
    """Helper to setup the initial plot variables."""
    match_horizontal_axes = False
    ax1, ax2 = None, None
    axes_top, axes_bottom = None, None
    axes_multi2d = None

    if args.dual_plot:
        _, (ax1, ax2) = plt.subplots(2, figsize=(6, 12))
        link_axes([ax1], ax2)  # the Qy axis of the 1D slice follows the map
        plot_output = 'none'
        match_horizontal_axes = True
    else:
        if args.overlay:
            top_row_plot_number = len(datasets) + (1 if args.plot_differences > 0 else 0)
            axes_top, axes_bottom = get_overlay_plot_axes(top_row_plot_number)
        elif args.multi2d:
            n_plots = len(datasets)
            cols = int(np.ceil(np.sqrt(n_plots)))
            rows = int(np.ceil(n_plots / cols))
            fig, axes = plt.subplots(rows, cols, figsize=(8 * cols, 6 * rows), squeeze=False)
            axes_multi2d = axes.flatten()
            for i in range(n_plots, rows * cols):
                fig.delaxes(axes_multi2d[i])
            link_axes(axes_multi2d[:n_plots])  # zooming one map zooms all
            
        if args.pdf:
            plot_output = ".pdf"
        elif args.png:
            plot_output = ".png"
        else:
            plot_output = 'show'

    return match_horizontal_axes, ax1, ax2, axes_top, axes_bottom, plot_output, axes_multi2d

def default_intensity_min(args: Any, has_simulation: bool) -> float:
    """
    Lower end of the logarithmic colour scale when --intensity_min is not given.

    1 for simulations scaled to an experiment time (--experiment_time, counts); half a count when every dataset
    is in counts (measured NeXus data only, or simulations normalised to them with --normalise_to_nxs), so that
    measured maps (lowest non-zero value 1 count, e.g. a TOF wavelength slice) do not start nine decades below;
    1e-9 otherwise (simulated intensities per second).
    """
    if has_exposure(args):
        return 1
    if args.nxs and (not has_simulation or args.normalise_to_nxs):
        return 0.5
    return 1e-9


def print_file_info(filename: str) -> None:
    """mg_plot --info: the metadata of a simulation file (.h5 or .nxs), group by group (the sample script is
    shortened to its first lines)."""
    import scipp as sc
    if filename.endswith('.nxs'):
        from .event_nexus import load_tof_events
        dg = load_tof_events(filename)
    else:
        dg = load_scipp_file(filename)
    logger.info(f"=== {filename}")
    data = dg['data']
    if data.bins is not None:
        logger.info(f"data: TOF events, {int(data.bins.size().sum().value)} events in {data.sizes}, sum of weights "
                    f"{float(data.bins.sum().sum().value):.6g}")
    else:
        logger.info(f"data: detector image {data.sizes}, sum {float(data.sum().value):.6g}")
    for group in ('instrument', 'sample', 'mcpl', 'provenance'):
        if group not in dg:
            continue
        logger.info(f"[{group}]")
        for key, value in dg[group].items():
            text = value.value if isinstance(value, sc.Variable) and value.ndim == 0 else value
            text = text.decode() if isinstance(text, bytes) else str(text)
            if key == 'script_content':
                lines = text.splitlines()
                text = f"({len(lines)} lines) " + ' | '.join(lines[:3])
            unit = f" {value.unit}" if isinstance(value, sc.Variable) and value.unit not in (None, sc.units.dimensionless) else ''
            logger.info(f"  {key}: {text}{unit}")


def main() -> None:
    """
    Main plotting routine.
    
    Parses arguments, loads datasets, and routes to appropriate plotting logic.
    """
    from .plot_cli import create_argparser, parse_args
    from .logs import setup_logging
    setup_logging()
    parser = create_argparser()
    args = parse_args(parser)
    setup_logging(args.verbose)

    if getattr(args, 'info', False):
        for filename in args.filename or []:
            print_file_info(filename)
        return

    # set global font size for axis labels, titles, and tick marks
    plt.rcParams.update({'font.size': args.font_size})

    if args.nxs2 is not None:
        _plot_joint(args)
        return

    if getattr(args, 'compare_fits', None):
        from .fit_compare import compare_fits_figure
        explicit_band = any(option in sys.argv for option in ('-q', '--q_min', '--q_max'))
        compare_fits_figure(args.compare_fits, q_band=(args.q_min, args.q_max) if explicit_band else None,
                            y_plot_range=args.y_plot_range, z_plot_range=args.z_plot_range,
                            intensity_min=float(args.intensity_min) if args.intensity_min is not None else 1.0)
        show_or_save('.pdf' if args.pdf else '.png' if args.png else 'show', args.savename)
        return

    datasets = get_datasets(args)
    if getattr(args, 'save_reduced', None):
        save_reduced(args.save_reduced, datasets, args)
    if args.plot_differences > 0 and (not args.overlay or len(datasets) < 2):
        sys.exit("--plot_differences needs --overlay and at least two datasets (the second is compared with the first).")
    match_horizontal_axes, ax1, ax2, axes_top, axes_bottom, plot_output, axes_multi2d = _setup_main_plot(args, datasets)

    if args.intensity_min is not None:
        intensity_min = float(args.intensity_min)
    else:
        intensity_min = default_intensity_min(args, has_simulation=len(datasets) > len(args.nxs or []))

    if args.split_view:
        _plot_split_view(args, datasets, intensity_min, plot_output)
        return

    if args.overlay:
        y_plot_range, z_plot_range, _, max_value = get_plot_ranges(datasets, args.y_plot_range, args.z_plot_range)
        line_colors = ['blue', 'green', 'orange', 'purple', 'cyan', 'brown']
        all_1d_values = []
        all_1d_errors = []
        for dataset_index, dataset in enumerate(datasets):
            plot_2d_axes = axes_top[dataset_index]
            line_color = line_colors[dataset_index % len(line_colors)]
            hist, hist_error, y_edges, z_edges, label = dataset

            common_maximum = max_value if args.individual_colorbars is False else None

            if plot_2d_axes is not None:
                # a single map spans the row: its colorbar is attached to its right instead of taking
                # its width, so that its Qy axis lines up with the 1D slice below
                log_plot_2d(hist, y_edges, z_edges, label, ax=plot_2d_axes, intensity_min=intensity_min, intensity_max=common_maximum, y_range=y_plot_range, z_range=z_plot_range, savename=args.savename, match_horizontal_axes=len(axes_top) == 1, output='none')

            qz_min_index = np.digitize(args.q_min, z_edges) - 1
            qz_max_index = np.digitize(args.q_max, z_edges) - 1
            values, errors, y_bins, z_limits = extract_range_to_1d(hist, hist_error, y_edges, z_edges, [qz_min_index, qz_max_index])
            all_1d_values.append(values)
            all_1d_errors.append(errors)
            title_text = f" Qz=[{z_limits[0]:.4f} 1/nm, {z_limits[1]:.4f} 1/nm]"
            horizontal_axis_label = 'Qy [1/nm]'
            plot_q_1d(values, errors, y_bins, horizontal_axis_label, color=line_color, title_text=title_text, label=label, ax=axes_bottom, limits=y_plot_range, savename=args.savename, output='none')
            for z_limit in z_limits:  # the summed Qz range
                plot_2d_axes.axhline(z_limit, color='magenta', linestyle='--', label=f'q_z = {z_limit:.3f}')

            _plot_differences(args, dataset_index, datasets, all_1d_values, all_1d_errors, axes_top, axes_bottom, y_bins, y_plot_range, z_plot_range, line_colors)

        axes_bottom.set_ylim(bottom=intensity_min)
        axes_bottom.grid()
        axes_bottom.legend(loc='upper left')
        plt.tight_layout()

        show_or_save(plot_output, args.savename)

    if not args.overlay:
        if args.multi2d:
            y_plot_range, z_plot_range, _, max_value = get_plot_ranges(datasets, args.y_plot_range, args.z_plot_range)
            mappable = None
            for dataset_index, dataset in enumerate(datasets):
                plot_2d_axes = axes_multi2d[dataset_index]
                hist, hist_error, y_edges, z_edges, label = dataset
                common_maximum = max_value if args.individual_colorbars is False else None
                mappable = log_plot_2d(hist, y_edges, z_edges, label, ax=plot_2d_axes, intensity_min=intensity_min, intensity_max=common_maximum, y_range=y_plot_range, z_range=z_plot_range, savename=args.savename, output='none', add_colorbar=args.individual_colorbars)

            plt.tight_layout()
            if not args.individual_colorbars and mappable is not None:
                fig = axes_multi2d[0].figure
                fig.colorbar(mappable, ax=axes_multi2d[:len(datasets)], orientation='vertical', label='Intensity', fraction=0.075, pad=0.03)

            show_or_save(plot_output, args.savename)
        else:
            for dataset_index, (hist, hist_error, y_edges, z_edges, label) in enumerate(datasets):
                # separate figures: one file per dataset, instead of overwriting the same file
                savename = args.savename if len(datasets) == 1 or args.dual_plot else f"{args.savename}_{dataset_index}"
                y_plot_range = args.y_plot_range if args.y_plot_range else [y_edges[0], y_edges[-1]]
                z_plot_range = args.z_plot_range if args.z_plot_range else [z_edges[0], z_edges[-1]]
                log_plot_2d(hist, y_edges, z_edges, '', ax=ax1, intensity_min=intensity_min, y_range=y_plot_range, z_range=z_plot_range, savename=savename, match_horizontal_axes=match_horizontal_axes, output=plot_output)

                qz_min_index_exp = np.digitize(args.q_min, z_edges) - 1
                qz_max_index_exp = np.digitize(args.q_max, z_edges) - 1
                values, errors, y_bins, z_limits = extract_range_to_1d(hist, hist_error, y_edges, z_edges, [qz_min_index_exp, qz_max_index_exp])
                title_text = f" Qz=[{z_limits[0]:.4f}1/nm, {z_limits[1]:.4f}1/nm]"
                horizontal_axis_label = 'Qy [1/nm]'
                plot_q_1d(values, errors, y_bins, horizontal_axis_label, color='blue', title_text=title_text, label=label, ax=ax2, limits=y_plot_range, savename=savename, output=plot_output)

                if ax1 is not None:
                    for z_limit in z_limits:  # the summed Qz range
                        ax1.axhline(z_limit, color='magenta', linestyle='--')

                if ax2 is not None:
                    ax2.grid(True)

    if args.dual_plot:
        plt.tight_layout()  # keeps the axis labels inside the tall figure
        if not args.pdf and not args.png:
            plt.show()
        else:
            if args.pdf:
                filename = f"{args.savename}.pdf"
            elif args.png:
                filename = f"{args.savename}.png"
            plt.savefig(filename, dpi=300)
            logger.info(f"Created {filename}")

if __name__ == '__main__':
    main()
