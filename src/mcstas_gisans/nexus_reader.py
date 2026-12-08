
"""
Read measured detector data from NeXus files: the 2D detector image of D22 (ILL) files (hard-coded paths), the
time-of-flight events/histograms of the rear detector of raw ISIS SANS2D files, and the time-of-flight histograms of
CSNS files (VSANS).

The readers only read (review C-06): counts, the pixel numbers of the file and the run metadata. Placing the pixels
(Detector.flat_index_of), the rotation into the sample frame and Q (Instrument.image_in_sample_frame, the scipp graph)
belong to the shared code, the same for measured and simulated data.
"""

import logging
import h5py
import numpy as np

logger = logging.getLogger(__name__)


# Hard-coded HDF5 paths tried (in order) for the detector data when no
# explicit --nxs_data_path is given.
DEFAULT_NEXUS_DATA_PATHS = ('entry0/D22/Detector 1/data1', 'entry0/data1/MultiDetector1_data')

# NXentry field holding the measurement duration in seconds. 'duration' is
# the standard NeXus field name (NXentry base class); 'time' is an
# ILL-specific alias observed to hold the same value in practice.
DURATION_FIELD_CANDIDATES = ('entry0/duration', 'entry0/time', 'raw_data_1/duration')

# Raw ISIS SANS2D NeXus files (the TOF histograms of the tube detectors). The spectra of detector_1/counts
# (periods, spectra, TOF bins) are those of the detector IDs in isis_vms_compat/UDET after the first
# SANS2D_MONITOR_SPECTRA entries (the monitors). Detector ID = d g tt ppp (decimal digits): d = 1 rear / 2 front
# detector, g = board 1-5, tt = tube 0-23 on the board, ppp = pixel 0-511 along the tube (+x). The rear detector
# (Mantid IDF SANS2D_Definition_Tubes.xml) has 120 horizontal tubes at 8.1 mm vertical pitch: the even tt are the
# "left" tubes and the odd tt the "right" ones, interleaved from the bottom, so the tube row (+y) is
# 2 * ((g - 1) * 12 + tt // 2) + tt % 2 (the 3 mm horizontal stagger of the left/right tubes is ignored).
SANS2D_BEAMLINE = 'SANS2D'
SANS2D_MONITOR_SPECTRA = 8
SANS2D_REAR_DETECTOR_PIXELS = (512, 120)
NXS_FORMATS = ('auto', 'image', 'isis_sans2d', 'csns')
TOF_NXS_FORMATS = ('isis_sans2d', 'csns')

def read_nexus_raw(filepath, data_path=None):
    """
    Read the raw 2D detector image [ix, iy] (first frame) from a NeXus file.

    Parameters
    ----------
    filepath : str
        Path to the NeXus file.
    data_path : str, optional
        Explicit HDF5 path to the detector data inside the NeXus file. If not
        given, DEFAULT_NEXUS_DATA_PATHS are tried in order.
    """
    with h5py.File(filepath, 'r') as file:
        if data_path is not None:
            if data_path not in file:
                raise KeyError(f"Could not find detector data at the given --nxs_data_path '{data_path}' in NeXus file {filepath}")
            detector_data = file[data_path][:]
        else:
            for candidate_path in DEFAULT_NEXUS_DATA_PATHS:
                if candidate_path in file:
                    detector_data = file[candidate_path][:]
                    break
            else:
                raise KeyError(f"Could not find detector data in NeXus file {filepath} at any of the default paths {DEFAULT_NEXUS_DATA_PATHS}. Use --nxs_data_path to specify the correct HDF5 path.")
    data = np.asarray(detector_data, dtype=np.float64)
    if data.ndim == 2:
        return data
    if data.ndim == 3:
        if data.shape[2] != 1:
            logger.warning(f"WARNING: the detector data in {filepath} has {data.shape[2]} frames/time channels; they are summed.")
        return data.sum(axis=2)
    raise ValueError(f"Unsupported detector data shape {data.shape} in {filepath}: a 2D pixel image [x, y] "
                     f"(optionally with a third frame/time-channel axis) is expected.")


def read_nexus_duration(filepath):
    """
    Read the measurement duration in seconds from a NeXus file, if present.

    Checks DURATION_FIELD_CANDIDATES in order and returns the first match.

    Returns
    -------
    float or None
        The measurement duration in seconds, or None if no known duration
        field is present in the file.
    """
    with h5py.File(filepath, 'r') as file:
        for field in DURATION_FIELD_CANDIDATES:
            if field in file:
                return float(np.asarray(file[field][()]).flatten()[0])
    return None

def warn_if_duration_mismatch(nxs_paths, experiment_time, relative_tolerance=0.01, label="NeXus"):
    """
    Weak, non-blocking sanity check: if every given NeXus file reports a
    measurement duration, compare their sum against experiment_time and
    print a warning (without raising) if they disagree by more than
    relative_tolerance. Silently does nothing if experiment_time is None,
    or if any file is missing a duration field.

    Parameters
    ----------
    nxs_paths : list of str
        Paths to the NeXus file(s); their durations are summed before comparing.
    experiment_time : float or None
        The --experiment_time value provided by the user, in seconds.
    relative_tolerance : float, optional
        Fractional difference above which a warning is printed (default: 0.01, i.e. 1%).
    label : str, optional
        Text identifying the file(s) in the warning message.
    """
    if experiment_time is None:
        return
    durations = [read_nexus_duration(p) for p in nxs_paths]
    if any(d is None for d in durations):
        return
    total_duration = sum(durations)
    if total_duration <= 0:
        return
    relative_diff = abs(total_duration - experiment_time) / total_duration
    if relative_diff > relative_tolerance:
        logger.warning(f"WARNING: {label} report a total measurement duration of {total_duration:.1f}s "
            f"(from the NeXus file's duration/time field), but --experiment_time was set to "
            f"{experiment_time:.1f}s ({relative_diff*100:.1f}% difference). This does not stop "
            f"execution, but double-check --experiment_time matches the actual measurement.")


def _first_value(dataset):
    """The first element of an HDF5 dataset (scalar or 1-element array), bytes decoded to str."""
    value = np.asarray(dataset[()]).flatten()[0]
    return value.decode() if isinstance(value, bytes) else value


def is_isis_sans2d_raw(filepath):
    """Whether filepath is a raw ISIS SANS2D NeXus file (raw_data_1/beamline is 'SANS2D')."""
    with h5py.File(filepath, 'r') as file:
        if 'raw_data_1/beamline' not in file:
            return False
        return str(_first_value(file['raw_data_1/beamline'])).strip().upper() == SANS2D_BEAMLINE


def get_nxs_format(filepath, nxs_format='auto'):
    """
    The format of a measured NeXus file (--nxs_format): 'image' (a 2D detector image, e.g. D22), 'isis_sans2d' (raw
    ISIS SANS2D TOF events/histograms) or 'csns' (CSNS TOF histograms, csns/instrument/module*); 'auto' recognises
    raw SANS2D files by raw_data_1/beamline and CSNS files by csns/instrument.
    """
    if nxs_format not in NXS_FORMATS:
        raise ValueError(f"Unknown NeXus format '{nxs_format}', expected one of {NXS_FORMATS}.")
    if nxs_format != 'auto':
        return nxs_format
    if is_isis_sans2d_raw(filepath):
        return 'isis_sans2d'
    with h5py.File(filepath, 'r') as file:
        return 'csns' if 'csns/instrument' in file else 'image'


def sans2d_rear_pixel_row(detector_ids):
    """The pixel along the tube (+x) and the tube row from the bottom (+y) of SANS2D rear-detector IDs."""
    detector_ids = np.asarray(detector_ids)
    board, tube, pixel = (detector_ids // 100000) % 10, (detector_ids // 1000) % 100, detector_ids % 1000
    return pixel, 2 * ((board - 1) * 12 + tube // 2) + tube % 2


#: selog entries of the SANS2D raw files returned by read_sans2d (first value of value_log, in the unit of the file)
SANS2D_LOGS = ('Rear_Det_Z', 'Rear_Det_X', 'Front_Det_Z', 'Front_Det_X', 'Front_Det_Rot', 'Ry')


def read_sans2d(filepath):
    """
    Read a raw ISIS SANS2D NeXus file with scippnexus (review A-07): a scipp DataGroup with

    - ``data``: the detection events of the rear detector in the in-memory form of the TOF events of mg_run
      (event_nexus.tof_events): binned by detector_number (= ix * 120 + iy, the [ix, iy] layout of read_sans2d_raw),
      events with weight 1, ``tof`` [s] (event_time_offset: time since the proton pulse) and ``event_time_zero``
      (the pulse time); the ``position`` coordinate is NaN (the file has no geometry: the caller attaches the pixel
      positions of the instrument, Detector.get_pixel_positions);
    - ``monitors``: the monitor histograms (``monitor_1`` ... ``monitor_8``, counts per time_of_flight bin);
    - ``proton_charge`` [uAh] (total), ``proton_charge_per_pulse`` (framelog, per pulse time), ``good_frames``,
      ``duration`` [s] (where present in the file);
    - ``logs``: the first values of the selog entries SANS2D_LOGS (detector positions [mm], sample angle Ry [deg]).

    The geometry (pixel positions) is not in the raw file; the 3 mm stagger of the left/right tubes is ignored (as in
    the simulation, whose detector is a regular grid).
    """
    import scipp as sc
    import scippnexus as snx
    with snx.File(filepath) as f:
        raw = f['raw_data_1']
        if 'detector_1_events' not in raw:
            raise KeyError(f"{filepath} has no event data (raw_data_1/detector_1_events).")
        pulses = raw['detector_1_events'][()]
        out = {'monitors': sc.DataGroup({name: raw[name][()]['data'] for name in sorted(raw.keys())
                                         if name.startswith('monitor_') and name[len('monitor_'):].isdigit()})}
        for name, path in (('proton_charge', 'proton_charge'), ('proton_charge_per_pulse', 'framelog/proton_charge'),
                           ('good_frames', 'good_frames'), ('duration', 'duration')):
            if path in raw:
                value = raw[path][()]
                out[name] = value.squeeze() if isinstance(value, sc.Variable) and value.ndim > 0 and value.size == 1 else value
        logs = {}
        for name in SANS2D_LOGS:
            if f'selog/{name}/value_log' in raw:
                log = raw[f'selog/{name}/value_log'][()]
                values = log.data if isinstance(log, sc.DataArray) else log
                logs[name] = values[values.dims[0], 0].copy() if values.ndim else values
        out['logs'] = sc.DataGroup(logs)
    with h5py.File(filepath, 'r') as file:
        raw = file['raw_data_1']
        spectra = np.asarray(raw['detector_1/spectrum_index'][()])
        detector_ids = np.asarray(raw['isis_vms_compat/UDET'][SANS2D_MONITOR_SPECTRA:SANS2D_MONITOR_SPECTRA + len(spectra)])
    # one flat list of events, each with its pulse time
    pulses.bins.coords['event_time_zero'] = sc.bins_like(pulses, pulses.coords['event_time_zero'])
    events = pulses.bins.concat().value
    event_spectra = events.coords['event_id'].values
    tof = np.asarray(events.coords['event_time_offset'].values, dtype=np.float64) * _TOF_UNIT_TO_SECONDS[
        str(events.coords['event_time_offset'].unit)]
    order = np.argsort(spectra)
    index = order[np.minimum(np.searchsorted(spectra[order], event_spectra), len(spectra) - 1)]
    if np.any(spectra[index] != event_spectra):
        raise ValueError(f"{filepath}: events of spectra that are not in detector_1/spectrum_index.")
    ids = detector_ids[index]
    rear = ids // 1000000 == 1
    pixel, row = sans2d_rear_pixel_row(ids[rear])
    n_x, n_y = SANS2D_REAR_DETECTOR_PIXELS
    from .event_nexus import tof_events
    positions = np.full((n_x * n_y, 3), np.nan)
    out['data'] = tof_events((pixel * n_y + row).astype(np.int32), tof[rear], None, positions,
                             event_time_zero=sc.array(dims=['event'], values=events.coords['event_time_zero'].values[rear],
                                                      unit=events.coords['event_time_zero'].unit))
    return sc.DataGroup(out)


#: the factor of the TOF units of raw files to seconds (as numpy: float64 value x factor, the conversion of the
#: reader before scippnexus, so that the TOF of the events are bit-identical)
_TOF_UNIT_TO_SECONDS = {'µs': 1e-6, 'us': 1e-6, 'ns': 1e-9, 'ms': 1e-3, 's': 1.0}


def read_sans2d_events(filepath):
    """
    The rear-detector detection events of a raw ISIS SANS2D NeXus file (read_sans2d(...)['data']): the in-memory form
    of the TOF events of mg_run (event_nexus.tof_events), binned by detector_number (= ix * 120 + iy, the [ix, iy]
    layout of read_sans2d_raw), events with weight 1, tof [s] and event_time_zero.

    The ``position`` coordinate is NaN: attach the pixel positions of the instrument (Detector.get_pixel_positions).
    """
    return read_sans2d(filepath)['data']


def read_sans2d_tof_counts(filepath):
    """
    The rear-detector counts per (pixel, TOF bin) of a raw ISIS SANS2D NeXus file, from the detection EVENTS (the
    reader of mg_plot, read_sans2d) binned into the TOF bins of the file's histograms (detector_1/time_of_flight); the
    input of the TOF comparison of mg_fit (review A-03). The same dict as read_sans2d_raw, which reads the histograms
    of the data acquisition instead: those leave the last TOF bin (up to the end of the frame) empty, and they bin the
    event times before the random shift within the 5 us event-time bins (event_time_offset_shift = 'random'), so
    events near a bin edge can be in the neighbouring bin. Bins are half-open [t_i, t_i+1), as in scipp.
    """
    import scipp as sc
    dg = read_sans2d(filepath)
    with h5py.File(filepath, 'r') as file:
        raw = file['raw_data_1']
        tof_edges = np.asarray(raw['detector_1/time_of_flight'][()], dtype=np.float64) * 1e-6  # us -> s
        title = str(_first_value(raw['title'])) if 'title' in raw else ''
        optional = lambda path: float(_first_value(raw[path])) if path in raw else None
        duration = optional('duration')
        proton_charge = optional('proton_charge')
        rear_detector_z = optional('selog/Rear_Det_Z/value_log/value')
    events = dg['data']
    hist = events.hist(tof=sc.array(dims=['tof'], values=tof_edges, unit='s'))
    n_x, n_y = SANS2D_REAR_DETECTOR_PIXELS
    counts = np.rint(hist.values).astype(np.int64).reshape(n_x * n_y, len(tof_edges) - 1)
    return {
        'counts': counts,
        'detector_number': np.arange(n_x * n_y),
        'tof_edges': tof_edges,
        'duration': duration,
        'proton_charge': proton_charge,
        'rear_detector_distance': rear_detector_z * 1e-3 if rear_detector_z is not None else None,  # mm -> m
        'title': title,
    }


def read_sans2d_raw(filepath):
    """
    Read the rear-detector TOF histograms of a raw ISIS SANS2D NeXus file.

    Returns
    -------
    dict
        - ``counts``: int array [pixel, TOF bin] of shape (512 * 120, number of TOF bins) (summed over the periods),
          pixel = ix * 120 + iy with ix along the tubes (+x), iy the tube row from the bottom (+y): the flat pixel
          order of the sans2d detector (Detector.get_pixel_positions).
        - ``detector_number``: the pixel numbers of the rows of counts (0 ... 512 * 120 - 1).
        - ``tof_edges``: TOF bin edges [s] (raw ISIS TOF, from the proton pulse).
        - ``duration``: measurement duration [s] (None if not in the file).
        - ``proton_charge``: [uAh] (None if not in the file).
        - ``rear_detector_distance``: Rear_Det_Z (sample - rear detector distance) [m] (None if not in the file).
        - ``title``: run title (str, '' if not in the file).
    """
    with h5py.File(filepath, 'r') as file:
        if 'raw_data_1/detector_1/counts' not in file or 'raw_data_1/isis_vms_compat/UDET' not in file:
            raise KeyError(f"{filepath} is not a raw ISIS NeXus file with raw_data_1/detector_1/counts and "
                           f"raw_data_1/isis_vms_compat/UDET.")
        raw = file['raw_data_1']
        counts_dataset = raw['detector_1/counts']
        n_spectra = counts_dataset.shape[-2]
        detector_ids = np.asarray(raw['isis_vms_compat/UDET'][SANS2D_MONITOR_SPECTRA:SANS2D_MONITOR_SPECTRA + n_spectra])
        if len(detector_ids) != n_spectra:
            raise ValueError(f"{filepath}: isis_vms_compat/UDET has {len(detector_ids)} detector IDs after the "
                             f"{SANS2D_MONITOR_SPECTRA} monitors, but detector_1/counts has {n_spectra} spectra.")
        rear_spectra = np.flatnonzero(detector_ids // 1000000 == 1)
        # read the (contiguous) range of the rear-detector spectra only
        first, last = int(rear_spectra.min()), int(rear_spectra.max()) + 1
        counts = np.asarray(counts_dataset[..., first:last, :])
        counts = counts.reshape((-1,) + counts.shape[-2:]).sum(axis=0)[rear_spectra - first]
        tof_edges = np.asarray(raw['detector_1/time_of_flight'][()], dtype=np.float64) * 1e-6  # us -> s
        optional = lambda path: float(_first_value(raw[path])) if path in raw else None
        duration = optional('duration')
        proton_charge = optional('proton_charge')
        rear_detector_z = optional('selog/Rear_Det_Z/value_log/value')
        title = str(_first_value(raw['title'])) if 'title' in raw else ''

    if counts.shape[-1] != len(tof_edges) - 1:
        raise ValueError(f"{filepath}: {counts.shape[-1]} TOF bins in detector_1/counts, but "
                         f"{len(tof_edges)} TOF bin edges in detector_1/time_of_flight.")
    pixel, row = sans2d_rear_pixel_row(detector_ids[rear_spectra])
    n_x, n_y = SANS2D_REAR_DETECTOR_PIXELS
    if np.any((pixel < 0) | (pixel >= n_x) | (row < 0) | (row >= n_y)):
        raise ValueError(f"{filepath}: rear-detector IDs outside the {n_x} x {n_y} pixel tube detector.")
    image = np.zeros((n_x * n_y, counts.shape[-1]), dtype=counts.dtype)
    np.add.at(image, pixel * n_y + row, counts)
    return {
        'counts': image,
        'detector_number': np.arange(n_x * n_y),
        'tof_edges': tof_edges,
        'duration': duration,
        'proton_charge': proton_charge,
        'rear_detector_distance': rear_detector_z * 1e-3 if rear_detector_z is not None else None,  # mm -> m
        'title': title,
    }


def read_csns_tof_counts(filepath, modules=None):
    """
    The time-of-flight histograms of the detector modules of a CSNS NeXus file (VSANS, BL14):
    csns/instrument/<module>/histogram_data (rows: the pixels in the order of pixel_id flattened, columns: TOF bins),
    pixel_id, time_of_flight (bin edges [us], the time since T0, not folded).

    Parameters
    ----------
    filepath : str
        Path to the file (detector.nxs of a run).
    modules : list of str, optional
        The modules to read (e.g. the D3 banks ['module31', 'module32']); default: every module with histograms.

    Returns
    -------
    dict
        ``counts`` (int, (pixels, TOF bins), the modules one after the other), ``detector_number`` (the CSNS pixel_id
        of every row), ``tof_edges`` [s] (the same for all modules), ``modules``, ``duration`` [s] (from the start and
        end times, None if absent), ``proton_charge`` (the file's value, None if absent), ``frequency_ratio``
        (csns/Freq_ratio: 2 for frame skipping), ``title`` (the run number).
    """
    from datetime import datetime
    with h5py.File(filepath, 'r') as file:
        if 'csns/instrument' not in file:
            raise KeyError(f"{filepath} is not a CSNS NeXus file (no csns/instrument).")
        instrument = file['csns/instrument']
        available = [name for name in instrument if 'histogram_data' in instrument[name]]
        names = list(modules) if modules else available
        counts, numbers, tof_edges = [], [], None
        for name in names:
            if name not in available:
                raise KeyError(f"{filepath}: no histograms of the module {name} (available: {available})")
            group = instrument[name]
            edges = np.asarray(group['time_of_flight'][()], dtype=np.float64) * 1e-6   # us -> s
            if tof_edges is None:
                tof_edges = edges
            elif len(edges) != len(tof_edges) or not np.array_equal(edges, tof_edges):
                raise ValueError(f"{filepath}: the modules have different time_of_flight bins.")
            hist = np.asarray(group['histogram_data'][()])
            ids = np.asarray(group['pixel_id'][()]).reshape(-1)
            if hist.shape != (len(ids), len(edges) - 1):
                raise ValueError(f"{filepath}: {name}/histogram_data has the shape {hist.shape}, expected (pixels "
                                 f"{len(ids)}, TOF bins {len(edges) - 1}).")
            counts.append(hist.astype(np.int64))
            numbers.append(ids)
        csns = file['csns']
        text = lambda key: (_first_value(csns[key]) if key in csns else None)
        duration = None
        start, end = text('start_time_utc'), text('end_time_utc')
        if start and end:
            try:
                duration = (datetime.fromisoformat(str(end).strip()) - datetime.fromisoformat(str(start).strip())).total_seconds()
            except ValueError:
                duration = None
        proton_charge = float(_first_value(csns['proton_charge'])) if 'proton_charge' in csns else None
        frequency_ratio = float(_first_value(csns['Freq_ratio'])) if 'Freq_ratio' in csns else None
        title = str(text('run_no') or '')
    return {'counts': np.concatenate(counts), 'detector_number': np.concatenate(numbers), 'tof_edges': tof_edges,
            'modules': names, 'duration': duration, 'proton_charge': proton_charge, 'frequency_ratio': frequency_ratio,
            'rear_detector_distance': None, 'title': title}


def read_tof_counts(filepath, nxs_format='auto', modules=None):
    """
    The measured counts per (pixel, TOF bin) of a TOF NeXus file in the common form of the readers: a dict with
    ``counts`` (pixels, TOF bins), ``detector_number`` (the file's pixel numbers of the rows; Detector.flat_index_of
    places them), ``tof_edges`` [s] and the run metadata (duration, proton_charge, rear_detector_distance, title).
    """
    nxs_format = get_nxs_format(filepath, nxs_format)
    if nxs_format == 'isis_sans2d':
        return read_sans2d_tof_counts(filepath)
    if nxs_format == 'csns':
        return read_csns_tof_counts(filepath, modules)
    raise ValueError(f"{filepath}: a TOF comparison needs measured TOF data ({', '.join(TOF_NXS_FORMATS)}), but the file "
                     f"is read as '{nxs_format}' (--nxs_format).")
