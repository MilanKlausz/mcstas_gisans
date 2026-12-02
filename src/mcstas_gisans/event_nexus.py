"""
Time-of-flight event data in the NeXus layout (review C-01 / A-04b): the event output of mg_run for TOF instruments,
and the common in-memory form of simulated and measured TOF events.

File layout (HDF5, NeXus classes in the NX_class attributes; readable by scippnexus, Mantid and NeXus viewers)::

    /entry                                  NXentry (default)
      /instrument                           NXinstrument, name
        /source                             NXsource: depends_on -> transformations/translation (-L1 along the beam)
        /<detector>                         NXdetector: detector_number, x/y/z_pixel_offset [m] (pixel centres in the
                                            lab frame relative to the sample), depends_on = '.'
          /events                           NXevent_data: event_id (= detector_number of the pixel),
                                            event_time_offset [s] (McStas time since the source pulse, float64),
                                            event_time_zero [ns] (one pulse: [0]), event_index ([0]),
                                            event_weight [counts] (NOT a NeXus field: the McStas weight of the event;
                                            its variance is weight^2). Events are sorted by event_id.
      /sample                               NXsample: name (the BornAgain model)
      /mcstas_gisans                        NXcollection: instrument, sample, provenance, mcpl (NXcollection each):
                                            the configuration needed to rebuild the reduction (as in the scipp .h5
                                            output of monochromatic instruments)

No grazing-incidence NeXus application definition exists; the GISANS geometry (incident angle, sample orientation,
beam angle) is in /entry/mcstas_gisans/instrument, not in invented standard fields.

In memory (the same for simulated and measured TOF events, e.g. nexus_reader.read_sans2d_events): a scipp DataArray
binned along ``detector_number`` with the coordinate ``position`` (vector per pixel), events with the coordinate
``tof`` [s] (time since the pulse) and data = weight with variance weight^2.
"""
from typing import Any, Dict, Optional

import h5py
import numpy as np

DETECTOR_GROUP = 'detector'
_TYPE_ATTRIBUTE = 'mcstas_gisans_type'


def _nx_group(parent, name: str, nx_class: str):
    group = parent.create_group(name)
    group.attrs['NX_class'] = nx_class
    return group


def _write_collection(parent, name: str, values: Dict[str, Any]) -> None:
    """A dict of scipp scalars (and vectors) as an NXcollection of datasets with units."""
    import scipp as sc
    group = _nx_group(parent, name, 'NXcollection')
    for key, value in values.items():
        if isinstance(value, sc.DataGroup):
            _write_collection(group, key, dict(value))
            continue
        if not isinstance(value, sc.Variable):
            value = sc.scalar(value)
        if value.dtype == sc.DType.vector3:
            dataset = group.create_dataset(key, data=np.asarray(value.value, dtype=np.float64))
            dataset.attrs[_TYPE_ATTRIBUTE] = 'vector3'
        elif value.dtype == sc.DType.string:
            dataset = group.create_dataset(key, data=str(value.value), dtype=h5py.string_dtype())
        elif value.dtype == sc.DType.bool:
            dataset = group.create_dataset(key, data=np.bool_(value.value))
            dataset.attrs[_TYPE_ATTRIBUTE] = 'bool'
        else:
            dataset = group.create_dataset(key, data=value.value)
        if value.unit is not None and value.dtype != sc.DType.string:
            dataset.attrs['units'] = str(value.unit)


def _read_collection(group) -> Any:
    import scipp as sc
    values = {}
    for key, item in group.items():
        if isinstance(item, h5py.Group):
            values[key] = _read_collection(item)
            continue
        unit = item.attrs.get('units')
        unit = unit.decode() if isinstance(unit, bytes) else unit
        kind = item.attrs.get(_TYPE_ATTRIBUTE)
        kind = kind.decode() if isinstance(kind, bytes) else kind
        if kind == 'vector3':
            values[key] = sc.vector(np.asarray(item[()], dtype=np.float64), unit=unit)
        elif kind == 'bool':
            values[key] = sc.scalar(bool(item[()]))
        elif h5py.check_string_dtype(item.dtype) is not None:
            raw = item[()]
            values[key] = sc.scalar(raw.decode() if isinstance(raw, bytes) else str(raw))
        else:
            raw = item[()]
            values[key] = sc.scalar(raw.item() if hasattr(raw, 'item') else raw, unit=unit)
    return sc.DataGroup(values)


def write_tof_events(path: str, event_id: np.ndarray, tof: np.ndarray, weight: np.ndarray, positions: np.ndarray,
                     source_sample_distance: float, instrument_name: str, metadata: Dict[str, Any],
                     sample_name: str = '') -> None:
    """
    Write TOF events in the layout of the module docstring.

    Parameters
    ----------
    event_id : int array, the pixel (detector_number, = index into positions) of every event
    tof : float array [s], the time of every event since the source pulse
    weight : float array, the McStas weight of every event
    positions : (number of pixels, 3) [m], pixel centres in the lab frame relative to the sample
    source_sample_distance : L1 [m] (the source is on the beam axis upstream of the sample)
    metadata : {'instrument': {...}, 'sample': {...}, 'provenance': {...}, 'mcpl': {...}} of scipp scalars (or None)
    """
    event_id = np.asarray(event_id)
    order = np.argsort(event_id, kind='stable')
    n_pixels = len(positions)
    if len(event_id) and (event_id.min() < 0 or event_id.max() >= n_pixels):
        raise ValueError("TOF events with a pixel number outside the detector.")
    compression = dict(compression='gzip', compression_opts=4, shuffle=True) if len(event_id) > 0 else {}
    with h5py.File(path, 'w') as f:
        f.attrs['default'] = 'entry'
        f.attrs['creator'] = 'mcstas_gisans'
        entry = _nx_group(f, 'entry', 'NXentry')
        instrument = _nx_group(entry, 'instrument', 'NXinstrument')
        instrument['name'] = instrument_name
        source = _nx_group(instrument, 'source', 'NXsource')
        transformations = _nx_group(source, 'transformations', 'NXtransformations')
        translation = transformations.create_dataset('translation', data=-float(source_sample_distance))
        translation.attrs.update(units='m', transformation_type='translation', vector=[0.0, 0.0, 1.0], depends_on='.')
        source['depends_on'] = 'transformations/translation'
        detector = _nx_group(instrument, DETECTOR_GROUP, 'NXdetector')
        detector['detector_number'] = np.arange(n_pixels, dtype=np.int32)
        for axis, name in enumerate(('x_pixel_offset', 'y_pixel_offset', 'z_pixel_offset')):
            detector.create_dataset(name, data=np.asarray(positions[:, axis], dtype=np.float64)).attrs['units'] = 'm'
        detector['depends_on'] = '.'
        events = _nx_group(detector, 'events', 'NXevent_data')
        events.create_dataset('event_id', data=event_id[order].astype(np.int32), **compression)
        events.create_dataset('event_time_offset', data=np.asarray(tof, dtype=np.float64)[order], **compression).attrs['units'] = 's'
        zero = events.create_dataset('event_time_zero', data=np.zeros(1, dtype=np.int64))
        zero.attrs['units'] = 'ns'
        zero.attrs['start'] = '1970-01-01T00:00:00Z'
        events['event_index'] = np.zeros(1, dtype=np.int64)
        weights = events.create_dataset('event_weight', data=np.asarray(weight, dtype=np.float64)[order], **compression)
        weights.attrs['units'] = 'counts'
        weights.attrs['long_name'] = 'McStas weight of the event (not a NeXus field); its variance is weight^2'
        sample = _nx_group(entry, 'sample', 'NXsample')
        sample['name'] = sample_name
        collection = _nx_group(entry, 'mcstas_gisans', 'NXcollection')
        for name, values in (metadata or {}).items():
            if values is not None:
                _write_collection(collection, name, dict(values))


def is_tof_events_file(path: str) -> bool:
    """Whether the file is a TOF event file of mg_run (this module's layout)."""
    try:
        with h5py.File(path, 'r') as f:
            return f'entry/instrument/{DETECTOR_GROUP}/events/event_weight' in f and 'entry/mcstas_gisans' in f
    except (OSError, KeyError):
        return False


def load_tof_events(path: str) -> Any:
    """
    Read a TOF event file of mg_run: a scipp DataGroup {'data': the in-memory event form of the module docstring
    (binned along detector_number, coordinates position, sample_position, source_position; events with tof [s] and
    weights), 'instrument', 'sample', 'provenance', 'mcpl': the metadata collections}. The detector and the events are
    read with scippnexus (the standard NeXus reader), the event weights from event_weight.
    """
    import scipp as sc
    import scippnexus as snx
    with snx.File(path) as f:
        detector = f[f'entry/instrument/{DETECTOR_GROUP}'][()]
        source = f['entry/instrument/source'][()]
    events = detector['events']
    with h5py.File(path, 'r') as f:
        group = f[f'entry/instrument/{DETECTOR_GROUP}/events']
        event_id = np.asarray(group['event_id'][()])
        weight = np.asarray(group['event_weight'][()], dtype=np.float64)
        metadata = _read_collection(f['entry/mcstas_gisans']) if 'entry/mcstas_gisans' in f else sc.DataGroup({})
    # the events are sorted by event_id in the file, and scippnexus keeps the file order within a pixel: the
    # constituents of the bins are the file's events in order (checked, so that the weights cannot be misassigned)
    constituents = events.bins.constituents
    counts = np.bincount(event_id, minlength=events.sizes['detector_number']) if len(event_id) else np.zeros(events.sizes['detector_number'], dtype=np.int64)
    if (not np.all(np.diff(event_id) >= 0)
            or not np.array_equal(events.bins.size().values, counts)
            or not np.array_equal(constituents['begin'].values, np.concatenate([[0], np.cumsum(counts)[:-1]]))):
        raise ValueError(f"{path}: the events are not sorted by event_id as written by mcstas_gisans.")
    content = constituents['data']
    tof = content.coords['event_time_offset'].to(unit='s', dtype='float64')
    content = sc.DataArray(sc.array(dims=content.dims, values=weight, variances=weight**2, unit='counts'),
                           coords={'tof': tof})
    data = sc.DataArray(
        sc.bins(begin=constituents['begin'], end=constituents['end'], dim=constituents['dim'], data=content),
        coords={'detector_number': events.coords['detector_number']})
    data.coords['position'] = sc.spatial.as_vectors(events.coords['x_pixel_offset'].to(unit='m'),
                                                    events.coords['y_pixel_offset'].to(unit='m'),
                                                    events.coords['z_pixel_offset'].to(unit='m'))
    data.coords['sample_position'] = sc.vector([0.0, 0.0, 0.0], unit='m')
    data.coords['source_position'] = snx.compute_positions(source)['position'].to(unit='m')
    out = {'data': data}
    for name in ('instrument', 'sample', 'provenance', 'mcpl'):
        if name in metadata:
            out[name] = metadata[name]
    return sc.DataGroup(out)


def tof_events(event_id: np.ndarray, tof: np.ndarray, weight: Optional[np.ndarray], positions: np.ndarray,
               **event_coords: Any) -> Any:
    """The in-memory event form (module docstring) from flat arrays: pixel number, tof [s], weight (None: 1), and
    optional further event coordinates (scipp variables with dim 'event', e.g. event_time_zero, the pulse time)."""
    import scipp as sc
    event_id = np.asarray(event_id)
    weight = np.ones(len(event_id)) if weight is None else np.asarray(weight, dtype=np.float64)
    events = sc.DataArray(
        data=sc.array(dims=['event'], values=weight, variances=weight**2, unit='counts'),
        coords={'detector_number': sc.array(dims=['event'], values=event_id.astype(np.int32), unit=None),
                'tof': sc.array(dims=['event'], values=np.asarray(tof, dtype=np.float64), unit='s'), **event_coords})
    n_pixels = len(positions)
    binned = events.group(sc.arange('detector_number', n_pixels, unit=None, dtype='int32'))
    binned.coords['position'] = sc.vectors(dims=['detector_number'], values=np.asarray(positions, dtype=np.float64), unit='m')
    return binned
