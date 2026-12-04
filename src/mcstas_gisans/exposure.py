"""
The exposure of a measurement: how many source neutrons the simulated rates are scaled to (review A-10).

The simulated intensities of mg_run are rates [counts/s] of the McStas model, whose source is normalised to some source
strength (the "reference" of the model: e.g. 1 uA of proton current for the ISIS Commodus_I3 moderator component, or
the reactor power the source parameters were measured at). The expected counts of a measurement are

    counts = rate x intensity_factor x T_eq,

where T_eq [s] is the measurement time at the reference source strength:

- ``--experiment_time T``: T_eq = T (the source at its reference strength during T). This is the default and the way
  to plan a measurement ("what would 3 hours give?").
- ``--proton_charge Q`` (spallation sources; Q in uAh, or ``nxs``: the summed proton charge of the --nxs files):
  T_eq = Q x 3600 / I_ref, with I_ref [uA] the proton current the model is normalised to. The proton charge counts the
  protons on the target, so it follows beam-current changes and beam trips that the measurement time does not. A
  planned measurement can be given as a charge too (e.g. ``--proton_charge 100``).
- ``--reactor_power P`` with ``--experiment_time T`` (reactor sources; P in MW, or ``nxs``: the duration-weighted mean
  of the --nxs files): T_eq = T x P / P_ref, with P_ref [MW] the reactor power the model's source corresponds to.

I_ref / P_ref come from the instrument entry ('source_reference': {'proton_current': uA} or {'reactor_power': MW},
instrument_defaults.py) or from --source_reference. Instruments without a known reference work as before with
--experiment_time only. The intensity factor then only corrects the model (ideally about 1), instead of also carrying
the beam current or the reactor power.

Reading the values from measured files is facility specific (read_proton_charge, read_reactor_power): ISIS raw files
(raw_data_1/proton_charge [uAh]) and ILL files (entry0/reactor_power, in MW although the file's unit attribute says
'Kw').
"""
from typing import Any, Dict, Optional, Sequence

import h5py
import numpy as np

FROM_NXS = 'nxs'
_CHARGE_UNITS = {'uah': 1.0, 'µah': 1.0, 'uamp.hour': 1.0, 'ua.h': 1.0, 'microamp.hour': 1.0, 'mah': 1e3, 'ah': 1e6}


def _scalar(dataset) -> float:
    value = np.asarray(dataset[()]).ravel()
    return float(value[0])


def read_proton_charge(path: str) -> Optional[float]:
    """The proton charge [uAh] of a measured NeXus file, or None if the file has none (known layouts: ISIS raw files
    raw_data_1/proton_charge; any NXentry with a proton_charge field in uAh)."""
    with h5py.File(path, 'r') as f:
        for entry in f.values():
            if isinstance(entry, h5py.Group) and 'proton_charge' in entry and isinstance(entry['proton_charge'], h5py.Dataset):
                dataset = entry['proton_charge']
                unit = dataset.attrs.get('units', b'uAh')
                unit = (unit.decode() if isinstance(unit, bytes) else str(unit)).strip().lower()
                if unit not in _CHARGE_UNITS:
                    raise ValueError(f"{path}: proton_charge in unknown unit '{unit}'.")
                return _scalar(dataset) * _CHARGE_UNITS[unit]
    return None


def read_reactor_power(path: str) -> Optional[float]:
    """The reactor power [MW] of a measured NeXus file, or None (known layout: ILL entry0/reactor_power, whose values
    are in MW although its unit attribute says 'Kw')."""
    with h5py.File(path, 'r') as f:
        if 'entry0/reactor_power' in f:
            return _scalar(f['entry0/reactor_power'])
    return None


def _read_duration(path: str) -> Optional[float]:
    from .nexus_reader import read_nexus_duration
    return read_nexus_duration(path)


def add_exposure_options(parser, group=None) -> None:
    """--proton_charge, --reactor_power and --source_reference (module docstring)."""
    target = group if group is not None else parser
    target.add_argument('--proton_charge', type=str, default=None, metavar='UAH|nxs',
                        help="Spallation sources: scale the simulated rates to this proton charge [uAh] instead of "
                             "--experiment_time, or 'nxs' for the summed proton charge of the --nxs file(s). The model's "
                             "rates are per second at the proton current of the instrument entry (source_reference, e.g. "
                             "1 uA for sans2d) or of --source_reference. A planned measurement can be given as a charge too.")
    target.add_argument('--reactor_power', type=str, default=None, metavar='MW|nxs',
                        help="Reactor sources, with --experiment_time: the reactor power [MW] during the measurement, or "
                             "'nxs' for the mean power of the --nxs file(s) (weighted by their durations); the simulated "
                             "rates are scaled by this power / the power of the model's source (source_reference of the "
                             "instrument entry, or --source_reference).")
    target.add_argument('--source_reference', type=float, default=None, metavar='VALUE',
                        help="The source strength the McStas model is normalised to: the proton current [uA] (with "
                             "--proton_charge) or the reactor power [MW] (with --reactor_power). Default: the instrument "
                             "entry's source_reference.")


def check_exposure_options(args, parser) -> None:
    """Parser errors for inconsistent exposure options."""
    charge, power = getattr(args, 'proton_charge', None), getattr(args, 'reactor_power', None)
    if charge is not None and power is not None:
        parser.error("--proton_charge and --reactor_power describe different sources: give one of them.")
    if charge is not None and getattr(args, 'experiment_time', None):
        parser.error("--proton_charge replaces --experiment_time (the proton charge already says how long the source ran): "
                     "give one of them.")
    if power is not None and not getattr(args, 'experiment_time', None):
        parser.error("--reactor_power scales --experiment_time: give the measurement time with --experiment_time.")
    for option, value in (('--proton_charge', charge), ('--reactor_power', power)):
        if value is not None and value != FROM_NXS:
            try:
                if not float(value) > 0:
                    raise ValueError
            except ValueError:
                parser.error(f"{option} {value}: expected a positive number or '{FROM_NXS}'.")
        if value == FROM_NXS and not getattr(args, 'nxs', None):
            parser.error(f"{option} {FROM_NXS} reads the value from the --nxs file(s): give them with --nxs.")


def has_exposure(args) -> bool:
    """Whether the simulated rates are scaled to counts (--experiment_time or --proton_charge)."""
    return bool(getattr(args, 'experiment_time', None)) or getattr(args, 'proton_charge', None) is not None


def source_reference(args, instrument_params: Dict[str, Any], quantity: str) -> float:
    """The model's reference source strength for 'proton_current' [uA] or 'reactor_power' [MW]."""
    explicit = getattr(args, 'source_reference', None)
    if explicit is not None:
        return float(explicit)
    reference = (instrument_params or {}).get('source_reference')
    if reference is None:  # parameters stored in a simulation file made before source_reference existed
        from .instrument_defaults import instrument_defaults
        reference = instrument_defaults.get((instrument_params or {}).get('name'), {}).get('source_reference')
    reference = reference or {}
    if quantity not in reference:
        option = '--proton_charge' if quantity == 'proton_current' else '--reactor_power'
        unit = 'uA' if quantity == 'proton_current' else 'MW'
        raise ValueError(f"{option}: the instrument '{(instrument_params or {}).get('name')}' does not say which "
                         f"{quantity.replace('_', ' ')} its McStas source is normalised to (source_reference in "
                         f"instrument_defaults.py): give it with --source_reference [{unit}], or use --experiment_time only.")
    return float(reference[quantity])


def equivalent_experiment_time(args, instrument_params: Dict[str, Any], nxs_paths: Optional[Sequence[str]] = None,
                               experiment_time: Optional[float] = None, verbose: bool = True) -> Optional[float]:
    """
    T_eq [s] of the module docstring: the time at the model's reference source strength that the simulated rates are
    multiplied with; experiment_time (default args.experiment_time) when neither --proton_charge nor --reactor_power is
    given (None if there is no exposure at all). nxs_paths: the measured files of 'nxs' (default args.nxs).
    """
    experiment_time = getattr(args, 'experiment_time', None) if experiment_time is None else experiment_time
    charge, power = getattr(args, 'proton_charge', None), getattr(args, 'reactor_power', None)
    if charge is None and power is None:
        return experiment_time
    nxs_paths = getattr(args, 'nxs', None) if nxs_paths is None else nxs_paths
    nxs_paths = [nxs_paths] if isinstance(nxs_paths, str) else list(nxs_paths or [])
    if charge is not None:
        if charge == FROM_NXS:
            values = [read_proton_charge(path) for path in nxs_paths]
            missing = [path for path, value in zip(nxs_paths, values) if value is None]
            if missing:
                raise ValueError(f"--proton_charge {FROM_NXS}: no proton charge in {', '.join(missing)}; give the value [uAh].")
            total, origin = float(np.sum(values)), f"summed from {len(nxs_paths)} --nxs file(s)"
        else:
            total, origin = float(charge), 'given'
        reference = source_reference(args, instrument_params, 'proton_current')
        t_eq = total * 3600.0 / reference
        if verbose:
            print(f"Exposure: proton charge {total:.6g} uAh ({origin}); the model's rates are per second at {reference:g} uA, "
                  f"so the simulated rates are multiplied by {t_eq:.6g} s (= {total:.6g} uAh x 3600 / {reference:g} uA).")
        return t_eq
    if power == FROM_NXS:
        values = [read_reactor_power(path) for path in nxs_paths]
        durations = [_read_duration(path) for path in nxs_paths]
        missing = [path for path, value in zip(nxs_paths, values) if value is None]
        if missing:
            raise ValueError(f"--reactor_power {FROM_NXS}: no reactor power in {', '.join(missing)}; give the value [MW].")
        weights = [d if d else 1.0 for d in durations]
        mean_power, origin = float(np.average(values, weights=weights)), f"mean of {len(nxs_paths)} --nxs file(s)"
    else:
        mean_power, origin = float(power), 'given'
    reference = source_reference(args, instrument_params, 'reactor_power')
    t_eq = experiment_time * mean_power / reference
    if verbose:
        print(f"Exposure: {experiment_time:g} s at a reactor power of {mean_power:.4g} MW ({origin}); the model's source "
              f"corresponds to {reference:g} MW, so the simulated rates are multiplied by {t_eq:.6g} s.")
    return t_eq
