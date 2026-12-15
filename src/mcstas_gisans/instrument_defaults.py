
"""
Instrument parameters used for data reduction
"""
import argparse
import copy
import json
import logging
import os

logger = logging.getLogger(__name__)


# 't0_monitor_name' is required to enable t0 correction based on McStas TOFLambda monitor
# Wavelength Frame Multiplication requires the following options
#   'wfm_t0_monitor_name'
#   'wfm_virtual_source_distance'

# 'source_reference' (optional): the source strength the McStas model's intensities are normalised to,
# {'proton_current': uA} (spallation sources) or {'reactor_power': MW} (reactor sources); used by --proton_charge and
# --reactor_power of mg_fit and mg_plot (exposure.py). Without it only --experiment_time is available.

# 'detector' property is not required, but if added, it is expected to have
# all properties listed in the default_detector object below

# PLACEHOLDER GEOMETRY (review A-11): 'saga' and 'loki' have no 'detector' entry and get the default 1 m x 1 m
# panel of 256 x 256 pixels (default_detector); their distances are nominal design values. Use them for tests and
# demonstrations, not for a comparison with a measurement. The WFM settings (wfm_*) and the SAGA sub-pulse TOF limits
# (saga_subpulse_tof_limits) are specific to the SAGA McStas model.
instrument_defaults = {
    'saga': {
        'nominal_source_sample_distance' : 55, #[m]
        'sample_detector_distance' : 10, #[m] along the y axis
        'beam_angle' : -0.5, #[deg] beam inclined downwards by 0.5 deg (former beam_declination_angle 0.5)
        'tof_instrument' : True,
        'mcpl_monitor_name' : 'Mcpl_TOF_Lambda',
        't0_monitor_name' : 'Source_TOF_Lambda',
        'wfm_t0_monitor_name' : 'toflambdawfmc',
        'wfm_virtual_source_distance': 8.2, #real source to virtual source distance for WFM mode
    },
    'loki': {
        'nominal_source_sample_distance' : 23.6,
        'sample_detector_distance' : 10, #can be 5-10m
        'tof_instrument' : True,
        'mcpl_monitor_name' : 'Mcpl_TOF_Lambda',
        't0_monitor_name' : 'Source_TOF_Lambda',
    },
    'skadi': {
        'nominal_source_sample_distance' : 38.43,
        'sample_detector_distance' : 12, #can be 4-20m
        'tof_instrument' : True,
        'detector': {
            'size': [1.024, 1.024], #[m]
            'direct_beam_centre_offset': [0.0, 0.0],
            'pixels': [128, 256],
            'resolution': [0.0, 0.0] #fwhm[m]
        }
    },
    'sans2d': { #ISIS TS2, TOF. McStas model ISIS_SANS2d_12m.instr (sans2d_local); detector of the measurements (2019)
        # path length from the moderator face (Commodus_I3 at z=0, t=0 at the proton pulse) to armSample along the
        # beam axis (bent by 1.375 deg in the bender): 3.7 + 9*0.325 + 0.326 + 0.001 + 0.2845 + 11.926 + 0.1 m
        'nominal_source_sample_distance' : 19.2625, #[m]
        'sample_detector_distance' : 11.999, #[m] Rear_Det_Z of runs 60993-61018 (the rear detector moves: check the run)
        'tof_instrument' : True, # no mcpl_monitor_name: no MCPL TOF filtering (use --no_mcpl_filtering)
        't0_monitor_name' : 'Source_TOF_Lambda',
        # the McStas source (Commodus_I3) gives intensities for 1 uA of proton current: --proton_charge (exposure.py)
        'source_reference': {'proton_current': 1.0}, #[uA]
        'detector': { #rear detector: 120 horizontal tubes (8.1 mm pitch) x 512 pixels (1041.4 mm active length), Mantid
            # IDF SANS2D_Definition_Tubes.xml; the 3 mm stagger of the left/right tubes is ignored
            'size': [1.0414, 0.972], #[m]
            # direct beam of run 60993 at y -82.5 mm on the detector (2.6 mm above the centre of its tube, from the
            # wavelength at which the falling beam crosses into the next tube); x from the specular of run 60998 (+1.8 mm)
            'direct_beam_centre_offset': [-0.0018, 0.0825], #[m]
            'pixels': [512, 120],
            # along the tubes (x): <= 8 mm FWHM measured for the SANS2d tube array (Duxbury et al., JINST 9 C12051,
            # 2014); consistent with the direct beam 60993 for the 20 mm source aperture; across: the tube pitch
            'resolution': [0.008, 0.0], #fwhm[m]
            # He-3 tubes (mg_run --detector_efficiency): 8 mm diameter, 15 bar (Duxbury et al. 2014); horizontal tubes
            # along x; inner radius 3.75 mm assumed (0.25 mm wall: not published)
            'he3_efficiency': {'pressure_bar': 15.0, 'tube_radius': 0.00375, 'tube_axis': 'x'},
        },
    },
    'csns_vsans': { #CSNS VSANS (BL14), TOF. McStas model CSNS_VSANS_GISANS.instr (csns_vsans_local), from the CSNS
        # normal-mode model VSANS_Normal_Mode2.5mColli.instr; normal mode 2.2-6.7 AA or frame skipping 2.2-11.3 AA;
        # GISANS mode with four-blade slits (12.114, 20.3131 m and fb3_z from the moderator)
        # distances of the CSNS VSANS data-reduction scripts of Taisen Zuo (CSNS): nominal sample position 22.0 m from
        # the moderator, D3 fixed at 33.5 m from the moderator (sample-D3 11.5 m; the McStas model puts its sample at
        # sample_z = 22.0 m and its D3 monitor at 33.5 m). A sample environment that moves the sample (e.g. +85 mm with
        # the sample changer) changes both: --instrument_nominal_source_sample_distance 22.085
        # --instrument_sample_detector_distance 11.415. Simulations with the McStas model before 2026-12-15 (sample at
        # 22.1077 m): --instrument_nominal_source_sample_distance 22.1077.
        'nominal_source_sample_distance' : 22.0, #[m]
        'sample_detector_distance' : 11.5, #[m] D3 at 33.5 m from the moderator
        'tof_instrument' : True, # no mcpl_monitor_name / t0 monitor: use --no_mcpl_filtering and --no_t0_correction
        # D3 (He-3 tubes): two banks, left and right of the beam, at 11.5 m (Zuo et al., J. Appl. Cryst. 57 (2024) 380),
        # in the layout of the CSNS VSANS data-reduction scripts of Taisen Zuo (CSNS; data_reduce_D3.py): per bank 64 vertical tubes (pitch 8.5 mm) in 4
        # modules of 16 with 2 mm gaps (bank 550 mm wide), 250 pixels of 4 mm (pixel 0 at the bottom, checked on a
        # direct beam); 6.4 mm between the banks (the script's -2 mm shift of the right bank included); module31
        # (tubes 0-63) at -x, module32 at +x (the script's x sign assumed to be the NeXus one: unconfirmed). Pixel
        # numbers of the CSNS files: 1311000001 + tube * 250 + pixel (module31), 1321000001 + ... (module32).
        # direct_beam_centre_offset: the centre of the two banks relative to the beam, from the script's default beam
        # centre (tube 66, pixel 124: x +24.45 mm, y -2 mm in the array); it is a per-run value (fits of direct beams
        # gave tube ~65.7, pixel ~124.4). 8 mm FWHM along the tubes.
        'detector': {
            'direct_beam_centre_offset': [-0.02445, 0.002], #[m]
            'pixels': [64, 250],
            'pixel_size': [0.0085, 0.004], #[m]
            'modules': [4, 1],
            'module_gap': [0.002, 0.0], #[m]
            'resolution': [0.0, 0.008], #fwhm[m]
            # He-3 tubes (mg_run --detector_efficiency): the values of Taisen Zuo's efficiency calculation (20 bar,
            # inner radius 3.6 mm, aluminium windows 0.97^4; his pressure unit, atm or bar, is unconfirmed: 1.3 %)
            'he3_efficiency': {'pressure_bar': 20.0, 'tube_radius': 0.0036, 'tube_axis': 'y', 'wall_transmission': 0.885},
            'banks': {
                'module31': {'centre': [-0.2782, 0.0], 'first_detector_number': 1311000001},
                'module32': {'centre': [0.2782, 0.0], 'first_detector_number': 1321000001},
            },
        },
    },
    'd22': { #ILL
        'nominal_source_sample_distance' : 61.28, #approximate value, but it is not really used
        'sample_detector_distance' : 17.6,

        'tof_instrument' : False,
        't0_monitor_name' : 'Source_TOF_Lambda',
        'detector': {
            'size': [1.024, 1.024], #[m]
            'direct_beam_centre_offset': [0.0, 0.0], #[m]
            'pixels': [128, 256],
            # FWHM [m]; along the tubes (y) 7 mm from four measured direct beams (2026-10-13: individual best values
            # 6-8.5 mm, mg_beam_centre_correction --profile_resolutions); earlier 4 mm (one pixel) was too narrow
            'resolution': [0.0, 0.007],
            # He-3 tubes (mg_run --detector_efficiency): 128 Reuter-Stokes tubes, 8 mm diameter, 8 mm pitch (ILL D22
            # pages), 15 bar (ILL); inner radius 3.75 mm assumed (0.25 mm wall: not published)
            'he3_efficiency': {'pressure_bar': 15.0, 'tube_radius': 0.00375, 'tube_axis': 'y'},
        },
    }
}

default_detector = {
    'size': [1.024, 1.024], #[m]
    'direct_beam_centre_offset': [0.0, 0.0],
    'pixels': [256, 256],
    'resolution': [0.0, 0.0] #fwhm[m]
}

#required keys in the instrument_defaults to enable WFM(wavelength frame multiplication) mode
required_keys_for_wfm = ['wfm_t0_monitor_name', 'wfm_virtual_source_distance']

# temporary hard-coded sub-pulse tof limits for the SAGA instrument
saga_subpulse_tof_limits = [
    [10200, 12000],
    [12000, 14300],
    [14300, 16100],
    [16100, 18000]
]

def get_saga_subpulse_tof_limits(wavelength):
    """
    Get hard-coded TOF limits of a WFM sub-pulse in between the WFM choppers
    for the SAGA instrument, depending on the wavelength
    """
    if wavelength < 5.15:
        subpulse_id = 0
    elif wavelength < 6.15:
        subpulse_id = 1
    elif wavelength < 7.1:
        subpulse_id = 2
    else:
        subpulse_id = 3

    return saga_subpulse_tof_limits[subpulse_id]


_initial_instrument_defaults = copy.deepcopy(instrument_defaults)

def reset_instrument_defaults():
    """Reset instrument_defaults dictionary to original initial values."""
    global instrument_defaults
    instrument_defaults.clear()
    for k, v in copy.deepcopy(_initial_instrument_defaults).items():
        instrument_defaults[k] = v

# CLI override flags (without prefix) -> instrument parameter keys. Detector keys live in params['detector'].
_OVERRIDE_KEYS = {
    'nominal_source_sample_distance': 'nominal_source_sample_distance',
    'sample_detector_distance': 'sample_detector_distance',
    't0_monitor_name': 't0_monitor_name',
    'wfm_t0_monitor_name': 'wfm_t0_monitor_name',
    'wfm_virtual_source_distance': 'wfm_virtual_source_distance',
    'beam_angle': 'beam_angle',
    'wavelength_table': 'wavelength_table',
}
_DETECTOR_OVERRIDE_KEYS = {
    'detector_size': 'size',
    'detector_centre_offset': 'direct_beam_centre_offset',
    'detector_pixels': 'pixels',
    'detector_resolution': 'resolution',
}


REQUIRED_INSTRUMENT_KEYS = ('nominal_source_sample_distance', 'sample_detector_distance', 'tof_instrument')


def instrument_argument(value: str) -> str:
    """argparse type of -i/--instrument: a built-in instrument name (any case) or an instrument definition file
    (NAME.json, returned as an absolute path)."""
    if value.lower() in instrument_defaults:
        return value.lower()
    if value.lower().endswith('.json'):
        if not os.path.isfile(value):
            raise argparse.ArgumentTypeError(f"instrument definition file {value} not found")
        return os.path.abspath(value)
    raise argparse.ArgumentTypeError(f"unknown instrument '{value}': give a built-in instrument "
                                     f"({', '.join(instrument_defaults)}) or an instrument definition file NAME.json")


def load_instrument_file(path: str) -> dict:
    """
    An instrument definition from a JSON file: the keys of an entry of instrument_defaults (at least
    nominal_source_sample_distance, sample_detector_distance, tof_instrument; a 'detector' in one of the forms of
    geometry.py), plus optionally "name" (default: the file name without .json). A relative 'nexus_geometry' path is
    relative to the JSON file.
    """
    with open(path) as f:
        try:
            definition = json.load(f)
        except json.JSONDecodeError as error:
            raise ValueError(f"instrument definition file {path}: not valid JSON ({error})") from None
    if not isinstance(definition, dict):
        raise ValueError(f"instrument definition file {path}: expected a JSON object with the instrument parameters")
    missing = [key for key in REQUIRED_INSTRUMENT_KEYS if key not in definition]
    if missing:
        raise ValueError(f"instrument definition file {path}: missing {missing}")
    name = definition.pop('name', os.path.splitext(os.path.basename(path))[0])
    detector = definition.get('detector')
    if isinstance(definition.get('wavelength_table'), str):
        definition['wavelength_table'] = os.path.join(os.path.dirname(os.path.abspath(path)), definition['wavelength_table'])
    if isinstance(detector, dict) and isinstance(detector.get('nexus_geometry'), str):
        detector['nexus_geometry'] = os.path.join(os.path.dirname(os.path.abspath(path)), detector['nexus_geometry'])
    definition['definition_file'] = os.path.abspath(path)
    return name, definition


def resolve_instrument_parameters(instrument_name, args=None, prefix='instrument_', base=None):
    """
    Return a NEW, fully resolved instrument parameter dict: the built-in defaults of
    `instrument_name` (or a copy of `base`, e.g. parameters stored in a simulation
    output file) with any command line overrides `--<prefix><key>` applied.
    The module-level instrument_defaults are never modified.
    """
    if base is None:
        if str(instrument_name).lower().endswith('.json'):
            instrument_name, base = load_instrument_file(instrument_name)
        elif instrument_name not in instrument_defaults:
            raise KeyError(f"Unknown instrument '{instrument_name}'. Available: {list(instrument_defaults)}")
        else:
            base = instrument_defaults[instrument_name]
    params = copy.deepcopy(base)
    params.setdefault('detector', copy.deepcopy(default_detector))
    if args is not None:
        for flag, key in _OVERRIDE_KEYS.items():
            value = getattr(args, prefix + flag, None)
            if value is not None:
                params[key] = value
        tof = getattr(args, prefix + 'tof_instrument', None)
        if tof is not None:
            params['tof_instrument'] = (tof == 'true')
        if prefix == 'instrument_' and getattr(args, 'detector_efficiency', False):
            params['detector_efficiency'] = True
        for flag, key in _DETECTOR_OVERRIDE_KEYS.items():
            value = getattr(args, prefix + flag, None)
            if value is None:
                continue
            detector = params['detector']
            if ('banks' in detector or 'nexus_geometry' in detector) and key in ('size', 'pixels'):
                raise ValueError(f"--{prefix}{flag} changes the single detector panel; this detector has banks: change "
                                 "them in an instrument definition file (-i NAME.json)")
            detector[key] = list(value)
            if key == 'resolution':   # the resolution of every bank
                banks = detector.get('banks') or []
                for bank in (banks.values() if isinstance(banks, dict) else banks):
                    bank.pop('resolution', None)
    params['name'] = instrument_name
    if args is not None:
        _check_detector_centre_json(args, prefix, params)
    return params


_WARNED_JSON = set()


def _check_detector_centre_json(args, prefix, params):
    """Warn (once per file and option) if a --<prefix>detector_centre_offset FILE.json was found with another geometry."""
    files = getattr(args, '_detector_centre_json', None) or {}
    entry = files.get(prefix + 'detector_centre_offset')
    if entry is None or (entry[0], prefix) in _WARNED_JSON:
        return
    from .cli_common import detector_centre_json_warnings
    differences = detector_centre_json_warnings(entry[1], params, getattr(args, 'sample_orientation', None))
    if differences:
        _WARNED_JSON.add((entry[0], prefix))
        logger.warning(f"WARNING: the detector centre offset of {entry[0]} was found with another geometry than this run's:\n  "
                    + "\n  ".join(differences) + "\n  Find the offset again with mg_beam_centre_correction for this geometry.")


def set_instrument_parameters(args, instrument_name=None):
    """
    Resolve the instrument parameters of the selected instrument with the command line
    overrides, store them as args.instrument_params (the single source of instrument
    parameters for the rest of the run) and return them.
    """
    instr_name = (getattr(args, 'instrument', None) if args is not None else None) or instrument_name or 'd22'
    params = resolve_instrument_parameters(instr_name, args)
    if args is not None:
        args.instrument_params = params
    return params


def get_instrument_parameters(args):
    """Resolved instrument parameters of a run (args.instrument_params), resolving them if needed."""
    params = getattr(args, 'instrument_params', None)
    return params if params is not None else set_instrument_parameters(args)


def get_nxs_instrument_parameters(args, default_instr_name='d22', base=None):
    """
    Instrument parameters for interpreting measured NeXus data: `base` (e.g. the
    parameters of the simulation being compared, if it is the same instrument) or the
    built-in defaults, with the --nxs_instrument_* overrides applied. Returns a new dict.
    """
    instr_name = getattr(args, 'nxs_instrument_name', None) if args is not None else None
    if instr_name is None:
        instr_name = default_instr_name
    elif base is not None and base.get('name') != instr_name:
        base = None
    return resolve_instrument_parameters(instr_name, args, prefix='nxs_instrument_', base=base)
