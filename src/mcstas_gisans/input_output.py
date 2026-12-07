"""
Read particles from MCPL files (or .dat file)
Read and write Scipp DataArrays from/to HDF5 files
"""

import logging
import numpy as np
import mcpl
from typing import List, Tuple, Any, Dict

from .particle_calculations import get_block_converter

logger = logging.getLogger(__name__)


def print_tof_limits(tof_limits: List[float]) -> None:
    """
    Small utility function to print out TOF limits used for filtering.

    Parameters
    ----------
    tof_limits : List[float]
        A list of two floats representing the minimum and maximum time-of-flight (TOF) limits.
        Use [-inf, inf] for no filtering.
    """
    if tof_limits == [float('-inf'), float('inf')]:
        logger.info("No TOF filtering applied. Processing all particles from the input file.")
    else:
        logger.info(f"Using MCPL input TOF limits: {tof_limits[0]:.3f} - {tof_limits[1]:.3f} [millisecond]")


def get_particles(filename: str, intensity_factor: float, tof_limits: List[float], input_weight_limit: float, use_polarization: bool) -> Tuple[np.ndarray, Any]:
    """
    Read particles from an MCPL file or a .dat file (created with the Virtual_output McStas component).

    In case of an MCPL file, it converts units and applies filtering based on the time (TOF) field
    using the provided limits.

    Parameters
    ----------
    filename : str
        Path to the input particle file (e.g., .mcpl, .mcpl.gz, or .dat).
    intensity_factor : float
        A scaling factor applied to the intensity of the particles.
    tof_limits : List[float]
        A list of two floats representing the minimum and maximum TOF limits in milliseconds.
    input_weight_limit : float
        Minimum weight threshold for particles to be included.
    use_polarization : bool
        If True, includes polarization data when converting particles.

    Returns
    -------
    Tuple[np.ndarray, Any]
        - A NumPy array containing the parsed and converted particle properties.
        - The particle type information extracted from the file (None for .dat files).
    """
    import sys  # Imported locally to keep top-level namespace clean

    logger.info(f'Reading particles from {filename}...')
    print_tof_limits(tof_limits)
    
    mcpl_metadata = None
    if filename.endswith('.mcpl') or filename.endswith('.mcpl.gz'):
        with mcpl.MCPLFile(filename) as myfile:
            # Determine how to convert properties based on particle type
            convert_block, particle_type = get_block_converter(myfile.opt_universalpdgcode)

            # Read and filter particles block by block (numpy arrays), applying limits and intensity scaling
            selected = []
            for block in myfile.particle_blocks:
                weight, time = np.asarray(block.weight), np.asarray(block.time)
                keep = (weight > input_weight_limit) & (tof_limits[0] < time) & (time < tof_limits[1])
                if np.any(keep):
                    selected.append(convert_block(block, intensity_factor, use_polarization)[keep])
            particles = np.concatenate(selected) if selected else np.empty((0, 12 if use_polarization else 9))
            mcpl_metadata = {
                'sourcename': myfile.sourcename,
                'nparticles': myfile.nparticles,
                'comments': myfile.comments
            }
    elif filename.endswith('.dat'): 
        # Handle legacy .dat file type
        particles = np.loadtxt(filename)
        particle_type = None  # .dat files don't carry PDG codes
    else:
        sys.exit("Wrong input file extension. Expected: '.mcpl', '.mcpl.gz' or '.dat'")
        
    # Check if any particles matched the criteria and abort early if none found
    if len(particles) == 0:
        if tof_limits != [float('-inf'), float('inf')]:
            sys.exit(f"No particles found in the input file ({filename}) within the TOF filtering limits: {tof_limits[0]:.3f} - {tof_limits[1]:.3f} [millisecond]!")
        else:
            sys.exit(f"No particles found in the input file {filename}.")
            
    return particles, particle_type, mcpl_metadata



def load_scipp_file(filename: str) -> Any:
    """
    Load the Scipp data (DataGroup or DataArray) of an mg_run/mg_fit output file (.h5, scipp HDF5 format).

    Parameters
    ----------
    filename : str
        Path to the HDF5 file to load.

    Returns
    -------
    Any
        The loaded Scipp object containing the event or histogram data.
    """
    import scipp as sc

    logger.info(f"Loading {filename}...")
    return sc.io.hdf5.load_hdf5(filename)


def file_sha256(path: str) -> str:
    """SHA-256 of a file (cached per path, size and modification time: an mg_fit run hashes its MCPL file once)."""
    import os
    try:
        stat = os.stat(path)
    except OSError:
        return 'unknown'
    return _file_sha256(os.path.abspath(path), stat.st_size, stat.st_mtime_ns)


from functools import lru_cache


@lru_cache(maxsize=8)
def _file_sha256(path: str, size: int, mtime_ns: int) -> str:
    import hashlib
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            digest.update(block)
    return digest.hexdigest()


def _settings_json(args: Any) -> str:
    """The settings fingerprint of mg_fit's continuation (fit_restart.settings_fingerprint) as JSON."""
    import json
    try:
        from .fit_restart import settings_fingerprint
        settings = getattr(args, '_settings', None)  # mg_fit: the fingerprint of its command line
        return json.dumps(settings if settings is not None else settings_fingerprint(args), sort_keys=True, default=str)
    except Exception as error:  # never fail the saving of a result for its provenance
        return f"unavailable: {error!r}"


def save_simulation_results_as_scipp(savename: str, params: Dict[str, Any], result: Dict[str, Any], args: Any, mcpl_metadata: Any = None, chunk_size: int = 1000000) -> None:
    """
    Save the output of a simulation: monochromatic instruments as a scipp DataGroup (.h5: the pixel histogram with
    the instrument, sample, provenance and MCPL metadata), TOF instruments as a NeXus NXevent_data file (.nxs,
    event_nexus.write_tof_events, the same metadata in /entry/mcstas_gisans).
    """
    import h5py
    import os
    import scipp as sc
    import json
    import sys
    import datetime
    import mcpl
    import bornagain

    # Prepare instrument metadata
    inst = params['instrument']
    instrument_metadata = {
        'name': sc.scalar(params['instrument_name']),
        'is_tof_instrument': sc.scalar(inst.is_tof_instrument),
        'detector_centre_offset_x': sc.scalar(inst.detector.direct_beam_centre_offset_x_nexus, unit='m'),
        'detector_centre_offset_y': sc.scalar(inst.detector.direct_beam_centre_offset_y_nexus, unit='m'),
        'alpha_inc_deg': sc.scalar(np.rad2deg(inst.alpha_inc), unit='deg'),
        'beam_angle': sc.scalar(inst.beam_angle, unit='deg'),
        'sample_normal': sc.vector(value=list(inst.detector.sample_normal)),
        'sample_position': sc.vector(value=[0, 0, 0], unit='m'),
        'source_position': sc.vector(value=[0, 0, -inst.nominal_source_sample_distance], unit='m')
    }
    if inst.detector.sample_orientation is not None:   # the shorthand code, for readers of the code only
        instrument_metadata['sample_orientation'] = sc.scalar(inst.detector.sample_orientation)
    if not inst.is_tof_instrument:
        instrument_metadata['wavelength_selected'] = sc.scalar(inst.wavelength_selected if inst.wavelength_selected is not None else 0.0, unit='angstrom')
    # Complete, resolved instrument configuration used for this simulation (defaults + CLI overrides),
    # so that mg_plot / mg_fit can rebuild exactly the same Instrument from the file.
    instrument_metadata['no_gravity'] = sc.scalar(bool(params.get('no_gravity', inst.no_gravity)))
    instrument_metadata['wfm'] = sc.scalar(bool(params.get('wfm', False)))
    if params.get('tof_frame') is not None:  # the simulated TOF is folded into this window (--tof_frame_period)
        instrument_metadata['tof_frame_start'] = sc.scalar(params['tof_frame'][0], unit='s')
        instrument_metadata['tof_frame_period'] = sc.scalar(params['tof_frame'][1], unit='s')
    if params.get('instrument_params') is not None:
        resolved = dict(params['instrument_params'])
        resolved['beam_angle'] = inst.beam_angle
        instrument_metadata['parameters_json'] = sc.scalar(json.dumps(resolved))

    # Prepare sample metadata
    import inspect
    sample_module = params['sample'].get_module()
    try:
        if hasattr(sample_module, '__file__') and sample_module.__file__:
            with open(sample_module.__file__, 'r') as f:
                sample_content = f.read()
        else:
            sample_content = inspect.getsource(sample_module)
    except Exception:
        sample_content = "Could not extract sample source."

    sample_metadata = {
        'name': sc.scalar(args.model),
        'arguments_json': sc.scalar(json.dumps(args.sample_arguments)),
        'script_content': sc.scalar(sample_content)
    }

    # Prepare MCPL metadata
    mcpl_group = None
    if mcpl_metadata:
        mcpl_group = sc.DataGroup({
            'filename': sc.scalar(os.path.abspath(getattr(args, 'filename', 'unknown'))),
            'file_size_bytes': sc.scalar(os.path.getsize(args.filename) if os.path.exists(getattr(args, 'filename', '')) else -1),
            'sourcename': sc.scalar(mcpl_metadata.get('sourcename', '')),
            'nparticles': sc.scalar(mcpl_metadata.get('nparticles', 0)),
            'comments': sc.scalar("\n".join(mcpl_metadata.get('comments', [])))
        })

    # Prepare provenance metadata
    # Try to safely get mcstas_gisans version
    try:
        from importlib.metadata import version as _package_version
        mg_version = _package_version('mcstas_gisans')
    except Exception:
        mg_version = 'unknown'
    try:
        import subprocess
        git_commit = subprocess.run(['git', 'describe', '--always', '--dirty'], cwd=os.path.dirname(os.path.abspath(__file__)),
                                    capture_output=True, text=True, timeout=5).stdout.strip() or 'unknown'
    except Exception:
        git_commit = 'unknown'

    provenance_metadata = {
        'cli_command': sc.scalar(" ".join(sys.argv)),
        # relative paths of the command and of cli_args_json are relative to this directory
        'working_directory': sc.scalar(os.getcwd()),
        # derived arrays (e.g. the raw-pixel mask of mg_fit) are recorded by their type and shape
        'cli_args_json': sc.scalar(json.dumps(vars(args), default=lambda o: f"<{type(o).__name__} {getattr(o, 'shape', '')}>")),
        'random_seed': sc.scalar(str(getattr(args, 'seed', None))),
        'bornagain_version': sc.scalar(str(getattr(bornagain, 'version', 'unknown'))),
        'mcstas_gisans_version': sc.scalar(mg_version),
        'mcstas_gisans_git_commit': sc.scalar(git_commit),
        'mcpl_version': sc.scalar(mcpl.__version__),
        'timestamp': sc.scalar(datetime.datetime.now().isoformat()),
        # review E-10/C-03: the settings that define the result (as compared by mg_fit's continuation), the parallel
        # setup, and a checksum of the input
        'settings_json': sc.scalar(_settings_json(args)),
        'parallel_processes': sc.scalar(str(getattr(args, 'parallel_processes', None))),
        'bornagain_number_of_threads': sc.scalar(str(getattr(args, 'bornagain_number_of_threads', None))),
    }
    if mcpl_group is not None:
        mcpl_group['sha256'] = sc.scalar(file_sha256(getattr(args, 'filename', '')))

    if inst.is_tof_instrument:
        # TOF events: NeXus NXevent_data file (event_nexus; review C-01)
        from .event_nexus import write_tof_events
        temp_files = result['temp_h5_paths']  # a simulation result (run._merge_results), not a chunk result
        # one array per column for all chunks, filled chunk by chunk (no second copy)
        sizes = []
        for tf in temp_files:
            with h5py.File(tf, 'r') as fin:
                sizes.append(fin['detector_id'].shape[0] if 'detector_id' in fin else 0)
        columns = {'detector_id': np.empty(sum(sizes), dtype=np.int32), 'tof': np.empty(sum(sizes)),
                   'weight': np.empty(sum(sizes))}
        start = 0
        try:
            for tf, n in zip(temp_files, sizes):
                if n:
                    with h5py.File(tf, 'r') as fin:
                        for column, values in columns.items():
                            fin[column].read_direct(values, dest_sel=np.s_[start:start + n])
                start += n
        finally:
            for tf in temp_files:
                if os.path.exists(tf):
                    os.remove(tf)
        base = savename[:-3] if savename.endswith('.h5') else (savename[:-4] if savename.endswith('.nxs') else savename)
        final_nxs = f"{base}.nxs"
        metadata = {'instrument': instrument_metadata, 'sample': sample_metadata, 'provenance': provenance_metadata,
                    'mcpl': dict(mcpl_group) if mcpl_group is not None else None}
        write_tof_events(final_nxs, columns['detector_id'], columns['tof'], columns['weight'],
                         inst.detector.get_pixel_positions(inst.sample_detector_distance),
                         inst.nominal_source_sample_distance, str(params['instrument_name']), metadata,
                         sample_name=str(args.model))
        logger.info(f"Created {final_nxs} (NeXus NXevent_data, {len(columns['tof'])} events, sum of weights "
                    f"{float(np.sum(columns['weight'])):.6g})")
        return
    # monochromatic instruments: the pixel histogram as a scipp DataGroup (.h5)
    positions = inst.detector.get_pixel_positions(inst.sample_detector_distance)
    main_data = sc.DataArray(
        data=sc.array(dims=['detector_id'], values=result['pixelHist'].flatten(), variances=result['pixelHistWeightsSquared'].flatten(), unit='counts'),
        coords={'position': sc.vectors(dims=['detector_id'], values=positions, unit='m')}
    )

    # Assemble final DataGroup
    dataset_dict = {
        'data': main_data,
        'instrument': sc.DataGroup(instrument_metadata),
        'sample': sc.DataGroup(sample_metadata),
        'provenance': sc.DataGroup(provenance_metadata)
    }
    if mcpl_group is not None:
        dataset_dict['mcpl'] = mcpl_group

    dataset = sc.DataGroup(dataset_dict)
    
    final_h5 = savename if savename.endswith('.h5') else f"{savename}.h5"
    sc.io.hdf5.save_hdf5(dataset, final_h5)
    logger.info(f"Created {final_h5} (Scipp DataGroup Format)")
    logger.info('%s %s', "Sum intensity in the scipp pixel-histogram: ", np.sum(result['pixelHist']))
