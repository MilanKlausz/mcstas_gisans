"""
One evaluation of mg_fit: the simulation of a parameter point (or of several points together) and its comparison with the measured data (detector image or wavelength slices). (Split from fit.py, review D-01.)
"""
import logging
import copy
import numpy as np
import os
from typing import Any, Dict, List, Optional, Tuple
from .experiment_time import upscale_simple
from .fit_loss import (_warn_if_mc_uncertainty_large, background_entries, calculate_fitness, combine_slice_metrics, fit_flat_background, has_qz_band, loss_keys, qz_band_profile)
from .fit_plots import format_parameter_label, profile_plot_data, save_comparison_plot
from .fit_summary import convert_val
from .hardware import default_process_count
from .masking import apply_mask
from .parameters import pack_parameters
from .run import process_batch_parallelly, process_particles_parallelly, simulate_in_this_process

logger = logging.getLogger(__name__)


def simulation_params(grid_point: Dict[str, Any], args: Any, particle_type: str) -> Dict[str, Any]:
    """The simulation parameters (pack_parameters) of a grid point: --sample_arguments with the grid point's values."""
    sample_args_dict = {}
    if args.sample_arguments:
        for pair in args.sample_arguments.split(';'):
            if '=' in pair:
                k, v = pair.split('=', 1)
                sample_args_dict[k.strip()] = convert_val(v.strip())

    for k, v in grid_point.items():
        sample_args_dict[k] = v

    args.sample_arguments = ';'.join(f"{k}={v}" for k, v in sample_args_dict.items())
    params = pack_parameters(args, particle_type)
    if getattr(args, 'tof_slices', None):
        params['tof_bin_edges'] = args.tof_bin_edges  # (pixel, TOF bin) histograms instead of events
    return params



def simulate_points(grid_points: List[Dict[str, Any]], args: Any, particles: Any, particle_type: str) -> List[Dict[str, Any]]:
    """The simulations of several grid points at once (process_batch_parallelly), for run_simulation_evaluation(result=...)."""
    params_list = [simulation_params(grid_point, args, particle_type) for grid_point in grid_points]
    if args.no_parallel:
        return [simulate_in_this_process(particles, params) for params in params_list]
    process_number = args.parallel_processes if args.parallel_processes else default_process_count()
    return process_batch_parallelly(particles, params_list, process_number, getattr(args, 'chunks_per_process', 4))



def run_simulation_evaluation(
    grid_point: Dict[str, Any],
    args: Any,
    particles: Any,
    particle_type: str,
    hist_nxs: np.ndarray,
    hist_nxs_error: np.ndarray,
    y_edges_nxs: np.ndarray,
    z_edges_nxs: np.ndarray,
    mask: np.ndarray,
    label_prefix: str = "sim",
    save_simulation_output: bool = False,
    mcpl_metadata: Optional[Dict[str, Any]] = None,
    result: Optional[Dict[str, Any]] = None,
    save_name: Optional[str] = None
) -> Tuple[Dict[str, float], Dict[str, Any], Dict[str, Any]]:
    """
    Run a single simulation point evaluation and return fitness metrics.

    Parameters
    ----------
    grid_point : dict
        Parameters to evaluate.
    args : argparse.Namespace
        Command-line arguments.
    particles : Any
        Preconditioned simulation particles.
    particle_type : str
        Particle type identifier.
    hist_nxs : np.ndarray
        NeXus data histogram.
    hist_nxs_error : np.ndarray
        NeXus data errors.
    y_edges_nxs : np.ndarray
        NeXus y edges.
    z_edges_nxs : np.ndarray
        NeXus z edges.
    mask : np.ndarray
        Mask array.
    label_prefix : str, optional
        Prefix for saved outputs.
    save_name : str, optional
        File name (without extension, in args.output_dir) of the saved simulation instead of <label_prefix>_<point>.
    save_simulation_output : bool, optional
        Whether to save scipp results.
    mcpl_metadata : dict, optional
        MCPL source metadata (from `get_particles`) to embed when saving scipp results.
    result : dict, optional
        The simulation of this grid point, if it was made already (simulate_points, mg_fit --de_parallel).

    Returns
    -------
    tuple
        (metrics, record, sim_data); metrics as returned by calculate_fitness.
    """
    params = simulation_params(grid_point, args, particle_type)
    tof_slices = getattr(args, 'tof_slices', None)

    if result is None:
        if args.no_parallel:
            result = simulate_in_this_process(particles, params)
        else:
            process_number = args.parallel_processes if args.parallel_processes else default_process_count()
            result = process_particles_parallelly(particles, params, process_number, getattr(args, 'chunks_per_process', 4))

    if result.get('directions') and params.get('direction_keep_pixels') is not None and not getattr(args, '_skipped_directions_reported', False):
        args._skipped_directions_reported = True
        logger.info(f"Directions aimed only at masked pixels, not simulated: {result['directions_skipped']} of {result['directions']} "
                    f"({100 * result['directions_skipped'] / result['directions']:.1f}%; --keep_masked_directions simulates them)")

    if tof_slices:
        return evaluate_wavelength_slices(grid_point, args, result, label_prefix, save_simulation_output, save_name)

    instrument = params['instrument']

    raw_hist = result['pixelHist']
    raw_err = np.sqrt(result['pixelHistWeightsSquared'])

    hist_sim = instrument.detector.coords.rotate_detector_image(raw_hist)
    hist_sim_error = instrument.detector.coords.rotate_detector_image(raw_err)

    y_edges, z_edges = instrument.get_q_pixel_limits(wavelength=instrument.wavelength_selected)
    edges = [None, y_edges, z_edges] # match the expected edges list format

    param_str = '_'.join(f"{k}_{v}" for k, v in grid_point.items())
    if save_simulation_output:
        savename = os.path.join(args.output_dir, save_name or f"{label_prefix}_{param_str}")
        from .input_output import save_simulation_results_as_scipp
        temp_read_chunk_size = getattr(args, 'temp_read_chunk_size', 1000000) #this will be used for TOF instruments
        save_simulation_results_as_scipp(savename, params, result, args, mcpl_metadata, temp_read_chunk_size)

    if hist_nxs.shape != hist_sim.shape:
        # no transposition fallback: a transposed image would be a wrong orientation, and for a square detector it could
        # not even be detected (both images are rotated into the sample frame by the same detector.coords)
        raise ValueError(f"The simulated detector image {hist_sim.shape} does not match the measured one {hist_nxs.shape}: "
                         "check --instrument, the detector pixels and --sample_orientation of the measurement.")

    # expected counts over the measurement time (deterministic: no Poisson sampling, which
    # would make the objective function random) and their Monte Carlo uncertainty
    # flat background: fixed (--background, default 0) or fitted to this pattern (--fit_background)
    fit_background = getattr(args, 'fit_background', False)
    background = 0.0 if (fit_background or args.background is None) else args.background
    hist_sim, hist_sim_mc_error = upscale_simple(
        hist_sim, hist_sim_error, args.experiment_time, background, poisson_sampling=False
    )
    def band_profile(sim):  # the Qy profile of the Qz band, from the same pixels (1D losses)
        return qz_band_profile(hist_nxs, sim, hist_sim_mc_error, z_edges_nxs, args.q_min, args.q_max,
                               band=getattr(args, 'band_pixels', None))

    if fit_background:
        # fitted for the minimised loss (--fit_objective): over the pixels, or over the profile,
        # whose bins get (number of summed pixels) x background
        if getattr(args, 'fit_objective', '2d') == '1d':
            counts_1d, signal_1d, mc_error_1d, n_pixels = band_profile(hist_sim)
            background, _ = fit_flat_background(counts_1d, signal_1d, mc_error_1d, args.loss_function, pixels_per_bin=n_pixels)
        else:
            background, _ = fit_flat_background(hist_nxs, hist_sim, hist_sim_mc_error, args.loss_function)
        hist_sim = hist_sim + background

    # hist_nxs is NaN outside the mask (prepare_experimental_data)
    metrics = calculate_fitness(hist_nxs, hist_sim, hist_sim_mc_error)
    if has_qz_band(args):
        metrics.update({f"{key}_1d": value for key, value in calculate_fitness(*band_profile(hist_sim)[:3]).items()})
    metrics['background'] = background
    _warn_if_mc_uncertainty_large(metrics, args)

    # for display: expected spread of a measurement = Poisson + Monte Carlo
    hist_sim_error = np.sqrt(np.maximum(hist_sim, 0.0) + hist_sim_mc_error**2)

    # hist_sim_masked/_error_masked (NaN-filled) are only needed for the
    # comparison plot's display, not for the fitness calculation above.
    hist_sim_masked = apply_mask(hist_sim, mask, np.nan)
    hist_sim_error_masked = apply_mask(hist_sim_error, mask, 0.0)

    record = copy.deepcopy(grid_point)
    if fit_background:
        record['background'] = background
    for key in loss_keys(metrics):
        record[key] = metrics[key]

    if args.png:
        plot_path = os.path.join(args.output_dir, f"{label_prefix}_{param_str}.png")
        y_plot_range = args.y_plot_range if args.y_plot_range else [y_edges_nxs[0], y_edges_nxs[-1]]
        z_plot_range = args.z_plot_range if args.z_plot_range else [z_edges_nxs[0], z_edges_nxs[-1]]
        # Determine default intensity_min if not provided
        if args.intensity_min is not None:
            intensity_min = float(args.intensity_min)
        else:
            intensity_min = 1.0 if args.experiment_time else 1e-9

        profile = profile_plot_data(*band_profile(hist_sim)[:3], args) if getattr(args, 'band_pixels', None) is not None else None
        save_comparison_plot(
            hist_nxs, hist_nxs_error, y_edges_nxs, z_edges_nxs,
            hist_sim_masked, hist_sim_error_masked, edges[1], edges[2],
            args.q_min, args.q_max, y_plot_range, z_plot_range,
            plot_path, f"Simulation: {format_parameter_label(grid_point)}", intensity_min,
            split_view=getattr(args, 'split_view', False), profile=profile
        )

    sim_data = {
        'hist_sim_masked': hist_sim_masked,
        'hist_sim_error_masked': hist_sim_error_masked,
        'edges': edges
    }

    return metrics, record, sim_data



def evaluate_wavelength_slices(
    grid_point: Dict[str, Any],
    args: Any,
    result: Dict[str, Any],
    label_prefix: str = "sim",
    save_simulation_output: bool = False,
    save_name: Optional[str] = None
) -> Tuple[Dict[str, float], Dict[str, Any], Dict[str, Any]]:
    """
    The comparison of a simulation of a TOF instrument with the measurement in the wavelength slices args.tof_slices
    (prepare_tof_experimental_data): the simulated (pixel, TOF bin) histograms (result['tofHist'] and the squared
    weights) are converted to the Q histogram of every slice exactly as the measurement, scaled to expected counts over
    --experiment_time, and compared as in run_simulation_evaluation. The flat background b [counts per pixel over the
    slice] adds b * background_unit (the Q histogram of one count per pixel) to the simulated counts; with
    --fit_background it is fitted for every slice. The losses of the slices are summed (combine_slice_metrics). With
    --intensity_factor_spectrum the simulated (pixel, TOF bin) histograms are multiplied by args.tof_intensity_factors
    (the squared weights by their squares) first. With --band_exit_angle the 1D profile of a slice is that of the
    (pixel, TOF bin) of its profile_pixels (prepare_tof_experimental_data). The measured, simulated and background
    counts in the unmasked Q bins of every slice are printed.

    With save_simulation_output, the simulated Q histogram of every slice (rate [1/s] and its Monte Carlo uncertainty,
    without background, with the intensity factor spectrum) is saved as .npz (hist, error, yEdges, zEdges; readable by mg_plot); with --png a comparison
    plot is saved for every slice (the files of the slices after the first have the suffix _slice<n>).

    Returns
    -------
    tuple
        (metrics, record, sim_data) as run_simulation_evaluation; sim_data of the first slice.
    """
    slices = args.tof_slices
    fit_background = getattr(args, 'fit_background', False)
    fixed_background = 0.0 if (fit_background or args.background is None) else args.background
    param_str = '_'.join(f"{k}_{v}" for k, v in grid_point.items())

    tof_hist, tof_hist_weights_squared = result['tofHist'], result['tofHistWeightsSquared']
    factors = getattr(args, 'tof_intensity_factors', None)
    if factors is not None:  # --intensity_factor_spectrum
        tof_hist = tof_hist * factors
        tof_hist_weights_squared = tof_hist_weights_squared * factors ** 2

    slice_metrics = []
    sim_data = None
    for index, wavelength_slice in enumerate(slices):
        hist_nxs, z_edges = wavelength_slice.hist_nxs, wavelength_slice.z_edges
        rate = wavelength_slice.to_q(tof_hist)
        rate_error = np.sqrt(wavelength_slice.to_q(tof_hist_weights_squared))
        # expected counts over the measurement time (deterministic) and their Monte Carlo uncertainty
        hist_signal = rate * args.experiment_time
        hist_sim_mc_error = rate_error * args.experiment_time
        unit = wavelength_slice.background_unit

        # the 1D losses: the Qy profile of the Qz band, or of the (pixel, TOF bin) of the exit-angle band
        if wavelength_slice.profile_pixels is not None:
            pixels = wavelength_slice.profile_pixels
            profile_nxs, profile_unit = wavelength_slice.profile_hist_nxs, wavelength_slice.profile_unit
            profile_signal = wavelength_slice.to_q(tof_hist, pixels=pixels) * args.experiment_time
            profile_mc_error = np.sqrt(wavelength_slice.to_q(tof_hist_weights_squared, pixels=pixels)) * args.experiment_time
            whole = np.ones(wavelength_slice.q_shape, dtype=bool)
        else:
            profile_nxs, profile_unit, profile_signal, profile_mc_error = hist_nxs, unit, hist_signal, hist_sim_mc_error
            whole = None

        def band_profile(background, values=None, mc_error=None):
            """(counts, expected incl. the background, mc_error, n) per Qy bin; of values instead of the signal if given."""
            values = profile_signal + background * profile_unit if values is None else values
            return qz_band_profile(profile_nxs, values, profile_mc_error if mc_error is None else mc_error, z_edges,
                                   args.q_min, args.q_max, band=whole)

        background = fixed_background
        if fit_background:
            if getattr(args, 'fit_objective', '2d') == '1d':
                counts_1d, signal_1d, mc_error_1d, _ = band_profile(0.0)
                unit_1d = band_profile(0.0, profile_unit, np.zeros_like(profile_unit))[1]  # the background of the summed Q bins
                background, _ = fit_flat_background(counts_1d, signal_1d, mc_error_1d, args.loss_function, pixels_per_bin=unit_1d)
            else:
                background, _ = fit_flat_background(hist_nxs, hist_signal, hist_sim_mc_error, args.loss_function, pixels_per_bin=unit)
        hist_sim = hist_signal + background * unit

        metrics = calculate_fitness(hist_nxs, hist_sim, hist_sim_mc_error)
        used = np.isfinite(hist_nxs)
        counts_line = (f"measured {np.sum(hist_nxs[used]):.0f}, simulated {np.sum(hist_signal[used]):.1f} + background "
                       f"{background * np.sum(unit[used]):.1f} counts in the {int(np.sum(used))} unmasked Q bins")
        if has_qz_band(args):
            profile_1d = band_profile(background)
            metrics.update({f"{key}_1d": value for key, value in calculate_fitness(*profile_1d[:3]).items()})
            used_1d = np.isfinite(profile_1d[0])
            counts_line += (f"; 1D profile: measured {np.sum(profile_1d[0][used_1d]):.0f}, simulated incl. background "
                            f"{np.sum(profile_1d[1][used_1d]):.1f} in {int(np.sum(used_1d))} Qy bins")
        logger.info(f"  Wavelength slice {wavelength_slice.label}: {counts_line}")
        metrics['background'] = background
        slice_metrics.append(metrics)

        # for display: expected spread of a measurement = Poisson + Monte Carlo
        hist_sim_error = np.sqrt(np.maximum(hist_sim, 0.0) + hist_sim_mc_error**2)
        hist_sim_masked = apply_mask(hist_sim, wavelength_slice.mask, np.nan)
        hist_sim_error_masked = apply_mask(hist_sim_error, wavelength_slice.mask, 0.0)
        if sim_data is None:
            sim_data = {
                'hist_sim_masked': hist_sim_masked,
                'hist_sim_error_masked': hist_sim_error_masked,
                'edges': [None, wavelength_slice.y_edges, z_edges]
            }

        suffix = '' if index == 0 else f"_slice{index + 1}"
        if save_simulation_output:
            npz_path = os.path.join(args.output_dir, f"{save_name or f'{label_prefix}_{param_str}'}{suffix}.npz")
            np.savez(npz_path, hist=rate, error=rate_error, yEdges=wavelength_slice.y_edges, zEdges=z_edges,
                     wavelength_slice=[wavelength_slice.lambda_min, wavelength_slice.lambda_max],
                     background_unit=unit)
            logger.info(f"Created {npz_path} (simulated Q histogram of the wavelength slice {wavelength_slice.label} [1/s])")
        if args.png:
            plot_path = os.path.join(args.output_dir, f"{label_prefix}_{param_str}{suffix}.png")
            y_plot_range = args.y_plot_range if args.y_plot_range else [wavelength_slice.y_edges[0], wavelength_slice.y_edges[-1]]
            z_plot_range = args.z_plot_range if args.z_plot_range else [z_edges[0], z_edges[-1]]
            intensity_min = float(args.intensity_min) if args.intensity_min is not None else 1.0
            profile = profile_plot_data(*band_profile(background)[:3], args) if whole is not None else None
            save_comparison_plot(
                hist_nxs, wavelength_slice.hist_nxs_error, wavelength_slice.y_edges, z_edges,
                hist_sim_masked, hist_sim_error_masked, wavelength_slice.y_edges, z_edges,
                args.q_min, args.q_max, y_plot_range, z_plot_range,
                plot_path, f"Sim ({param_str}), {wavelength_slice.label}", intensity_min,
                split_view=getattr(args, 'split_view', False), label_nxs=f"Measurement, {wavelength_slice.label}",
                profile=profile
            )

    metrics = combine_slice_metrics(slice_metrics)
    _warn_if_mc_uncertainty_large(metrics, args)

    record = copy.deepcopy(grid_point)
    if fit_background:
        record.update(background_entries(metrics))
    for key in loss_keys(metrics):
        record[key] = metrics[key]
    return metrics, record, sim_data
