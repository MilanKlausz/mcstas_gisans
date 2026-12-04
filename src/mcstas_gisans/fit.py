#!/usr/bin/env python3

"""
Executes automated parameter fitting or parameter scans (grid sweeps) of BornAgain
simulations, evaluates the match against experimental NeXus data, and outputs fit metrics.

The implementation is split into fit_loss, fit_summary, fit_plots, fit_data, fit_eval and fit_driver (review D-01);
the names are re-exported here.
"""

import argparse
import numpy as np
import os
from typing import Any
from . import fit_restart
from .exposure import check_exposure_options, has_exposure
from .fit_cli import create_fit_parser, parse_fit_arguments, parse_scan_arguments  # noqa: F401 (re-exported)
from .fit_continue import known_population_objective, load_de_continuation, replay_de_population  # noqa: F401 (re-exported)
from .fit_data import (_set_simulated_angle_range, load_and_precondition_particles, prepare_experimental_data, resolve_exposure)
from .fit_driver import parse_joint_fit_arguments, run_automated_fit, run_parameter_scan
from .fit_loss import band_description, has_qz_band, qz_band_profile
from .masking import save_view_masks_plot
from .parameters import set_outgoing_directions_from_sampling
from .run_cli import parse_args as parse_run_args
from .fit_loss import (  # noqa: F401 (re-exported)
    LOSS_FUNCTIONS,
    MC_DIAGNOSTICS,
    MC_DISCOUNT_WARNING_FRACTION,
    MC_TO_POISSON_WARNING_RATIO,
    background_entries,
    calculate_fitness,
    combine_slice_metrics,
    fit_flat_background,
    loss_keys,
    objective_loss_key,
    poisson_deviance_with_mc,
    qz_band_indices)
from .fit_summary import (  # noqa: F401 (re-exported)
    convert_val,
    format_fit_value,
    format_time,
    save_and_print_summary,
    save_summary_csv)
from .fit_plots import (  # noqa: F401 (re-exported)
    create_fit_evolution_gif,
    format_parameter_label,
    profile_plot_data,
    save_comparison_plot,
    save_joint_comparison_plot)
from .fit_data import measurement_time, prepare_tof_experimental_data, raw_pixel_mask  # noqa: F401 (re-exported)
from .fit_eval import (  # noqa: F401 (re-exported)
    evaluate_wavelength_slices,
    run_simulation_evaluation,
    simulate_points,
    simulation_params)
from .fit_driver import COMPARISON_ONLY_OPTIONS, make_secondary_args, particles_can_be_shared  # noqa: F401 (re-exported)


def validate_fit_args(args: Any, parser: argparse.ArgumentParser) -> None:
    """
    Validate command-line arguments specific to fitting.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments.
    parser : argparse.ArgumentParser
        The argument parser instance for raising errors.
    """
    has_fit = bool(args.fit or args.fit_common or args.fit2)
    if not args.mask_view:
        if not args.filename:
            parser.error("the following arguments are required: filename")
        if not args.scan and not has_fit:
            parser.error("Either --scan, --fit, --fit2, or --fit_common must be specified.")
        if args.scan and has_fit:
            parser.error("--scan cannot be combined with --fit/--fit2/--fit_common.")
        if args.scan and (args.nxs2 or args.sample_arguments2):
            parser.error("Joint (two-sample) options are only supported for fits, not for --scan.")
        if not has_exposure(args):
            parser.error("--experiment_time (or --proton_charge) is required: the simulated rates must be scaled to expected counts to be compared with the measured counts.")
        check_exposure_options(args, parser)
        if getattr(args, 'proton_charge', None) is not None and getattr(args, 'experiment_time2', None) is not None:
            parser.error("--experiment_time2 cannot be combined with --proton_charge (use --proton_charge nxs: each sample "
                         "takes the proton charge of its own files).")
        if getattr(args, 'fit_objective', '2d') == '1d' and not has_qz_band(args):
            parser.error("--fit_objective 1d compares the Qy profiles of the Qz band [--q_min, --q_max]: "
                         f"give the band with --q_min < --q_max [1/nm] (got --q_min {args.q_min}, --q_max {args.q_max}) "
                         "or with --band_exit_angle.")
    for option in ('mask_exit_angle_band', 'band_exit_angle'):
        band = getattr(args, option, None)
        if band is not None and not band[0] < band[1]:
            parser.error(f"--{option} {band[0]:g} {band[1]:g}: expected LOW < HIGH [deg].")
    if getattr(args, 'band_exit_angle', None) is not None:
        if args.q_max > args.q_min:
            parser.error("--band_exit_angle defines the band of the 1D profile instead of --q_min/--q_max: give one of them.")
        if args.nxs2 or args.fit2 or args.fit_common or args.sample_arguments2:
            parser.error("--band_exit_angle is not implemented for joint (two-sample) fits; use --q_min/--q_max.")
    if not args.nxs:
        parser.error("the following arguments are required: --nxs")
    is_tof = getattr(args, 'instrument_params', {}).get('tof_instrument', False)
    wavelength_slices = getattr(args, 'wavelength_slice', None)
    if wavelength_slices:
        if not is_tof:
            parser.error("--wavelength_slice is only used for TOF instruments (the wavelength of a monochromatic instrument is --wavelength_selected).")
        for lambda_min, lambda_max in wavelength_slices:
            if not 0 < lambda_min < lambda_max:
                parser.error(f"--wavelength_slice {lambda_min:g} {lambda_max:g}: expected 0 < MIN < MAX [Angstrom].")
    from .cli_common import check_q_bins_options
    check_q_bins_options(parser, args)
    if (getattr(args, 'qy_bins', None) or getattr(args, 'qz_bins', None)) and not wavelength_slices:
        parser.error("--qy_bins/--qz_bins set the Q grid of the wavelength slices of TOF data (--wavelength_slice); "
                     "monochromatic images keep their pixel grid.")
    if getattr(args, 'intensity_factor_spectrum', None) and not wavelength_slices:
        parser.error("--intensity_factor_spectrum calibrates the simulated TOF histograms per wavelength: it requires a TOF "
                     "instrument and --wavelength_slice (for monochromatic data, --intensity_factor is the calibration).")
    if is_tof:
        if not wavelength_slices:
            parser.error("TOF instruments are compared in wavelength slices: give --wavelength_slice MIN MAX [Angstrom] (one or more).")
        if args.nxs2 or args.fit2 or args.fit_common or args.sample_arguments2:
            parser.error("Joint (two-sample) fits are not implemented for TOF instruments yet.")
    if getattr(args, 'fit_background', False) and (args.background is not None or getattr(args, 'background2', None) is not None):
        parser.error("--fit_background fits the flat background for each evaluation: it cannot be combined with a fixed --background/--background2.")

    if has_fit:
        try:
            param_names, _, _, _, _ = parse_joint_fit_arguments(args)
        except ValueError as err:
            parser.error(str(err))
        if getattr(args, 'fit_integer', None):
            base_names = {name[3:] if name.startswith(('s1_', 's2_')) else name for name in param_names}
            for item in args.fit_integer:
                for name in item:
                    if name not in param_names and name not in base_names:
                        parser.error(f"--fit_integer {name}: '{name}' is not a fitted parameter ({param_names}).")

    if (args.fit2 or args.sample_arguments2) and not args.nxs2:
        args.nxs2 = args.nxs  # Default secondary NeXus dataset to primary NeXus dataset if omitted

    if (args.fit or args.fit2 or args.fit_common) and args.optimizer.lower() == 'differential-evolution':
        param_names, _, bounds, _, _ = parse_joint_fit_arguments(args)
        for name, (low, high) in zip(param_names, bounds):
            if low is None or high is None:
                parser.error(f"Differential Evolution optimizer requires finite bounds for all fitted parameters. Please specify bounds in --fit/--fit2/--fit_common for '{name}' (e.g. --fit {name} <initial_guess> <min_bound> <max_bound>).")

    if getattr(args, 'polish', None) and args.optimizer.lower() != 'differential-evolution':
        parser.error("--polish refines the best point of a Differential Evolution fit: it requires --optimizer differential-evolution "
                     "(Nelder-Mead and Powell are local optimisers themselves).")
    if getattr(args, 'de_continue', None) and args.optimizer.lower() != 'differential-evolution':
        parser.error("--de_continue requires --optimizer differential-evolution.")



def main() -> None:
    """
    Main entry point for fit.py. Parses arguments and delegates to run_automated_fit or run_parameter_scan.
    """
    parser = create_fit_parser()
    args = parse_run_args(parser)
    args._settings = fit_restart.settings_fingerprint(args, {action.dest for action in parser._actions})
    os.makedirs(args.output_dir, exist_ok=True)

    validate_fit_args(args, parser)
    resolve_exposure(args)

    # a fit: decide what to do with --output_dir (new fit, continue an unfinished one, or stop) before loading anything
    is_fit = bool(args.fit or args.fit2 or args.fit_common) and not args.mask_view
    run = fit_restart.prepare_output_dir(args, args._settings) if is_fit else None
    if not args.mask_view:
        from .cluster import setup_from_args
        setup_from_args(args)  # --cluster_nodes > 1: wait for the worker nodes

    hist_nxs, hist_nxs_error, y_edges_nxs, z_edges_nxs, mask, hist_nxs_raw, hist_nxs_error_raw = prepare_experimental_data(args)

    if args.mask_view:
        # Determine default intensity_min if not provided
        if args.intensity_min is not None:
            intensity_min = float(args.intensity_min)
        else:
            intensity_min = 1.0 if args.experiment_time else 1e-9
        def band_counts(hist, z_edges, band):  # the measured Qy profile of --band_exit_angle
            if band is None:
                return None
            zeros = np.zeros_like(hist)
            return {'counts': qz_band_profile(hist, zeros, zeros, z_edges, 0.0, 0.0, band=band)[0],
                    'title': f"Qy profile of {band_description(args)}"}
        # TOF: one plot per wavelength slice (suffix _slice<n> after the first)
        views = [(s.hist_nxs_raw, s.hist_nxs_error_raw, s.hist_nxs, s.hist_nxs_error, s.y_edges, s.z_edges,
                  None if s.profile_hist_nxs is None else band_counts(s.profile_hist_nxs, s.z_edges, np.ones(s.q_shape, dtype=bool)))
                 for s in getattr(args, 'tof_slices', None) or []] or \
                [(hist_nxs_raw, hist_nxs_error_raw, hist_nxs, hist_nxs_error, y_edges_nxs, z_edges_nxs,
                  band_counts(hist_nxs, z_edges_nxs, getattr(args, 'band_pixels', None)))]
        for index, (raw, raw_error, masked, masked_error, y_edges, z_edges, profile) in enumerate(views):
            plot_path = os.path.join(args.output_dir, "masked_view.png" if index == 0 else f"masked_view_slice{index + 1}.png")
            y_plot_range = args.y_plot_range if args.y_plot_range else [y_edges[0], y_edges[-1]]
            z_plot_range = args.z_plot_range if args.z_plot_range else [z_edges[0], z_edges[-1]]
            save_view_masks_plot(
                raw, raw_error, masked, masked_error, y_edges, z_edges,
                args.q_min, args.q_max, y_plot_range, z_plot_range,
                plot_path, intensity_min, profile=profile,
                masked_style=getattr(args, 'mask_view_style', 'grey')
            )
        return

    particles, particle_type, mcpl_metadata = load_and_precondition_particles(args)
    if getattr(args, 'simulate_mask_angle_range', False):
        _set_simulated_angle_range(args, particles, particle_type)
    set_outgoing_directions_from_sampling(args, particles, particle_type)  # once, for the final angle range

    if args.fit or args.fit2 or args.fit_common:
        run_automated_fit(args, particles, particle_type, hist_nxs, hist_nxs_error, y_edges_nxs, z_edges_nxs, mask, mcpl_metadata, run=run)
    else:
        run_parameter_scan(args, particles, particle_type, hist_nxs, hist_nxs_error, y_edges_nxs, z_edges_nxs, mask, mcpl_metadata)


if __name__ == '__main__':
    main()
