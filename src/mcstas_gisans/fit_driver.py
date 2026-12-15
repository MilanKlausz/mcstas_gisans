"""
The drivers of mg_fit: the automated fit (all optimisers, continuation, joint two-sample fits) and the parameter scan. (Split from fit.py, review D-01.)
"""
import logging
import copy
import itertools
import numpy as np
import os
import time
from typing import Any, Dict, List, Optional, Tuple
from . import fit_optimize, fit_restart
from .exposure import equivalent_experiment_time
from .fit_cli import parse_fit_arguments, parse_scan_arguments
from .fit_continue import known_population_objective, load_de_continuation
from .fit_data import _set_simulated_angle_range, load_and_precondition_particles, prepare_experimental_data
from .fit_eval import run_simulation_evaluation, simulate_points
from .fit_loss import background_entries, band_description, loss_keys, objective_loss_key, qz_band
from .fit_plots import create_fit_evolution_gif, save_joint_comparison_plot
from .fit_summary import format_fit_value, format_time, save_and_print_summary, save_summary_csv
from .parameters import set_outgoing_directions_from_sampling

logger = logging.getLogger(__name__)


def parse_joint_fit_arguments(args: Any) -> Tuple[List[str], List[float], List[Tuple[Optional[float], Optional[float]]], Dict[str, int], Dict[str, int]]:
    """
    Parse parameter fit definitions for single or joint fitting.

    Combines --fit_common (common to both samples), --fit (sample 1), and --fit2 (sample 2).

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments.

    Returns
    -------
    tuple
        param_names : list of str
            List of parameter display names in optimization vector x.
        x0_list : list of float
            List of initial values.
        bounds_list : list of tuple
            List of (min, max) bounds.
        s1_map : dict
            Mapping of internal sample 1 parameter name to index in x.
        s2_map : dict
            Mapping of internal sample 2 parameter name to index in x.
    """
    common_names, common_x0, common_bounds = parse_fit_arguments(args.fit_common) if args.fit_common else ([], [], [])
    s1_names, s1_x0, s1_bounds = parse_fit_arguments(args.fit) if args.fit else ([], [], [])
    s2_names, s2_x0, s2_bounds = parse_fit_arguments(args.fit2) if args.fit2 else ([], [], [])

    param_names = []
    x0_list = []
    bounds_list = []

    s1_map = {}
    s2_map = {}

    # 1. Common parameters apply to both sample 1 and sample 2
    for name, x0, b in zip(common_names, common_x0, common_bounds):
        idx = len(param_names)
        param_names.append(name)
        x0_list.append(x0)
        bounds_list.append(b)
        s1_map[name] = idx
        s2_map[name] = idx

    # 2. Sample 1 specific parameters
    for name, x0, b in zip(s1_names, s1_x0, s1_bounds):
        idx = len(param_names)
        display_name = f"s1_{name}" if (name in s2_names or name in common_names) else name
        param_names.append(display_name)
        x0_list.append(x0)
        bounds_list.append(b)
        s1_map[name] = idx

    # 3. Sample 2 specific parameters
    for name, x0, b in zip(s2_names, s2_x0, s2_bounds):
        idx = len(param_names)
        display_name = f"s2_{name}" if (name in s1_names or name in common_names) else name
        param_names.append(display_name)
        x0_list.append(x0)
        bounds_list.append(b)
        s2_map[name] = idx

    return param_names, x0_list, bounds_list, s1_map, s2_map



def make_secondary_args(args: Any) -> Any:
    """
    Create secondary arguments object for Sample 2 evaluation.

    Parameters
    ----------
    args : argparse.Namespace
        Original parsed arguments.

    Returns
    -------
    argparse.Namespace
        A deep copy of args, modified for sample 2.
    """
    args2 = copy.deepcopy(args)
    if getattr(args, 'nxs2', None):
        args2.nxs = args.nxs2
    if getattr(args, 'sample_arguments2', None):
        args2.sample_arguments = args.sample_arguments2
    if getattr(args, 'filename2', None):
        args2.filename = args.filename2
    if getattr(args, 'intensity_factor2', None) is not None:
        args2.intensity_factor = args.intensity_factor2
    if getattr(args, 'alpha2', None) is not None:
        args2.alpha = args.alpha2
    if getattr(args, 'experiment_time2', None) is not None:
        args2.experiment_time = args.experiment_time2
    if hasattr(args, '_experiment_time_given'):
        # --proton_charge / --reactor_power: sample 2 with its own files (nxs) and its own measurement time
        base = args.experiment_time2 if getattr(args, 'experiment_time2', None) is not None else args._experiment_time_given
        from .instrument_defaults import get_instrument_parameters
        args2.experiment_time = equivalent_experiment_time(args, get_instrument_parameters(args), nxs_paths=args2.nxs,
                                                           experiment_time=base)
        args2._experiment_time_given = base
    if getattr(args, 'background2', None) is not None:
        args2.background = args.background2
    return args2


# Options of sample 2 (make_secondary_args) that change only the comparison with the measurement, not the incident
# particles (get_particles, precondition, the TOF slice selection of load_and_precondition_particles)
COMPARISON_ONLY_OPTIONS = {'nxs', 'sample_arguments', 'experiment_time', 'background'}



def particles_can_be_shared(args: Any, args2: Any) -> bool:
    """
    Whether sample 2 of a joint fit can use the particles of sample 1: the two option sets differ only in
    COMPARISON_ONLY_OPTIONS. Any other difference (another MCPL file, alpha, intensity factor, or an option added to
    make_secondary_args later) gives sample 2 its own particles.
    """
    a, b = vars(args), vars(args2)
    differing = {key for key in set(a) | set(b) if key not in COMPARISON_ONLY_OPTIONS and not _same_option(a.get(key), b.get(key))}
    return not differing



def _same_option(x: Any, y: Any) -> bool:
    if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
        return isinstance(x, np.ndarray) and isinstance(y, np.ndarray) and x.shape == y.shape and bool(np.all(x == y))
    try:
        return bool(x == y)
    except Exception:  # objects without a usable comparison: treated as different (the particles are loaded again)
        return False



def run_automated_fit(
    args: Any,
    particles: Any,
    particle_type: str,
    hist_nxs: np.ndarray,
    hist_nxs_error: np.ndarray,
    y_edges_nxs: np.ndarray,
    z_edges_nxs: np.ndarray,
    mask: np.ndarray,
    mcpl_metadata: Optional[Dict[str, Any]] = None,
    run: Optional[fit_restart.FitRun] = None
) -> None:
    """
    Execute an automated parameter fit using scipy.optimize (see fit_optimize), single-sample or joint.

    The fit lives in --output_dir (fit_restart): an unfinished fit there with the same settings is continued (its
    evaluations are retraced from fit_evaluations.jsonl without simulation), a finished one or one with other
    settings is not touched, and --overwrite starts from scratch. Every evaluation is written to fit_summary.csv
    and fit_evaluations.jsonl as soon as it is done.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments.
    particles : Any
        Preconditioned simulation particles.
    particle_type : str
        Particle type identifier.
    hist_nxs, hist_nxs_error : np.ndarray
        NeXus data histogram and its errors.
    y_edges_nxs, z_edges_nxs : np.ndarray
        NeXus Q edges.
    mask : np.ndarray
        Mask array.
    run : fit_restart.FitRun, optional
        The state of the output directory (prepared by main(); made here if not given).
    """
    if args.gif:
        args.png = True

    is_joint_fit = bool(getattr(args, 'nxs2', None) or getattr(args, 'fit2', None) or getattr(args, 'fit_common', None))

    if is_joint_fit:
        logger.info("\n========== JOINT / DUAL-SAMPLE FITTING MODE ==========")
        args2 = make_secondary_args(args)
        hist_nxs2, hist_nxs_error2, y_edges_nxs2, z_edges_nxs2, mask2, _, _ = prepare_experimental_data(args2)

        # sample 2 needs its own particles unless its options differ only in what is compared (particles_can_be_shared)
        if not particles_can_be_shared(args, args2):
            particles2, particle_type2, mcpl_metadata2 = load_and_precondition_particles(args2)
        else:
            particles2, particle_type2, mcpl_metadata2 = particles, particle_type, mcpl_metadata
        if getattr(args2, 'simulate_mask_angle_range', False):
            _set_simulated_angle_range(args2, particles2, particle_type2)
        set_outgoing_directions_from_sampling(args2, particles2, particle_type2)  # sample 2: its own particles and range

        param_names, x0, bounds, s1_map, s2_map = parse_joint_fit_arguments(args)
    else:
        param_names, x0, bounds = parse_fit_arguments(args.fit)
        s1_map = {name: idx for idx, name in enumerate(param_names)}
        s2_map = {}

    fit_integers = set()
    if getattr(args, 'fit_integer', None):
        for item in args.fit_integer:
            for name in item:
                fit_integers.add(name)

    def is_integer(name: str) -> bool:
        base_name = name[3:] if name.startswith(('s1_', 's2_')) else name
        return name in fit_integers or base_name in fit_integers
    integer_mask = [is_integer(name) for name in param_names]

    optimizer = args.optimizer.lower()
    polish_method = getattr(args, 'polish', None)
    if polish_method and optimizer != 'differential-evolution':
        raise ValueError("--polish requires --optimizer differential-evolution")

    logger.info(f"\nStarting automated optimization using {args.optimizer.upper()} optimizer"
                + (f", then a {polish_method} polish of its best point" if polish_method else '') + "...")
    logger.info(f"Parameters to fit: {param_names}")
    if fit_integers:
        logger.info(f"Integer parameters: {sorted(list(fit_integers))}" + (" (fixed at the DE best during the polish)" if polish_method else ''))
    logger.info(f"Initial guess x0: {x0}")
    logger.info(f"Bounds: {bounds}")
    logger.info(f"Max evaluations: {args.max_evals}" + (f" (+ at most {args.polish_max_evals} for the polish)" if polish_method else ''))
    objective_key = objective_loss_key(args)
    logger.info(f"Loss metric: {objective_key}" + (f" (of the Qy profile of {band_description(args)}, --fit_objective 1d)"
                                                   if objective_key != args.loss_function else ''))
    logger.info(f"Convergence tolerances: xatol={args.xatol}, fatol={args.fatol}"
                + (f"; polish: xatol={args.polish_xatol}, fatol={args.polish_fatol}" if polish_method else ''))

    if getattr(args, 'de_parallel', False):
        if optimizer != 'differential-evolution':
            raise ValueError("--de_parallel requires --optimizer differential-evolution")
        if getattr(args, 'de_continue', None):
            raise ValueError("--de_parallel cannot be combined with --de_continue (its population is recovered with "
                             "scipy's immediate updating)")
        logger.info("Differential Evolution: the members of every generation are simulated together (--de_parallel)")

    continuation = None
    if getattr(args, 'de_continue', None):
        if optimizer != 'differential-evolution':
            raise ValueError("--de_continue requires --optimizer differential-evolution")
        continuation = load_de_continuation(args.de_continue, param_names, objective_key,
                                            fit_optimize.de_population_size(len(param_names), args.popsize))
        logger.info(f"Starting from the population of the DE fit {continuation['summary_path']}: {len(continuation['records'])} evaluations "
                    f"(last #{continuation['last_eval_index']}), recovered population of {len(continuation['energies'])}, "
                    f"losses {np.min(continuation['energies']):.4f} .. {np.max(continuation['energies']):.4f} "
                    f"(spread {np.std(continuation['energies']):.4f}); best so far #"
                    f"{min(continuation['records'], key=lambda r: r[objective_key] if not isinstance(r[objective_key], str) else np.inf)['eval_index']}")

    if run is None:
        run = fit_restart.prepare_output_dir(args, getattr(args, '_settings', None) or fit_restart.settings_fingerprint(args))
    run.install_signal_handlers()

    eval_offset = continuation['last_eval_index'] if continuation else 0  # evaluation numbers continue
    eval_counter = [eval_offset]
    records = list(continuation['records']) if continuation else []
    phase = ['de' if optimizer == 'differential-evolution' else optimizer]
    budget = {'de': args.max_evals, 'polish': getattr(args, 'polish_max_evals', None)}
    start_total_time = time.time()
    fit_background = getattr(args, 'fit_background', False)
    if fit_background:
        logger.info("Flat background: fitted for each evaluation (--fit_background)")

    def point_string(display_point: Dict[str, Any]) -> str:
        return ', '.join(f"{k}={v}" if isinstance(v, int) else f"{k}={format_fit_value(v)}" for k, v in display_point.items())

    def print_progress(message: str, eval_start_time: float) -> None:
        eval_duration = time.time() - eval_start_time
        new_evals = max(1, run.new_evaluations)
        avg_iter_time = (time.time() - start_total_time) / new_evals
        total_budget = eval_offset + (budget['de'] or 0) + ((budget['polish'] or 0) if polish_method else 0)
        eta = avg_iter_time * max(0, total_budget - eval_counter[0])
        logger.info(f"Fit Eval #{eval_counter[0]}/{total_budget}: {message} | Iter: {eval_duration:.2f}s | Avg: {avg_iter_time:.2f}s | "
                    f"ETA: {format_time(eta)}" + (f" | phase {phase[0]}" if polish_method else ''))

    # mg_fit --de_parallel: the simulations of a generation, made together by de_batch_map before scipy asks for the
    # losses one by one (key: the parameter vector)
    prefetched: Dict[bytes, Tuple[Dict[str, Any], Optional[Dict[str, Any]]]] = {}

    def x_key(x) -> bytes:
        return np.asarray(x, dtype=float).tobytes()

    def objective_function(x):
        eval_start_time = time.time()
        eval_counter[0] += 1

        # Map continuous variables to rounded integers where configured
        values = [int(np.round(val)) if is_integer(name) else float(val) for name, val in zip(param_names, x)]
        display_point = dict(zip(param_names, values))
        grid_point_s1 = {name: values[idx] for name, idx in s1_map.items()}

        # an interrupted fit retraces its evaluations from the cache (fit_restart)
        cached = run.cache.next_cached(phase[0], x)
        if cached is not None:
            if cached['eval_index'] != eval_counter[0]:
                logger.warning(f"WARNING: cached evaluation #{cached['eval_index']} answers request #{eval_counter[0]}")
            if cached.get('record') is not None:
                records.append(cached['record'])
                save_summary_csv(records, args.output_dir, "fit_summary.csv")
            run.record(cached, cached=True)
            logger.info(f"Fit Eval #{eval_counter[0]} (from the cache, phase {phase[0]}): {point_string(display_point)} --> {objective_key} = {cached['loss']:.4f}")
            return cached['loss']
        run.print_retrace_done()
        entry = {'eval_index': eval_counter[0], 'phase': phase[0], 'x': [float(v) for v in x]}

        # Bounds penalty (the optimizers are given the bounds; this guards rounding and DE edge cases)
        for name, val, (low, high) in zip(param_names, values, bounds):
            if (low is not None and val < low) or (high is not None and val > high):
                run.record(dict(entry, loss=1e9, record=None), cached=False)
                print_progress(f"Bound constraint violated ({name}: {val} outside [{low}, {high}]). Penalty applied", eval_start_time)
                return 1e9

        simulated = prefetched.pop(x_key(x), (None, None))
        if not is_joint_fit:
            metrics, _, _ = run_simulation_evaluation(
                grid_point_s1, args, particles, particle_type, hist_nxs, hist_nxs_error, y_edges_nxs, z_edges_nxs, mask,
                label_prefix=f"fit_eval_{eval_counter[0]}", mcpl_metadata=mcpl_metadata, result=simulated[0]
            )
            rec = copy.deepcopy(display_point)
            rec['eval_index'] = eval_counter[0]
            rec['phase'] = phase[0]
            if fit_background:
                rec.update(background_entries(metrics))
            for key in loss_keys(metrics):
                rec[key] = metrics[key]
            loss = metrics[objective_key]
        else:
            grid_point_s2 = {name: values[idx] for name, idx in s2_map.items()}

            png_backup = getattr(args, 'png', False)
            args.png = False
            metrics1, _, sim_data1 = run_simulation_evaluation(
                grid_point_s1, args, particles, particle_type, hist_nxs, hist_nxs_error, y_edges_nxs, z_edges_nxs, mask,
                label_prefix=f"fit_eval_s1_{eval_counter[0]}", mcpl_metadata=mcpl_metadata, result=simulated[0]
            )
            metrics2, _, sim_data2 = run_simulation_evaluation(
                grid_point_s2, args2, particles2, particle_type2, hist_nxs2, hist_nxs_error2, y_edges_nxs2, z_edges_nxs2, mask2,
                label_prefix=f"fit_eval_s2_{eval_counter[0]}", mcpl_metadata=mcpl_metadata2, result=simulated[1]
            )
            args.png = png_backup

            # joint loss: sum of the per-sample (per-pixel normalised) metrics
            rec = copy.deepcopy(display_point)
            rec['eval_index'] = eval_counter[0]
            rec['phase'] = phase[0]
            if fit_background:
                rec['background_sample1'] = metrics1['background']
                rec['background_sample2'] = metrics2['background']
            for key in loss_keys(metrics1):
                rec[f"{key}_sample1"] = metrics1[key]
                rec[f"{key}_sample2"] = metrics2[key]
                rec[key] = metrics1[key] + metrics2[key]
            loss = rec[objective_key]

            if args.png:
                plot_path = os.path.join(args.output_dir, f"fit_eval_joint_{eval_counter[0]:03d}.png")
                y_plot_range = args.y_plot_range if args.y_plot_range else [y_edges_nxs[0], y_edges_nxs[-1]]
                z_plot_range = args.z_plot_range if args.z_plot_range else [z_edges_nxs[0], z_edges_nxs[-1]]
                save_joint_comparison_plot(
                    hist_nxs, hist_nxs_error, y_edges_nxs, z_edges_nxs,
                    sim_data1['hist_sim_masked'], sim_data1['hist_sim_error_masked'], sim_data1['edges'][1], sim_data1['edges'][2],
                    hist_nxs2, hist_nxs_error2, y_edges_nxs2, z_edges_nxs2,
                    sim_data2['hist_sim_masked'], sim_data2['hist_sim_error_masked'], sim_data2['edges'][1], sim_data2['edges'][2],
                    *qz_band(args), y_plot_range, z_plot_range,
                    plot_path, split_view=getattr(args, 'split_view', False)
                )

        records.append(rec)
        save_summary_csv(records, args.output_dir, "fit_summary.csv")

        if np.isnan(loss):
            loss = 1e9
        run.record(dict(entry, loss=float(loss), record=rec), cached=False)

        background_str = ''
        if fit_background:
            background_keys = ['background'] if 'background' in rec else [key for key in rec if key.startswith('background_s')]
            background_str = " | background = " + ", ".join(f"{rec[key]:.3f}" for key in background_keys)
        # the same loss of the other comparison (image or Qy profile of the Qz band), for information
        other_key = args.loss_function if objective_key != args.loss_function else f"{args.loss_function}_1d"
        other_str = f" ({other_key} = {rec[other_key]:.4f})" if other_key in rec else ''
        print_progress(f"{point_string(display_point)} --> {objective_key} = {loss:.4f}{other_str}{background_str}", eval_start_time)
        return loss

    def points_to_simulate(points: List[np.ndarray]) -> List[np.ndarray]:
        """The points of a generation that objective_function will simulate, in order: not answered from the cache
        (the same look-ahead as EvaluationCache.next_cached) and within the bounds."""
        entries, position = run.cache.entries, run.cache.position
        selected = []
        for x in points:
            if position < len(entries):
                entry = entries[position]
                if entry['phase'] == phase[0] and fit_restart.same_point(entry['x'], x):
                    position += 1
                    continue
                position = len(entries)  # the replay ends here (next_cached discards the rest)
            values = [int(np.round(val)) if is_integer(name) else float(val) for name, val in zip(param_names, x)]
            if any((low is not None and val < low) or (high is not None and val > high) for val, (low, high) in zip(values, bounds)):
                continue
            selected.append(x)
        return selected

    def de_batch_map(func, points):
        """mg_fit --de_parallel: simulate the points of a generation together, then let scipy's func (the objective)
        evaluate them one by one with these simulations."""
        points = list(points)
        prefetched.clear()
        to_simulate = points_to_simulate(points)
        if to_simulate:
            t0 = time.time()
            values = [[int(np.round(val)) if is_integer(name) else float(val) for name, val in zip(param_names, x)] for x in to_simulate]
            results1 = simulate_points([{name: v[idx] for name, idx in s1_map.items()} for v in values], args, particles, particle_type)
            results2 = (simulate_points([{name: v[idx] for name, idx in s2_map.items()} for v in values], args2, particles2, particle_type2)
                        if is_joint_fit else [None] * len(values))
            for x, r1, r2 in zip(to_simulate, results1, results2):
                prefetched[x_key(x)] = (r1, r2)
            elapsed = time.time() - t0
            logger.info(f"DE generation: {len(to_simulate)} of {len(points)} points simulated together in {elapsed:.1f} s "
                        f"({elapsed / len(to_simulate):.2f} s per point)")
        losses = [func(x) for x in points]
        prefetched.clear()
        return losses

    phases = []  # (description, scipy result)
    try:
        if optimizer == 'differential-evolution':
            de_objective = objective_function
            if continuation:
                de_objective = known_population_objective(objective_function, continuation['population'], continuation['energies'], bounds)
            opt_res = fit_optimize.run_differential_evolution(
                de_objective, bounds, x0, integer_mask, args.popsize, args.max_evals, args.fatol, getattr(args, 'seed', None),
                init=continuation['population'] if continuation else None, stream=eval_offset,
                batch_map=de_batch_map if getattr(args, 'de_parallel', False) else None)
            phases.append(("differential evolution", opt_res))
            if polish_method:
                logger.info(f"\n========== POLISH: {polish_method} from the DE best (loss {opt_res.fun:.4f}) ==========")
                phase[0] = 'polish'
                polish_res, _ = fit_optimize.polish(objective_function, opt_res.x, bounds, integer_mask, polish_method,
                                                    args.polish_max_evals, args.polish_xatol, args.polish_fatol)
                phases.append((f"polish ({polish_method})", polish_res))
        else:
            opt_res, _ = fit_optimize.run_local(objective_function, x0, bounds, optimizer, args.max_evals, args.xatol,
                                                args.fatol, integer_mask)
            phases.append((optimizer, opt_res))
    except BaseException as err:
        if not run._terminated:
            run.finish('failed', f"{type(err).__name__}: {err}")
        raise

    total_runtime = time.time() - start_total_time
    new_evals = max(1, run.new_evaluations)
    valid = [r for r in records if not np.isnan(r[objective_key])]
    best_rec = min(valid, key=lambda r: r[objective_key]) if valid else None

    def save_best_fit() -> List[str]:
        """Simulate the best point once more (seeded: the same simulation as its evaluation) and save it as best_fit
        (and best_fit_s2 for sample 2 of a joint fit), the input of mg_plot --compare_fits; check its loss."""
        values = [int(np.round(best_rec[n])) if is_integer(n) else float(best_rec[n]) for n in param_names]
        png_backup, args.png = args.png, False
        logger.info(f"\nSimulating the best point (evaluation #{best_rec['eval_index']}) once more to save it (--no_save_best skips this)")
        try:
            metrics1, _, _ = run_simulation_evaluation(
                {name: values[idx] for name, idx in s1_map.items()}, args, particles, particle_type, hist_nxs,
                hist_nxs_error, y_edges_nxs, z_edges_nxs, mask, label_prefix='best_fit', save_simulation_output=True,
                mcpl_metadata=mcpl_metadata, save_name='best_fit')
            loss = metrics1[objective_key]
            if is_joint_fit:
                png2_backup, args2.png = args2.png, False
                metrics2, _, _ = run_simulation_evaluation(
                    {name: values[idx] for name, idx in s2_map.items()}, args2, particles2, particle_type2, hist_nxs2,
                    hist_nxs_error2, y_edges_nxs2, z_edges_nxs2, mask2, label_prefix='best_fit_s2',
                    save_simulation_output=True, mcpl_metadata=mcpl_metadata2, save_name='best_fit_s2')
                args2.png = png2_backup
                loss = loss + metrics2[objective_key]
        finally:
            args.png = png_backup
        recorded = float(best_rec[objective_key])
        if np.isclose(loss, recorded, rtol=1e-9, atol=0):
            logger.info(f"Best point saved; its {objective_key} {loss:.6g} is that of evaluation #{best_rec['eval_index']}")
        else:
            logger.warning(f"WARNING: the saved best point gives {objective_key} {loss:.6g}, but evaluation #{best_rec['eval_index']} "
                           f"recorded {recorded:.6g} (an evaluation retraced from another machine or code version?)")
        return sorted(f for f in os.listdir(args.output_dir) if f.startswith('best_fit') and f.endswith(('.h5', '.npz')))

    main_res = phases[0][1]
    fit_results_lines = [
        f"Optimizer Success: {main_res.success}",
        f"Optimizer Message: {main_res.message}",
    ]
    for name, res in phases[1:]:
        fit_results_lines += [f"Polish Success: {res.success}", f"Polish Message: {res.message}"]
    for name, res in phases:
        fit_results_lines.append(f"Phase {name}: best loss {res.fun:.4f}, {res.nfev} evaluations")
    if best_rec is not None:
        fit_results_lines.append(f"Best Loss ({objective_key}): {best_rec[objective_key]:.4f}")
        fit_results_lines.append(f"Best Evaluation: #{best_rec['eval_index']}" + (f" (phase {best_rec['phase']})" if 'phase' in best_rec else ''))
        fit_results_lines.append("Optimal Parameters:")
        for k in param_names:
            v = best_rec[k]
            fit_results_lines.append(f"  {k} = {int(v) if is_integer(k) else format_fit_value(float(v))}")
    if fit_background and best_rec is not None:
        if 'background' in best_rec:
            fit_results_lines.append(f"  background = {best_rec['background']:.4f} [counts per pixel] "
                                     f"(fitted flat background of the best evaluation, #{best_rec['eval_index']})")
        elif 'background_slice1' in best_rec:
            slice_backgrounds = ", ".join(f"{best_rec[key]:.4f}" for key in best_rec if key.startswith('background_slice'))
            fit_results_lines.append(f"  background = {slice_backgrounds} (wavelength slices) [counts per pixel] "
                                     f"(fitted flat backgrounds of the best evaluation, #{best_rec['eval_index']})")
        else:
            fit_results_lines.append(f"  background = {best_rec['background_sample1']:.4f} (sample 1), "
                                     f"{best_rec['background_sample2']:.4f} (sample 2) [counts per pixel] "
                                     f"(fitted flat backgrounds of the best evaluation, #{best_rec['eval_index']})")

    fit_results_lines.extend([
        "\n--- Runtime Statistics ---",
        f"Total Runtime (this run): {format_time(total_runtime)} ({total_runtime:.2f}s)",
        f"Average Iteration Runtime (new evaluations): {total_runtime / new_evals:.2f}s",
        f"Evaluations: {eval_counter[0]} ({run.new_evaluations} simulated in this run, {run.cached_used} retraced from the cache)"
    ])

    extra_summary_text = "\n".join(fit_results_lines)

    save_and_print_summary(records, args.output_dir, "fit_summary.csv", "Optimization", extra_summary_text=extra_summary_text, sort_key=objective_key)

    result = {'message': str(phases[-1][1].message), 'objective': objective_key,
              'phases': [{'name': name, 'success': bool(res.success), 'message': str(res.message), 'best_loss': float(res.fun),
                          'evaluations': int(res.nfev), 'budget_exhausted': 'maximum number' in str(res.message).lower()}
                         for name, res in phases]}
    if best_rec is not None:
        result.update(best_loss=float(best_rec[objective_key]), best_eval_index=int(best_rec['eval_index']),
                      best_parameters={k: best_rec[k] for k in param_names})
        if not getattr(args, 'no_save_best', False):
            try:
                result['best_fit_files'] = save_best_fit()
            except Exception as error:  # never lose a finished fit over the extra file
                logger.warning(f"WARNING: the best point could not be simulated and saved: {error!r}")
    run.finish('finished', result['message'], result)

    if args.gif:
        create_fit_evolution_gif(args.output_dir, is_joint=is_joint_fit)



def run_parameter_scan(
    args: Any,
    particles: Any,
    particle_type: str,
    hist_nxs: np.ndarray,
    hist_nxs_error: np.ndarray,
    y_edges_nxs: np.ndarray,
    z_edges_nxs: np.ndarray,
    mask: np.ndarray,
    mcpl_metadata: Optional[Dict[str, Any]] = None
) -> None:
    """
    Execute a parameter scan (grid sweep) over specified variables.

    Parameters
    ----------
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
    mcpl_metadata : dict, optional
        MCPL source metadata (from `get_particles`) to embed in saved scipp results.
    """
    scanned_params = parse_scan_arguments(args.scan)
    keys = list(scanned_params.keys())
    value_lists = [scanned_params[k] for k in keys]

    grid = []
    for combo in itertools.product(*value_lists):
        grid.append(dict(zip(keys, combo)))

    total_evals = len(grid)
    logger.info(f"Starting parameter scan with {total_evals} configurations...")

    records = []
    start_total_time = time.time()

    for idx, grid_point in enumerate(grid):
        iter_start_time = time.time()
        current_count = idx + 1
        logger.info(f"\n[{current_count}/{total_evals}] Running simulation with: {grid_point}")
        metrics, record, _ = run_simulation_evaluation(
            grid_point, args, particles, particle_type, hist_nxs, hist_nxs_error, y_edges_nxs, z_edges_nxs, mask,
            label_prefix="sim", save_simulation_output=True, mcpl_metadata=mcpl_metadata
        )

        iter_duration = time.time() - iter_start_time
        total_elapsed = time.time() - start_total_time
        avg_iter_time = total_elapsed / current_count
        remaining = total_evals - current_count
        eta = avg_iter_time * max(0, remaining)

        background_str = ''.join(f", {key}={value:.3f}" for key, value in background_entries(metrics).items()) \
            if getattr(args, 'fit_background', False) else ''
        loss_str = ', '.join(f"{key}={metrics[key]:.4e}" if key.startswith('log_residual') else f"{key}={metrics[key]:.4f}"
                             for key in loss_keys(metrics))
        logger.info(f"Fit results: {loss_str}{background_str} | Iter: {iter_duration:.2f}s | Avg: {avg_iter_time:.2f}s | ETA: {format_time(eta)}")
        records.append(record)
        save_summary_csv(records, args.output_dir, "scan_summary.csv")

    total_runtime = time.time() - start_total_time
    avg_iter_runtime = total_runtime / max(1, total_evals)

    runtime_summary_lines = [
        "--- Runtime Statistics ---",
        f"Total Runtime: {format_time(total_runtime)} ({total_runtime:.2f}s)",
        f"Average Iteration Runtime: {avg_iter_runtime:.2f}s",
        f"Total Configurations Scanned: {total_evals}"
    ]
    extra_summary_text = "\n".join(runtime_summary_lines)

    save_and_print_summary(records, args.output_dir, "scan_summary.csv", "Scan", extra_summary_text=extra_summary_text, sort_key=objective_loss_key(args))
