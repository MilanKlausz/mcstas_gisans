"""
mg_plot --compare_fits (review H-05): the comparison figure of the best points of several fits from their output
directories, e.g. a new result next to the previous best.

For every fit directory: the best evaluation (fit_state.json, fit_evaluations.jsonl) and its simulation, which
mg_fit saves at the end of a fit (best_fit.h5, best_fit_s2.h5 for sample 2 of a joint fit). The measured data, the
mask, the exposure and the background are those of the fit: the options are read from the provenance of best_fit.h5
and the measured data are prepared with mg_fit's own code (fit_data.prepare_experimental_data), so the figure shows
exactly what was fitted. The loss of the best point is recomputed from these and checked against the recorded one.

The figure has one column per fit and, per sample, a row of split views of the full detector (measured for Qy < 0,
simulated expected counts incl. the fitted background for Qy > 0, common colour scale) and a row with the Qy profile
of the band (the fit's --q_min/--q_max or --band_exit_angle): the measured counts, one line of expected counts per fit,
and the Qy bins that took part in the fit highlighted. Monochromatic fits only (TOF fits save best_fit*.npz, which
mg_plot shows directly).
"""
import argparse
import contextlib
import io
import json
import os
from typing import Any, Dict, List

import numpy as np

FIT_COLORS = ('red', 'blue', 'green', 'orange', 'purple', 'brown', 'magenta', 'cyan')
_SAMPLE_FILES = ('best_fit.h5', 'best_fit_s2.h5')


def _best_record(directory: str, eval_index: int) -> Dict[str, Any]:
    with open(os.path.join(directory, 'fit_evaluations.jsonl')) as f:
        for line in f:
            if line.strip():
                entry = json.loads(line)
                if entry.get('eval_index') == eval_index and entry.get('record') is not None:
                    return entry['record']
    raise ValueError(f"{directory}: evaluation #{eval_index} is not in fit_evaluations.jsonl")


def _fit_args(dg: Any) -> argparse.Namespace:
    """The options of the fit from the provenance of its saved simulation (derived arrays are left out)."""
    values = json.loads(dg['provenance']['cli_args_json'].value)
    values = {k: v for k, v in values.items() if not (isinstance(v, str) and v.startswith('<'))}
    # file options given as relative paths: relative to the directory the fit ran in (recorded since 2026-12)
    cwd = dg['provenance']['working_directory'].value if 'working_directory' in dg['provenance'] else None
    for key in ('nxs', 'nxs2', 'filename', 'filename2', 'intensity_factor_spectrum'):
        value = values.get(key)
        if value is None:
            continue
        paths = [value] if isinstance(value, str) else list(value)
        resolved = [p if os.path.isabs(p) or os.path.exists(p) or cwd is None else os.path.join(cwd, p) for p in paths]
        missing = [p for p in resolved if not os.path.exists(p)]
        if missing and key.startswith('nxs'):
            raise FileNotFoundError(f"--{key} of the fit not found: {missing} (relative paths are relative to the directory "
                                    f"the fit ran in" + (f", {cwd})" if cwd else "; run mg_plot from there)"))
        values[key] = resolved[0] if isinstance(value, str) else resolved
    args = argparse.Namespace(**values)
    args.png, args.mask_view, args.gif = False, False, False
    return args


def load_fit(directory: str, verbose: bool = False) -> Dict[str, Any]:
    """The best point of a fit and, per sample, the measured and the simulated data as the fit compared them."""
    from .fit_data import prepare_experimental_data
    from .fit_loss import calculate_fitness, has_qz_band
    from .input_output import load_scipp_file
    from .parameters import build_instrument

    state_path = os.path.join(directory, 'fit_state.json')
    if not os.path.exists(state_path):
        raise ValueError(f"{directory}: no fit_state.json (not an mg_fit output directory)")
    with open(state_path) as f:
        state = json.load(f)
    result = state.get('result') or {}
    if 'best_eval_index' not in result:
        raise ValueError(f"{directory}: the fit has no finished result (status '{state.get('status')}')")
    files = [name for name in _SAMPLE_FILES if os.path.exists(os.path.join(directory, name))]
    if not files:
        npz = [name for name in os.listdir(directory) if name.startswith('best_fit') and name.endswith('.npz')]
        raise ValueError(f"{directory}: no best_fit.h5" + (" (a TOF fit: show its best_fit*.npz with mg_plot -f)" if npz else
                         " (made by mg_fit at the end of a fit since 2026-12; run the fit again with a larger --max_evals "
                         "to continue it, or simulate the best point with mg_run)"))
    record = _best_record(directory, result['best_eval_index'])
    objective = result.get('objective', 'poisson_deviance')
    joint = len(files) == 2
    samples = []
    for index, name in enumerate(files, start=1):
        dg = load_scipp_file(os.path.join(directory, name))
        args = _fit_args(dg)
        with contextlib.redirect_stdout(io.StringIO()) if not verbose else contextlib.nullcontext():
            hist_nxs, _, y_edges, z_edges, mask, hist_raw, _ = prepare_experimental_data(args)
        instrument = build_instrument(args, 'neutron')
        data = dg['data']
        shape = (instrument.detector.pixels_x_nexus, instrument.detector.pixels_y_nexus)
        rate = instrument.detector.coords.rotate_detector_image(np.asarray(data.values).reshape(shape))
        rate_error = instrument.detector.coords.rotate_detector_image(np.sqrt(np.asarray(data.variances).reshape(shape)))
        key = 'background' if not joint else f'background_sample{index}'
        background = record.get(key, args.background if args.background is not None else 0.0)
        expected = rate * args.experiment_time + background
        mc_error = rate_error * args.experiment_time
        # the loss of the best point from these data: the same as the fit's (a check of the reconstruction)
        loss_key = args.loss_function
        recorded = record.get(loss_key if not joint else f'{loss_key}_sample{index}')
        loss = calculate_fitness(hist_nxs, expected, mc_error)[loss_key]
        if recorded is not None and not np.isclose(loss, recorded, rtol=1e-6):
            print(f"WARNING: {directory}/{name}: {loss_key} {loss:.6g} from the saved simulation, but the fit recorded "
                  f"{recorded:.6g}")
        band = getattr(args, 'band_pixels', None)
        q_band = (args.q_min, args.q_max) if has_qz_band(args) else None
        samples.append({'args': args, 'hist_raw': hist_raw, 'hist_nxs': hist_nxs, 'mask': mask, 'expected': expected,
                        'mc_error': mc_error, 'y_edges': y_edges, 'z_edges': z_edges, 'background': background,
                        'band': band, 'q_band': q_band, 'loss': loss, 'nxs': list(np.atleast_1d(args.nxs))})
    return {'directory': directory, 'name': os.path.basename(os.path.normpath(directory)), 'objective': objective,
            'best_loss': result.get('best_loss'), 'best_eval_index': result['best_eval_index'],
            'parameters': result.get('best_parameters', {}), 'samples': samples}


def _profile(sample: Dict[str, Any], q_band, hist_measured: np.ndarray):
    from .fit_loss import qz_band_profile
    q_min, q_max = q_band if q_band is not None else (0.0, 0.0)
    return qz_band_profile(hist_measured, sample['expected'], sample['mc_error'], sample['z_edges'], q_min, q_max,
                           band=sample['band'])


def _parameter_text(fit: Dict[str, Any]) -> str:
    def value(v):
        return f"{v:.4g}" if isinstance(v, float) else str(v)
    return ', '.join(f"{k} {value(v)}" for k, v in fit['parameters'].items())


def compare_fits_figure(directories: List[str], q_band=None, y_plot_range=None, z_plot_range=None,
                        intensity_min: float = 1.0):
    """The figure of the module docstring; q_band (q_min, q_max) overrides the band of the fits' profiles."""
    import matplotlib.pyplot as plt
    from matplotlib import gridspec
    from .plotting_utils import split_plot_2d

    fits = [load_fit(directory) for directory in directories]
    n_samples = min(len(fit['samples']) for fit in fits)
    if any(len(fit['samples']) != n_samples for fit in fits):
        print("WARNING: joint and single-sample fits are compared: only the first sample is shown.")
    for s in range(n_samples):
        reference = fits[0]['samples'][s]['nxs']
        for fit in fits[1:]:
            if [os.path.basename(p) for p in fit['samples'][s]['nxs']] != [os.path.basename(p) for p in reference]:
                print(f"WARNING: sample {s + 1}: {fit['name']} was fitted to other measured files ({fit['samples'][s]['nxs']}) "
                      f"than {fits[0]['name']} ({reference}); each map shows its own measurement, the profile the first.")

    n_fits = len(fits)
    figure = plt.figure(figsize=(6.5 * n_fits + 1.5, 10 * n_samples))
    grid = gridspec.GridSpec(2 * n_samples, n_fits, figure=figure, height_ratios=[1.6, 1.0] * n_samples)
    vmax = max(np.nanmax([np.nanmax(f['samples'][s]['hist_raw']), np.nanmax(f['samples'][s]['expected'])])
               for f in fits for s in range(n_samples))
    for s in range(n_samples):
        for column, fit in enumerate(fits):
            sample = fit['samples'][s]
            ax = figure.add_subplot(grid[2 * s, column])
            title = (f"{fit['name']}" + (f" (sample {s + 1})" if n_samples > 1 else '') + f"\n{_parameter_text(fit)}\n"
                     f"background {sample['background']:.3g}, {fit['objective']} {fit['best_loss']:.4g} "
                     f"(eval #{fit['best_eval_index']})")
            split_plot_2d(sample['hist_raw'], sample['y_edges'], sample['z_edges'], sample['expected'],
                                 sample['y_edges'], sample['z_edges'], 'measured', 'simulated (expected)', title, ax=ax,
                                 intensity_min=intensity_min, intensity_max=vmax, y_range=y_plot_range,
                                 z_range=z_plot_range, add_colorbar=column == n_fits - 1)
        # the Qy profile of the band: measured counts, expected counts of every fit, the fitted Qy bins highlighted
        ax = figure.add_subplot(grid[2 * s + 1, :])
        first = fits[0]['samples'][s]
        band = q_band if q_band is not None else first['q_band']
        if band is None and first['band'] is None:
            ax.text(0.5, 0.5, 'no band of a 1D profile (give --q_min/--q_max)', ha='center', transform=ax.transAxes)
            continue
        y_edges = first['y_edges']
        centres = 0.5 * (y_edges[1:] + y_edges[:-1])
        counts_all, _, _, _ = _profile(first, band, first['hist_raw'])
        counts_fitted, _, _, _ = _profile(first, band, first['hist_nxs'])
        fitted = np.isfinite(counts_fitted)
        for i in np.flatnonzero(fitted):
            ax.axvspan(y_edges[i], y_edges[i + 1], color=(1.0, 0.85, 0.85), linewidth=0, zorder=0)
        shown = np.isfinite(counts_all)
        ax.errorbar(centres[shown], counts_all[shown], yerr=np.sqrt(np.maximum(counts_all[shown], 0)), fmt='o',
                    color='black', markersize=3, label='measured', zorder=3)
        for column, fit in enumerate(fits):
            sample = fit['samples'][s]
            _, expected, _, _ = _profile(sample, band, sample['hist_raw'])
            ax.plot(centres[shown], expected[shown], '-', color=FIT_COLORS[column % len(FIT_COLORS)], zorder=2,
                    label=f"{fit['name']} (expected counts)")
        what = (f"Qz {band[0]:g}-{band[1]:g} 1/nm" if band is not None else 'the exit-angle band of the fit')
        ax.set_title(f"Qy profile of {what}" + (f", sample {s + 1}" if n_samples > 1 else '')
                     + " (shaded: the Qy bins with fitted pixels)")
        ax.set_xlabel('Qy [1/nm]')
        ax.set_ylabel('counts per Qy bin')
        ax.set_yscale('log')
        if y_plot_range is not None:
            ax.set_xlim(y_plot_range)
        ax.legend(fontsize='small')
    figure.tight_layout()
    return figure
