"""
End-to-end differential-evolution fit with a real sample, simulation and measurement (review F-04b): the fit runs,
writes its state and summary, and a fit continued with a larger --max_evals replays the cached evaluations and then
gives exactly the evaluations of an uninterrupted fit with that budget. Slow (about a minute): `pytest -m slow`.
"""
import csv
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIT = [sys.executable, '-m', 'mcstas_gisans.fit', 'tests/data/d22_1e8/test_events.mcpl.gz',
       '--instrument', 'd22', '--intensity_factor', '0.2084', '--wavelength_selected', '6.0',
       '--model', 'silica_100nm_air', '--sample_arguments', 'radius=51;interferenceRange=5;latticeParameter=114',
       '--sample_size_y', '0.10', '--sample_size_x', '0.10', '--alpha', '0.24', '--outgoing_directions', '15',
       '--allow_sample_miss', '--specular', 'include_specular', '--use_avg_materials', '--sample_orientation', '2',
       '--instrument_detector_centre_offset', '0.290838', '-0.016061', '--seed', '3',
       '--nxs', 'data/paper/d22_measurement/073174.nxs', '--experiment_time', '10800', '--background', '1.6',
       '--mask_qy_min_cut', '-0.2', '--mask_qy_max_cut', '0.2', '--mask_qz_min_cut', '0.03', '--mask_qz_max_cut', '0.3',
       '--fit', 'radius', '51', '45', '57', '--optimizer', 'differential-evolution', '--popsize', '1',
       '--parallel_processes', '4', '--bornagain_number_of_threads', '1']


def _fit(output_dir, max_evals):
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, 'src') + os.pathsep + os.environ.get('PYTHONPATH', ''))
    result = subprocess.run(FIT + ['--max_evals', str(max_evals), '--output_dir', str(output_dir)], cwd=ROOT, env=env,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    return result.stdout


def _evaluations(output_dir):
    """(eval_index, radius, poisson_deviance) of every evaluation, from the CSV part of fit_summary.csv."""
    with open(os.path.join(output_dir, 'fit_summary.csv')) as f:
        lines = f.read().split('\n\n')[0].splitlines()  # the readable summary table follows after a blank line
    rows = list(csv.DictReader(lines))
    return sorted((int(r['eval_index']), float(r['radius']), float(r['poisson_deviance'])) for r in rows)


@pytest.mark.slow
def test_de_fit_runs_and_its_continuation_equals_an_uninterrupted_fit(tmp_path):
    # scipy's smallest DE population is 5: --max_evals 5 is the initial population, 10 one more generation
    out = _fit(tmp_path / 'continued', 5)
    assert "5 simulated in this run" in out
    state = json.load(open(tmp_path / 'continued' / 'fit_state.json'))
    assert state  # the state of the fit is written
    first = _evaluations(tmp_path / 'continued')
    assert len(first) == 5
    out = _fit(tmp_path / 'continued', 10)
    assert "5 retraced from the cache" in out and "5 simulated in this run" in out
    continued = _evaluations(tmp_path / 'continued')
    assert continued[:5] == first
    _fit(tmp_path / 'direct', 10)
    assert _evaluations(tmp_path / 'direct') == continued


@pytest.mark.slow
def test_finished_fit_saves_its_best_point_for_compare_fits(tmp_path):
    """H-05: the best point is simulated once more at the end (seeded: the same loss as its evaluation) and saved as
    best_fit.h5; mg_plot --compare_fits rebuilds the fit's data from it and reproduces the recorded loss."""
    import matplotlib
    matplotlib.use('Agg')
    out = _fit(tmp_path / 'fit', 5)
    assert "Best point saved" in out and "WARNING: the saved best point" not in out
    assert os.path.exists(tmp_path / 'fit' / 'best_fit.h5')
    state = json.load(open(tmp_path / 'fit' / 'fit_state.json'))
    assert state['result']['best_fit_files'] == ['best_fit.h5']
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    cwd = os.getcwd()
    try:
        os.chdir(ROOT)
        from mcstas_gisans.fit_compare import compare_fits_figure, load_fit
        fit = load_fit(str(tmp_path / 'fit'))
        assert fit['samples'][0]['loss'] == pytest.approx(state['result']['best_loss'], rel=1e-9)
        compare_fits_figure([str(tmp_path / 'fit'), str(tmp_path / 'fit')]).savefig(tmp_path / 'compare.png')
    finally:
        os.chdir(cwd)
    assert os.path.getsize(tmp_path / 'compare.png') > 0
