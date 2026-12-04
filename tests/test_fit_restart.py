"""
Tests of the output-directory state of mg_fit (fit_restart): an interrupted fit continued in the same directory
retraces its evaluations from fit_evaluations.jsonl without simulating them and ends exactly as an uninterrupted
fit; finished fits and fits with other settings are not touched; --overwrite starts from scratch.
"""
import csv
import json
import os
import signal
from types import SimpleNamespace

import numpy as np
import pytest

import mcstas_gisans.fit as fit
from mcstas_gisans import fit_driver
from mcstas_gisans import fit_optimize, fit_restart
from mcstas_gisans.fit import run_automated_fit


class _Stop(Exception):
    pass


def _loss(p):
    return (p["radius"] - 52.3) ** 2 / 10 + (p["vf"] - 0.61) ** 2 * 50 + 0.2 * (p["size"] - 4) ** 2 + 0.1 * np.sin(p["radius"])


def _mock(monkeypatch, calls, stop_after=None, action=None, batches=None):
    """The simulation: a deterministic loss; after stop_after simulations it stops (raises, or runs action).
    simulate_points (--de_parallel) returns markers of its points, appended to `batches`; an evaluation given one
    (result=) must be that of its own point."""
    def simulate_points(grid_points, args_eval, particles, particle_type):
        if batches is not None:
            batches.append([dict(g) for g in grid_points])
        return [{'grid_point': dict(g)} for g in grid_points]

    def evaluation(grid_point, args_eval, *args, **kwargs):
        if kwargs.get('result') is not None:
            assert kwargs['result']['grid_point'] == grid_point
        if stop_after is not None and len(calls) == stop_after:
            if action is not None:
                action()
            raise _Stop()
        calls.append(dict(grid_point))
        loss = _loss(grid_point)
        return {'poisson_deviance': loss, 'reduced_chi2': loss, 'log_residual': loss, 'mc_to_poisson_variance': 0.0}, {}, {}
    monkeypatch.setattr(fit_driver, "run_simulation_evaluation", evaluation)
    monkeypatch.setattr(fit_driver, "simulate_points", simulate_points)


def _args(output_dir, **kwargs):
    values = dict(fit=[["radius", "50.0", "40.0", "60.0"], ["vf", "0.5", "0.3", "0.9"], ["size", "3", "2", "6"]],
                  fit2=None, fit_common=None, nxs2=None, fit_integer=[["size"]], optimizer="differential-evolution",
                  popsize=2, max_evals=48, loss_function="poisson_deviance", xatol=0.01, fatol=1e-9, gif=False,
                  seed=11, seed_given=True, de_continue=None, polish=None, polish_max_evals=40, polish_xatol=0.002,
                  polish_fatol=0.002, overwrite=False, output_dir=str(output_dir))
    values.update(kwargs)
    return SimpleNamespace(**values)


def _run(args):
    run_automated_fit(args, particles=[], particle_type="neutron", hist_nxs=None, hist_nxs_error=None,
                      y_edges_nxs=None, z_edges_nxs=None, mask=None)


def _summary(directory):
    with open(os.path.join(directory, "fit_summary.csv"), newline='') as f:
        rows = [r for r in csv.DictReader(f) if (r.get('eval_index') or '').isdigit()]
    return sorted(rows, key=lambda r: int(r['eval_index']))


def _state(directory):
    with open(os.path.join(directory, fit_restart.STATE_FILE)) as f:
        return json.load(f)


def _points(rows):
    return [(r['phase'], float(r['radius']), float(r['vf']), int(r['size']), float(r['poisson_deviance'])) for r in rows]


CASES = {
    "de": dict(optimizer="differential-evolution"),
    "de+nelder-mead polish": dict(optimizer="differential-evolution", polish="nelder-mead"),
    "de+powell polish": dict(optimizer="differential-evolution", polish="powell"),
    "de parallel": dict(optimizer="differential-evolution", de_parallel=True),
    "de parallel+nelder-mead polish": dict(optimizer="differential-evolution", polish="nelder-mead", de_parallel=True),
    "nelder-mead": dict(optimizer="nelder-mead", max_evals=60),
    "powell": dict(optimizer="powell", max_evals=60),
}


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("stop_fraction", [0.2, 0.75])
def test_interrupted_fit_continues_exactly_as_an_uninterrupted_one(monkeypatch, tmp_path, case, stop_fraction):
    kwargs = CASES[case]
    reference_calls = []
    _mock(monkeypatch, reference_calls)
    _run(_args(tmp_path / "reference", **kwargs))
    reference = _points(_summary(tmp_path / "reference"))
    total = len(reference_calls)
    assert total == len(reference) > 10

    stop = int(total * stop_fraction)          # within the DE or within the polish
    first = []
    _mock(monkeypatch, first, stop_after=stop)
    with pytest.raises(_Stop):
        _run(_args(tmp_path / "interrupted", **kwargs))
    assert _state(tmp_path / "interrupted")['status'] == 'failed'
    assert len(_summary(tmp_path / "interrupted")) == stop

    second = []
    _mock(monkeypatch, second)
    _run(_args(tmp_path / "interrupted", **kwargs))       # the same command again
    assert len(second) == total - stop                    # only the missing evaluations are simulated
    assert _points(_summary(tmp_path / "interrupted")) == reference
    state = _state(tmp_path / "interrupted")
    assert state['status'] == 'finished'
    assert [s['cached_evaluations'] for s in state['segments']] == [0, stop]
    assert [s['new_evaluations'] for s in state['segments']] == [stop, total - stop]


def test_de_parallel_simulates_each_generation_together_and_only_the_missing_points(monkeypatch, tmp_path):
    """--de_parallel: the DE points are simulated generation by generation (simulate_points), every evaluation uses
    the simulation of its own point, and a continued fit simulates exactly the evaluations that are missing."""
    kwargs = dict(optimizer="differential-evolution", de_parallel=True)
    reference_calls, reference_batches = [], []
    _mock(monkeypatch, reference_calls, batches=reference_batches)
    _run(_args(tmp_path / "reference", **kwargs))
    total = len(reference_calls)
    population = fit_optimize.de_population_size(3, 2)
    assert [len(b) for b in reference_batches] == [population] * (total // population)
    assert [g for b in reference_batches for g in b] == reference_calls     # each point simulated once, in order

    stop = population + 2                      # inside the second generation
    _mock(monkeypatch, [], stop_after=stop)
    with pytest.raises(_Stop):
        _run(_args(tmp_path / "interrupted", **kwargs))
    second, second_batches = [], []
    _mock(monkeypatch, second, batches=second_batches)
    _run(_args(tmp_path / "interrupted", **kwargs))
    simulated = [g for b in second_batches for g in b]
    assert simulated == second == reference_calls[stop:]                    # the cached ones are not simulated again
    assert _points(_summary(tmp_path / "interrupted")) == _points(_summary(tmp_path / "reference"))


def test_de_parallel_is_another_valid_de_path(monkeypatch, tmp_path):
    """--de_parallel (deferred updating) gives other trial points than the default, and finds the minimum as well."""
    _mock(monkeypatch, [])
    _run(_args(tmp_path / "immediate", max_evals=240))
    _mock(monkeypatch, [])
    _run(_args(tmp_path / "deferred", max_evals=240, de_parallel=True))
    immediate, deferred = _points(_summary(tmp_path / "immediate")), _points(_summary(tmp_path / "deferred"))
    population = fit_optimize.de_population_size(3, 2)
    assert immediate[:population] == deferred[:population]                  # the same initial population
    assert immediate != deferred
    best = lambda points: min(points, key=lambda p: p[-1])
    assert best(deferred)[3] == best(immediate)[3] == 4                    # the integer parameter
    assert abs(best(deferred)[-1] - best(immediate)[-1]) < 0.2


def test_polish_improves_on_the_de_best_and_keeps_the_integers(monkeypatch, tmp_path):
    calls = []
    _mock(monkeypatch, calls)
    _run(_args(tmp_path, polish="nelder-mead", fatol=0.05))
    rows = _summary(tmp_path)
    de = [r for r in rows if r['phase'] == 'de']
    polish = [r for r in rows if r['phase'] == 'polish']
    assert de and polish
    best_de = min(de, key=lambda r: float(r['poisson_deviance']))
    assert {r['size'] for r in polish} == {best_de['size']}           # the integer stays at its DE value
    assert min(float(r['poisson_deviance']) for r in polish) <= float(best_de['poisson_deviance'])
    assert _state(tmp_path)['result']['best_eval_index'] in [int(r['eval_index']) for r in rows]


def test_finished_fit_is_not_run_again(monkeypatch, tmp_path):
    _mock(monkeypatch, [])
    _run(_args(tmp_path))
    calls = []
    _mock(monkeypatch, calls)
    with pytest.raises(SystemExit, match="FINISHED"):
        _run(_args(tmp_path))
    assert calls == []


def test_other_settings_are_refused_with_the_differences(monkeypatch, tmp_path):
    _mock(monkeypatch, [], stop_after=10)
    with pytest.raises(_Stop):
        _run(_args(tmp_path))
    calls = []
    _mock(monkeypatch, calls)
    with pytest.raises(SystemExit, match=r"other settings(.|\n)*fit:"):
        _run(_args(tmp_path, fit=[["radius", "50.0", "40.0", "70.0"], ["vf", "0.5", "0.3", "0.9"], ["size", "3", "2", "6"]]))
    assert calls == []
    _run(_args(tmp_path, max_evals=60))      # a larger budget is not another setting


def test_overwrite_starts_from_scratch(monkeypatch, tmp_path):
    first = []
    _mock(monkeypatch, first)
    _run(_args(tmp_path))
    second = []
    _mock(monkeypatch, second)
    _run(_args(tmp_path, overwrite=True))
    assert len(second) == len(first)
    assert len(_summary(tmp_path)) == len(first)
    assert len(_state(tmp_path)['segments']) == 1


def test_summary_without_state_is_not_continued(monkeypatch, tmp_path):
    (tmp_path / "fit_summary.csv").write_text("radius,eval_index,poisson_deviance\n50,1,3.0\n")
    _mock(monkeypatch, [])
    with pytest.raises(SystemExit, match="without fit_state.json"):
        _run(_args(tmp_path))


def test_continuation_without_seed_uses_the_seed_of_the_fit(monkeypatch, tmp_path):
    reference = []
    _mock(monkeypatch, reference)
    _run(_args(tmp_path / "reference"))
    _mock(monkeypatch, [], stop_after=15)
    with pytest.raises(_Stop):
        _run(_args(tmp_path / "fit"))
    second = []
    _mock(monkeypatch, second)
    _run(_args(tmp_path / "fit", seed=987654321, seed_given=False))   # a random default seed: replaced by the stored one
    assert len(second) == len(reference) - 15
    assert _points(_summary(tmp_path / "fit")) == _points(_summary(tmp_path / "reference"))


def test_sigterm_records_interrupted_and_the_fit_continues(monkeypatch, tmp_path):
    reference = []
    _mock(monkeypatch, reference)
    _run(_args(tmp_path / "reference"))
    _mock(monkeypatch, [], stop_after=20, action=lambda: os.kill(os.getpid(), signal.SIGTERM))
    with pytest.raises(SystemExit) as stop:
        _run(_args(tmp_path / "fit"))
    assert stop.value.code == 128 + signal.SIGTERM
    assert _state(tmp_path / "fit")['status'] == 'interrupted'
    second = []
    _mock(monkeypatch, second)
    _run(_args(tmp_path / "fit"))
    assert len(second) == len(reference) - 20
    assert _points(_summary(tmp_path / "fit")) == _points(_summary(tmp_path / "reference"))


def test_incomplete_last_cache_line_is_redone(monkeypatch, tmp_path):
    reference = []
    _mock(monkeypatch, reference)
    _run(_args(tmp_path / "reference"))
    _mock(monkeypatch, [], stop_after=12)
    with pytest.raises(_Stop):
        _run(_args(tmp_path / "fit"))
    cache = tmp_path / "fit" / fit_restart.CACHE_FILE
    text = cache.read_text()
    cache.write_text(text[:-40])               # the last line cut, as by a kill while it was written
    second = []
    _mock(monkeypatch, second)
    _run(_args(tmp_path / "fit"))
    assert len(second) == len(reference) - 11
    assert _points(_summary(tmp_path / "fit")) == _points(_summary(tmp_path / "reference"))


def test_diverging_path_drops_the_rest_of_the_cache(monkeypatch, tmp_path, capsys):
    _mock(monkeypatch, [], stop_after=20)
    with pytest.raises(_Stop):
        _run(_args(tmp_path))
    cache = tmp_path / fit_restart.CACHE_FILE
    entries = [json.loads(line) for line in cache.read_text().splitlines()]
    entries[10]['x'][0] += 1e-6                # as if the optimiser asked for another point there
    cache.write_text("".join(json.dumps(e) + "\n" for e in entries))
    second = []
    _mock(monkeypatch, second)
    _run(_args(tmp_path))
    assert "its path differs from the earlier run" in capsys.readouterr().out
    state = _state(tmp_path)
    assert state['status'] == 'finished' and state['segments'][-1]['cached_evaluations'] == 10


def test_last_bit_differences_of_another_machine_still_replay_the_cache(monkeypatch, tmp_path, capsys):
    """A continued fit on another CPU/BLAS may get parameter vectors that differ in the last bits: they are recognised
    (fit_restart.REPLAY_RTOL) and the fit retraces its path instead of simulating everything again (review D-06); the
    change of machine is reported."""
    reference = []
    _mock(monkeypatch, reference)
    _run(_args(tmp_path / "reference"))
    _mock(monkeypatch, [], stop_after=20)
    with pytest.raises(_Stop):
        _run(_args(tmp_path / "fit"))
    cache = tmp_path / "fit" / fit_restart.CACHE_FILE
    entries = [json.loads(line) for line in cache.read_text().splitlines()]
    for entry in entries:
        entry['x'] = [v * (1 + 3e-16) for v in entry['x']]   # the last bits differ
    cache.write_text("".join(json.dumps(e) + "\n" for e in entries))
    state = _state(tmp_path / "fit")
    state['environment']['machine'] = 'x86_64' if state['environment']['machine'] != 'x86_64' else 'arm64'
    (tmp_path / "fit" / fit_restart.STATE_FILE).write_text(json.dumps(state))
    capsys.readouterr()
    second = []
    _mock(monkeypatch, second)
    _run(_args(tmp_path / "fit"))
    out = capsys.readouterr().out
    assert "WARNING: the fit was started with machine" in out
    assert "its path differs" not in out
    assert len(second) == len(reference) - 20
    assert _state(tmp_path / "fit")['segments'][-1]['cached_evaluations'] == 20


def test_same_point_tolerance():
    assert fit_restart.same_point([1.0, -2e-6, 0.0], np.array([1.0 + 1e-15, -2e-6 * (1 - 1e-15), 0.0]))
    assert not fit_restart.same_point([1.0, 2.0], [1.0, 2.0 + 1e-9])
    assert not fit_restart.same_point([0.0], [1e-300])
    assert not fit_restart.same_point([1.0, 2.0], [1.0])


@pytest.mark.parametrize("polish", [None, "nelder-mead"])
def test_fit_that_ran_out_of_evaluations_continues_with_a_larger_budget(monkeypatch, tmp_path, polish):
    reference = []
    _mock(monkeypatch, reference)
    _run(_args(tmp_path / "reference", max_evals=96, polish=polish))
    first = []
    _mock(monkeypatch, first)
    _run(_args(tmp_path / "fit", max_evals=48, polish=polish))
    assert _state(tmp_path / "fit")['result']['phases'][0]['budget_exhausted']
    _mock(monkeypatch, [])
    with pytest.raises(SystemExit, match="ran out of evaluations"):
        _run(_args(tmp_path / "fit", max_evals=48, polish=polish))     # the same budget: nothing to do
    second = []
    _mock(monkeypatch, second)
    _run(_args(tmp_path / "fit", max_evals=96, polish=polish))         # larger budget: the DE goes on
    assert _points(_summary(tmp_path / "fit")) == _points(_summary(tmp_path / "reference"))
    de_first = len([c for c in first]) if polish is None else 48
    assert len(second) == len(reference) - de_first


def test_sigterm_in_a_worker_process_only_exits(monkeypatch, tmp_path):
    """The simulation workers inherit the handler (and slurm signals every process): they must not touch the state."""
    run = fit_restart.prepare_output_dir(_args(tmp_path), fit_restart.settings_fingerprint(_args(tmp_path)))
    installed = {}
    monkeypatch.setattr(signal, "signal", lambda sig, handler: installed.setdefault(sig, handler))
    run.install_signal_handlers()
    exits = []
    monkeypatch.setattr(os, "_exit", lambda code: exits.append(code))
    real_pid = os.getpid()
    monkeypatch.setattr(os, "getpid", lambda: real_pid + 1)       # as in a forked worker
    installed[signal.SIGTERM](signal.SIGTERM, None)
    assert exits == [128 + signal.SIGTERM]
    assert _state(tmp_path)['status'] == 'running'                # untouched


def test_summary_csv_is_replaced_atomically(tmp_path, monkeypatch):
    """fit_summary.csv is written to a temporary file and renamed (review D-04): a kill while writing leaves the
    previous complete table, and no temporary file stays behind."""
    fit.save_summary_csv([{'a': 1, 'loss': 0.5}], str(tmp_path), "fit_summary.csv")
    first = (tmp_path / "fit_summary.csv").read_text()

    def killed_rename(src, dst):
        raise KeyboardInterrupt("killed while writing")
    monkeypatch.setattr(fit.os, "replace", killed_rename)
    with pytest.raises(KeyboardInterrupt):
        fit.save_summary_csv([{'a': 1, 'loss': 0.5}, {'a': 2, 'loss': 0.4}], str(tmp_path), "fit_summary.csv")
    assert (tmp_path / "fit_summary.csv").read_text() == first
    monkeypatch.undo()
    fit.save_summary_csv([{'a': 1, 'loss': 0.5}, {'a': 2, 'loss': 0.4}], str(tmp_path), "fit_summary.csv")
    assert len((tmp_path / "fit_summary.csv").read_text().splitlines()) == 3
    leftovers = [p.name for p in tmp_path.iterdir() if p.name.endswith('.tmp')]
    assert len(leftovers) <= 1  # only the one of the simulated kill (a real kill leaves at most that one)


def test_leftover_temporary_files_of_a_killed_run_are_removed(monkeypatch, tmp_path):
    _mock(monkeypatch, [], stop_after=5)
    with pytest.raises(_Stop):
        _run(_args(tmp_path))
    leftovers = [tmp_path / "fit_summary.csv.12345.tmp", tmp_path / "fit_state.json.12345.tmp",
                 tmp_path / "fit_evaluations.jsonl.tmp"]
    for path in leftovers:
        path.write_text("partial")
    (tmp_path / "other.tmp").write_text("not ours")
    _mock(monkeypatch, [])
    _run(_args(tmp_path))
    assert not any(path.exists() for path in leftovers)
    assert (tmp_path / "other.tmp").exists()
    assert _state(tmp_path)['status'] == 'finished'


def test_settings_contain_only_options_and_the_instrument(tmp_path):
    """D-02: with the parser's option names, attributes derived later never enter the settings; the resolved
    instrument parameters do (a changed default geometry stops a continuation), without the source normalisation."""
    args = _args(tmp_path, instrument_params={'name': 'sans2d', 'sample_detector_distance': 12.0,
                                              'source_reference': {'proton_current': 1.0}},
                 derived_later=[1, 2], tof_slices='<derived>')
    names = set(vars(_args(tmp_path))) - {'output_dir'}
    settings = fit_restart.settings_fingerprint(args, names)
    assert 'derived_later' not in settings and 'tof_slices' not in settings
    assert settings['instrument_params'] == {'name': 'sans2d', 'sample_detector_distance': 12.0}
    assert settings['fit'] == _builtin_fit(args)


def _builtin_fit(args):
    return [list(f) for f in args.fit]


def test_a_fit_of_an_older_version_continues_unless_new_options_are_used():
    old = {'fit': [['radius', '50']], 'instrument_params': {'name': 'sans2d', 'source_reference': {'proton_current': 1.0}},
           'removed_option': None}
    new = {'fit': [['radius', '50']], 'instrument_params': {'name': 'sans2d'}, 'proton_charge': None, 'qy_bins': None}
    assert fit_restart._differences(old, new) == []
    assert fit_restart._differences(old, dict(new, proton_charge='nxs'))          # a new option that is used
    assert fit_restart._differences(dict(old, removed_option=3), new)              # a removed option that was set
    assert fit_restart._differences(old, dict(new, instrument_params={'name': 'sans2d', 'pixels': 2}))  # geometry
