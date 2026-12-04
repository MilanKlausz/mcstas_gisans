"""
The exposure of a measurement (exposure.py, review A-10): --proton_charge and --reactor_power scale the simulated
rates like an equivalent --experiment_time at the source strength of the McStas model; --experiment_time alone works
as before (the fallback, also for planning a measurement).
"""
import argparse
import sys

import h5py
import numpy as np
import pytest

from mcstas_gisans import fit_driver
from mcstas_gisans import fit_data
from mcstas_gisans import exposure
from mcstas_gisans.exposure import (add_exposure_options, check_exposure_options, equivalent_experiment_time,
                                    read_proton_charge, read_reactor_power)
from mcstas_gisans.instrument_defaults import resolve_instrument_parameters

PAPER_SIM = "data/paper/bornagain_output/d22_1e9_silica_100nm_air_sampling_long.h5"


def _isis_file(path, charge_uah, duration=100.0):
    with h5py.File(path, 'w') as f:
        raw = f.create_group('raw_data_1')
        raw['proton_charge'] = np.array([charge_uah], dtype=np.float32)
        raw['proton_charge'].attrs['units'] = b'uAh'
        raw['duration'] = np.array([duration], dtype=np.float32)
    return str(path)


def _ill_file(path, power_mw, duration):
    with h5py.File(path, 'w') as f:
        f['entry0/reactor_power'] = np.array([power_mw], dtype=np.float32)
        f['entry0/reactor_power'].attrs['units'] = b'Kw'   # as in the ILL files (the values are MW)
        f['entry0/duration'] = np.array([duration], dtype=np.float32)
    return str(path)


def _args(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment_time', type=float, default=None)
    parser.add_argument('--nxs', nargs='+', default=None)
    add_exposure_options(parser)
    args = parser.parse_args(argv)
    check_exposure_options(args, parser)
    return args


def test_readers(tmp_path):
    assert read_proton_charge(_isis_file(tmp_path / 'a.nxs', 40.0)) == pytest.approx(40.0)
    ill = _ill_file(tmp_path / 'b.nxs', 42.15, 60.0)
    assert read_reactor_power(ill) == pytest.approx(42.15)
    assert read_proton_charge(ill) is None
    assert read_reactor_power(str(tmp_path / 'a.nxs')) is None


def test_experiment_time_alone_is_unchanged():
    args = _args(['--experiment_time', '10800'])
    assert equivalent_experiment_time(args, resolve_instrument_parameters('d22')) == 10800.0
    assert equivalent_experiment_time(_args([]), resolve_instrument_parameters('d22')) is None


def test_proton_charge_given_and_from_files(tmp_path, capsys):
    sans2d = resolve_instrument_parameters('sans2d')   # model per 1 uA
    assert equivalent_experiment_time(_args(['--proton_charge', '100']), sans2d) == pytest.approx(100 * 3600.0)
    files = [_isis_file(tmp_path / 'a.nxs', 40.0), _isis_file(tmp_path / 'b.nxs', 2.5)]
    args = _args(['--proton_charge', 'nxs', '--nxs'] + files)
    assert equivalent_experiment_time(args, sans2d) == pytest.approx(42.5 * 3600.0)
    assert 'proton charge 42.5 uAh' in capsys.readouterr().out
    # another reference current (--source_reference): the rates are per second at 2 uA
    args = _args(['--proton_charge', '100', '--source_reference', '2'])
    assert equivalent_experiment_time(args, sans2d) == pytest.approx(100 * 3600.0 / 2)


def test_reactor_power(tmp_path):
    d22 = resolve_instrument_parameters('d22')
    with pytest.raises(ValueError, match='source_reference'):   # D22: the power of the model's source is not known
        equivalent_experiment_time(_args(['--experiment_time', '60', '--reactor_power', '42.15']), d22)
    args = _args(['--experiment_time', '60', '--reactor_power', '42.15', '--source_reference', '58'])
    assert equivalent_experiment_time(args, d22) == pytest.approx(60 * 42.15 / 58)
    files = [_ill_file(tmp_path / 'a.nxs', 40.0, 60.0), _ill_file(tmp_path / 'b.nxs', 50.0, 180.0)]
    args = _args(['--experiment_time', '240', '--reactor_power', 'nxs', '--source_reference', '50', '--nxs'] + files)
    assert equivalent_experiment_time(args, d22) == pytest.approx(240 * 47.5 / 50)   # duration-weighted mean power


@pytest.mark.parametrize("argv, message", [
    (['--proton_charge', '10', '--experiment_time', '5'], 'replaces --experiment_time'),
    (['--reactor_power', '50'], 'give the measurement time'),
    (['--proton_charge', 'nxs'], 'give them with --nxs'),
    (['--proton_charge', '-1'], 'positive number'),
    (['--proton_charge', '1', '--reactor_power', '50', '--experiment_time', '1'], 'give one of them'),
])
def test_invalid_combinations(argv, message, capsys):
    with pytest.raises(SystemExit):
        _args(argv)
    assert message in capsys.readouterr().err


def test_mg_plot_scales_with_the_equivalent_time(monkeypatch):
    """mg_plot multiplies the simulated rates by the equivalent time (the same code path as --experiment_time)."""
    from mcstas_gisans import plot
    from mcstas_gisans.plot_cli import create_argparser, parse_args
    times = []
    monkeypatch.setattr(plot, 'upscale_simple', lambda hist, error, time, background: (times.append(time) or (hist, error)))
    for argv in (['--experiment_time', '120'],
                 ['--experiment_time', '120', '--reactor_power', '45', '--source_reference', '60']):
        monkeypatch.setattr(sys, 'argv', ['mg_plot', '-f', PAPER_SIM] + argv)
        plot.get_datasets(parse_args(create_argparser()))
    assert times == pytest.approx([120.0, 120.0 * 45 / 60])


def test_mg_fit_uses_the_equivalent_time_and_compares_the_given_time_with_the_files(tmp_path):
    files = [_isis_file(tmp_path / 'a.nxs', 40.0, duration=3807.0)]
    args = argparse.Namespace(experiment_time=None, proton_charge='nxs', reactor_power=None, source_reference=None,
                              nxs=files, instrument_params=resolve_instrument_parameters('sans2d'))
    fit_data.resolve_exposure(args)
    assert args.experiment_time == pytest.approx(40.0 * 3600.0)
    assert fit_data.measurement_time(args) is None      # no time given: nothing to compare with the duration of the files
    # joint fits: sample 2 takes the proton charge of its own files
    args.nxs2 = [_isis_file(tmp_path / 'b.nxs', 10.0)]
    args2 = fit_driver.make_secondary_args(args)
    assert args2.experiment_time == pytest.approx(10.0 * 3600.0)
    assert args.experiment_time == pytest.approx(40.0 * 3600.0)
