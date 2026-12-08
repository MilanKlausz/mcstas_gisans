"""
Wavelength lookup tables (review A-01, wavelength_table.py): reading a table of the essreduce format with scipp only,
its interpolation and masking, the conversion of the instrument (Instrument.tof_to_wavelength: the table, or exactly
h t / (m L) without one), the TOF slices and the events with a table, mg_fit with --instrument_wavelength_table, and
building a table from an MCPL file with essreduce (skipped without essreduce, which needs Python >= 3.12).
"""
import csv
import os
import subprocess
import sys

import numpy as np
import pytest
import scipp as sc

from mcstas_gisans.gisans_graph import H_OVER_MN
from mcstas_gisans.instrument import Instrument
from mcstas_gisans.instrument_defaults import resolve_instrument_parameters
from mcstas_gisans.wavelength_table import WavelengthTable, load_table

EMISSION_US = 300.0   # a constant emission time of the synthetic source


def write_table(path, emission_us=EMISSION_US, period_us=100_000.0, distances=(20.0, 45.0), noisy_below_us=None):
    """A table in the essreduce LookupTable.save_hdf5 format for a source that emits every wavelength
    emission_us after the time zero: lambda = h (t - emission) / (m L)."""
    distance = np.linspace(*distances, int(round((distances[1] - distances[0]) / 0.2)) + 1)   # 0.2 m steps
    eto = np.linspace(0.0, period_us, 401)
    wavelength = H_OVER_MN * np.clip(eto[None, :] - emission_us, 0, None) * 1e-6 / distance[:, None]
    variances = (1e-4 * wavelength) ** 2
    if noisy_below_us is not None:
        variances[:, eto < noisy_below_us] = (0.5 * wavelength[:, eto < noisy_below_us]) ** 2
    array = sc.DataArray(sc.array(dims=['distance', 'event_time_offset'], values=wavelength, variances=variances,
                                  unit='angstrom'),
                         coords={'distance': sc.array(dims=['distance'], values=distance, unit='m'),
                                 'event_time_offset': sc.array(dims=['event_time_offset'], values=eto, unit='us')})
    sc.DataGroup({'array': array, 'pulse_period': sc.scalar(period_us, unit='us'), 'pulse_stride': 1,
                  'distance_resolution': sc.scalar(1.0, unit='m'),
                  'time_resolution': sc.scalar(250.0, unit='us')}).save_hdf5(str(path))
    return str(path)


def test_table_is_read_and_interpolated(tmp_path):
    table = WavelengthTable.load(write_table(tmp_path / 't.h5'))
    t = np.array([0.05, 0.06, 0.0712])
    L = np.array([31.2, 40.0, 33.3])
    # bilinear interpolation: exact in time, second order in distance (lambda ~ 1 / L): 1e-5 for 0.2 m steps
    np.testing.assert_allclose(table(t, L), H_OVER_MN * (t - EMISSION_US * 1e-6) / L, rtol=2e-5)
    # a time beyond the frame is folded into it (the table holds one frame)
    np.testing.assert_allclose(table(0.15, 40.0), table(0.05, 40.0), rtol=1e-12)
    assert np.isnan(table(0.05, 50.0))             # outside the distances of the table
    np.testing.assert_allclose(table.emission_offsets(40.0)[100:110], EMISSION_US, atol=1e-6)


def test_uncertain_cells_are_masked(tmp_path):
    table = WavelengthTable.load(write_table(tmp_path / 't.h5', noisy_below_us=30_000.0))
    assert np.isnan(table(0.02, 40.0)) and np.isfinite(table(0.05, 40.0))
    assert np.isfinite(WavelengthTable.load(str(tmp_path / 't.h5'), relative_error_limit=1.0)(0.02, 40.0))


def test_not_a_table(tmp_path):
    sc.DataGroup({'x': sc.scalar(1.0)}).save_hdf5(str(tmp_path / 'x.h5'))
    with pytest.raises(ValueError, match='not a wavelength lookup table'):
        WavelengthTable.load(str(tmp_path / 'x.h5'))


def sans2d(table=None, alpha=0.3):
    params = resolve_instrument_parameters('sans2d')
    if table:
        params['wavelength_table'] = table
    return Instrument(params, alpha, None, 1)


def test_without_a_table_the_conversion_is_exactly_h_t_over_m_l():
    from mcstas_gisans.tof_slices import tof_to_wavelength
    inst = sans2d()
    t, L = np.random.default_rng(1).uniform(0.01, 0.09, 100), np.random.default_rng(2).uniform(25, 35, 100)
    np.testing.assert_array_equal(inst.tof_to_wavelength(t, L), tof_to_wavelength(t, L))
    with pytest.raises(ValueError, match='TOF instruments only'):
        params = resolve_instrument_parameters('d22')
        params['wavelength_table'] = 'x.h5'
        Instrument(params, 0.3, 6.0, 1)


def test_tof_bins_and_slices_use_the_table(tmp_path):
    from mcstas_gisans.tof_slices import build_wavelength_slices, tof_bin_wavelengths
    table = write_table(tmp_path / 't.h5')
    plain, with_table = sans2d(), sans2d(table)
    edges = np.arange(0.050, 0.060, 0.0005)
    lam_plain = tof_bin_wavelengths(plain, edges, plain.nominal_source_sample_distance)
    lam_table = tof_bin_wavelengths(with_table, edges, with_table.nominal_source_sample_distance)
    # the table removes the emission time: lambda_table = lambda_plain - h emission / (m L)
    positions = plain.detector.get_pixel_positions(plain.sample_detector_distance)
    L = plain.nominal_source_sample_distance + np.linalg.norm(positions, axis=1)
    np.testing.assert_allclose(lam_plain - lam_table, np.broadcast_to((H_OVER_MN * EMISSION_US * 1e-6 / L)[:, None], lam_plain.shape),
                               rtol=0, atol=2e-5 * lam_plain.max())
    slices, first, last = build_wavelength_slices(with_table, edges, [(6.0, 6.5)], with_table.nominal_source_sample_distance)
    in_slice = slices[0].q_index >= 0
    centres = lam_table[:, first:last]
    assert np.all((centres[in_slice] >= 6.0) & (centres[in_slice] < 6.5))


def test_events_get_the_wavelength_of_the_table(tmp_path):
    from mcstas_gisans.event_nexus import tof_events
    inst_plain, inst_table = sans2d(), sans2d(write_table(tmp_path / 't.h5'))
    positions = inst_plain.detector.get_pixel_positions(inst_plain.sample_detector_distance)
    pixels = np.array([10, 20000, 61000], dtype=np.int32)
    tof = np.array([0.051, 0.055, 0.058])
    events = tof_events(pixels, tof, np.ones(3), positions)
    plain = inst_plain.compute_q_scipp(events).bins.concat().value
    table = inst_table.compute_q_scipp(events).bins.concat().value
    L = inst_plain.nominal_source_sample_distance + np.linalg.norm(positions[pixels], axis=1)
    order = np.argsort(pixels)
    np.testing.assert_allclose(table.coords['wavelength'].values, (H_OVER_MN * (tof - EMISSION_US * 1e-6) / L)[order],
                               rtol=2e-5)
    np.testing.assert_allclose(plain.coords['wavelength'].values, (H_OVER_MN * tof / L)[order], rtol=1e-12)
    # Q scales with 1 / lambda
    ratio = plain.coords['wavelength'].values / table.coords['wavelength'].values
    np.testing.assert_allclose(table.coords['Qy'].values, plain.coords['Qy'].values * ratio, rtol=1e-6, atol=1e-12)


def test_mg_fit_with_a_wavelength_table(tmp_path):
    """mg_fit --wavelength_slice --instrument_wavelength_table: one evaluation runs, uses the table (log) and gives
    other losses than without it (the TOF bins of the slice move by the emission time)."""
    sys.path.insert(0, os.path.dirname(__file__))
    import test_tof_fit
    nxs = str(tmp_path / "s.nxs")
    test_tof_fit._synthetic_measurement(nxs)
    table = write_table(tmp_path / 't.h5', distances=(25.0, 45.0))
    rows = []
    for name, extra in (('plain', []), ('table', ['--instrument_wavelength_table', table])):
        out = tmp_path / name
        cmd = [sys.executable, "-m", "mcstas_gisans.fit", test_tof_fit.D22_MCPL, "--instrument", "sans2d",
               "--instrument_nominal_source_sample_distance", str(test_tof_fit.D22_MCPL_SOURCE_SAMPLE_DISTANCE),
               "--no_t0_correction", "--wavelength_slice", "5.6", "6.0", "--model", "silica_100nm_air",
               "--sample_arguments", "radius=51;interferenceRange=5;latticeParameter=114", "--alpha", "0.24",
               "--allow_sample_miss", "--outgoing_directions", "6", "--specular", "specular_simulation", "--nxs", nxs,
               "--experiment_time", "3600", "--fit_background", "--mask_qz_min_cut", "0.02", "--mask_qz_max_cut", "0.2",
               "--q_min", "0.08", "--q_max", "0.1", "--scan", "radius", "51", "--parallel_processes", "2",
               "--bornagain_number_of_threads", "1", "--output_dir", str(out), "--seed", "7"] + extra
        res = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, MPLBACKEND="Agg"))
        assert res.returncode == 0, res.stderr[-3000:] + res.stdout[-3000:]
        assert ("wavelength lookup table" in res.stdout) == (name == 'table')
        with open(out / "scan_summary.csv") as f:
            rows.append(next(csv.DictReader(f)))
    assert float(rows[0]['poisson_deviance']) != float(rows[1]['poisson_deviance'])
    assert np.isfinite(float(rows[1]['poisson_deviance']))


def test_build_a_table_from_mcpl(tmp_path):
    """With essreduce: the table of the D22 test beam (MCPL 29.272 m from the McStas source) reproduces the wavelength
    of its neutrons from their time over the path (no emission time spread beyond the MCPL plane)."""
    pytest.importorskip('ess.reduce', reason='essreduce (Python >= 3.12) is not installed')
    from mcstas_gisans.wavelength_table import build_table_from_mcpl
    out = str(tmp_path / 'd22.h5')
    build_table_from_mcpl('tests/data/d22_1e8/test_events.mcpl.gz', 29.272, (29.3, 50.0), 14.0, output=out,
                          time_resolution_us=100.0)
    table = load_table(out, relative_error_limit=0.05)
    import mcpl
    with mcpl.MCPLFile('tests/data/d22_1e8/test_events.mcpl.gz') as f:
        block = next(iter(f.particle_blocks))
        t = np.asarray(block.time, dtype=float) * 1e-3
        lam = 9.044567 / np.sqrt(np.asarray(block.ekin, dtype=float) * 1e9)
    L = 40.0
    t_det = t + (L - 29.272) * lam / H_OVER_MN
    got = table(t_det, L)
    ok = np.isfinite(got)
    assert ok.mean() > 0.9
    assert np.average(np.abs(got[ok] - lam[ok]) / lam[ok]) < 0.01
