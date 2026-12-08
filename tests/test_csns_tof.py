"""
CSNS VSANS measured data (review C-06, B-01 stage 4): the reader of CSNS NeXus histograms (nexus_reader.read_csns_tof_counts,
only reading), the placement of the CSNS pixel numbers in the two D3 banks (Detector.flat_index_of), and the TOF
comparison of mg_fit (--wavelength_slice) and mg_plot on a detector of banks, with a synthetic CSNS file.
"""
import csv
import os
import re
import subprocess
import sys

import h5py
import numpy as np
import pytest

from mcstas_gisans.instrument import Instrument
from mcstas_gisans.instrument_defaults import resolve_instrument_parameters
from mcstas_gisans.nexus_reader import get_nxs_format, read_csns_tof_counts, read_tof_counts

D22_MCPL = "tests/data/d22_1e8/test_events.mcpl.gz"
D22_MCPL_SOURCE_SAMPLE_DISTANCE = 29.372   # see test_tof_fit.py
MODULES = {'module31': 1311000001, 'module32': 1321000001}


def write_csns(path, counts_of_module, tof_edges_us, extra_module=True):
    """A minimal CSNS detector.nxs: csns/instrument/<module>/{histogram_data, pixel_id, time_of_flight} (rows of the
    histograms in the order of pixel_id flattened, 64 tubes x 250 pixels), run metadata."""
    with h5py.File(path, 'w') as f:
        csns = f.create_group('csns')
        csns.attrs['NX_class'] = 'NXentry'
        instrument = csns.create_group('instrument')
        instrument.attrs['NX_class'] = 'NXinstrument'
        modules = dict(counts_of_module)
        if extra_module:   # a D4-like module that the D3 instrument does not read
            modules['module4'] = np.zeros((16, len(tof_edges_us) - 1), dtype=np.int32)
        for name, counts in modules.items():
            group = instrument.create_group(name)
            group.attrs['NX_class'] = 'NXdetector'
            first = MODULES.get(name, 1411000001)
            shape = (64, 250) if name in MODULES else (4, 4)
            group['pixel_id'] = first + np.arange(shape[0] * shape[1]).reshape(shape)
            group['histogram_data'] = np.asarray(counts, dtype=np.int32)
            group['time_of_flight'] = np.asarray(tof_edges_us, dtype=np.int32)
        csns['Freq_ratio'] = 2.0
        csns['run_no'] = b'RUN0000001'
        csns['start_time_utc'] = b'2026-11-01 10:00:00'
        csns['end_time_utc'] = b'2026-11-01 11:00:00'
        csns['proton_charge'] = np.float32(12.5)


def test_csns_reader_only_reads(tmp_path):
    edges = np.arange(16733, 16733 + 80 * 4, 80)
    rng = np.random.default_rng(3)
    counts = {name: rng.poisson(1.0, (16000, 3)) for name in MODULES}
    path = str(tmp_path / 'detector.nxs')
    write_csns(path, counts, edges)
    assert get_nxs_format(path) == 'csns'
    data = read_csns_tof_counts(path, ['module31', 'module32'])
    np.testing.assert_array_equal(data['counts'], np.concatenate([counts['module31'], counts['module32']]))
    assert data['detector_number'][0] == 1311000001 and data['detector_number'][16000] == 1321000001
    np.testing.assert_allclose(data['tof_edges'], edges * 1e-6)
    assert data['duration'] == pytest.approx(3600.0) and data['frequency_ratio'] == 2.0
    assert data['title'] == 'RUN0000001' and data['proton_charge'] == pytest.approx(12.5)
    assert set(read_csns_tof_counts(path)['modules']) == {'module31', 'module32', 'module4'}
    with pytest.raises(KeyError, match='module99'):
        read_csns_tof_counts(path, ['module99'])
    assert read_tof_counts(path, modules=['module31'])['counts'].shape == (16000, 3)


def test_csns_pixels_are_placed_in_the_d3_banks():
    """pixel_id 13m1000001 + tube * 250 + pixel goes to the flat index of (bank m, tube, pixel)."""
    det = Instrument(resolve_instrument_parameters('csns_vsans'), 0.3, None, 2).detector
    numbers = np.array([1311000001, 1311000001 + 5 * 250 + 7, 1321000001 + 63 * 250 + 249, 1411000001])
    index, found = det.flat_index_of(numbers)
    np.testing.assert_array_equal(found, [True, True, True, False])
    np.testing.assert_array_equal(index[:3], [0, 5 * 250 + 7, 16000 + 63 * 250 + 249])
    positions = det.get_pixel_positions(11.5)
    assert positions[index[1], 0] < 0 < positions[index[2], 0]   # module31 at -x, module32 at +x


def _synthetic_d3_measurement(path, seed=5):
    """Poisson counts (mean 0.02) in every D3 pixel and TOF bin of 55-70 ms (the wavelengths of the D22 test beam)."""
    edges = np.arange(55000, 70001, 250)
    rng = np.random.default_rng(seed)
    write_csns(path, {name: rng.poisson(0.02, (16000, len(edges) - 1)) for name in MODULES}, edges)


def _fit_row(tmp_path, nxs, extra):
    cmd = [
        sys.executable, "-m", "mcstas_gisans.fit", D22_MCPL,
        "--instrument", "csns_vsans", "--instrument_nominal_source_sample_distance", str(D22_MCPL_SOURCE_SAMPLE_DISTANCE),
        "--no_t0_correction", "--no_mcpl_filtering", "--wavelength_slice", "5.6", "6.0", "--wavelength_slice", "6.0", "6.4",
        "--model", "silica_100nm_air", "--sample_arguments", "radius=51;interferenceRange=5;latticeParameter=114",
        "--sample_size_y", "0.10", "--sample_size_x", "0.10", "--alpha", "0.24", "--sample_orientation", "2",
        "--allow_sample_miss", "--outgoing_directions_horizontal", "12", "--outgoing_directions_vertical", "8",
        "--specular", "specular_simulation", "--nxs", nxs, "--experiment_time", "3600", "--fit_background",
        "--mask_qz_min_cut", "0.02", "--mask_qz_max_cut", "0.2",
        "--q_min", "0.08", "--q_max", "0.1", "--fit", "radius", "51", "40", "60", "--max_evals", "1",
        "--parallel_processes", "2", "--bornagain_number_of_threads", "1",
        "--output_dir", str(tmp_path), "--seed", "7",
    ] + extra
    res = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, MPLBACKEND="Agg"))
    if res.returncode != 0:
        pytest.fail(f"mg_fit failed:\n{res.stderr[-4000:]}\n{res.stdout[-4000:]}")
    with open(tmp_path / "fit_summary.csv") as f:
        return list(csv.DictReader(f.read().splitlines()))[0], res.stdout


def test_tof_fit_on_the_two_d3_banks(tmp_path):
    """mg_fit --wavelength_slice with csns_vsans (two banks) and a CSNS file: one evaluation, finite losses, the fitted
    flat background (0.02 counts per pixel and TOF bin, 17 bins of 0.25 ms per 0.4 AA slice: about 0.34)."""
    nxs = str(tmp_path / "detector.nxs")
    _synthetic_d3_measurement(nxs)
    row, out = _fit_row(tmp_path, nxs, ["--png"])
    assert "Fit Eval #1/1: radius=51.0000" in out
    assert re.search(r"RUN0000001', \d+ counts on the detector", out)
    total = float(row["poisson_deviance"])
    assert np.isfinite(total) and total > 0
    for key in ("background_slice1", "background_slice2"):
        assert 0.2 < float(row[key]) < 0.5
    assert (tmp_path / "fit_eval_1_radius_51.0.png").exists()


def test_tof_fit_on_banks_skips_directions_aimed_only_at_masked_pixels(tmp_path):
    """--simulate_mask_angle_range on a detector of banks: the angle window and the skipped directions come from the
    pixels of the banks (Detector.get_pixels_angle_range, run._bank_directions_reaching_region); the losses stay as
    with --keep_masked_directions."""
    nxs = str(tmp_path / "detector.nxs")
    _synthetic_d3_measurement(nxs)
    (tmp_path / "skip").mkdir()
    (tmp_path / "keep").mkdir()
    extra = ["--mask_qy_range", "-0.03", "0.03", "--simulate_mask_angle_range"]
    skipped, out_skip = _fit_row(tmp_path / "skip", nxs, extra)
    kept, out_keep = _fit_row(tmp_path / "keep", nxs, extra + ["--keep_masked_directions"])
    assert "Directions aimed only at masked pixels, not simulated:" in out_skip
    n_skipped, n_total = map(int, re.search(r"not simulated: (\d+) of (\d+)", out_skip).groups())
    assert 0.05 < n_skipped / n_total < 0.98, (n_skipped, n_total)
    for key in ("poisson_deviance_slice1", "poisson_deviance_slice2"):
        assert float(skipped[key]) == pytest.approx(float(kept[key]), rel=0.02)


def test_csns_pixel_numbers_must_match_the_instrument(tmp_path):
    """A CSNS file read with an instrument whose banks have other pixel numbers stops with an explanation."""
    nxs = str(tmp_path / "detector.nxs")
    _synthetic_d3_measurement(nxs)
    with h5py.File(nxs, 'a') as f:
        ids = f['csns/instrument/module32/pixel_id'][()]
        f['csns/instrument/module32/pixel_id'][...] = ids + 10**7   # 1331...: not a D3 bank
    res = subprocess.run([sys.executable, "-m", "mcstas_gisans.fit", D22_MCPL, "-i", "csns_vsans", "--no_t0_correction",
                          "--no_mcpl_filtering", "--wavelength_slice", "5.6", "6.0", "--nxs", nxs, "--experiment_time",
                          "3600", "--scan", "radius", "51", "--output_dir", str(tmp_path / "out")],
                         capture_output=True, text=True)
    assert res.returncode != 0
    assert "are not pixels of the instrument detector" in res.stderr + res.stdout


def test_mg_plot_of_a_csns_file(tmp_path):
    nxs = str(tmp_path / "detector.nxs")
    _synthetic_d3_measurement(nxs)
    out = tmp_path / "plot.png"
    res = subprocess.run([sys.executable, "-m", "mcstas_gisans.plot", "--nxs", nxs, "-i", "csns_vsans",
                          "--instrument_nominal_source_sample_distance", str(D22_MCPL_SOURCE_SAMPLE_DISTANCE),
                          "--sample_orientation", "2", "--alpha", "0.24", "--wavelength_slice", "5.6", "6.0",
                          "--savename", str(out.with_suffix('')), "--png", "-v"],
                         capture_output=True, text=True, env=dict(os.environ, MPLBACKEND="Agg"))
    assert res.returncode == 0, res.stderr[-3000:]
    assert list(tmp_path.glob("plot*.png")), res.stdout
