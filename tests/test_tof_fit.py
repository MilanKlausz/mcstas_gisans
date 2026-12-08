"""
Tests for the TOF comparison of mg_fit (--wavelength_slice): the raw ISIS SANS2D reader (nexus_reader.read_sans2d_raw),
the conversion of (pixel, TOF bin) data to the Q histograms of the wavelength slices (tof_slices), the (pixel, TOF bin)
histograms of the simulation (run.process_particles with params['tof_bin_edges']), the selection of the neutrons
that can reach a slice, and a single-evaluation mg_fit smoke test on a synthetic raw SANS2D file with the D22 test MCPL
file (whose neutrons have no emission time: their TOF over L1 + L2 gives their true wavelength).
"""
import csv
import re
import os
import subprocess
import sys

import h5py
import numpy as np
import pytest

from mcstas_gisans.instrument import Instrument
from mcstas_gisans.instrument_defaults import instrument_defaults
from mcstas_gisans.nexus_reader import get_nxs_format, read_sans2d_raw, read_nexus_duration
from mcstas_gisans.particle_calculations import V2L
from mcstas_gisans import tof_slices

D22_MCPL = "tests/data/d22_1e8/test_events.mcpl.gz"
# the neutrons of the D22 test MCPL file travelled 29.272 m from the McStas source to the MCPL plane, 10 cm before the sample
D22_MCPL_SOURCE_SAMPLE_DISTANCE = 29.372


def rear_detector_ids():
    """The detector IDs of the 512 x 120 rear tube detector: d g tt ppp, d = 1, g = 1-5, tt = 0-23, ppp = 0-511."""
    return np.array([1000000 + g * 100000 + tt * 1000 + ppp for g in range(1, 6) for tt in range(24) for ppp in range(512)])


def write_sans2d_raw(path, detector_ids, counts, tof_edges_us, duration=100.0, rear_det_z_mm=11999.0, title="test",
                     events=True):
    """A minimal raw ISIS SANS2D NeXus file: counts (spectra, TOF bins) of the detector IDs after 8 monitors, as the
    histograms of the data acquisition and (events=True) as the same number of events at the TOF bin centres in
    NXevent_data (one pulse), which mg_fit reads (read_sans2d_tof_counts)."""
    counts = np.asarray(counts)
    with h5py.File(path, 'w') as f:
        raw = f.create_group('raw_data_1')
        raw.attrs['NX_class'] = 'NXentry'
        if events:
            spectra = np.arange(9, 9 + len(detector_ids), dtype=np.int32)
            raw['detector_1/spectrum_index'] = spectra
            centres = 0.5 * (np.asarray(tof_edges_us[:-1], dtype=np.float64) + np.asarray(tof_edges_us[1:], dtype=np.float64))
            spectrum_of_cell = np.repeat(spectra, counts.shape[1])
            tof_of_cell = np.tile(centres, counts.shape[0])
            n = counts.ravel().astype(np.int64)
            group = raw.create_group('detector_1_events')
            group.attrs['NX_class'] = 'NXevent_data'
            group['event_id'] = np.repeat(spectrum_of_cell, n).astype(np.uint32)
            group['event_time_offset'] = np.repeat(tof_of_cell, n).astype(np.float32)
            group['event_time_offset'].attrs['units'] = 'microsecond'
            group['event_time_zero'] = np.array([0.0])
            group['event_time_zero'].attrs.update(units='second', offset='2019-10-10T13:01:44')
            group['event_index'] = np.array([0], dtype=np.uint64)
        raw['beamline'] = np.array([b'SANS2D'])
        raw['title'] = np.array([title.encode()])
        raw['duration'] = np.array([duration], dtype=np.float32)
        raw['proton_charge'] = np.array([1.5], dtype=np.float32)
        raw['detector_1/counts'] = np.asarray(counts, dtype=np.int32)[np.newaxis]
        raw['detector_1/time_of_flight'] = np.asarray(tof_edges_us, dtype=np.float32)
        raw['isis_vms_compat/UDET'] = np.concatenate([np.arange(1, 9), detector_ids]).astype(np.int32)
        raw['selog/Rear_Det_Z/value_log/value'] = np.array([rear_det_z_mm], dtype=np.float32)


def sans2d_instrument(alpha=0.3, source_sample_distance=None):
    params = dict(instrument_defaults['sans2d'])
    if source_sample_distance is not None:
        params['nominal_source_sample_distance'] = source_sample_distance
    params['name'] = 'sans2d'
    return Instrument(params, alpha, None, 1)


def test_sans2d_reader_maps_the_detector_ids_to_the_tube_image(tmp_path):
    # (detector ID, expected pixel ix, expected tube row iy): row = 2 * ((g - 1) * 12 + tt // 2) + tt % 2
    spectra = [(1100000, 0, 0), (1101005, 5, 1), (2100000, None, None), (1312300, 300, 60), (1523511, 511, 119),
               (1102007, 7, 2)]
    tof_edges_us = [1000.0, 2000.0, 4000.0, 8000.0]
    counts = np.array([[1, 2, 3], [4, 5, 6], [100, 100, 100], [7, 8, 9], [10, 11, 12], [13, 14, 15]])
    path = str(tmp_path / "SANS2D_test.nxs")
    write_sans2d_raw(path, [s[0] for s in spectra], counts, tof_edges_us, duration=1234.0, rear_det_z_mm=11500.0, title="silica")

    assert get_nxs_format(path) == 'isis_sans2d'
    assert read_nexus_duration(path) == pytest.approx(1234.0)
    data = read_sans2d_raw(path)
    assert data['counts'].shape == (512 * 120, 3)   # pixel list, flat order ix * 120 + iy (review C-06)
    np.testing.assert_array_equal(data['detector_number'], np.arange(512 * 120))
    image = data['counts'].reshape(512, 120, 3)
    for (detector_id, ix, iy), row in zip(spectra, counts):
        if ix is not None:
            np.testing.assert_array_equal(image[ix, iy], row)
    # the front-detector spectrum is not read
    assert image.sum() == counts.sum() - counts[2].sum()
    np.testing.assert_allclose(data['tof_edges'], np.array(tof_edges_us) * 1e-6)
    assert data['duration'] == pytest.approx(1234.0)
    assert data['rear_detector_distance'] == pytest.approx(11.5)
    assert data['title'] == "silica"


def test_a_d22_like_file_is_read_as_an_image(tmp_path):
    path = str(tmp_path / "image.nxs")
    with h5py.File(path, 'w') as f:
        f['entry0/data1/MultiDetector1_data'] = np.zeros((4, 4))
    assert get_nxs_format(path) == 'image'
    assert get_nxs_format(path, 'isis_sans2d') == 'isis_sans2d'


TOF_EDGES = np.arange(40.0, 70.0, 0.25) * 1e-3  # [s]


def test_slice_bins_are_those_with_their_centre_wavelength_in_the_slice():
    instrument = sans2d_instrument()
    slices, first, last = tof_slices.build_wavelength_slices(instrument, TOF_EDGES, [(6.5, 7.5)], 19.2625)
    wavelength_slice = slices[0]
    positions, paths = tof_slices.pixel_path_lengths(instrument, 19.2625)
    centres = 0.5 * (TOF_EDGES[first:last] + TOF_EDGES[first + 1:last + 1])
    wavelengths = V2L * centres[np.newaxis, :] / paths[:, np.newaxis]
    in_slice = (wavelengths >= 6.5) & (wavelengths < 7.5)
    # every bin of the slice is in the common range, and q_index is set exactly for the bins in the slice whose Q is in the grid
    all_centres = 0.5 * (TOF_EDGES[1:] + TOF_EDGES[:-1])
    all_wavelengths = V2L * all_centres[np.newaxis, :] / paths[:, np.newaxis]
    assert np.sum((all_wavelengths >= 6.5) & (all_wavelengths < 7.5)) == np.sum(in_slice)
    assert np.all(wavelength_slice.q_index[~in_slice] == -1)
    assert np.mean(wavelength_slice.q_index[in_slice] >= 0) > 0.9
    # the wavelengths of the events that can land in these bins: the slice to within half a bin (0.125 ms: 0.016 AA)
    assert wavelength_slice.reach_range[0] == pytest.approx(6.5, abs=0.02)
    assert wavelength_slice.reach_range[1] == pytest.approx(7.5, abs=0.02)


def test_q_histogram_equals_an_independent_histogram_of_the_pixel_q():
    """to_q puts the counts of every (pixel, TOF bin) into the Q bin of Q(pixel centre, centre wavelength of the bin)."""
    instrument = sans2d_instrument(alpha=0.4)
    slices, first, last = tof_slices.build_wavelength_slices(instrument, TOF_EDGES, [(6.0, 6.6)], 19.2625)
    wavelength_slice = slices[0]
    positions, paths = tof_slices.pixel_path_lengths(instrument, 19.2625)
    rng = np.random.default_rng(1)
    data = rng.poisson(2.0, wavelength_slice.q_index.shape).astype(float)
    centres = 0.5 * (TOF_EDGES[first:last] + TOF_EDGES[first + 1:last + 1])
    expected = np.zeros(wavelength_slice.q_shape)
    for j, centre in enumerate(centres):
        wavelengths = V2L * centre / paths
        used = (wavelengths >= 6.0) & (wavelengths < 6.6)
        if not np.any(used):
            continue
        q = instrument.calculate_q_from_nexus_positions(positions[used], wavelengths[used])
        hist, _, _ = np.histogram2d(q[:, 1], q[:, 2], bins=[wavelength_slice.y_edges, wavelength_slice.z_edges], weights=data[used, j])
        expected += hist
    np.testing.assert_allclose(wavelength_slice.to_q(data), expected, rtol=1e-12, atol=1e-9)


def test_specular_pixel_lands_at_the_specular_qz():
    """A count in the pixel of the specular reflection at 7 AA is at Qz = 4 pi sin(alpha) / lambda, Qy = 0."""
    alpha = 0.5
    instrument = sans2d_instrument(alpha=alpha)
    L2 = instrument.sample_detector_distance
    # the specular reflection leaves the sample at alpha above the beam axis (its gravity drop is negligible here)
    y_specular = L2 * np.tan(np.deg2rad(2 * alpha)) - 0.5 * 9.80665 * (L2 / (V2L / 7.0)) ** 2
    det = instrument.detector
    ix = int((0.0 - det.min_edge_x_nexus) / det.pixel_size_x_nexus)
    iy = int((y_specular - det.min_edge_y_nexus) / det.pixel_size_y_nexus)
    pixel = ix * det.pixels_y_nexus + iy
    positions, paths = tof_slices.pixel_path_lengths(instrument, 19.2625)
    # TOF bins around 7 AA at that pixel
    tof_7 = 7.0 * paths[pixel] / V2L
    edges = tof_7 + np.arange(-20, 21) * 20e-6
    slices, first, last = tof_slices.build_wavelength_slices(instrument, edges, [(6.9, 7.1)], 19.2625)
    wavelength_slice = slices[0]
    data = np.zeros(wavelength_slice.q_index.shape)
    j = int(np.searchsorted(edges, tof_7, side='right')) - 1 - first
    data[pixel, j] = 1.0
    hist = wavelength_slice.to_q(data)
    iqy, iqz = np.unravel_index(np.argmax(hist), hist.shape)
    assert hist.sum() == 1.0
    qz_specular = 4 * np.pi * np.sin(np.deg2rad(alpha)) / 0.7
    z_edges, y_edges = wavelength_slice.z_edges, wavelength_slice.y_edges
    bin_z, bin_y = np.diff(z_edges).mean(), np.diff(y_edges).mean()
    assert abs(0.5 * (z_edges[iqz] + z_edges[iqz + 1]) - qz_specular) < 1.5 * bin_z
    assert abs(0.5 * (y_edges[iqy] + y_edges[iqy + 1])) < 1.5 * bin_y


def test_background_unit_is_one_count_per_pixel():
    """The Q histogram of a flat background of one count per pixel: every pixel contributes 1 (spread over its TOF bins),
    apart from the counts outside the Q grid of the slice."""
    instrument = sans2d_instrument()
    slices, _, _ = tof_slices.build_wavelength_slices(instrument, TOF_EDGES, [(6.5, 7.5)], 19.2625)
    unit = slices[0].background_unit
    n_pixels = slices[0].q_index.shape[0]
    assert 0.9 * n_pixels < unit.sum() <= n_pixels + 1e-6
    # a uniform image spreads evenly: the mean over the covered Q bins is about one pixel per Q bin
    assert np.mean(unit[unit > 0]) == pytest.approx(1.0, abs=0.15)


def test_used_pixels_of_a_q_mask():
    instrument = sans2d_instrument()
    slices, _, _ = tof_slices.build_wavelength_slices(instrument, TOF_EDGES, [(6.5, 7.5)], 19.2625)
    wavelength_slice = slices[0]
    # the Q bin of pixel (256, 60) at the centre wavelength
    positions = instrument.detector.get_pixel_positions(instrument.sample_detector_distance).reshape(512, 120, 3)
    q = instrument.calculate_q_from_nexus_positions(positions[256, 60], 7.0)
    iy = np.searchsorted(wavelength_slice.y_edges, q[1], side='right') - 1
    iz = np.searchsorted(wavelength_slice.z_edges, q[2], side='right') - 1
    keep = np.zeros(wavelength_slice.q_shape, dtype=bool)
    keep[iy, iz] = True
    pixels = wavelength_slice.used_pixels(keep)
    assert pixels.shape == (512, 120)
    # the pixels that reach this one-pixel-wide Q bin at some wavelength of the slice (+-7 %): a few neighbours
    assert pixels[256, 60] and 1 <= pixels.sum() <= 6
    assert np.all(wavelength_slice.used_pixels(np.ones_like(keep)) == (wavelength_slice.q_index >= 0).any(axis=1).reshape(512, 120))


def test_mcpl_tof_limits_and_reaching_particles():
    limits = tof_slices.mcpl_tof_limits([(6.5, 7.5), (5.0, 6.0)], 19.2625, relative_margin=0.1)
    assert limits[0] == pytest.approx(5.0 * 0.9 * 19.2625 / V2L * 1e3)
    assert limits[1] == pytest.approx(7.5 * 1.1 * 19.2625 / V2L * 1e3)

    instrument = sans2d_instrument()
    slices, _, _ = tof_slices.build_wavelength_slices(instrument, TOF_EDGES, [(6.5, 7.5)], 19.2625)
    wavelengths = np.array([6.0, 6.48, 6.55, 7.0, 7.45, 7.53, 8.0])  # (the slice to within the 0.5% margin)
    v = V2L / wavelengths
    # neutrons on the sample (x = 0) at the time of flight of their wavelength over L1
    particles = np.zeros((len(wavelengths), 9))
    particles[:, 0] = 1.0
    particles[:, 4] = v
    particles[:, 7] = wavelengths
    particles[:, 8] = 19.2625 / v
    keep = tof_slices.particles_reaching_slices(particles, instrument, slices, 19.2625)
    np.testing.assert_array_equal(keep, [False, True, True, True, True, True, False])


def test_simulated_tof_histogram_gives_the_neutron_wavelengths():
    """
    The (pixel, TOF bin) histograms of the simulation: the direct beam of the D22 test MCPL file (no emission time,
    L1 = 29.372 m to the sample) is detected at the TOF bins of the true wavelengths of its neutrons.
    """
    from mcstas_gisans.run_cli import create_argparser, parse_args
    from mcstas_gisans.parameters import pack_parameters
    from mcstas_gisans.input_output import get_particles
    from mcstas_gisans.preconditioning import precondition
    from mcstas_gisans.run import process_particles, process_particles_parallelly

    argv = ["run", D22_MCPL, "-i", "sans2d", "--no_mcpl_filtering", "--no_t0_correction", "--alpha", "0.24",
            "--sample_size_x", "0", "--allow_sample_miss", "--outgoing_directions", "4", "--seed", "3",
            "--instrument_nominal_source_sample_distance", str(D22_MCPL_SOURCE_SAMPLE_DISTANCE)]
    prev_argv = sys.argv
    sys.argv = argv
    try:
        args = parse_args(create_argparser())
    finally:
        sys.argv = prev_argv
    particles, particle_type, _ = get_particles(args.filename, 1.0, [float('-inf'), float('inf')], 0.0, use_polarization=False)
    particles = precondition(particles, args)
    params = pack_parameters(args, particle_type)
    edges = np.arange(50.0, 75.0, 0.25) * 1e-3
    params['tof_bin_edges'] = edges
    result = process_particles(particles, params)
    assert result['temp_h5_path'] is None and result['pixelHist'] is None
    hist = result['tofHist']
    assert hist.shape == (512 * 120, len(edges) - 1)
    # every neutron reaches the detector (direct beam) within the TOF bins
    assert hist.sum() == pytest.approx(particles[:, 0].sum(), rel=1e-9)
    np.testing.assert_allclose(result['tofHistWeightsSquared'].sum(), np.sum(particles[:, 0] ** 2), rtol=1e-9)
    # the wavelengths of the TOF bins at the pixels reproduce those of the neutrons
    _, paths = tof_slices.pixel_path_lengths(params['instrument'], D22_MCPL_SOURCE_SAMPLE_DISTANCE)
    wavelengths = V2L * 0.5 * (edges[1:] + edges[:-1])[np.newaxis, :] / paths[:, np.newaxis]
    mean_detected = np.sum(hist * wavelengths) / hist.sum()
    mean_true = np.average(particles[:, 7], weights=particles[:, 0])
    assert mean_detected == pytest.approx(mean_true, abs=0.005)
    # the parallel histograms equal the sequential ones
    parallel = process_particles_parallelly(particles, params, process_number=3)
    np.testing.assert_allclose(parallel['tofHist'], hist, rtol=1e-12, atol=0)
    assert parallel['temp_h5_paths'] == []


def _synthetic_measurement(path, seed=5):
    """A raw SANS2D file with Poisson counts (mean 0.02) in every rear pixel and TOF bin of 55-70 ms."""
    ids = rear_detector_ids()
    tof_edges_us = np.arange(55000.0, 70001.0, 250.0)
    counts = np.random.default_rng(seed).poisson(0.02, (len(ids), len(tof_edges_us) - 1))
    write_sans2d_raw(path, ids, counts, tof_edges_us, duration=3600.0)


def test_single_eval_tof_fit_with_two_slices(tmp_path):
    """mg_fit --wavelength_slice: one evaluation (--max_evals 1) with two slices, the fitted backgrounds and the plots."""
    nxs = str(tmp_path / "SANS2D_synthetic.nxs")
    _synthetic_measurement(nxs)
    cmd = [
        sys.executable, "-m", "mcstas_gisans.fit", D22_MCPL,
        "--instrument", "sans2d", "--instrument_nominal_source_sample_distance", str(D22_MCPL_SOURCE_SAMPLE_DISTANCE),
        "--no_t0_correction", "--wavelength_slice", "5.6", "6.0", "--wavelength_slice", "6.0", "6.4",
        "--model", "silica_100nm_air", "--sample_arguments", "radius=51;interferenceRange=5;latticeParameter=114",
        "--sample_size_y", "0.10", "--sample_size_x", "0.10", "--alpha", "0.24", "--allow_sample_miss",
        "--outgoing_directions", "6", "--specular", "specular_simulation",
        "--nxs", nxs, "--experiment_time", "3600", "--fit_background",
        "--mask_qz_min_cut", "0.02", "--mask_qz_max_cut", "0.2", "--q_min", "0.08", "--q_max", "0.1",
        "--fit", "radius", "51", "40", "60", "--max_evals", "1", "--png",
        "--parallel_processes", "2", "--bornagain_number_of_threads", "1",
        "--output_dir", str(tmp_path), "--seed", "7",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, MPLBACKEND="Agg"))
    if res.returncode != 0:
        pytest.fail(f"mg_fit failed:\n{res.stderr}\n{res.stdout}")
    assert "Fit Eval #1/1: radius=51.0000" in res.stdout
    assert "can be detected in the wavelength slice(s) and are simulated" in res.stdout
    with open(tmp_path / "fit_summary.csv") as f:
        table = f.read().splitlines()
    rows = list(csv.DictReader(table))
    row = rows[0]
    for key in ("poisson_deviance", "poisson_deviance_1d", "poisson_deviance_slice1", "poisson_deviance_slice2",
                "background_slice1", "background_slice2"):
        assert key in row, f"{key} missing in the summary: {list(row)}"
    total = float(row["poisson_deviance"])
    assert total == pytest.approx(float(row["poisson_deviance_slice1"]) + float(row["poisson_deviance_slice2"]), rel=1e-6)
    assert np.isfinite(total) and total > 0
    # the synthetic measurement is a flat background of 0.02 counts per pixel and TOF bin; the fitted background of a
    # slice is about 0.02 x its number of TOF bins (17 bins of 0.25 ms per 0.4 AA slice: 0.34)
    for key in ("background_slice1", "background_slice2"):
        assert 0.2 < float(row[key]) < 0.5
    assert (tmp_path / "fit_eval_1_radius_51.0.png").exists()
    assert (tmp_path / "fit_eval_1_radius_51.0_slice2.png").exists()


def _tof_fit_row(tmp_path, nxs, extra):
    cmd = [
        sys.executable, "-m", "mcstas_gisans.fit", D22_MCPL,
        "--instrument", "sans2d", "--instrument_nominal_source_sample_distance", str(D22_MCPL_SOURCE_SAMPLE_DISTANCE),
        "--no_t0_correction", "--wavelength_slice", "5.6", "6.0", "--wavelength_slice", "6.0", "6.4",
        "--model", "silica_100nm_air", "--sample_arguments", "radius=51;interferenceRange=5;latticeParameter=114",
        "--sample_size_y", "0.10", "--sample_size_x", "0.10", "--alpha", "0.24", "--allow_sample_miss",
        "--outgoing_directions_horizontal", "12", "--outgoing_directions_vertical", "8", "--specular", "specular_simulation",
        "--nxs", nxs, "--experiment_time", "3600",
        "--mask_qz_min_cut", "0.02", "--mask_qz_max_cut", "0.2", "--mask_qy_range", "-0.03", "0.03",
        "--q_min", "0.08", "--q_max", "0.1", "--simulate_mask_angle_range",
        "--fit", "radius", "51", "40", "60", "--max_evals", "1",
        "--parallel_processes", "2", "--bornagain_number_of_threads", "1",
        "--output_dir", str(tmp_path), "--seed", "7",
    ] + extra
    res = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, MPLBACKEND="Agg"))
    if res.returncode != 0:
        pytest.fail(f"mg_fit failed:\n{res.stderr}\n{res.stdout}")
    with open(tmp_path / "fit_summary.csv") as f:
        table = f.read().splitlines()
    return list(csv.DictReader(table))[0], res.stdout


def test_tof_fit_skips_directions_aimed_only_at_masked_pixels(tmp_path):
    """mg_fit --wavelength_slice --simulate_mask_angle_range: the outgoing directions aimed only at pixels without a
    TOF bin in an unmasked Q bin of any slice are not simulated (reported), and the losses of the slices stay as with
    --keep_masked_directions (only rays smeared by more than 2 sigma of the resolution from a skipped direction are
    missing)."""
    nxs = str(tmp_path / "SANS2D_synthetic.nxs")
    _synthetic_measurement(nxs)
    (tmp_path / "skip").mkdir()
    (tmp_path / "keep").mkdir()
    skipped, out_skip = _tof_fit_row(tmp_path / "skip", nxs, [])
    kept, out_keep = _tof_fit_row(tmp_path / "keep", nxs, ["--keep_masked_directions"])
    assert "Directions aimed only at masked pixels, not simulated:" in out_skip
    assert "Directions aimed only at masked pixels" not in out_keep
    n_skipped, n_total = map(int, re.search(r"not simulated: (\d+) of (\d+)", out_skip).groups())
    assert 0.05 < n_skipped / n_total < 0.95, (n_skipped, n_total)
    for key in ("poisson_deviance_slice1", "poisson_deviance_slice2"):
        assert float(skipped[key]) == pytest.approx(float(kept[key]), rel=0.02)


def test_tof_fit_requires_wavelength_slices_and_no_monitor_t0_correction(tmp_path):
    base = [sys.executable, "-m", "mcstas_gisans.fit", D22_MCPL, "--instrument", "sans2d", "--nxs", "x.nxs",
            "--experiment_time", "1", "--scan", "radius", "51", "--output_dir", str(tmp_path)]
    res = subprocess.run(base + ["--no_t0_correction", "--no_mcpl_filtering"], capture_output=True, text=True)
    assert res.returncode != 0 and "--wavelength_slice" in res.stderr
    res = subprocess.run(base + ["--wavelength_slice", "6", "7"], capture_output=True, text=True)
    assert res.returncode != 0 and "--no_t0_correction" in res.stderr
    res = subprocess.run([sys.executable, "-m", "mcstas_gisans.fit", D22_MCPL, "--instrument", "d22", "--wavelength_selected", "6",
                          "--nxs", "x.nxs", "--experiment_time", "1", "--scan", "radius", "51", "--wavelength_slice", "6", "7",
                          "--output_dir", str(tmp_path)], capture_output=True, text=True)
    assert res.returncode != 0 and "only used for TOF instruments" in res.stderr


WIDE_TOF_EDGES = np.arange(5.0, 100.0, 0.1) * 1e-3  # [s], 1.5-15 AA over the SANS2D flight paths


@pytest.mark.parametrize("wavelength_slice", [(2.0, 3.0), (6.5, 7.5), (10.0, 12.0)])
def test_default_slice_grid_covers_every_cell_of_the_slice(wavelength_slice):
    """Review NEW-04: with the default grid (uniform, one pixel wide at the centre wavelength) every (pixel, TOF bin)
    of the slice is in a Q bin; with the pixel edges at the centre wavelength (the grid before) 7 % of the events of a
    2-3 AA slice were lost at the detector edges."""
    instrument = sans2d_instrument()
    slices, _, _ = tof_slices.build_wavelength_slices(instrument, WIDE_TOF_EDGES, [wavelength_slice], 19.2625)
    s = slices[0]
    centre_wavelengths = tof_slices.tof_bin_wavelengths(instrument, WIDE_TOF_EDGES, 19.2625)
    cells = (centre_wavelengths >= wavelength_slice[0]) & (centre_wavelengths < wavelength_slice[1])
    assert np.count_nonzero(cells) > 0
    assert np.count_nonzero(s.q_index >= 0) == np.count_nonzero(cells)
    # uniform bins as wide as a pixel at the centre wavelength, edges at integer multiples of the width
    centre = 0.5 * sum(wavelength_slice)
    pixel_y, pixel_z = instrument.get_q_pixel_limits(wavelength=centre)
    for edges, pixel_edges in ((s.y_edges, pixel_y), (s.z_edges, pixel_z)):
        width = (pixel_edges[-1] - pixel_edges[0]) / (len(pixel_edges) - 1)
        np.testing.assert_allclose(np.diff(edges), width, rtol=1e-9)
        np.testing.assert_allclose(edges / width, np.round(edges / width), atol=1e-9)


def test_explicit_q_grid_is_used_for_every_slice_and_cells_outside_are_counted(capsys):
    instrument = sans2d_instrument()
    y_edges, z_edges = np.linspace(-0.2, 0.2, 41), np.linspace(0.0, 0.3, 31)
    slices, _, _ = tof_slices.build_wavelength_slices(instrument, WIDE_TOF_EDGES, [(5.0, 6.0), (9.0, 10.0)], 19.2625,
                                                      q_edges=(y_edges, z_edges))
    for s in slices:
        np.testing.assert_array_equal(s.y_edges, y_edges)
        np.testing.assert_array_equal(s.z_edges, z_edges)
    assert "cells are outside its Q grid and not used" in capsys.readouterr().out
    # one axis explicit, the other the default of the slice
    slices, _, _ = tof_slices.build_wavelength_slices(instrument, WIDE_TOF_EDGES, [(5.0, 6.0)], 19.2625,
                                                      q_edges=(y_edges, None))
    np.testing.assert_array_equal(slices[0].y_edges, y_edges)
    np.testing.assert_array_equal(slices[0].z_edges, tof_slices.slice_q_edges(instrument, 5.0, 6.0)[1])


def test_mg_fit_q_bins_options_are_checked():
    from mcstas_gisans.fit_cli import create_fit_parser as create_argparser
    from mcstas_gisans.cli_common import check_q_bins_options, q_bin_edges
    parser = create_argparser()
    args = parser.parse_args(['x.mcpl', '-i', 'sans2d', '--nxs', 'x.nxs', '--qy_bins', '-0.2', '0.2', '40'])
    np.testing.assert_allclose(q_bin_edges(args.qy_bins), np.linspace(-0.2, 0.2, 41))
    assert q_bin_edges(args.qz_bins) is None
    with pytest.raises(SystemExit):
        check_q_bins_options(parser, parser.parse_args(['x.mcpl', '-i', 'sans2d', '--nxs', 'x.nxs', '--qz_bins', '0.3', '0.1', '10']))


def test_mg_fit_reads_the_events_not_the_acquisition_histograms(tmp_path):
    """read_sans2d_tof_counts (mg_fit's reader, review A-03) bins the EVENTS into the file's TOF bins: events that the
    histograms of the acquisition miss (e.g. in the last TOF bin up to the frame end) are counted, and the histograms
    themselves are not used. Bins are half-open."""
    from mcstas_gisans.nexus_reader import read_sans2d_tof_counts
    ids = [1100000, 1101005]
    tof_edges_us = [1000.0, 2000.0, 4000.0]
    path = str(tmp_path / "SANS2D_events.nxs")
    write_sans2d_raw(path, ids, [[1, 0], [0, 2]], tof_edges_us)
    with h5py.File(path, 'r+') as f:   # the acquisition histograms say something else; one more event in the last bin
        f['raw_data_1/detector_1/counts'][...] = 0
        events = f['raw_data_1/detector_1_events']
        for name, value in (('event_id', 9), ('event_time_offset', 3999.5)):
            data = np.append(events[name][()], np.asarray(value, dtype=events[name].dtype))
            del events[name]
            events[name] = data
        events['event_time_offset'].attrs['units'] = 'microsecond'
    data = read_sans2d_tof_counts(path)
    data['counts'] = data['counts'].reshape(512, 120, -1)
    assert data['counts'][0, 0].tolist() == [1, 1]     # detector ID 1100000: pixel 0, tube row 0
    assert data['counts'][5, 1].tolist() == [0, 2]     # 1101005: pixel 5, row 1
    assert data['counts'].sum() == 4
    np.testing.assert_allclose(data['tof_edges'], np.array(tof_edges_us) * 1e-6)
    assert data['rear_detector_distance'] == pytest.approx(11.999)
