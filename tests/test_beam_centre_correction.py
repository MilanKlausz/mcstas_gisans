"""
Tests for the beam_centre_correction module.

Expected values are derived independently from the raw NeXus image (intensity centroid)
and the analytic gravity drop / beam-angle geometry, not captured from the implementation.
"""
import os

import h5py
import numpy as np
import pytest

from mcstas_gisans.beam_centre_correction import find_required_centre_offset
from mcstas_gisans.instrument_defaults import instrument_defaults

DIRECT_BEAM_FILE = os.path.join("data", "paper", "d22_measurement", "073162.nxs")
WINDOW = (0.03, 0.06)  # explicit direct-beam window half-sizes [m] (x, y) for the independent calculation
H, M_N, G = 6.62607015e-34, 1.67492749804e-27, 9.80665


def _expected_offset(wavelength, window=WINDOW):
    """Detector centre relative to the undeflected beam axis: landing point (0, -drop) minus centroid."""
    with h5py.File(DIRECT_BEAM_FILE, 'r') as f:
        image = f['entry0/D22/Detector 1/data1'][:, :, 0].astype(float)
    nx, ny = image.shape
    size_x, size_y = instrument_defaults['d22']['detector']['size']
    x_rel = (np.arange(nx) + 0.5) * size_x / nx - size_x / 2
    y_rel = (np.arange(ny) + 0.5) * size_y / ny - size_y / 2
    # windowed centroid: pixels in the rectangle |x - cx| <= window[0], |y - cy| <= window[1], iterated from the brightest pixel
    X, Y = np.meshgrid(x_rel, y_rel, indexing='ij')
    i, j = np.unravel_index(np.argmax(image), image.shape)
    centroid = np.array([x_rel[i], y_rel[j]])
    for _ in range(50):
        w = image * ((np.abs(X - centroid[0]) <= window[0]) & (np.abs(Y - centroid[1]) <= window[1]))
        centroid = np.array([(w * X).sum(), (w * Y).sum()]) / w.sum()
    L = instrument_defaults['d22']['sample_detector_distance']
    drop = 0.5 * G * (L * M_N * wavelength * 1e-10 / H) ** 2
    return np.array([0.0, -drop]) - centroid


@pytest.mark.parametrize("orientation", [0, 1, 2])
def test_direct_beam_offset_matches_independent_calculation(orientation):
    offset = find_required_centre_offset(DIRECT_BEAM_FILE, sample_orientation=orientation, beam_window=WINDOW)
    assert offset.shape == (2,)
    np.testing.assert_allclose(offset, _expected_offset(6.0), atol=1e-7)
    # the automatic window (3 RMS widths) holds the whole spot: the same centre within 0.02 pixel
    np.testing.assert_allclose(find_required_centre_offset(DIRECT_BEAM_FILE, sample_orientation=orientation), offset, atol=1e-4)
    # D22 file 073162: detector translated sideways by ~300 mm (entry0/D22/Detector 1/dtr1_actual = 300.06 mm)
    assert offset[0] == pytest.approx(0.290, abs=0.005)


@pytest.mark.parametrize("orientation, axis, sign", [(0, 0, -1), (1, 1, +1), (2, 0, +1)])
def test_beam_angle_shifts_offset_geometrically(orientation, axis, sign):
    """A beam tilted by b towards the sample normal lands L*tan(b) further along the normal direction."""
    b = 0.44
    L = instrument_defaults['d22']['sample_detector_distance']
    base = find_required_centre_offset(DIRECT_BEAM_FILE, sample_orientation=orientation)
    tilted = find_required_centre_offset(DIRECT_BEAM_FILE, beam_angle=b, sample_orientation=orientation)
    shift = tilted - base
    assert shift[axis] == pytest.approx(sign * L * np.tan(np.deg2rad(b)), rel=1e-4)
    # the other axis only changes through the (second-order) change of the flight time
    assert abs(shift[1 - axis]) < 1e-5


def test_beam_angle_override_does_not_leak_into_instrument_defaults():
    before = dict(instrument_defaults['d22'])
    find_required_centre_offset(DIRECT_BEAM_FILE, beam_angle=0.44)
    assert instrument_defaults['d22'] == before
    np.testing.assert_allclose(find_required_centre_offset(DIRECT_BEAM_FILE, beam_window=WINDOW), _expected_offset(6.0), atol=1e-7)


def test_background_far_from_the_beam_does_not_bias_the_centroid(tmp_path):
    """Uniform background on a detector that is off-centre w.r.t. the beam must not pull the centroid."""
    with h5py.File(DIRECT_BEAM_FILE, 'r') as f:
        image = f['entry0/D22/Detector 1/data1'][:, :, 0].astype(float)
    noisy = image + np.random.default_rng(0).poisson(0.5, image.shape)  # ~16k background counts
    path = tmp_path / "noisy.nxs"
    with h5py.File(path, 'w') as f:
        f.create_dataset('entry0/D22/Detector 1/data1', data=noisy[:, :, None])
    clean = find_required_centre_offset(DIRECT_BEAM_FILE)
    np.testing.assert_allclose(find_required_centre_offset(str(path)), clean, atol=2e-4)
    assert abs(find_required_centre_offset(str(path), beam_window=(1.0, 1.0))[0] - clean[0]) > 5e-3  # whole detector: biased


def test_find_required_centre_offset_file_not_found():
    with pytest.raises(FileNotFoundError):
        find_required_centre_offset("non_existent_file.nxs")


def test_simulated_direct_beam_matches_the_measurement(tmp_path):
    """The paper MCPL beam ray-traced with the found offset lands on the measured direct beam, and the
    intensity factor equals the hand calculation of examples/paper/README.md (120538 / 60 / 9639.83)."""
    from mcstas_gisans.beam_centre_correction import compare_with_simulated_direct_beam
    offset = find_required_centre_offset(DIRECT_BEAM_FILE, sample_orientation=2)
    results = compare_with_simulated_direct_beam(
        DIRECT_BEAM_FILE, "tests/data/d22_1e8/test_events.mcpl.gz", offset, sample_orientation=2,
        experiment_time=60, figure='png', savename=str(tmp_path / "check"))
    assert np.all(np.abs(results['residual_pixels']) < 0.2)
    assert results['intensity_factor'] == pytest.approx(120538 / 60 / 9639.83, rel=1e-3)
    assert results['mcpl_mean_wavelength'] == pytest.approx(6.0, rel=0.02)
    assert (tmp_path / "check.png").exists()


def test_incident_angle_is_measured_from_the_specular_spot():
    """073174 (orientation 2, nominal 0.24 deg): 2*alpha between the specular spot and the direct beam."""
    from mcstas_gisans.beam_centre_correction import measure_incident_angle
    alpha = measure_incident_angle("data/paper/d22_measurement/073174.nxs", DIRECT_BEAM_FILE, sample_orientation=2)
    assert alpha == pytest.approx(0.24, rel=0.05)


def test_incident_angle_of_the_paper_data_and_figure(tmp_path):
    """073174 (orientation 2, nominal 0.24 deg): the specular lies 144.5 mm from the direct beam along the
    sample normal, 0.5 * arctan(0.1445 / 17.6) = 0.2353 deg (the --alpha of the paper example); the
    figure is written next to it."""
    from mcstas_gisans.beam_centre_correction import measure_incident_angle
    alpha = measure_incident_angle("data/paper/d22_measurement/073174.nxs", DIRECT_BEAM_FILE, sample_orientation=2,
                                   alpha=0.24, figure='png', savename=str(tmp_path / "angle"))
    assert alpha == pytest.approx(0.2353, abs=2e-4)
    assert (tmp_path / "angle.png").exists()


def test_incident_angle_uses_the_whole_flat_topped_specular(tmp_path):
    """A wide beam gives a flat-topped specular spot, here 5 rows tall and 20 tubes wide with its brightest
    row at the lower edge: its position is the centroid of the whole spot, not of the brightest pixels."""
    from mcstas_gisans.beam_centre_correction import measure_incident_angle
    nx, ny = 128, 256
    size_x, size_y = instrument_defaults['d22']['detector']['size']
    y_rel = (np.arange(ny) + 0.5) * size_y / ny - size_y / 2
    direct, sample = np.zeros((nx, ny)), np.zeros((nx, ny))
    direct[55:75, 100:105] = 1000.0
    sample[55:75, 100:105] = 50.0                   # attenuated direct beam below the sample horizon
    rows = np.arange(160, 165)
    heights = np.array([1.05, 1.0, 1.0, 1.0, 1.0])  # the brightest row is the lowest one
    sample[55:75, rows] = 1000.0 * heights
    paths = []
    for name, image in (("direct.nxs", direct), ("sample.nxs", sample)):
        paths.append(tmp_path / name)
        with h5py.File(paths[-1], 'w') as f:
            f.create_dataset('entry0/D22/Detector 1/data1', data=image[:, :, None])
    s = (heights * y_rel[rows]).sum() / heights.sum() - y_rel[100:105].mean()
    expected = np.rad2deg(0.5 * np.arctan(s / instrument_defaults['d22']['sample_detector_distance']))
    alpha = measure_incident_angle(str(paths[1]), str(paths[0]), sample_orientation=1)
    assert alpha == pytest.approx(expected, abs=1e-5)
    narrow = np.rad2deg(0.5 * np.arctan((y_rel[160:163].mean() - y_rel[100:105].mean()) / instrument_defaults['d22']['sample_detector_distance']))
    assert abs(narrow - expected) > 1e-3  # a window around the brightest row would be biased low


def test_incident_angle_figure_shows_the_found_positions(tmp_path):
    from mcstas_gisans.beam_centre_correction import measure_incident_angle
    measure_incident_angle("data/paper/d22_measurement/073174.nxs", DIRECT_BEAM_FILE, sample_orientation=2, figure='png',
                           savename=str(tmp_path / "angle"))
    assert (tmp_path / "angle.png").exists()


def _synthetic_detector():
    from mcstas_gisans.beam_centre_correction import _instrument
    return _instrument('d22', [0.0, 0.0], None, 6.0, 1).detector


def test_automatic_window_holds_a_rectangular_beam_and_ignores_a_hot_pixel():
    """A flat rectangular beam (20 x 10 pixels) on background, with a single hot pixel far away that is brighter than
    the whole beam: the search starts at the maximum of the 3x3-median-filtered image, and the window of 3 RMS widths holds the whole beam."""
    from mcstas_gisans.beam_centre_correction import beam_spot, _pixel_coordinates
    det = _synthetic_detector()
    image = np.random.default_rng(0).poisson(0.2, (det.pixels_x_nexus, det.pixels_y_nexus)).astype(float)
    image[40:60, 100:110] += 100.0
    image[5, 20] = 5000.0
    spot = beam_spot(image, det)
    x_rel, y_rel = _pixel_coordinates(det)
    np.testing.assert_allclose(spot['centre'], [x_rel[40:60].mean(), y_rel[100:110].mean()], atol=0.2 * det.pixel_size_y_nexus)
    beam_half = np.array([10 * det.pixel_size_x_nexus, 5 * det.pixel_size_y_nexus])
    assert np.all(spot['half'] > beam_half) and np.all(spot['half'] < 2 * beam_half)  # 3/sqrt(12) = 0.87 of the full width


def test_a_beam_cut_by_the_detector_edge_is_reported(capsys):
    from mcstas_gisans.beam_centre_correction import beam_spot
    det = _synthetic_detector()
    image = np.zeros((det.pixels_x_nexus, det.pixels_y_nexus))
    image[0:6, 100:110] = 100.0  # the beam runs off the detector at ix = 0
    beam_spot(image, det)
    assert "reaches the edge of the detector" in capsys.readouterr().out
    image = np.zeros_like(image)
    image[40:60, 100:110] = 100.0
    beam_spot(image, det)
    assert "reaches the edge" not in capsys.readouterr().out


def test_incident_angle_search_uses_the_expected_position(tmp_path):
    """With alpha given, a brighter feature far from the expected specular position is not taken for the specular."""
    from mcstas_gisans.beam_centre_correction import measure_incident_angle, _pixel_coordinates
    det = _synthetic_detector()
    nx, ny = det.pixels_x_nexus, det.pixels_y_nexus
    _, y_rel = _pixel_coordinates(det)
    direct, sample = np.zeros((nx, ny)), np.zeros((nx, ny))
    direct[55:75, 100:105] = 1000.0
    sample[55:75, 160:165] = 1000.0            # specular
    sample[55:75, 230:235] = 5000.0            # brighter feature much higher up
    paths = []
    for name, image in (("direct.nxs", direct), ("sample.nxs", sample)):
        paths.append(tmp_path / name)
        with h5py.File(paths[-1], 'w') as f:
            f.create_dataset('entry0/D22/Detector 1/data1', data=image[:, :, None])
    L = instrument_defaults['d22']['sample_detector_distance']
    s = y_rel[160:165].mean() - y_rel[100:105].mean()
    alpha = np.rad2deg(0.5 * np.arctan(s / L))
    assert measure_incident_angle(str(paths[1]), str(paths[0]), sample_orientation=1, alpha=round(alpha, 2)) == pytest.approx(alpha, abs=1e-5)
    assert measure_incident_angle(str(paths[1]), str(paths[0]), sample_orientation=1) > alpha + 0.1  # without alpha: the brighter one


def test_direct_beam_profile_figure_with_detector_resolutions(tmp_path):
    """--profile_resolutions: a cut figure with one simulated beam per resolution; a wider resolution widens the
    simulated beam along y (the tubes) but not along x, and the instrument's own resolution is the first curve."""
    from mcstas_gisans.beam_centre_correction import compare_with_simulated_direct_beam
    offset = find_required_centre_offset(DIRECT_BEAM_FILE, sample_orientation=2)
    results = compare_with_simulated_direct_beam(
        DIRECT_BEAM_FILE, "tests/data/d22_1e8/test_events.mcpl.gz", offset, sample_orientation=2,
        figure='png', savename=str(tmp_path / "check"), profile_resolutions=[0.007, 0.012])
    assert (tmp_path / "check_profiles.png").exists()
    widths = results['profiles']
    labels = [k for k in widths if k != 'measured']
    assert len(labels) == 2 and "7.0 mm (instrument)" in labels[0] and "12.0 mm" in labels[1]   # 0.007 = the D22 default
    rms = {k: v['rms'] for k, v in widths.items()}
    assert rms[labels[1]][1] > rms[labels[0]][1]                                       # wider along y
    assert rms[labels[1]][0] == pytest.approx(rms[labels[0]][0], rel=0.05)             # unchanged along x


def test_json_output_is_accepted_as_the_detector_centre_offset(tmp_path, capsys):
    """Review H-06: mg_beam_centre_correction --json writes the offset with its settings; mg_run (and mg_fit, mg_plot)
    accept the file instead of the two numbers, with exactly the same values."""
    import json
    import sys
    from mcstas_gisans import beam_centre_correction
    from mcstas_gisans.run_cli import create_argparser, parse_args
    path = str(tmp_path / 'centre.json')
    argv = sys.argv
    try:
        sys.argv = ['mg_beam_centre_correction', 'data/paper/d22_measurement/073162.nxs', '--sample_orientation', '2',
                    '--json', path]
        beam_centre_correction.main()
        content = json.load(open(path))
        assert content['unit'] == 'm' and content['direct_beam_file'].endswith('073162.nxs')
        assert content['geometry']['sample_orientation'] == 2 and content['wavelength_angstrom'] == 6.0
        assert content['geometry']['instrument'] == 'd22' and content['geometry']['beam_angle_deg'] == 0.0
        offset = content['detector_centre_offset']
        assert f"[{offset[0]:.6f}, {offset[1]:.6f}]" in capsys.readouterr().out
        base = ['mg_run', 'x.mcpl', '-i', 'd22', '--wavelength_selected', '6']
        sys.argv = base + ['--instrument_detector_centre_offset', path]
        from_file = parse_args(create_argparser()).instrument_detector_centre_offset
        sys.argv = base + ['--instrument_detector_centre_offset', repr(offset[0]), repr(offset[1])]
        from_numbers = parse_args(create_argparser()).instrument_detector_centre_offset
        assert from_file == from_numbers == offset
        out = capsys.readouterr().out
        assert 'another geometry' not in out                   # the same geometry: no warning
        sys.argv = base + ['--sample_orientation', '2', '--instrument_beam_angle', '-0.3',
                           '--instrument_sample_detector_distance', '8.0', '--instrument_detector_centre_offset', path]
        parse_args(create_argparser())
        out = capsys.readouterr().out
        assert 'another geometry' in out and 'beam_angle_deg: 0.0 in the file, -0.3 in this run' in out
        assert 'sample_detector_distance_m' in out
        sys.argv = base + ['--instrument_detector_centre_offset', '0.1']
        with pytest.raises(SystemExit):
            parse_args(create_argparser())
    finally:
        sys.argv = argv


# ---- per-pixel path: detectors of banks (CSNS VSANS D3) and TOF files ---------------------------------------------

D3_TOF_EDGES_US = 16733 + 400 * np.arange(201)          # 80 ms frame (CSNS frame skipping), coarser bins than the files


def test_pixel_path_equals_the_image_path_on_a_single_panel():
    """The per-pixel spot finder on the pixel centres of a single panel gives exactly the image path's result."""
    from mcstas_gisans.beam_centre_correction import _instrument, _projected_positions, beam_spot, beam_spot_pixels
    with h5py.File(DIRECT_BEAM_FILE, 'r') as f:
        image = f['entry0/D22/Detector 1/data1'][:, :, 0].astype(float)
    instrument = _instrument('d22', [0.0, 0.0], None, 6.0, 1)
    positions = _projected_positions(instrument)
    for window in (None, WINDOW):
        a = beam_spot(image, instrument.detector, window)
        b = beam_spot_pixels(image.reshape(-1), instrument.detector, positions, window)
        np.testing.assert_allclose(b['centre'], a['centre'], atol=1e-12)
        np.testing.assert_allclose(b['half'], a['half'], rtol=1e-12)


def _d3_direct_beam(path, offset, spot_x=0.0, sigma=(0.004, 0.005), total=2e6, seed=3):
    """A CSNS file with a Gaussian direct beam on the D3 banks of a detector at `offset`: at every wavelength the beam
    lands at the landing point of the unscattered beam (gravity drop ~ lambda^2), shifted by spot_x along x."""
    from test_csns_tof import write_csns
    from mcstas_gisans.beam_centre_correction import _instrument, _projected_positions
    from mcstas_gisans.tof_slices import tof_bin_wavelengths
    instrument = _instrument('csns_vsans', list(offset), None, None, 2)
    positions = _projected_positions(instrument)        # lab positions of the pixels (the detector at `offset`)
    lam = tof_bin_wavelengths(instrument, D3_TOF_EDGES_US * 1e-6, instrument.nominal_source_sample_distance)
    landing_x = instrument.direct_beam_landing_point_nexus(None)[0]
    drop = np.vectorize(lambda l: instrument.direct_beam_landing_point_nexus(l)[1])(lam)   # per (pixel, TOF bin)
    spectrum = np.exp(-0.5 * ((lam - 5.0) / 2.0) ** 2) * ((lam > 2.2) & (lam < 11.2))
    profile = np.exp(-0.5 * (((positions[:, 0:1] - landing_x - spot_x) / sigma[0]) ** 2
                             + ((positions[:, 1:2] - drop) / sigma[1]) ** 2))
    expected = spectrum * profile
    counts = np.random.default_rng(seed).poisson(expected * total / expected.sum())
    n = 64 * 250
    write_csns(path, {'module31': counts[:n], 'module32': counts[n:]}, D3_TOF_EDGES_US)
    return counts


def test_beam_centre_on_the_two_d3_banks_from_a_csns_file(tmp_path):
    """mg_beam_centre_correction on a CSNS direct beam (two D3 banks, TOF): the offset the file was made with, in
    every wavelength slice (the gravity drop differs by 5 mm between 2.2 and 11 AA)."""
    from mcstas_gisans.beam_centre_correction import find_centre_offset_pixels
    truth = np.array([-0.0216, 0.0067])
    path = str(tmp_path / 'direct.nxs')
    _d3_direct_beam(path, truth)
    found = find_centre_offset_pixels(path, sample_orientation=2, instrument_name='csns_vsans',
                                      wavelength_slices=[(2.2, 4.0), (4.0, 6.0), (6.0, 11.2)])
    # the centroid of a beam of sigma 4 mm sampled by 8.5 mm tubes (with module gaps) is biased by a few % of the
    # tube pitch along x (0.3 mm here); along the tubes (4 mm pixels) it is exact. --mcpl removes the x bias.
    for r in found['slices']:
        assert abs(r['offset'][0] - truth[0]) < 5e-4 and abs(r['offset'][1] - truth[1]) < 1e-4
    offsets = np.array([r['offset'] for r in found['slices']])
    assert np.all(offsets.std(axis=0) < 3e-5)                        # the slices agree: the gravity drop is right
    whole = find_centre_offset_pixels(path, sample_orientation=2, instrument_name='csns_vsans')
    np.testing.assert_allclose(whole['offset'], found['offset'], atol=5e-5)   # one slice over the band: sqrt(<lambda^2>)
    drops = [r['landing'][1] for r in found['slices']]
    assert drops[0] > drops[1] > drops[2]


def test_a_spot_on_the_d3_bank_gap_is_reported(tmp_path, capsys):
    from mcstas_gisans.beam_centre_correction import find_centre_offset_pixels
    offset = np.array([0.0, 0.002])                                   # the bank gap on the beam axis
    path = str(tmp_path / 'gap.nxs')
    _d3_direct_beam(path, offset)
    find_centre_offset_pixels(path, sample_orientation=2, instrument_name='csns_vsans')
    assert "gap between banks" in capsys.readouterr().out


def test_cli_with_a_csns_direct_beam_writes_a_json_accepted_by_mg_run(tmp_path, capsys):
    import json
    import sys
    from mcstas_gisans import beam_centre_correction
    from mcstas_gisans.run_cli import create_argparser, parse_args
    truth = np.array([-0.0216, 0.0067])
    path, out = str(tmp_path / 'direct.nxs'), str(tmp_path / 'centre.json')
    _d3_direct_beam(path, truth)
    argv = sys.argv
    try:
        sys.argv = ['mg_beam_centre_correction', path, '--instrument', 'csns_vsans', '--sample_orientation', '2',
                    '--wavelength_slice', '3', '5', '--wavelength_slice', '5', '8', '--json', out]
        beam_centre_correction.main()
        content = json.load(open(out))
        found = content['detector_centre_offset']
        assert abs(found[0] - truth[0]) < 5e-4 and abs(found[1] - truth[1]) < 1e-4
        assert [s['slice'] for s in content['wavelength_slices']] == [[3.0, 5.0], [5.0, 8.0]]
        capsys.readouterr()
        sys.argv = ['mg_run', 'x.mcpl', '-i', 'csns_vsans', '--no_t0_correction', '--no_mcpl_filtering', '--sample_orientation', '2', '--instrument_detector_centre_offset', out]
        args = parse_args(create_argparser())
        assert args.instrument_detector_centre_offset == content['detector_centre_offset']
        assert 'another geometry' not in capsys.readouterr().out
        sys.argv = ['mg_beam_centre_correction', path, '--instrument', 'csns_vsans', '--sample_nxs', path]
        with pytest.raises(SystemExit):
            beam_centre_correction.main()
    finally:
        sys.argv = argv


def test_simulation_cross_check_on_the_d3_banks(tmp_path):
    """--mcpl on the per-pixel path: a 'measurement' made from the McStas beam at a known offset gives that offset as
    the simulation-matched offset, and the intensity factor 1 at the matching time."""
    from test_csns_tof import write_csns
    from mcstas_gisans.beam_centre_correction import (compare_pixels_with_simulated_direct_beam, find_centre_offset_pixels,
                                                      simulate_direct_beam_pixels)
    from mcstas_gisans.particle_calculations import V2L
    from mcstas_gisans.tof_slices import pixel_path_lengths
    mcpl = "tests/data/d22_1e8/test_events.mcpl.gz"
    truth = np.array([-0.0180, 0.0040])
    sim = simulate_direct_beam_pixels(mcpl, truth, sample_orientation=2, instrument_name='csns_vsans')
    _, paths = pixel_path_lengths(sim['instrument'], sim['instrument'].nominal_source_sample_distance)
    tof_us = sim['wavelength'] * paths[sim['pixel']] / V2L * 1e6
    edges = np.arange(np.floor(tof_us.min()) - 100, tof_us.max() + 200, 100.0)
    time = 1e3 / sim['rates'].sum() * 1e3                               # ~1e6 counts
    counts = np.zeros((64 * 250 * 2, len(edges) - 1))
    np.add.at(counts, (sim['pixel'], np.searchsorted(edges, tof_us) - 1), sim['weight'] * time)
    counts = np.round(counts).astype(np.int64)
    path = str(tmp_path / 'direct.nxs')
    write_csns(path, {'module31': counts[:16000], 'module32': counts[16000:]}, edges)
    found = find_centre_offset_pixels(path, sample_orientation=2, instrument_name='csns_vsans')
    check = compare_pixels_with_simulated_direct_beam(found, mcpl, found['offset'], sample_orientation=2,
                                                      instrument_name='csns_vsans', experiment_time=time)
    np.testing.assert_allclose(check['simulation_matched_offset'], truth, atol=2e-5)
    assert check['slices'][0]['intensity_factor'] == pytest.approx(1.0, rel=0.02)
