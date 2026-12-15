"""
He-3 tube detector efficiency (detector_efficiency.py, mg_run --detector_efficiency) and the TOF window rule
(--tof_frame_band).
"""
import numpy as np
import pytest

from mcstas_gisans.detector_efficiency import absorption_per_wavelength, pixel_efficiency, ray_paths
from test_run import COMMON_ARGV, _prepare_run, _read_events

# CSNS VSANS D3 as in the CSNS data-reduction scripts (Taisen Zuo): 20 bar, inner radius 3.6 mm, pitch 8.5 mm, 4 mm
# pixels, Al windows 0.97^4, detector 11.415 m behind the sample; the absorption coefficient 0.0732 / (cm bar AA)
D3 = dict(depth=11.415, pixel_length=0.004, radius=0.0036, pitch=0.0085)
D3_ABSORPTION = 0.0732 * 20 * 100        # 1/(m AA)
D3_WALL = 0.97 ** 4
D3_WAVELENGTHS = [2.2, 3.0, 4.0, 6.0, 8.0, 11.2]
# values of the CSNS efficiency calculation (modules/efficiency_calc.py of the package shared 2026-12-03) for the
# pixel at the beam centre (the same at every pixel below the beam height; above it the CSNS along-tube averaging
# gives up to 7 % less, an asymmetry the geometry does not have: see test_symmetry_and_constant_along_the_tube)
D3_CSNS_CENTRE = [0.7209, 0.7887, 0.8324, 0.8662, 0.8772, 0.8828]


def _chord_average(lam, points=None):
    """Mean absorption over the impact parameter across a D3 tube at normal incidence, times the wall factor:
    exact, or with `points` midpoint rays (the sampling of the CSNS calculation: 20)."""
    r = D3['radius']
    n = points or 400000
    s = (np.arange(n) + 0.5) / n * 2 - 1
    return D3_WALL * np.mean(-np.expm1(-D3_ABSORPTION * lam * 2 * r * np.sqrt(1 - s * s)))


def _efficiency(across, along, wavelengths, n_across=20, n_along=4, **kw):
    geometry = dict(D3, **kw)
    across, along = np.atleast_1d(across), np.atleast_1d(along)
    paths = ray_paths(across, along, np.full(across.shape, geometry['depth']), geometry['pixel_length'],
                      geometry['radius'], geometry['pitch'], n_across=n_across, n_along=n_along)
    return pixel_efficiency(*paths, wavelengths, D3_ABSORPTION, D3_WALL)


def test_absorption_coefficient_of_he3():
    # n sigma / lambda with the ideal gas at 293.15 K and 5333 b at 1.798 AA: 0.0733 / (cm bar AA)
    assert absorption_per_wavelength(1.0) / 100 == pytest.approx(0.07328, rel=1e-3)
    assert absorption_per_wavelength(1.0, 273.15) / absorption_per_wavelength(1.0) == pytest.approx(293.15 / 273.15)


def test_the_csns_efficiency_of_the_centre_pixel():
    """The CSNS numbers are the same chord average sampled with 20 midpoint rays across the tube, which is
    0.5-0.6 % above the exact average; the model here converges to the exact one."""
    eta = _efficiency(0.0005, 0.002, D3_WAVELENGTHS)[0]
    np.testing.assert_allclose([_chord_average(lam, 20) for lam in D3_WAVELENGTHS], D3_CSNS_CENTRE, atol=6e-5)
    np.testing.assert_allclose(eta, [_chord_average(lam) for lam in D3_WAVELENGTHS], rtol=3e-4)
    assert np.all((np.array(D3_CSNS_CENTRE) / eta > 1.004) & (np.array(D3_CSNS_CENTRE) / eta < 1.007))


def test_normal_incidence_is_the_chord_average():
    """Far from the tube, at the beam: the mean of 1 - exp(-Sigma c) over the impact parameter b across the tube,
    c = 2 sqrt(r^2 - b^2) (rays uniform in angle are uniform in b)."""
    # Two small real effects on top (about r / (2 L) = 1.6e-4 relative on D3, at most 2.5e-4): the neutrons are absorbed mostly in
    # the front half of the tube, where the voxel subtends a slightly larger angle than at the tube axis, and the
    # pixel at the beam height is entered first by the oblique rays at both of its ends.
    for lam in (2.0, 6.0, 11.0):
        for along in (0.0, 0.1):
            assert _efficiency(0.0, along, [lam], n_across=8)[0, 0] == pytest.approx(_chord_average(lam), rel=4e-4)
            converged = _efficiency(0.0, along, [lam], n_across=32, n_along=16)[0, 0] / _chord_average(lam) - 1
            assert 0 <= converged < 2.5e-4


def test_symmetry_and_constant_along_the_tube():
    """The sample sees the detector symmetrically: the efficiency is even in both coordinates, and along the tube it
    is the absorbed fraction of the rays aimed at the pixel (oblique rays partly absorbed in the next voxel are
    counted there): constant within 1e-3 up to the end of the D3 tubes (|y| = 0.5 m), at any number of rays."""
    along = np.array([-0.498, -0.25, -0.002, 0.002, 0.25, 0.498])
    for n_along in (2, 8):
        eta = _efficiency(np.full(6, 0.25), along, [2.2, 11.2], n_along=n_along)
        np.testing.assert_allclose(eta, eta[::-1], rtol=1e-12)
        np.testing.assert_allclose(eta, np.broadcast_to(eta[2], eta.shape), rtol=1e-3)
    across = _efficiency(np.array([-0.5, 0.5]), np.array([0.1, 0.1]), [4.0])
    assert across[0, 0] == pytest.approx(across[1, 0], rel=1e-12)


def test_neighbouring_tubes_shadow_only_at_large_angles():
    """A neighbouring tube lies in front of the pixel's tube only for rays more oblique than about
    acos(sqrt(2 r / pitch)) = 23 deg (D3): none on a detector 11.4 m away, a loss beyond."""
    lam = [4.0]

    def without_neighbours(x):
        paths = ray_paths(np.array([x]), np.array([0.0]), np.array([11.415]), 0.004, 0.0036, 0.0085,
                          n_across=64, n_along=4, neighbours=0)
        return pixel_efficiency(*paths, lam, D3_ABSORPTION, D3_WALL)[0, 0]

    for x in (0.6, 4.0):                                     # 3 and 19 deg
        assert _efficiency(x, 0.0, lam, n_across=64)[0, 0] == pytest.approx(without_neighbours(x), rel=1e-12)
    for x in (8.0, 16.0):                                    # 35 and 54 deg
        assert _efficiency(x, 0.0, lam, n_across=64)[0, 0] < 0.99 * without_neighbours(x)


def test_efficiency_table_interpolates_the_model():
    from mcstas_gisans.instrument import Instrument
    from mcstas_gisans.instrument_defaults import resolve_instrument_parameters
    params = resolve_instrument_parameters('csns_vsans')
    params['detector_efficiency'] = True
    detector = Instrument(params, 0.2, None, 2).detector
    efficiency = detector.efficiency
    assert efficiency.table.shape == (detector.n_pixels, len(efficiency.wavelengths))
    pixels = np.array([0, 124, 16000 + 250 * 3 + 124, 31999])
    positions = detector.get_pixel_positions(11.5)[pixels]
    lam = np.array([2.3, 5.55, 9.1, 11.7])
    settings = params['detector']['he3_efficiency']
    paths = ray_paths(positions[:, 0], positions[:, 1], np.full(4, 11.5), 0.004, settings['tube_radius'], 0.0085,
                      n_across=16, n_along=4)
    exact = np.array([pixel_efficiency(*(a[i:i + 1] for a in paths), [lam[i]],
                                       absorption_per_wavelength(settings['pressure_bar']),
                                       settings['wall_transmission'])[0, 0] for i in range(4)])
    np.testing.assert_allclose(efficiency(pixels, lam), exact, rtol=5e-4)   # linear interpolation in log(lambda)


def test_instrument_without_tube_parameters_refuses_the_efficiency():
    from mcstas_gisans.instrument import Instrument
    from mcstas_gisans.instrument_defaults import resolve_instrument_parameters
    params = resolve_instrument_parameters('skadi')
    params['detector_efficiency'] = True
    with pytest.raises(ValueError, match='he3_efficiency'):
        Instrument(params, 0.2, None, 2)


def test_the_run_weights_every_hit_with_the_efficiency():
    """Same seed with and without --detector_efficiency: the same pixels, weights scaled by the efficiency of the
    pixel at the neutron's wavelength (D22: 15 bar, 6 AA: ~0.96)."""
    from mcstas_gisans.run import process_particles
    argv = COMMON_ARGV + ["-i", "d22", "--wavelength_selected", "6.0"]
    particles, params = _prepare_run(argv)
    _, params_eff = _prepare_run(argv + ["--detector_efficiency"])
    assert params['instrument'].detector.efficiency is None
    efficiency = params_eff['instrument'].detector.efficiency
    scattered = 0
    for i in range(400):   # one neutron at a time: every pixel gets the efficiency at that neutron's wavelength
        if scattered >= 3 and i >= 12:
            break
        plain = process_particles(particles[i:i + 1], params, start_index=i)['pixelHist'].reshape(-1)
        weighted = process_particles(particles[i:i + 1], params_eff, start_index=i)['pixelHist'].reshape(-1)
        hit = np.flatnonzero(plain)
        scattered += len(hit) > 1
        np.testing.assert_array_equal(np.flatnonzero(weighted), hit)
        np.testing.assert_allclose(weighted[hit], plain[hit] * efficiency(hit, particles[i, 7]), rtol=1e-12)
        assert np.all((efficiency(hit, particles[i, 7]) > 0.94) & (efficiency(hit, particles[i, 7]) < 0.98))
    assert scattered > 0


def test_tof_frame_band_centres_the_band():
    from mcstas_gisans.parameters import tof_frame_band_start
    # CSNS VSANS D3 frame skipping: 2.2-11.2 AA, 80 ms, 33.5 m -> 16.733 ms in the files (3956.2 in the CSNS rule)
    assert tof_frame_band_start([2.2, 11.2], 0.080, 33.5) * 1e3 == pytest.approx(16.736, abs=1e-3)
    assert tof_frame_band_start([2.2, 6.7], 0.040, 33.5) * 1e3 == pytest.approx(17.68, abs=1e-2)
    _, params = _prepare_run(COMMON_ARGV + ["-i", "csns_vsans", "--no_mcpl_filtering", "--no_t0_correction",
                                            "--tof_frame_period", "80", "--tof_frame_band", "2.2", "11.2"])
    assert params['tof_frame'] == pytest.approx((tof_frame_band_start([2.2, 11.2], 0.080, 33.5), 0.080))


@pytest.mark.parametrize('cli, message', [(['--tof_frame_band', '2.2', '11.2'], 'give both'),
                                          (['--tof_frame_period', '80', '--tof_frame_start', '16',
                                            '--tof_frame_band', '2.2', '11.2'], 'give one'),
                                          (['--tof_frame_period', '80', '--tof_frame_band', '11.2', '2.2'], 'LAMBDA_MIN')])
def test_invalid_frame_band(cli, message, capsys):
    with pytest.raises(SystemExit):
        _prepare_run(COMMON_ARGV + ["-i", "csns_vsans", "--no_mcpl_filtering", "--no_t0_correction"] + cli)
    assert message in capsys.readouterr().err
