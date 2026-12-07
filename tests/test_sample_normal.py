"""
Sample orientation as a surface-normal vector (review B-05): coordinates.CoordinateTransform builds the lab -> sample
rotation from the normal of the uninclined sample (any direction perpendicular to the beam) and the inclination; the
codes 0/1/2 of --sample_orientation are shorthands for three normals and give exactly the former transformations.

Invariants checked for tilted normals: the rotation is proper and orthonormal, the normal is the sample z axis, the beam
is incident at alpha; detection points, Q and exit angles of a sample rotated about the beam are those of the
unrotated sample rotated with it; gravity stays in the lab frame (the drop is the same for every orientation); the
specular reflection lands along the normal at 2 alpha.
"""
import subprocess
import sys

import numpy as np
import pytest

from mcstas_gisans.coordinates import (CoordinateTransform, SAMPLE_ORIENTATION_NORMALS, resolve_sample_normal,
                                       resolve_sample_normal_args, sample_normal_of, sample_orientation_code)
from mcstas_gisans.instrument import Instrument
from mcstas_gisans.instrument_defaults import resolve_instrument_parameters

RNG = np.random.default_rng(7)
TILTED = [(1.0, 1.0, 0.0), (-0.3, 0.8, 0.0), (0.2, -1.0, 0.0), (np.cos(2.0), np.sin(2.0), 0.0)]


def _rotation(transform):
    """The 3x3 lab -> sample (BornAgain) matrix of a transform, column by column."""
    return np.array([transform.nexus_to_bornagain(*e) for e in np.eye(3)]).T


def _rotate_about_beam(vectors, angle):
    c, s = np.cos(angle), np.sin(angle)
    m = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return vectors @ m.T


def _angle_of(normal):
    return np.arctan2(normal[1], normal[0])


# --- the normal and its codes ---------------------------------------------------------------------------------------

@pytest.mark.parametrize('code', [0, 1, 2])
def test_codes_are_shorthands_for_normals(code):
    normal = resolve_sample_normal(code)
    np.testing.assert_array_equal(normal, SAMPLE_ORIENTATION_NORMALS[code])
    assert sample_orientation_code(normal) == code
    assert sample_orientation_code(2.5 * normal) == code   # any length
    assert CoordinateTransform(0.01, list(normal)).axis_aligned


def test_tilted_normal_is_normalised_and_has_no_code():
    normal = resolve_sample_normal([3.0, 4.0, 0.0])
    np.testing.assert_allclose(normal, [0.6, 0.8, 0.0], rtol=0, atol=1e-16)
    assert sample_orientation_code(normal) is None
    assert not CoordinateTransform(0.01, normal).axis_aligned


@pytest.mark.parametrize('value, message', [([0, 0, 0], 'zero'), ([0, 1, 0.1], 'perpendicular to the beam'),
                                            ([1, 0], '3 finite numbers'), ([np.nan, 1, 0], '3 finite numbers'),
                                            (3, 'Unknown sample orientation')])
def test_invalid_normals(value, message):
    with pytest.raises(ValueError, match=message):
        resolve_sample_normal(value)


def test_args_resolution():
    from argparse import Namespace
    args = resolve_sample_normal_args(Namespace(sample_orientation=None, sample_normal=None))
    assert args.sample_normal == [0.0, 1.0, 0.0] and args.sample_orientation == 1
    args = resolve_sample_normal_args(Namespace(sample_orientation=None, sample_normal=[-2.0, 0.0, 0.0]))
    assert args.sample_normal == [-1.0, 0.0, 0.0] and args.sample_orientation == 0
    args = resolve_sample_normal_args(Namespace(sample_orientation=None, sample_normal=[1.0, 1.0, 0.0]))
    assert args.sample_orientation is None
    with pytest.raises(ValueError, match='use one of them'):
        resolve_sample_normal_args(Namespace(sample_orientation=2, sample_normal=[1.0, 0.0, 0.0]))
    assert sample_normal_of(Namespace(sample_orientation=2)) == [1.0, 0.0, 0.0]
    assert sample_normal_of(Namespace()) == [0.0, 1.0, 0.0]


@pytest.mark.parametrize('argv, message', [(['--sample_orientation', '0', '--sample_normal', '-1', '0', '0'], 'use one of them'),
                                           (['--sample_normal', '0', '1', '1'], 'perpendicular to the beam')])
def test_cli_errors(argv, message):
    res = subprocess.run([sys.executable, '-m', 'mcstas_gisans.run', 'x.mcpl', '-i', 'd22', '--wavelength_selected', '6']
                         + argv, capture_output=True, text=True)
    assert res.returncode != 0 and message in res.stderr


# --- the rotation -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('normal', TILTED + list(SAMPLE_ORIENTATION_NORMALS.values()))
@pytest.mark.parametrize('alpha', [0.0, 0.013, -0.2])
def test_rotation_is_proper_and_has_the_sample_axes(normal, alpha):
    transform = CoordinateTransform(alpha, normal)
    r = _rotation(transform)
    np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-15)
    assert np.linalg.det(r) == pytest.approx(1.0, abs=1e-15)
    n = resolve_sample_normal(normal)
    # the beam (lab z) is incident at alpha below the surface: (cos a, 0, -sin a) in the sample frame
    np.testing.assert_allclose(r @ [0, 0, 1], [np.cos(alpha), 0.0, -np.sin(alpha)], atol=1e-15)
    # the inclination is about the in-plane axis normal x beam, which stays the sample y axis
    np.testing.assert_allclose(r @ np.cross(n, [0, 0, 1]), [0, 1, 0], atol=1e-15)
    # without inclination the normal is the sample z axis
    np.testing.assert_allclose(_rotation(CoordinateTransform(0.0, normal)) @ n, [0, 0, 1], atol=1e-15)
    # round trip
    v = RNG.normal(size=(3, 50))
    np.testing.assert_allclose(np.array(transform.bornagain_to_nexus(*transform.nexus_to_bornagain(*v))), v, atol=1e-14)


# the transformations of the codes before B-05 (coordinates.py of 3.0.0.dev0 up to c2f6b4e), written out
_OLD_ORIENTATION = {0: (lambda x, y: (y, -x), lambda y, z: (-z, y)),
                    1: (lambda x, y: (x, y), lambda y, z: (y, z)),
                    2: (lambda x, y: (-y, x), lambda y, z: (z, -y))}


@pytest.mark.parametrize('code', [0, 1, 2])
def test_codes_give_exactly_the_former_transformations(code):
    alpha = 0.0123
    transform = CoordinateTransform(alpha, code)
    forward, inverse = _OLD_ORIENTATION[code]
    x, y, z = RNG.normal(size=(3, 1000)) * [[1.0], [1e-3], [20.0]]
    x[:3] = [0.0, -0.0, np.inf]
    yb, zb = transform.apply_sample_orientation_transform(x, y)
    yo, zo = forward(x, y)
    np.testing.assert_array_equal(yb, yo)
    np.testing.assert_array_equal(zb, zo)
    np.testing.assert_array_equal(np.signbit(yb), np.signbit(yo))
    xo, yo2 = inverse(yb, zb)
    xn, yn = transform._apply_inverse_sample_orientation_transform(yb, zb)
    np.testing.assert_array_equal(xn, xo)
    np.testing.assert_array_equal(yn, yo2)
    # full 3D transformation: orientation, then the (unchanged) 2D inclination rotation
    c, s = np.cos(-alpha), np.sin(-alpha)
    m = np.array([[c, -s], [s, c]])
    x_un, z_un = z, forward(x, y)[1]
    expected = (m[0, 0] * x_un + m[0, 1] * z_un, forward(x, y)[0], m[1, 0] * x_un + m[1, 1] * z_un)
    for got, exp in zip(transform.nexus_to_bornagain(x, y, z), expected):
        np.testing.assert_array_equal(got, exp)


@pytest.mark.parametrize('code', [0, 1, 2])
def test_image_rotation_follows_the_vector_transformation(code):
    transform = CoordinateTransform(0.0, code)
    nx, ny = 4, 3
    image = np.arange(nx * ny).reshape(nx, ny)
    rotated = transform.rotate_detector_image(image)
    # pixel (ix, iy) at NeXus (ix - 1.5, iy - 1): its sample-frame position sorts it into the rotated image
    ix, iy = np.meshgrid(np.arange(nx), np.arange(ny), indexing='ij')
    yb, zb = transform.apply_sample_orientation_transform(ix - 1.5, iy - 1.0)
    order_y = np.argsort(np.unique(yb)).tolist()
    jy = np.searchsorted(np.unique(yb), yb)
    jz = np.searchsorted(np.unique(zb), zb)
    assert order_y == list(range(rotated.shape[0]))
    np.testing.assert_array_equal(rotated[jy, jz], image)


def test_tilted_normal_has_no_image_rotation():
    with pytest.raises(ValueError, match='per-pixel'):
        CoordinateTransform(0.0, TILTED[0]).rotate_detector_image(np.zeros((2, 2)))


# --- physics invariants -------------------------------------------------------------------------------------------

def _instrument(normal, alpha=0.6, no_gravity=False):
    params = resolve_instrument_parameters('d22')
    params['detector']['resolution'] = [0.0, 0.0]
    return Instrument(params, alpha, 6.0, normal, no_gravity=no_gravity)


def _outgoing_rays(n=400):
    """Neutrons leaving the sample (sample frame, positions on the surface) towards the detector side."""
    alpha = np.deg2rad(0.6)
    phi = RNG.uniform(-0.02, 0.02, n)
    alpha_f = RNG.uniform(-0.005, 0.03, n)
    speed = 659.0
    v = speed * np.array([np.cos(alpha_f) * np.cos(phi), np.cos(alpha_f) * np.sin(phi), np.sin(alpha_f)])
    pos = np.array([RNG.uniform(-0.02, 0.02, n), RNG.uniform(-0.01, 0.01, n), np.zeros(n)])
    return pos, v, alpha


def _lab_hits(instrument, pos, v):
    det = instrument.detector
    _, x, y, z = det.detector_plane_intersection(*pos, *v, instrument.sample_detector_distance)
    return np.array(det.coords.bornagain_to_nexus(x, y, z)).T


@pytest.mark.parametrize('normal', TILTED)
def test_rotating_the_sample_about_the_beam_rotates_the_pattern(normal):
    """The same sample-frame neutrons: their detection points (no gravity) are those of the horizontal sample rotated
    about the beam by the angle between the normals."""
    pos, v, _ = _outgoing_rays()
    reference = _lab_hits(_instrument(1, no_gravity=True), pos, v)
    tilted = _lab_hits(_instrument(normal, no_gravity=True), pos, v)
    angle = _angle_of(resolve_sample_normal(normal)) - np.pi / 2
    np.testing.assert_allclose(tilted, _rotate_about_beam(reference, angle), rtol=0, atol=1e-12)


@pytest.mark.parametrize('normal', TILTED + [0, 2])
def test_gravity_acts_in_the_lab_frame(normal):
    """The gravity drop of a neutron is the same vertical displacement for every sample orientation: hits with gravity
    minus hits without are (0, -g t^2 / 2, 0) with the flight time of the neutron."""
    pos, v, _ = _outgoing_rays()
    with_g = _lab_hits(_instrument(normal), pos, v)
    without = _lab_hits(_instrument(normal, no_gravity=True), pos, v)
    drop = with_g - without
    np.testing.assert_allclose(drop[:, [0, 2]], 0.0, atol=1e-12)
    instrument = _instrument(normal)
    t, *_ = instrument.detector.detector_plane_intersection(*pos, *v, instrument.sample_detector_distance)
    np.testing.assert_allclose(drop[:, 1], -0.5 * 9.80665 * t ** 2, rtol=1e-9)
    reference = _lab_hits(_instrument(1), pos, v) - _lab_hits(_instrument(1, no_gravity=True), pos, v)
    np.testing.assert_allclose(drop, reference, rtol=1e-9, atol=1e-13)


@pytest.mark.parametrize('normal', TILTED)
def test_q_and_exit_angle_are_invariant_under_rotation_about_the_beam(normal):
    """Q (sample frame) and alpha_f of detection points rotated with the sample are unchanged (no gravity)."""
    points = np.column_stack([RNG.uniform(-0.4, 0.4, 200), RNG.uniform(-0.4, 0.4, 200), np.full(200, 17.6)])
    angle = _angle_of(resolve_sample_normal(normal)) - np.pi / 2
    reference, tilted = _instrument(1, no_gravity=True), _instrument(normal, no_gravity=True)
    q_ref = reference.calculate_q_from_nexus_positions(points, 6.0)
    q_tilted = tilted.calculate_q_from_nexus_positions(_rotate_about_beam(points, angle), 6.0)
    np.testing.assert_allclose(q_tilted, q_ref, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(tilted.calculate_exit_angles_from_nexus_positions(_rotate_about_beam(points, angle), 6.0),
                               reference.calculate_exit_angles_from_nexus_positions(points, 6.0), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize('normal', TILTED)
def test_specular_reflection_lands_along_the_normal(normal):
    """The mirror direction of the incident beam (sample frame (cos a, 0, sin a)) hits the detector at L tan(2 a) along
    the normal (no gravity), and has Qx = Qy = 0, alpha_f = alpha."""
    alpha = 0.6
    instrument = _instrument(normal, alpha=alpha, no_gravity=True)
    a = np.deg2rad(alpha)
    v = 600.0 * np.array([[np.cos(a)], [0.0], [np.sin(a)]])
    hit = _lab_hits(instrument, np.zeros((3, 1)), v)[0]
    n = resolve_sample_normal(normal)
    np.testing.assert_allclose(hit, [*(17.6 * np.tan(2 * a) * n[:2]), 17.6], rtol=0, atol=1e-12)
    q = instrument.calculate_q_from_nexus_positions(hit, 6.0)
    np.testing.assert_allclose(q[:2], 0.0, atol=1e-12)
    assert q[2] == pytest.approx(2 * 2 * np.pi / 0.6 * np.sin(a), rel=1e-12)
    assert instrument.calculate_exit_angles_from_nexus_positions(hit, 6.0) == pytest.approx(alpha, rel=1e-12)


def test_detector_extent_of_a_tilted_sample_encloses_the_panel():
    """The sample-frame extent (BornAgain angle window) of a tilted sample is the bounding box of the rotated panel."""
    det = _instrument(TILTED[0]).detector
    half = 0.512 * np.sqrt(2)   # 45 deg: the corners of the 1.024 m panel
    assert det.min_edge_y_bornagain == pytest.approx(-half) and det.max_edge_y_bornagain == pytest.approx(half)
    assert det.min_edge_z_bornagain == pytest.approx(-half) and det.max_edge_z_bornagain == pytest.approx(half)
    assert det.pixels_y_bornagain is None


def test_mg_run_with_a_tilted_sample_scatters_along_the_normal(tmp_path):
    """End to end: mg_run with --sample_normal 1 1 0 (45 deg): the intensity centroid of the GISANS pattern lies on the
    detector diagonal (it lies on +y for the horizontal sample). The intensities differ from those of the horizontal
    sample: the test beam is 0.3 mm wide and 14 mm high, so the footprint and the divergence in the plane of incidence
    depend on the orientation."""
    res = subprocess.run([sys.executable, '-m', 'mcstas_gisans.run', 'tests/data/d22_1e8/test_events.mcpl.gz', '-i', 'd22',
                          '--wavelength_selected', '6.0', '--outgoing_directions', '40', '--no_parallel', '--no_gravity',
                          '--alpha', '0.3', '--sample_normal', '1', '1', '0',
                          '--instrument_detector_resolution', '0', '0', '--savename', str(tmp_path / 'tilted')],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    import scipp as sc
    dg = sc.io.hdf5.load_hdf5(str(tmp_path / 'tilted.h5'))
    assert list(dg['instrument']['sample_normal'].value) == pytest.approx([np.sqrt(0.5), np.sqrt(0.5), 0.0])
    assert 'sample_orientation' not in dg['instrument']
    counts = dg['data'].values.reshape(128, 256)
    x = (np.arange(128) + 0.5) * 0.008 - 0.512
    y = (np.arange(256) + 0.5) * 0.004 - 0.512
    cx, cy = (counts.sum(axis=1) @ x) / counts.sum(), (counts.sum(axis=0) @ y) / counts.sum()
    assert cx > 0.03 and cy == pytest.approx(cx, rel=0.05)
