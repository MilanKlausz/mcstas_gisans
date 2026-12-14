"""
Detectors of several flat banks (review B-01/B-02, geometry.py): the definition forms (one panel, banks with
centre/modules/rotation, vectors, NeXus geometry files, JSON instrument files), the ray-bank intersection with gravity,
the choice of the bank (shadowing, gaps), the CSNS D3 layout, and mg_run with banks.
"""
import json
import subprocess
import sys

import h5py
import numpy as np
import pytest

from mcstas_gisans.detector import Detector
from mcstas_gisans.geometry import banks_from_parameters, geometry_from_nexus
from mcstas_gisans.instrument import Instrument
from mcstas_gisans.instrument_defaults import resolve_instrument_parameters

RNG = np.random.default_rng(11)
PANEL = {'size': [1.024, 1.024], 'pixels': [128, 256], 'resolution': [0.0, 0.007], 'direct_beam_centre_offset': [0.03, -0.02]}


def detector(det_params, distance=10.0, normal=1, no_gravity=False, alpha=0.0):
    return Detector(det_params, alpha, normal, no_gravity, distance)


def rays_to(points, speed=600.0):
    """Sample-frame (code 1, alpha 0: x_BA = z, y_BA = x, z_BA = y) velocities from the sample towards lab points."""
    p = np.asarray(points, dtype=float)
    d = p / np.linalg.norm(p, axis=-1, keepdims=True) * speed
    zero = np.zeros(len(p))
    return zero, zero, zero, d[:, 2], d[:, 0], d[:, 1]


def hits(det, points, rng_seed=0):
    return det.hit_pixels(*rays_to(points), np.random.RandomState(rng_seed))


# --- definition forms -----------------------------------------------------------------------------------------------

def test_single_panel_is_one_bank_with_the_same_pixels():
    single = detector(PANEL)
    assert single.single_panel and len(single.banks) == 1 and single.n_pixels == 128 * 256
    np.testing.assert_array_equal(single.banks[0].pixel_positions(), single.get_pixel_positions(10.0))
    as_bank = detector({'resolution': PANEL['resolution'], 'direct_beam_centre_offset': PANEL['direct_beam_centre_offset'],
                        'banks': {'panel': {'size': PANEL['size'], 'pixels': PANEL['pixels']}}})
    assert not as_bank.single_panel
    np.testing.assert_array_equal(as_bank.get_pixel_positions(10.0), single.get_pixel_positions(10.0))
    # the same pixels hit by the general (bank) path as by the version-2 arithmetic of the single panel
    points = np.column_stack([RNG.uniform(-0.6, 0.6, 5000), RNG.uniform(-0.6, 0.6, 5000), np.full(5000, 10.0)])
    p1, v1, t1 = hits(single, points)
    p2, v2, t2 = hits(as_bank, points)
    np.testing.assert_array_equal(v1, v2)
    np.testing.assert_array_equal(p1[v1], p2[v2])
    np.testing.assert_allclose(t1, t2, rtol=1e-12)
    assert single.get_detector_angle_maximum(10.0) == pytest.approx(as_bank.get_detector_angle_maximum(10.0), abs=1e-12)


def test_modules_leave_gaps_without_pixels():
    banks = banks_from_parameters({'pixels': [8, 2], 'pixel_size': [0.01, 0.05], 'modules': [2, 1],
                                   'module_gap': [0.004, 0.0], 'banks': {'b': {}}}, 5.0)
    x = banks[0].x
    np.testing.assert_allclose(x.pixel_centres(), [-0.037, -0.027, -0.017, -0.007, 0.007, 0.017, 0.027, 0.037], atol=1e-15)
    idx, inside = x.index(np.array([-0.0415, -0.0005, 0.0015, 0.0025, 0.0415, 0.05]))
    np.testing.assert_array_equal(inside, [True, False, False, True, True, False])   # gap: -0.002 .. 0.002
    np.testing.assert_array_equal(idx[inside], [0, 4, 7])


def test_explicit_pixel_centres():
    banks = banks_from_parameters({'banks': [{'name': 'tubes', 'x_pixel_centres': [-0.1, 0.0, 0.25],
                                              'y_pixel_centres': [0.0, 0.1], 'pixel_size': [0.05, 0.1]}]}, 4.0)
    np.testing.assert_allclose(banks[0].pixel_positions()[:, 0], [-0.1, -0.1, 0.0, 0.0, 0.25, 0.25])
    assert banks[0].name == 'tubes'
    with pytest.raises(ValueError, match='overlap'):
        banks_from_parameters({'banks': [{'x_pixel_centres': [0, 0.01], 'y_pixel_centres': [0, 1],
                                          'pixel_size': [0.05, 0.1]}]}, 4.0)


@pytest.mark.parametrize('rotation, tilt', [(30.0, 0.0), (0.0, -20.0), (25.0, 10.0)])
def test_rotation_form_equals_vector_form(rotation, tilt):
    rot = banks_from_parameters({'banks': {'b': {'size': [0.4, 0.3], 'pixels': [4, 3], 'centre': [0.5, 0.1, 6.0],
                                                 'rotation': rotation, 'tilt': tilt}}}, 10.0)[0]
    r, t = np.deg2rad(rotation), np.deg2rad(tilt)
    normal = np.array([np.sin(r) * np.cos(t), np.sin(t), np.cos(r) * np.cos(t)])
    np.testing.assert_allclose(rot.normal, normal, atol=1e-15)   # rotation turns towards +x, tilt upwards
    vec = banks_from_parameters({'banks': {'b': {'size': [0.4, 0.3], 'pixels': [4, 3], 'origin': [0.5, 0.1, 6.0],
                                                 'x_axis': list(rot.x_axis), 'y_axis': list(rot.y_axis)}}}, 10.0)[0]
    np.testing.assert_allclose(vec.pixel_positions(), rot.pixel_positions(), atol=1e-15)


@pytest.mark.parametrize('definition, message', [
    ({'banks': {'b': {'size': [1, 1], 'pixels': [2, 2], 'colour': 'red'}}}, 'unknown keys'),
    ({'banks': {'b': {'size': [1, 1]}}}, "'pixels' is required"),
    ({'banks': {'b': {'pixels': [2, 2]}}}, "give 'size' or 'pixel_size'"),
    ({'banks': {'b': {'size': [1, 1], 'pixels': [3, 2], 'modules': [2, 1]}}}, 'cannot be split'),
    ({'banks': {'b': {'size': [1, 1], 'pixels': [2, 2], 'origin': [0, 0, 1]}}}, 'needs'),
    ({'banks': {'b': {'size': [1, 1], 'pixels': [2, 2], 'origin': [0, 0, 1], 'x_axis': [1, 0, 0], 'y_axis': [1, 1, 0]}}}, 'orthogonal'),
    ({'banks': {}}, 'empty'),
    ({'pixles': [1, 1], 'banks': {'b': {'size': [1, 1], 'pixels': [2, 2]}}}, "unknown keys"),
])
def test_invalid_definitions(definition, message):
    with pytest.raises(ValueError, match=message):
        banks_from_parameters(definition, 5.0)


# --- CSNS D3 ----------------------------------------------------------------------------------------------------------

def _d3_reduction_script_x():
    """Tube x centres [mm] of the CSNS reduction script data_reduce_D3.py (as relayed 2026-12-07)."""
    first = np.arange(0, 8.5 * 16, 8.5) - (8.5 * 64 * 2 + 2 * 6 + 6.4) / 2 + 8.5 / 2
    left = np.concatenate([first + 138 * k for k in range(4)])
    right = np.concatenate([first + 138 * k + 6.4 for k in range(4, 8)]) - 2
    return np.concatenate([left, right])


def test_d3_banks_have_the_pixels_of_the_csns_reduction_script():
    params = resolve_instrument_parameters('csns_vsans')
    det = Instrument(params, 0.3, None, 2).detector
    assert [b.name for b in det.banks] == ['module31', 'module32'] and det.n_pixels == 2 * 64 * 250
    pos = det.get_pixel_positions(11.5).reshape(128, 250, 3)
    beam_x, beam_y = 24.45, -2.0   # the script's default beam centre (tube 66, pixel 124) in its array coordinates
    np.testing.assert_allclose(pos[:, 0, 0] * 1e3, _d3_reduction_script_x() - beam_x, atol=1e-9)
    np.testing.assert_allclose(pos[0, :, 1] * 1e3, np.arange(-498, 502, 4) - beam_y, atol=1e-9)
    np.testing.assert_allclose(pos[..., 2], 11.5)
    numbers = np.concatenate([b.facility_numbers() for b in det.banks])
    assert numbers[0] == 1311000001 and numbers[250] == 1311000251 and numbers[16000] == 1321000001
    assert numbers[-1] == 1321000000 + 64 * 250


def test_d3_gaps_lose_the_neutrons():
    det = Instrument(resolve_instrument_parameters('csns_vsans'), 0.0, None, 1, no_gravity=True).detector
    det.banks[0].resolution = det.banks[1].resolution = (0.0, 0.0)
    offset = -0.02445
    script_x = (_d3_reduction_script_x() * 1e-3)
    tube_centres = script_x[[0, 15, 16, 63, 64, 127]] + offset
    module_gap = 0.5 * (script_x[15] + script_x[16]) + offset   # 2 mm gap between modules
    bank_gap = 0.5 * (script_x[63] + script_x[64]) + offset     # 6.4 mm between the banks
    points = np.column_stack([np.r_[tube_centres, module_gap, bank_gap], np.full(8, 0.1), np.full(8, 11.5)])
    pixel, valid, _ = hits(det, points)
    np.testing.assert_array_equal(valid, [True] * 6 + [False, False])
    np.testing.assert_array_equal(pixel[:6] // 250, [0, 15, 16, 63, 64, 127])


# --- ray tracing ----------------------------------------------------------------------------------------------------

def test_the_nearer_bank_shadows_the_farther_one():
    det = detector({'banks': {'rear': {'size': [1.0, 1.0], 'pixels': [10, 10], 'centre': [0, 0, 10.0]},
                              'front': {'size': [0.2, 0.2], 'pixels': [4, 4], 'centre': [0.3, 0.0, 5.0]}}}, no_gravity=True)
    points = np.array([[0.6, 0.0, 10.0], [0.3, 0.3, 10.0], [-0.3, 0.0, 10.0]])
    pixel, valid, t = hits(det, points)
    assert valid.all()
    rear, front = det.banks
    assert front.offset <= pixel[0] < front.offset + front.n_pixels   # through the front bank: stopped there
    assert pixel[1] < rear.n_pixels and pixel[2] < rear.n_pixels
    assert t[0] == pytest.approx(np.linalg.norm([0.3, 0, 5.0]) / 600.0, rel=1e-12)


@pytest.mark.parametrize('rotation, tilt', [(35.0, 0.0), (0.0, 25.0), (-20.0, -15.0)])
def test_hits_on_rotated_banks_with_gravity(rotation, tilt):
    """The hit is on the bank plane and on the parabola of the neutron, at the first crossing."""
    det = detector({'banks': {'b': {'size': [1.2, 1.2], 'pixels': [60, 60], 'centre': [0.4, 0.2, 3.0],
                                    'rotation': rotation, 'tilt': tilt}}})
    bank = det.banks[0]
    n = 50
    targets = bank.to_lab(RNG.uniform(-0.5, 0.5, n), RNG.uniform(-0.5, 0.5, n))
    x, y, z, vx, vy, vz = rays_to(targets, speed=300.0)   # slow neutrons: a visible drop
    t, point, index = det.bank_hits(x, y, z, vx, vy, vz)
    assert np.all(index == 0)
    v_lab = np.column_stack([vy, vz, vx])
    expected = v_lab * t[:, None] + 0.5 * np.array([0.0, -9.80665, 0.0]) * t[:, None] ** 2
    np.testing.assert_allclose(point, expected, atol=1e-12)
    np.testing.assert_allclose((point - bank.origin) @ bank.normal, 0.0, atol=1e-12)
    # first crossing: the plane is not crossed earlier (brute force along the trajectory)
    for i in range(5):
        ts = np.linspace(0, t[i], 2001)[:-1]
        path = v_lab[i] * ts[:, None] + 0.5 * np.array([0, -9.80665, 0]) * ts[:, None] ** 2
        side = (path - bank.origin) @ bank.normal
        assert np.all(np.sign(side) == np.sign(side[0]))
    pixel, valid, _ = det.hit_pixels(x, y, z, vx, vy, vz, np.random.RandomState(1))
    assert valid.all()
    ix, iy = np.divmod(pixel, 60)
    u, w = bank.local(point)
    np.testing.assert_array_equal(ix, np.floor((u + 0.6) / 0.02).astype(int))
    np.testing.assert_array_equal(iy, np.floor((w + 0.6) / 0.02).astype(int))


def test_rays_away_from_every_bank_are_lost():
    det = detector({'banks': {'b': {'size': [0.5, 0.5], 'pixels': [5, 5], 'centre': [0, 0, 5.0]}}}, no_gravity=True)
    pixel, valid, t = det.hit_pixels(*rays_to(np.array([[0.0, 0.0, -5.0], [0, 0, 5.0]])), np.random.RandomState(0))
    np.testing.assert_array_equal(valid, [False, True])
    assert np.isnan(t[0])


def test_angle_window_and_pixel_windows_cover_the_banks():
    det = Instrument(resolve_instrument_parameters('csns_vsans'), 0.3, None, 2).detector
    h_min, h_max, v_min, v_max = det.get_detector_angle_maximum(11.5)
    for bank in det.banks:
        corners = bank.corners()
        h, v = det.angle_range_of_points(corners)[::2], det.angle_range_of_points(corners)[1::2]
        assert h_min <= h[0] and h[1] <= h_max and v_min <= v[0] and v[1] <= v_max
    window = det.get_pixels_angle_range(np.array([16000, 16001]))
    whole = det.angle_range_of_points(det.banks[1].pixel_corners(np.array([0]), np.array([0, 1])).reshape(-1, 3))
    assert window == pytest.approx(whole)


def test_direction_filter_of_a_region_on_banks():
    """directions_reaching_region on a detector of banks: every direction whose unsmeared hit is a pixel of the
    region is kept; directions far from it are dropped."""
    from mcstas_gisans.run import _reach_table, directions_reaching_region
    inst = Instrument(resolve_instrument_parameters('csns_vsans'), 0.5, None, 2)
    det = inst.detector
    keep = np.zeros(det.n_pixels, dtype=bool)
    keep[16000 + 20 * 250: 16000 + 30 * 250] = True   # tubes 20-29 of module32
    table = _reach_table(keep, det)
    alpha_f = np.linspace(-3, 3, 61)
    phi_f = np.linspace(-3, 3, 61)
    reach = directions_reaching_region(inst, table, 0.0, 0.0, 0.0, 600.0, 0.0, alpha_f, phi_f)
    a, p = np.meshgrid(np.deg2rad(alpha_f), np.deg2rad(phi_f))
    vx, vy, vz = 600 * np.cos(a) * np.cos(p), 600 * np.cos(a) * np.sin(p), 600 * np.sin(a)
    _, point, index = det.bank_hits(0.0, 0.0, 0.0, vx, vy, vz)
    sigma = det.banks[1].sigma
    hit_pixel = np.full(vx.shape, -1)
    for i, bank in enumerate(det.banks):
        sel = index == i
        u, w = bank.local(point[sel])
        ix, okx = bank.x.index(u)
        iy, oky = bank.y.index(w)
        hit_pixel[sel] = np.where(okx & oky, bank.offset + ix * 250 + iy, -1)
    in_region = (hit_pixel >= 0) & keep[np.clip(hit_pixel, 0, None)]
    assert in_region.any() and np.all(reach[in_region])
    assert not reach.all() and reach.sum() < 0.5 * reach.size
    assert sigma[1] > 0


# --- NeXus geometry files and JSON instrument files ------------------------------------------------------------------

def _nx(group, cls):
    group.attrs['NX_class'] = cls
    return group


def write_nexus_geometry(path, banks, rotation_y_deg=0.0):
    """An ESS-style geometry file: NXdetector groups with detector_number (tube, pixel), x/y_pixel_offset and a
    depends_on chain (translation along z, optionally a rotation about y)."""
    with h5py.File(path, 'w') as f:
        entry = _nx(f.create_group('entry'), 'NXentry')
        instrument = _nx(entry.create_group('instrument'), 'NXinstrument')
        _nx(entry.create_group('sample'), 'NXsample')
        for name, (x_centres, y_centres, distance, first) in banks.items():
            d = _nx(instrument.create_group(name), 'NXdetector')
            u, v = np.meshgrid(x_centres, y_centres, indexing='ij')
            d['detector_number'] = first + np.arange(u.size).reshape(u.shape)
            for axis, values in (('x', u), ('y', v)):
                d[f'{axis}_pixel_offset'] = values
                d[f'{axis}_pixel_offset'].attrs['units'] = 'm'
            t = _nx(d.create_group('transformations'), 'NXtransformations')
            t['distance'] = distance
            t['distance'].attrs.update(transformation_type='translation', vector=[0, 0, 1.0], units='m', depends_on='.')
            chain = f'/entry/instrument/{name}/transformations/distance'
            if rotation_y_deg:
                t['rotation'] = rotation_y_deg
                t['rotation'].attrs.update(transformation_type='rotation', vector=[0, 1.0, 0], units='deg',
                                           depends_on=chain)
                chain = f'/entry/instrument/{name}/transformations/rotation'
            d['depends_on'] = chain


def test_nexus_geometry_gives_the_banks_of_the_equivalent_definition(tmp_path):
    x_left = -0.3 + 0.01 * np.arange(6)
    x_right = 0.05 + np.r_[0.01 * np.arange(3), 0.034 + 0.01 * np.arange(3)]   # two modules with a 4 mm gap
    y = -0.02 + 0.02 * np.arange(3)
    path = tmp_path / 'geometry.nxs'
    write_nexus_geometry(path, {'left': (x_left, y, 11.5, 1000), 'right': (x_right, y, 11.5, 5000)})
    banks = geometry_from_nexus(str(path), resolution=[0.0, 0.004])
    assert [b.name for b in banks] == ['left', 'right']
    np.testing.assert_allclose(banks[0].pixel_positions()[:, 0], np.repeat(x_left, 3), atol=1e-14)
    np.testing.assert_allclose(banks[1].pixel_positions()[:, 0], np.repeat(x_right, 3), atol=1e-14)
    np.testing.assert_allclose(banks[0].pixel_positions()[:, 2], 11.5)
    np.testing.assert_array_equal(banks[1].facility_numbers(), 5000 + np.arange(18))
    assert banks[0].x.regular is not None and banks[1].x.regular is None
    # the detector from the file: the same pixels hit as for the dict definition
    det_file = detector({'nexus_geometry': str(path), 'resolution': [0.0, 0.0]}, distance=11.5, no_gravity=True)
    det_dict = detector({'banks': {'left': {'x_pixel_centres': list(x_left), 'y_pixel_centres': list(y),
                                            'pixel_size': [0.01, 0.02], 'centre': [0, 0, 11.5]},
                                   'right': {'x_pixel_centres': list(x_right), 'y_pixel_centres': list(y),
                                             'pixel_size': [0.01, 0.02], 'centre': [0, 0, 11.5]}}}, distance=11.5,
                        no_gravity=True)
    np.testing.assert_allclose(det_file.get_pixel_positions(11.5), det_dict.get_pixel_positions(11.5), atol=1e-14)
    points = np.column_stack([RNG.uniform(-0.32, 0.12, 3000), RNG.uniform(-0.04, 0.04, 3000), np.full(3000, 11.5)])
    p1, v1, _ = hits(det_file, points)
    p2, v2, _ = hits(det_dict, points)
    np.testing.assert_array_equal(v1, v2)
    np.testing.assert_array_equal(p1[v1], p2[v2])
    assert 0 < v1.mean() < 1


def test_nexus_geometry_with_a_rotation(tmp_path):
    path = tmp_path / 'rotated.nxs'
    write_nexus_geometry(path, {'side': (0.01 * np.arange(5), 0.02 * np.arange(3), 4.0, 1)}, rotation_y_deg=30.0)
    bank = geometry_from_nexus(str(path))[0]
    r = np.deg2rad(30.0)
    # the offsets rotate with the bank (rotation about y, then the translation along z)
    np.testing.assert_allclose(bank.pixel_positions()[3], [0.01 * np.cos(r), 0.0, 4.0 - 0.01 * np.sin(r)], atol=1e-14)
    np.testing.assert_allclose(abs(bank.normal @ [np.sin(r), 0, np.cos(r)]), 1.0, atol=1e-12)


def test_nexus_geometry_errors(tmp_path):
    path = tmp_path / 'bent.nxs'
    write_nexus_geometry(path, {'bent': (0.01 * np.arange(4), 0.02 * np.arange(3), 4.0, 1)})
    with h5py.File(path, 'a') as f:
        offsets = f['entry/instrument/bent/y_pixel_offset'][()]
        offsets[2, 1] += 0.003
        f['entry/instrument/bent/y_pixel_offset'][...] = offsets
    with pytest.raises(ValueError, match='flat rectilinear grid'):
        geometry_from_nexus(str(path))
    with pytest.raises(ValueError, match="no NXdetector 'other'"):
        geometry_from_nexus(str(path), ['other'])


def _instrument_json(path, detector_definition):
    path.write_text(json.dumps({'name': 'test_banks', 'nominal_source_sample_distance': 38.43,
                                'sample_detector_distance': 4.0, 'tof_instrument': True,
                                'detector': detector_definition}))
    return str(path)


def test_instrument_definition_file(tmp_path):
    path = _instrument_json(tmp_path / 'inst.json', {'resolution': [0.002, 0.002],
                                                     'banks': {'a': {'size': [0.5, 0.5], 'pixels': [10, 10]}}})
    params = resolve_instrument_parameters(path)
    assert params['name'] == 'test_banks' and params['definition_file'] == path
    assert Instrument(params, 0.3, None, 1).detector.n_pixels == 100
    # a relative NeXus geometry path is relative to the JSON file
    write_nexus_geometry(tmp_path / 'g.nxs', {'d': (0.01 * np.arange(4), 0.02 * np.arange(3), 4.0, 1)})
    params = resolve_instrument_parameters(_instrument_json(tmp_path / 'nx.json', {'nexus_geometry': 'g.nxs'}))
    assert Instrument(params, 0.3, None, 1).detector.n_pixels == 12


# --- the definition forms give identical detectors ---------------------------------------------------------------

D3_OFFSET = (-0.02445, 0.002)
D3_FIRST = {'module31': 1311000001, 'module32': 1321000001}
D3_CENTRE_X = {'module31': -0.2782, 'module32': 0.2782}
# per bank: 4 modules of 16 tubes (pitch 8.5 mm, 2 mm gaps), 250 pixels of 4 mm, centred on the bank centre
D3_X_CENTRES = [-0.275 + m * 0.138 + (i + 0.5) * 0.0085 for m in range(4) for i in range(16)]
D3_Y_CENTRES = [-0.5 + (j + 0.5) * 0.004 for j in range(250)]
D3_COMMON = {'pixel_size': [0.0085, 0.004], 'resolution': [0.0, 0.008]}


def _d3_forms(tmp_path):
    """The CSNS VSANS D3 detector (two banks with module gaps) in every definition form, written independently from
    its specification (not from the built-in definition)."""
    forms = {'built-in': resolve_instrument_parameters('csns_vsans')['detector']}
    forms['JSON file'] = resolve_instrument_parameters(_instrument_json(tmp_path / 'd3.json', {
        'direct_beam_centre_offset': list(D3_OFFSET), 'pixels': [64, 250], 'modules': [4, 1], 'module_gap': [0.002, 0.0],
        **D3_COMMON,
        'banks': {name: {'centre': [D3_CENTRE_X[name], 0.0], 'first_detector_number': D3_FIRST[name]} for name in D3_FIRST}}))['detector']
    forms['pixel centres'] = {'direct_beam_centre_offset': list(D3_OFFSET), **D3_COMMON, 'banks': {
        name: {'centre': [D3_CENTRE_X[name], 0.0], 'x_pixel_centres': D3_X_CENTRES, 'y_pixel_centres': D3_Y_CENTRES,
               'first_detector_number': D3_FIRST[name]} for name in D3_FIRST}}
    forms['vectors'] = {**D3_COMMON, 'pixels': [64, 250], 'modules': [4, 1], 'module_gap': [0.002, 0.0], 'banks': {
        name: {'origin': [D3_CENTRE_X[name] + D3_OFFSET[0], D3_OFFSET[1], 11.5], 'x_axis': [1, 0, 0], 'y_axis': [0, 1, 0],
               'first_detector_number': D3_FIRST[name]} for name in D3_FIRST}}
    write_nexus_geometry(tmp_path / 'd3.nxs', {
        name: (np.array(D3_X_CENTRES) + D3_CENTRE_X[name] + D3_OFFSET[0], np.array(D3_Y_CENTRES) + D3_OFFSET[1], 11.5,
               D3_FIRST[name]) for name in D3_FIRST})
    forms['NeXus file (JSON)'] = resolve_instrument_parameters(_instrument_json(tmp_path / 'd3_nx.json', {
        'nexus_geometry': 'd3.nxs', 'resolution': D3_COMMON['resolution']}))['detector']
    return forms


def _panel_forms(tmp_path):
    """One flat panel with an offset (D22-like) in every definition form."""
    size, pixels, offset, res = PANEL['size'], PANEL['pixels'], PANEL['direct_beam_centre_offset'], PANEL['resolution']
    x_centres = [-size[0] / 2 + (i + 0.5) * size[0] / pixels[0] for i in range(pixels[0])]
    y_centres = [-size[1] / 2 + (j + 0.5) * size[1] / pixels[1] for j in range(pixels[1])]
    forms = {'single panel': dict(PANEL)}
    forms['JSON file'] = resolve_instrument_parameters(_instrument_json(tmp_path / 'p.json', dict(PANEL)))['detector']
    forms['one bank'] = {'resolution': res, 'direct_beam_centre_offset': offset,
                         'banks': {'panel': {'size': size, 'pixels': pixels}}}
    forms['pixel centres'] = {'resolution': res, 'direct_beam_centre_offset': offset, 'banks': {'panel': {
        'x_pixel_centres': x_centres, 'y_pixel_centres': y_centres, 'pixel_size': [size[0] / pixels[0], size[1] / pixels[1]]}}}
    forms['vectors'] = {'resolution': res, 'banks': {'panel': {
        'origin': [offset[0], offset[1], 10.0], 'x_axis': [1, 0, 0], 'y_axis': [0, 1, 0], 'size': size, 'pixels': pixels}}}
    write_nexus_geometry(tmp_path / 'p.nxs', {'panel': (np.array(x_centres) + offset[0], np.array(y_centres) + offset[1],
                                                         10.0, 0)})
    forms['NeXus file (JSON)'] = resolve_instrument_parameters(_instrument_json(tmp_path / 'p_nx.json', {
        'nexus_geometry': 'p.nxs', 'resolution': res}))['detector']
    return forms


@pytest.mark.parametrize('case', ['panel', 'd3'])
def test_every_definition_form_gives_the_same_detector(tmp_path, case):
    """The same detector written in every form (single panel, banks with centre/modules, pixel centres, vectors, a
    JSON instrument file, a NeXus geometry file referenced by a JSON file): the same pixels (positions, corners, order,
    facility numbers, resolution), the same sample-frame extent and, with gravity and the resolution, the same pixel
    for every neutron (same random numbers).
    TODO: add a real ESS NeXus geometry file (SKADI) to this test when it is available; the NeXus form is tested
    here with a synthetic file only."""
    distance = 10.0 if case == 'panel' else 11.5
    forms = _panel_forms(tmp_path) if case == 'panel' else _d3_forms(tmp_path)
    detectors = {name: detector(params, distance=distance) for name, params in forms.items()}
    reference_name, reference = next(iter(detectors.items()))
    positions = reference.get_pixel_positions(distance)
    if case == 'panel':
        region = (-0.55, 0.6, -0.56, 0.53)
    else:
        assert positions[0, 0] < 0 < positions[-1, 0]   # module31 at -x
        region = (-0.62, 0.58, -0.52, 0.53)
    n = 20000
    points = np.column_stack([RNG.uniform(*region[:2], n), RNG.uniform(*region[2:], n), np.full(n, distance)])
    ref_pixel, ref_valid, ref_t = hits(reference, points)
    assert 0.5 < ref_valid.mean() < 1.0   # some neutrons miss (outside, in the gaps)
    for name, det in detectors.items():
        if name == reference_name:
            continue
        assert det.n_pixels == reference.n_pixels, name
        assert [b.n_pixels for b in det.banks] == [b.n_pixels for b in reference.banks], name
        np.testing.assert_allclose(det.get_pixel_positions(distance), positions, rtol=0, atol=1e-12, err_msg=name)
        for bank, ref_bank in zip(det.banks, reference.banks):
            ix, iy = np.arange(bank.x.n)[::7], np.arange(bank.y.n)[::7]
            np.testing.assert_allclose(bank.pixel_corners(*np.meshgrid(ix, iy, indexing='ij')),
                                       ref_bank.pixel_corners(*np.meshgrid(ix, iy, indexing='ij')), atol=1e-12, err_msg=name)
            assert tuple(bank.resolution) == tuple(ref_bank.resolution), name
        if case == 'd3':
            np.testing.assert_array_equal(det.facility_numbers(), reference.facility_numbers(), err_msg=name)
        np.testing.assert_allclose(det.get_detector_angle_maximum(distance), reference.get_detector_angle_maximum(distance),
                                   rtol=0, atol=1e-12, err_msg=name)
        pixel, valid, t = hits(det, points)
        np.testing.assert_array_equal(valid, ref_valid, err_msg=name)
        np.testing.assert_array_equal(pixel[valid], ref_pixel[ref_valid], err_msg=name)
        np.testing.assert_allclose(t[valid], ref_t[ref_valid], rtol=1e-12, err_msg=name)


def test_instrument_argument_and_overrides(tmp_path):
    import argparse
    from mcstas_gisans.instrument_defaults import instrument_argument
    assert instrument_argument('D22') == 'd22'
    with pytest.raises(argparse.ArgumentTypeError, match='not found'):
        instrument_argument(str(tmp_path / 'missing.json'))
    with pytest.raises(argparse.ArgumentTypeError, match='unknown instrument'):
        instrument_argument('nosuch')
    args = argparse.Namespace(instrument_detector_pixels=[10, 10])
    with pytest.raises(ValueError, match='has banks'):
        resolve_instrument_parameters('csns_vsans', args)
    args = argparse.Namespace(instrument_detector_resolution=[0.001, 0.003])
    params = resolve_instrument_parameters('csns_vsans', args)
    det = Instrument(params, 0.3, None, 2).detector
    assert all(b.resolution == (0.001, 0.003) for b in det.banks)
    (tmp_path / 'bad.json').write_text('{"sample_detector_distance": 4}')
    with pytest.raises(ValueError, match='missing'):
        resolve_instrument_parameters(str(tmp_path / 'bad.json'))


def test_mg_run_with_an_instrument_file_of_banks(tmp_path):
    """mg_run -i NAME.json with two banks (TOF): events in both banks, the stored pixel positions are those of the
    definition, and mg_plot can read the file."""
    path = _instrument_json(tmp_path / 'two.json', {
        'resolution': [0.0, 0.0], 'pixels': [40, 40], 'size': [0.4, 0.4],
        'banks': {'left': {'centre': [0.21, 0.0]}, 'right': {'centre': [-0.21, 0.0], 'rotation': -10.0}}})
    res = subprocess.run([sys.executable, '-m', 'mcstas_gisans.run', 'tests/data/d22_1e8/test_events.mcpl.gz', '-i', path,
                          '--outgoing_directions', '30', '--no_parallel', '--no_mcpl_filtering', '--no_t0_correction',
                          '--alpha', '0.5', '--sample_orientation', '0', '--savename', str(tmp_path / 'out')],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    from mcstas_gisans.event_nexus import load_tof_events
    events = load_tof_events(str(tmp_path / 'out.nxs'))['data']
    params = resolve_instrument_parameters(path)
    det = Instrument(params, 0.5, None, 0).detector
    np.testing.assert_allclose(events.coords['position'].values, det.get_pixel_positions(4.0), atol=1e-12)
    counts = events.bins.sum().values   # intensity per pixel
    assert counts[:1600].sum() > 0 and counts[1600:].sum() > 0   # both banks (the reflection goes right: -x)
    assert counts[1600:].sum() > counts[:1600].sum()


def test_mg_run_csns_vsans_two_banks(tmp_path):
    res = subprocess.run([sys.executable, '-m', 'mcstas_gisans.run', 'tests/data/d22_1e8/test_events.mcpl.gz', '-i',
                          'csns_vsans', '--outgoing_directions', '20', '--no_parallel', '--no_mcpl_filtering',
                          '--no_t0_correction', '--alpha', '0.5', '--sample_orientation', '2',
                          '--savename', str(tmp_path / 'vsans')], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    from mcstas_gisans.event_nexus import load_tof_events
    events = load_tof_events(str(tmp_path / 'vsans.nxs'))['data']
    assert events.sizes['detector_number'] == 32000
    counts = events.bins.sum().values   # intensity per pixel
    assert counts[16000:].sum() > counts[:16000].sum() > 0   # the reflection goes left (+x): module32
