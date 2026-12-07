"""
The GISANS coordinate graph (gisans_graph, review A-02/B-04): the single definition of the reduction geometry behind
Instrument.calculate_q_from_nexus_positions, calculate_exit_angles_from_nexus_positions, compute_q_scipp and
get_q_pixel_limits. Checks of invariants that do not depend on the implementation, agreement of the numpy and scipp
entry points, and pinned values (the numbers of the implementation before the graph agree with these to < 1e-10
relative; the difference is the CODATA h/m_n of scipp in the gravity drop instead of the package's V2L).
"""
import numpy as np
import pytest
import scipp as sc

from mcstas_gisans import gisans_graph
from mcstas_gisans.instrument import Instrument
from mcstas_gisans.instrument_defaults import resolve_instrument_parameters

SETUPS = [('d22', 1, -0.44), ('sans2d', 1, None), ('csns_vsans', 2, None), ('skadi', 0, 0.2)]


def instrument(name, orientation, beam_angle, alpha=0.4, no_gravity=False):
    params = resolve_instrument_parameters(name)
    if beam_angle is not None:
        params['beam_angle'] = beam_angle
    return Instrument(params, alpha, 6.0, orientation, no_gravity=no_gravity)


@pytest.mark.parametrize("name, orientation, beam_angle", SETUPS)
def test_unscattered_beam_is_at_q_zero(name, orientation, beam_angle):
    """The direct beam (beam axis + gravity drop) maps to Q = 0 at every wavelength, up to the second-order effect of
    the drop on the path length (< 1e-7 1/nm)."""
    inst = instrument(name, orientation, beam_angle)
    for wavelength in (2.0, 6.0, 12.0):
        q = inst.calculate_q_from_nexus_positions(inst.direct_beam_landing_point_nexus(wavelength), wavelength)
        assert np.max(np.abs(q)) < 1e-7


@pytest.mark.parametrize("name, orientation, beam_angle", SETUPS)
def test_specular_direction(name, orientation, beam_angle):
    """Without gravity, a detection point in the mirror direction of the incident beam has alpha_f = alpha_i = alpha,
    Qx = Qy = 0 and Qz = 2 k sin(alpha)."""
    alpha = 0.4
    inst = instrument(name, orientation, beam_angle, alpha=alpha, no_gravity=True)
    n, ki = inst.sample_normal_lab, inst.incident_direction_lab
    mirror = ki - 2 * np.dot(ki, n) * n
    point = mirror * 10.0
    q = inst.calculate_q_from_nexus_positions(point, 6.0)
    k = 2 * np.pi / 0.6
    np.testing.assert_allclose(q, [0.0, 0.0, 2 * k * np.sin(np.deg2rad(alpha))], atol=1e-12)
    np.testing.assert_allclose(inst.calculate_exit_angles_from_nexus_positions(point, 6.0), alpha, rtol=1e-12)
    frame = gisans_graph.sample_frame(sc.vector(ki), sc.vector(n))
    assert frame['alpha_i'].to(unit='deg').value == pytest.approx(alpha, rel=1e-12)


@pytest.mark.parametrize("name, orientation, beam_angle", SETUPS)
def test_numpy_and_scipp_entry_points_agree(name, orientation, beam_angle):
    """calculate_q_from_nexus_positions (numpy) and compute_q_scipp (dense pixel x wavelength and time of flight) are
    the same graph."""
    inst = instrument(name, orientation, beam_angle)
    pos = inst.detector.get_pixel_positions(inst.sample_detector_distance)[::97]
    lam = np.array([2.0, 6.0, 12.0])
    ref = inst.calculate_q_from_nexus_positions(pos[:, None, :], lam[None, :]) / 10.0  # 1/angstrom
    da = sc.DataArray(sc.ones(dims=['pixel', 'wavelength'], shape=[len(pos), 3]),
                      coords={'position': sc.vectors(dims=['pixel'], values=pos, unit='m'),
                              'wavelength': sc.array(dims=['wavelength'], values=lam, unit='angstrom')})
    if inst.is_tof_instrument:
        out = inst.compute_q_scipp(da)
        q = np.stack([out.coords[k].values for k in ('Qx', 'Qy', 'Qz')], axis=-1)
        np.testing.assert_allclose(q, ref, rtol=0, atol=1e-14 * np.max(np.abs(ref)))
        # the same with the time of flight that gives these wavelengths over L1 + L2 of every pixel
        path = inst.nominal_source_sample_distance + np.linalg.norm(pos, axis=1)
        tof = da.copy().drop_coords('wavelength').rename_dims(wavelength='tof')
        tof.coords['tof'] = sc.array(dims=['pixel', 'tof'], values=path[:, None] * lam[None, :] / gisans_graph.H_OVER_MN, unit='s')
        out = inst.compute_q_scipp(tof)
        np.testing.assert_allclose(out.coords['wavelength'].values, np.broadcast_to(lam, (len(pos), 3)), rtol=1e-14)
        q = np.stack([out.coords[k].values for k in ('Qx', 'Qy', 'Qz')], axis=-1)
        np.testing.assert_allclose(q, ref, rtol=0, atol=1e-13 * np.max(np.abs(ref)))
    else:
        out = inst.compute_q_scipp(da.drop_coords('wavelength').copy()[('wavelength', 1)])
        q = np.stack([out.coords[k].values for k in ('Qx', 'Qy', 'Qz')], axis=-1)
        np.testing.assert_allclose(q, ref[:, 1], rtol=0, atol=1e-14 * np.max(np.abs(ref)))


def test_exit_angle_is_that_of_qz():
    """alpha_f of the graph and Qz = k (sin alpha_f + sin alpha) of the same point agree."""
    inst = instrument('sans2d', 1, None, alpha=0.321)
    pos = inst.detector.get_pixel_positions(inst.sample_detector_distance)[::31]
    for wavelength in (2.0, 9.0):
        q_z = inst.calculate_q_from_nexus_positions(pos, wavelength)[:, 2]
        alpha_f = inst.calculate_exit_angles_from_nexus_positions(pos, wavelength)
        k = 2 * np.pi / (wavelength / 10.0)
        np.testing.assert_allclose(q_z, k * (np.sin(np.deg2rad(alpha_f)) + np.sin(np.deg2rad(0.321))), rtol=0, atol=1e-13)


def test_tof_to_wavelength_uses_the_constant_of_scippneutron():
    """mg_fit's TOF slices (tof_slices.tof_to_wavelength) and the graph (scippneutron) use the same h / m_n."""
    from mcstas_gisans.tof_slices import tof_to_wavelength
    da = sc.DataArray(sc.ones(dims=['event'], shape=[1]),
                      coords={'tof': sc.array(dims=['event'], values=[0.05], unit='s'),
                              'position': sc.vectors(dims=['event'], values=[[0.0, 0.0, 12.0]], unit='m'),
                              'sample_position': sc.vector([0.0, 0.0, 0.0], unit='m'),
                              'source_position': sc.vector([0.0, 0.0, -19.281], unit='m'),
                              'sample_normal': sc.vector([0.0, 1.0, 0.0])})
    out = gisans_graph.to_gisans(da, ['Qz'])
    assert out.coords['wavelength'].to(unit='angstrom').values[0] == pytest.approx(tof_to_wavelength(0.05, 31.281), rel=1e-15)


PINNED = {  # name: (Q [1/nm] of pixels 0, N/3, N-1 at 2.5, 6.0, 11.0 angstrom; alpha_f [deg]) with alpha 0.4
    'd22': ([[-0.01985577, -0.72481705, -0.53381405], [-0.00082814, -0.1023299, 0.1836367],
             [-0.00486342, 0.16472776, 0.21305169]], [-1.61716157, 0.604754, 1.73734776]),
    'sans2d': ([[-0.04338539, -1.09065019, -0.83455157], [-0.00187336, -0.15329515, 0.2182846],
                [-0.00983688, 0.24602612, 0.27082709]], [-2.30316642, 0.79433881, 2.31724655]),
    'csns_vsans': ([[-0.06314421, 1.08107188, -1.25001674], [-0.00427209, -0.1542979, -0.19333375],   # two D3 banks
                    [-0.00959932, -0.25034608, 0.260069]], [-3.25143806, -1.45794951, 2.20925008]),
    'skadi': ([[-3.47132259e-02, -1.06563433e+00, 9.74731996e-01], [-8.93459611e-04, 1.49740238e-01, 1.13529120e-01],
               [-1.30610599e-02, 2.44922260e-01, -2.61184961e-01]], [1.82243302, 0.22116066, -3.02129009]),
}


@pytest.mark.parametrize("name, orientation, beam_angle", SETUPS)
def test_pinned_values(name, orientation, beam_angle):
    inst = instrument(name, orientation, beam_angle)
    pos = inst.detector.get_pixel_positions(inst.sample_detector_distance)
    sel = [0, len(pos) // 3, len(pos) - 1]
    lam = np.array([2.5, 6.0, 11.0])
    q_ref, alpha_ref = PINNED[name]
    np.testing.assert_allclose(inst.calculate_q_from_nexus_positions(pos[sel], lam), q_ref, rtol=0, atol=1e-8)
    np.testing.assert_allclose(inst.calculate_exit_angles_from_nexus_positions(pos[sel], lam), alpha_ref, rtol=0, atol=1e-8)
