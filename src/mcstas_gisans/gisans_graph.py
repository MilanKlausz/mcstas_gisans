"""
GISANS coordinates of detected neutrons as a scipp coordinate-transformation graph (review A-02/B-04).

This module is THE definition of the reduction geometry: every conversion of a detection point (+ wavelength or time
of flight) to GISANS angles and Q goes through the node functions below, for pixel images and events, measured and
simulated data (Instrument.calculate_q_from_nexus_positions, calculate_exit_angles_from_nexus_positions,
compute_q_scipp, get_q_pixel_limits; tof_slices; masking). It follows the conventions of scippneutron, whose
beamline graph (incident_beam, scattered_beam, L1, L2, Ltotal) and time-of-flight -> wavelength conversion it
reuses, and adds the GISANS nodes:

- ``launch_direction``: the unit direction in which the detected neutron left the sample: the detection point raised
  against gravity by the drop over the straight flight path L2, as in Mantid's GravitySANSHelper and scippneutron's
  ``scattering_angles_with_gravity`` (gravity acts on the scattered path only; the incident direction is the straight
  beam axis at the sample, so the unscattered beam maps to Q = 0 at every wavelength);
- ``sample_ex, sample_ey, sample_ez, alpha_i``: the sample frame from the surface normal ``sample_normal`` and the
  incident beam: x along the beam projected on the surface, z the normal, y = z cross x;
- ``alpha_f``, ``phi_f``: exit angles of the launch direction above the surface and in the surface plane;
- ``Qx``, ``Qy``, ``Qz``: Q = k (launch direction - incident direction) in the sample frame, k = 2 pi / wavelength.

Input coordinates (lab frame = NeXus/McStas: x horizontal to the left looking along the beam, y up, z along the
beam): ``position`` (detection points, any shape), ``sample_position``, ``source_position`` (only for L1 and the TOF
conversion), ``incident_beam`` (optional: the incident beam vector, by default source -> sample; give it for an
inclined beam, its length is L1), ``sample_normal`` (unit vector), ``gravity`` (vector; absent or zero: no gravity),
and ``wavelength`` (monochromatic) or ``tof`` (event or dense coordinate).

Physical constants: scipp's CODATA values (as scippneutron), for every reduction quantity.
"""
from typing import Dict, Iterable, Optional

import scipp as sc
import scipp.constants as const
from scippneutron.conversion import graph as _scn_graph

STANDARD_GRAVITY = 9.80665  # [m/s^2]
#: The gravity vector of the lab frame (y up).
GRAVITY = sc.vector(value=[0.0, -STANDARD_GRAVITY, 0.0], unit='m/s^2')
#: h / m_n [m Angstrom / s] (CODATA, scipp.constants): wavelength [Angstrom] = H_OVER_MN * t / L.
H_OVER_MN = float((const.h / const.m_n).to(unit='m*angstrom/s').value)


def _unit(v: sc.Variable) -> sc.Variable:
    return v / sc.norm(v)


def gravity_drop(path_length: sc.Variable, wavelength: sc.Variable, gravity: sc.Variable) -> sc.Variable:
    """The drop [unit of path_length] of a neutron of the given wavelength over the straight path path_length:
    g t^2 / 2 (g the magnitude of the gravity vector) with t = path_length / v = path_length m_n wavelength / h."""
    t = sc.to_unit(path_length, 'm', copy=False) * sc.to_unit(wavelength, 'angstrom', copy=False) / sc.scalar(H_OVER_MN, unit='m*angstrom/s')
    return sc.to_unit(0.5 * sc.norm(gravity) * t**2, path_length.unit)


def launch_direction(scattered_beam: sc.Variable, wavelength: sc.Variable, gravity: sc.Variable) -> sc.Variable:
    """Unit direction in which the detected neutron left the sample (gravity-corrected, see the module docstring)."""
    if sc.norm(gravity).value == 0.0:
        return _unit(scattered_beam)
    drop = gravity_drop(sc.norm(scattered_beam), wavelength, gravity)
    return _unit(scattered_beam - _unit(gravity) * drop)


def sample_frame(incident_beam: sc.Variable, sample_normal: sc.Variable) -> Dict[str, sc.Variable]:
    """Unit vectors of the sample frame in the lab frame (x: incident beam projected on the surface, z: normal,
    y = z cross x) and the incident angle alpha_i above the surface."""
    ki = _unit(incident_beam)
    n = _unit(sample_normal)
    ex = _unit(ki - sc.dot(ki, n) * n)
    return {'sample_ex': ex, 'sample_ey': sc.cross(n, ex), 'sample_ez': n, 'alpha_i': sc.asin(-sc.dot(ki, n))}


def exit_angle(launch_direction: sc.Variable, sample_ez: sc.Variable) -> sc.Variable:
    """alpha_f: angle of the launch direction above the sample surface."""
    return sc.asin(sc.dot(launch_direction, sample_ez))


def in_plane_angle(launch_direction: sc.Variable, sample_ex: sc.Variable, sample_ey: sc.Variable) -> sc.Variable:
    """phi_f: angle of the launch direction in the surface plane, from the incident direction."""
    return sc.atan2(y=sc.dot(launch_direction, sample_ey), x=sc.dot(launch_direction, sample_ex))


def _q_along(launch_direction: sc.Variable, incident_beam: sc.Variable, wavelength: sc.Variable,
             axis: sc.Variable) -> sc.Variable:
    """k (launch direction - incident direction) . axis, k = 2 pi / wavelength."""
    return ((2.0 * const.pi) / wavelength) * sc.dot(launch_direction - _unit(incident_beam), axis)


# one node per component (transform_coords reads the argument names), so that only the requested ones are computed
def q_x(launch_direction, incident_beam, wavelength, sample_ex):
    """Qx: along the incident beam projected on the surface."""
    return _q_along(launch_direction, incident_beam, wavelength, sample_ex)


def q_y(launch_direction, incident_beam, wavelength, sample_ey):
    """Qy: in the surface plane, perpendicular to the beam."""
    return _q_along(launch_direction, incident_beam, wavelength, sample_ey)


def q_z(launch_direction, incident_beam, wavelength, sample_ez):
    """Qz: along the surface normal."""
    return _q_along(launch_direction, incident_beam, wavelength, sample_ez)


def gisans_graph(tof: bool) -> Dict:
    """The coordinate-transformation graph: scippneutron's beamline graph (scattering), with tof -> wavelength for
    time-of-flight data, plus the GISANS nodes."""
    graph = dict(_scn_graph.beamline.beamline(scatter=True))
    if tof:
        graph['wavelength'] = _scn_graph.tof.elastic('tof')['wavelength']
    graph['launch_direction'] = launch_direction
    graph[('sample_ex', 'sample_ey', 'sample_ez', 'alpha_i')] = sample_frame
    graph['alpha_f'] = exit_angle
    graph['phi_f'] = in_plane_angle
    graph['Qx'], graph['Qy'], graph['Qz'] = q_x, q_y, q_z
    return graph


def _has_coord(da, name: str) -> bool:
    return name in da.coords or (da.bins is not None and name in da.bins.coords)


def to_gisans(da, targets: Iterable[str] = ('Qy', 'Qz'), gravity: Optional[sc.Variable] = None):
    """
    The GISANS coordinates ``targets`` (any of wavelength, alpha_i, alpha_f, phi_f, Qx, Qy, Qz, L1, L2, ...) of a
    DataArray (dense or binned events) with the input coordinates of the module docstring. ``gravity``: used if the
    DataArray has no gravity coordinate (default GRAVITY). Intermediate coordinates are dropped; the inputs and
    ``wavelength`` (if computed) are kept.
    """
    targets = list(targets)
    if 'gravity' not in da.coords:
        da = da.assign_coords(gravity=GRAVITY if gravity is None else gravity)
    tof = not _has_coord(da, 'wavelength')
    if tof and 'wavelength' not in targets:
        targets.append('wavelength')
    out = da.transform_coords(targets, graph=gisans_graph(tof), keep_intermediate=False, keep_inputs=True,
                              quiet=True)
    # dense coordinates in the dimension order of the data (the order of a computed coordinate follows the operands)
    for name in targets:
        if name in out.coords and set(out.coords[name].dims) <= set(out.dims):
            order = [d for d in out.dims if d in out.coords[name].dims]
            if list(out.coords[name].dims) != order:
                out.coords[name] = out.coords[name].transpose(order).copy()
    return out
