"""
get_particles reads MCPL files block by block (numpy arrays). The result must be the same as converting the particles one
by one with convert_neutron_properties (the reader before review finding A-09), including the weight and TOF filters
and the polarisation columns.
"""
import mcpl
import numpy as np
import pytest

from mcstas_gisans.input_output import get_particles
from mcstas_gisans.particle_calculations import convert_neutron_properties

MCPL_FILE = "tests/data/d22_1e8/test_events.mcpl.gz"
NO_LIMITS = [float('-inf'), float('inf')]


def per_particle_reference(intensity_factor, tof_limits, weight_limit, use_polarization):
    with mcpl.MCPLFile(MCPL_FILE) as f:
        return np.array([convert_neutron_properties(p, intensity_factor, use_polarization=use_polarization)
                         for p in f.particles
                         if p.weight > weight_limit and tof_limits[0] < p.time < tof_limits[1]])


def assert_same_particles(particles, reference):
    assert particles.shape == reference.shape
    wavelength = 7
    other = [k for k in range(reference.shape[1]) if k != wavelength]
    np.testing.assert_array_equal(particles[:, other], reference[:, other])
    # the reference wavelength uses numpy.linalg.norm (a BLAS dot product), the block reader an element-wise sum:
    # they may differ in the last bits
    np.testing.assert_allclose(particles[:, wavelength], reference[:, wavelength], rtol=4e-16, atol=0)


def test_block_reading_does_not_depend_on_blas():
    """The wavelengths are computed element-wise, so that every numpy/BLAS build reads the same particles bit for bit."""
    from mcstas_gisans.particle_calculations import V2L
    particles, _, _ = get_particles(MCPL_FILE, 1.0, NO_LIMITS, 0.0, use_polarization=False)
    vx, vy, vz = particles[:, 4], particles[:, 5], particles[:, 6]
    np.testing.assert_array_equal(particles[:, 7], V2L / np.sqrt(vx * vx + vy * vy + vz * vz))


@pytest.mark.parametrize("use_polarization", [False, True])
def test_block_reading_equals_the_per_particle_conversion(use_polarization):
    particles, particle_type, metadata = get_particles(MCPL_FILE, 0.37, NO_LIMITS, 0.0, use_polarization=use_polarization)
    assert particle_type == 'neutron'
    assert metadata['nparticles'] > 0
    assert particles.shape[1] == (12 if use_polarization else 9)
    assert_same_particles(particles, per_particle_reference(0.37, NO_LIMITS, 0.0, use_polarization))


def test_weight_and_tof_filters_equal_the_per_particle_filters():
    with mcpl.MCPLFile(MCPL_FILE) as f:
        times = np.concatenate([np.asarray(b.time) for b in f.particle_blocks])
    with mcpl.MCPLFile(MCPL_FILE) as f:
        weights = np.concatenate([np.asarray(b.weight) for b in f.particle_blocks])
    tof_limits = list(np.quantile(times, [0.2, 0.7]))  # [ms], cuts away about half of the particles
    weight_limit = float(np.quantile(weights, 0.3))
    particles, _, _ = get_particles(MCPL_FILE, 1.0, tof_limits, weight_limit, use_polarization=False)
    reference = per_particle_reference(1.0, tof_limits, weight_limit, False)
    assert 0 < len(reference) < len(times)
    assert_same_particles(particles, reference)
