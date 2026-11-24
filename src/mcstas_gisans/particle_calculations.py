"""
Neutronic constants and conversion tools
"""

import numpy as np

NEUTRON_PDG_CODE = 2112
PHOTON_PDG_CODE = 22

VS2E = 5.22703725e-6 # Conversion factor from McStas (v[m/s])**2 to E[meV])
V2L = 3956.034012 # Conversion factor velocity->wavelength [m/s·Angstrom] (Planck constant / neutron mass)

VPHOTON = 299792458 # speed of light
MEV2AA = 0.0123984198433 #[AA*MeV] (6.62607015e-34[J*s] * 299792458[m/s] / 1.602176634e-19[J/eV] / 1e6[MeV/eV] * 1e10[AA/m])

def calculate_neutron_wavelength(tof, dist):
    return V2L * tof / dist # Angstrom

def calculate_wavenumber(wavelength):
    return 2*np.pi / (wavelength*0.1) # wavelength Angstrom to nm conversion

def calculate_neutron_velocity(wavelength):
    return V2L / wavelength    

def get_neutron_velocity_vector(ux, uy, uz, ekin):
    """Convert normalised direction vector and kinetic energy to velocity"""
    norm = np.sqrt(ekin * 1e9 / VS2E)
    return [ux * norm, uy * norm, uz * norm]

def neutron_velocity_to_wavelength(velocity_vector):
    """Convert neutron velocity vector to wavelength"""
    return V2L / np.linalg.norm(velocity_vector)

def photon_direction_to_velocity(ux, uy, uz):
    """Get photon velocity vector from direction vector"""
    return [ux*VPHOTON, uy*VPHOTON, uz*VPHOTON]

def photon_energy_to_wavelength(ekin):
    """Convert photon energy to wavelength"""
    return MEV2AA / ekin

def convert_neutron_properties(particle, intensity_factor, use_polarization):
    """Convert neutron properties from MCPL units
    weight: scale by intensity_factor
    position: cm -> m
    direction vector -> velocity vector
    ekin: convert to wavelength
    time: ms -> s
    """
    velocity_vector = get_neutron_velocity_vector(particle.ux, particle.uy, particle.uz, particle.ekin)

    result = (particle.weight * intensity_factor,
              particle.x/100, particle.y/100, particle.z/100, #convert cm->m
              *velocity_vector,
              neutron_velocity_to_wavelength(velocity_vector),
              particle.time*1e-3 #convert ms->s
              )
    if use_polarization:
        result = result + (particle.polx, particle.poly, particle.polz)
    return result

def convert_photon_properties(particle, intensity_factor, use_polarization):
    """Convert photon properties from MCPL units
    weight: scale by intensity_factor
    position: cm -> m
    direction vector -> velocity vector
    ekin: convert to wavelength
    time: ms -> s
    """
    result = (particle.weight * intensity_factor,
              particle.x/100, particle.y/100, particle.z/100, #convert cm->m
              *photon_direction_to_velocity(particle.ux, particle.uy, particle.uz),
              photon_energy_to_wavelength(particle.ekin),
              particle.time*1e-3 #convert ms->s
              )
    if use_polarization:
        result = result + (particle.polx, particle.poly, particle.polz)
    return result

def _float64(values):
    return np.asarray(values, dtype=np.float64)


def _block_columns(block, intensity_factor, velocity, wavelength, use_polarization):
    """Columns (p, x, y, z, vx, vy, vz, wavelength, t[, polx, poly, polz]) of an MCPL particle block, in the units of
    convert_neutron_properties / convert_photon_properties."""
    columns = [_float64(block.weight) * intensity_factor,
               _float64(block.x) / 100, _float64(block.y) / 100, _float64(block.z) / 100,  # cm -> m
               *velocity, wavelength, _float64(block.time) * 1e-3]  # ms -> s
    if use_polarization:
        columns += [_float64(block.polx), _float64(block.poly), _float64(block.polz)]
    return np.column_stack(columns)


def convert_neutron_block(block, intensity_factor, use_polarization):
    """
    convert_neutron_properties for a whole MCPL particle block (mcpl.MCPLFile.particle_blocks) at once: the same
    values (the wavelength from the same 3-vector dot product as numpy.linalg.norm of one particle), array of shape
    (particles, columns).
    """
    norm = np.sqrt(_float64(block.ekin) * 1e9 / VS2E)
    velocity = [_float64(block.ux) * norm, _float64(block.uy) * norm, _float64(block.uz) * norm]
    v = np.stack(velocity, axis=1)
    speed = np.sqrt((v[:, None, :] @ v[:, :, None])[:, 0, 0])
    return _block_columns(block, intensity_factor, velocity, V2L / speed, use_polarization)


def convert_photon_block(block, intensity_factor, use_polarization):
    """convert_photon_properties for a whole MCPL particle block (see convert_neutron_block)."""
    velocity = [_float64(block.ux) * VPHOTON, _float64(block.uy) * VPHOTON, _float64(block.uz) * VPHOTON]
    return _block_columns(block, intensity_factor, velocity, MEV2AA / _float64(block.ekin), use_polarization)


def get_block_converter(particle_pdg_code):
    """The block converter (convert_neutron_block or convert_photon_block) and the particle type of a PDG code."""
    _, particle_type = get_particle_converter(particle_pdg_code)
    return (convert_neutron_block if particle_type == 'neutron' else convert_photon_block), particle_type


def get_particle_converter(particle_pdg_code):
    """
    Decide if particle is neutron or photon and return the correct particle
    property converter and particle type
    """
    if particle_pdg_code == NEUTRON_PDG_CODE:
        particle_type = 'neutron'
        convert_particle_properties = convert_neutron_properties
    elif particle_pdg_code == PHOTON_PDG_CODE:
        particle_type = 'photon'
        convert_particle_properties = convert_photon_properties
    else:
        import sys
        sys.exit(f"Unexpected particle type. PDG code: {particle_pdg_code}")
    return convert_particle_properties, particle_type
