"""
Detection efficiency of detectors made of He-3 tubes, per pixel and wavelength (optional, mg_run --detector_efficiency).

The model follows the tube-array geometry of Karge, Gilles and Busch, J. Appl. Cryst. 50 (2017) 1382: a neutron
flying from the sample to a pixel (a voxel of a tube between two planes across the tube axis) is detected if it is
absorbed by the He-3 gas inside that voxel; gas it crosses before (in the same tube before the voxel, in neighbouring
tubes) absorbs it first. Here every ray is traced exactly through the cylinders (infinite tubes, axis along the
bank's tube axis), and the pixel efficiency is the absorbed fraction averaged over the rays:

- across the tube: the rays are spread uniformly in angle over the tube's own cross-section (the efficiency is
  relative to the neutrons hitting the tube; the dead strip between tubes is a constant geometric factor
  2 r / pitch, not included: a constant scale is absorbed by the intensity normalisation);
- along the tube: the rays are spread uniformly in angle over the voxel's whole acceptance (front to back of the
  tube) and normalised by the angular height of the pixel at the tube axis: neutrons aimed at the pixel that are
  absorbed in a neighbouring voxel (oblique rays) are counted there, so the efficiencies of all pixels add up to
  the absorbed fraction of the tube.

The macroscopic absorption cross section of the gas is n sigma(lambda), n = p / (k_B T) (ideal gas), sigma =
5333 barn x lambda / 1.798 AA (Sears, Neutron News 3 (1992) 26; 1/v absorber): 0.0733 / (cm bar AA) at 293.15 K.
A wall/window transmission (wavelength independent) can be given as one total factor.

The efficiency is tabulated per pixel on a geometric wavelength grid and interpolated linearly in wavelength.
"""
from typing import Any, Dict, Optional

import numpy as np
import numpy.typing as npt

K_BOLTZMANN = 1.380649e-23        # J/K
SIGMA_ABSORPTION_HE3 = 5333e-28   # m^2 at the reference wavelength (Sears 1992)
REFERENCE_WAVELENGTH = 1.798      # AA (2200 m/s)
BAR = 1e5                         # Pa

REQUIRED_KEYS = ('pressure_bar', 'tube_radius', 'tube_axis')


def absorption_per_wavelength(pressure_bar: float, temperature: float = 293.15) -> float:
    """The macroscopic absorption cross section of He-3 gas per wavelength [1/(m AA)]."""
    density = pressure_bar * BAR / (K_BOLTZMANN * temperature)
    return density * SIGMA_ABSORPTION_HE3 / REFERENCE_WAVELENGTH


def _chord_z_range(slope, centre_across, depth, radius):
    """The z interval [z_lo, z_hi] (NaN if missed) of the line across = slope * z (through the sample) inside the
    circle of the tube cross-section with the centre (centre_across, depth) and the given radius."""
    norm = 1.0 + slope ** 2
    z_mid = (slope * centre_across + depth) / norm
    distance2 = (slope * depth - centre_across) ** 2 / norm
    half_chord = np.sqrt(np.where(distance2 < radius ** 2, radius ** 2 - distance2, np.nan))
    half_z = half_chord / np.sqrt(norm)
    return z_mid - half_z, z_mid + half_z


def _overlap(lo1, hi1, lo2, hi2):
    """Length of the intersection of the intervals (0 where empty or NaN)."""
    length = np.minimum(hi1, hi2) - np.maximum(lo1, lo2)
    return np.where(np.isfinite(length) & (length > 0), length, 0.0)


def ray_paths(across, along, depth, pixel_length, radius, pitch, n_across=16, n_along=8, neighbours=2):
    """
    Gas path lengths of the sample rays aimed at the pixels, per pixel (arrays of shape (n,)) and ray.

    Parameters: the pixel centre (across, along) relative to the foot point of the sample on the tube plane and the
    depth of the tube axes behind the sample [m]; pixel_length along the tube, tube inner radius and pitch [m].
    Returns (path_in, path_before, weights): the path inside the pixel's voxel and the gas path before it (same tube
    before the voxel plus the neighbouring tubes up to `neighbours` on each side), shape (n, 3 n_across n_along) [m],
    and the weights of the rays (their angular share over the angular height of the pixel; per pixel they add up to
    the acceptance of the traced rays along the tube over that height, slightly above 1).
    """
    across, along, depth = (np.asarray(v, dtype=np.float64)[:, None] for v in (across, along, depth))
    pixel_length = np.broadcast_to(np.asarray(pixel_length, dtype=np.float64), across.shape[:1])[:, None]
    # across the tube: uniform in angle over the tube's own cross-section (between the tangent lines), sampled with
    # the substitution phi = centre + half_width sin(u), u in (-pi/2, pi/2) with the weight cos(u): the chord
    # 2 sqrt(r^2 - b^2) becomes smooth in u, and Gauss-Legendre nodes in u give the average with a few rays
    phi_centre = np.arctan2(across, depth)
    half_width = np.arcsin(radius / np.hypot(across, depth))
    nodes, node_weights = np.polynomial.legendre.leggauss(n_across)
    u = nodes * np.pi / 2
    weight_across = node_weights * np.cos(u) / np.sum(node_weights * np.cos(u))  # (P,)
    phi = phi_centre + np.sin(u)[None, :] * half_width                          # (n, P)
    slope_x = np.tan(phi)[:, :, None]                                          # (n, P, 1)
    # along the tube: uniform in angle over the voxel's acceptance between the front and back of the tube, in three
    # parts sampled separately: the thin edge zones where rays cross the voxel only partly, and the middle
    y0, y1 = along - pixel_length / 2, along + pixel_length / 2
    lower = np.stack([np.arctan2(y0, z) for z in (depth - radius, depth + radius)])
    upper = np.stack([np.arctan2(y1, z) for z in (depth - radius, depth + radius)])
    edges = [lower.min(axis=0), lower.max(axis=0), upper.min(axis=0), upper.max(axis=0)]     # each (n, 1)
    v = (np.arange(n_along) + 0.5) / n_along
    theta = np.concatenate([lo + (hi - lo) * v[None, :] for lo, hi in zip(edges[:-1], edges[1:])], axis=1)
    pixel_height = np.arctan2(y1, depth) - np.arctan2(y0, depth)
    weight_along = np.concatenate([np.repeat((hi - lo) / n_along, n_along, axis=1)
                                   for lo, hi in zip(edges[:-1], edges[1:])], axis=1) / pixel_height   # (n, 3T)
    slope_y = np.tan(theta)[:, None, :]                                         # (n, 1, 3T)
    stretch = np.sqrt(1.0 + slope_x ** 2 + slope_y ** 2)                        # path length per unit z
    a = across[:, :, None]
    d = depth[:, :, None]
    z_lo, z_hi = _chord_z_range(slope_x, a, d, radius)                          # own tube (n, P, 1)
    # the voxel slab y0 <= slope_y z <= y1 as a z interval
    with np.errstate(divide='ignore', invalid='ignore'):
        za, zb = y0[:, :, None] / slope_y, y1[:, :, None] / slope_y
    flat = slope_y == 0
    inside_flat = (y0[:, :, None] <= 0) & (y1[:, :, None] >= 0)
    slab_lo = np.where(flat, np.where(inside_flat, -np.inf, np.inf), np.minimum(za, zb))
    slab_hi = np.where(flat, np.where(inside_flat, np.inf, -np.inf), np.maximum(za, zb))
    path_in = _overlap(z_lo, z_hi, slab_lo, slab_hi) * stretch
    entry = np.maximum(z_lo, slab_lo)                                           # where the ray enters the voxel
    path_before = _overlap(z_lo, z_hi, -np.inf, entry) * stretch                # same tube, before the voxel
    pitch = np.broadcast_to(np.asarray(pitch, dtype=np.float64), across.shape[:1])[:, None, None]
    for k in range(1, neighbours + 1):
        for side in (-1.0, 1.0):
            n_lo, n_hi = _chord_z_range(slope_x, a + side * k * pitch, d, radius)
            path_before = path_before + _overlap(n_lo, n_hi, -np.inf, entry) * stretch
    n = across.shape[0]
    weights = np.broadcast_to(weight_along[:, None, :] * weight_across[None, :, None], path_in.shape)
    return path_in.reshape(n, -1), path_before.reshape(n, -1), weights.reshape(n, -1)


def pixel_efficiency(path_in, path_before, weights, wavelengths, absorption, wall_transmission=1.0):
    """Efficiency (n_pixels, n_wavelengths) from the ray paths and weights of ray_paths [m], the wavelengths [AA]
    and the absorption per wavelength [1/(m AA)]."""
    out = np.empty((path_in.shape[0], len(wavelengths)))
    for j, lam in enumerate(np.asarray(wavelengths, dtype=np.float64)):
        mu = absorption * lam
        out[:, j] = np.sum(weights * np.exp(-mu * path_before) * -np.expm1(-mu * path_in), axis=1)
    return out * wall_transmission


class He3Efficiency:
    """
    The efficiency table of a detector: efficiency(pixel, wavelength) by linear interpolation on a geometric
    wavelength grid. pixel_geometry: dict of arrays (n_pixels,) across, along, depth, pixel_length, pitch [m].
    """

    def __init__(self, pixel_geometry: Dict[str, npt.NDArray], settings: Dict[str, Any],
                 wavelength_range=(0.5, 30.0), n_wavelengths: int = 96, chunk: int = 4096) -> None:
        missing = [key for key in REQUIRED_KEYS if key not in settings]
        if missing:
            raise ValueError(f"he3_efficiency needs {', '.join(missing)} (detector parameters of the instrument)")
        self.settings = dict(settings)
        self.absorption = absorption_per_wavelength(float(settings['pressure_bar']),
                                                    float(settings.get('temperature', 293.15)))
        self.wavelengths = np.geomspace(*wavelength_range, n_wavelengths)
        self.log_wavelengths = np.log(self.wavelengths)
        radius = float(settings['tube_radius'])
        n = len(pixel_geometry['across'])
        self.table = np.empty((n, n_wavelengths))
        for start in range(0, n, chunk):
            sl = slice(start, min(start + chunk, n))
            paths = ray_paths(pixel_geometry['across'][sl], pixel_geometry['along'][sl], pixel_geometry['depth'][sl],
                              pixel_geometry['pixel_length'][sl], radius, pixel_geometry['pitch'][sl],
                              n_across=int(settings.get('rays_across', 8)), n_along=int(settings.get('rays_along', 4)))
            self.table[sl] = pixel_efficiency(*paths, self.wavelengths, self.absorption,
                                              float(settings.get('wall_transmission', 1.0)))

    def __call__(self, pixels: npt.NDArray, wavelength) -> npt.NDArray[np.float64]:
        """Efficiency of the flat pixel indices at the wavelength(s) [AA] (scalar or one per pixel)."""
        pixels = np.asarray(pixels, dtype=np.int64)
        x = np.clip(np.log(np.broadcast_to(np.asarray(wavelength, dtype=np.float64), pixels.shape)),
                    self.log_wavelengths[0], self.log_wavelengths[-1])
        j = np.clip(np.searchsorted(self.log_wavelengths, x) - 1, 0, len(self.wavelengths) - 2)
        f = (x - self.log_wavelengths[j]) / (self.log_wavelengths[j + 1] - self.log_wavelengths[j])
        return self.table[pixels, j] * (1 - f) + self.table[pixels, j + 1] * f


def pixel_geometry_of_detector(detector: Any, settings: Dict[str, Any]) -> Dict[str, npt.NDArray]:
    """
    The tube geometry of every pixel (flat order of Detector.hit_pixels) relative to the sample: across/along the
    tube axis from the foot point of the sample on the bank plane, the depth of the plane, the pixel length along the
    tube and the tube pitch (settings 'tube_pitch' or the pixel width across the tubes). settings['tube_axis']: the
    detector axis along the tubes, 'x' or 'y' (the bank's local axes; for the single panel the NeXus axes).
    """
    axis = settings['tube_axis']
    if axis not in ('x', 'y'):
        raise ValueError(f"he3_efficiency tube_axis must be 'x' or 'y', not {axis!r}")
    parts = {key: [] for key in ('across', 'along', 'depth', 'pixel_length', 'pitch')}
    if detector.single_panel:
        positions = detector.get_pixel_positions(detector.sample_detector_distance)
        sizes = (detector.pixel_size_x_nexus, detector.pixel_size_y_nexus)
        along_index = 0 if axis == 'x' else 1
        parts['across'].append(positions[:, 1 - along_index])
        parts['along'].append(positions[:, along_index])
        parts['depth'].append(positions[:, 2])
        parts['pixel_length'].append(np.full(len(positions), sizes[along_index]))
        parts['pitch'].append(np.full(len(positions), sizes[1 - along_index]))
    else:
        for bank in detector.banks:
            u, v = bank.local(bank.pixel_positions())
            u0, v0 = bank.local(np.zeros((1, 3)))
            u, v = u - u0[0], v - v0[0]
            width_x = np.repeat(bank.x.upper - bank.x.lower, bank.y.n)
            width_y = np.tile(bank.y.upper - bank.y.lower, bank.x.n)
            depth = np.full(bank.n_pixels, abs(float(bank.normal @ bank.origin)))
            along, across = (u, v) if axis == 'x' else (v, u)
            parts['across'].append(across)
            parts['along'].append(along)
            parts['depth'].append(depth)
            parts['pixel_length'].append(width_x if axis == 'x' else width_y)
            parts['pitch'].append(width_y if axis == 'x' else width_x)
    geometry = {key: np.concatenate(value).astype(np.float64) for key, value in parts.items()}
    if 'tube_pitch' in settings:
        geometry['pitch'] = np.full_like(geometry['pitch'], float(settings['tube_pitch']))
    return geometry


def detector_efficiency(detector: Any, settings: Optional[Dict[str, Any]]) -> Optional[He3Efficiency]:
    """The efficiency table of the detector (None without settings)."""
    if not settings:
        return None
    return He3Efficiency(pixel_geometry_of_detector(detector, settings), settings)
