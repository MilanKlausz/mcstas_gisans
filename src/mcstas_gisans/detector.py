"""
This module defines the Detector class, which facilitates the determination of
detection coordinates.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Union, Any
import numpy.typing as npt
from .coordinates import CoordinateTransform
from .geometry import Bank, banks_from_parameters

GRAVITY = 9.80665  # m/s^2
# attributes of the single flat panel facing the beam (the detector-image analyses); absent for other detectors
_PANEL_ATTRIBUTES = {'size_x_nexus', 'size_y_nexus', 'pixels_x_nexus', 'pixels_y_nexus', 'pixel_size_x_nexus',
                     'pixel_size_y_nexus', 'direct_beam_centre_offset_x_nexus', 'direct_beam_centre_offset_y_nexus',
                     'min_edge_x_nexus', 'min_edge_y_nexus', 'max_edge_x_nexus', 'max_edge_y_nexus',
                     'direct_beam_centre_offset_y_bornagain', 'direct_beam_centre_offset_z_bornagain'}

class Detector:
    """
    Represents a detector in a neutron scattering instrument.
    Handles coordinate transformations, physical boundaries, smearing, and pixel calculations.

    Attributes
    ----------
    size_x_nexus : float
        Physical width of the detector in NeXus X-axis (m).
    size_y_nexus : float
        Physical height of the detector in NeXus Y-axis (m).
    pixels_x_nexus : int
        Number of pixels along NeXus X-axis.
    pixels_y_nexus : int
        Number of pixels along NeXus Y-axis.
    pixel_size_x_nexus : float
        Size of one pixel along NeXus X-axis (m).
    pixel_size_y_nexus : float
        Size of one pixel along NeXus Y-axis (m).
    direct_beam_centre_offset_x_nexus : float
        Offset of the direct beam center along NeXus X-axis (m).
    direct_beam_centre_offset_y_nexus : float
        Offset of the direct beam center along NeXus Y-axis (m).
    min_edge_x_nexus : float
        Minimum boundary of the detector along NeXus X-axis (m).
    min_edge_y_nexus : float
        Minimum boundary of the detector along NeXus Y-axis (m).
    max_edge_x_nexus : float
        Maximum boundary of the detector along NeXus X-axis (m).
    max_edge_y_nexus : float
        Maximum boundary of the detector along NeXus Y-axis (m).
    coords : CoordinateTransform
        Instance handling coordinate conversions.
    sample_orientation : int or None
        Shorthand code of the sample normal (None for other directions).
    sample_normal : ndarray
        Unit surface normal of the uninclined sample, NeXus frame.
    size_y_bornagain : float
        Detector width in BornAgain frame (m).
    size_z_bornagain : float
        Detector height in BornAgain frame (m).
    pixels_y_bornagain : int
        Number of pixels along BornAgain Y-axis.
    pixels_z_bornagain : int
        Number of pixels along BornAgain Z-axis.
    direct_beam_centre_offset_y_bornagain : float
        Offset of the direct beam center along BornAgain Y-axis (m).
    direct_beam_centre_offset_z_bornagain : float
        Offset of the direct beam center along BornAgain Z-axis (m).
    pixel_size_y_bornagain : float
        Size of one pixel along BornAgain Y-axis (m).
    pixel_size_z_bornagain : float
        Size of one pixel along BornAgain Z-axis (m).
    min_edge_y_bornagain : float
        Minimum boundary of the detector along BornAgain Y-axis (m).
    min_edge_z_bornagain : float
        Minimum boundary of the detector along BornAgain Z-axis (m).
    max_edge_y_bornagain : float
        Maximum boundary of the detector along BornAgain Y-axis (m).
    max_edge_z_bornagain : float
        Maximum boundary of the detector along BornAgain Z-axis (m).
    sigma_x_nexus : float
        Standard deviation of the detector position resolution along NeXus X (m).
    sigma_y_nexus : float
        Standard deviation of the detector position resolution along NeXus Y (m).
    no_gravity : bool
        Flag indicating whether gravity should be ignored.
    gravity_acceleration_vector : ndarray
        Gravity vector in BornAgain coordinates.
    """

    def __init__(
        self,
        det_params: Dict[str, Any],
        sample_inclination: float,
        sample_orientation,
        no_gravity: bool,
        sample_detector_distance: Optional[float] = None
    ) -> None:
        """
        Initialize the Detector.

        Parameters
        ----------
        det_params : dict
            Dictionary of detector parameters (size, pixels, resolution, direct_beam_centre_offset).
        sample_inclination : float
            Inclination angle of the sample in radians.
        sample_orientation : int or sequence of 3 floats
            Surface normal of the uninclined sample (NeXus frame) or its shorthand code (coordinates.py).
        no_gravity : bool
            Whether to disable gravity effects.
        sample_detector_distance : float
            Distance of the detector (of banks without their own distance) from the sample [m].
        """
        self.coords = CoordinateTransform(sample_inclination, sample_orientation)
        self.sample_orientation = self.coords.sample_orientation
        self.sample_normal = self.coords.sample_normal
        self.no_gravity = no_gravity
        self.gravity_lab = np.zeros(3) if no_gravity else np.array([0.0, -GRAVITY, 0.0])
        self.sample_detector_distance = sample_detector_distance
        self.banks: List[Bank] = banks_from_parameters(det_params, 0.0 if sample_detector_distance is None
                                                       else float(sample_detector_distance))
        self.n_pixels = int(sum(bank.n_pixels for bank in self.banks))
        # the position of the detector centre relative to the beam axis (the single panel: its centre)
        self.centre_offset = [float(v) for v in det_params.get('direct_beam_centre_offset', [0.0, 0.0])]
        # the single flat panel facing the beam with a regular pixel grid (form 1 of geometry.py): the detector-image
        # analyses and the exact arithmetic of version 2
        self.single_panel = 'banks' not in det_params and 'nexus_geometry' not in det_params
        if self.single_panel:
            self._init_single_panel(det_params)
        else:
            self._init_banks()
        if not no_gravity:
            self.gravity_acceleration_vector = self.calculate_gravity_vector()
        else:
            self.gravity_acceleration_vector = np.zeros(3)
        # He-3 tube efficiency (detector_efficiency.py): the settings when enabled, the table made on first use
        self.efficiency_settings: Optional[Dict[str, Any]] = None
        self._efficiency = None

    def enable_efficiency(self, settings: Dict[str, Any]) -> None:
        """Weight the hits with the He-3 tube efficiency of the pixels (settings: detector parameter he3_efficiency)."""
        from .detector_efficiency import REQUIRED_KEYS
        missing = [key for key in REQUIRED_KEYS if key not in (settings or {})]
        if missing:
            raise ValueError(f"The detector efficiency needs the detector parameter he3_efficiency with "
                             f"{', '.join(REQUIRED_KEYS)} (missing: {', '.join(missing)}); this instrument has none: give "
                             "them in an instrument definition file (-i NAME.json)")
        self.efficiency_settings = dict(settings)
        self._efficiency = None

    @property
    def efficiency(self):
        """The efficiency table (He3Efficiency: efficiency(pixels, wavelength)), None if not enabled."""
        if self.efficiency_settings is None:
            return None
        if self._efficiency is None:
            from .detector_efficiency import detector_efficiency
            self._efficiency = detector_efficiency(self, self.efficiency_settings)
        return self._efficiency

    @property
    def histogram_shape(self) -> Tuple[int, ...]:
        """Shape of a pixel histogram: the detector image (nx, ny) of the single panel, else (n_pixels,)."""
        return (self.pixels_x_nexus, self.pixels_y_nexus) if self.single_panel else (self.n_pixels,)

    def facility_numbers(self) -> Optional[npt.NDArray[np.int64]]:
        """The facility pixel numbers of all pixels in the flat order, if every bank has them (first_detector_number
        or a NeXus detector_number), else None."""
        numbers = [bank.facility_numbers() for bank in self.banks]
        return None if any(n is None for n in numbers) else np.concatenate(numbers)

    def flat_index_of(self, detector_numbers: npt.NDArray) -> Tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
        """
        The flat pixel indices of the pixel numbers of a measured file, and whether each number is a pixel of the
        detector. With facility numbers (geometry.py first_detector_number, NeXus detector_number) they are matched;
        without them the numbers of the file are the flat indices (e.g. the SANS2D reader's ix * 120 + iy).
        """
        numbers = np.asarray(detector_numbers, dtype=np.int64).reshape(-1)
        facility = self.facility_numbers()
        if facility is None:
            found = (numbers >= 0) & (numbers < self.n_pixels)
            return np.where(found, numbers, 0), found
        order = np.argsort(facility)
        position = np.clip(np.searchsorted(facility[order], numbers), 0, len(facility) - 1)
        found = facility[order][position] == numbers
        return np.where(found, order[position], 0), found

    def __getattr__(self, name):
        if name.startswith('_') or name == 'efficiency_settings':
            raise AttributeError(name)
        if name in _PANEL_ATTRIBUTES:
            raise ValueError(f"This analysis needs a single flat detector panel facing the beam; the detector has the "
                             f"banks {[b.name for b in self.__dict__.get('banks', [])]} (use the per-pixel analyses: "
                             "events, TOF wavelength slices)")
        raise AttributeError(name)

    def _init_banks(self) -> None:
        """Sample-frame extent and resolution summaries of a detector of banks (no pixel grid in the sample frame)."""
        corners = np.concatenate([bank.corners() for bank in self.banks])
        y_ba, z_ba = self.coords.apply_sample_orientation_transform(corners[:, 0], corners[:, 1])
        self.min_edge_y_bornagain, self.max_edge_y_bornagain = float(np.min(y_ba)), float(np.max(y_ba))
        self.min_edge_z_bornagain, self.max_edge_z_bornagain = float(np.min(z_ba)), float(np.max(z_ba))
        self.size_y_bornagain = self.max_edge_y_bornagain - self.min_edge_y_bornagain
        self.size_z_bornagain = self.max_edge_z_bornagain - self.min_edge_z_bornagain
        self.pixels_y_bornagain = self.pixels_z_bornagain = None
        pitches = [float(np.min(axis.upper - axis.lower)) for bank in self.banks for axis in (bank.x, bank.y)]
        self.pixel_size_y_bornagain = self.pixel_size_z_bornagain = min(pitches)
        self.sigma_x_nexus = max(bank.sigma[0] for bank in self.banks)
        self.sigma_y_nexus = max(bank.sigma[1] for bank in self.banks)

    def _init_single_panel(self, det_params: Dict[str, Any]) -> None:
        size_nexus = det_params['size']
        pixels_nexus = det_params['pixels']
        res_nexus = det_params['resolution']
        offset_nexus = det_params['direct_beam_centre_offset']

        self.size_x_nexus = float(size_nexus[0])
        self.size_y_nexus = float(size_nexus[1])
        self.pixels_x_nexus = int(pixels_nexus[0])
        self.pixels_y_nexus = int(pixels_nexus[1])
        self.pixel_size_x_nexus = self.size_x_nexus / self.pixels_x_nexus
        self.pixel_size_y_nexus = self.size_y_nexus / self.pixels_y_nexus
        self.direct_beam_centre_offset_x_nexus = float(offset_nexus[0])
        self.direct_beam_centre_offset_y_nexus = float(offset_nexus[1])
        self.min_edge_x_nexus = self.direct_beam_centre_offset_x_nexus - 0.5 * self.size_x_nexus
        self.min_edge_y_nexus = self.direct_beam_centre_offset_y_nexus - 0.5 * self.size_y_nexus
        self.max_edge_x_nexus = self.direct_beam_centre_offset_x_nexus + 0.5 * self.size_x_nexus
        self.max_edge_y_nexus = self.direct_beam_centre_offset_y_nexus + 0.5 * self.size_y_nexus

        # extent in the uninclined sample frame: from the four corners (exact swaps/sign changes for the codes)
        corners_x = np.array([self.min_edge_x_nexus, self.max_edge_x_nexus, self.min_edge_x_nexus, self.max_edge_x_nexus])
        corners_y = np.array([self.min_edge_y_nexus, self.min_edge_y_nexus, self.max_edge_y_nexus, self.max_edge_y_nexus])
        corners_y_ba, corners_z_ba = self.coords.apply_sample_orientation_transform(corners_x, corners_y)
        self.min_edge_y_bornagain, self.max_edge_y_bornagain = float(corners_y_ba.min()), float(corners_y_ba.max())
        self.min_edge_z_bornagain, self.max_edge_z_bornagain = float(corners_z_ba.min()), float(corners_z_ba.max())
        if self.coords.axis_aligned:
            sy_bornagain, sz_bornagain = self.coords.apply_sample_orientation_transform(self.size_x_nexus, self.size_y_nexus)
            self.size_y_bornagain, self.size_z_bornagain = abs(float(sy_bornagain)), abs(float(sz_bornagain))
        else:
            self.size_y_bornagain = self.max_edge_y_bornagain - self.min_edge_y_bornagain
            self.size_z_bornagain = self.max_edge_z_bornagain - self.min_edge_z_bornagain
        self.direct_beam_centre_offset_y_bornagain, self.direct_beam_centre_offset_z_bornagain = (
            float(v) for v in self.coords.apply_sample_orientation_transform(offset_nexus[0], offset_nexus[1]))
        if self.coords.axis_aligned:
            # the pixel grid in the sample frame (images rotated with CoordinateTransform.rotate_detector_image)
            py_bornagain, pz_bornagain = self.coords.apply_sample_orientation_transform(self.pixels_x_nexus, self.pixels_y_nexus)
            self.pixels_y_bornagain, self.pixels_z_bornagain = abs(int(py_bornagain)), abs(int(pz_bornagain))
            self.pixel_size_y_bornagain = self.size_y_bornagain / self.pixels_y_bornagain
            self.pixel_size_z_bornagain = self.size_z_bornagain / self.pixels_z_bornagain
        else:
            # a tilted sample: no pixel grid in the sample frame; the smaller pixel size sets the angular resolution
            self.pixels_y_bornagain = self.pixels_z_bornagain = None
            self.pixel_size_y_bornagain = self.pixel_size_z_bornagain = min(self.pixel_size_x_nexus, self.pixel_size_y_nexus)
        # detector resolution is a property of the detector itself: smear in the NeXus (lab) frame
        self.sigma_x_nexus = float(res_nexus[0]) / 2.355
        self.sigma_y_nexus = float(res_nexus[1]) / 2.355

    def calculate_gravity_vector(self) -> npt.NDArray[np.float64]:
        """
        Calculate the gravity vector in BornAgain coord system for different sample orientations.

        Returns
        -------
        ndarray
            3D array representing gravity acceleration in BornAgain frame.
        """
        gravity_acceleration = 9.80665  # m/s^2
        gravity_vector_nexus = [0.0, -gravity_acceleration, 0.0]

        gx, gy, gz = self.coords.nexus_to_bornagain(
            gravity_vector_nexus[0], gravity_vector_nexus[1], gravity_vector_nexus[2]
        )

        return np.array([gx, gy, gz], dtype=np.float64)

    def apply_position_smearing(
        self, x_nexus: Union[float, npt.NDArray], y_nexus: Union[float, npt.NDArray], rng: np.random.RandomState
    ) -> Tuple[Union[float, npt.NDArray], Union[float, npt.NDArray]]:
        """
        Apply the Gaussian detector position resolution in the NeXus (lab) frame, with the random numbers of rng (the
        explicit generator of the particle, run.seed_particle_rng; review E-06).

        Parameters
        ----------
        x_nexus, y_nexus : float or ndarray
            Detection positions in the NeXus frame (m).

        Returns
        -------
        Tuple[float or ndarray, float or ndarray]
            Smeared (x, y) positions.
        """
        x_smeared = rng.normal(x_nexus, self.sigma_x_nexus, size=np.shape(x_nexus))
        y_smeared = rng.normal(y_nexus, self.sigma_y_nexus, size=np.shape(y_nexus))
        return x_smeared, y_smeared

    def get_pixel_indices_from_position(
        self, x_nexus: Union[float, npt.NDArray], y_nexus: Union[float, npt.NDArray]
    ) -> Tuple[Union[int, npt.NDArray], Union[int, npt.NDArray], Union[bool, npt.NDArray]]:
        """
        Find 0-indexed integer pixel indices (idx_x, idx_y) corresponding to positions (x, y)
        in the raw physical NeXus detector frame.

        Parameters
        ----------
        x_nexus : float or ndarray
            X positions in NeXus frame.
        y_nexus : float or ndarray
            Y positions in NeXus frame.

        Returns
        -------
        Tuple[int or ndarray, int or ndarray, bool or ndarray]
            (idx_x, idx_y, valid_mask). valid_mask is True for hits within detector bounds.
        """
        idx_x = np.floor((x_nexus - self.min_edge_x_nexus) / self.pixel_size_x_nexus).astype(int)
        idx_y = np.floor((y_nexus - self.min_edge_y_nexus) / self.pixel_size_y_nexus).astype(int)
        valid_mask = (idx_x >= 0) & (idx_x < self.pixels_x_nexus) & (idx_y >= 0) & (idx_y < self.pixels_y_nexus)
        return idx_x, idx_y, valid_mask

    def calculate_pixel_hit(
        self,
        x_intersection_bornagain: Union[float, npt.NDArray],
        y_intersection_bornagain: Union[float, npt.NDArray],
        z_intersection_bornagain: Union[float, npt.NDArray],
        rng: np.random.RandomState
    ) -> Tuple[Union[int, npt.NDArray], Union[int, npt.NDArray], Union[bool, npt.NDArray]]:
        """
        Calculate physical detector pixel indices in the raw NeXus frame for detector-plane
        intersection points given in the BornAgain frame. The points are transformed back to
        the NeXus frame with the same CoordinateTransform used everywhere else, smeared by
        the detector resolution, and binned into pixels.

        Parameters
        ----------
        x_intersection_bornagain, y_intersection_bornagain, z_intersection_bornagain : float or ndarray
            Intersection coordinates in the BornAgain frame.

        Returns
        -------
        Tuple[int or ndarray, int or ndarray, bool or ndarray]
            (idx_x_nexus, idx_y_nexus, valid_mask)
        """
        x_nexus, y_nexus, _ = self.coords.bornagain_to_nexus(
            x_intersection_bornagain, y_intersection_bornagain, z_intersection_bornagain
        )
        x_smeared, y_smeared = self.apply_position_smearing(x_nexus, y_nexus, rng)
        return self.get_pixel_indices_from_position(x_smeared, y_smeared)

    def calculate_gravity_drop(self, t_propagate: Union[float, npt.NDArray]) -> Tuple[Union[float, npt.NDArray], Union[float, npt.NDArray], Union[float, npt.NDArray]]:
        """
        Calculate the effect of gravity during the propagation to detector surface.

        Parameters
        ----------
        t_propagate : float or ndarray
            Time of propagation to the detector.

        Returns
        -------
        Tuple[float or ndarray, float or ndarray, float or ndarray]
            Positional drop (x, y, z) due to gravity.
        """
        if self.no_gravity:
            zero = np.zeros_like(t_propagate, dtype=np.float64)
            return zero, zero, zero

        t_sq_half = 0.5 * t_propagate**2
        x_drop = self.gravity_acceleration_vector[0] * t_sq_half
        y_drop = self.gravity_acceleration_vector[1] * t_sq_half
        z_drop = self.gravity_acceleration_vector[2] * t_sq_half
        return x_drop, y_drop, z_drop

    def detector_plane_intersection(
        self,
        x: Union[float, npt.NDArray],
        y: Union[float, npt.NDArray],
        z: Union[float, npt.NDArray],
        vx: Union[float, npt.NDArray],
        vy: Union[float, npt.NDArray],
        vz: Union[float, npt.NDArray],
        sample_detector_distance: float
    ) -> Tuple[Union[float, npt.NDArray], Union[float, npt.NDArray], Union[float, npt.NDArray], Union[float, npt.NDArray]]:
        """
        Calculate x,y,z position on the detector surface and the corresponding TOF.
        Assuming the detector surface is vertical in the NeXus coord system.

        Parameters
        ----------
        x, y, z : float or ndarray
            Initial position.
        vx, vy, vz : float or ndarray
            Velocity components.
        sample_detector_distance : float
            Distance from sample to detector.

        Returns
        -------
        Tuple[float or ndarray, float or ndarray, float or ndarray, float or ndarray]
            (t_propagate, x_intersection, y_intersection, z_intersection)
        """
        z_nexus, _ = self.coords.apply_inverse_inclination_angle_transformation(x, z)
        vz_nexus, _ = self.coords.apply_inverse_inclination_angle_transformation(vx, vz)
        t_propagate = (sample_detector_distance - z_nexus) / vz_nexus

        x_int = vx * t_propagate + x
        y_int = vy * t_propagate + y
        z_int = vz * t_propagate + z
        
        if not self.no_gravity:
            x_drop, y_drop, z_drop = self.calculate_gravity_drop(t_propagate)
            x_int += x_drop
            y_int += y_drop
            z_int += z_drop

        return t_propagate, x_int, y_int, z_int

    def calculate_angles_from_spatial_bounds(
        self,
        sample_detector_distance: float,
        y_min_bornagain: float,
        y_max_bornagain: float,
        z_min_bornagain_uninclined: float,
        z_max_bornagain_uninclined: float
    ) -> Tuple[float, float, float, float]:
        """
        Calculate opening angles [horiz_min, horiz_max, vert_min, vert_max] in degrees
        for given boundaries.

        Parameters
        ----------
        sample_detector_distance : float
            Distance from sample to detector.
        y_min_bornagain : float
            Minimum horizontal bound.
        y_max_bornagain : float
            Maximum horizontal bound.
        z_min_bornagain_uninclined : float
            Minimum vertical bound (uninclined).
        z_max_bornagain_uninclined : float
            Maximum vertical bound (uninclined).

        Returns
        -------
        Tuple[float, float, float, float]
            (angle_horiz_min, angle_horiz_max, angle_vert_min, angle_vert_max)
        """
        h_min = float(np.rad2deg(np.arctan2(y_min_bornagain, sample_detector_distance)))
        h_max = float(np.rad2deg(np.arctan2(y_max_bornagain, sample_detector_distance)))

        x_top, z_top = self.coords.apply_inclination_angle_transformation(
            sample_detector_distance, z_max_bornagain_uninclined
        )
        x_bot, z_bot = self.coords.apply_inclination_angle_transformation(
            sample_detector_distance, z_min_bornagain_uninclined
        )

        z_ang_top = np.arctan2(z_top, x_top)
        z_ang_bot = np.arctan2(z_bot, x_bot)

        if isinstance(z_ang_top, np.ndarray):
            z_ang_top = z_ang_top.item()
        if isinstance(z_ang_bot, np.ndarray):
            z_ang_bot = z_ang_bot.item()

        v_min = float(np.rad2deg(min(z_ang_bot, z_ang_top)))
        v_max = float(np.rad2deg(max(z_ang_bot, z_ang_top)))

        return h_min, h_max, v_min, v_max

    def get_detector_angle_maximum(self, sample_detector_distance: float) -> Tuple[float, float, float, float]:
        """
        Calculate the 4 opening angles covered by the detector (in deg).

        Parameters
        ----------
        sample_detector_distance : float
            Distance from sample to detector.

        Returns
        -------
        Tuple[float, float, float, float]
            (horiz_min, horiz_max, vert_min, vert_max)
        """
        if not self.single_panel:
            return self.angle_range_of_points(np.concatenate([bank.corners() for bank in self.banks]))
        return self.calculate_angles_from_spatial_bounds(
            sample_detector_distance,
            self.min_edge_y_bornagain, self.max_edge_y_bornagain,
            self.min_edge_z_bornagain, self.max_edge_z_bornagain
        )

    def get_masked_angle_range(
        self, sample_detector_distance: float, mask: npt.NDArray[np.bool_], factor: float = 1.0
    ) -> Tuple[float, float, float, float]:
        """
        Calculate minimum opening angles enclosing all unmasked (True) pixels.

        Parameters
        ----------
        sample_detector_distance : float
            Distance to detector.
        mask : ndarray
            Boolean mask array.
        factor : float, optional
            Scaling factor for margin (default 1.0).

        Returns
        -------
        Tuple[float, float, float, float]
            (horiz_min, horiz_max, vert_min, vert_max)
        """
        x_edges = np.linspace(self.min_edge_y_bornagain, self.max_edge_y_bornagain, self.pixels_y_bornagain + 1)
        y_nexus_edges = np.linspace(self.min_edge_z_bornagain, self.max_edge_z_bornagain, self.pixels_z_bornagain + 1)

        j_indices = np.where(np.any(mask, axis=1))[0]
        i_indices = np.where(np.any(mask, axis=0))[0]

        if len(j_indices) == 0 or len(i_indices) == 0:
            return self.get_detector_angle_maximum(sample_detector_distance)

        j_min, j_max = int(np.min(j_indices)), int(np.max(j_indices))
        i_min, i_max = int(np.min(i_indices)), int(np.max(i_indices))

        y_min_bornagain = x_edges[j_min]
        y_max_bornagain = x_edges[j_max + 1]
        z_min_un = y_nexus_edges[i_min]
        z_max_un = y_nexus_edges[i_max + 1]

        h_min, h_max, v_min, v_max = self.calculate_angles_from_spatial_bounds(
            sample_detector_distance, y_min_bornagain, y_max_bornagain, z_min_un, z_max_un
        )

        if factor != 1.0:
            h_center = 0.5 * (h_min + h_max)
            h_half = 0.5 * (h_max - h_min) * factor
            h_min, h_max = h_center - h_half, h_center + h_half

            v_center = 0.5 * (v_min + v_max)
            v_half = 0.5 * (v_max - v_min) * factor
            v_min, v_max = v_center - v_half, v_center + v_half

        return h_min, h_max, v_min, v_max

    def get_pixel_positions(self, sample_detector_distance: float) -> npt.NDArray[np.float64]:
        """
        Get the physical coordinates (X, Y, Z) of all pixel centers in NeXus frame.

        Parameters
        ----------
        sample_detector_distance : float
            Distance from sample to detector.

        Returns
        -------
        ndarray
            Array of shape (N_pixels, 3) with positions.
        """
        if not self.single_panel:
            return np.concatenate([bank.pixel_positions() for bank in self.banks])
        x_centers = np.linspace(
            self.min_edge_x_nexus + self.pixel_size_x_nexus / 2,
            self.max_edge_x_nexus - self.pixel_size_x_nexus / 2,
            self.pixels_x_nexus
        )
        y_centers = np.linspace(
            self.min_edge_y_nexus + self.pixel_size_y_nexus / 2,
            self.max_edge_y_nexus - self.pixel_size_y_nexus / 2,
            self.pixels_y_nexus
        )
        X, Y = np.meshgrid(x_centers, y_centers, indexing='ij')
        num_pixels = self.pixels_x_nexus * self.pixels_y_nexus
        positions = np.zeros((num_pixels, 3))
        positions[:, 0] = X.flatten()
        positions[:, 1] = Y.flatten()
        positions[:, 2] = sample_detector_distance
        return positions
    # --- detectors of banks (geometry.py); the single panel uses the methods above -----------------------------------

    def angle_range_of_points(self, points_lab: npt.NDArray, factor: float = 1.0) -> Tuple[float, float, float, float]:
        """
        The outgoing-direction window [deg] (horizontal phi_f, vertical alpha_f of the sample frame) that contains the
        directions from the sample to the given lab points (n, 3), e.g. the corners of banks or pixels. A margin
        factor != 1 widens the window about its centre.
        """
        points = np.asarray(points_lab, dtype=np.float64).reshape(-1, 3)
        y_un, z_un = self.coords.apply_sample_orientation_transform(points[:, 0], points[:, 1])
        x_un = points[:, 2]
        h = np.rad2deg(np.arctan2(y_un, x_un))
        x_in, z_in = self.coords.apply_inclination_angle_transformation(x_un, z_un)
        v = np.rad2deg(np.arctan2(z_in, x_in))
        h_min, h_max, v_min, v_max = float(h.min()), float(h.max()), float(v.min()), float(v.max())
        if factor != 1.0:
            h_c, h_half = 0.5 * (h_min + h_max), 0.5 * (h_max - h_min) * factor
            v_c, v_half = 0.5 * (v_min + v_max), 0.5 * (v_max - v_min) * factor
            h_min, h_max, v_min, v_max = h_c - h_half, h_c + h_half, v_c - v_half, v_c + v_half
        return h_min, h_max, v_min, v_max

    def pixel_bank_indices(self, pixels: npt.NDArray) -> List[Tuple[Bank, npt.NDArray, npt.NDArray]]:
        """For flat pixel indices: per bank (bank, ix, iy) of the pixels in it."""
        pixels = np.asarray(pixels, dtype=np.int64).reshape(-1)
        out = []
        for bank in self.banks:
            local = pixels[(pixels >= bank.offset) & (pixels < bank.offset + bank.n_pixels)] - bank.offset
            if len(local):
                out.append((bank, local // bank.y.n, local % bank.y.n))
        return out

    def get_pixels_angle_range(self, pixels: npt.NDArray, factor: float = 1.0) -> Tuple[float, float, float, float]:
        """The outgoing-direction window [deg] of the given flat pixel indices (their corners), any detector."""
        corners = [bank.pixel_corners(ix, iy).reshape(-1, 3) for bank, ix, iy in self.pixel_bank_indices(pixels)]
        if not corners:
            return self.get_detector_angle_maximum(self.sample_detector_distance)
        return self.angle_range_of_points(np.concatenate(corners), factor)

    def bank_plane_times(self, bank: Bank, p_lab: npt.NDArray, v_lab: npt.NDArray) -> npt.NDArray:
        """
        Flight times [s] from the points p_lab (..., 3) with velocities v_lab (..., 3) [m/s] to the plane of a bank on
        the parabola of gravity: n.(p + v t + g t^2 / 2) = n.origin; the smallest positive root, NaN if none.
        """
        n = bank.normal
        a = 0.5 * float(n @ self.gravity_lab)
        b = v_lab @ n
        c = p_lab @ n - float(n @ bank.origin)
        with np.errstate(divide='ignore', invalid='ignore'):
            if a == 0.0:
                t = -c / b
                return np.where(t > 0, t, np.nan)
            disc = b * b - 4 * a * c
            root = np.sqrt(np.where(disc >= 0, disc, np.nan))
            q = -0.5 * (b + np.copysign(root, b))
            t1, t2 = q / a, c / q
            t1 = np.where(t1 > 0, t1, np.inf)
            t2 = np.where(t2 > 0, t2, np.inf)
            t = np.minimum(t1, t2)
            return np.where(np.isfinite(t), t, np.nan)

    def bank_hits(self, x, y, z, vx, vy, vz):
        """
        Unsmeared hits of rays leaving the sample (BornAgain frame positions/velocities) on the banks: the flight time
        t [s], the lab hit point P (n, 3) and the bank index of every ray (-1: no bank ahead). The bank of a ray is
        the first one it hits within the bank outline; a ray that hits no outline goes to the first bank plane it
        crosses (the resolution smearing may still put it on a pixel).
        """
        p = np.stack(np.broadcast_arrays(*self.coords.bornagain_to_nexus(x, y, z)), axis=-1).astype(np.float64)
        v = np.stack(np.broadcast_arrays(*self.coords.bornagain_to_nexus(vx, vy, vz)), axis=-1).astype(np.float64)
        p, v = np.broadcast_arrays(p, v)
        shape = v.shape[:-1]
        times = np.full((len(self.banks),) + shape, np.nan)
        inside = np.zeros((len(self.banks),) + shape, dtype=bool)
        for i, bank in enumerate(self.banks):
            t = self.bank_plane_times(bank, p, v)
            times[i] = t
            point = p + v * t[..., None] + 0.5 * self.gravity_lab * (t ** 2)[..., None]
            with np.errstate(invalid='ignore'):
                inside[i] = bank.contains(*bank.local(point)) & np.isfinite(t)
        any_inside = inside.any(axis=0)
        t_inside = np.where(inside, times, np.inf).min(axis=0)
        choice_inside = np.where(inside, times, np.inf).argmin(axis=0)
        t_any = np.where(np.isfinite(times), times, np.inf)
        choice_any = t_any.argmin(axis=0)
        bank_index = np.where(any_inside, choice_inside, choice_any)
        t = np.where(any_inside, t_inside, t_any.min(axis=0))
        bank_index = np.where(np.isfinite(t), bank_index, -1)
        t = np.where(np.isfinite(t), t, np.nan)
        point = p + v * t[..., None] + 0.5 * self.gravity_lab * (t ** 2)[..., None]
        return t, point, bank_index

    def hit_pixels(self, x, y, z, vx, vy, vz, rng: np.random.RandomState):
        """
        Flat pixel indices of rays leaving the sample (BornAgain frame), with the detector resolution smearing:
        (pixel, valid, t_propagate). For the single panel this is exactly calculate_pixel_hit (version 2 arithmetic).
        """
        if self.single_panel:
            t, x_int, y_int, z_int = self.detector_plane_intersection(x, y, z, vx, vy, vz, self.sample_detector_distance)
            ix, iy, valid = self.calculate_pixel_hit(x_int, y_int, z_int, rng)
            return ix * self.pixels_y_nexus + iy, valid, t
        t, point, bank_index = self.bank_hits(x, y, z, vx, vy, vz)
        u = np.full(t.shape, np.nan)
        w = np.full(t.shape, np.nan)
        sigma_u = np.zeros(t.shape)
        sigma_w = np.zeros(t.shape)
        for i, bank in enumerate(self.banks):
            sel = bank_index == i
            if np.any(sel):
                u[sel], w[sel] = bank.local(point[sel])
                sigma_u[sel], sigma_w[sel] = bank.sigma
        u = rng.normal(u, sigma_u, size=np.shape(u))
        w = rng.normal(w, sigma_w, size=np.shape(w))
        pixel = np.zeros(t.shape, dtype=np.int64)
        valid = np.zeros(t.shape, dtype=bool)
        for i, bank in enumerate(self.banks):
            sel = bank_index == i
            if np.any(sel):
                ix, ok_x = bank.x.index(u[sel])
                iy, ok_y = bank.y.index(w[sel])
                ok = ok_x & ok_y
                valid[sel] = ok
                pixel[sel] = np.where(ok, bank.offset + ix * bank.y.n + iy, 0)
        return pixel, valid, t
