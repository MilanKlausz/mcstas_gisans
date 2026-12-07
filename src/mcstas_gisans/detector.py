"""
This module defines the Detector class, which facilitates the determination of
detection coordinates.
"""

import numpy as np
from typing import Dict, Tuple, Union, Any
import numpy.typing as npt
from .coordinates import CoordinateTransform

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
        no_gravity: bool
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
        """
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

        self.coords = CoordinateTransform(sample_inclination, sample_orientation)
        self.sample_orientation = self.coords.sample_orientation
        self.sample_normal = self.coords.sample_normal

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

        self.no_gravity = no_gravity
        if not no_gravity:
            self.gravity_acceleration_vector = self.calculate_gravity_vector()
        else:
            self.gravity_acceleration_vector = np.zeros(3)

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