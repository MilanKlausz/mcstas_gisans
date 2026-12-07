import numpy as np
from typing import Tuple, Union
import numpy.typing as npt

BEAM_AXIS = np.array([0.0, 0.0, 1.0])
# shorthand codes of --sample_orientation: the surface normal of the uninclined sample in the NeXus frame
SAMPLE_ORIENTATION_NORMALS = {0: (-1.0, 0.0, 0.0), 1: (0.0, 1.0, 0.0), 2: (1.0, 0.0, 0.0)}


def resolve_sample_normal(value) -> npt.NDArray[np.float64]:
    """
    The unit surface normal of the uninclined sample in the NeXus frame (x left, y up, z along the beam) from a
    shorthand code (0, 1, 2) or a vector. The normal must be perpendicular to the beam: the inclination of the sample
    is --alpha (and the beam angle), applied about the axis normal x beam.
    """
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        if int(value) not in SAMPLE_ORIENTATION_NORMALS:
            raise ValueError(f"Unknown sample orientation: {value} (codes: 0, 1, 2, or a surface normal vector)")
        return np.array(SAMPLE_ORIENTATION_NORMALS[int(value)], dtype=np.float64)
    normal = np.asarray(value, dtype=np.float64).reshape(-1)
    if normal.shape != (3,) or not np.all(np.isfinite(normal)):
        raise ValueError(f"The sample normal must be 3 finite numbers (x y z, NeXus frame), got {value!r}")
    length = float(np.linalg.norm(normal))
    if length == 0.0:
        raise ValueError("The sample normal must not be the zero vector")
    if abs(normal[2]) > 1e-9 * length:
        raise ValueError(f"The sample normal {list(normal)} must be perpendicular to the beam (z = 0, NeXus frame): "
                         "it gives the orientation of the uninclined sample; its inclination is --alpha")
    normal = normal / length
    normal[2] = 0.0
    for code, axis in SAMPLE_ORIENTATION_NORMALS.items():   # exact axis vectors for the codes
        if np.allclose(normal, axis, rtol=0, atol=1e-12):
            return np.array(axis, dtype=np.float64)
    return normal


def sample_orientation_code(normal):
    """The shorthand code (0, 1, 2) of a surface normal, or None for another direction."""
    normal = resolve_sample_normal(normal)
    for code, axis in SAMPLE_ORIENTATION_NORMALS.items():
        if np.array_equal(normal, axis):
            return code
    return None


def resolve_sample_normal_args(args, prefix=''):
    """
    Resolve --<prefix>sample_orientation (a code) and --<prefix>sample_normal (a vector) into args.<prefix>sample_normal
    (a list of 3 floats, unit length) and args.<prefix>sample_orientation (its code, or None). Without either option the
    default is code 1 (horizontal sample).
    """
    code = getattr(args, prefix + 'sample_orientation', None)
    vector = getattr(args, prefix + 'sample_normal', None)
    if code is not None and vector is not None:
        raise ValueError(f"--{prefix}sample_orientation and --{prefix}sample_normal give the same thing: use one of them")
    normal = resolve_sample_normal(vector if vector is not None else (1 if code is None else code))
    setattr(args, prefix + 'sample_normal', [float(v) for v in normal])
    setattr(args, prefix + 'sample_orientation', sample_orientation_code(normal))
    return args


def sample_normal_of(args, prefix=''):
    """The surface normal of a run (args.<prefix>sample_normal, else from the code args.<prefix>sample_orientation,
    else code 1), for namespaces that did not go through resolve_sample_normal_args."""
    vector = getattr(args, prefix + 'sample_normal', None)
    if vector is not None:
        return [float(v) for v in resolve_sample_normal(vector)]
    code = getattr(args, prefix + 'sample_orientation', None)
    return [float(v) for v in resolve_sample_normal(1 if code is None else code)]


def _signed(a, u, b, v):
    """a*u + b*v for a, b in {-1, 0, 1} with exactly one of them non-zero, without arithmetic (exact)."""
    if a != 0:
        return u if a > 0 else -u
    return v if b > 0 else -v

class CoordinateTransform:
    """
    Handles coordinate transformations between NeXus coordinate system
    and BornAgain sample-centric coordinate system, taking into account:
    1. Sample orientation: the direction of the surface normal of the uninclined sample, any direction
    perpendicular to the beam (a rotation of the sample about the beam axis); review B-05.
    2. Sample inclination angle alpha (rotation about the in-plane axis normal x beam).

    The uninclined BornAgain frame has x along the beam (NeXus z), z along the surface normal and y = z x x. The
    shorthand codes of --sample_orientation are three normals (NeXus frame: x = horizontal, pointing left when looking
    along the beam; y = up; z = along the beam):

    - 0 = vertical sample, surface normal along -x (reflected beam goes right)
    - 1 = horizontal sample, surface normal along +y (reflected beam goes up)
    - 2 = vertical sample, surface normal along +x (reflected beam goes left)

    For these (axis_aligned) the transformations are exact swaps and sign changes, and a raw detector image (pixel
    index ix along +x, iy along +y) can be rotated into the sample frame (rotate_detector_image).

    Attributes
    ----------
    sample_inclination : float
        The inclination angle of the sample in radians.
    sample_normal : ndarray
        Unit surface normal of the uninclined sample, NeXus frame.
    sample_orientation : int or None
        The shorthand code of sample_normal, None for other directions.
    orientation_matrix : ndarray (3, 3)
        Rows: the uninclined BornAgain axes in the NeXus frame.
    axis_aligned : bool
        The normal is one of the coordinate axes (the codes).
    inverse_sample_inclination_rotation_matrix : ndarray
        2x2 rotation matrix for inverse sample inclination.
    sample_inclination_rotation_matrix : ndarray
        2x2 rotation matrix for forward sample inclination.
    """

    def __init__(self, sample_inclination: float, sample_orientation) -> None:
        """
        Initialize the CoordinateTransform object.

        Parameters
        ----------
        sample_inclination : float
            Sample inclination angle (alpha) in radians.
        sample_orientation : int or sequence of 3 floats
            The surface normal of the uninclined sample in the NeXus (lab) frame, perpendicular to the beam (z), or
            one of the shorthand codes 0, 1, 2 (SAMPLE_ORIENTATION_NORMALS).
        """
        self.sample_inclination = sample_inclination
        self.sample_normal = resolve_sample_normal(sample_orientation)
        self.sample_orientation = sample_orientation_code(self.sample_normal)
        # rows: the uninclined BornAgain axes in the NeXus frame (x = beam, y = normal x beam, z = normal); for the
        # codes the entries are 0 and +-1, so the transformations are exact (sign changes and swaps)
        normal = self.sample_normal
        self.orientation_matrix = np.array([BEAM_AXIS, np.cross(normal, BEAM_AXIS), normal], dtype=np.float64)
        self.axis_aligned = bool(np.all(np.isin(self.orientation_matrix, (-1.0, 0.0, 1.0))))

        # 2D Rotation matrices for sample inclination angle alpha
        self.inverse_sample_inclination_rotation_matrix = np.array([
            [np.cos(sample_inclination), -np.sin(sample_inclination)],
            [np.sin(sample_inclination), np.cos(sample_inclination)],
        ])

        self.sample_inclination_rotation_matrix = np.array([
            [np.cos(-sample_inclination), -np.sin(-sample_inclination)],
            [np.sin(-sample_inclination), np.cos(-sample_inclination)],
        ])

    def apply_sample_orientation_transform(self, x_nexus, y_nexus):
        """(x_nexus, y_nexus) -> (y_bornagain, z_bornagain) of the uninclined sample frame (the plane perpendicular to
        the beam). Code 0: normal (z_BA) = -x_nexus, y_BA = +y_nexus; code 1: (x, y); code 2: (-y, x)."""
        m = self.orientation_matrix
        if self.axis_aligned:   # exact: no products with 0 (keeps -0.0, inf and nan as the swap/sign change would)
            return (_signed(m[1, 0], x_nexus, m[1, 1], y_nexus), _signed(m[2, 0], x_nexus, m[2, 1], y_nexus))
        return m[1, 0] * x_nexus + m[1, 1] * y_nexus, m[2, 0] * x_nexus + m[2, 1] * y_nexus

    def _apply_inverse_sample_orientation_transform(self, y_uninclined, z_uninclined):
        """Inverse of apply_sample_orientation_transform: (y_BA, z_BA) of the uninclined frame -> (x_nexus, y_nexus)."""
        m = self.orientation_matrix
        if self.axis_aligned:
            return (_signed(m[1, 0], y_uninclined, m[2, 0], z_uninclined),
                    _signed(m[1, 1], y_uninclined, m[2, 1], z_uninclined))
        return m[1, 0] * y_uninclined + m[2, 0] * z_uninclined, m[1, 1] * y_uninclined + m[2, 1] * z_uninclined

    def rotate_detector_image(self, hist_nexus: npt.NDArray) -> npt.NDArray:
        """
        Rotate a 2D raw detector image indexed [ix, iy] (ix along +x_nexus, iy along
        +y_nexus) into the uninclined BornAgain sample frame, indexed [iy_BA, iz_BA].

        The axis mapping is derived from apply_sample_orientation_transform, so the
        image rotation can never disagree with the vector transformation.

        Parameters
        ----------
        hist_nexus : ndarray
            2D histogram/image array from the detector in NeXus orientation.

        Returns
        -------
        ndarray
            Rotated image array.
        """
        if not self.axis_aligned:
            raise ValueError(f"A detector image can only be rotated into the sample frame for a surface normal along a "
                             f"detector axis (--sample_orientation 0/1/2), not {list(self.sample_normal)}; this "
                             "analysis needs the per-pixel (TOF/event) path for a tilted sample")
        ex_y, ex_z = self.apply_sample_orientation_transform(1, 0)
        ey_y, ey_z = self.apply_sample_orientation_transform(0, 1)
        if ex_y != 0:  # raw x -> BornAgain y, raw y -> BornAgain z
            image = hist_nexus
            flip_axis0, flip_axis1 = ex_y < 0, ey_z < 0
        else:  # raw x -> BornAgain z, raw y -> BornAgain y
            image = hist_nexus.T
            flip_axis0, flip_axis1 = ey_y < 0, ex_z < 0
        if flip_axis0:
            image = image[::-1, :]
        if flip_axis1:
            image = image[:, ::-1]
        return np.ascontiguousarray(image)

    def apply_inclination_angle_transformation(
        self, x_uninclined: Union[float, npt.NDArray], z_uninclined: Union[float, npt.NDArray]
    ) -> Tuple[Union[float, npt.NDArray], Union[float, npt.NDArray]]:
        """
        Apply sample inclination angle rotation (alpha) to the 2D vertical-longitudinal plane
        (x = forward, z = up).

        Parameters
        ----------
        x_uninclined : float or ndarray
            The longitudinal coordinate(s) in the uninclined frame.
        z_uninclined : float or ndarray
            The vertical coordinate(s) in the uninclined frame.

        Returns
        -------
        Tuple[float or ndarray, float or ndarray]
            The (x, z) coordinate(s) transformed to the BornAgain frame.
        """
        x_arr = np.asarray(x_uninclined)
        z_arr = np.asarray(z_uninclined)

        x_flat = np.ravel(x_arr)
        z_flat = np.ravel(z_arr)

        m00 = self.sample_inclination_rotation_matrix[0, 0]
        m01 = self.sample_inclination_rotation_matrix[0, 1]
        m10 = self.sample_inclination_rotation_matrix[1, 0]
        m11 = self.sample_inclination_rotation_matrix[1, 1]

        x_bornagain = (m00 * x_flat + m01 * z_flat).reshape(x_arr.shape)
        z_bornagain = (m10 * x_flat + m11 * z_flat).reshape(z_arr.shape)

        # Return scalar if input was scalar
        if x_arr.ndim == 0 and z_arr.ndim == 0:
            return float(x_bornagain), float(z_bornagain)
        return x_bornagain, z_bornagain

    def apply_inverse_inclination_angle_transformation(
        self, x_bornagain: Union[float, npt.NDArray], z_bornagain: Union[float, npt.NDArray]
    ) -> Tuple[Union[float, npt.NDArray], Union[float, npt.NDArray]]:
        """
        Apply inverse sample inclination angle rotation (+alpha) to the 2D vertical-longitudinal plane.

        Parameters
        ----------
        x_bornagain : float or ndarray
            The longitudinal coordinate(s) in the BornAgain frame.
        z_bornagain : float or ndarray
            The vertical coordinate(s) in the BornAgain frame.

        Returns
        -------
        Tuple[float or ndarray, float or ndarray]
            The (x, z) coordinate(s) transformed back to the uninclined frame.
        """
        x_arr = np.asarray(x_bornagain)
        z_arr = np.asarray(z_bornagain)

        x_flat = np.ravel(x_arr)
        z_flat = np.ravel(z_arr)

        m00 = self.inverse_sample_inclination_rotation_matrix[0, 0]
        m01 = self.inverse_sample_inclination_rotation_matrix[0, 1]
        m10 = self.inverse_sample_inclination_rotation_matrix[1, 0]
        m11 = self.inverse_sample_inclination_rotation_matrix[1, 1]

        x_uninclined = (m00 * x_flat + m01 * z_flat).reshape(x_arr.shape)
        z_uninclined = (m10 * x_flat + m11 * z_flat).reshape(z_arr.shape)

        if x_arr.ndim == 0 and z_arr.ndim == 0:
            return float(x_uninclined), float(z_uninclined)
        return x_uninclined, z_uninclined

    def nexus_to_bornagain(
        self, x_nexus: Union[float, npt.NDArray], y_nexus: Union[float, npt.NDArray], z_nexus: Union[float, npt.NDArray]
    ) -> Tuple[Union[float, npt.NDArray], Union[float, npt.NDArray], Union[float, npt.NDArray]]:
        """
        Transform 3D position or velocity vector from NeXus coordinate system to BornAgain coordinate system.
        
        NeXus: X=horizontal left, Y=vertical up, Z=longitudinal forward.
        BornAgain: X=longitudinal forward, Y=horizontal left, Z=vertical up.
        
        Parameters
        ----------
        x_nexus : float or ndarray
            X-coordinate in NeXus frame.
        y_nexus : float or ndarray
            Y-coordinate in NeXus frame.
        z_nexus : float or ndarray
            Z-coordinate in NeXus frame.
            
        Returns
        -------
        Tuple[float or ndarray, float or ndarray, float or ndarray]
            (x, y, z) coordinates in BornAgain frame.
        """
        x_arr = np.asarray(x_nexus)
        y_arr = np.asarray(y_nexus)
        z_arr = np.asarray(z_nexus)

        x_horiz, y_vert = self.apply_sample_orientation_transform(x_arr, y_arr)

        x_bornagain_uninclined = z_arr
        y_bornagain_uninclined = x_horiz
        z_bornagain_uninclined = y_vert

        x_bornagain, z_bornagain = self.apply_inclination_angle_transformation(x_bornagain_uninclined, z_bornagain_uninclined)
        y_bornagain = y_bornagain_uninclined

        if x_arr.ndim == 0 and y_arr.ndim == 0 and z_arr.ndim == 0:
            return float(x_bornagain), float(y_bornagain), float(z_bornagain)
        return x_bornagain, y_bornagain, z_bornagain

    def bornagain_to_nexus(
        self, x_bornagain: Union[float, npt.NDArray], y_bornagain: Union[float, npt.NDArray], z_bornagain: Union[float, npt.NDArray]
    ) -> Tuple[Union[float, npt.NDArray], Union[float, npt.NDArray], Union[float, npt.NDArray]]:
        """
        Transform 3D position or velocity vector from BornAgain coordinate system to NeXus coordinate system.
        
        BornAgain: X=longitudinal forward, Y=horizontal left, Z=vertical up.
        NeXus: X=horizontal left, Y=vertical up, Z=longitudinal forward.
        
        Parameters
        ----------
        x_bornagain : float or ndarray
            X-coordinate in BornAgain frame.
        y_bornagain : float or ndarray
            Y-coordinate in BornAgain frame.
        z_bornagain : float or ndarray
            Z-coordinate in BornAgain frame.
            
        Returns
        -------
        Tuple[float or ndarray, float or ndarray, float or ndarray]
            (x, y, z) coordinates in NeXus frame.
        """
        x_arr = np.asarray(x_bornagain)
        y_arr = np.asarray(y_bornagain)
        z_arr = np.asarray(z_bornagain)

        x_uninclined, z_uninclined = self.apply_inverse_inclination_angle_transformation(x_arr, z_arr)
        y_uninclined = y_arr

        x_horiz = y_uninclined
        y_vert = z_uninclined
        z_nexus = x_uninclined

        x_nexus, y_nexus = self._apply_inverse_sample_orientation_transform(x_horiz, y_vert)

        if x_arr.ndim == 0 and y_arr.ndim == 0 and z_arr.ndim == 0:
            return float(x_nexus), float(y_nexus), float(z_nexus)
        return x_nexus, y_nexus, z_nexus
