"""
Detector geometry: flat detector banks (review B-01/B-02).

A detector is one or more flat, rectangular banks of pixels. Every bank is a plane in the lab (NeXus) frame with two
in-plane axes along which the pixel indices increase; the pixels of a bank form a grid that may have gaps (modules).
All pixels of all banks have one flat 0-based index, bank after bank, ``ix * ny + iy`` within a bank: it is the
``detector_number`` of the simulated events and the order of Detector.get_pixel_positions.

The instrument definition (instrument_defaults.py, or a JSON file given with --instrument_file) describes the detector
in one of these forms, from the simplest:

1. One flat panel facing the beam at ``sample_detector_distance`` (the form of all instruments so far)::

       'detector': {'size': [1.024, 1.024], 'pixels': [128, 256], 'resolution': [0.0, 0.007],
                    'direct_beam_centre_offset': [0.0, 0.0]}

2. Several panels (``banks``), each with the keys of form 1, positioned by its ``centre`` [x, y] (relative to the centre
   of the detector, which sits at ``direct_beam_centre_offset`` from the beam axis) or [x, y, z] (z = its distance from
   the sample, default ``sample_detector_distance``); keys given next to ``banks`` are defaults for all banks::

       'detector': {'resolution': [0.0, 0.008], 'direct_beam_centre_offset': [-0.02445, 0.002],
                    'banks': {'left':  {'pixels': [64, 250], 'pixel_size': [0.0085, 0.004], 'centre': [-0.2782, 0.0],
                                        'modules': [4, 1], 'module_gap': [0.002, 0.0]},
                              'right': {...}}}

   Optional per bank:

   - ``pixel_size`` [px, py] instead of ``size`` (the pixel pitch);
   - ``modules`` [mx, my] and ``module_gap`` [gx, gy]: the bank is made of mx x my modules of equal size with a gap
     between neighbouring modules (no pixels in the gap); ``size`` then includes the gaps;
   - ``x_pixel_centres`` / ``y_pixel_centres``: explicit pixel centres along an axis (relative to the bank centre) for
     any other layout, with ``pixel_size`` the width of a pixel;
   - ``rotation`` [deg]: rotation of the bank about the vertical axis through its centre (positive turns its normal
     towards +x), ``tilt`` [deg]: about its horizontal axis (positive turns its normal upwards);
   - ``first_detector_number``: the facility's number of the bank's first pixel (pixel numbers ``first + ix * ny +
     iy``), used by readers of measured files to put the pixels in place;
   - ``resolution`` [FWHM along x, along y] in metres.

3. Vectors (as BornAgain's RectangularDetector): ``origin`` [x, y, z] (the bank centre, relative to the sample, NOT
   shifted by direct_beam_centre_offset), ``x_axis`` and ``y_axis`` (the directions in which the pixel indices
   increase; orthogonal), with the pixel keys of form 2.

4. A NeXus geometry file (ESS style): ``'nexus_geometry': 'file.nxs'`` (optionally ``'nexus_detectors': [names]``,
   default: all NXdetector groups with pixel offsets): the pixel positions, numbers and layout are read with
   scippnexus; every two-dimensional slice of pixels must be a flat grid (geometry_from_nexus).
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import numpy.typing as npt

FWHM_TO_SIGMA = 1.0 / 2.355   # the factor used throughout (Detector.sigma_*)
_BANK_KEYS = {'size', 'pixels', 'pixel_size', 'centre', 'modules', 'module_gap', 'x_pixel_centres', 'y_pixel_centres',
              'rotation', 'tilt', 'first_detector_number', 'resolution', 'origin', 'x_axis', 'y_axis',
              'direct_beam_centre_offset'}
# detector-level keys that are not geometry (the He-3 efficiency settings of detector_efficiency.py)
_DETECTOR_ONLY_KEYS = {'he3_efficiency'}


@dataclass
class PixelAxis:
    """The pixels along one axis of a bank: lower/upper bounds [m] in the bank's local coordinate (relative to its
    origin). ``regular`` (min_edge, pitch) when the pixels are contiguous and of equal size: then the pixel index is
    floor((u - min_edge) / pitch), exactly as for the single panel since version 2."""
    lower: npt.NDArray[np.float64]
    upper: npt.NDArray[np.float64]
    regular: Optional[Tuple[float, float]] = None
    centres: Optional[npt.NDArray[np.float64]] = None

    @classmethod
    def regular_axis(cls, centre: float, size: float, n: int) -> 'PixelAxis':
        pitch = size / n
        min_edge, max_edge = centre - 0.5 * size, centre + 0.5 * size   # as the single panel since version 2
        edges = np.linspace(min_edge, max_edge, n + 1)
        centres = np.linspace(min_edge + pitch / 2, max_edge - pitch / 2, n)   # as Detector.get_pixel_positions
        return cls(edges[:-1].copy(), edges[1:].copy(), (float(min_edge), float(pitch)), centres)

    @classmethod
    def from_centres(cls, centres: Sequence[float], width: float) -> 'PixelAxis':
        centres = np.asarray(centres, dtype=np.float64)
        if centres.ndim != 1 or len(centres) == 0 or np.any(np.diff(centres) <= 0):
            raise ValueError("pixel centres must be a non-empty increasing list")
        if width <= 0 or np.any(np.diff(centres) < width * (1 - 1e-9)):
            raise ValueError(f"pixels of width {width} m overlap at these centres")
        return cls(centres - width / 2, centres + width / 2, None, centres)

    @property
    def n(self) -> int:
        return len(self.lower)

    @property
    def min_edge(self) -> float:
        return float(self.lower[0])

    @property
    def max_edge(self) -> float:
        return float(self.upper[-1])

    def pixel_centres(self) -> npt.NDArray[np.float64]:
        return self.centres if self.centres is not None else 0.5 * (self.lower + self.upper)

    def index(self, u):
        """Pixel index of local coordinates u, and whether u is on a pixel (not outside, not in a gap)."""
        if self.regular is not None:
            min_edge, pitch = self.regular
            idx = np.floor((u - min_edge) / pitch).astype(int)
            return idx, (idx >= 0) & (idx < self.n)
        with np.errstate(invalid='ignore'):
            idx = np.searchsorted(self.lower, u, side='right') - 1
            inside = (idx >= 0) & (u < self.upper[np.clip(idx, 0, self.n - 1)])
        return idx, inside


@dataclass
class Bank:
    """A flat bank of pixels. origin: lab position [m] of the local coordinate origin (relative to the sample);
    x_axis, y_axis: orthonormal lab directions of increasing pixel index; resolution: FWHM [m] along the axes."""
    name: str
    origin: npt.NDArray[np.float64]
    x_axis: npt.NDArray[np.float64]
    y_axis: npt.NDArray[np.float64]
    x: PixelAxis
    y: PixelAxis
    resolution: Tuple[float, float] = (0.0, 0.0)
    first_detector_number: Optional[int] = None
    detector_numbers: Optional[npt.NDArray[np.int64]] = None   # facility numbers (nx, ny), e.g. from NeXus
    offset: int = 0                                             # flat index of the first pixel
    normal: npt.NDArray[np.float64] = field(init=False)

    def __post_init__(self):
        self.origin = np.asarray(self.origin, dtype=np.float64)
        self.x_axis = np.asarray(self.x_axis, dtype=np.float64)
        self.y_axis = np.asarray(self.y_axis, dtype=np.float64)
        for axis_name, axis in (('x_axis', self.x_axis), ('y_axis', self.y_axis)):
            if axis.shape != (3,) or abs(np.linalg.norm(axis) - 1.0) > 1e-9:
                raise ValueError(f"bank {self.name}: {axis_name} must be a unit vector, got {list(axis)}")
        if abs(float(self.x_axis @ self.y_axis)) > 1e-9:
            raise ValueError(f"bank {self.name}: x_axis and y_axis must be orthogonal")
        self.normal = np.cross(self.x_axis, self.y_axis)
        if self.origin @ self.normal < 0:   # facing the sample
            self.normal = -self.normal

    @property
    def shape(self) -> Tuple[int, int]:
        return self.x.n, self.y.n

    @property
    def n_pixels(self) -> int:
        return self.x.n * self.y.n

    @property
    def sigma(self) -> Tuple[float, float]:
        return float(self.resolution[0]) * FWHM_TO_SIGMA, float(self.resolution[1]) * FWHM_TO_SIGMA

    @property
    def lab_aligned(self) -> bool:
        """The axes are the lab x and y axes: a panel facing the beam (local coordinates = lab x, y)."""
        return np.array_equal(self.x_axis, [1.0, 0.0, 0.0]) and np.array_equal(self.y_axis, [0.0, 1.0, 0.0])

    def local(self, points: npt.NDArray) -> Tuple[npt.NDArray, npt.NDArray]:
        """Local in-plane coordinates of lab points (..., 3)."""
        if self.lab_aligned and self.origin[0] == 0.0 and self.origin[1] == 0.0:
            return points[..., 0], points[..., 1]
        rel = points - self.origin
        return rel @ self.x_axis, rel @ self.y_axis

    def to_lab(self, u, v) -> npt.NDArray[np.float64]:
        u, v = np.broadcast_arrays(np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64))
        if self.lab_aligned:
            return np.stack([u + self.origin[0], v + self.origin[1], np.full_like(u, self.origin[2])], axis=-1)
        return self.origin + u[..., None] * self.x_axis + v[..., None] * self.y_axis

    def pixel_positions(self) -> npt.NDArray[np.float64]:
        """Pixel centres (n_pixels, 3), order ix * ny + iy."""
        u, v = np.meshgrid(self.x.pixel_centres(), self.y.pixel_centres(), indexing='ij')
        return self.to_lab(u, v).reshape(-1, 3)

    def corners(self) -> npt.NDArray[np.float64]:
        """The four corners of the bank (4, 3)."""
        u = np.array([self.x.min_edge, self.x.max_edge, self.x.min_edge, self.x.max_edge])
        v = np.array([self.y.min_edge, self.y.min_edge, self.y.max_edge, self.y.max_edge])
        return self.to_lab(u, v)

    def pixel_corners(self, ix, iy) -> npt.NDArray[np.float64]:
        """Corners (n, 4, 3) of the pixels (ix, iy)."""
        ix, iy = np.asarray(ix), np.asarray(iy)
        u = np.stack([self.x.lower[ix], self.x.upper[ix], self.x.lower[ix], self.x.upper[ix]], axis=-1)
        v = np.stack([self.y.lower[iy], self.y.lower[iy], self.y.upper[iy], self.y.upper[iy]], axis=-1)
        return self.to_lab(u, v)

    def contains(self, u, v):
        """Inside the outline of the bank (gaps between modules included)."""
        return (u >= self.x.min_edge) & (u < self.x.max_edge) & (v >= self.y.min_edge) & (v < self.y.max_edge)

    def facility_numbers(self) -> Optional[npt.NDArray[np.int64]]:
        """The facility's pixel numbers (n_pixels,) in the flat order, if known."""
        if self.detector_numbers is not None:
            return np.asarray(self.detector_numbers, dtype=np.int64).reshape(-1)
        if self.first_detector_number is not None:
            return self.first_detector_number + np.arange(self.n_pixels, dtype=np.int64)
        return None


def _pair(value, name, bank_name, cast=float):
    if value is None:
        return None
    values = list(value)
    if len(values) != 2:
        raise ValueError(f"detector bank {bank_name}: '{name}' needs 2 values (x, y), got {value!r}")
    return [cast(v) for v in values]


def _axis(name, bank_name, pixels, size, pixel_size, modules, gap, centres, centre):
    """The PixelAxis of one axis of a bank described with the keys of form 1/2 (local coordinate relative to the
    detector origin, i.e. the bank centre offset by `centre`)."""
    if centres is not None:
        if pixel_size is None:
            raise ValueError(f"detector bank {bank_name}: {name}_pixel_centres needs pixel_size")
        axis = PixelAxis.from_centres(np.asarray(centres, dtype=np.float64) + centre, pixel_size)
        if pixels is not None and pixels != axis.n:
            raise ValueError(f"detector bank {bank_name}: {axis.n} {name}_pixel_centres but {pixels} pixels")
        return axis
    if pixels is None or pixels <= 0:
        raise ValueError(f"detector bank {bank_name}: 'pixels' must be positive")
    if modules is None or modules == 1:
        if size is None:
            if pixel_size is None:
                raise ValueError(f"detector bank {bank_name}: give 'size' or 'pixel_size'")
            size = pixel_size * pixels
        return PixelAxis.regular_axis(centre, size, pixels)
    if pixels % modules:
        raise ValueError(f"detector bank {bank_name}: {pixels} pixels along {name} cannot be split into {modules} modules")
    per_module = pixels // modules
    gap = gap or 0.0
    if pixel_size is None:
        if size is None:
            raise ValueError(f"detector bank {bank_name}: give 'size' or 'pixel_size'")
        pixel_size = (size - (modules - 1) * gap) / pixels
    total = pixels * pixel_size + (modules - 1) * gap
    starts = centre - 0.5 * total + np.arange(modules) * (per_module * pixel_size + gap)
    lower = (starts[:, None] + np.arange(per_module)[None, :] * pixel_size).reshape(-1)
    return PixelAxis(lower, lower + pixel_size, None, lower + 0.5 * pixel_size)


def _rotation(rotation_deg: float, tilt_deg: float) -> npt.NDArray[np.float64]:
    """Rotation about the vertical axis (y) by `rotation` (normal (0, 0, 1) -> (sin, 0, cos): towards +x), then about
    the horizontal axis (x) by `tilt` (normal towards +y)."""
    r, t = np.deg2rad(rotation_deg), np.deg2rad(tilt_deg)
    about_y = np.array([[np.cos(r), 0.0, np.sin(r)], [0.0, 1.0, 0.0], [-np.sin(r), 0.0, np.cos(r)]])
    about_x = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(t), np.sin(t)], [0.0, -np.sin(t), np.cos(t)]])
    return about_y @ about_x


def bank_from_definition(name: str, definition: Dict[str, Any], defaults: Dict[str, Any], distance: float,
                         detector_offset: Sequence[float]) -> Bank:
    """A Bank from its definition in the instrument (forms 1-3, see the module docstring)."""
    unknown = set(definition) - _BANK_KEYS
    if unknown:
        raise ValueError(f"detector bank {name}: unknown keys {sorted(unknown)} (known: {sorted(_BANK_KEYS)})")
    d = {**defaults, **definition}
    pixels = _pair(d.get('pixels'), 'pixels', name, int)
    if pixels is None:
        centres = [d.get('x_pixel_centres'), d.get('y_pixel_centres')]
        if None in centres:
            raise ValueError(f"detector bank {name}: 'pixels' is required")
        pixels = [len(c) for c in centres]
    size = _pair(d.get('size'), 'size', name) or [None, None]
    pixel_size = _pair(d.get('pixel_size'), 'pixel_size', name) or [None, None]
    modules = _pair(d.get('modules'), 'modules', name, int) or [1, 1]
    gap = _pair(d.get('module_gap'), 'module_gap', name) or [0.0, 0.0]
    resolution = tuple(_pair(d.get('resolution', [0.0, 0.0]), 'resolution', name))

    vectors = 'origin' in d or 'x_axis' in d or 'y_axis' in d
    if vectors:
        if not all(k in d for k in ('origin', 'x_axis', 'y_axis')):
            raise ValueError(f"detector bank {name}: the vector form needs 'origin', 'x_axis' and 'y_axis'")
        if any(k in definition for k in ('centre', 'rotation', 'tilt')):
            raise ValueError(f"detector bank {name}: give either origin/x_axis/y_axis or centre/rotation/tilt")
        x_axis = np.asarray(d['x_axis'], dtype=np.float64)
        y_axis = np.asarray(d['y_axis'], dtype=np.float64)
        x_axis, y_axis = x_axis / np.linalg.norm(x_axis), y_axis / np.linalg.norm(y_axis)
        origin = np.asarray(d['origin'], dtype=np.float64)
        shift = (0.0, 0.0)
    else:
        centre = list(d.get('centre', [0.0, 0.0]))
        if len(centre) not in (2, 3):
            raise ValueError(f"detector bank {name}: 'centre' needs [x, y] or [x, y, z]")
        z = float(centre[2]) if len(centre) == 3 else float(distance)
        cx = float(centre[0]) + float(detector_offset[0])
        cy = float(centre[1]) + float(detector_offset[1])
        rotation, tilt = float(d.get('rotation', 0.0)), float(d.get('tilt', 0.0))
        if rotation == 0.0 and tilt == 0.0:
            # a panel facing the beam: the origin on the beam axis, the centre in the pixel edges (exactly the edges
            # of the single panel of version 2: offset -/+ size / 2)
            origin, x_axis, y_axis, shift = np.array([0.0, 0.0, z]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), (cx, cy)
        else:
            rot = _rotation(rotation, tilt)
            origin, x_axis, y_axis, shift = np.array([cx, cy, z]), rot @ [1.0, 0.0, 0.0], rot @ [0.0, 1.0, 0.0], (0.0, 0.0)
    x = _axis('x', name, pixels[0], size[0], pixel_size[0], modules[0], gap[0], d.get('x_pixel_centres'), shift[0])
    y = _axis('y', name, pixels[1], size[1], pixel_size[1], modules[1], gap[1], d.get('y_pixel_centres'), shift[1])
    first = d.get('first_detector_number') if 'first_detector_number' in definition else None
    return Bank(name, origin, x_axis, y_axis, x, y, resolution, None if first is None else int(first))


def banks_from_parameters(det_params: Dict[str, Any], distance: float) -> List[Bank]:
    """The banks of a detector definition (forms 1-4) for the sample-detector distance `distance`."""
    if 'nexus_geometry' in det_params:
        banks = geometry_from_nexus(det_params['nexus_geometry'], det_params.get('nexus_detectors'),
                                    det_params.get('resolution', [0.0, 0.0]))
    elif 'banks' in det_params:
        unknown = set(det_params) - _BANK_KEYS - _DETECTOR_ONLY_KEYS - {'banks'}
        if unknown:
            raise ValueError(f"detector: unknown keys {sorted(unknown)} next to 'banks' (bank keys: {sorted(_BANK_KEYS)})")
        defaults = {k: v for k, v in det_params.items() if k not in {'banks', 'direct_beam_centre_offset'} | _DETECTOR_ONLY_KEYS}
        offset = det_params.get('direct_beam_centre_offset', [0.0, 0.0])
        definitions = det_params['banks']
        if isinstance(definitions, dict):
            definitions = [(name, d) for name, d in definitions.items()]
        else:
            definitions = [(d.get('name', f'bank{i}'), {k: v for k, v in d.items() if k != 'name'})
                           for i, d in enumerate(definitions)]
        if not definitions:
            raise ValueError("the detector has an empty 'banks' list")
        banks = [bank_from_definition(name, d, defaults, distance, offset) for name, d in definitions]
    else:
        single = {k: v for k, v in det_params.items() if k not in _DETECTOR_ONLY_KEYS}
        offset = single.pop('direct_beam_centre_offset', [0.0, 0.0])
        banks = [bank_from_definition('detector', single, {}, distance, offset)]
    offset = 0
    for bank in banks:
        bank.offset = offset
        offset += bank.n_pixels
    return banks


# --- NeXus geometry files ---------------------------------------------------------------------------------------------

def _plane_grid(name, positions, numbers, tolerance=1e-6):
    """A Bank from the pixel centres (nx, ny, 3) of a flat rectilinear grid (the two logical dimensions)."""
    nx, ny = positions.shape[:2]
    if nx < 2 or ny < 2:
        raise ValueError(f"NeXus detector {name}: a bank needs at least 2 x 2 pixels, got {nx} x {ny}")
    x_dir = positions[-1, 0] - positions[0, 0]
    y_dir = positions[0, -1] - positions[0, 0]
    x_axis = x_dir / np.linalg.norm(x_dir)
    y_axis = y_dir - (y_dir @ x_axis) * x_axis
    y_axis = y_axis / np.linalg.norm(y_axis)
    origin = positions[0, 0]
    rel = positions - origin
    u, v, w = rel @ x_axis, rel @ y_axis, rel @ np.cross(x_axis, y_axis)
    u_line, v_line = u[:, 0], v[0, :]
    if (np.max(np.abs(w)) > tolerance or np.max(np.abs(u - u_line[:, None])) > tolerance
            or np.max(np.abs(v - v_line[None, :])) > tolerance):
        raise ValueError(f"NeXus detector {name}: the pixels of a bank must lie on a flat rectilinear grid (tolerance "
                         f"{tolerance} m); split the detector into such banks")
    if np.any(np.diff(u_line) <= 0) or np.any(np.diff(v_line) <= 0):
        raise ValueError(f"NeXus detector {name}: pixel positions must increase along both logical dimensions")
    # pixel widths: the smallest centre distance along each axis (pixels in modules with gaps keep their width)
    axes = [PixelAxis.from_centres(c, float(np.min(np.diff(c)))) for c in (u_line, v_line)]
    for axis, c in zip(axes, (u_line, v_line)):
        if np.allclose(np.diff(c), np.diff(c)[0], rtol=0, atol=tolerance):
            regular = PixelAxis.regular_axis(0.5 * (axis.min_edge + axis.max_edge), axis.max_edge - axis.min_edge, axis.n)
            axis.lower, axis.upper, axis.regular, axis.centres = regular.lower, regular.upper, regular.regular, c
    return Bank(name, origin, x_axis, y_axis, axes[0], axes[1], detector_numbers=np.asarray(numbers))


def geometry_from_nexus(path: str, detectors: Optional[Sequence[str]] = None,
                        resolution: Sequence[float] = (0.0, 0.0)) -> List[Bank]:
    """
    Banks from the NXdetector groups of a NeXus file (ESS geometry/measurement files): pixel positions from
    x/y/z_pixel_offset with the depends_on chain (scippnexus), relative to the sample position if the file has an
    NXsample with a position, and detector_number. A detector with two logical dimensions is one bank; with more,
    every 2D slice over the last two dimensions is a bank (named detector/i/j...). `resolution` (FWHM [m]) applies to
    all banks.
    """
    import warnings
    import scipp as sc
    import scippnexus as snx
    banks = []
    with snx.File(path) as f:
        entry = f[next(iter(f[snx.NXentry]))]
        instrument = entry[next(iter(entry[snx.NXinstrument]))]
        available = list(instrument[snx.NXdetector])
        names = list(detectors) if detectors else available
        sample_position = np.zeros(3)
        samples = list(entry[snx.NXsample])
        if samples:
            try:
                position = snx.compute_positions(entry[samples[0]][()])['position']
                sample_position = np.asarray(position.to(unit='m').value, dtype=np.float64)
            except Exception:   # no depends_on: the sample at the origin
                pass
        for name in names:
            if name not in available:
                raise ValueError(f"{path}: no NXdetector '{name}' (available: {available})")
            with warnings.catch_warnings():   # geometry-only NXdetector groups load as DataGroup (no signal)
                warnings.simplefilter('ignore', UserWarning)
                loaded = instrument[name][()]
            computed = snx.compute_positions(loaded, store_transform='transform')
            if isinstance(computed, sc.DataGroup):
                # without a signal scippnexus gives the transformation of the detector only: apply it to the offsets
                numbers = computed.get('detector_number')
                offsets = [computed.get(f'{axis}_pixel_offset') for axis in 'xyz']
                if numbers is None or all(o is None for o in offsets) or 'transform' not in computed:
                    positions = None
                else:
                    zero = sc.zeros_like(next(o for o in offsets if o is not None)).to(unit='m')
                    offsets = [zero if o is None else o.to(unit='m') for o in offsets]
                    positions = computed['transform'] * sc.spatial.as_vectors(*offsets)
            else:
                positions, numbers = computed.coords.get('position'), computed.coords.get('detector_number')
            if positions is None or numbers is None:
                raise ValueError(f"{path}: NXdetector {name} needs detector_number and pixel positions "
                                 "(x/y/z_pixel_offset with depends_on)")
            positions = positions.to(unit='m')
            dims = numbers.dims
            positions = positions.transpose(dims) if set(positions.dims) == set(dims) else positions
            values = np.asarray(positions.values, dtype=np.float64) - sample_position
            ids = np.asarray(numbers.values)
            if ids.ndim < 2:
                raise ValueError(f"{path}: NXdetector {name}: detector_number has {ids.ndim} dimension(s); a bank needs "
                                 "two (e.g. tube x pixel)")
            lead = ids.shape[:-2]
            for index in np.ndindex(*lead) if lead else [()]:
                label = name + ''.join(f'/{i}' for i in index)
                bank = _plane_grid(label, values[index], ids[index])
                bank.resolution = tuple(float(r) for r in resolution)
                banks.append(bank)
    if not banks:
        raise ValueError(f"{path}: no NXdetector with pixel offsets")
    return banks
