"""
This module defines the Instrument class, which is mainly intended for
scattering vector (Q) related calculations and coordinate management.
"""

import numpy as np
from typing import Optional, Tuple, Dict, Any, Union
import numpy.typing as npt

from .detector import Detector
from .particle_calculations import calculate_wavenumber
from . import gisans_graph

def sc_vector(values: npt.NDArray):
    import scipp as sc
    return sc.vector(np.asarray(values, dtype=np.float64))


def sc_to_numpy(variable, unit: str) -> npt.NDArray[np.float64]:
    """The values of a scipp variable in the given unit, as a numpy array."""
    return np.asarray(variable.to(unit=unit, dtype='float64', copy=False).values, dtype=np.float64)


class Instrument:
    """
    Instrument representation for configuring and simulating a generic neutron scattering
    instrument. Manages the geometry, wave vector calculations, pixel interactions, and
    gravity corrections.

    Attributes
    ----------
    beam_angle : float
        Beam angle in degrees.
    detector : Detector
        Detector instance used for this instrument.
    nominal_source_sample_distance : float
        Nominal distance from source to sample (m).
    sample_detector_distance : float
        Distance from sample to detector (m).
    no_gravity : bool
        Flag indicating whether gravity should be ignored.
    alpha_inc : float
        Sample inclination angle in radians.
    wavelength_selected : Optional[float]
        Selected wavelength for the instrument (Angstrom).
    is_tof_instrument : bool
        Whether the instrument operates in Time-of-Flight mode.
    wavenumber_fixed : float or None
        Fixed wavenumber if not a TOF instrument.
    """

    def __init__(
        self,
        instr_params: Dict[str, Any],
        alpha_inc_deg: float,
        wavelength_selected: Optional[float],
        sample_orientation,
        wfm: bool = False,
        no_gravity: bool = False
    ) -> None:
        """
        Initialize the Instrument.

        Parameters
        ----------
        instr_params : dict
            Dictionary of instrument configuration parameters.
        alpha_inc_deg : float
            Inclination angle of the sample in degrees.
        wavelength_selected : Optional[float]
            The designated wavelength (Angstrom), or None if purely TOF without reference.
        sample_orientation : int or sequence of 3 floats
            Surface normal of the uninclined sample in the NeXus frame, or its shorthand code 0, 1, 2
            (coordinates.resolve_sample_normal).
        wfm : bool, optional
            Wavelength frame multiplication (True/False). Default is False.
        no_gravity : bool, optional
            Disable gravity calculations. Default is False.
        """
        self.beam_angle = float(instr_params.get('beam_angle', 0.0))
        sample_inclination = float(np.deg2rad(alpha_inc_deg + self.beam_angle))
        
        self.detector = Detector(instr_params['detector'], sample_inclination, sample_orientation, no_gravity,
                                 float(instr_params['sample_detector_distance']))
        if instr_params.get('detector_efficiency'):
            self.detector.enable_efficiency(instr_params['detector'].get('he3_efficiency'))

        self.nominal_source_sample_distance = float(instr_params['nominal_source_sample_distance']) - (0.0 if not wfm else float(instr_params['wfm_virtual_source_distance']))
        self.sample_detector_distance = float(instr_params['sample_detector_distance'])

        self.no_gravity = no_gravity
        self.alpha_inc = float(np.deg2rad(alpha_inc_deg))
        self.wavelength_selected = wavelength_selected

        self.is_tof_instrument = bool(instr_params['tof_instrument'])
        # the wavelength lookup table of the TOF conversion (review A-01; wavelength_table.py), None: h t / (m L)
        table = instr_params.get('wavelength_table')
        if table and not self.is_tof_instrument:
            raise ValueError("A wavelength lookup table (wavelength_table) is for TOF instruments only.")
        from .wavelength_table import load_table
        self.wavelength_table = load_table(str(table)) if table else None
        if not self.is_tof_instrument:
            # None (not 0) without a selected wavelength, so that using it fails loudly
            self.wavenumber_fixed = float(calculate_wavenumber(wavelength_selected)) if wavelength_selected is not None else None

        # The reduction geometry (gisans_graph) in the lab (NeXus) frame: the surface normal of the sample and the
        # direction of the incident beam at the sample (it carries alpha and the beam angle)
        coords = self.detector.coords
        self.sample_normal_lab = np.array(coords.bornagain_to_nexus(0.0, 0.0, 1.0), dtype=np.float64)
        self.incident_direction_lab = np.array(coords.bornagain_to_nexus(*self.calculate_incident_direction()), dtype=np.float64)

    def tof_to_wavelength(self, tof: Union[float, npt.NDArray], path_length: Union[float, npt.NDArray]) -> npt.NDArray[np.float64]:
        """Wavelength [Angstrom] of times of flight [s] over flight paths [m] from the source: the wavelength lookup
        table if the instrument has one (review A-01), else h t / (m_n L)."""
        if self.wavelength_table is not None:
            return self.wavelength_table(tof, path_length)
        return gisans_graph.H_OVER_MN * np.asarray(tof, dtype=np.float64) / path_length

    def calculate_incident_direction(self) -> npt.NDArray[np.float64]:
        """
        Incident beam direction at the sample in the BornAgain frame: (cos a, 0, -sin a).

        Q convention (the Mantid Q1D/Qxy and scippneutron/esssans convention): the incident
        direction is the straight beam axis at the sample (no gravity term); gravity is
        applied once, on the outgoing side, by using the launch direction of the scattered
        neutron (see calculate_q_from_nexus_positions).
        """
        return np.array([np.cos(self.alpha_inc), 0.0, -np.sin(self.alpha_inc)], dtype=np.float64)

    def calculate_q_from_nexus_positions(
        self, positions_nexus: npt.NDArray, wavelength: Union[float, npt.NDArray]
    ) -> npt.NDArray[np.float64]:
        """
        Scattering vectors Q [1/nm] (BornAgain frame) for detection points given in the NeXus frame.

        Uses only quantities known in a real measurement: the detection point, the wavelength
        (selected wavelength, or derived from the time of flight), the incident angle and the
        detector geometry. The scattered neutron left the sample in its launch direction,
        i.e. towards the detection point raised against gravity by the drop accumulated over
        the (straight-line) flight path:  u_out ~ P - 1/2 g t^2,  t = dist(P) / v(lambda).
        Q = k (u_out - u_in) with u_in the straight incident direction at the sample.
        With a detector offset defined relative to the undeflected beam axis, the unscattered
        beam therefore maps to Q = 0 at every wavelength.

        Parameters
        ----------
        positions_nexus : ndarray, shape (..., 3)
            Detection points in the NeXus frame relative to the sample [m].
        wavelength : float or ndarray broadcastable to positions_nexus[..., 0]
            Wavelength in Angstrom.
        """
        launch, wavelength, shape = self._launch_directions(positions_nexus, wavelength)
        frame = self._sample_frame()
        incident = sc_vector(self.incident_direction_lab)
        q = [getattr(gisans_graph, f'q_{axis}')(launch, incident, wavelength, frame[f'sample_e{axis}']) for axis in 'xyz']
        return np.stack([sc_to_numpy(c, '1/nm') for c in q], axis=-1).reshape(shape + (3,))

    def _sample_frame(self):
        import scipp as sc
        return gisans_graph.sample_frame(sc.vector(self.incident_direction_lab), sc.vector(self.sample_normal_lab))

    def _gravity(self):
        import scipp as sc
        return sc.vector([0.0, 0.0, 0.0], unit='m/s^2') if self.no_gravity else gisans_graph.GRAVITY

    def _launch_directions(self, positions_nexus: npt.NDArray, wavelength: Union[float, npt.NDArray]):
        """The launch directions (gisans_graph.launch_direction) and wavelengths of the detection points as flat scipp
        variables, and the broadcast shape of the points."""
        import scipp as sc
        pos = np.asarray(positions_nexus, dtype=np.float64)
        wavelength = np.asarray(wavelength, dtype=np.float64)
        shape = np.broadcast_shapes(pos.shape[:-1], wavelength.shape)
        pos = np.broadcast_to(pos, shape + (3,)).reshape(-1, 3)
        wavelength = sc.array(dims=['point'], values=np.broadcast_to(wavelength, shape).reshape(-1), unit='angstrom')
        scattered = sc.vectors(dims=['point'], values=pos, unit='m')
        return gisans_graph.launch_direction(scattered, wavelength, self._gravity()), wavelength, shape

    def calculate_exit_angles_from_nexus_positions(
        self, positions_nexus: npt.NDArray, wavelength: Union[float, npt.NDArray]
    ) -> npt.NDArray[np.float64]:
        """
        Exit angles alpha_f [deg] above the sample surface of the neutrons detected at the given points (NeXus frame,
        relative to the sample [m]) with the given wavelength [Angstrom]: the angle of their launch direction, as in
        calculate_q_from_nexus_positions (with the gravity correction unless no_gravity), i.e.
        Qz = k (sin alpha_f + sin alpha). The specular reflection has alpha_f = alpha.
        """
        launch, _, shape = self._launch_directions(positions_nexus, wavelength)
        alpha_f = gisans_graph.exit_angle(launch, self._sample_frame()['sample_ez'])
        return sc_to_numpy(alpha_f, 'deg').reshape(shape)

    def direct_beam_landing_point_nexus(self, wavelength: Optional[float]) -> npt.NDArray[np.float64]:
        """
        Point (NeXus frame, z = sample-detector distance) where the unscattered beam hits the
        detector plane: the undeflected beam axis plus the gravity drop over the flight path.
        """
        ux, uy, uz = self.detector.coords.bornagain_to_nexus(*self.calculate_incident_direction())
        L = self.sample_detector_distance
        point = np.array([ux, uy, uz]) * (L / uz)
        if not self.no_gravity and wavelength is not None:
            t = (L / uz) * wavelength / gisans_graph.H_OVER_MN  # flight time over the beam axis [s]
            point[1] -= 0.5 * gisans_graph.STANDARD_GRAVITY * t**2
        return point

    def get_wavenumber(self, wavelength: Optional[float]) -> float:
        """
        Return the wavenumber that is fixed in case of non-TOF instrument,
        or calculated for a specific wavelength.

        Parameters
        ----------
        wavelength : Optional[float]
            Wavelength in Angstrom.

        Returns
        -------
        float
            Wavenumber in 1/nm.
        """
        if not self.is_tof_instrument:
            if self.wavenumber_fixed is None:
                raise ValueError("The selected wavelength (--wavelength_selected) is required for a non-TOF instrument.")
            return self.wavenumber_fixed
        if wavelength is None:
            wavelength = self.wavelength_selected
        if wavelength is None:
            raise ValueError(
                "get_wavenumber() requires a wavelength for a TOF instrument, but none was "
                "provided and self.wavelength_selected is also None."
            )
        return calculate_wavenumber(wavelength)

    def compute_q_scipp(self, scipp_da: Any) -> Any:
        """
        Calculate Q values from positions at the detector surface using Scipp.
        Applies small angle approximations or full vector operations including gravity drop.

        Parameters
        ----------
        scipp_da : Any
            Scipp DataArray containing positions and coordinates.

        Returns
        -------
        Any
            Updated Scipp DataArray with Qx, Qy, Qz coordinates attached.
        """
        import scipp as sc
        da = scipp_da
        if 'sample_position' not in da.coords:
            da = da.assign_coords(sample_position=sc.vector(value=[0.0, 0.0, 0.0], unit='m'))
        if 'source_position' not in da.coords:
            # the source on the incident beam axis; only its distance (nominal_source_sample_distance, shortened in
            # WFM mode) enters, through L1 of the time-of-flight conversion
            da = da.assign_coords(source_position=da.coords['sample_position'] - sc.vector(
                self.incident_direction_lab * self.nominal_source_sample_distance, unit='m'))
        # the incident beam direction of the instrument (alpha, beam angle), with the length L1 of the file
        l1 = sc.norm(da.coords['sample_position'] - da.coords['source_position'])
        da = da.assign_coords(incident_beam=sc.vector(self.incident_direction_lab) * l1,
                              sample_normal=sc.vector(self.sample_normal_lab), gravity=self._gravity())
        if not self.is_tof_instrument:
            if self.wavelength_selected is None:
                raise ValueError("compute_q_scipp requires wavelength_selected for a non-TOF instrument.")
            da = da.assign_coords(wavelength=sc.scalar(float(self.wavelength_selected), unit='angstrom'))
        elif self.wavelength_table is not None:
            da = self._events_with_table_wavelength(da)
        return gisans_graph.to_gisans(da, ('Qx', 'Qy', 'Qz'))

    def _events_with_table_wavelength(self, da):
        """TOF events (binned along the pixels, event coordinate tof) with the event coordinate wavelength from the
        wavelength lookup table at the flight path L1 + L2 of their pixel (review A-01)."""
        import scipp as sc
        if da.bins is None or 'tof' not in da.bins.coords:
            raise ValueError("A wavelength lookup table needs TOF events (event coordinate tof).")
        l1 = sc.norm(da.coords['sample_position'] - da.coords['source_position']).to(unit='m')
        ltotal = (l1 + sc.norm(da.coords['position'] - da.coords['sample_position']).to(unit='m'))
        da = da.copy()
        da.bins.coords['ltotal_of_event'] = sc.bins_like(da, ltotal)
        constituents = da.bins.constituents
        content = constituents['data']
        tof = content.coords['tof'].to(unit='s', dtype='float64').values
        wavelength = self.wavelength_table(tof, content.coords.pop('ltotal_of_event').values)
        content.coords['wavelength'] = sc.array(dims=content.dims, values=wavelength, unit='angstrom')
        return sc.DataArray(sc.bins(begin=constituents['begin'], end=constituents['end'], dim=constituents['dim'],
                                    data=content), coords=dict(da.coords), masks=dict(da.masks))

    def calculate_pixel_hit(
        self,
        x: Union[float, npt.NDArray],
        y: Union[float, npt.NDArray],
        z: Union[float, npt.NDArray],
        t: Union[float, npt.NDArray],
        vx: Union[float, npt.NDArray],
        vy: Union[float, npt.NDArray],
        vz: Union[float, npt.NDArray],
        rng: np.random.RandomState
    ) -> Tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
        """
        Flat pixel indices (Detector.hit_pixels: bank offset + ix * ny + iy; ix * ny + iy for the single panel) of the
        outgoing rays (positions x, y, z and velocities vx, vy, vz in the BornAgain frame), whether they hit a pixel,
        and the sample-detector flight times. rng: the random generator of the detector resolution smearing
        (run.seed_particle_rng). t (the time at the sample) is not used.
        """
        return self.detector.hit_pixels(x, y, z, vx, vy, vz, rng)

    def image_in_sample_frame(self, image: npt.NDArray, scale_factor: Optional[float] = None):
        """
        A measured detector image [ix, iy] of the single panel (as read, nexus_reader.read_nexus_raw) in the form of
        the detector-image analyses: (counts, Poisson errors) rotated into the sample frame, and the Q edges
        (q_y, q_z) of the pixels at the selected wavelength (get_q_pixel_limits). scale_factor multiplies counts and
        errors.
        """
        hist = np.asarray(image, dtype=np.float64)
        expected = (self.detector.pixels_x_nexus, self.detector.pixels_y_nexus)
        if hist.shape != expected:
            raise ValueError(f"The detector image has the shape {hist.shape}, but the instrument detector has {expected} "
                             "pixels (see --instrument_detector_pixels / --nxs_instrument_detector_pixels).")
        error = np.sqrt(hist)
        if scale_factor is not None:
            hist, error = hist * scale_factor, error * scale_factor
        rotate = self.detector.coords.rotate_detector_image
        q_y, q_z = self.get_q_pixel_limits()
        return rotate(hist), rotate(error), q_y, q_z

    def get_q_pixel_limits(self, wavelength: Optional[float] = None) -> Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """
        Q-space bin edges (q_y, q_z) [1/nm] of the detector pixels in the (uninclined)
        BornAgain frame, for plotting and Q-defined masks.

        Each edge is evaluated exactly with calculate_q_from_nexus_positions, along the two
        lines through the point where the unscattered beam hits the detector (so that the
        direct beam is exactly at Q = 0). Using separable 1D edges is an approximation for
        points far from these lines (second order in the scattering angle).

        Parameters
        ----------
        wavelength : Optional[float]
            Wavelength in Angstrom (default: wavelength_selected).
        """
        w = wavelength if wavelength is not None else self.wavelength_selected
        if w is None:
            raise ValueError("get_q_pixel_limits requires a wavelength (none given and wavelength_selected is None).")
        det = self.detector
        coords = det.coords
        L = self.sample_detector_distance

        landing = self.direct_beam_landing_point_nexus(w)
        y_ref, z_ref = coords.apply_sample_orientation_transform(landing[0], landing[1])

        y_edges = np.linspace(det.min_edge_y_bornagain, det.max_edge_y_bornagain, det.pixels_y_bornagain + 1)
        z_edges = np.linspace(det.min_edge_z_bornagain, det.max_edge_z_bornagain, det.pixels_z_bornagain + 1)

        def to_nexus(y_ba, z_ba):
            x_nx, y_nx = coords._apply_inverse_sample_orientation_transform(y_ba, z_ba)
            x_nx, y_nx = np.broadcast_arrays(x_nx, y_nx)
            return np.stack([x_nx, y_nx, np.full_like(x_nx, L, dtype=np.float64)], axis=-1)

        q_y = self.calculate_q_from_nexus_positions(to_nexus(y_edges, np.full_like(y_edges, z_ref)), w)[:, 1]
        q_z = self.calculate_q_from_nexus_positions(to_nexus(np.full_like(z_edges, y_ref), z_edges), w)[:, 2]
        return q_y, q_z

    def get_detector_angle_maximum(self) -> Tuple[float, float, float, float]:
        """
        Calculate maximum opening angles of the detector.

        Returns
        -------
        Tuple[float, float, float, float]
            (horiz_min, horiz_max, vert_min, vert_max)
        """
        return self.detector.get_detector_angle_maximum(self.sample_detector_distance)

    def get_masked_angle_range(self, mask: npt.NDArray[np.bool_], factor: float = 1.0) -> Tuple[float, float, float, float]:
        """
        Calculate angular range for masked pixels.

        Parameters
        ----------
        mask : ndarray
            Boolean mask.
        factor : float, optional
            Margin factor (default 1.0).

        Returns
        -------
        Tuple[float, float, float, float]
            (horiz_min, horiz_max, vert_min, vert_max)
        """
        return self.detector.get_masked_angle_range(self.sample_detector_distance, mask, factor=factor)