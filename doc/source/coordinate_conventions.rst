=======================
Coordinate conventions
=======================

All frames, angles and signs used by ``mcstas_gisans`` in one place. The reduction geometry (detection point and
wavelength to angles and Q) is implemented once, in ``mcstas_gisans.gisans_graph`` (a scipp coordinate-transformation
graph on top of scippneutron's beamline graph); everything below is what that module computes.

Lab frame (NeXus / McStas)
--------------------------
- :math:`z` along the nominal beam axis (from the source to the sample), :math:`y` up, :math:`x` horizontal and to
  the left when looking along the beam (right-handed).
- Origin at the sample. Detector pixel positions (``position``, ``x/y/z_pixel_offset`` of the TOF event files) are
  pixel centres in this frame, including the detector offset (``--instrument_detector_centre_offset``: the detector
  centre relative to the undeflected beam axis).
- Gravity points along :math:`-y` (9.80665 m/s²).
- Detector images ``[ix, iy]``: ``ix`` increases along :math:`+x`, ``iy`` along :math:`+y`; flat pixel numbers are
  ``ix * pixels_y + iy`` (``detector_number`` of the event data).

Sample orientation, incident angle and beam angle
-------------------------------------------------
The sample is described by its surface normal; the integer ``--sample_orientation`` codes are shortcuts for it:

=====  ==============================================  ==========================================
code   surface normal (for :math:`\alpha = 0`)          typical sample
=====  ==============================================  ==========================================
0      :math:`-x` (the reflected beam goes right)       vertical sample
1      :math:`+y` (the reflected beam goes up)          horizontal sample, e.g. a liquid surface
2      :math:`+x` (the reflected beam goes left)        vertical sample
=====  ==============================================  ==========================================

Any other direction perpendicular to the beam is given as a vector with ``--sample_normal X Y Z`` (``mg_run``,
``mg_fit``, ``mg_plot``), e.g. ``--sample_normal 1 1 0`` for a sample rotated by 45° about the beam; the codes are the
vectors ``-1 0 0``, ``0 1 0`` and ``1 0 0``. The normal is that of the uninclined sample (:math:`z = 0`); the sample is
inclined by :math:`\alpha` + beam angle about the axis normal × beam. Internally the lab → sample frame transformation is
one rotation built from this normal and the inclination (``coordinates.CoordinateTransform``); for the codes it reduces
to exact swaps and sign changes. A normal that is not along :math:`x` or :math:`y` has no pixel grid in the sample
frame, so it works with the per-pixel analyses (event output, TOF wavelength slices), not with the detector-image
analyses (monochromatic fits and plots), which stop with an error.

- ``--instrument_beam_angle`` (deg): the angle of the incident beam above the nominal beam axis, in the plane of
  incidence, positive towards the surface normal. D22 uses -0.44 (the beam falls towards a horizontal liquid surface).
- ``--alpha`` (deg): the incident angle :math:`\alpha_i` between the incident beam and the sample surface. The
  sample surface is inclined by :math:`\alpha + \text{beam angle}` with respect to the nominal axis; a horizontal
  liquid surface hit by the D22 beam has :math:`\alpha = 0.44` and beam angle :math:`-0.44`.
- The incident direction :math:`\hat{\mathbf u}_\mathrm{in}` is the straight beam direction at the sample (no
  gravity term), the same for every wavelength.

Sample frame and Q
------------------
- :math:`\hat{\mathbf e}_z` = the surface normal, :math:`\hat{\mathbf e}_x` = the incident beam projected on the
  surface, :math:`\hat{\mathbf e}_y = \hat{\mathbf e}_z \times \hat{\mathbf e}_x`. This is BornAgain's sample frame.
- :math:`\mathbf Q = k(\hat{\mathbf u}_\mathrm{out} - \hat{\mathbf u}_\mathrm{in})`, :math:`k = 2\pi/\lambda`, with
  :math:`\hat{\mathbf u}_\mathrm{out}` the launch direction of the detected neutron (the detection point raised
  against gravity by its drop over the flight path, see :ref:`q_convention`); :math:`Q_x, Q_y, Q_z` are its
  components along :math:`\hat{\mathbf e}_x, \hat{\mathbf e}_y, \hat{\mathbf e}_z`. Unit 1/nm in the plots and
  options, 1/Å in scipp data.
- Exit angles: :math:`\alpha_f` above the surface (:math:`\sin\alpha_f = \hat{\mathbf u}_\mathrm{out}\cdot
  \hat{\mathbf e}_z`), :math:`\varphi_f` in the surface plane from the incident direction. Hence
  :math:`Q_z = k(\sin\alpha_f + \sin\alpha_i)`; the specular reflection is at :math:`\alpha_f = \alpha_i`,
  :math:`Q_z = 2k\sin\alpha_i`, and the unscattered beam at :math:`Q = 0`.
- Direction of :math:`+Q_y` on the detector: orientation 1: :math:`+x` (left); orientation 0: :math:`+y` (up);
  orientation 2: :math:`-y` (down). :math:`+Q_z` points away from the sample surface: up for orientation 1, towards
  :math:`-x` for 0 and :math:`+x` for 2.
- Plots always show :math:`Q_y` horizontally and :math:`Q_z` vertically.

Relation to other software
--------------------------
- scippneutron/esssans and Mantid (``Q1D``/``Qxy``) use the same gravity convention (straight incident beam, launch
  direction on the scattered side) and the same lab frame; their 2D SANS :math:`Q_x, Q_y` are lab-frame components
  for a sample perpendicular to the beam, not the GISANS sample frame above.
- The time-of-flight conversion is scippneutron's: :math:`\lambda = h\,t / (m_n (L_1 + L_2))`, with the physical
  constants of scipp (CODATA). :math:`t` is the time since the source pulse (McStas time for simulations, after the
  T0 correction if one is applied); the emission time of the moderator is not subtracted, unless a wavelength lookup
  table is given (``--instrument_wavelength_table``, see :ref:`wavelength lookup tables <wavelength_table_section>`).
- The simulation (``mg_run``) traces the scattered neutrons to the detector plane in BornAgain's sample frame with
  the same orientation transforms (``coordinates.py``); tests check that a simulated ray and the reduction agree
  (``tests/test_physics_invariants.py``, ``tests/test_gisans_graph.py``).
