.. _instrument_definition:

=======================================
Defining an instrument and its detector
=======================================

An instrument is a small set of numbers: the distances, whether it is a time-of-flight instrument, and the detector.
The built-in instruments (``-i d22``, ``sans2d``, ``csns_vsans``, ``skadi``, ``loki``, ``saga``) are defined in
``src/mcstas_gisans/instrument_defaults.py``. For another instrument, or another detector arrangement, write the same
definition into a JSON file and give its path instead of a name:

.. code-block:: bash

   mg_run beam.mcpl.gz -i my_instrument.json --alpha 0.4 ...

The definition is stored in every output file, so ``mg_plot`` and ``mg_fit`` rebuild the same instrument from it.

The instrument
--------------

.. code-block:: javascript

   {
     "name": "my_sans",
     "nominal_source_sample_distance": 23.6,
     "sample_detector_distance": 10.0,
     "tof_instrument": true,
     "detector": { ... }
   }

- ``nominal_source_sample_distance`` [m]: from the source (time zero) to the sample, used to convert the time of
  flight into the wavelength.
- ``sample_detector_distance`` [m]: from the sample to the detector, i.e. to every bank that does not give its own
  distance.
- ``tof_instrument``: ``true`` for time of flight; ``false`` for a monochromatic instrument (``--wavelength_selected``).
- Optional: ``beam_angle`` [deg] (see :doc:`coordinate_conventions`), ``name`` (default: the file name), and the keys
  of the built-in instruments described in ``instrument_defaults.py`` (monitor names, WFM settings, source reference).

All positions use the NeXus/McStas lab frame with the sample at the origin: :math:`x` horizontal (to the left when
looking along the beam), :math:`y` up, :math:`z` along the beam.

The detector
------------

Four forms, from the simplest. Use the first that can describe your detector.

1. One flat panel facing the beam
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: javascript

   "detector": {"size": [1.024, 1.024], "pixels": [128, 256], "resolution": [0.0, 0.007],
                "direct_beam_centre_offset": [0.0, 0.0]}

- ``size`` [m] and ``pixels`` along :math:`x` and :math:`y`; pixel ``ix`` increases along :math:`+x`, ``iy`` along
  :math:`+y`, and the pixel number is ``ix * pixels_y + iy``.
- ``direct_beam_centre_offset`` [m]: the position of the panel centre relative to the undeflected beam axis (also
  ``--instrument_detector_centre_offset``).
- ``resolution`` [m]: FWHM of the position resolution along :math:`x` and :math:`y` (Gaussian).

This form, and only this one, supports the detector-image analyses (monochromatic fits and plots, and
``mg_beam_centre_correction`` of a 2D image). The per-pixel analyses (event output, TOF wavelength slices, and
``mg_beam_centre_correction`` of a TOF file) work with every form.

2. Several panels (banks)
~~~~~~~~~~~~~~~~~~~~~~~~~

List the banks under ``banks``. Every bank takes the keys of form 1 and its ``centre``. Keys given next to ``banks``
are defaults for all banks, and ``direct_beam_centre_offset`` moves the whole detector. This is the CSNS VSANS D3
detector (the built-in ``csns_vsans``): two banks of 64 tubes, in modules of 16 tubes with 2 mm gaps (the layout and
the default beam centre of the CSNS VSANS data-reduction scripts of Taisen Zuo, CSNS):

.. code-block:: javascript

   "detector": {
     "direct_beam_centre_offset": [-0.02445, 0.002],
     "pixels": [64, 250], "pixel_size": [0.0085, 0.004],
     "modules": [4, 1], "module_gap": [0.002, 0.0],
     "resolution": [0.0, 0.008],
     "banks": {
       "module31": {"centre": [-0.2782, 0.0], "first_detector_number": 1311000001},
       "module32": {"centre": [0.2782, 0.0], "first_detector_number": 1321000001}
     }
   }

Keys of a bank:

- ``pixels``, and ``size`` or ``pixel_size`` [m] (the pixel pitch).
- ``centre`` [m]: ``[x, y]`` relative to the detector centre, or ``[x, y, z]`` with :math:`z` the distance of the bank
  from the sample (default ``sample_detector_distance``). Banks at different distances shadow each other: a neutron
  stops in the first bank it reaches.
- ``modules`` and ``module_gap`` [m]: the bank is made of equal modules along :math:`x` and :math:`y`, with gaps
  between them that have no pixels; ``size`` then includes the gaps.
- ``x_pixel_centres`` / ``y_pixel_centres`` [m]: any other layout of one axis, as a list of pixel centres relative to
  the bank centre, with ``pixel_size`` the pixel width.
- ``rotation`` [deg]: rotation of the bank about the vertical axis through its centre (positive turns its normal
  towards :math:`+x`); ``tilt`` [deg]: about its horizontal axis (positive turns its normal upwards).
- ``resolution`` [m]: FWHM along the bank's :math:`x` and :math:`y` axes.
- ``first_detector_number``: the facility's number of the first pixel of the bank (numbers ``first + ix * ny + iy``),
  so that the pixels of measured files can be put in place.

The banks are numbered in the order given. The pixel number of the simulation (the ``detector_number`` of the event
output) runs over all banks: the first bank's pixels, then the second bank's, and so on.

3. Vectors
~~~~~~~~~~

For a bank in any orientation, the form of BornAgain's ``RectangularDetector``: ``origin`` (the bank centre [m],
relative to the sample, not moved by ``direct_beam_centre_offset``), ``x_axis`` and ``y_axis`` (the directions in
which the pixel indices increase; they must be orthogonal), and the pixel keys of form 2:

.. code-block:: javascript

   "banks": {"side": {"origin": [0.8, 0.0, 4.0], "x_axis": [0.8, 0.0, -0.6], "y_axis": [0.0, 1.0, 0.0],
                      "size": [0.5, 1.0], "pixels": [32, 128]}}

4. A NeXus geometry file
~~~~~~~~~~~~~~~~~~~~~~~~

ESS instruments come with NeXus files that hold the detector geometry: ``NXdetector`` groups with
``detector_number``, the pixel offsets ``x/y/z_pixel_offset`` and a ``depends_on`` chain of transformations. Point the
detector at such a file (a path relative to the JSON file is relative to the JSON file):

.. code-block:: javascript

   "detector": {"nexus_geometry": "skadi_geometry.nxs", "nexus_detectors": ["rear_detector"],
                "resolution": [0.0, 0.005]}

Every ``NXdetector`` (or the ones listed in ``nexus_detectors``) with a two-dimensional ``detector_number`` is one
bank. A detector with more dimensions is split into banks over its last two dimensions. The pixels of a bank must form
a flat grid of rows and columns (gaps between modules are allowed); the facility pixel numbers come from
``detector_number``.

.. _detector_efficiency_section:

Detector efficiency (He-3 tubes)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

By default every neutron reaching a pixel is counted. With ``mg_run --detector_efficiency`` (and
``mg_beam_centre_correction --detector_efficiency`` for the intensity factor) every detected neutron is weighted with
the efficiency of the He-3 tube pixel it hits, at its wavelength. The detector needs the key ``he3_efficiency`` (next
to the geometry keys, valid for every bank):

.. code-block:: javascript

   "he3_efficiency": {"pressure_bar": 15.0, "tube_radius": 0.00375, "tube_axis": "y"}

- ``pressure_bar``: the He-3 pressure; ``temperature`` [K] (default 293.15) sets the gas density.
- ``tube_radius`` [m]: the inner radius of the tubes.
- ``tube_axis``: ``"x"`` or ``"y"``, the axis of the panel or bank along the tubes. The tube pitch is the pixel width
  across the tubes (or ``tube_pitch`` [m]) and the pixel length along the tubes is the pixel size along them.
- ``wall_transmission`` (default 1): a wavelength-independent factor for the tube walls or windows.

The model follows the tube-array geometry of Karge, Gilles and Busch, *J. Appl. Cryst.* 50 (2017) 1382: a neutron is
detected in a pixel if the gas of that pixel's part of the tube absorbs it; gas it crosses before (the same tube
before the pixel, the neighbouring tubes) absorbs it first. Every ray from the sample through the tube is traced
exactly, and the efficiency of a pixel is the absorbed fraction of the neutrons aimed at it, averaged over the tube's
cross-section (absorption cross section of He-3: 5333 b at 1.798 Å, proportional to the wavelength). Over the small
angles of a SANS detector the efficiency depends almost only on the wavelength (neighbouring tubes shadow each other
only for rays more oblique than about 20°); for example 0.70 at 2 Å, 0.95 at 6 Å and 0.99 at 11 Å for 15 bar and
3.75 mm. It does not include the strip between the tubes that no tube covers (a constant factor :math:`2r/p`).

The built-in ``d22``, ``sans2d`` and ``csns_vsans`` carry these parameters (from the facility descriptions; see the
comments in ``instrument_defaults.py``). A wavelength-independent intensity factor from a comparison of a simulated
and a measured direct beam absorbs the mean efficiency, but not its wavelength dependence: for time-of-flight data
the option matters, unless the intensity is normalised per wavelength with a measured direct beam
(``--intensity_factor_spectrum``), which carries the same efficiency.

Command line overrides
----------------------

``--instrument_sample_detector_distance``, ``--instrument_detector_centre_offset`` and
``--instrument_detector_resolution`` (for every bank) work with every form. ``--instrument_detector_size`` and
``--instrument_detector_pixels`` change the single panel of form 1 only: change banks in the definition file.
