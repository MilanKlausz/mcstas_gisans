=====================================================
Replicating a Measurement: End-to-End Calibration
=====================================================

This guide walks through the practical, step-by-step procedure for reproducing a
real GISANS measurement with this framework: calibrating the simulated detector
geometry and intensity scale against a **direct beam measurement**, then reusing
that calibration for the actual sample simulation (or fit). It ties together the
individual tools already described in :doc:`mcstas_preparation` and
:doc:`main_workflow` into a single recommended workflow.

The procedure assumes you have (or can obtain) a **direct beam NeXus measurement**
taken with the same instrument configuration (slits, wavelength, detector distance)
as your sample measurement, but without a sample in the beam.

The example values on this page come from the D22 measurement of silica nanoparticles on silicon included in the repository (``data/paper``, the data of the mcstas_gisans paper, see :doc:`cite`): the direct beam
``data/paper/d22_measurement/073162.nxs`` and the sample measurement ``073174.nxs``, with the McStas output
``data/paper/mcstas_output/d22_1e9/test_events.mcpl.gz``. That sample is vertical with its surface normal
pointing left (``--sample_orientation 2``). The commands below use these files and the values found for them; for
your own measurement, replace the files, the orientation, the incident angle and the values. In this example, one
McStas simulation (with the slits of the measurement) serves both the direct beam and the sample simulations.

0. McStas simulation matching the measurement
----------------------------------------------

Run (or reuse) a McStas simulation of the instrument configured with the same
settings used during the real measurement — most importantly the **slit
openings**, since these determine the beam divergence and footprint. The
instrument model must end in an ``MCPL_output``/``MCPL_output_noacc`` component
placed at the sample position, so its output can be used as the neutron source
for the BornAgain simulation. See :doc:`mcstas_preparation` for the details and
requirements of this component.

You will typically want two McStas runs (or one run reused for both): one
matching the direct beam measurement's configuration, and one matching the
sample measurement's configuration — they only need to differ if the
instrument settings themselves differ between the two measurements (e.g. some
facilities close down slits for a direct beam measurement to avoid saturating
the detector).

1. Finding the detector offset (``mg_beam_centre_correction``)
----------------------------------------------------------------

Real instruments are rarely perfectly aligned: the direct beam does not
necessarily hit the pixel that the nominal instrument geometry predicts. The
``mg_beam_centre_correction`` utility computes the detector offset from the
direct beam **NeXus measurement** alone (no simulation is required for this
step):

.. code-block:: bash

   mg_beam_centre_correction data/paper/d22_measurement/073162.nxs --instrument d22 --wavelength 6.0 --sample_orientation 2

The offset is the position of the detector centre relative to the undeflected
beam axis through the sample. It is computed in real space: the tool takes the
intensity centroid of the measured direct beam and places it where the
unscattered beam must land — the beam axis (tilted by ``--beam_angle``)
lowered by the gravity drop at ``--wavelength``. It therefore requires:

- the target instrument (``--instrument``, default ``d22``) to already be
  described in ``instrument_defaults.py``,
- the wavelength of the direct-beam measurement (``--wavelength``, default
  6.0 Å; it enters only through the gravity drop), and
- the beam angle, if the incident beam is not along the nominal axis
  (``--beam_angle`` in degrees, positive towards the sample surface normal, in
  the plane of incidence of the ``--sample_orientation`` used). Use the same value in ``mg_run``.

The offset does not depend on the sample orientation, so one direct-beam
measurement serves horizontal and vertical samples alike. The tool prints it,
e.g.:

.. code-block:: text

   Calculated centre_offset [m]:  [X, Y]

(for the example direct beam ``073162.nxs`` at 6 Å: ``[0.290838, -0.016061]``;
the 0.29 m matches the 300 mm sideways detector translation recorded in that measurement).

Keep this ``[X, Y]`` value — it is reused, unchanged, in steps 3 and 4 below as
``--instrument_detector_centre_offset X Y``. With ``--json centre.json`` the tool also writes it to a file with the
settings, the geometry and the input files it came from; ``--instrument_detector_centre_offset centre.json`` then uses
exactly these numbers, the file tells later where they came from, and ``mg_run``, ``mg_fit`` and ``mg_plot`` warn if
the run's geometry differs from the one the offset was found with (instrument, beam angle with the sample orientation,
sample-detector distance, detector size and pixels): the offset is then not the right one. With it, the measured direct beam
is exactly at Q = 0 and a simulated direct beam lands on the measured one (see
:ref:`q_convention` in :doc:`technical_details`). The centroid is computed
in a rectangle around the beam, so that scattered background elsewhere on the
detector does not bias it. The search starts at the maximum of the
3×3-median-filtered image (a single hot pixel cannot capture it), and the
rectangle is re-centred on its centroid until it settles; by default its
half-sizes are three RMS widths of the beam on each detector axis, measured
together with the centre (for a rectangular beam of width :math:`W` this is
:math:`0.87\,W`, so the whole beam is inside). The window used is printed with
the option that sets it, ``--beam_window HALF_X HALF_Y`` (m). A warning is
printed if a window reaches the detector edge while counts lie there, i.e.
if the spot is probably cut off.

**Detectors of banks and time-of-flight files.** For a time-of-flight direct beam (a CSNS VSANS file, or a raw ISIS
SANS2D file; recognised automatically, or ``--nxs_format csns`` / ``isis_sans2d``) and for every detector made of
banks (e.g. the two D3 banks of ``csns_vsans``), the tool reads the counts by their pixel numbers and works on the
pixel centres in the lab frame instead of an image grid: the same windowed centroid (the search starts at the
maximum of the 3×3-median-filtered counts of each bank), and the landing point of the unscattered beam at the
count-weighted :math:`\sqrt{\langle\lambda^2\rangle}` of the spot. The gravity drop is proportional to
:math:`\lambda^2`, so this is exactly where the centroid of a spot made of all wavelengths of the slice lands. By
default one slice over all TOF bins is used; ``--wavelength_slice MIN MAX`` (repeatable) gives one offset per slice,
and the result is their mean (their spread is a consistency check of the gravity drop and the distances):

.. code-block:: bash

   mg_beam_centre_correction RUN0031106/detector.nxs --instrument csns_vsans --sample_orientation 2 \
     --wavelength_slice 3 5 --wavelength_slice 5 8 --json centre.json

With coarse pixels the centroid of the measurement alone is biased by a few per cent of the pixel pitch when the beam
is not much wider than a pixel, and a spot that reaches a bank edge or the gap between banks (a warning is printed) is
biased further. ``--mcpl`` removes both: the McStas direct beam is simulated per pixel with the TOF wavelength of each
neutron, in the same slices and windows, and the offset is moved until the simulated spot falls where the measured
one does (``simulation-matched offset``, iterated: for a beam narrower than a pixel the simulated centroid changes in
steps). The simulated and the measured spot have the same pixels, gaps and edges, so their difference is free of
these biases; it assumes that the McStas beam has the right direction. For time-of-flight data it also includes the
droop of the incident beam: after a long collimation the neutrons reach the sample already falling, more at long
wavelengths, which the landing point of the measurement alone does not know (CSNS VSANS, 12.75 m: the offsets of the
slices then rise with the wavelength, about 2 mm between 3 and 8 Å in a simulated test, and their mean is 1.2 mm
high; with ``--mcpl`` 0.07 mm). A spread of the slice offsets well above the statistical scatter is the sign. ``--sample_nxs`` and ``--profile_resolutions``
need a 2D image of a single panel.

**Cross-checks in the same command (recommended).** Given the MCPL file of the
direct-beam McStas simulation (``--mcpl``), the tool ray-traces the McStas beam
with the found offset — exactly like a ``mg_run`` direct-beam simulation, but
within seconds — and reports the centroid residual between the simulated and
the measured beam, the spot widths, the MCPL beam angle and mean wavelength
(against ``--beam_angle``/``--wavelength``), and, with ``--experiment_time``,
the intensity factor of step 2. ``--figure png|pdf|show`` draws the two beams
and their profiles. A residual above half a pixel is reported with the offset
that would make the simulation match; it points at the McStas beam (direction,
position, slits), the beam angle or the wavelength — the offset printed first
always describes the measurement. Given a sample measurement at the same
wavelength (``--sample_nxs``), the real incident angle is measured from the
distance :math:`s` between the specular spot and the direct beam,
:math:`\alpha = \tfrac{1}{2}\arctan(s/L)` (both beams have the same wavelength
and flight path, so the gravity drop cancels), and compared with ``--alpha``.
The specular position is the intensity centroid in a rectangle aligned with
the sample normal, re-centred on its own centroid until it settles. By default
it has the size of the direct-beam window across the normal and 1.5 times it
along the normal (a flat sample images the direct beam, slightly broadened);
``--specular_window HALF_ALONG HALF_ACROSS`` (m) sets it (the size used is
printed). The window has to hold the whole spot: the specular of a wide beam is
flat-topped, and a window around its brightest pixels alone is biased (by up to
one pixel for a wide beam). With ``--alpha`` the search starts near the
expected position :math:`L\tan(2\alpha)`, otherwise at the brightest spot
beyond the direct beam along the normal. The measured angle assumes the nominal
sample-detector distance :math:`L`: the specular fixes :math:`L\tan(2\alpha)`,
so a distance error cannot be told apart from an angle error. With
``--figure``, a second figure (``<savename>_incident_angle``) shows the direct
beam and the sample image with the found centres and both windows:

.. code-block:: bash

   mg_beam_centre_correction data/paper/d22_measurement/073162.nxs --instrument d22 --wavelength 6.0 --sample_orientation 2 \
     --mcpl data/paper/mcstas_output/d22_1e9/test_events.mcpl.gz --experiment_time 60 --figure png \
     --sample_nxs data/paper/d22_measurement/073174.nxs --alpha 0.24

For the example data this gives a residual of 0.02 pixel, an intensity factor of 0.2107, and a measured incident
angle of 0.235° for the nominal 0.24°.

2. Direct beam simulation and the intensity factor
-----------------------------------------------------

McStas and BornAgain simulations are normalized to an absolute neutron rate
(neutrons/second), which generally does not match the real measured count
rate — real detectors have finite efficiency, and the McStas instrument model
is itself only an approximation of the real instrument. This mismatch is
compensated with a single flat scaling factor, ``--intensity_factor``, applied
to ``mg_run``.

First, run the direct beam simulation itself. Since there is no sample to
scatter off in a direct beam measurement, use ``--sample_size_x 0.0
--sample_size_y 0.0`` together with ``--allow_sample_miss`` so the neutrons
propagate straight through to the detector, and apply the detector offset
found in step 1:

.. code-block:: bash

   mg_run data/paper/mcstas_output/d22_1e9/test_events.mcpl.gz --instrument d22 --wavelength_selected 6.0 \
     --sample_size_x 0.0 --sample_size_y 0.0 --allow_sample_miss \
     --instrument_detector_centre_offset 0.290838 -0.016061 --sample_orientation 2 \
     --savename direct_beam_sim

This should already produce a beam spot at the correct position (thanks to the
step 1 offset) when overlaid on the measurement, but at the wrong (McStas-normalized)
intensity. Compare the two directly with ``--verbose``, which prints the summed
intensity of both datasets:

.. code-block:: bash

   mg_plot --filename direct_beam_sim.h5 --nxs data/paper/d22_measurement/073162.nxs --overlay --verbose

The intensity factor can then be calculated directly, without any further
simulation, from three numbers:

.. code-block:: text

   intensity_factor = (NXS sum intensity / NXS measurement time [s]) / MCPL sum intensity

- **NXS sum intensity** and **NXS measurement time**: the total measured counts
  and real duration of the direct beam measurement. The sum is printed by the
  ``mg_plot --verbose`` command above (or read directly from the NeXus file);
  the duration is the real measurement time in seconds (from your experiment
  log, or the NeXus file's own ``duration``/``time`` field — ``mg_plot``/``mg_fit``
  will print a warning if the ``--experiment_time`` you give them later
  disagrees with this field by more than 1%).
- **MCPL sum intensity**: the simulated rate (neutrons/second, since McStas
  normalizes source output to one second) at the sample position, i.e. the
  ``sum(weights)`` reported by:

  .. code-block:: bash

     pymcpltool --stats data/paper/mcstas_output/d22_1e9/test_events.mcpl.gz

  This equals the simulated intensity at the detector, since (absent detector
  efficiency modeling) every neutron reaching the sample position in a direct
  beam simulation also reaches the detector.

For the example data, the 60 second direct beam measurement recorded 120538 total counts, and
``pymcpltool --stats`` on the corresponding MCPL file reported ``sum(weights):
9533.86``, giving:

.. code-block:: text

   intensity_factor = 120538 / 60 / 9533.86 = 0.2107

See ``examples/paper/README.md`` for the full worked commands.

.. note::
   For **TOF instruments**, ``mg_run`` filters the MCPL file by TOF before
   applying ``--intensity_factor`` (``--wavelength`` / ``--input_tof_limits``), so
   ``pymcpltool``'s whole-file ``sum(weights)`` is only an approximation of the
   quantity actually normalized. The formula above is exact for non-TOF
   instruments (e.g. D22) where no such filtering applies; for TOF instruments,
   treat the result as a starting guess and refine it visually in step 3.

3. Confirming the intensity factor
-------------------------------------

Re-run the direct beam simulation with the calculated ``--intensity_factor``,
and this time upscale the plot comparison to the real measurement time with
``--experiment_time``:

.. code-block:: bash

   mg_run data/paper/mcstas_output/d22_1e9/test_events.mcpl.gz --instrument d22 --wavelength_selected 6.0 \
     --sample_size_x 0.0 --sample_size_y 0.0 --allow_sample_miss \
     --instrument_detector_centre_offset 0.290838 -0.016061 --intensity_factor 0.2107 \
     --sample_orientation 2 --savename direct_beam_sim

   mg_plot --filename direct_beam_sim.h5 --nxs data/paper/d22_measurement/073162.nxs --overlay --experiment_time 60

This should now show good agreement in both beam position and total intensity.
If it does not, revisit the offset (step 1) and/or the intensity factor
inputs (step 2) before proceeding.

When comparing the **width** of the measured and simulated direct beams, compare
the profiles or their RMS widths, not the FWHM: a beam a few detector columns wide
gives a stepped profile whose FWHM jumps with the column boundaries (a D22 beam
had a measured FWHM of 35 mm against 58 mm simulated, but RMS widths of 20.7 and
21.1 mm, i.e. the same beam). ``mg_beam_centre_correction --mcpl <file> --figure
png --profile_resolutions 0.004 0.0075 0.012`` draws the measured and simulated
profiles with several detector resolutions (FWHM along the tubes, [m]); for D22
four direct beams gave about 7 mm (the default of the ``d22`` instrument). The far
tail of the measured profiles (1e-3 to 1e-4 of the peak, 15-30 mm beyond the beam
edge) is a property of the detector that a Gaussian resolution does not reproduce.

4. Simulating the actual sample
-----------------------------------

With the detector offset and intensity factor calibrated, run the sample
simulation itself, adding the sample model, its size and its incident angle
(``--alpha``):

.. code-block:: bash

   mg_run data/paper/mcstas_output/d22_1e9/test_events.mcpl.gz --instrument d22 --wavelength_selected 6.0 \
     --model silica_100nm_air --sample_arguments "radius=51;interferenceRange=5;latticeParameter=114" \
     --sample_size_y 0.06 --sample_size_x 0.08 --allow_sample_miss --alpha 0.24 \
     --instrument_detector_centre_offset 0.290838 -0.016061 --intensity_factor 0.2107 \
     --sample_orientation 2 --specular specular_simulation --savename sample_sim

   mg_plot --filename sample_sim.h5 --nxs data/paper/d22_measurement/073174.nxs --overlay \
     --experiment_time 10800 --background 1.6 --qz_band 0.072 0.102

This is the comparison of :doc:`quickstart` (step 5), which shows the resulting figure.

With ``--split_view`` instead of ``--overlay``, the measurement and the
simulation share one 2D map: the measurement for Qy < 0 and the simulation for
Qy > 0, on a common colour scale.

Two samples measured together (e.g. the two samples of a joint fit, see
:doc:`fitting_guide`) can be shown in one figure: the measurement of the second
sample with ``--nxs2`` (several files of one sample are summed) and two
simulation files, the first for ``--nxs`` and the second for ``--nxs2``. With
``--split_view`` the top row holds one split map per sample, and the bottom row,
spanning the figure, the Qy profiles of the Qz band of all four datasets:

.. code-block:: bash

   mg_plot --nxs sample1.nxs --nxs2 sample2.nxs --filename sample1_sim.h5 sample2_sim.h5 \
     --sample_labels "high pressure" "low pressure" --experiment_time 3600 \
     --background 1.7 --background2 1.3 --qz_band 0.15 0.17 --split_view --png

``--background2`` and ``--experiment_time2`` are those of the second sample (by
default the values of the first); each measurement is interpreted with the
instrument configuration of its own simulation file. Without ``--split_view``
the measured and the simulated maps of each sample are shown separately, in two
rows above the profiles (the layout of the joint-fit comparison plots of
``mg_fit``).

Like ``mg_beam_centre_correction``, ``mg_run`` defaults the beam angle to
``0.0`` (or whatever is configured for the instrument in
``instrument_defaults.py``) unless overridden with ``--instrument_beam_angle``
— use the same value here as in step 1, for consistency with the detector
offset calculated there. The beam angle must describe the mean direction of the
simulated (MCPL) beam at the sample. ``mg_run`` prints an independent estimate
of it from the MCPL particle velocities, purely as a sanity check: it is never
used as the actual value, but a printed ``WARNING`` (disagreement with the value
actually used by more than 0.05°) is worth investigating — it usually means a
forgotten/wrong ``--instrument_beam_angle``, or an MCPL file that does not
match the intended measurement.

5. Unknown sample parameters: fitting instead of a single comparison
-------------------------------------------------------------------------

If the sample's parameters (particle size, lattice spacing, etc.) are not
already known well enough for a single simulation to match the measurement,
use ``mg_fit`` in place of the manual ``mg_run``/``mg_plot`` comparison in
step 4, passing through the same offset/intensity-factor/orientation options:

5a. Build and check a mask
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Regions such as the specular peak and direct beam typically need to be excluded
from the fit, since they would otherwise dominate the loss and drown out the
diffuse scattering signal of interest. Build a mask with the ``--mask_*``
options and confirm it visually with ``--mask_view`` before committing to a
full fit — this renders the raw vs. masked measurement and exits immediately,
without running any simulation:

.. code-block:: bash

   mg_fit --nxs data/paper/d22_measurement/073174.nxs --instrument d22 --wavelength_selected 6.0 \
     --alpha 0.24 --sample_orientation 2 --instrument_detector_centre_offset 0.290838 -0.016061 \
     --mask_qz_min_cut 0.14 --mask_view

This masks everything below :math:`Q_z = 0.14\,\mathrm{nm}^{-1}` (the transmitted beam, the specular reflection
and the Yoneda region). The mask is defined in Q, so the preview needs the same wavelength, incident angle,
orientation and detector offset as the fit itself.

5b. Run the fit
~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   mg_fit data/paper/mcstas_output/d22_1e9/test_events.mcpl.gz --nxs data/paper/d22_measurement/073174.nxs --instrument d22 --wavelength_selected 6.0 \
     --model silica_100nm_air --sample_arguments "interferenceRange=5" \
     --sample_size_y 0.06 --sample_size_x 0.08 --allow_sample_miss --alpha 0.24 \
     --instrument_detector_centre_offset 0.290838 -0.016061 --intensity_factor 0.2107 \
     --sample_orientation 2 --experiment_time 10800 --fit_background \
     --specular specular_simulation --mask_qz_min_cut 0.14 \
     --fit radius 51 45 57 --fit latticeParameter 114 100 130 \
     --max_evals 20 --output_dir fit_example

See :doc:`fitting_guide` for choosing masks, optimizers and loss functions, judging
the result, and this fit in detail (:ref:`fit-example`), and :ref:`joint-fitting`
in :doc:`main_workflow`.
