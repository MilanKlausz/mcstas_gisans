.. _fit-tof:

================================================
Fitting time-of-flight data (--wavelength_slice)
================================================

Part of the :doc:`fitting_guide`.

For a TOF instrument the measurement and the simulation are compared in
wavelength slices, given with ``--wavelength_slice MIN MAX`` [Å] (required; it
can be given several times). The sample model is the same at all wavelengths,
so every slice is evaluated with the same parameter set from one simulation,
and the loss is the sum of the losses of the slices (each also reported, with
the suffix ``_slice<n>`` in the summaries, when there are several).

Both sides go through the same reduction:

- The wavelength of a TOF bin of a pixel is :math:`\lambda = h t / (m (L_1 + L_2))`
  at the bin centre :math:`t`, with :math:`L_1` the nominal source-sample
  distance of the instrument (``--instrument_nominal_source_sample_distance``)
  and :math:`L_2` the sample-pixel distance. The TOF of the simulated neutrons
  start at the McStas source and those of a raw measurement at the source pulse
  (e.g. the proton pulse at ISIS), so no T0 correction may be applied to the
  simulation: ``--no_t0_correction`` is required (or ``--t0_fixed`` for a known
  offset). The same :math:`L_1` is used for both sides (for SANS2D the McStas
  path 19.2625 m; the 19.281 m of the Mantid instrument definition would shift
  the measured wavelengths by 0.06%).
- The TOF bins whose centre wavelength is in the slice are converted to
  :math:`(Q_y, Q_z)` at the pixel centre with that wavelength (incident angle,
  sample orientation, detector offset and gravity as for monochromatic data)
  and summed into the Q grid of the slice, as the standard time-of-flight
  reductions do (Mantid ``Qxy``, ESS ``esssans``): by default uniform bins as
  wide as one detector pixel at the centre wavelength of the slice, aligned at
  multiples of the bin width and covering the whole detector at every
  wavelength of the slice, so no (pixel, TOF bin) is lost;
  ``--qy_bins``/``--qz_bins`` give an explicit grid for all slices (cells
  outside it are not used, and their number is printed). The ``--mask_*``
  options, the :math:`Q_z` band and the plots work on this grid. Q bins that
  receive no (pixel, TOF bin) of the slice are left out.
- The simulation histograms the detected neutrons in the TOF bins of the
  measurement per pixel, and these histograms go through the same conversion.
  The MCPL input is filtered with the TOF range of the slices over
  :math:`L_1`, widened by 10% (or ``--input_tof_limits``/``--no_mcpl_filtering``),
  and after the preconditioning only the neutrons that can be detected in a
  TOF bin of a slice are simulated.
- The flat background (``--background``, ``--fit_background``) is in counts per
  detector pixel over the slice, spread over the TOF bins of the slice of each
  pixel in proportion to their widths (a background constant in time) and
  converted to Q in the same way. ``--fit_background`` fits it for every slice.

The ``--mask_*`` options in Q apply to every slice alike, although the specular
reflection moves in :math:`Q_z = 2 k \sin\alpha` with the wavelength. Regions that
follow it are given by the exit angle relative to the specular direction:
``--mask_exit_angle_band LOW HIGH`` [deg] keeps only the pixels whose exit angle
has :math:`\text{LOW} \le \alpha_f - \alpha \le \text{HIGH}`, and
``--band_exit_angle LOW HIGH`` defines the band of the 1D profile in the same
way (:ref:`fit-1d-profile`). The band is a selection of detector pixels: in every slice,
the exit angle of each pixel centre is calculated at the centre wavelength of
the slice (the exit angle of the Q conversion, with its gravity correction), and
all TOF bins of the slice use the same pixels, for the measurement, the
simulation and the background alike. A Q bin of the slice can also receive
other pixels at other wavelengths of the slice; only the counts of the selected
pixels are compared. Without gravity the exit angle of a pixel does not depend
on the wavelength; with gravity it rises with the wavelength by the drop over
the sample-detector distance divided by that distance (0.03° at 12 Å over 12 m),
so the band moves down the detector from slice to slice by this much, and
within a wide slice the specular can move by a fraction of it (narrower slices
reduce this). For example, one tube (8.1 mm at 12 m: 0.0387°) below to six tubes
above the specular, without the specular core and its Qy wings:

.. code-block:: bash

   --mask_exit_angle_band -0.0387 0.232 --band_exit_angle -0.0387 0.232 --mask_qy_range -0.03 0.03

``--intensity_factor`` is one calibration for all wavelengths.
``--intensity_factor_spectrum FILE`` adds a wavelength-dependent one: a text
file with two columns, wavelength [Å] and factor (lines starting with ``#`` are
comments), covering the wavelength slices. The simulated count of every
(pixel, TOF bin) is multiplied by the factor interpolated linearly at its
wavelength (the squared Monte Carlo weights by its square), in addition to
``--intensity_factor``. It corrects the spectrum of the simulated beam with a
direct-beam measurement:

1. Measure the direct beam (no sample, same slits; attenuated if needed) and
   simulate it with the same McStas beam, i.e. the same instrument file and
   MCPL plane, and the sample replaced by nothing, so that the beam reaches the
   detector.
2. Histogram both in the same wavelength bins, the measured and the simulated
   wavelengths both from the TOF over :math:`L_1 + L_2` as in the slices (e.g.
   bins of 0.05 Å, summed over the detector or the beam spot).
3. Scale the simulation to the measurement time or proton charge of the direct-
   beam run (and the measured counts by any attenuator transmission), and write
   the ratio measured / simulated per bin, smoothed over a few bins where the
   statistics are poor, as the file.

The factor then absorbs the spectrum and normalisation differences between the
McStas beam and the real one; ``--intensity_factor`` stays the normalisation of
the McStas weights to the measurement (e.g. its proton charge).

``--png`` saves a
comparison plot per slice (the slices after the first with the suffix
``_slice<n>``), ``--mask_view`` a mask plot per slice, and the scans save the
simulated Q histogram of every slice (``.npz``, readable by ``mg_plot``).

Measured data: raw ISIS SANS2D NeXus files are read (the rear tube detector,
recognised by ``raw_data_1/beamline`` or with ``--nxs_format isis_sans2d``), and
CSNS VSANS files (the TOF histograms of the detector modules, recognised by
``csns/instrument`` or with ``--nxs_format csns``; with ``--instrument csns_vsans``
the two D3 banks ``module31`` and ``module32`` are read and placed by their pixel
numbers, see :doc:`instrument_definition`). For CSNS frame skipping give the
recorded window with ``--tof_frame_period 80 --tof_frame_start 16.733``.
For example, run 60998 (100 nm silica on silicon, 0.328°) in the slice
6.5–7.5 Å, with a McStas beam of the measurement:

.. code-block:: bash

   mg_fit test_events.mcpl.gz --nxs SANS2D00060998.nxs --experiment_time 17257 --fit_background \
     --instrument sans2d --no_t0_correction --wavelength_slice 6.5 7.5 --intensity_factor 47.121 \
     --alpha 0.328 --sample_orientation 1 \
     --model silica_100nm_air --sample_arguments "latticeParameter=114;interferenceRange=5;positionVariance=20;defectAbundance=0.0" \
     --sample_size_x 0.08 --sample_size_y 0.06 --allow_sample_miss --specular specular_simulation \
     --mask_qy_min_cut -0.2 --mask_qy_max_cut 0.2 --mask_qz_min_cut 0.0937 --mask_qz_max_cut 0.1119 \
     --mask_exclude_q_box -0.025 0.025 0.0937 0.1119 --q_min 0.0937 --q_max 0.1119 \
     --simulate_mask_angle_range --scan radius 51

``mg_plot`` reads the same raw file as event data (the detection events, each with
its own TOF) and reduces it like the simulated TOF events, so a measured
wavelength slice can be shown next to a simulation of the same geometry:

.. code-block:: bash

   mg_plot --nxs SANS2D00060998.nxs --nxs_label measured --filename simulation.h5 --label simulated \
     --experiment_time 511931 --wavelength_slice 6.5 7.5 --split_view --png

(the simulation's McStas weights are rates per µA, so ``--experiment_time`` is
the proton charge in µA·s: 142.2 µAh = 511931 µA·s; the instrument
configuration of the measurement is that of the simulation file, or
``--instrument sans2d --alpha ... --sample_orientation 1`` without one).
The Q bins of a slice are by default those of ``mg_fit``: uniform bins one
pixel wide at the centre wavelength of the slice, covering the whole detector
at every wavelength of the slice, the same for the measurement and the
simulation (``--qy_bins``/``--qz_bins`` choose others; events outside them are
not shown).
