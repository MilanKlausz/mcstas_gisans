=============
Fitting guide
=============

``mg_fit`` compares simulations with a measured NeXus detector image and adjusts
parameters of the sample model to improve the agreement. Every evaluation is a
complete ``mg_run`` simulation, so a fit costs (number of evaluations) × (one
simulation). This page describes how to prepare, run and judge a fit; the
option reference is in :doc:`cli_reference`.

The guide has four pages: this one (preparing a fit, masks, background, scans, outputs, run time and a worked
example), :doc:`fitting_optimisers` (the optimisers, continuing a fit, batch jobs),
:doc:`fitting_losses` (the loss functions, Monte Carlo noise, the Qy profile of a Qz band) and
:doc:`fitting_tof` (time-of-flight data).

.. _fit-before:

Before fitting
--------------

A fit can only adjust sample parameters. Everything else must already match the
measurement, otherwise the fit compensates instrument errors with wrong sample
parameters. Establish these first, as described in :doc:`replicating_measurements`:

- **Detector offset** (``--instrument_detector_centre_offset X Y``) from the
  direct beam measurement with ``mg_beam_centre_correction``.
- **Intensity factor** (``--intensity_factor``), the ratio of the measured and
  the simulated beam intensity (``mg_beam_centre_correction --mcpl ... --experiment_time ...``).
- **Incident angle** (``--alpha``) and **sample orientation**
  (``--sample_orientation``). The real incident angle can be measured from the
  specular spot with ``mg_beam_centre_correction --sample_nxs ... --alpha ...``.
- **Measurement time** (``--experiment_time``, required): the simulated rates are
  scaled to expected counts over this time. For several ``--nxs`` files (summed)
  it is their total time.
- **Background**: a flat number of counts per pixel added to the simulation,
  either fixed (``--background``) or fitted (``--fit_background``); see
  :ref:`fit-background`.
- **Sample model**: a built-in model or a Python file with a
  ``get_sample(**kwargs)`` function (see :doc:`custom_sample`). Every fitted or
  scanned name must be a keyword argument of ``get_sample``; fixed values are
  given with ``--sample_arguments "name=value;name=value"``.

A single ``mg_run``/``mg_plot`` comparison at the initial parameters is a cheap
way to check all of this before starting a fit.

.. _fit-masking:

Masking
-------

The loss is calculated only over the unmasked pixels. Regions that the sample
model does not describe must be masked, typically the specular reflection and
the transmitted or direct beam: they are orders of magnitude brighter than the
diffuse scattering and would dominate any loss.

- ``--mask_qy_min_cut``/``--mask_qy_max_cut``/``--mask_qz_min_cut``/``--mask_qz_max_cut``:
  disregard everything below/above the given Q value.
- ``--mask_exclude_q_box qy_min qy_max qz_min qz_max`` (repeatable): exclude a
  rectangle; ``--mask_include_q_box`` (repeatable) adds a rectangle back. Exclusions
  are applied first.

The mask is defined in Q, so it depends on the wavelength, incident angle,
orientation and detector offset. Check it without simulating with ``--mask_view``
(pass the same instrument options as for the fit): it shows the measurement with
and without the mask and exits. ``mg_fit`` prints the number of unmasked pixels.

``--simulate_mask_angle_range`` restricts the simulated outgoing angles to those
that can reach unmasked pixels, which makes each evaluation faster when a large
part of the detector is masked. By default (``--simulate_mask_angle_range_factor
auto``) every neutron hitting the sample gets its own window of outgoing
directions: the range enclosing the unmasked pixels, as seen from the sample
centre, shifted by the neutron's incident horizontal direction, its hit point on
the sample and its gravity drop, and widened by 2 sigma of the detector
resolution on every side. The windows of all neutrons have the size of that
range (plus the resolution margins), smaller than a common range containing all
of them (which the beam divergence, the beam spot and the wavelength spread
widen), so the same number of outgoing directions is denser; only rays smeared
into the region from beyond 2 sigma are lost (about 0.01% in the D22 example
of :ref:`fit-example`). The size of the windows and their union
are printed. With a number instead of ``auto`` the range enclosing the unmasked
pixels is scaled by it about its centre and simulated for every neutron; a
warning is printed if it does not contain the union of the windows.

A window (or the scaled range) is a rectangle of directions, but the fit region
often is not: the corners of a T-shaped region, or the hole of an excluded
specular box, are aimed at masked pixels only. These directions are skipped:
before each neutron's BornAgain simulation its rays are traced to the detector
(without the resolution smearing), and the directions whose hit point, widened
by 2 sigma of the detector resolution along each detector axis, touches no
unmasked pixel are masked in the BornAgain detector, which does not compute
them. The unmasked pixels get the same counts as without skipping (only rays
smeared by more than 2 sigma from a skipped direction are missing, as for the
windows), and the masked pixels of the simulated image stay mostly empty. The
skipped fraction is printed after the first evaluation; the time saved depends on
the case: for the band with an excluded specular box of :ref:`fit-example` (a small grid)
30% of the directions are skipped and an evaluation is 1.2 times faster; for a
T-shaped region of a liquid-surface fit (46 x 36 directions) 56% are skipped and
an evaluation is 3.5 times faster (the losses agree to 0.03%).
``--keep_masked_directions`` simulates all directions of the windows, as before.

.. _fit-background:

Background
----------

The measured counts contain a background that the sample model does not
describe: room and instrument background, detector noise, incoherent scattering
(e.g. from a liquid subphase). In a GISANS measurement much of the unmasked
region is at, or close to, the background level, so the background has a large
effect on the loss. If it is set too low, the fit compensates with a pattern
that is too intense. For example, in a D22 measurement of pNIPAM microgels at
the air/D2O interface (not included in the repository), the flat floor was 6.1
counts per pixel (the same far from the pattern, at high :math:`Q_z` and below
the sample horizon, with a Poisson-like spread). A fit with a fixed background
of 1.0 counts per pixel compensated with a pattern about 1.7 times too intense:
re-scored with 6.1, its loss dropped from 6.14 to 4.68 (reduced
:math:`\chi^2` from 8.67 to 3.55).

The background is an expected value, like the simulated counts: it is not
Poisson-sampled, because the counting noise of the measurement is already part
of the loss. Two ways to set it (they cannot be combined):

- ``--background B``: a fixed number of counts per detector pixel over
  ``--experiment_time`` (default 0). It can be estimated as the mean measured
  counts in a region without scattering from the sample, for example below the
  sample horizon or far from the pattern (away from the direct and transmitted
  beam).
- ``--fit_background``: the background is fitted for every evaluation. After
  each simulation, the flat level that minimises ``--loss_function`` over the
  unmasked pixels (with ``--fit_objective 1d`` over the Qy profile of the
  :math:`Q_z` band, :ref:`fit-1d-profile`) is found by a one-dimensional minimisation between 0 and the
  mean measured counts. This needs no extra simulation (milliseconds), and it
  leads to the same optimum as fitting the background as one more parameter.
  The value is printed with every evaluation, written to the ``background``
  column of ``fit_summary.csv``/``scan_summary.csv``, and reported for the best
  evaluation. In joint fits each measurement gets its own background.

The fitted value is conditional on the simulated pattern: where a pattern is
too intense, a lower background reduces the excess, so far from the optimum
the fitted background also absorbs errors of the model. In a fit of the
microgel measurement above, the first evaluations gave 1.1 to 4.1 counts per pixel (the
best of them was the 1.7 times too intense pattern above), and it approaches
the floor of the data only as the pattern improves. Judge the value at the best
fit, and compare it with the measured floor. Two more points:

- Use it with the default ``poisson_deviance``: minimising ``reduced_chi2``
  (whose variance, the expected counts, is in the denominator) overestimates
  the background by about 0.5 counts per pixel (see :ref:`loss-functions`).
- The background is flat. A background that varies across the detector (e.g.
  from the subphase, or from the sample environment) is not described by it;
  mask such regions or keep them in mind when judging the fit.

.. _fit-scan:

Scan first
----------

A scan evaluates listed parameter values without optimisation:

.. code-block:: bash

   mg_fit ... --scan radius 48 50 52 54 --scan latticeParameter 110 114 118

(``radius`` and ``latticeParameter`` are parameters of the built-in
``silica_100nm_air`` model, used in :ref:`fit-example`.)

Repeating ``--scan`` for several parameters evaluates all combinations. The loss
values in ``scan_summary.csv`` (in ``--output_dir``) show how sensitive the loss
is to each parameter and where a fit should start; ``--png`` saves a comparison
plot for every point.

Then fit: the optimisers and how a fit is continued are described in :doc:`fitting_optimisers`, the
loss functions in :doc:`fitting_losses`.

.. _fit-outputs:

Outputs
-------

In ``--output_dir`` (default ``scan_results``):

- ``fit_summary.csv`` / ``scan_summary.csv``: every evaluation with its
  parameters, all loss values (with ``--q_min`` < ``--q_max`` also those of the
  Qy profile, ``..._1d``, :ref:`fit-1d-profile`) and, with ``--fit_background``, the
  fitted background, sorted by the selected loss. In fits it is written after
  every evaluation (in the order made; sorted at the end) and has a ``phase``
  column (``de``, ``polish``, or the local optimiser).
- ``fit_summary.txt`` / ``scan_summary.txt`` (at the end): the readable table of
  the sorted evaluations with the results (best parameters, fitted background)
  and the runtimes, as printed.
- Fits: ``fit_state.json`` (settings, status ``running``, ``interrupted``,
  ``failed`` or ``finished``, one entry per run of the fit with host, slurm job
  and the numbers of retraced and new evaluations, and the result) and
  ``fit_evaluations.jsonl`` (every evaluation with the exact parameter vector of
  the optimiser), used to continue the fit (:ref:`fit-continue`). ``fit_evaluations.jsonl``
  is the fit's own record (appended and synced after every evaluation);
  ``fit_summary.csv`` is its table (one row per evaluation, nothing else, so any
  CSV reader reads it), replaced as a whole after every
  evaluation, so that a fit killed at any moment leaves both complete.
- Fits, at the end of a finished fit: ``best_fit.h5`` (joint fits also
  ``best_fit_s2.h5``; TOF fits ``best_fit.npz`` and ``best_fit_slice<n>.npz``),
  the simulation of the best point. It is simulated once more (one extra
  evaluation; seeded, so its loss is checked against the recorded one and a
  mismatch is reported); ``--no_save_best`` skips it. ``mg_plot --compare_fits
  DIR1 DIR2 ...`` makes the comparison figure of the best points of several fits
  from it: per fit a split view of the full detector (measured | simulated
  expected counts with the fitted background, common colour scale), below them
  the Qy profile of the fit's band with the measured counts, one line of expected
  counts per fit and the fitted Qy bins shaded (joint fits: one such block per
  sample). The measured data, mask, exposure and background are those of the
  fit (rebuilt with ``mg_fit``'s code from the options recorded in
  ``best_fit.h5``), and the recorded loss is reproduced as a check. For final
  figures on a larger grid, simulate the best point with ``mg_run`` and compare
  with ``mg_plot`` as usual.
- With ``--png``: a comparison plot of the measurement and the simulation for
  every evaluation (``fit_eval_<n>_<parameters>.png`` in fits,
  ``sim_<parameters>.png`` in scans). ``--gif`` turns the fit plots into an
  animation. With ``--split_view`` the two 2D maps become one, with the
  measurement for Qy < 0 and the simulation for Qy > 0 on a common colour
  scale.

The summary with the best parameters, the optimizer's status and the run time
is also printed. "Maximum number of function evaluations has been exceeded"
means the budget ran out before the tolerances were met; if the loss was still
decreasing, run the same command again with a larger ``--max_evals`` (and
``--polish_max_evals``) and the fit goes on where it stopped (:ref:`fit-continue`).

.. _fit-run-time:

Run time
--------

The cost of one evaluation grows with the number of MCPL particles and with the
square of ``-n`` (the outgoing directions per axis). ``--sampling`` chooses the
directions for a target noise per pixel (``quick``, the default, ``standard``,
``long``) and takes the (effective) number of neutrons into account, so a larger
MCPL file automatically gets fewer directions per neutron. ``-p`` sets the number of
parallel processes, each with one BornAgain thread unless ``--bornagain_number_of_threads`` is given.
``--simulate_mask_angle_range`` saves time when much of the detector is masked.
On a cluster, ``--cluster_nodes`` spreads every simulation over several nodes of a job with the same results
(about 6.5x faster on 8 nodes; see the DMSC cluster page). With Differential Evolution, ``--de_parallel``
simulates all members of a generation together, which keeps many nodes busy: on LUMI, 16 nodes were 11.7x faster
than one node with it and 7.6x without, and 64 nodes 33x faster (one evaluation at a time does not gain beyond
about 16 nodes). It changes the trial points (scipy's "deferred" instead of "immediate"
updating), so it gives a different, equally valid fit; a fit is continued with the same setting.
A scan with a few points is usually worth more than a long fit from a poor
starting point.

.. _fit-example:

Worked example: silica nanoparticles on silicon (D22)
-----------------------------------------------------

The data of this example are included in the repository (``data/paper``): the
D22 measurement of silica nanoparticles on a silicon substrate in air published
in the mcstas_gisans paper (:doc:`cite`; ``073174.nxs``, 3 hours at 0.24°,
vertical sample with its normal pointing left), and the McStas simulation of
the beam of that measurement. The detector offset and the intensity
factor come from the direct beam measurement ``073162.nxs``
(see :doc:`replicating_measurements`); the region below
:math:`Q_z = 0.14\,\mathrm{nm}^{-1}` (transmitted beam, specular reflection and
Yoneda region) is masked:

.. code-block:: bash

   mg_fit data/paper/mcstas_output/d22_1e9/test_events.mcpl.gz \
     --nxs data/paper/d22_measurement/073174.nxs --experiment_time 10800 --fit_background \
     --instrument d22 --wavelength_selected 6.0 --intensity_factor 0.2107 \
     --alpha 0.24 --sample_orientation 2 --instrument_detector_centre_offset 0.290838 -0.016061 \
     --model silica_100nm_air --sample_arguments "interferenceRange=5" \
     --sample_size_y 0.06 --sample_size_x 0.08 --allow_sample_miss \
     --specular specular_simulation --use_avg_materials \
     --mask_qz_min_cut 0.14 \
     --fit radius 51 45 57 --fit latticeParameter 114 100 130 \
     --max_evals 20 --seed 1 --output_dir fit_example

``mg_fit`` prints the number of unmasked pixels, the chosen outgoing directions
(here the ``quick`` preset) and, for every evaluation, the parameters, the loss
and the fitted background; ``fit_summary.csv`` lists them sorted by the loss.
If the best evaluations differ by less than the Monte Carlo noise of the loss
(repeat the best one with a few ``--seed`` values, :ref:`fit-monte-carlo-noise`), more simulated
statistics (``--sampling standard``) are needed to pin the parameters down more
precisely.
