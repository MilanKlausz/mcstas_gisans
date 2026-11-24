=============================
McStas Instrument Preparation
=============================

.. _mcpl_output_section:

MCPL Output
-----------

The only required modification for an existing McStas instrument model to be usable with this project is the addition of an `MCPL_output <https://mcstas.org/download/components/current/misc/MCPL_output.html>`__ (or `MCPL_output_noacc <https://mcstas.org/download/components/current/misc/MCPL_output_noacc.html>`__) component at the sample position:

.. code-block:: c

   COMPONENT mcpl_out = MCPL_output_noacc(filename="test_events")
   AT (0, 0, 0) RELATIVE SamplePos
   ROTATED (0,0,0) RELATIVE SamplePos

Assuming that there is an `Arm <https://mcstas.org/download/components/current/optics/Arm.html>`__ component at the sample position with the name *SamplePos* aligned with the beam.

For correct propagation of the neutrons, this sample position should be at the centre of the top of the sample. As explained in https://mctools.github.io/mcpl/hooks_mcstas/ :

    *“The coordinates of the stored particle will be relative to the MCPL_output component itself.”*

Hence, by placing the *MCPL_output* component at the centre of the top of the sample, neutron parameters will be expressed with respect to that position, facilitating easy calculation of the incident angles and propagation to the sample surface. Note that neutrons are not propagated to the *MCPL_output* component, so the positions in the MCPL file will reflect the previous component to which the neutrons are propagated, relative to the MCPL_output component's position.

The BornAgain simulation script can handle both horizontal and vertical sample orientations – after a coordinate system rotation explained later. The only thing the user needs to take care of at the McStas simulation stage is that the beam would hit the sample at the sample position.

Note that McStas does not simulate individual physical neutrons. Instead, it simulates statistical representatives of them. This is reflected in the statistical weight assigned to each simulated neutron, which can be greater or less than one. For this reason, these simulated particles are often referred to as neutron rays or neutron events. Therefore, the neutrons stored in an MCPL file can represent either many physical neutrons sharing the same properties, or just a fractional contribution of a single neutron.

Note that the repository also includes a slightly modified *MCPL_output* component definition, ``resources/mcstas_models/MCPL_output_noacc_russian_roulette.comp``. Its additional feature is the possibility to normalise the neutron weights to a certain number (e.g. have “real” neutrons with unit weight) by the Splitting and the Russian Roulette Monte Carlo techniques, enabled with ``intendedWeight`` > 0.001. The SAGA and LoKI models in ``resources/mcstas_models`` use this component with ``intendedWeight=0.0``, which disables the normalisation: it then works like *MCPL_output_noacc*.

.. code-block:: c

   COMPONENT mcpl_out = MCPL_output_noacc_russian_roulette(
       filename="test_events",
       intendedWeight=intendedWeight
   )
   AT (0, 0, 0) RELATIVE SamplePos
   ROTATED (0,0,0) RELATIVE SamplePos

Running McStas in parts
-----------------------

A McStas simulation with many neutrons is often run as several jobs (parts) whose MCPL files are merged
(``mcpltool --merge``). Two things decide whether the merged file is right:

- **Random seeds far apart.** With MPI, McStas seeds each rank with the job's seed plus the rank number, so jobs with
  seeds 1001, 1002, ... (each with many ranks) share almost all of their random number streams: their neutrons are
  largely duplicates, which looks like statistics but is not. Use seeds at least a million apart, e.g.
  ``i * 1000000 + 7`` for part ``i``.
- **Intensity of the merged file.** A McStas source normalises the neutron weights by the number of neutrons of its
  own run, so the weights of every part already sum to the full intensity: N merged parts carry N times the intensity.
  Divide the ``--intensity_factor`` of ``mg_run``/``mg_fit`` by N, and merge only parts with the same number of
  neutrons (``-n``), otherwise the neutrons of the parts have different weights.

Check after merging: the totals of a monitor of the parts differ by about their statistical error (not by the share
of one rank), and the sum of the merged MCPL weights is N times that of one part.

Monitors
--------

Adding `TOFLambda_monitor <https://mcstas.org/download/components/current/monitors/TOFLambda_monitor.html>`__ components to certain parts of the instrument is not strictly necessary, but they can enable simulation options that are based on the output of these monitors. The names of the McStas monitors don’t tend to change often, so instead of providing these monitors as input for all simulations, the names of the monitors have to be defined in the ``instrument_defaults.py`` module (for each instrument separately), so that they can be loaded using the ``mcstas_reader.py`` module by finding the *mccode.sim* file in the same directory as the provided MCPL input file.

.. _sample_position_monitors:

Sample position
~~~~~~~~~~~~~~~

Add a *TOFLambda_monitor* component to the sample position to describe the TOF–wavelength distribution of neutrons in the input MCPL file necessary for TOF filtering in the loading neutrons step.

Provide its name with an **mcpl_monitor_name** field in the ``instrument_defaults.py`` module for the instrument.

.. _source_position_monitors:

Source position
~~~~~~~~~~~~~~~

Add a *TOFLambda_monitor* component to the source position to describe the TOF–wavelength distribution of neutrons for T0 correction.

Provide its name with a **t0_monitor_name** field in the ``instrument_defaults.py`` module for the instrument.

.. _virtual_source_position_monitors:

Virtual source position
~~~~~~~~~~~~~~~~~~~~~~~

Add a *TOFLambda_monitor* component to the virtual source position (between the two relevant choppers) to describe the TOF–wavelength distribution of neutrons for T0 correction when using Wavelength Frame Multiplication (WFM) mode.

Provide its name with a **wfm_t0_monitor_name** field in the ``instrument_defaults.py`` module for the instrument, and also add a **wfm_virtual_source_distance** field to provide the real source to virtual source distance.
