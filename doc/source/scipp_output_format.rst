====================
Output Format
====================

``mg_run`` writes one of two files, with the same metadata, which record everything needed to interpret and
reproduce the simulation:

* **Monochromatic** instruments (e.g. D22): a nested **Scipp DataGroup** saved as HDF5 (``.h5``), described below.
* **Time-of-flight** instruments (e.g. SANS2D, CSNS VSANS): a **NeXus** file (``.nxs``) with the detected events in
  the standard ``NXevent_data`` layout (section 6), readable by ``scippnexus``, Mantid and NeXus viewers.
  ``mg_plot`` reads it into the same structure as below (``data`` binned by ``detector_number``).

Below is an overview of the output hierarchy and the purpose of each data block.

.. code-block:: python

    dataset = sc.DataGroup({
        'data': sc.DataArray(...),
        'instrument': sc.DataGroup(...),
        'sample': sc.DataGroup(...),
        'provenance': sc.DataGroup(...),
        'mcpl': sc.DataGroup(...) # Only present if MCPL input was used
    })

1. The ``data`` Block
---------------------
The simulated detector image is stored in a ``sc.DataArray`` with one entry per detector pixel along the ``detector_id`` dimension.

* ``data``: the sum of the statistical weights of the simulated rays that hit the pixel. The MCPL weights are intensities (neutrons per second), so the values are **rates** (the unit is labelled ``counts``); ``mg_plot``/``mg_fit`` multiply them by ``--experiment_time`` to get expected counts. The variances are the Monte Carlo variances (sum of the squared weights), **not** Poisson counting variances.

  * **Non-TOF** instruments: one value per pixel.
  * **TOF** instruments (in memory, after reading the ``.nxs`` file): *binned* (event-mode) data along ``detector_number``, one bin per pixel holding the individual weighted events with their ``tof`` coordinate (seconds, T0-corrected time of flight from the source to the detector). Nothing is histogrammed in TOF at save time, so the wavelength can be sliced later (``mg_plot --wavelength_slice``); the file size scales with the number of events (particles × outgoing directions that hit the detector). Measured SANS2D events are read into the same form.

* ``coords['position']`` (vectors, m): the NeXus-frame position of each pixel centre relative to the sample, including the detector offset. The pixels are ordered with x (NeXus) as the slow and y as the fast index: ``data.values.reshape(pixels_x, pixels_y)``.
* ``detector_id`` is a dimension without a coordinate for non-TOF data; for TOF data it is the bin-edge coordinate of the event binning.

2. The ``instrument`` Block
---------------------------
A ``sc.DataGroup`` containing all relevant scalar metadata describing the physical layout and state of the instrument during the simulation. 

* ``name`` (scalar): The identifier of the instrument (e.g., 'd22', 'skadi').
* ``is_tof_instrument`` (scalar bool): Indicates if the instrument operates in TOF mode.
* ``detector_centre_offset_x`` / ``detector_centre_offset_y`` (scalar, meters): The detector centre position relative to the undeflected beam axis through the sample (NeXus frame).
* ``alpha_inc_deg`` (scalar, degrees): The incident angle of the beam.
* ``beam_angle`` (scalar, degrees): The beam angle used for the simulation (``--instrument_beam_angle`` or the instrument default, otherwise 0): the angle of the incident beam above the nominal beam axis, towards the sample surface normal.
* ``sample_normal`` (vector): the surface normal of the uninclined sample in the NeXus frame (``--sample_normal``, or the vector of the ``--sample_orientation`` code).
* ``sample_orientation`` (scalar int): the shorthand code of ``sample_normal`` (0, 1, 2); absent for other directions. Files of release 2.x have only this.
* ``sample_position`` / ``source_position``: Geometric alignment constants.
* ``parameters_json`` (scalar string): The complete, resolved instrument parameter dictionary used for the simulation (defaults plus command line overrides, including the detector size/pixels/resolution/offset and the beam angle actually used), as JSON. ``mg_plot`` rebuilds the instrument from it.
* ``no_gravity`` / ``wfm`` (scalar bool): Whether the simulation ignored gravity, and whether Wavelength Frame Multiplication mode was used.
* ``wavelength_selected`` (scalar, Angstroms): the selected wavelength (present **only** for non-TOF instruments; for TOF instruments the wavelength of each event is calculated from its TOF and the flight path).

3. The ``sample`` Block
-----------------------
A complete encapsulation of the simulated physical sample to guarantee 100% reproducibility of the physics setup without needing to rely on external files.

* ``name`` (scalar): The name of the built-in or custom sample Python module.
* ``arguments_json`` (scalar string): The exact keyword arguments passed to the sample builder via the CLI (serialized as JSON).
* ``script_content`` (scalar string): The full, literal Python source code of the sample module used to build the BornAgain layout.

4. The ``mcpl`` Block
---------------------
Preserves upstream metadata injected by the McStas ray-tracer. This block is conditionally added *only* if the input particles were read from an MCPL file.

* ``filename`` (scalar): The absolute path of the MCPL file.
* ``file_size_bytes`` (scalar): Its size, to recognise a changed file.
* ``sourcename`` (scalar): The upstream component name that generated the MCPL file.
* ``nparticles`` (scalar): The total number of particles stored in the MCPL file.
* ``comments`` (scalar string): Any descriptive comments embedded in the MCPL header.

5. The ``provenance`` Block
---------------------------
The exact software versions and command-line execution state used to generate this file.

* ``cli_command`` (scalar string): The literal shell command executed.
* ``cli_args_json`` (scalar string): The fully parsed argparse namespace (including all default values), serialized as JSON.
* ``random_seed`` (scalar): The seed of the Monte Carlo sampling (``--seed``); rerunning with it reproduces the file exactly.
* ``bornagain_version`` (scalar string): The version of the BornAgain library used for the DWBA calculations.
* ``mcstas_gisans_version`` (scalar string): The version of the ``mcstas_gisans`` Python package.
* ``mcstas_gisans_git_commit`` (scalar string): ``git describe`` of the source tree when run from a git checkout (``-dirty`` if it had uncommitted changes).
* ``mcpl_version`` (scalar string): The version of the underlying MCPL library.
* ``timestamp`` (scalar string): The ISO 8601 timestamp of when the simulation was executed.
* ``settings_json`` (scalar string): the settings that define the result (every option except output, parallel and
  monitoring options), as compared by ``mg_fit`` when a fit is continued.
* ``parallel_processes`` / ``bornagain_number_of_threads`` (scalar strings): the parallel setup (``None``: default).

The ``mcpl`` block also has ``sha256``, the checksum of the MCPL file, to recognise the exact input.

``mg_plot -f FILE --info`` prints all of this for a ``.h5`` or ``.nxs`` file (the sample script shortened), without
plotting.

6. The TOF event file (``.nxs``)
--------------------------------
NeXus classes are given by the ``NX_class`` attributes; positions are in the NeXus/McStas lab frame (x horizontal to
the left looking along the beam, y up, z along the beam), relative to the sample.

.. code-block:: text

    /entry                         NXentry
      /instrument                  NXinstrument: name
        /source                    NXsource: depends_on -> transformations/translation (-L1 along z)
        /detector                  NXdetector: detector_number, x/y/z_pixel_offset [m], depends_on = '.'
          /events                  NXevent_data: event_id (pixel), event_time_offset [s] (McStas time since the
                                   source pulse, float64), event_time_zero [ns] (one pulse), event_index,
                                   event_weight [counts]
      /sample                      NXsample: name (the BornAgain model)
      /mcstas_gisans               NXcollection: instrument, sample, provenance, mcpl (as sections 2-5)

``event_weight`` is **not** a NeXus field: it is the McStas weight of each event (a rate; its Monte Carlo variance is
its square). Measured events have no weights. The events are sorted by pixel (``event_id``). No NeXus application
definition exists for grazing incidence, so the GISANS geometry (incident angle, sample orientation, beam angle) is in
``/entry/mcstas_gisans/instrument``, not in invented standard fields. Reading it with ``scippnexus``:

.. code-block:: python

    import scippnexus as snx
    with snx.File('simulation.nxs') as f:
        events = f['entry/instrument/detector'][()]['events']   # binned by detector_number, unit weights
    from mcstas_gisans.event_nexus import load_tof_events
    dg = load_tof_events('simulation.nxs')                       # with the McStas weights and the metadata

7. Reduced data (``mg_plot --save_reduced``)
--------------------------------------------
``mg_plot ... --save_reduced reduced.h5`` writes what it plots as a scipp DataGroup (``scipp.io.load_hdf5``): one
DataArray per dataset (key: its label) with dims ``(Qy, Qz)``, bin-edge coordinates in 1/nm, the values and variances
as plotted (measured counts; simulated rates, or expected counts with Poisson noise if ``--experiment_time`` was
given), and a ``provenance`` group (command line, input files with their SHA-256, wavelength slice, experiment time,
background, package version).
