# Changelog

All notable changes to `mcstas_gisans` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

Changes since 2.0.0. This release contains breaking changes of the output
format, command line options, the Q convention and the detector offset:
results and scripts made with 2.0.0 must be revisited (see *Changed* and
*Removed*).

### Added
- `mg_beam_centre_correction` for detectors of banks and time-of-flight files (CSNS VSANS, raw ISIS SANS2D;
  `--nxs_format`, `--wavelength_slice MIN MAX` repeatable): the windowed centroid on the pixel centres in the lab
  frame, the landing point at the spot's sqrt(<lambda^2>) per wavelength slice; `--mcpl` simulates the direct beam per
  pixel with the TOF wavelength of each neutron and iterates the simulation-matched offset (free of the bias of coarse
  pixels and bank gaps), with the intensity factor per slice. The 2D-image path of single panels is unchanged.
- He-3 tube detector efficiency (`detector_efficiency.py`, off by default): `mg_run --detector_efficiency` (and
  `mg_beam_centre_correction --detector_efficiency` for the intensity factor) weights every detected neutron with the
  efficiency of its pixel at its wavelength, from the detector key `he3_efficiency` (`pressure_bar`, `tube_radius`,
  `tube_axis`, optional `temperature`, `tube_pitch`, `wall_transmission`); tube-array geometry after Karge, Gilles and
  Busch, J. Appl. Cryst. 50 (2017) 1382, every ray traced through the tube cylinders. Parameters for the built-in
  `d22`, `sans2d` and `csns_vsans`. Documented in "Defining an instrument and its detector".
- `--tof_frame_band LAMBDA_MIN LAMBDA_MAX` (with `--tof_frame_period`): the TOF window that centres the band on the
  detector (start = L lambda_centre / 3956 - period / 2, the rule of the CSNS data acquisition), for simulations made
  before a measurement.
- `tools/bornagain_macos`: the scripts that build self-contained BornAgain wheels (23.0, 24.1, 25.0.0; Python 3.11
  and 3.12) on Apple silicon (`build_arm64.sh`, `fix_wheel_arm64.py`, `builder_env.yml`), with a walkthrough in
  INSTALL.md (review G-02b).
- Wavelength lookup tables (review A-01, `wavelength_table.py`): `--instrument_wavelength_table FILE` (`mg_run`,
  `mg_fit`, `mg_plot`; or `"wavelength_table"` in an instrument definition file) converts the time of flight of every
  TOF bin and event with an essreduce LookupTable (the emission time of the source, and the choppers of ESS
  instruments), for the measurement and the simulation alike; without it the conversion stays h t / (m L).
  `python -m mcstas_gisans.wavelength_table` makes a table from the McStas neutrons of an MCPL file (needs essreduce,
  Python >= 3.12); reading a table needs scipp and scipy only.
- CSNS VSANS measured data (`--nxs_format csns`, recognised by `csns/instrument`): the TOF histograms of the detector
  modules (`nexus_reader.read_csns_tof_counts`); `mg_fit --wavelength_slice` and `mg_plot` compare them with
  simulations of `csns_vsans` (the two D3 banks, placed by the CSNS pixel numbers). The TOF wavelength slices, their
  default Q grid, the exit-angle bands and `--simulate_mask_angle_range` work on detectors of banks.
- Detectors of several flat banks (review B-01/B-02, `geometry.py`): an instrument's `detector` can be one panel (as
  before), `banks` (each with `centre`, `size`/`pixel_size`, `pixels`, optional `modules`/`module_gap`, explicit pixel
  centres, `rotation`/`tilt`, `first_detector_number`), vectors (`origin`, `x_axis`, `y_axis`), or a NeXus geometry
  file (`nexus_geometry`, ESS style, read with scippnexus). The simulation intersects every ray (on its gravity
  parabola) with the bank planes; the first bank hit within its outline takes it; gaps between modules lose it. The
  pixel number (`detector_number` of the events) runs over all banks. Single panels give bit-identical results.
  New documentation page "Defining an instrument and its detector".
- `-i NAME.json` (`mg_run`, `mg_fit`, `mg_plot`): an instrument definition file instead of a built-in name (the keys
  of `instrument_defaults.py`; a relative `nexus_geometry` path is relative to the file).
- `--sample_normal X Y Z` (`mg_run`, `mg_fit`, `mg_plot`): the surface normal of the uninclined sample, any direction
  perpendicular to the beam (review B-05); `--sample_orientation 0/1/2` are its shorthands. The lab -> sample frame
  transformation is one rotation built from the normal and the inclination; the codes give bit-identical results.
  Tilted normals work with the per-pixel analyses (events, TOF slices), not with the detector-image analyses. The
  simulation output stores `instrument/sample_normal` (and `sample_orientation` only for the codes).
- `--model_dir DIR` (`mg_run`, `mg_fit`; default: the environment variable `MCSTAS_GISANS_MODEL_DIR`): a directory of
  the user's sample models outside the package (e.g. private models in their own repository), searched by name after
  the built-in models, with their layout (version folders `ba<N>/`, files directly in it); `--model_dir DIR -h` lists
  its models. A name that is both a built-in model and a model in the directory is an error. The directory is not part
  of the fit settings (a fit can be continued with the directory elsewhere).
- `--tof_frame_period MS` and `--tof_frame_start MS` (`mg_run`, `mg_fit`, TOF instruments): the simulated time since
  the pulse is folded into the window the data acquisition records (frame overlap, frame skipping: e.g. CSNS 25 Hz with
  frame skipping, `--tof_frame_period 80 --tof_frame_start 16.733` for VSANS D3 at 2.2-11.2 A); the window is recorded
  in the output.
- Regression tests on unpublished data (`tests/test_private_regression.py`): `mg_fit` command lines with pinned losses
  read from the directory given by `MCSTAS_GISANS_PRIVATE_TESTS`; without it the test is reported as skipped (pytest
  now prints the reasons of skipped tests).
- GitHub workflow `tests.yml`: the test suite and the documentation build on every push and pull request.
- `mg_beam_centre_correction --json` records the geometry the offset was found with (instrument, beam angle, sample
  orientation, sample-detector distance, detector size and pixels); `mg_run`, `mg_fit` and `mg_plot` warn when the
  JSON file is given as the detector centre offset of a run with another geometry.
- `mg_fit` saves the simulation of the best point at the end of a finished fit (`best_fit.h5`, joint fits also
  `best_fit_s2.h5`, TOF fits `best_fit*.npz`; one extra seeded simulation whose loss is checked against the recorded
  one; `--no_save_best` skips it), and `mg_plot --compare_fits DIR ...` draws the comparison of the best points of
  several fits (split views of the full detector per fit, the Qy profile of the fit's band with the fitted bins
  shaded), with the fit's own measured data, mask, exposure and background. Simulation files record the working
  directory in their provenance (relative paths).
- `mg_fit` and `mg_plot`: `--proton_charge UAH|nxs` (spallation sources, instead of `--experiment_time`) and
  `--reactor_power MW|nxs` (reactor sources, with `--experiment_time`) scale the simulated rates by the equivalent time
  at the source strength of the McStas model (`source_reference` of the instrument entry, `sans2d`: 1 uA, or
  `--source_reference`); `nxs` reads the values from the `--nxs` files (ISIS proton charge, ILL reactor power).
  `--experiment_time` alone works as before (module `exposure`).
- `mg_plot --save_reduced FILE.h5`: writes the plotted Q maps (every dataset with its Qy/Qz bin edges, values and
  variances) and their provenance (command line, input files with SHA-256, wavelength slice, experiment time) as
  scipp HDF5, to make figures from or to give to others.
- `nexus_reader.read_sans2d`: raw ISIS SANS2D files read with scippnexus: the rear-detector events with their pulse
  times, the 8 monitor histograms, the proton charge (total and per pulse), good frames, duration and the detector
  position logs (`Rear_Det_Z`, ...). `mg_plot` reads the same events as before (identical for runs 60993, 60998,
  61010).
- Parallel simulations of 10 s or more print their efficiency (busy time of the chunks / (wall time x processes)),
  so that a poor choice of processes, threads or chunks shows in the log.
- `mg_beam_centre_correction --json FILE`: writes the detector centre offset with the settings and input files used
  (and the measured incident angle with `--sample_nxs`); `mg_run`, `mg_fit` and `mg_plot` accept
  `--instrument_detector_centre_offset FILE.json` instead of the two numbers.
- Tests: a `slow` marker (skipped by default, `pytest -m slow`) and an end-to-end differential-evolution fit with a
  real sample whose continuation must equal the uninterrupted fit.
- `mg_plot -f FILE --info`: prints the metadata of simulation files (instrument, sample with its arguments, MCPL
  input, provenance with the command line and the settings) without plotting. The provenance of new files has the
  settings fingerprint (`settings_json`), the parallel setup, and the SHA-256 of the MCPL file.
- Documentation: running McStas in parts (seeds, intensity of merged MCPL files), comparing direct-beam widths, Apple
  silicon notes for building BornAgain wheels (INSTALL.md), a quick start in the README.
- Processing on **several cluster nodes** (`mg_run` / `mg_fit --cluster_nodes N --cluster_address_file F`, new command
  `mg_cluster_worker`, module `mcstas_gisans.cluster`): the neutrons of every simulation are split into chunks that
  the processes of all nodes of a job pull as they become free (TCP between the nodes, authenticated with a random
  key; the simulation parameters go to every node once per simulation). Every neutron is seeded by its global
  index, so the results equal those of a single node with the same `--seed`; a fit continued on another number of
  nodes goes on from its cache. A failing worker node's chunks are processed by the other nodes. TOF event output
  (`mg_run` of a TOF instrument) works on several nodes too: the event chunks go to a directory next to the output
  file, which must be on a filesystem shared by the nodes. See the cluster page.
- `mg_fit --de_parallel`: population-parallel Differential Evolution. All members of a generation are simulated
  together (scipy's "deferred" updating), their neutrons in one pool of chunks on all processes and nodes, so many
  nodes stay busy. Its trial points differ from the default ("immediate" updating), so it is a different, equally
  valid DE path; a fit is continued with the same setting. Measured on LUMI (6-parameter microgel fit, the same
  first generation): 16 nodes 11.7x faster than one node with `--de_parallel` against 7.6x without, 64 nodes 33x
  (without it, no gain beyond about 16 nodes).
- `--chunks_per_process` (default 4; earlier name `--cluster_chunks_per_process`): the neutrons are split into
  chunks that the processes take as they become free, on one node too (results unchanged).
- Built-in model `gisans_model_air_d2o_interface_microgel` (BornAgain 22/23 and 24): optional `microgel_top_sld`, the
  SLD of the part of each microgel sphere above the interface (a drier, D2O-poor top of a partly emerged microgel);
  the sphere is then split at the interface like the void sphere, with `microgel_sld` for the submerged part.
  Default `None`: one homogeneous sphere, as before (identical samples).
- `mg_fit`: an `--output_dir` holds one fit, and an unfinished fit there (stopped by a job time limit,
  `scancel`, a node failure or an error) is **continued automatically** by running the same command again: the
  optimiser is started again, the evaluations it requests in the same order with the same parameters are answered
  from the new `fit_evaluations.jsonl` instead of being simulated, then new ones follow (the result equals that of an
  uninterrupted fit). A finished fit, an unfinished fit with other settings, or a `fit_summary.csv` without the new
  `fit_state.json` stop `mg_fit` with a message instead of being overwritten; a fit that ran out of evaluations goes
  on with a larger `--max_evals`/`--polish_max_evals`. `--overwrite` starts from scratch (the previous behaviour).
  SIGTERM (slurm time limit) records the status `interrupted`. The fitting guide (5.3) shows slurm jobs that continue
  themselves.
- `mg_fit --polish nelder-mead|powell`: refine the best point of a Differential Evolution fit with a local,
  derivative-free optimiser in the same fit (integer parameters fixed; `--polish_max_evals`, `--polish_xatol`,
  `--polish_fatol`); `fit_summary.csv` has a `phase` column.
- Modules `fit_restart` (state of the output directory, evaluation cache), `fit_optimize` (the optimisers and the
  polish) and `fit_continue` (`--de_continue`), split from `fit`.
- `mg_fit --de_continue FIT_SUMMARY`: start a new Differential Evolution fit (in its own `--output_dir`) from
  the population of another one, e.g. a fit of an older `mg_fit` stopped before converging: its evaluations are
  replayed with scipy's update rules (immediate updating) to recover the population where it stopped; the new fit
  starts from it without simulating it again, copies the earlier evaluations into its `fit_summary.csv` and continues
  the evaluation numbers. `--max_evals` counts the new evaluations.
- Instrument `csns_vsans` (CSNS VSANS, BL14, TOF), for the McStas model
  `CSNS_VSANS_GISANS.instr` derived from the CSNS normal-mode model: source to
  sample 22.1077 m, sample to detector 11.5 m; the detector is one bank of the
  He-3 detector D3 (0.496 x 1.0 m, 62 vertical 8 mm tubes x 250 pixels, 8 mm
  FWHM along the tubes) on the reflection side of a vertical sample, its inner
  edge 24 mm from the direct beam (estimated from the smallest scattering angle
  of the He-3 detectors, 0.12 deg).
- `mg_plot --qy_bins START STOP NBINS` and `--qz_bins START STOP NBINS`: the Q
  bins [1/nm] of TOF event data (simulated or raw SANS2D), as `QxBins`/`QyBins`
  of ESS esssans. Default: as many bins as detector pixels over the Q extent of
  the events (of the wavelength slice).
- `mg_plot`: without `--intensity_min`, the colour scale of maps that are all in
  counts (measured NeXus data alone, e.g. a wavelength slice of raw TOF data,
  or with simulations normalised by `--normalise_to_nxs`) starts at half a
  count instead of 1e-9.
- `mg_fit` for time-of-flight instruments (`--wavelength_slice MIN MAX`,
  repeatable): the measured and the simulated counts of every detector pixel
  and TOF bin are converted to (Qy, Qz) in the same way (the wavelength of a
  TOF bin from L1 + the sample-pixel distance) and compared in the Q grid of
  each wavelength slice; one parameter set for all slices, the loss is the sum
  over the slices (also reported per slice), the flat background is fitted per
  slice. The simulation histograms the detected neutrons per pixel and TOF bin
  (no event files), the MCPL input is filtered for the slices and only the
  neutrons that can reach a slice are simulated. Raw ISIS SANS2D NeXus files
  (rear tube detector) are read (`--nxs_format`, recognised automatically).
- `mg_fit --mask_exit_angle_band LOW HIGH` and `--band_exit_angle LOW HIGH`:
  regions defined by the exit angle relative to the specular direction
  (LOW <= alpha_f - alpha <= HIGH [deg]) instead of fixed Q ranges, for the
  compared pixels and for the band of the 1D Qy profile (instead of
  `--qz_band`). The exit angle of a pixel is that of the Q conversion
  (with the gravity correction) at the wavelength; with `--wavelength_slice`
  at the centre of each slice, so the region follows the specular
  Qz = 2 k sin(alpha) from slice to slice and every TOF bin of a slice uses
  the same pixels (only their counts are compared, for the measurement, the
  simulation and the background). Monochromatic data: a fixed pixel region.
- `mg_fit --intensity_factor_spectrum FILE` (TOF): a wavelength-dependent
  intensity calibration (columns wavelength [AA], factor), e.g. measured /
  simulated direct beam; the simulated count of every (pixel, TOF bin) is
  multiplied by the factor at its wavelength, in addition to
  `--intensity_factor`.
- `mg_fit` with `--wavelength_slice` prints the measured, simulated and
  background counts in the unmasked Q bins of every slice with each evaluation.
- Instrument `sans2d` (ISIS SANS2D, time-of-flight): source-sample 19.2625 m
  (the McStas model `ISIS_SANS2d_12m.instr`), the rear tube detector of the
  2019 measurements (120 tubes x 512 pixels, 1.0414 x 0.972 m, 11.999 m from
  the sample, centre offset [-0.0018, 0.0825] m from the direct beam: the
  direct beam of run 60993 2.6 mm above the centre of its tube), detector
  resolution 8 mm FWHM along the tubes (the SANS2d tube array), the T0
  monitor `Source_TOF_Lambda`; no MCPL TOF-filtering monitor.
- `mg_plot --nxs` reads raw ISIS SANS2D NeXus files as event data (the
  detection events of the rear tube detector, `--nxs_format`, recognised
  automatically) and reduces them like simulated TOF events (Q per event,
  `--wavelength_slice`), e.g. in a split view with a simulation.
- `mg_fit --simulate_mask_angle_range`: the outgoing directions aimed only at masked pixels are no longer
  simulated. Before each neutron's BornAgain simulation its rays are traced to the detector (without the
  resolution smearing, so the random numbers of the simulated rays are unchanged); directions whose hit point,
  widened by 2 sigma of the detector resolution along each detector axis, touches no unmasked pixel are masked in
  the BornAgain detector, which does not compute them. The unmasked pixels get the same counts (up to rays smeared
  by more than 2 sigma, as for the windows). The skipped fraction is printed after the first evaluation; measured:
  a T-shaped fit region of a liquid-surface fit (46 x 36 directions) skips 56% and is 3.5 times faster, the D22
  silica example (band with an excluded specular box, small grid) skips 30% and is 1.2 times faster.
  `--keep_masked_directions` simulates all directions as before. Also for TOF fits (`--wavelength_slice`):
  the region is the pixels with a TOF bin in an unmasked Q bin of any slice.
- `mg_fit --mask_view`: the masked map shows the masked pixels as the measured data on a grey scale, under the
  fitted pixels in colour (`--mask_view_style grey`, default); `--mask_view_style black` blacks them out as
  before.
- `mg_beam_centre_correction --mcpl --figure`: a second figure `<savename>_profiles` with horizontal and
  vertical cuts through the measured and the simulated direct beam (linear and log scale, RMS width and
  FWHM of each cut), to check that the McStas beam (slits, divergence) and the detector resolution reproduce
  the measured beam; `--profile_resolutions FWHM ...` adds simulated beams with other detector resolutions
  along the NeXus y axis (the tubes of D22).
- `mg_plot`: joint figure of two samples (`--nxs2`, `--sample_labels`,
  `--background2`, `--experiment_time2`, two simulation files): with
  `--split_view` one split map per sample in the top row and the Qy profiles of
  the Qz band of all four datasets spanning the bottom row; the same figure
  function as the joint-fit comparison plots of `mg_fit`.
- `mg_fit`: the losses of the 1D Qy profile of the Qz band `--qz_band`
  (the 1D panel of the comparison plots: the unmasked pixels of the band summed
  per Qy bin) are computed next to the 2D losses and written to the log and the
  summaries (`poisson_deviance_1d`, `reduced_chi2_1d`, `log_residual_1d`);
  `--fit_objective {2d,1d}` selects which one is minimised (default `2d`).
- Built-in sample models for several BornAgain versions: one implementation per
  BornAgain API in version folders (`bornagain_samples/ba21`, `ba22` for 22-23,
  `ba24`), each file declaring the major versions it is tested with
  (`BORNAGAIN_VERSIONS`). The implementation for the installed version is used;
  without one the run stops with an error (no silent fallback), unless
  `--allow_untested_bornagain_version` is given. Tests check the selection and
  stored reference results of each implementation.
- `mg_fit`: parameter scans (`--scan`) and automated fits (`--fit`) of sample
  model parameters against measured NeXus data, with Nelder-Mead, Powell and
  Differential Evolution optimizers, Q-space masks (`--mask_*`, `--mask_view`),
  integer parameters (`--fit_integer`), joint fits of two measurements
  (`--nxs2`, `--fit2`, `--fit_common`), summed multi-file measurements
  (several `--nxs` files), CSV summaries, comparison plots and fit animations
  (`--png`, `--gif`). The default loss, a Poisson deviance with the Monte Carlo
  uncertainty of the simulation folded in, is unbiased also at low counts. A
  warning is printed if the Monte Carlo variance exceeds the counting variance
  in more than 5% of the pixels, or if it lowers the loss of the fit by more
  than 10% (with the loss with and without it).
- `mg_fit --simulate_mask_angle_range`: only the outgoing directions that can
  reach the unmasked pixels are simulated. With
  `--simulate_mask_angle_range_factor auto` (default) every neutron hitting the
  sample gets its own window: the range enclosing the unmasked pixels, shifted
  by the neutron's incident horizontal direction, hit point and gravity drop,
  plus 2 sigma of the detector resolution. No ray reaching the region is lost
  without resolution smearing (about 0.01% with it), and the directions are
  denser than with one range containing all windows. A numeric factor instead
  scales the range enclosing the unmasked pixels about its centre, for all
  neutrons, and a warning is printed if it does not contain all windows.
- `mg_fit --fit_background`: the flat background is fitted for each
  evaluation (a 1D minimisation of the loss, no extra simulation), printed,
  stored in the summary CSV and reported for the best evaluation; cannot be
  combined with a fixed `--background` (now unset = 0 by default).
- `mg_beam_centre_correction`: detector position from a direct beam
  measurement, and optional cross-checks: ray-traced McStas direct beam compared
  with the measurement, intensity factor (`--mcpl`, `--experiment_time`,
  `--figure png|pdf|show`), and the incident angle measured from the specular
  spot (`--sample_nxs`, `--alpha`).
- Time-of-flight instruments: event-mode output with the TOF of every event;
  wavelength slicing in `mg_plot`.
- `--split_view` (`mg_plot`, and the `mg_fit` comparison plots): one 2D Q map
  with the measurement for Qy < 0 and the simulation for Qy > 0, on a common
  colour scale; with `mg_plot --overlay` the 1D Qy slices of both are shown
  below. In figures with several panels the 2D maps share their axes and the 1D
  slices their Qy axis, so zooming one panel zooms all; a 1D slice below a
  single map has the width of the map.
- Sampling presets for the outgoing directions: `--sampling quick|standard|long`
  (about 100 / 2000 / 10000 rays per detector pixel, from the effective number
  of neutrons in the MCPL file; `quick` is the default) and `--rays_per_pixel`
  for any other target; the chosen grid is printed with the options that
  reproduce it.
- `--seed`: reproducible simulations, independent of the number of parallel
  processes; `mg_fit` uses one seed for all evaluations.
- `--instrument_*` options to override every instrument parameter (detector
  size, pixels, resolution, offset, distances, beam angle, monitors).
- `--nxs_data_path` for NeXus files with other layouts; warning if
  `--experiment_time` differs from the duration stored in the NeXus file.
- `--bornagain_number_of_threads`, experimental polarisation options
  (`--use_polarization`, `--analyzer_*`).
- Output metadata: the resolved instrument parameters, sample model source,
  command line, random seed, software versions and git commit, MCPL file path
  and size.
- Built-in sample models `gisans_model_air_d2o_interface` and
  `gisans_model_air_d2o_interface_microgel` (silica nanoparticles and microgels
  at the air/D2O interface, by Nicolo Paracini), with the parameters of the
  current fits of the D22 liquid-sample measurements as defaults.
- Apptainer definitions for BornAgain 23 and 24 images with scipp
  (`resources/apptainer/`) and a script that builds them without root
  privileges.
- Documentation: quickstart, replication guide, fitting guide, technical
  details (coordinate systems, Q convention and gravity, T0 correction),
  output format, CLI and API reference.
- Tests: physics invariants for all sample orientations (gravity direction,
  direct beam at Q = 0, specular position, detector image orientation),
  regression tests on the D22 paper data.

### Changed
- `csns_vsans`: nominal source-sample distance 22.0 m (was 22.1077 m) and D3 at 33.5 m from the moderator, the
  distances of the CSNS VSANS data-reduction scripts (Taisen Zuo); the McStas model CSNS_VSANS_GISANS.instr has the
  sample position as a parameter (`sample_z`, default 22.0 m). Simulations made with the earlier model:
  `--instrument_nominal_source_sample_distance 22.1077`.
- **Breaking:** the Qz band of the Qy profile is one option in `mg_fit` and `mg_plot`: `--qz_band QZ_MIN QZ_MAX`
  [1/nm] replaces `--q_min`/`--q_max` (and `-q` of `mg_plot`); QZ_MIN <= QZ_MAX is required (equal values: the one Qz bin containing them, as before in `mg_plot`; in
  `mg_fit` equal values were "no band" and are now a one-bin band). Defaults unchanged:
  `mg_plot` 0.09 0.10, `mg_fit` no band (the 1D losses only with a band). Scripts must be updated (review F-03b).
- `mg_plot` labels files without `--label`/`--nxs_label` by their file names (paths relative to their common
  directory where two files have the same name) instead of the full paths, which overlapped the subplot titles
  (review NEW-07).
- Documentation: the fitting guide is split into four pages (review G-01): `fitting_guide` (preparing a fit, masks,
  background, scans, outputs, run time, worked example), `fitting_optimisers`, `fitting_losses` and `fitting_tof`;
  references by section number became links.
- The measured-data readers only read (review C-06): `read_nexus_data` (which rotated the image and attached Q edges) is
  replaced by `read_nexus_raw` + `Instrument.image_in_sample_frame`; `read_sans2d_raw` / `read_sans2d_tof_counts`
  return the counts per pixel `(pixels, TOF bins)` with `detector_number` (instead of `[ix, iy, TOF bin]`);
  `read_sans2d` / `read_sans2d_events` no longer take `positions` (the caller attaches the instrument's). Results are
  unchanged (a SANS2D TOF fit gives an identical fit_summary.csv).
- `csns_vsans`: the detector is the two D3 banks (`module31` at -x, `module32` at +x, 64 tubes x 250 pixels each,
  modules of 16 tubes with 2 mm gaps, 6.4 mm between the banks) in the layout of the CSNS reduction script, with the
  CSNS pixel numbers; `direct_beam_centre_offset` is the centre of the two banks relative to the beam (default from the
  script's beam centre). It replaces the one-bank approximation (offset 0.272 m), so `--instrument_detector_centre_offset`
  values for it must be changed. The detector-image analyses need a single panel: use the per-pixel (TOF) analyses.
- `Instrument.calculate_pixel_hit` returns flat pixel indices `(pixel, valid, t)` (`Detector.hit_pixels`) instead of
  `(ix, iy, valid, t)`; `Detector(...)` takes the sample-detector distance.
- Messages go through Python's `logging` instead of `print` (module `logs`): ordinary messages are unchanged,
  warnings start with `WARNING:`, `-v`/`--verbose` shows debug messages (`DEBUG:`), lines of worker processes start
  with `[host:pid]`. As a library the package logs only after the program configures logging.
- `fit_summary.csv` / `scan_summary.csv` hold only the rows of the evaluations; the readable results table (sorted
  evaluations, fit results, runtimes) is written to `fit_summary.txt` / `scan_summary.txt`.
- `mg_fit` is split into the modules `fit_loss`, `fit_summary`, `fit_plots`, `fit_data`, `fit_eval` and
  `fit_driver`; `fit.py` keeps only `main` and `validate_fit_args` (pure move: seeded fits of 9 configurations give
  identical outputs).
- Settings of a fit (continuation): only the command line options and the resolved instrument parameters (not other
  attributes of the arguments); `source_reference` of the instrument entry is not part of the settings.
- Documentation: one page for computing clusters (general part, then the notes for the DMSC cluster and for LUMI)
  instead of the DMSC page.
- `mg_fit --wavelength_slice` (raw ISIS SANS2D files) reads the measured detection events, binned into the TOF bins
  of the file (`nexus_reader.read_sans2d_tof_counts`, the reader of `mg_plot`), instead of the histograms of the data
  acquisition. These leave the last TOF bin (up to the end of the 100 ms frame) empty and bin the event times before
  their random shift within the 5 us event-time bins; in the fitted wavelength bands of run 60998 2-5 Q cells per
  slice change by one count. Files without event data are refused.
- `--cluster_nodes`: the coordinator refuses worker nodes that run another code version (package version and
  `git describe` of the checkout), and a worker runs only the chunk task of the package, whatever function name it
  receives.
- Parallel runs (`mg_run`, `mg_fit`, local and `--cluster_nodes`): the chunk results are summed as they arrive
  instead of being kept until all chunks are done (lower peak memory, important for TOF histograms with many
  processes), always in chunk order, so the results stay bit-identical for a given `--seed`.
- TOF event output of `mg_run`: the processes write their event chunks into a hidden directory next to the output
  file (`.<savename>_events_*`, removed at the end, also when the run fails) instead of the system temporary
  directory; the main process reads them into one array per column (no second copy). This makes TOF event output
  possible on several nodes (`--cluster_nodes`, output on a shared filesystem); a run killed by the system leaves
  its chunks in that directory, next to the output, not in /tmp.
- TOF output of `mg_run`: the detected events are written as a NeXus file (`.nxs`, standard `NXevent_data` in
  `/entry/instrument/detector/events`, pixel offsets, source position, the McStas weight in the extra field
  `event_weight`, the instrument/sample/provenance/MCPL metadata in `/entry/mcstas_gisans`), readable by
  scippnexus, Mantid and NeXus viewers; `mg_plot` reads it with scippnexus (new module `event_nexus`). The scipp
  `.h5` TOF event output is gone and NOT readable any more: rerun TOF simulations. Same events (checked event by
  event on SANS2D and CSNS VSANS runs), about half the file size. Measured SANS2D events and simulated events share
  one in-memory form (binned along `detector_number`). Monochromatic output stays the scipp `.h5`.
- One definition of the reduction geometry: the new module `gisans_graph` (a scipp coordinate-transformation graph
  on top of scippneutron's beamline graph and time-of-flight conversion: launch direction with the gravity drop,
  sample frame from the surface normal, alpha_i, alpha_f, phi_f, Qx/Qy/Qz) is now the only implementation behind
  `Instrument.calculate_q_from_nexus_positions`, `calculate_exit_angles_from_nexus_positions`, `compute_q_scipp` and
  `get_q_pixel_limits` (before: the same formulas in numpy and in scipp arithmetic). No option changes. Numbers: the
  same to < 1e-10 relative (all detector pixels of every instrument, orientations, beam angles, gravity on/off,
  WFM); every Q-bin assignment, mask and histogram identical except one (pixel, TOF bin) cell of 19.5 million in
  a SANS2D slice (see the next item). The physical constant h/m_n is now scipp's CODATA value everywhere in the
  reduction: in the gravity drop of the Q conversion (before 3956.034012, 1.5e-9 relative off) and in the TOF ->
  wavelength conversion of the `mg_fit` wavelength slices, which now equals that of `mg_plot` and scippneutron.
- Default parallelism of `mg_run`, `mg_fit` and `mg_cluster_worker`: without `--bornagain_number_of_threads`, every
  process of a parallel run uses one BornAgain thread (before: BornAgain's default, all hardware threads in every
  process, which oversubscribed the cores); with `--no_parallel` or a single process BornAgain keeps its default. On
  macOS the default number of processes counts the performance cores only (Apple silicon: 10 of the 14 cores on an
  M4 Pro, so 9 processes instead of 13). The chosen processes and threads are printed. Results do not depend on the number of threads. Clusters:
  pass `--bornagain_number_of_threads` explicitly where more threads per process were faster.
- Q grid of the wavelength slices of TOF data (`mg_fit --wavelength_slice` and `mg_plot --wavelength_slice`):
  uniform bins, as the standard time-of-flight reductions (Mantid `Qxy`, ESS `esssans`), as wide as one detector
  pixel at the centre wavelength of the slice, aligned at multiples of the bin width and covering the whole detector
  at every wavelength of the slice. Before, `mg_fit` used the Q edges of the pixels at the centre wavelength, which
  left out the outer pixels at the short-wavelength end of a slice (SANS2D run 60998: 7.1% of the events of a 2-3 Å
  slice, 0.48% of 5.4-6.6 Å, 0.13% of 6.5-7.5 Å, 0.74% of 10-12 Å; now none), and `mg_plot` the Q extent of each
  dataset's own events. Both now use the same grid for a measurement and a simulation; the grid is printed.
  New `mg_fit --qy_bins/--qz_bins` (as in `mg_plot`): an explicit grid for all slices. The losses of TOF fits change
  (more cells, other bins): do not continue a TOF fit started before this change.
- Parallel runs: the progress is printed by the main process as chunks done, elapsed time and ETA (at every 10 %
  once a simulation takes more than 10 s), instead of particle counters from the first worker process of each node.
  Single-process runs keep the particle counter.
- `mg_fit`: a measured image whose shape is the transposed shape of the simulated one is an error instead of being
  transposed silently (a wrong orientation, undetectable for square detectors).
- `mg_fit`, continuation of a fit: cached parameter vectors are recognised within a relative 1e-12 (a fit continued on
  another machine keeps its cache), and the CPU architecture is stored in `fit_state.json` and compared like the scipy
  and numpy versions.
- `mg_fit`, joint fits: sample 2 uses the particles of sample 1 only if its options differ from sample 1 in
  `--nxs2`, `--sample_arguments2`, `--experiment_time2`, `--background2` alone (the same decisions as before for the
  existing options; a new per-sample option now loads the particles again by default).
- TOF event output: the time of flight is kept in double precision in the workers' temporary files (it was rounded to
  single precision, up to 4 ns at a 100 ms frame).
- MCPL input is read block by block with numpy, about 30x faster (1.4 million particles in 0.2 s), in double precision
  and with the same values for every numpy and BLAS build (with numpy 2 the earlier reader kept the single-precision
  MCPL fields in single precision; the wavelengths may differ from earlier runs in the last bit).
- Python 3.12 is supported (`requires-python` < 3.13; tested with BornAgain 23.0 and 24.1 wheels built for it: the
  test suite and D22, SANS2D, CSNS VSANS and SKADI simulations identical to Python 3.11).
- `mg_plot`, TOF event data: `--y_plot_range`/`--z_plot_range` only set the axis
  limits; they no longer set the range of the Q bins (zoomed plots had bins
  narrower than one pixel at short wavelengths, i.e. combs of empty bins). Pixel
  centres give Q, the bins are a separate choice (`--qy_bins`/`--qz_bins`), as in
  Mantid (Q1D/Qxy) and ESS esssans.
- D22: the default detector position resolution along the tubes is 7 mm FWHM (was 4 mm), from the
  core widths of four measured direct beams (individual best values 6-8.5 mm). Results of D22 simulations
  change slightly near sharp features (the specular, Bragg rods); use
  `--instrument_detector_resolution 0 0.004` to reproduce older results.
- `mg_fit` comparison plots (`fit_eval_*.png`): the simulation curve is labelled
  'Simulation' and the parameters (4 significant digits) are a wrapped title of
  the simulated map, instead of the full parameter string in the legend, which
  squeezed the figure; the file names are unchanged.
- **Average materials by default**: the simulations use BornAgain's average
  materials (`--use_avg_materials`, now the default, as in BornAgain 24: the
  reflection and transmission use the effective refractive index of layers with
  particles); `--no_use_avg_materials` switches it off (the previous default, and
  the default of BornAgain 21-23). All fit scripts used the option already.
- **Dependencies**: BornAgain 21 to 25 (`bornagain>=21.0,<26`; BornAgain 25.1 corrects the flat-panel geometry of
  its detector (#1465): the evaluated directions move by ~1e-6 rad, the coarse reference tests by up to 0.6 %, so
  the tests have references per BornAgain version (`tests/bornagain_references.py`); 23.0 is the default in
  `conda.yml`; not every built-in sample model is available with every version: all with
  22 and 23, the `ba21/` models with 21, `silica_100nm_air` and the liquid-surface models
  with 24 and 25, with the same results as 23 with average materials; BornAgain 25
  corrects the waves through the substrate (its issues #1475, #1477): the intensity
  scattered below the sample horizon changes, and so does that of particles inside a lower
  layer without average materials (the D22 silica regression test, whose vertical sample
  scatters into the silicon, has a BornAgain 25 reference); the masks of skipped outgoing
  directions use BornAgain 25's bitmap masks; BornAgain 21 needs
  `numpy<2`; PyPI provides Linux wheels of 23 to 25, on macOS only of 21, otherwise a
  locally built wheel is needed, see `INSTALL.md`);
  NumPy 2 is supported. scipp, scippneutron, h5py, matplotlib
  and scipy are required.
- **Output format**: `mg_run` writes a Scipp HDF5 file (`.h5`) with the
  simulated detector image (rates with Monte Carlo variances, per pixel) and
  metadata, instead of a Q histogram in an `.npz` file. Q is calculated from the
  pixels by `mg_plot`/`mg_fit`, exactly as for measured data. Legacy `.npz`
  files can still be plotted; they carry no instrument metadata, so the
  measured data shown with them need the instrument options on the command line
  in the new conventions, e.g. for a vertical sample (D22 paper data)
  `--sample_orientation 2 --instrument_detector_centre_offset 0.290838 -0.016061`
  (an offset of the old convention puts the measured beam off the plot).
- **Q convention with gravity**: the incident direction is the straight beam
  axis and the outgoing direction the launch direction of the neutron (the
  detection point raised by the gravity drop at that wavelength), as in Mantid
  and scippneutron/esssans. The measured direct beam is at Q = 0 and the
  specular reflection at Qz = 2k sin(alpha). Previously gravity was counted
  twice.
- **Detector offset** (`direct_beam_centre_offset`,
  `--instrument_detector_centre_offset`): now the position of the detector
  centre relative to the undeflected beam axis in the NeXus frame, the same for
  every sample orientation (instrument key `direct_beam_centre_offset`, formerly
  `centre_offset`). Offsets determined with 2.0.0 must be recalculated
  with `mg_beam_centre_correction` (D22 paper data: `0.290838 -0.016061`). The
  beam centre is the intensity centroid in a rectangular window around the beam,
  sized from the beam itself (`--beam_window` to set it).
- **Beam angle**: the instrument parameter `beam_declination_angle` was
  replaced by `beam_angle` with the **opposite sign** (positive = beam rising
  towards the sample normal; SAGA: `-0.5`), overridable with
  `--instrument_beam_angle`. The old option names stop with an error that gives
  the converted value.
- **Sample orientation** codes are defined by the direction of the surface
  normal looking along the beam (0 = right, 1 = up, 2 = left), consistently for
  simulated hits and measured detector images.
- Each outgoing ray gets the direction at which BornAgain evaluated its
  intensity (the bin centre), jittered by up to half a bin; previously the
  directions were offset from the evaluated ones by up to half a bin.
- `mg_plot` reads the instrument configuration of each file from its metadata;
  command line options take precedence.
- NeXus reading moved from `read_d22.py` to the instrument-independent
  `nexus_reader.py`.
- `--specular specular_simulation`: only the reflected ray is added (the
  transmitted part enters the substrate), only for neutrons hitting the sample,
  and the reflectivity uses the same `--use_avg_materials`, polarisation and
  analyser options as the scattering simulation. It is recommended over
  `include_specular`, which smears the specular reflection over one grid bin and
  replaces that bin's diffuse intensity.
- Paper example `run_d22_sim.sh`: the McStas output of the paper (`d22_1e9`)
  with `--sampling quick` and `specular_simulation` (about a minute); the small
  `d22_1e8` output is kept for the tests only (`tests/data`).
- Internal: type hints and NumPy-style docstrings across the core modules
  (`coordinates.py`, `detector.py`, `instrument.py`, `tof_filtering.py`,
  `preconditioning.py`, `input_output.py`, `masking.py`, `plotting_utils.py`);
  `run.py`, `fit.py` and `plot.py` split into smaller helper functions (e.g.
  `_execute_bornagain_simulation`, `_calculate_nexus_hits`, the TOF and non-TOF
  buffers, the NeXus/simulation loaders of `plot.py`). No change of behaviour;
  verified with the D22 regression tests.

- Example data: the stored simulation of the paper example
  (`data/paper/bornagain_output`) is a detector image (`.h5`, `--sampling long`)
  instead of a Q histogram (`.npz`), so `examples/paper/run_paper_plot.sh` plots the
  differences to the measurement as well. `*.h5` files are ignored by git, except
  this example.
- Documentation: the D22 measurement of the paper (`data/paper`) is the example
  throughout (quickstart, command reference, workflow, calibration, custom sample
  template, cluster); TOF figures use a SAGA simulation.

### Removed
- The `mg_fit_monitor` command (the Gaussian fit of a McStas TOF monitor). The code stays: `mg_run` uses it for the
  TOF filtering and the t0 correction, and it still runs as `python -m mcstas_gisans.fit_monitor`.
- `load_scipp_file`: the branch for a "custom TOF event format" (top-level `detector_id`/`tof`/`weight`), which no
  version of `mg_run` wrote.
- `mg_run`: `--raw_output`, `--quick_plot`, `--bins`, `--x_range`,
  `--y_range`, `--z_range` (the output is a detector image; binning and ranges
  are chosen when plotting).
- `mg_plot`: `--bins` and the other options of the raw Q-event `.npz` workflow.
- The built-in models `silica_100nm_air_ba22_ba23` and `silica_100nm_air_ba24`
  (now the implementations of `silica_100nm_air` for these versions) and
  `depthsensitivitysample_v23` (now `depthsensitivitysample`; the earlier
  different `depthsensitivitysample` sample is removed).

### Fixed
- `--cluster_nodes` on Linux: when a worker node died, the coordinator could wait for it forever. Its pool processes
  (started with `fork`) had inherited the connection to the coordinator and kept it open; the coordinator's own pool
  kept the connections to the workers open in the same way. Every process pool (`mg_run`, `mg_fit`, cluster coordinator
  and `mg_cluster_worker`) now starts its processes with `forkserver` where the default is `fork` (Linux before Python
  3.14); macOS keeps `spawn`.
- `mg_cluster_worker` stopped at once with `ConnectionRefusedError` when the address file was left by an earlier
  (killed) run; it now waits for the coordinator of the new run until `--wait_timeout`.
- `fit_summary.csv` is replaced atomically after every evaluation (a fit killed while writing it could leave a
  truncated table); leftover temporary files of a killed fit are removed at the next start.
- `pytest` from the repository root no longer collects scripts from local scratch folders (`testpaths`).
- `mg_plot --overlay --plot_differences`: the legend of the difference axis
  no longer covers the legend of the profiles.
- `mg_plot --dual_plot` cut off the axis labels of the tall figure.
- The built-in models `silica_air`, `silica_100nm_D2O`, `lamellas_and_spheres`,
  `hexagonal_spheres` and `depthsensitivitysample` used the BornAgain 21 API
  (`ba.MultiLayer`, `ba.LayerRoughness`) and failed with BornAgain 22 and later;
  they have BornAgain 21 and 22-23 implementations now.
- A parallel process killed e.g. by the out-of-memory killer made the run wait
  forever; the run now stops with an error.
- Identical random numbers in all worker processes on Linux (the outgoing
  direction jitter and the resolution smearing were correlated between
  processes).
- Particles missing the sample (`--allow_sample_miss`) were moved to the plane
  of the sample surface, far away for a grazing beam, and lost.
- Sample orientations 0 and 2 were mixed up between the simulation and the
  detector image rotation.
- 1D Qz slices summed one bin more than the requested range.
- The polarisation analyser used the pre-22 BornAgain interface, which fails
  with BornAgain 23.
- The built-in model `silica_100nm_air` failed with BornAgain 22 and later
  (`ba.MultiLayer` was replaced by `ba.Sample`; the lattice size must be an
  integer).
