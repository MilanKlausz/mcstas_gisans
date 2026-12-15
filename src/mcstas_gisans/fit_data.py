"""
The measured data of mg_fit and the incident particles: the exposure (--proton_charge, --reactor_power), the measured detector images or TOF events with their masks and wavelength slices, and the loading and preconditioning of the MCPL particles. (Split from fit.py, review D-01.)
"""
import logging
import numpy as np
from typing import Any, Optional, Sequence, Tuple
from .coordinates import sample_normal_of
from .exposure import equivalent_experiment_time
from .fit_loss import band_description, has_qz_band, qz_band, qz_band_indices
from .input_output import get_particles
from .masking import apply_mask, exit_angle_band_pixels, get_mask
from .nexus_reader import read_nexus_raw, warn_if_duration_mismatch
from .parameters import angle_window_extent, angle_window_margin, build_instrument
from .preconditioning import precondition

logger = logging.getLogger(__name__)


def resolve_exposure(args: Any) -> None:
    """--proton_charge / --reactor_power (exposure.py): replace args.experiment_time by the equivalent time at the source
    strength of the McStas model, which the rest of mg_fit multiplies the simulated rates with; the given time stays in
    args._experiment_time_given (the measurement time compared with the files' durations)."""
    if getattr(args, 'proton_charge', None) is None and getattr(args, 'reactor_power', None) is None:
        return
    from .instrument_defaults import get_instrument_parameters
    args._experiment_time_given = args.experiment_time
    args.experiment_time = equivalent_experiment_time(args, get_instrument_parameters(args))



def measurement_time(args: Any) -> Optional[float]:
    """The measurement time given by the user (for the comparison with the durations in the files)."""
    return getattr(args, '_experiment_time_given', args.experiment_time)



def prepare_experimental_data(args: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Prepare and load experimental NeXus data and apply masks.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments.

    Returns
    -------
    tuple
        (hist_nxs, hist_nxs_error, y_edges_nxs, z_edges_nxs, mask, hist_nxs_raw, hist_nxs_error_raw)
    """
    if getattr(args, 'wavelength_slice', None):
        return prepare_tof_experimental_data(args)

    wavelength_val = args.wavelength_selected if args.wavelength_selected else (args.wavelength if args.wavelength else 6.0)

    from .instrument import Instrument
    from .instrument_defaults import get_instrument_parameters
    instr_params = get_instrument_parameters(args)
    instrument = Instrument(instr_params, args.alpha, wavelength_val, sample_normal_of(args), args.wfm, args.no_gravity)

    nxs_paths = args.nxs if isinstance(args.nxs, list) else [args.nxs]
    nxs_data_path = getattr(args, 'nxs_data_path', None)

    logger.info(f"Loading experimental NeXus data from {len(nxs_paths)} file(s):")
    hist_list = []
    y_edges_nxs, z_edges_nxs = None, None
    for path in nxs_paths:
        try:
            hist, _, y_edges_nxs, z_edges_nxs = instrument.image_in_sample_frame(read_nexus_raw(path, nxs_data_path))
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from None
        logger.info(f"  {path}: shape={hist.shape}, counts={np.sum(hist):.0f}")
        hist_list.append(hist)

    if len(hist_list) > 1:
        shapes = {h.shape for h in hist_list}
        if len(shapes) > 1:
            raise ValueError(f"Incompatible NeXus data shapes across files: {shapes}")

    hist_nxs_raw = np.sum(hist_list, axis=0)
    hist_nxs_error_raw = np.sqrt(hist_nxs_raw)
    logger.info(f"Summed NeXus dataset of shape {hist_nxs_raw.shape}, total counts={np.sum(hist_nxs_raw):.0f}")

    warn_if_duration_mismatch(nxs_paths, measurement_time(args), label=f"{len(nxs_paths)} --nxs file(s)")

    mask = get_mask(
        y_edges_nxs, z_edges_nxs,
        mask_qy_range=args.mask_qy_range,
        qy_min_cut=args.mask_qy_min_cut, qy_max_cut=args.mask_qy_max_cut,
        qz_min_cut=args.mask_qz_min_cut, qz_max_cut=args.mask_qz_max_cut,
        exclude_q_box=args.mask_exclude_q_box,
        include_q_box=args.mask_include_q_box,
        shape=hist_nxs_raw.shape
    )
    if getattr(args, 'mask_exit_angle_band', None) is not None:
        band_pixels = _exit_angle_band_image(instrument, wavelength_val, args.mask_exit_angle_band, hist_nxs_raw.shape)
        logger.info(f"--mask_exit_angle_band {args.mask_exit_angle_band[0]:g} {args.mask_exit_angle_band[1]:g}: "
                    f"{int(np.sum(band_pixels))} pixels have their exit angle in the band at {wavelength_val:g} AA")
        mask &= band_pixels
    # the pixels of the 1D band of the exit angle (qz_band_profile)
    args.band_pixels = None if getattr(args, 'band_exit_angle', None) is None else \
        _exit_angle_band_image(instrument, wavelength_val, args.band_exit_angle, hist_nxs_raw.shape)

    hist_nxs = apply_mask(hist_nxs_raw, mask, np.nan)
    hist_nxs_error = apply_mask(hist_nxs_error_raw, mask, 0.0)
    n_unmasked = int(np.sum(np.isfinite(hist_nxs)))
    logger.info(f"Unmasked detector pixels used for the comparison: {n_unmasked}")
    if n_unmasked == 0 and not args.mask_view:
        raise ValueError("The mask excludes every detector pixel; nothing is left to compare.")
    if has_qz_band(args):
        # the pixels of the 1D losses (qz_band_profile): the unmasked ones within the band
        _print_qz_band(args, hist_nxs, z_edges_nxs, band=args.band_pixels)

    if getattr(args, 'simulate_mask_angle_range', False):
        _set_mask_angle_range(args, instrument, mask)  # the Q bins are the detector pixels
    else:
        args.direction_keep_pixels = None

    return hist_nxs, hist_nxs_error, y_edges_nxs, z_edges_nxs, mask, hist_nxs_raw, hist_nxs_error_raw



def _set_mask_angle_range(args: Any, instrument: Any, pixel_mask: np.ndarray, raw: bool = False) -> None:
    """
    --simulate_mask_angle_range: the range enclosing the unmasked (True) detector pixels of pixel_mask (rotated detector
    image [iy_BA, iz_BA]; with raw, the pixels in the flat detector order of the ray tracing, any detector) as seen from
    the sample centre; with --simulate_mask_angle_range_factor auto every neutron gets its own window of directions
    that can reach it (neutron_angle_windows, in process_particles), with a numeric factor the range scaled by it is
    simulated.
    """
    detector = instrument.detector
    if raw and detector.single_panel:
        pixel_mask, raw = detector.coords.rotate_detector_image(np.asarray(pixel_mask).reshape(detector.histogram_shape)), False
    if raw:
        selected = np.flatnonzero(np.asarray(pixel_mask, dtype=bool).reshape(-1))
        angle_range = lambda factor=1.0: detector.get_pixels_angle_range(selected, factor)
    else:
        angle_range = lambda factor=1.0: instrument.get_masked_angle_range(pixel_mask, factor=factor)
    args.mask_angle_range = list(angle_range())
    factor = getattr(args, 'simulate_mask_angle_range_factor', 'auto')
    if factor == 'auto':
        args.angle_window_region = list(args.mask_angle_range)
        args.angle_range = args.mask_angle_range  # replaced by the union of the windows (_set_simulated_angle_range)
    else:
        args.angle_window_region = None  # (args2 of a joint fit is a copy of args)
        args.angle_range = list(angle_range(factor))
    fmt = lambda r: f"horiz=[{r[0]:.4f}, {r[1]:.4f}], vert=[{r[2]:.4f}, {r[3]:.4f}]"
    logger.info(f"Mask angle range [deg] (the unmasked pixels seen from the sample centre): {fmt(args.mask_angle_range)}"
                + ("" if factor == 'auto' else f"; simulated with factor {factor:g}: {fmt(args.angle_range)}"))
    # the unmasked pixels in the raw detector frame of the ray tracing (run.directions_reaching_region): the
    # outgoing directions aimed only at masked pixels are not simulated (unless --keep_masked_directions)
    if getattr(args, 'keep_masked_directions', False):
        args.direction_keep_pixels = None
    else:
        args.direction_keep_pixels = np.asarray(pixel_mask, dtype=bool).reshape(-1) if raw else raw_pixel_mask(instrument, pixel_mask)



def raw_pixel_mask(instrument: Any, mask: np.ndarray) -> np.ndarray:
    """
    The mask of the compared image (the rotated detector image of run_simulation_evaluation) in the raw NeXus pixel
    frame [ix, iy] of the ray tracing.
    """
    det = instrument.detector
    raw_index = np.arange(det.pixels_x_nexus * det.pixels_y_nexus).reshape(det.pixels_x_nexus, det.pixels_y_nexus)
    rotated = det.coords.rotate_detector_image(raw_index)
    if rotated.shape != mask.shape:
        raise ValueError(f"The mask {mask.shape} does not match the detector image {rotated.shape}.")
    keep = np.zeros(raw_index.size, dtype=bool)
    keep[rotated[np.asarray(mask, dtype=bool)]] = True
    return keep.reshape(raw_index.shape)



def _exit_angle_band_image(instrument: Any, wavelength: float, band: Sequence[float], shape: Tuple[int, int]) -> np.ndarray:
    """The pixels of an exit-angle band (masking.exit_angle_band_pixels) as the rotated detector image of the measurement."""
    image = instrument.detector.coords.rotate_detector_image(exit_angle_band_pixels(instrument, wavelength, band))
    if image.shape != tuple(shape):
        raise ValueError(f"The detector image of the exit-angle band {image.shape} does not match the measured image {shape}.")
    return image



def _print_qz_band(args: Any, hist_nxs: np.ndarray, z_edges_nxs: np.ndarray, what: str = "pixels",
                   band: Optional[np.ndarray] = None) -> None:
    """Print the unmasked bins of the band of the 1D losses (qz_band_profile: the Qz band, or the pixels of band); stop
    if --fit_objective 1d has none."""
    if band is None:
        i0, i1 = qz_band_indices(*qz_band(args), z_edges_nxs)
        in_band = np.isfinite(hist_nxs[:, i0:i1 + 1])
        name = f"Qz band of the 1D losses: [{z_edges_nxs[i0]:.4f}, {z_edges_nxs[i1 + 1]:.4f}] 1/nm"
        counts = np.nansum(hist_nxs[:, i0:i1 + 1])
    else:
        in_band = np.isfinite(hist_nxs) & band
        name = f"Band of the 1D losses ({band_description(args)})"
        counts = np.sum(hist_nxs[in_band])
    n_band = int(np.sum(in_band))
    logger.info(f"{name}: {n_band} unmasked {what} in {int(np.sum(np.any(in_band, axis=1)))} Qy bins, {counts:.0f} counts")
    if n_band == 0 and not args.mask_view:
        if getattr(args, 'fit_objective', '2d') == '1d':
            raise ValueError(f"The band of the 1D profile ({band_description(args)}) has no unmasked pixel: nothing is "
                             "left to compare with --fit_objective 1d.")
        logger.warning(f"WARNING: the band of the 1D profile ({band_description(args)}) has no unmasked pixel; the 1D losses are "
                       "not defined (NaN).")



def prepare_tof_experimental_data(args: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    TOF instruments (--wavelength_slice): load the measured TOF events of the --nxs file(s) (summed; binned into the
    TOF bins of the file, nexus_reader.read_sans2d_tof_counts: the reader of mg_plot), build the
    wavelength slices (tof_slices.build_wavelength_slices) and their measured Q histograms with the masks, and store
    them in args.tof_slices (and the TOF bin edges [s] of the simulated histograms in args.tof_bin_edges).

    The mask of a slice keeps the Q bins that are unmasked by the --mask_* options and receive counts from at least one
    (pixel, TOF bin) of the slice (the coverage of the detector at the wavelengths of the slice). The --mask_* options
    apply to every slice; --mask_exit_angle_band selects the pixels of each slice at its centre wavelength (the
    pixel_selection of the slice), and --band_exit_angle the pixels of its 1D profile (profile_pixels, profile_hist_nxs,
    profile_unit). With --intensity_factor_spectrum, args.tof_intensity_factors holds the factor of every simulated
    (pixel, TOF bin).

    Returns
    -------
    tuple
        (hist_nxs, hist_nxs_error, y_edges_nxs, z_edges_nxs, mask, hist_nxs_raw, hist_nxs_error_raw) of the first slice,
        as prepare_experimental_data.
    """
    from .instrument import Instrument
    from .instrument_defaults import get_instrument_parameters
    from .nexus_reader import read_tof_counts
    from .tof_slices import (build_wavelength_slices, intensity_factors_of_tof_bins, read_intensity_factor_spectrum,
                             tof_bin_wavelengths)

    instr_params = get_instrument_parameters(args)
    instrument = Instrument(instr_params, args.alpha, None, sample_normal_of(args), args.wfm, args.no_gravity)
    detector = instrument.detector
    modules = [bank.name for bank in detector.banks] if len(detector.banks) > 1 else None

    nxs_paths = args.nxs if isinstance(args.nxs, list) else [args.nxs]
    logger.info(f"Loading experimental TOF data from {len(nxs_paths)} file(s):")
    counts, tof_edges = None, None
    for path in nxs_paths:
        data = read_tof_counts(path, getattr(args, 'nxs_format', 'auto'), modules)
        # place the pixels of the file in the detector (the shared code, not the reader: review C-06)
        index, found = detector.flat_index_of(data['detector_number'])
        if not np.all(found):
            raise ValueError(f"{path}: {int(np.count_nonzero(~found))} pixel numbers of the file are not pixels of the "
                             f"instrument detector (e.g. {data['detector_number'][~found][:3].tolist()}); check -i and "
                             "the detector definition (first_detector_number).")
        if len(np.unique(index)) != detector.n_pixels:
            raise ValueError(f"{path}: the file has {len(np.unique(index))} of the {detector.n_pixels} pixels of the "
                             "instrument detector.")
        placed = np.zeros((detector.n_pixels, data['counts'].shape[-1]), dtype=np.int64)
        np.add.at(placed, index, data['counts'])
        if tof_edges is None:
            tof_edges, counts = data['tof_edges'], placed
        elif len(data['tof_edges']) != len(tof_edges) or not np.allclose(data['tof_edges'], tof_edges):
            raise ValueError(f"The TOF bins of {path} differ from those of {nxs_paths[0]}: the files cannot be summed.")
        else:
            counts += placed
        distance = data.get('rear_detector_distance')
        logger.info(f"  {path}: '{data['title']}', {placed.sum():.0f} counts on the detector, "
                    f"{len(tof_edges) - 1} TOF bins {tof_edges[0] * 1e3:.4g}-{tof_edges[-1] * 1e3:.4g} ms"
                    + (f", duration {data['duration']:.0f} s" if data.get('duration') is not None else '')
                    + (f", sample-detector distance {distance:.4f} m" if distance is not None else ''))
        if distance is not None and abs(distance - instrument.sample_detector_distance) > 0.002:
            logger.warning(f"WARNING: the sample-detector distance of {path} ({distance:.4f} m) differs from that of the "
                           f"instrument ({instrument.sample_detector_distance:.4f} m, --instrument_sample_detector_distance).")
    warn_if_duration_mismatch(nxs_paths, measurement_time(args), label=f"{len(nxs_paths)} --nxs file(s)")

    source_sample_distance = instrument.nominal_source_sample_distance
    mask_band = getattr(args, 'mask_exit_angle_band', None)
    from .cli_common import q_bin_edges
    slices, first_bin, last_bin = build_wavelength_slices(
        instrument, tof_edges, args.wavelength_slice, source_sample_distance, exit_angle_band=mask_band,
        q_edges=(q_bin_edges(getattr(args, 'qy_bins', None)), q_bin_edges(getattr(args, 'qz_bins', None))))
    for wavelength_slice in slices:
        logger.info(f"Wavelength slice {wavelength_slice.label}: Q grid Qy {len(wavelength_slice.y_edges) - 1} bins "
                    f"{wavelength_slice.y_edges[0]:.5g} to {wavelength_slice.y_edges[-1]:.5g}, Qz {len(wavelength_slice.z_edges) - 1} "
                    f"bins {wavelength_slice.z_edges[0]:.5g} to {wavelength_slice.z_edges[-1]:.5g} 1/nm "
                    f"({'--qy_bins/--qz_bins' if getattr(args, 'qy_bins', None) or getattr(args, 'qz_bins', None) else 'uniform, one pixel wide at the slice centre, covering the slice'})")
    args.tof_bin_edges = tof_edges[first_bin:last_bin + 1]
    measured = counts[:, first_bin:last_bin].astype(np.float64)
    conversion = (f"the wavelength lookup table {instrument.wavelength_table.source} at L1 + L2"
                  if instrument.wavelength_table is not None else "lambda = h t / (m (L1 + L2))")
    logger.info(f"Wavelength of the TOF bins: {conversion}, L1 = {source_sample_distance:g} m, L2 = sample-pixel "
                f"distance; TOF bins {first_bin}-{last_bin - 1} ({args.tof_bin_edges[0] * 1e3:.4g}-{args.tof_bin_edges[-1] * 1e3:.4g} ms) "
                f"are simulated")
    args.tof_intensity_factors = None
    if getattr(args, 'intensity_factor_spectrum', None):
        spectrum = read_intensity_factor_spectrum(args.intensity_factor_spectrum)
        args.tof_intensity_factors = intensity_factors_of_tof_bins(
            spectrum, tof_bin_wavelengths(instrument, args.tof_bin_edges, source_sample_distance), args.wavelength_slice)
        logger.info(f"Intensity factor spectrum {args.intensity_factor_spectrum}: {len(spectrum[0])} points, "
                    f"{spectrum[0][0]:g}-{spectrum[0][-1]:g} AA; the factor at the centre of the slices: "
                    + ", ".join(f"{np.interp(0.5 * (a + b), *spectrum):.4g}" for a, b in args.wavelength_slice))
    profile_band = getattr(args, 'band_exit_angle', None)
    all_pixels = np.ones(detector.n_pixels, dtype=bool)

    used_pixels = np.zeros(detector.histogram_shape, dtype=bool)
    for wavelength_slice in slices:
        centre = 0.5 * (wavelength_slice.lambda_min + wavelength_slice.lambda_max)
        if mask_band is not None:
            logger.info(f"Wavelength slice {wavelength_slice.label}: {int(np.sum(wavelength_slice.pixel_selection))} pixels have "
                        f"their exit angle in --mask_exit_angle_band {mask_band[0]:g} {mask_band[1]:g} at {centre:g} AA")
        hist_raw = wavelength_slice.to_q(measured, pixels=all_pixels)  # every pixel, for the mask view
        hist_error_raw = np.sqrt(hist_raw)
        mask = get_mask(
            wavelength_slice.y_edges, wavelength_slice.z_edges,
            mask_qy_range=args.mask_qy_range,
            qy_min_cut=args.mask_qy_min_cut, qy_max_cut=args.mask_qy_max_cut,
            qz_min_cut=args.mask_qz_min_cut, qz_max_cut=args.mask_qz_max_cut,
            exclude_q_box=args.mask_exclude_q_box,
            include_q_box=args.mask_include_q_box,
            shape=hist_raw.shape
        ) & wavelength_slice.coverage
        wavelength_slice.hist_nxs_raw, wavelength_slice.hist_nxs_error_raw = hist_raw, hist_error_raw
        # the compared counts: those of the pixel selection (--mask_exit_angle_band) only, which can share a Q bin with
        # other pixels at other wavelengths of the slice
        hist = hist_raw if wavelength_slice.pixel_selection is None else wavelength_slice.to_q(measured)
        wavelength_slice.hist_nxs = apply_mask(hist, mask, np.nan)
        wavelength_slice.hist_nxs_error = apply_mask(np.sqrt(hist), mask, 0.0)
        wavelength_slice.mask = mask
        n_unmasked = int(np.sum(mask))
        logger.info(f"Wavelength slice {wavelength_slice.label}: {wavelength_slice.n_tof_bins} TOF bins, {np.sum(hist_raw):.0f} counts in "
                    f"its Q grid ({np.sum(wavelength_slice.coverage)} Q bins with counts of the detector, {n_unmasked} unmasked, "
                    f"{np.nansum(wavelength_slice.hist_nxs):.0f} counts in them)")
        if n_unmasked == 0 and not args.mask_view:
            raise ValueError(f"The mask excludes every Q bin of the wavelength slice {wavelength_slice.label}; nothing is left to compare.")
        if profile_band is not None:
            # the 1D profile: the (pixel, TOF bin) of the pixels of the band (and of the pixel selection) in unmasked Q bins
            pixels = exit_angle_band_pixels(instrument, centre, profile_band).ravel()
            if wavelength_slice.pixel_selection is not None:
                pixels = pixels & wavelength_slice.pixel_selection
            wavelength_slice.profile_pixels = pixels
            wavelength_slice.profile_unit = wavelength_slice.background_unit_of(pixels)
            wavelength_slice.profile_hist_nxs = apply_mask(wavelength_slice.to_q(measured, pixels=pixels),
                                                           mask & (wavelength_slice.profile_unit > 0), np.nan)
            _print_qz_band(args, wavelength_slice.profile_hist_nxs, wavelength_slice.z_edges, what="Q bins",
                           band=np.ones(wavelength_slice.q_shape, dtype=bool))
        elif has_qz_band(args):
            _print_qz_band(args, wavelength_slice.hist_nxs, wavelength_slice.z_edges, what="Q bins")
        used_pixels |= wavelength_slice.used_pixels(mask)
    args.tof_slices = slices

    if getattr(args, 'simulate_mask_angle_range', False):
        # the detector pixels with a TOF bin of a slice in an unmasked Q bin
        _set_mask_angle_range(args, instrument, used_pixels, raw=True)
    else:
        args.direction_keep_pixels = None

    first = slices[0]
    return first.hist_nxs, first.hist_nxs_error, first.y_edges, first.z_edges, first.mask, first.hist_nxs_raw, first.hist_nxs_error_raw



def load_and_precondition_particles(args: Any) -> Tuple[Any, str, Any]:
    """
    Load particle data and precondition it.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments.

    Returns
    -------
    tuple
        (particles, particle_type, mcpl_metadata)
    """
    from .tof_filtering import get_tof_filtering_limits
    tof_limits = get_tof_filtering_limits(args)
    particles, particle_type, mcpl_metadata = get_particles(
        args.filename, args.intensity_factor, tof_limits, args.input_weight_limit, use_polarization=args.use_polarization
    )
    particles = precondition(particles, args)
    slices = getattr(args, 'tof_slices', None)
    if slices and len(particles):
        # TOF: only the neutrons that can be detected in a TOF bin of a wavelength slice
        from .tof_slices import particles_reaching_slices
        instrument = build_instrument(args, particle_type)
        reaching = particles_reaching_slices(particles, instrument, slices, instrument.nominal_source_sample_distance)
        logger.info(f"{int(np.sum(reaching))} of the {len(particles)} preconditioned particles can be detected in the wavelength slice(s) "
                    f"and are simulated.")
        particles = particles[reaching]
    if len(particles) == 0:
        raise ValueError("No incident particles are left to simulate (none hit the sample, or none can reach the wavelength slices). "
                         "Check --alpha, the sample size and --sample_orientation, or use --allow_sample_miss.")
    logger.info(f"Loaded and preconditioned {len(particles)} particles.")
    return particles, particle_type, mcpl_metadata



def _set_simulated_angle_range(args: Any, particles: np.ndarray, particle_type: str) -> None:
    """
    --simulate_mask_angle_range, once the particles are known: the per-neutron outgoing-angle windows of the
    neutrons hitting the sample (neutron_angle_windows) are calculated and their size and union printed. With
    --simulate_mask_angle_range_factor auto they are simulated (args.angle_range is set to their union, for
    information); with a numeric factor its range (set by prepare_experimental_data) is kept, and a warning is printed
    where it does not contain the union, i.e. where rays reaching the unmasked region are not simulated.
    """
    instrument = build_instrument(args, particle_type)  # the outgoing directions may not be chosen yet (--sampling)
    region = getattr(args, 'mask_angle_range', None) or args.angle_range
    factor = getattr(args, 'simulate_mask_angle_range_factor', 'auto')
    union, (size_h, size_v) = angle_window_extent(args, particles, instrument, region)
    logger.info(f"Outgoing-angle window of each neutron (the directions that can reach the mask angle range, "
                f"+-{angle_window_margin(instrument):.4f} for the resolution): {size_h:.4f} x {size_v:.4f} deg; "
                f"their union: horiz=[{union[0]:.4f}, {union[1]:.4f}], vert=[{union[2]:.4f}, {union[3]:.4f}] "
                f"({union[1] - union[0]:.4f} x {union[3] - union[2]:.4f} deg)")
    if factor == 'auto':
        args.angle_range = union
        return
    names = ('horizontal minimum', 'horizontal maximum', 'vertical minimum', 'vertical maximum')
    short = [f"{name} {used:.4f} (union {needed:.4f})" for i, (name, used, needed) in enumerate(zip(names, args.angle_range, union))
             if (used > needed + 1e-9 if i % 2 == 0 else used < needed - 1e-9)]
    if short:
        logger.warning(f"WARNING: the simulated angle range of --simulate_mask_angle_range_factor {factor} does not contain the "
                       f"union of the per-neutron windows: {'; '.join(short)} [deg]. Rays reaching the edge of the unmasked "
                       f"region are missing ('auto' simulates the window of each neutron).")
