"""
Find the detector centre offset from a measured direct-beam NeXus file.

The offset is the position of the detector centre relative to the undeflected nominal
beam axis through the sample (NeXus frame, metres). It is a property of the detector
position only, so it does not depend on the sample orientation. It is computed directly
in real space: the unscattered beam lands at the point where the undeflected beam axis
(tilted by the beam angle) hits the detector plane, lowered by the gravity drop at the
given wavelength; the offset places the measured intensity centroid on that point.
Together with the Q convention of Instrument.calculate_q_from_nexus_positions this puts
the measured direct beam exactly at Q = 0.
"""

import logging
import sys
import copy
import os
import json
import datetime
import numpy as np

from .nexus_reader import read_nexus_raw
from .instrument import Instrument
from .instrument_defaults import instrument_defaults, default_detector

logger = logging.getLogger(__name__)


BEAM_WINDOW_WIDTHS = 3.0  # automatic direct-beam window: half-sizes of this many RMS widths of the beam, per axis
SPECULAR_ALONG_FACTOR = 1.5  # automatic specular window: the direct-beam half-size across the normal, this times it along
INITIAL_WINDOW_PIXELS = 5  # half-size [pixels] of the first window around the starting point
EDGE_WARNING_FRACTION = 0.01  # warn if this fraction of a window's counts lies in detector pixels at the window's cut edge


def find_required_centre_offset(filepath, beam_angle=None, wavelength=6.0, sample_orientation=1, instrument_name='d22', nxs_data_path=None, beam_window=None):
    """
    Detector centre offset [x, y] (m, NeXus frame) that reproduces a measured direct beam.

    Parameters
    ----------
    filepath : str
        Path to the NeXus file of the direct-beam measurement.
    beam_angle : float, optional
        Beam angle in degrees (angle of the incident beam above the nominal axis in the
        plane of incidence, towards the sample surface normal). Default: the instrument's
        configured 'beam_angle', or 0.0.
    wavelength : float, optional
        Wavelength of the direct-beam measurement in Angstrom (default: 6.0). Only enters
        through the gravity drop.
    sample_orientation : int, optional
        Sample orientation (0, 1, 2). Only defines the plane in which the beam angle acts.
    instrument_name : str, optional
        The name of the instrument key in instrument_defaults (default: 'd22').
    nxs_data_path : str, optional
        Explicit HDF5 path to the detector data inside the NeXus file.
    beam_window : sequence of 2 floats, optional
        Half-sizes [m] of the rectangular centroid window along the detector x and y axes
        (default: BEAM_WINDOW_WIDTHS RMS widths of the beam, see beam_spot).

    Returns
    -------
    centre_offset : np.ndarray
        The detector centre offset [x, y] in metres.
    """
    if instrument_name not in instrument_defaults:
        raise ValueError(f"Unknown instrument '{instrument_name}'. Available: {list(instrument_defaults)}")
    params = copy.deepcopy(instrument_defaults[instrument_name])
    params.setdefault('detector', copy.deepcopy(default_detector))
    params['detector']['direct_beam_centre_offset'] = [0.0, 0.0]
    if beam_angle is not None:
        params['beam_angle'] = beam_angle
    instrument = Instrument(params, 0.0, wavelength, sample_orientation)
    det = instrument.detector

    raw = read_nexus_raw(filepath, nxs_data_path)
    if raw.shape != (det.pixels_x_nexus, det.pixels_y_nexus):
        raise ValueError(f"Detector image shape {raw.shape} does not match the '{instrument_name}' detector "
                         f"({det.pixels_x_nexus}, {det.pixels_y_nexus}).")
    total = raw.sum()
    if total <= 0:
        raise ValueError(f"No counts in the detector image of {filepath}.")

    spot = beam_spot(raw, det, beam_window, label=f"direct beam of {filepath}")
    centroid = spot['centre']
    how = "as given" if beam_window is not None else f"{BEAM_WINDOW_WIDTHS:g} RMS widths of the beam"
    logger.info(f"Direct-beam window: +-{spot['half'][0] * 1e3:.1f} mm (x) x +-{spot['half'][1] * 1e3:.1f} mm (y), {how}. "
                f"To set it: --beam_window {spot['half'][0]:.4f} {spot['half'][1]:.4f}")

    landing = instrument.direct_beam_landing_point_nexus(wavelength)
    offset = landing[:2] - centroid

    logger.debug(f"Direct-beam centroid relative to the detector centre [m]: [{centroid[0]:.6f}, {centroid[1]:.6f}]")
    logger.debug(f"Predicted landing point of the unscattered beam [m]:      [{landing[0]:.6f}, {landing[1]:.6f}]"
                 f" (beam angle {instrument.beam_angle} deg, wavelength {wavelength} Å)")
    return offset


def _instrument(instrument_name, offset, beam_angle, wavelength, sample_orientation, alpha=0.0, detector_resolution=None,
                detector_efficiency=False):
    params = copy.deepcopy(instrument_defaults[instrument_name])
    params['detector_efficiency'] = bool(detector_efficiency)
    params.setdefault('detector', copy.deepcopy(default_detector))
    params['detector']['direct_beam_centre_offset'] = list(offset)
    if detector_resolution is not None:
        params['detector']['resolution'] = [float(r) for r in detector_resolution]
    if beam_angle is not None:
        params['beam_angle'] = beam_angle
    return Instrument(params, alpha, wavelength, sample_orientation)


def _pixel_coordinates(detector):
    x_rel = (np.arange(detector.pixels_x_nexus) + 0.5) * detector.pixel_size_x_nexus - 0.5 * detector.size_x_nexus
    y_rel = (np.arange(detector.pixels_y_nexus) + 0.5) * detector.pixel_size_y_nexus - 0.5 * detector.size_y_nexus
    return x_rel, y_rel


def _median_filtered(image):
    """The 3x3-median-filtered image (zero outside): an isolated hot pixel is removed, an extended spot keeps its level."""
    padded = np.pad(image, 1)
    neighbours = np.stack([padded[1 + dx:padded.shape[0] - 1 + dx, 1 + dy:padded.shape[1] - 1 + dy]
                           for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
    return np.median(neighbours, axis=0)


def _smoothed_maximum(image, allowed=None):
    """Pixel of the maximum of the 3x3-median-filtered image, optionally among allowed pixels: an isolated hot
    pixel is removed by the median, however many counts it has, while an extended spot keeps its level."""
    filtered = _median_filtered(image)
    if allowed is not None:
        filtered = np.where(allowed, filtered, -np.inf)
    return np.unravel_index(np.argmax(filtered), filtered.shape)


def _window_centroid(image, U, V, centre, half, max_iterations=100):
    """Intensity centroid and RMS width in the rectangle |U - cu| <= half[0], |V - cv| <= half[1], re-centred until it settles."""
    centre = np.asarray(centre, dtype=float)
    for _ in range(max_iterations):
        inside = (np.abs(U - centre[0]) <= half[0]) & (np.abs(V - centre[1]) <= half[1])
        w = np.where(inside, image, 0.0)
        total = w.sum()
        if total <= 0:
            raise ValueError("No counts in the centroid window.")
        new_centre = np.array([(w * U).sum(), (w * V).sum()]) / total
        converged = np.allclose(new_centre, centre, rtol=0, atol=1e-9)
        centre = new_centre
        if converged:
            break
    width = np.sqrt(np.array([(w * (U - centre[0]) ** 2).sum(), (w * (V - centre[1]) ** 2).sum()]) / total)
    return centre, width, inside


def _warn_if_cut(image, inside, label):
    """Warn if the window reaches the detector edge and a noticeable part of its counts lies in the edge pixels."""
    edge = np.zeros(image.shape, dtype=bool)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
    total = image[inside].sum()
    if total > 0 and image[inside & edge].sum() > EDGE_WARNING_FRACTION * total:
        logger.warning(f"WARNING: the {label} reaches the edge of the detector ({100 * image[inside & edge].sum() / total:.1f}% of its "
                       f"counts are in the outermost pixels): the spot may be cut off and its centre biased.")


def beam_spot(image, detector, window=None, label="direct beam"):
    """
    Centre, RMS width and window of the beam spot in a raw detector image [ix, iy] (NeXus frame, m,
    relative to the detector centre). The search starts at the maximum of the 3x3-median-filtered image. The
    centroid is taken in a rectangle aligned with the detector axes and re-centred until it settles;
    by default (window=None) the half-sizes of the rectangle are BEAM_WINDOW_WIDTHS RMS widths of the
    spot along each axis, measured and updated together with the centre, starting from
    INITIAL_WINDOW_PIXELS pixels. This works for any beam and pixel size: a rectangular beam of full
    width W has an RMS width of W/sqrt(12), so 3 RMS widths give a half-size of 0.87 W. An explicit
    window [half_x, half_y] (m) is used as given. Background elsewhere on the detector does not bias
    the result. Returns a dict with 'centre', 'width', 'half' (window half-sizes) and 'inside' (mask).
    """
    x_rel, y_rel = _pixel_coordinates(detector)
    X, Y = np.meshgrid(x_rel, y_rel, indexing='ij')
    i, j = _smoothed_maximum(image)
    centre = np.array([x_rel[i], y_rel[j]])
    pixel = np.array([detector.pixel_size_x_nexus, detector.pixel_size_y_nexus])
    if window is not None:
        half = np.asarray(window, dtype=float)
        centre, width, inside = _window_centroid(image, X, Y, centre, half)
    else:
        half = INITIAL_WINDOW_PIXELS * pixel
        for _ in range(50):
            centre, width, inside = _window_centroid(image, X, Y, centre, half)
            new_half = np.maximum(BEAM_WINDOW_WIDTHS * width, pixel)
            converged = np.allclose(new_half, half, rtol=1e-4, atol=0)
            half = new_half
            if converged:
                break
        centre, width, inside = _window_centroid(image, X, Y, centre, half)
    _warn_if_cut(image, inside, f"window of the {label}")
    return {'centre': centre, 'width': width, 'half': half, 'inside': inside}


def image_statistics(image, detector, window=None):
    """Intensity centroid and RMS width [m] of the beam spot (see beam_spot), and the pixel coordinates."""
    spot = beam_spot(image, detector, window)
    x_rel, y_rel = _pixel_coordinates(detector)
    return spot['centre'], spot['width'], x_rel, y_rel


# ---- per-pixel path: detectors of banks (e.g. the two CSNS VSANS D3 banks) and time-of-flight files ----------------
# The same method as the image path (offset = landing point of the unscattered beam - centroid of the measured spot,
# with the detector at offset 0), on the pixel centres in the lab frame instead of a regular image grid, so that it
# works for any detector form. Pixel positions are projected onto the plane z = sample-detector distance along the
# line from the sample (exact for banks at that distance). For TOF data the counts of a wavelength slice are used, and
# the gravity drop at the count-weighted sqrt(<lambda^2>) of the spot: the drop is proportional to lambda^2, so this is
# the landing point of the centroid of a spot made of all the wavelengths of the slice.

def _projected_positions(instrument, offset=(0.0, 0.0)):
    """Pixel centres (n_pixels, 2) [m], NeXus x and y, projected onto the plane z = sample-detector distance."""
    detector = instrument.detector
    L = instrument.sample_detector_distance
    positions = detector.get_pixel_positions(L)
    return positions[:, :2] * (L / positions[:, 2:3])


def _bank_pitch(bank):
    return np.array([float(np.median(bank.x.upper - bank.x.lower)), float(np.median(bank.y.upper - bank.y.lower))])


def _pixel_maximum(counts, detector):
    """Flat index of the maximum of the per-bank 3x3-median-filtered counts, and the pixel pitch of its bank."""
    for smooth in (_median_filtered, _box_summed):   # the 3x3 sum if the median is zero everywhere (a sparse simulation)
        best, index, pitch = -np.inf, 0, None
        for bank in detector.banks:
            filtered = smooth(counts[bank.offset:bank.offset + bank.n_pixels].reshape(bank.shape)).reshape(-1)
            k = int(np.argmax(filtered))
            if filtered[k] > best:
                best, index, pitch = filtered[k], bank.offset + k, _bank_pitch(bank)
        if best > 0:
            break
    return index, pitch


def _box_summed(image):
    padded = np.pad(image, 1)
    return sum(padded[1 + dx:padded.shape[0] - 1 + dx, 1 + dy:padded.shape[1] - 1 + dy] for dx in (-1, 0, 1) for dy in (-1, 0, 1))


def _bank_edges(detector):
    """True for the pixels on the outer rows and columns of their bank."""
    edge = np.zeros(detector.n_pixels, dtype=bool)
    for bank in detector.banks:
        e = np.zeros(bank.shape, dtype=bool)
        e[0, :] = e[-1, :] = e[:, 0] = e[:, -1] = True
        edge[bank.offset:bank.offset + bank.n_pixels] = e.reshape(-1)
    return edge


def beam_spot_pixels(counts, detector, positions, window=None, label="direct beam", warn=True):
    """
    beam_spot for counts per pixel (n_pixels,) of any detector: centre, RMS width, window half-sizes [m] (lab x, y,
    in the plane of `positions`) and the pixels inside the window. Search from the maximum of the per-bank
    3x3-median-filtered counts, then the same rectangle iteration as beam_spot. Warns if a noticeable part of the
    spot lies in the outer pixels of a bank: the spot may be cut by a bank edge or the gap between banks.
    """
    X, Y = positions[:, 0], positions[:, 1]
    k, pitch = _pixel_maximum(counts, detector)
    centre = positions[k].copy()
    if window is not None:
        half = np.asarray(window, dtype=float)
        centre, width, inside = _window_centroid(counts, X, Y, centre, half)
    else:
        half = INITIAL_WINDOW_PIXELS * pitch
        for _ in range(50):
            centre, width, inside = _window_centroid(counts, X, Y, centre, half)
            new_half = np.maximum(BEAM_WINDOW_WIDTHS * width, pitch)
            converged = np.allclose(new_half, half, rtol=1e-4, atol=0)
            half = new_half
            if converged:
                break
        centre, width, inside = _window_centroid(counts, X, Y, centre, half)
    edge = _bank_edges(detector)
    total = counts[inside].sum()
    if warn and total > 0 and counts[inside & edge].sum() > EDGE_WARNING_FRACTION * total:
        where = "a bank edge or the gap between banks" if len(detector.banks) > 1 else "the edge of the detector"
        logger.warning(f"WARNING: the window of the {label} reaches {where} ({100 * counts[inside & edge].sum() / total:.1f}% of its "
                       f"counts are in the outermost pixels of a bank): the spot may be cut off and its centre biased. "
                       f"With --mcpl the simulation-matched offset does not have this bias (the simulation has the same pixels).")
    return {'centre': centre, 'width': width, 'half': half, 'inside': inside}


def read_direct_beam_pixels(filepath, instrument, nxs_format='auto'):
    """
    Measured counts placed in the instrument's pixels: (counts (n_pixels, n_tof_bins), tof_edges [s], metadata) for a
    TOF file (CSNS VSANS, raw ISIS SANS2D), read by the facility pixel numbers (Detector.flat_index_of).
    """
    from .nexus_reader import read_tof_counts
    detector = instrument.detector
    modules = [bank.name for bank in detector.banks] if len(detector.banks) > 1 else None
    data = read_tof_counts(filepath, nxs_format, modules)
    index, found = detector.flat_index_of(data['detector_number'])
    if not np.all(found):
        raise ValueError(f"{filepath}: {int(np.count_nonzero(~found))} pixel numbers of the file are not pixels of the "
                         f"instrument detector; check --instrument.")
    counts = np.zeros((detector.n_pixels, data['counts'].shape[-1]))
    np.add.at(counts, index, data['counts'])
    return counts, np.asarray(data['tof_edges'], dtype=float), data


def _slice_counts(counts, wavelengths, wavelength_slice):
    """Counts per pixel of the (pixel, TOF bin) cells whose wavelength is in [min, max), and their wavelengths."""
    lo, hi = wavelength_slice
    selected = (wavelengths >= lo) & (wavelengths < hi)
    return np.where(selected, counts, 0.0)


def _effective_wavelength(cell_counts, wavelengths, inside):
    """sqrt(<lambda^2>) of the counts of the pixels inside the window: the drop is proportional to lambda^2."""
    w = cell_counts[inside]
    return float(np.sqrt((w * wavelengths[inside] ** 2).sum() / w.sum()))


def find_centre_offset_pixels(filepath, beam_angle=None, sample_orientation=1, instrument_name='csns_vsans',
                              nxs_format='auto', wavelength_slices=None, beam_window=None):
    """
    Detector centre offset [x, y] (m) from a measured direct beam in a TOF file, for any detector form (banks
    included): per wavelength slice (default: one slice over all TOF bins of the file) the centroid of the spot and
    the landing point of the unscattered beam at the slice's sqrt(<lambda^2>). Returns a dict: 'offset' (mean of the
    slices), 'slices' (list of dicts: slice, offset, centroid, landing, wavelength, counts, half), 'instrument'.
    """
    from .tof_slices import tof_bin_wavelengths
    instrument = _instrument(instrument_name, [0.0, 0.0], beam_angle, None, sample_orientation)
    detector = instrument.detector
    counts, tof_edges, data = read_direct_beam_pixels(filepath, instrument, nxs_format)
    wavelengths = tof_bin_wavelengths(instrument, tof_edges, instrument.nominal_source_sample_distance)
    if counts.sum() <= 0:
        raise ValueError(f"No counts on the detector in {filepath}.")
    positions = _projected_positions(instrument)
    if not wavelength_slices:
        wavelength_slices = [(float(wavelengths.min()), float(np.nextafter(wavelengths.max(), np.inf)))]
    results = []
    for lo, hi in wavelength_slices:
        cells = _slice_counts(counts, wavelengths, (lo, hi))
        image = cells.sum(axis=1)
        if image.sum() <= 0:
            raise ValueError(f"No counts in the wavelength slice {lo}-{hi} AA of {filepath}.")
        spot = beam_spot_pixels(image, detector, positions, beam_window, label=f"direct beam of {filepath}, {lo:g}-{hi:g} AA")
        lam = _effective_wavelength(cells, np.broadcast_to(wavelengths, cells.shape), spot['inside'])
        landing = instrument.direct_beam_landing_point_nexus(lam)
        results.append({'slice': [float(lo), float(hi)], 'offset': landing[:2] - spot['centre'], 'centroid': spot['centre'],
                        'landing': landing[:2], 'wavelength': lam, 'counts': float(image[spot['inside']].sum()),
                        'half': spot['half'], 'width': spot['width']})
        r = results[-1]
        logger.info(f"{lo:5.2f}-{hi:5.2f} AA: centroid ({r['centroid'][0] * 1e3:8.3f}, {r['centroid'][1] * 1e3:8.3f}) mm, "
                    f"sqrt(<lambda^2>) {lam:.3f} AA, landing point ({r['landing'][0] * 1e3:7.3f}, {r['landing'][1] * 1e3:7.3f}) mm, "
                    f"{r['counts']:.0f} counts in +-{spot['half'][0] * 1e3:.1f} x +-{spot['half'][1] * 1e3:.1f} mm -> offset "
                    f"({r['offset'][0] * 1e3:8.3f}, {r['offset'][1] * 1e3:8.3f}) mm")
    offsets = np.array([r['offset'] for r in results])
    if len(results) > 1:
        logger.info(f"Spread of the offsets of the {len(results)} slices (RMS) [mm]: x {offsets[:, 0].std() * 1e3:.3f}, "
                    f"y {offsets[:, 1].std() * 1e3:.3f}")
    return {'offset': offsets.mean(axis=0), 'slices': results, 'instrument': instrument, 'counts': counts,
            'wavelengths': wavelengths, 'tof_edges': tof_edges, 'duration': data.get('duration')}


def simulate_direct_beam_pixels(mcpl_path, offset, beam_angle=None, sample_orientation=1, instrument_name='csns_vsans',
                                seed=0, detector_efficiency=False, particles=None):
    """
    simulate_direct_beam for any detector, with the TOF wavelength of every detected neutron: the rate per pixel
    (n_pixels,), the pixel and wavelength h t / (m (L1 + L2_pixel)) of each detected neutron (t = time at the sample +
    flight time to the pixel, as the measured TOF), their weights, the MCPL info and the instrument.
    """
    from .input_output import get_particles
    from .preconditioning import transform_to_bornagain_coordinate_system, calculate_beam_angle
    from .tof_slices import pixel_path_lengths
    instrument = _instrument(instrument_name, offset, beam_angle, None, sample_orientation,
                             detector_efficiency=detector_efficiency)
    if particles is None:
        particles, _, _ = get_particles(mcpl_path, 1.0, [float('-inf'), float('inf')], 0.0, use_polarization=False)
    p, _, _, _, vx, vy, vz, lam = particles.T[:8]
    info = {'mcpl_beam_angle': calculate_beam_angle(vx, vy, vz, p, sample_orientation),
            'mcpl_mean_wavelength': float(np.average(lam, weights=p)), 'mcpl_total_rate': float(p.sum())}
    particles_ba, _ = transform_to_bornagain_coordinate_system(particles, 0.0, sample_orientation, instrument.beam_angle)
    weight, x, y, z, vx, vy, vz, _, t = particles_ba.T[:9]
    rng = np.random.RandomState(seed)
    pixel, valid, flight = instrument.calculate_pixel_hit(x, y, z, t, vx, vy, vz, rng)
    detected = weight[valid]
    if instrument.detector.efficiency is not None:
        detected = detected * instrument.detector.efficiency(pixel[valid], lam[valid])
    _, path_lengths = pixel_path_lengths(instrument, instrument.nominal_source_sample_distance)
    tof = t[valid] + np.asarray(flight)[valid]
    wavelength = instrument.tof_to_wavelength(tof, path_lengths[pixel[valid]])
    rates = np.bincount(pixel[valid], weights=detected, minlength=instrument.detector.n_pixels)
    return {'rates': rates, 'pixel': pixel[valid], 'wavelength': wavelength, 'weight': detected, 'info': info,
            'instrument': instrument, 'particles': particles}


MATCH_TOLERANCE = 1e-5      # [m] residual at which the iteration of the simulation-matched offset stops
MATCH_ITERATIONS = 8


def compare_pixels_with_simulated_direct_beam(found, mcpl_path, offset, beam_angle=None, sample_orientation=1,
                                              instrument_name='csns_vsans', experiment_time=None,
                                              detector_efficiency=False, figure=None, savename='beam_centre_check'):
    """
    compare_with_simulated_direct_beam for the per-pixel path: per wavelength slice of `found` (find_centre_offset_pixels)
    the centroid residual simulated - measured (same window), the offset that makes the simulation match
    (offset + residual: free of the bias of a spot cut by a bank gap or edge, which the simulation has as well), and the
    intensity factor (measured counts / experiment_time / simulated rate) with experiment_time.
    """
    positions_measured = _projected_positions(found['instrument'])   # offset 0: relative to the detector centre, as the measured centroids
    current, particles = np.asarray(offset, dtype=float), None
    logger.info("\n--- Direct-beam simulation cross-check (per wavelength slice) ---")
    for iteration in range(MATCH_ITERATIONS):
        sim = simulate_direct_beam_pixels(mcpl_path, current, beam_angle, sample_orientation, instrument_name,
                                          detector_efficiency=detector_efficiency, particles=particles)
        particles, instrument = sim['particles'], sim['instrument']
        entries = []
        for r in found['slices']:
            lo, hi = r['slice']
            keep = (sim['wavelength'] >= lo) & (sim['wavelength'] < hi)
            image = np.bincount(sim['pixel'][keep], weights=sim['weight'][keep], minlength=instrument.detector.n_pixels)
            if image.sum() <= 0:
                raise ValueError(f"The simulated direct beam has no neutrons in the slice {lo}-{hi} AA.")
            spot = beam_spot_pixels(image, instrument.detector, positions_measured, r['half'], warn=False)
            residual = spot['centre'] - r['centroid']     # both relative to the detector centre
            entry = {'slice': r['slice'], 'residual': residual, 'simulated_at': current.copy(),
                     'simulation_matched_offset': current + residual, 'width_measured': r['width'], 'width_simulated': spot['width']}
            if experiment_time:
                cells = _slice_counts(found['counts'], found['wavelengths'], (lo, hi))
                entry['intensity_factor'] = float(cells.sum() / experiment_time / image.sum())
            entries.append(entry)
        mean_residual = np.mean([e['residual'] for e in entries], axis=0)
        if iteration == 0:
            first = entries
        if np.all(np.abs(mean_residual) < MATCH_TOLERANCE):
            break
        current = current + mean_residual   # the simulated spot is a step function of the offset for a beam narrower
                                            # than a pixel: simulate again at the matched offset until it settles
    else:
        logger.warning(f"WARNING: the simulation-matched offset did not settle within {MATCH_ITERATIONS} simulations "
                       f"(last residual {mean_residual[0] * 1e3:+.3f}, {mean_residual[1] * 1e3:+.3f} mm).")
    results = {'info': sim['info'], 'slices': entries, 'iterations': iteration + 1}
    for e0, e in zip(first, entries):
        lo, hi = e['slice']
        logger.info(f"{lo:5.2f}-{hi:5.2f} AA: residual simulated - measured at the found offset ({e0['residual'][0] * 1e3:+.3f}, "
                    f"{e0['residual'][1] * 1e3:+.3f}) mm; RMS width measured / simulated x {e['width_measured'][0] * 1e3:.2f} / "
                    f"{e['width_simulated'][0] * 1e3:.2f}, y {e['width_measured'][1] * 1e3:.2f} / {e['width_simulated'][1] * 1e3:.2f} mm; "
                    f"simulation-matched offset [{e['simulation_matched_offset'][0]:.6f}, {e['simulation_matched_offset'][1]:.6f}]"
                    + (f"; intensity factor {e['intensity_factor']:.4f}" if experiment_time else ""))
    matched = np.array([e['simulation_matched_offset'] for e in entries])
    results['simulation_matched_offset'] = matched.mean(axis=0)
    logger.info(f"Simulation-matched offset (mean of the slices, {iteration + 1} simulation(s)) [m]: "
                f"[{matched[:, 0].mean():.6f}, {matched[:, 1].mean():.6f}]"
                + (f" (spread {matched[:, 0].std() * 1e3:.3f}, {matched[:, 1].std() * 1e3:.3f} mm)" if len(matched) > 1 else ""))
    logger.info(f"Beam angle: used {instrument.beam_angle:.4f} deg, MCPL estimate {sim['info']['mcpl_beam_angle']:.4f} deg")
    if figure:
        _direct_beam_pixels_figure(found, positions_measured, sim, current, figure, savename)
    return results


def _direct_beam_pixels_figure(found, positions, sim, offset, figure, savename):
    """Measured and simulated direct beam (whole first slice) around the spot: pixel centres coloured by counts."""
    import matplotlib
    if figure != 'show':
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Rectangle
    r = found['slices'][0]
    lo, hi = r['slice']
    measured = _slice_counts(found['counts'], found['wavelengths'], (lo, hi)).sum(axis=1)
    keep = (sim['wavelength'] >= lo) & (sim['wavelength'] < hi)
    simulated = np.bincount(sim['pixel'][keep], weights=sim['weight'][keep], minlength=len(measured))
    simulated = simulated * measured.sum() / max(simulated.sum(), 1e-300)
    reach = 2.5 * np.max(r['half'])
    near = np.all(np.abs(positions - r['centroid']) < reach, axis=1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    vmax = max(measured[near].max(), simulated[near].max())
    for ax, image, title in ((axes[0], measured, 'Measured direct beam'), (axes[1], simulated, 'Simulated (scaled to the measured total)')):
        p = (positions[near] + np.asarray(offset)) * 1e3
        sc = ax.scatter(p[:, 0], p[:, 1], c=np.maximum(image[near], 0.5), s=12, marker='s', cmap='jet',
                        norm=LogNorm(vmin=1, vmax=vmax))
        c = (r['centroid'] + np.asarray(offset)) * 1e3
        ax.plot(*c, 'x', color='k', ms=12, mew=2.5, label='measured centroid')
        ax.add_patch(Rectangle((c[0] - r['half'][0] * 1e3, c[1] - r['half'][1] * 1e3), 2e3 * r['half'][0], 2e3 * r['half'][1],
                               fill=False, ec='k', ls='--', lw=1.2, label='centroid window'))
        ax.set_title(f"{title}, {lo:g}-{hi:g} AA", fontsize=10)
        ax.set_xlabel('x (NeXus, from the beam axis) [mm]')
        ax.set_ylabel('y (NeXus, from the beam axis) [mm]')
        ax.set_aspect('equal')
        ax.legend(fontsize=8)
        fig.colorbar(sc, ax=ax)
    plt.tight_layout()
    if figure == 'show':
        plt.show()
    else:
        path = f"{savename}.{figure}"
        plt.savefig(path, dpi=120)
        logger.info(f"Created {path}")
    plt.close(fig)


def simulate_direct_beam(mcpl_path, offset, beam_angle=None, wavelength=6.0, sample_orientation=1, instrument_name='d22', seed=0,
                         detector_efficiency=False,
                         detector_resolution=None):
    """
    Ray-trace the neutrons of a McStas MCPL file (at the sample position) straight to the detector,
    exactly as mg_run does for a direct-beam simulation (no sample, gravity included), and return
    the raw detector image (sum of weights, i.e. rate per second) and some beam properties.
    detector_resolution: [FWHM_x, FWHM_y] of the Gaussian detector position resolution [m]
    (default: the instrument's).
    """
    from .input_output import get_particles
    from .preconditioning import transform_to_bornagain_coordinate_system, calculate_beam_angle
    instrument = _instrument(instrument_name, offset, beam_angle, wavelength, sample_orientation, detector_resolution=detector_resolution,
                             detector_efficiency=detector_efficiency)
    particles, _, _ = get_particles(mcpl_path, 1.0, [float('-inf'), float('inf')], 0.0, use_polarization=False)
    p, _, _, _, vx, vy, vz, lam = particles.T[:8]
    info = {
        'mcpl_beam_angle': calculate_beam_angle(vx, vy, vz, p, sample_orientation),
        'mcpl_mean_wavelength': float(np.average(lam, weights=p)),
        'mcpl_total_rate': float(p.sum()),
    }
    particles_ba, _ = transform_to_bornagain_coordinate_system(particles, 0.0, sample_orientation, instrument.beam_angle)
    weight, x, y, z, vx, vy, vz, _, t = particles_ba.T[:9]
    rng = np.random.RandomState(seed)  # detector resolution smearing (the numbers of np.random.seed(seed))
    pixel, valid, _ = instrument.calculate_pixel_hit(x, y, z, t, vx, vy, vz, rng)
    image = np.zeros((instrument.detector.pixels_x_nexus, instrument.detector.pixels_y_nexus))
    detected = weight[valid]
    if instrument.detector.efficiency is not None:   # mg_run --detector_efficiency: the same weighting as the run
        detected = detected * instrument.detector.efficiency(pixel[valid], lam[valid])
    np.add.at(image.reshape(-1), pixel[valid], detected)
    return image, info, instrument


def compare_with_simulated_direct_beam(filepath, mcpl_path, offset, beam_angle=None, wavelength=6.0, sample_orientation=1,
                                       instrument_name='d22', nxs_data_path=None, experiment_time=None, figure=None,
                                       savename='beam_centre_check', residual_warning_pixels=0.5, beam_window=None,
                                       profile_resolutions=None, detector_efficiency=False):
    """
    Cross-check the detector offset with a direct-beam simulation of the McStas beam: report the
    centroid residual (simulated - measured), the spot widths, the MCPL beam angle and wavelength,
    and the intensity factor (if experiment_time is given). The offset itself always comes from
    the measurement; a residual points at the McStas model (beam direction/position, slits),
    the beam angle, or the wavelength. Returns a dict of the results.
    With a figure, a second figure '<savename>_profiles' compares horizontal and vertical cuts through the
    beam (linear and log); profile_resolutions (FWHM values [m] of the detector resolution along the NeXus y
    axis, the tubes of D22) adds a simulated beam for each of them.
    """
    measured = read_nexus_raw(filepath, nxs_data_path)
    simulated, info, instrument = simulate_direct_beam(mcpl_path, offset, beam_angle, wavelength, sample_orientation, instrument_name,
                                                       detector_efficiency=detector_efficiency)
    det = instrument.detector
    spot_meas = beam_spot(measured, det, beam_window, label="measured direct beam")
    spot_sim = beam_spot(simulated, det, spot_meas['half'], label="simulated direct beam")  # the same window size
    c_meas, w_meas, c_sim, w_sim = spot_meas['centre'], spot_meas['width'], spot_sim['centre'], spot_sim['width']
    x_rel, y_rel = _pixel_coordinates(det)
    residual = c_sim - c_meas
    pixel = np.array([det.pixel_size_x_nexus, det.pixel_size_y_nexus])

    results = dict(info, residual=residual, residual_pixels=residual / pixel, width_measured=w_meas, width_simulated=w_sim,
                   simulation_matched_offset=np.asarray(offset) + residual)
    logger.info("\n--- Direct-beam simulation cross-check ---")
    logger.info(f"Centroid residual simulated - measured [mm]: x={residual[0]*1e3:+.3f}, y={residual[1]*1e3:+.3f} "
                f"({residual[0]/pixel[0]:+.2f} px, {residual[1]/pixel[1]:+.2f} px)")
    logger.info(f"RMS spot width measured / simulated [mm]: x={w_meas[0]*1e3:.2f} / {w_sim[0]*1e3:.2f}, y={w_meas[1]*1e3:.2f} / {w_sim[1]*1e3:.2f}")
    logger.info(f"Beam angle: used {instrument.beam_angle:.4f} deg, MCPL estimate {info['mcpl_beam_angle']:.4f} deg")
    logger.info(f"Wavelength: given {wavelength:.4f} Å, MCPL mean {info['mcpl_mean_wavelength']:.4f} Å")
    if np.any(np.abs(residual / pixel) > residual_warning_pixels):
        logger.warning(f"WARNING: the simulated direct beam is more than {residual_warning_pixels} pixel off the measured one. The offset "
                       f"above describes the measurement; the difference points at the McStas beam (direction, position, slits), "
                       f"the beam angle or the wavelength. If the McStas beam is known to be right, the offset that makes the "
                       f"simulation match is [{results['simulation_matched_offset'][0]:.6f}, {results['simulation_matched_offset'][1]:.6f}].")
    if abs(info['mcpl_mean_wavelength'] - wavelength) > 0.02 * wavelength:
        logger.warning("WARNING: the mean wavelength of the MCPL file differs from --wavelength by more than 2%: wrong MCPL file or wavelength?")
    if experiment_time:
        measured_rate = measured.sum() / experiment_time
        results['intensity_factor'] = measured_rate / simulated.sum()
        logger.info(f"Intensity factor = measured counts / experiment_time / simulated rate on the detector = "
                    f"{measured.sum():.0f} / {experiment_time} / {simulated.sum():.2f} = {results['intensity_factor']:.4f}")
        from .nexus_reader import warn_if_duration_mismatch
        warn_if_duration_mismatch([filepath], experiment_time, label=filepath)
    if figure:
        _direct_beam_figure(measured, simulated, x_rel + offset[0], y_rel + offset[1], c_meas + offset, c_sim + offset, figure, savename,
                            spot_meas['half'])
        default_res = list(det_resolution_fwhm(instrument))
        sims = [("simulated, detector FWHM %.1f mm (instrument)" % (default_res[1] * 1e3), simulated)]
        for res in profile_resolutions or []:
            if abs(res - default_res[1]) < 1e-9:
                continue
            image, _, _ = simulate_direct_beam(mcpl_path, offset, beam_angle, wavelength, sample_orientation, instrument_name,
                                               detector_efficiency=detector_efficiency,
                                               detector_resolution=[default_res[0], res])
            sims.append(("simulated, detector FWHM %.1f mm" % (res * 1e3), image))
        results['profiles'] = direct_beam_profiles_figure(measured, sims, x_rel, y_rel, figure, f"{savename}_profiles")
    return results


def det_resolution_fwhm(instrument):
    """FWHM [m] of the Gaussian detector position resolution along NeXus x and y."""
    det = instrument.detector
    return np.array([det.sigma_x_nexus, det.sigma_y_nexus], dtype=float) * 2.355   # the factor used by the Detector


def _fwhm(profile, coords):
    """FWHM of a peaked profile, with linear interpolation of the half-maximum crossings."""
    pk = int(np.argmax(profile))
    half = 0.5 * profile[pk]
    left, right = pk, pk
    while left > 0 and profile[left - 1] > half:
        left -= 1
    while right < profile.size - 1 and profile[right + 1] > half:
        right += 1
    step = coords[1] - coords[0]
    x_left = coords[left] - step * (profile[left] - half) / max(profile[left] - profile[left - 1], 1e-30) if left > 0 else coords[0]
    x_right = coords[right] + step * (profile[right] - half) / max(profile[right] - profile[right + 1], 1e-30) \
        if right < profile.size - 1 else coords[-1]
    return abs(x_right - x_left)


def _rms(profile, coords, centre=None, half_window=None):
    """RMS width of a profile within +-half_window of centre (the FWHM of a stepped, pixelated beam profile can be
    misleading; the window keeps far tails and background out)."""
    w = np.maximum(profile, 0)
    if half_window is not None:
        w = np.where(np.abs(coords - centre) <= half_window, w, 0)
    mean = np.average(coords, weights=w)
    return float(np.sqrt(np.average((coords - mean) ** 2, weights=w)))


def direct_beam_profiles_figure(measured, simulations, x_rel, y_rel, figure, savename):
    """
    Horizontal and vertical cuts through the direct beam, measured vs simulated (each scaled to the measured
    total), on linear and logarithmic scales: the horizontal cut sums the rows, the vertical cut the columns,
    within the measured beam's full width at half maximum. The legend gives the RMS width within +-1 measured FWHM
    of the centre (the FWHM of a stepped profile of a few pixels can be misleading) and the FWHM.
    Shows whether the McStas beam (slits, divergence)
    and the detector resolution reproduce the measured beam: the core width and the shape of the edges and tails.
    simulations: list of (label, image). Returns {label: {'fwhm': (x, y), 'rms': (x, y)}} [m] of the cuts (the RMS
    within +-1 measured FWHM of the measured centre).
    """
    import matplotlib
    if figure != 'show':
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ix, iy = np.unravel_index(np.argmax(measured), measured.shape)
    rows = measured[ix, :] >= 0.5 * measured[ix, :].max()     # the measured beam core, along y
    cols = measured[:, iy] >= 0.5 * measured[:, iy].max()     # and along x
    cut_x = lambda image: image[:, rows].sum(axis=1)
    cut_y = lambda image: image[cols, :].sum(axis=0)
    mx, my = cut_x(measured), cut_y(measured)
    cx = np.average(x_rel, weights=np.maximum(mx, 0) * (mx > 0.1 * mx.max()))
    cy = np.average(y_rel, weights=np.maximum(my, 0) * (my > 0.1 * my.max()))
    widths = {'measured': (_fwhm(mx, x_rel), _fwhm(my, y_rel))}
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    colours = ['tab:green', 'tab:orange', 'tab:red', 'tab:purple', 'tab:brown']
    for row, (coords, centre, cut, mcut, name) in enumerate(((x_rel, cx, cut_x, mx, 'horizontal (x)'),
                                                            (y_rel, cy, cut_y, my, 'vertical (y)'))):
        d = (coords - centre) * 1e3
        fw = widths['measured'][row] * 1e3
        lim = 1.2 * fw + 40
        for ax in axes[row]:
            ax.errorbar(d, mcut, yerr=np.sqrt(np.maximum(mcut, 1)), fmt='o', ms=3, color='blue',
                        label='measured (RMS %.1f mm, FWHM %.1f mm)' % (_rms(mcut, coords, centre, fw / 1e3) * 1e3, fw))
        for i, (label, image) in enumerate(simulations):
            scaled = image * measured.sum() / image.sum()
            scut = cut(scaled)
            fw_sim = (_fwhm(cut_x(scaled), x_rel), _fwhm(cut_y(scaled), y_rel))
            widths[label] = fw_sim
            for ax in axes[row]:
                ax.step(d, scut, where='mid', color=colours[i % len(colours)],
                        label='%s (RMS %.1f mm, FWHM %.1f mm)' % (label, _rms(scut, coords, centre, fw / 1e3) * 1e3, fw_sim[row] * 1e3))
        for ax, scale in zip(axes[row], ('linear', 'log')):
            ax.set_yscale(scale)
            ax.set_xlim(-lim, lim)
            if scale == 'log':
                ax.set_ylim(max(0.3, mcut[mcut > 0].min() * 0.5), mcut.max() * 3)
            ax.set_xlabel('%s position from the measured beam centre [mm]' % name)
            ax.set_ylabel('counts (summed over the beam core)')
            ax.set_title('%s cut, %s scale' % (name, scale))
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
    plt.tight_layout()
    if figure == 'show':
        plt.show()
    else:
        path = f"{savename}.{figure}"
        plt.savefig(path, dpi=120)
        logger.info(f"Created {path}")
    plt.close(fig)
    logger.info("Beam FWHM of the cuts [mm] (x / y): " + "; ".join("%s %.1f / %.1f" % (k, v[0] * 1e3, v[1] * 1e3) for k, v in widths.items()))
    win = widths['measured']   # RMS within +-1 measured FWHM of the measured centre
    rms = {'measured': (_rms(mx, x_rel, cx, win[0]), _rms(my, y_rel, cy, win[1]))}
    rms.update({label: (_rms(cut_x(image * measured.sum() / image.sum()), x_rel, cx, win[0]),
                        _rms(cut_y(image * measured.sum() / image.sum()), y_rel, cy, win[1])) for label, image in simulations})
    logger.info("Beam RMS width of the cuts within +-1 measured FWHM [mm] (x / y): " + "; ".join("%s %.2f / %.2f" % (k, v[0] * 1e3, v[1] * 1e3) for k, v in rms.items()))
    return {label: {'fwhm': widths[label], 'rms': rms[label]} for label in widths}


def _direct_beam_figure(measured, simulated, x_lab, y_lab, c_meas, c_sim, figure, savename, half):
    import matplotlib
    if figure != 'show':
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    scaled = simulated * measured.sum() / simulated.sum()
    from matplotlib.patches import Rectangle
    ix, iy = np.unravel_index(np.argmax(measured), measured.shape)
    pitch_x, pitch_y = abs(x_lab[1] - x_lab[0]), abs(y_lab[1] - y_lab[0])
    hx, hy = int(np.ceil(1.3 * half[0] / pitch_x)) + 2, int(np.ceil(1.3 * half[1] / pitch_y)) + 2  # show the whole window
    xs, ys = slice(max(ix - hx, 0), ix + hx + 1), slice(max(iy - hy, 0), iy + hy + 1)
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    extent = [x_lab[xs][0] * 1e3, x_lab[xs][-1] * 1e3, y_lab[ys][0] * 1e3, y_lab[ys][-1] * 1e3]
    vmax = max(measured[xs, ys].max(), scaled[xs, ys].max())
    for ax, image, title, centre in ((axes[0, 0], measured, 'Measured direct beam', c_meas),
                                     (axes[0, 1], scaled, 'Simulated direct beam (scaled to measured total)', c_sim)):
        mesh = ax.imshow(np.maximum(image[xs, ys].T, 0.1), origin='lower', extent=extent, aspect='auto', norm=LogNorm(vmin=1, vmax=vmax), cmap='jet')
        ax.plot(centre[0] * 1e3, centre[1] * 1e3, 'x', color='red', markersize=12, mew=2.5, label='centroid')
        ax.add_patch(Rectangle(((centre[0] - half[0]) * 1e3, (centre[1] - half[1]) * 1e3), 2 * half[0] * 1e3, 2 * half[1] * 1e3,
                               fill=False, ec='red', ls='--', lw=1.5,
                               label=f'centroid window (+-{half[0] * 1e3:.0f} x +-{half[1] * 1e3:.0f} mm)'))
        ax.legend(loc='upper right', fontsize=8)
        ax.set_title(title)
        ax.set_xlabel('x (NeXus, from beam axis) [mm]')
        ax.set_ylabel('y (NeXus, from beam axis) [mm]')
        fig.colorbar(mesh, ax=ax)
    for ax, axis, coords, label in ((axes[1, 0], 1, x_lab, 'x'), (axes[1, 1], 0, y_lab, 'y')):
        ax.plot(coords * 1e3, measured.sum(axis=axis), 'b.-', label='measured')
        ax.plot(coords * 1e3, scaled.sum(axis=axis), 'g.-', label='simulated (scaled)')
        ax.axvline(c_meas[1 - axis] * 1e3, color='b', ls='--')
        ax.axvline(c_sim[1 - axis] * 1e3, color='g', ls='--')
        lo, hi = (xs if axis == 1 else ys).start, (xs if axis == 1 else ys).stop
        ax.set_xlim(coords[lo] * 1e3, coords[min(hi, len(coords) - 1)] * 1e3)
        ax.set_yscale('log')
        ax.set_xlabel(f'{label} (NeXus, from beam axis) [mm]')
        ax.set_ylabel('counts (summed)')
        ax.legend()
        ax.grid(True)
    plt.tight_layout()
    if figure == 'show':
        plt.show()
    else:
        path = f"{savename}.{figure}"
        plt.savefig(path)
        logger.info(f"Created {path}")


def measure_incident_angle(sample_filepath, direct_beam_filepath, instrument_name='d22', sample_orientation=1,
                           nxs_data_path=None, min_separation_pixels=3, beam_window=None, specular_window=None,
                           alpha=None, figure=None, savename='incident_angle_check', return_details=False):
    """
    Measure the real incident angle from a sample measurement: the specular spot lies 2*alpha from
    the direct beam (both at the same wavelength, so the gravity drop cancels). Returns alpha [deg]
    (with return_details, a dict with the positions and windows as well).
    The direct beam is found with beam_spot. The specular window is a rectangle aligned with the
    sample normal; by default its half-size across the normal is that of the direct-beam window
    and SPECULAR_ALONG_FACTOR times it along the normal (a flat sample images the direct beam,
    slightly broadened), or specular_window = [half_along, half_across] (m). The search starts at
    the maximum of the 3x3-median-filtered sample image near the expected position L*tan(2*alpha) if alpha
    is given, else anywhere at least min_separation_pixels beyond the direct beam along the normal;
    the window is then re-centred on its centroid until it settles. The window has to hold the
    whole spot: the specular of a wide beam is flat-topped, and a window around its brightest
    pixels alone is biased.
    """
    instrument = _instrument(instrument_name, [0.0, 0.0], None, 6.0, sample_orientation)
    det = instrument.detector
    L = instrument.sample_detector_distance
    direct = read_nexus_raw(direct_beam_filepath, nxs_data_path)
    sample = read_nexus_raw(sample_filepath, nxs_data_path)
    beam = beam_spot(direct, det, beam_window, label=f"direct beam of {direct_beam_filepath}")
    c_direct = beam['centre']
    normal = np.array(det.coords.bornagain_to_nexus(0.0, 0.0, 1.0)[:2])  # sample normal in the detector plane
    normal = normal / np.linalg.norm(normal)
    tangent = np.array([normal[1], -normal[0]])
    x_rel, y_rel = _pixel_coordinates(det)
    X, Y = np.meshgrid(x_rel, y_rel, indexing='ij')
    along = (X - c_direct[0]) * normal[0] + (Y - c_direct[1]) * normal[1]
    across = (X - c_direct[0]) * tangent[0] + (Y - c_direct[1]) * tangent[1]
    pixel_along = abs(normal[0]) * det.pixel_size_x_nexus + abs(normal[1]) * det.pixel_size_y_nexus
    if specular_window is None:
        beam_along = abs(normal[0]) * beam['half'][0] + abs(normal[1]) * beam['half'][1]
        beam_across = abs(tangent[0]) * beam['half'][0] + abs(tangent[1]) * beam['half'][1]
        half = np.array([SPECULAR_ALONG_FACTOR * beam_along, beam_across])
        how = f"from the direct-beam window (x{SPECULAR_ALONG_FACTOR:g} along the normal)"
    else:
        half = np.asarray(specular_window, dtype=float)
        how = "as given"
    if alpha is not None:
        s_expected = L * np.tan(2 * np.radians(alpha))
        allowed = (np.abs(along - s_expected) <= max(3 * half[0], 5 * pixel_along)) & (np.abs(across) <= half[1])
    else:
        allowed = along > min_separation_pixels * max(det.pixel_size_x_nexus, det.pixel_size_y_nexus)
    if not np.any(allowed & (sample > 0)):
        raise ValueError("No specular reflection found in the sample measurement (check --alpha and --sample_orientation).")
    i, j = _smoothed_maximum(sample, allowed)
    (s, c), _, inside = _window_centroid(sample, along, across, (along[i, j], across[i, j]), half)
    _warn_if_cut(sample, inside, f"specular window of {sample_filepath}")
    logger.info(f"Specular window: +-{half[0] * 1e3:.1f} mm along the sample normal x +-{half[1] * 1e3:.1f} mm across it, {how}. "
                f"To set it: --specular_window {half[0]:.4f} {half[1]:.4f}")
    measured_alpha = float(np.rad2deg(0.5 * np.arctan(s / L)))
    spot = c_direct + s * normal + c * tangent
    if figure:
        _incident_angle_figure(direct, sample, x_rel, y_rel, c_direct, spot, normal, tangent, beam['half'], half,
                               measured_alpha, figure, savename)
    if return_details:
        return {'alpha': measured_alpha, 'separation': float(s), 'direct_beam': c_direct, 'specular': spot,
                'beam_half': beam['half'], 'specular_half': half, 'normal': normal, 'sample_detector_distance': L}
    return measured_alpha


def _incident_angle_figure(direct, sample, x_rel, y_rel, c_direct, spot, normal, tangent, beam_half, specular_half,
                           alpha, figure, savename):
    """Direct beam and sample images with the found centres (x) and the windows used to find them."""
    import matplotlib
    if figure != 'show':
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Polygon, Rectangle
    extent = np.array([x_rel[0] - 0.5 * (x_rel[1] - x_rel[0]), x_rel[-1] + 0.5 * (x_rel[1] - x_rel[0]),
                       y_rel[0] - 0.5 * (y_rel[1] - y_rel[0]), y_rel[-1] + 0.5 * (y_rel[1] - y_rel[0])]) * 1e3
    half_along, half_across = specular_half
    corners = [(spot + a * half_along * normal + b * half_across * tangent) * 1e3 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    separation = np.dot(spot - c_direct, normal)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    panels = ((axes[0], direct, 'Direct beam', c_direct, 1.25 * max(beam_half), None),
              (axes[1], sample, f'Sample: specular {separation * 1e3:.1f} mm from the direct beam, alpha = {alpha:.4f} deg',
               0.5 * (c_direct + spot), 0.5 * separation + 1.3 * max(specular_half), None),
              (axes[2], sample, 'Specular close-up (linear scale)', spot, 1.25 * max(specular_half), 'linear'))
    for ax, image, title, centre, reach, scale in panels:
        norm = None if scale == 'linear' else LogNorm(vmin=max(image.max() * 1e-5, 0.5), vmax=image.max())
        ax.imshow(np.maximum(image.T, 0.5), origin='lower', extent=extent, norm=norm, cmap='viridis', interpolation='nearest', aspect='equal')
        ax.set_xlim((centre[0] - reach) * 1e3, (centre[0] + reach) * 1e3)
        ax.set_ylim((centre[1] - reach) * 1e3, (centre[1] + reach) * 1e3)
        if ax is not axes[2]:
            ax.plot(c_direct[0] * 1e3, c_direct[1] * 1e3, 'x', color='red', ms=12, mew=2.5, label='direct-beam centre')
        if ax is axes[0]:
            ax.add_patch(Rectangle(((c_direct[0] - beam_half[0]) * 1e3, (c_direct[1] - beam_half[1]) * 1e3), 2 * beam_half[0] * 1e3,
                                   2 * beam_half[1] * 1e3, fill=False, ec='red', ls='--', lw=1.5,
                                   label=f'direct-beam window (+-{beam_half[0] * 1e3:.0f} x +-{beam_half[1] * 1e3:.0f} mm)'))
        if ax is not axes[0]:
            ax.plot(spot[0] * 1e3, spot[1] * 1e3, 'x', color='magenta', ms=12, mew=2.5, label='specular centre')
            ax.add_patch(Polygon(corners, closed=True, fill=False, ec='magenta', ls='--', lw=1.5,
                                 label=f'specular window (+-{half_along * 1e3:.0f} mm along the normal, +-{half_across * 1e3:.0f} mm across)'))
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('x (NeXus, detector centre) [mm]')
        ax.set_ylabel('y (NeXus, detector centre) [mm]')
        ax.legend(loc='best', fontsize=7)
    plt.tight_layout()
    if figure == 'show':
        plt.show()
    else:
        path = f"{savename}.{figure}"
        plt.savefig(path)
        logger.info(f"Created {path}")


def create_argparser():
    import argparse
    parser = argparse.ArgumentParser(description="Find required detector centre_offset for a given NeXus data file.")
    parser.add_argument('filepath', type=str, help="Path to the NeXus data file.")
    parser.add_argument('--wavelength', type=float, default=6.0, help="Wavelength of the direct-beam measurement in Angstrom; enters through the gravity drop (default: 6.0).")
    parser.add_argument('--sample_orientation', type=int, default=1, choices=[0, 1, 2], help="Sample orientation (0, 1, 2); defines the plane in which the beam angle acts (default: 1).")
    parser.add_argument('--instrument', type=str.lower, default='d22', choices=list(instrument_defaults.keys()), help="Instrument name in instrument_defaults (default: 'd22').")
    parser.add_argument('--beam_angle', type=float, default=None, help="Beam angle in degrees: angle of the incident beam above the nominal beam axis, in the plane of incidence, positive towards the sample surface normal (default: the instrument's configured value, or 0).")
    parser.add_argument('--beam_declination', type=float, default=None, help=argparse.SUPPRESS)  # removed, see main
    parser.add_argument('--nxs_data_path', type=str, default=None, help='Explicit HDF5 path to the detector data inside the NeXus file, e.g. "entry0/data1/MultiDetector1_data". Overrides the default paths that are otherwise tried automatically.')
    parser.add_argument('--beam_window', type=float, nargs=2, metavar=('HALF_X', 'HALF_Y'), default=None, help=f"Half-sizes [m] of the rectangular window (along the detector x and y axes) in which the direct-beam centroid is computed. Default: {BEAM_WINDOW_WIDTHS:g} RMS widths of the beam on each axis, determined from the image (printed with the option that reproduces it).")
    parser.add_argument('--specular_window', type=float, nargs=2, metavar=('HALF_ALONG', 'HALF_ACROSS'), default=None, help=f"Half-sizes [m] of the rectangular window (along and across the sample normal) in which the specular centroid is computed (with --sample_nxs). Default: the direct-beam window size across the normal and {SPECULAR_ALONG_FACTOR:g} times it along the normal (printed with the option that reproduces it).")
    parser.add_argument('--nxs_format', type=str, default='auto', choices=['auto', 'image', 'isis_sans2d', 'csns'],
                        help="Format of the file: image (a 2D detector image of a single panel, e.g. D22), or a time-of-flight "
                             "file read by its pixel numbers: csns (CSNS VSANS histograms) or isis_sans2d (raw SANS2D). "
                             "auto (default) recognises the TOF files. TOF files and detectors of banks (e.g. the two CSNS D3 "
                             "banks) use the per-pixel method: the centroid of the pixel centres in the lab frame, per "
                             "wavelength slice (--wavelength_slice), with the gravity drop at the slice's sqrt(<lambda^2>).")
    parser.add_argument('--wavelength_slice', action='append', nargs=2, type=float, metavar=('MIN', 'MAX'), default=None,
                        help="TOF files: wavelength slice [AA] of the counts used (repeatable; one offset per slice, the result is "
                             "their mean and the spread a consistency check). Default: one slice over all TOF bins.")
    parser.add_argument('--verbose', action='store_true', help="Show the debug messages (the direct-beam centroid and the predicted landing point).")
    check = parser.add_argument_group('Cross-checks (optional)')
    check.add_argument('--mcpl', type=str, default=None, help="McStas MCPL file of the direct-beam configuration: ray-trace it with the found offset and compare the simulated with the measured direct beam (centroid residual, widths, beam angle, wavelength, intensity factor).")
    check.add_argument('--detector_efficiency', action='store_true', help="Weight the simulated direct beam with the He-3 tube efficiency of the instrument's detector (detector parameter he3_efficiency), as mg_run --detector_efficiency does: use it for the intensity factor of simulations made with that option.")
    check.add_argument('--experiment_time', type=float, default=None, help="Duration of the direct-beam measurement [s], for the intensity factor (with --mcpl).")
    check.add_argument('--figure', choices=['png', 'pdf', 'show'], default=None, help="Figures with the found centres and the windows used to find them: the measured and simulated direct beam (with --mcpl) and the incident-angle measurement (with --sample_nxs). Save as png/pdf, or show them.")
    check.add_argument('--profile_resolutions', type=float, nargs='+', default=None, metavar='FWHM',
                       help="With --mcpl and --figure: also simulate the direct beam with these FWHM values [m] of the detector "
                            "position resolution along the NeXus y axis (along the tubes of D22), shown in the profile figure "
                            "(<savename>_profiles) next to the instrument's resolution, e.g. 0.004 0.0075 0.012.")
    parser.add_argument('--json', type=str, default=None, metavar='FILE',
                        help="Write the result to a JSON file (detector_centre_offset [m], the settings used, the input files, "
                             "and the measured incident angle with --sample_nxs), which mg_run, mg_fit and mg_plot accept as "
                             "--instrument_detector_centre_offset FILE.json instead of the two numbers.")
    check.add_argument('--savename', type=str, default='beam_centre_check', help="Output file name (without extension) for --figure png/pdf (default: beam_centre_check; the incident-angle figure gets the suffix _incident_angle).")
    check.add_argument('--sample_nxs', type=str, default=None, help="Sample measurement (same wavelength and detector position): measure the real incident angle from the distance of the specular spot to the direct beam, and compare it with --alpha.")
    check.add_argument('--alpha', type=float, default=None, help="Intended incident angle [deg], compared with the angle measured from --sample_nxs.")
    return parser

def main():
    from .logs import setup_logging
    setup_logging()
    parser = create_argparser()
    args = parser.parse_args()
    setup_logging(args.verbose)
    if args.experiment_time and not args.mcpl:
        parser.error("--experiment_time requires --mcpl.")
    if args.figure and not (args.mcpl or args.sample_nxs):
        parser.error("--figure requires --mcpl or --sample_nxs.")
    if args.beam_declination is not None:
        parser.error("--beam_declination was renamed to --beam_angle, with the OPPOSITE sign "
                     f"(positive = beam rising towards the sample normal): use --beam_angle {-args.beam_declination}")

    from .nexus_reader import TOF_NXS_FORMATS, get_nxs_format
    from .instrument_defaults import resolve_instrument_parameters
    try:
        nxs_format = get_nxs_format(args.filepath, args.nxs_format)
        params = resolve_instrument_parameters(args.instrument)
        banks = 'banks' in params['detector'] or 'nexus_geometry' in params['detector']
        if nxs_format in TOF_NXS_FORMATS or banks:
            if nxs_format not in TOF_NXS_FORMATS:
                parser.error(f"the detector of '{args.instrument}' has banks: the direct beam must be a TOF file read by its pixel "
                             f"numbers ({', '.join(TOF_NXS_FORMATS)}), not a 2D image.")
            if args.sample_nxs or args.profile_resolutions:
                parser.error("--sample_nxs and --profile_resolutions work with a 2D image of a single panel only.")
            _main_pixels(args)
            return
        if args.wavelength_slice:
            parser.error("--wavelength_slice is for TOF files (--nxs_format csns or isis_sans2d).")
    except SystemExit:
        raise
    except Exception as e:
        logger.error(f"Error: {e}")
        sys.exit(1)
    try:
        offset = find_required_centre_offset(
            args.filepath,
            beam_angle=args.beam_angle,
            wavelength=args.wavelength,
            sample_orientation=args.sample_orientation,
            instrument_name=args.instrument,
            nxs_data_path=args.nxs_data_path,
            beam_window=args.beam_window
        )
        logger.info(f"Calculated centre_offset [m]:  [{offset[0]:.6f}, {offset[1]:.6f}]")
        geometry = _geometry_record(args.instrument, args.beam_angle, args.sample_orientation)
        result = {'detector_centre_offset': [float(offset[0]), float(offset[1])], 'unit': 'm', 'geometry': geometry,
                  'direct_beam_file': os.path.abspath(args.filepath), 'wavelength_angstrom': args.wavelength,
                  'beam_window_m': args.beam_window,
                  'command': ' '.join(sys.argv), 'timestamp': datetime.datetime.now().isoformat()}
        if args.mcpl:
            compare_with_simulated_direct_beam(args.filepath, args.mcpl, offset, beam_angle=args.beam_angle, wavelength=args.wavelength,
                                               sample_orientation=args.sample_orientation, instrument_name=args.instrument,
                                               nxs_data_path=args.nxs_data_path, experiment_time=args.experiment_time,
                                               figure=args.figure, savename=args.savename, beam_window=args.beam_window,
                                               profile_resolutions=args.profile_resolutions,
                                               detector_efficiency=args.detector_efficiency)
        if args.sample_nxs:
            alpha_measured = measure_incident_angle(args.sample_nxs, args.filepath, args.instrument, args.sample_orientation, args.nxs_data_path,
                                                    beam_window=args.beam_window, specular_window=args.specular_window,
                                                    alpha=args.alpha, figure=args.figure,
                                                    savename=f"{args.savename}_incident_angle")
            logger.info(f"\nIncident angle measured from the specular spot of {args.sample_nxs}: {alpha_measured:.4f} deg")
            result.update({'sample_file': os.path.abspath(args.sample_nxs), 'alpha_measured_deg': float(alpha_measured)})
            if args.alpha is not None:
                logger.info(f"Given --alpha: {args.alpha:.4f} deg (difference {alpha_measured - args.alpha:+.4f} deg)")
                if abs(alpha_measured - args.alpha) > max(0.05 * abs(args.alpha), 0.01):
                    logger.warning("WARNING: the measured incident angle differs from --alpha by more than 5% (or 0.01 deg): check the "
                                   "incident angle, the sample orientation, and the sample alignment.")
        if args.json:
            with open(args.json, 'w') as f:
                json.dump(result, f, indent=2)
            logger.info(f"Created {args.json} (use it as --instrument_detector_centre_offset {args.json})")
    except Exception as e:
        logger.error(f"Error: {e}")
        sys.exit(1)


def _geometry_record(instrument_name, beam_angle, sample_orientation):
    """The geometry stored in the JSON output (compared by cli_common.detector_centre_json_warnings with a run's)."""
    from .instrument_defaults import resolve_instrument_parameters
    params = resolve_instrument_parameters(instrument_name)
    if beam_angle is not None:
        params['beam_angle'] = beam_angle
    return {'instrument': instrument_name, 'beam_angle_deg': float(params.get('beam_angle', 0.0) or 0.0),
            'sample_orientation': sample_orientation, 'sample_detector_distance_m': params['sample_detector_distance'],
            'detector_size_m': list(params['detector'].get('size', [])),
            'detector_pixels': list(params['detector'].get('pixels', []))}


def _main_pixels(args):
    """mg_beam_centre_correction for TOF files and detectors of banks (the per-pixel path)."""
    try:
        found = find_centre_offset_pixels(args.filepath, beam_angle=args.beam_angle, sample_orientation=args.sample_orientation,
                                          instrument_name=args.instrument, nxs_format=args.nxs_format,
                                          wavelength_slices=args.wavelength_slice, beam_window=args.beam_window)
        offset = found['offset']
        logger.info(f"Calculated centre_offset [m]:  [{offset[0]:.6f}, {offset[1]:.6f}]")
        result = {'detector_centre_offset': [float(offset[0]), float(offset[1])], 'unit': 'm',
                  'geometry': _geometry_record(args.instrument, args.beam_angle, args.sample_orientation),
                  'direct_beam_file': os.path.abspath(args.filepath),
                  'wavelength_slices': [{'slice': r['slice'], 'offset_m': [float(v) for v in r['offset']],
                                         'sqrt_mean_lambda2_angstrom': r['wavelength']} for r in found['slices']],
                  'beam_window_m': args.beam_window, 'command': ' '.join(sys.argv),
                  'timestamp': datetime.datetime.now().isoformat()}
        if args.mcpl:
            experiment_time = args.experiment_time
            check = compare_pixels_with_simulated_direct_beam(found, args.mcpl, offset, beam_angle=args.beam_angle,
                                                              sample_orientation=args.sample_orientation,
                                                              instrument_name=args.instrument, experiment_time=experiment_time,
                                                              detector_efficiency=args.detector_efficiency, figure=args.figure,
                                                              savename=args.savename)
            matched = check['simulation_matched_offset']
            result['simulation_matched_offset'] = [float(matched[0]), float(matched[1])]
            if experiment_time:
                from .nexus_reader import warn_if_duration_mismatch
                warn_if_duration_mismatch([args.filepath], experiment_time, label=args.filepath)
        if args.json:
            with open(args.json, 'w') as f:
                json.dump(result, f, indent=2)
            logger.info(f"Created {args.json} (use it as --instrument_detector_centre_offset {args.json})")
    except Exception as e:
        logger.error(f"Error: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
