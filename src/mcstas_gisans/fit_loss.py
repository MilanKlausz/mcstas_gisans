"""
Loss functions of mg_fit: the Poisson deviance with the Monte Carlo variance of the simulation, the other losses, the fitted flat background, the Qz band of the 1D profile, the combination of the metrics of wavelength slices, and the warning about a large Monte Carlo uncertainty. (Split from fit.py, review D-01.)
"""
import logging
import numpy as np
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


LOSS_FUNCTIONS = ('poisson_deviance', 'reduced_chi2', 'log_residual')


MC_TO_POISSON_WARNING_RATIO = 1.0  # warn if the MC variance exceeds the counting variance in >5% of the pixels


MC_DISCOUNT_WARNING_FRACTION = 0.1  # warn if the MC variance lowers the fitted loss by more than 10%


MC_DIAGNOSTICS = ('mc_to_poisson_variance', 'mc_dominated_fraction',
                  'poisson_deviance_without_mc', 'reduced_chi2_without_mc',
                  'mc_discount_poisson_deviance', 'mc_discount_reduced_chi2')



def poisson_deviance_with_mc(counts: np.ndarray, expected: np.ndarray, mc_variance: np.ndarray) -> np.ndarray:
    """
    Per-pixel deviance 2 [ln P(N | N) - ln P(N | m, sigma^2)] of measured counts N against a
    simulated expectation m with Monte Carlo variance sigma^2.

    The finite simulation statistics are modelled by a gamma-distributed expectation (mean m,
    variance sigma^2), which makes N negative-binomially distributed with mean m and variance
    m + sigma^2 (effective likelihood for weighted Monte Carlo, cf. Arguelles, Schneider & Yuan,
    JHEP 06 (2019) 030). Limits: sigma -> 0 gives the Poisson deviance 2 [m - N + N ln(N/m)]
    (unbiased also at low counts); at high counts it approaches (N - m)^2 / (m + sigma^2).
    P(N | N) is the saturated Poisson term, so a perfect model gives ~1 per pixel. Without Monte
    Carlo variance this is the Poisson deviance of generalised linear models, also known as the
    Cash statistic (Cash, ApJ 228 (1979) 939) or the Baker-Cousins likelihood chi-square (Baker &
    Cousins, NIM 221 (1984) 437). See the page on loss functions (fitting_losses) of the documentation.
    """
    from scipy.special import gammaln, betaln, xlogy
    counts = np.asarray(counts, dtype=float)
    m = np.maximum(np.asarray(expected, dtype=float), 1e-12)
    var = np.maximum(np.asarray(mc_variance, dtype=float), 0.0)

    saturated = xlogy(counts, counts) - counts - gammaln(counts + 1)
    log_p = xlogy(counts, m) - m - gammaln(counts + 1)          # Poisson

    alpha = np.divide(m * m, var, out=np.full_like(m, np.inf), where=var > 0)
    use_nb = np.isfinite(alpha) & (alpha < 1e14)
    if np.any(use_nb):
        n = counts[use_nb]
        a = alpha[use_nb]
        r = var[use_nb] / m[use_nb]                                 # 1 / beta
        # ln Gamma(a + n) - ln Gamma(a) = gammaln(n) - betaln(a, n) for n >= 1 (stable for large a)
        lgamma_ratio = np.where(n > 0, gammaln(np.maximum(n, 1)) - betaln(a, np.maximum(n, 1)), 0.0)
        log_nb = (lgamma_ratio - gammaln(n + 1)
                  - a * np.log1p(r)                                 # a ln(beta / (1 + beta))
                  - n * np.log1p(1.0 / r))                          # n ln(1 / (1 + beta))
        log_p = log_p.copy()
        log_p[use_nb] = log_nb
    return 2.0 * (saturated - log_p)



def calculate_fitness(
    hist_nxs: np.ndarray,
    hist_sim: np.ndarray,
    hist_sim_mc_error: np.ndarray
) -> Dict[str, float]:
    """
    Goodness-of-fit metrics between measured counts and simulated expected counts.

    Pixels where either input is NaN (masked) are excluded; n is the number of used pixels.

    Parameters
    ----------
    hist_nxs : np.ndarray
        Measured counts N (NaN outside the mask).
    hist_sim : np.ndarray
        Simulated expected counts m over the measurement time, including background.
    hist_sim_mc_error : np.ndarray
        Monte Carlo (statistical) uncertainty of hist_sim.

    Returns
    -------
    dict
        With the keys:

        - ``poisson_deviance``: mean per-pixel deviance of poisson_deviance_with_mc (Poisson
          likelihood, with the Monte Carlo uncertainty of the simulation folded in).
          ~1 for a perfect model; unbiased also at low counts.
        - ``reduced_chi2``: 1/n * sum[(N - m)^2 / (m + sigma_MC^2)] (Pearson chi^2 with the
          model's Poisson variance plus the Monte Carlo variance; biased at low counts).
        - ``log_residual``: mean of (log10 N - log10 m)^2 over pixels where both are positive.
        - ``mc_to_poisson_variance``: 95th percentile of sigma_MC^2 / m over the pixels, i.e. how
          large the Monte Carlo variance of the simulation is compared to the counting variance.
        - ``mc_dominated_fraction``: fraction of the pixels where sigma_MC^2 > m.
        - ``poisson_deviance_without_mc``, ``reduced_chi2_without_mc``: the same losses with
          sigma_MC = 0.
        - ``mc_discount_poisson_deviance``, ``mc_discount_reduced_chi2``: 1 - loss / loss without
          MC, i.e. how much the Monte Carlo variance lowers the loss. A large value means that the
          comparison is limited by the simulation statistics, not by the counting statistics.
    """
    keep = np.isfinite(hist_nxs) & np.isfinite(hist_sim)
    n_valid = int(np.sum(keep))
    if n_valid == 0:
        return {key: np.nan for key in LOSS_FUNCTIONS + MC_DIAGNOSTICS}

    counts = hist_nxs[keep]
    expected = hist_sim[keep]
    mc_variance = hist_sim_mc_error[keep] ** 2

    poisson_deviance = float(np.sum(poisson_deviance_with_mc(counts, expected, mc_variance)) / n_valid)

    variance = expected + mc_variance
    variance = np.where(variance > 0, variance, 1.0)
    reduced_chi2 = float(np.sum((counts - expected) ** 2 / variance) / n_valid)

    both_positive = (counts > 0) & (expected > 0)
    if np.any(both_positive):
        log_residual = float(np.mean((np.log10(counts[both_positive]) - np.log10(expected[both_positive])) ** 2))
    else:
        log_residual = np.nan

    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = mc_variance / expected
    ratio = ratio[np.isfinite(ratio)]
    mc_to_poisson_variance = float(np.percentile(ratio, 95)) if ratio.size else np.nan

    # the same losses without the Monte Carlo variance: how much does it lower them?
    poisson_deviance_without_mc = float(np.sum(poisson_deviance_with_mc(counts, expected, np.zeros_like(expected))) / n_valid)
    variance = np.where(expected > 0, expected, 1.0)
    reduced_chi2_without_mc = float(np.sum((counts - expected) ** 2 / variance) / n_valid)
    discount = lambda loss, loss_without_mc: 1.0 - loss / loss_without_mc if loss_without_mc > 0 else 0.0

    return {
        'poisson_deviance': poisson_deviance,
        'reduced_chi2': reduced_chi2,
        'log_residual': log_residual,
        'mc_to_poisson_variance': mc_to_poisson_variance,
        'mc_dominated_fraction': float(np.mean(mc_variance > expected)),
        'poisson_deviance_without_mc': poisson_deviance_without_mc,
        'reduced_chi2_without_mc': reduced_chi2_without_mc,
        'mc_discount_poisson_deviance': discount(poisson_deviance, poisson_deviance_without_mc),
        'mc_discount_reduced_chi2': discount(reduced_chi2, reduced_chi2_without_mc),
    }



def fit_flat_background(
    hist_nxs: np.ndarray,
    hist_signal: np.ndarray,
    hist_signal_mc_error: np.ndarray,
    loss_function: str,
    pixels_per_bin: Optional[np.ndarray] = None
) -> Tuple[float, float]:
    """
    Flat background that minimises a loss between measured and simulated counts (``--fit_background``).

    The background b is searched by a bounded 1D minimisation between 0 and the mean measured
    counts per pixel of the used pixels (a flat level above the mean cannot fit), so it costs no
    extra simulation. Minimising over b for each parameter set gives the same optimum as fitting b
    as a parameter of the fit.

    Parameters
    ----------
    hist_nxs : np.ndarray
        Measured counts N (NaN outside the mask).
    hist_signal : np.ndarray
        Simulated expected counts over the measurement time, without background.
    hist_signal_mc_error : np.ndarray
        Monte Carlo uncertainty of hist_signal.
    loss_function : str
        Key of calculate_fitness to minimise (one of LOSS_FUNCTIONS).
    pixels_per_bin : np.ndarray, optional
        For binned (summed) counts, e.g. the Qy profile of qz_band_profile: the number of pixels
        summed in each bin, which then gets pixels_per_bin * b of background. Default: one pixel each.

    Returns
    -------
    tuple
        (b, loss at b), b in counts per pixel; (0, NaN) if no pixel can be used.
    """
    from scipy.optimize import minimize_scalar
    keep = np.isfinite(hist_nxs) & np.isfinite(hist_signal)
    counts, signal, error = hist_nxs[keep], hist_signal[keep], hist_signal_mc_error[keep]
    if counts.size == 0:
        return 0.0, np.nan
    if pixels_per_bin is None:
        loss = lambda b: calculate_fitness(counts, signal + b, error)[loss_function]
        b_max = max(float(np.mean(counts)), 1e-6)
    else:
        pixels = np.asarray(pixels_per_bin, dtype=float)[keep]
        loss = lambda b: calculate_fitness(counts, signal + b * pixels, error)[loss_function]
        b_max = max(float(np.sum(counts) / np.sum(pixels)), 1e-6)
    res = minimize_scalar(loss, bounds=(0.0, b_max), method='bounded', options={'xatol': 1e-3 * b_max})
    best_b, best_loss = float(res.x), float(res.fun)
    loss_at_zero = loss(0.0)  # the bounded method does not evaluate the end points themselves
    if loss_at_zero <= best_loss:
        best_b, best_loss = 0.0, loss_at_zero
    return best_b, best_loss



def qz_band(args: Any) -> Tuple[float, float]:
    """The Qz band (--qz_band) [1/nm] as (low, high); (0, 0) without one (no 1D profile in Qz)."""
    band = getattr(args, 'qz_band', None)
    return (0.0, 0.0) if band is None else (float(band[0]), float(band[1]))


def has_qz_band(args: Any) -> bool:
    """Whether the band of the 1D Qy profile is given (--qz_band or --band_exit_angle), i.e. whether the 1D losses are
    defined."""
    return getattr(args, 'qz_band', None) is not None or getattr(args, 'band_exit_angle', None) is not None



def band_description(args: Any) -> str:
    """The band of the 1D Qy profile, for messages."""
    if getattr(args, 'band_exit_angle', None) is not None:
        low, high = args.band_exit_angle
        return f"the exit-angle band [{low:g}, {high:g}] deg around the specular (--band_exit_angle)"
    low, high = qz_band(args)
    return f"the Qz band [{low}, {high}] 1/nm (--qz_band)"



def loss_keys(metrics: Dict[str, float]) -> List[str]:
    """The losses reported per evaluation: LOSS_FUNCTIONS of the detector image, then those of the Qy
    profile of the Qz band (suffix _1d) if it is given; with several wavelength slices (TOF) the losses are summed over
    the slices and those of every slice follow (suffix _slice<n>, combine_slice_metrics)."""
    keys = list(LOSS_FUNCTIONS) + [f"{key}_1d" for key in LOSS_FUNCTIONS if f"{key}_1d" in metrics]
    n_slices = sum(1 for key in metrics if key.startswith('background_slice'))
    return keys + [f"{key}_slice{n}" for n in range(1, n_slices + 1) for key in keys if f"{key}_slice{n}" in metrics]



def objective_loss_key(args: Any) -> str:
    """The metric that is minimised and by which the summaries are sorted: --loss_function of the
    detector image (2D) or, with --fit_objective 1d, of the Qy profile of the Qz band (key suffix _1d)."""
    return args.loss_function + ('_1d' if getattr(args, 'fit_objective', '2d') == '1d' else '')



def qz_band_indices(q_min: float, q_max: float, z_edges: np.ndarray) -> Tuple[int, int]:
    """
    First and last Qz bin (inclusive) of the band [q_min, q_max]: from the bin containing q_min to the
    bin containing q_max, clipped to the detector and ordered, as in the 1D slice of the comparison
    plots (np.digitize - 1 in save_comparison_plot, then plotting_utils.extract_range_to_1d).
    """
    last = len(z_edges) - 2
    i0, i1 = (min(max(0, int(np.digitize(q, z_edges)) - 1), last) for q in (q_min, q_max))
    return min(i0, i1), max(i0, i1)



def qz_band_profile(
    hist_nxs: np.ndarray,
    hist_sim: np.ndarray,
    hist_sim_mc_error: np.ndarray,
    z_edges: np.ndarray,
    q_min: float,
    q_max: float,
    band: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Qy profile of the Qz band [q_min, q_max] (the 1D slice of the comparison plots): the measured and
    the simulated counts summed over the pixels of each Qy bin (axis 0) within the band (axis 1,
    qz_band_indices) that are used in the 2D comparison (both finite, i.e. unmasked). With band (a
    boolean image of the shape of hist_nxs, e.g. the pixels of --band_exit_angle), the pixels of band
    are summed instead of the Qz band (q_min and q_max are not used).

    A sum of Poisson counts is Poisson distributed, so calculate_fitness applies to the profile as
    it is; the Monte Carlo variances of the summed pixels add.

    Parameters
    ----------
    hist_nxs : np.ndarray
        Measured counts (NaN outside the mask), shape (Qy bins, Qz bins).
    hist_sim : np.ndarray
        Simulated expected counts (including the background of each pixel, if any).
    hist_sim_mc_error : np.ndarray
        Monte Carlo uncertainty of hist_sim.
    z_edges : np.ndarray
        Qz bin edges (axis 1).
    q_min, q_max : float
        The Qz band [1/nm].
    band : np.ndarray, optional
        The pixels of the band (True), instead of the Qz band.

    Returns
    -------
    tuple
        (counts, expected, mc_error, n_pixels) per Qy bin; counts is NaN for the Qy bins without a
        used pixel in the band (so that calculate_fitness leaves them out).
    """
    if hist_nxs.shape[1] != len(z_edges) - 1:
        raise ValueError(f"The Qz edges ({len(z_edges)}) do not match axis 1 of the detector image {hist_nxs.shape}.")
    if band is None:
        i0, i1 = qz_band_indices(q_min, q_max, z_edges)
        columns = slice(i0, i1 + 1)
        nxs, sim, mc_error = hist_nxs[:, columns], hist_sim[:, columns], hist_sim_mc_error[:, columns]
        used = np.isfinite(nxs) & np.isfinite(sim)
    else:
        if band.shape != hist_nxs.shape:
            raise ValueError(f"The band ({band.shape}) does not match the detector image {hist_nxs.shape}.")
        nxs, sim, mc_error = hist_nxs, hist_sim, hist_sim_mc_error
        used = np.isfinite(nxs) & np.isfinite(sim) & band
    n_pixels = np.sum(used, axis=1)
    counts = np.where(n_pixels > 0, np.sum(np.where(used, nxs, 0.0), axis=1), np.nan)
    expected = np.sum(np.where(used, sim, 0.0), axis=1)
    mc_error_1d = np.sqrt(np.sum(np.where(used, mc_error ** 2, 0.0), axis=1))
    return counts, expected, mc_error_1d, n_pixels



def combine_slice_metrics(slice_metrics: List[Dict[str, float]]) -> Dict[str, float]:
    """
    The metrics of an evaluation with several wavelength slices (TOF): the losses (and those without the Monte Carlo
    variance) are summed over the slices, mc_to_poisson_variance and mc_dominated_fraction are their maxima and the
    discounts are those of the summed losses. The losses and backgrounds of every slice are added with the suffix
    _slice<n> (n = 1, 2, ...); 'background' is that of the first slice. A single slice is returned as it is.
    """
    if len(slice_metrics) == 1:
        return dict(slice_metrics[0])
    combined = {}
    for suffix in ('', '_1d'):
        if f"poisson_deviance{suffix}" not in slice_metrics[0]:
            continue
        total = lambda key: float(np.sum([m[key + suffix] for m in slice_metrics]))
        largest = lambda key: float(np.max([m[key + suffix] for m in slice_metrics]))
        for key in LOSS_FUNCTIONS + ('poisson_deviance_without_mc', 'reduced_chi2_without_mc'):
            combined[key + suffix] = total(key)
        for key in ('mc_to_poisson_variance', 'mc_dominated_fraction'):
            combined[key + suffix] = largest(key)
        for loss in ('poisson_deviance', 'reduced_chi2'):
            without_mc = combined[f"{loss}_without_mc{suffix}"]
            combined[f"mc_discount_{loss}{suffix}"] = 1.0 - combined[loss + suffix] / without_mc if without_mc > 0 else 0.0
    combined['background'] = slice_metrics[0]['background']
    for index, metrics in enumerate(slice_metrics):
        for key in loss_keys(metrics):
            combined[f"{key}_slice{index + 1}"] = metrics[key]
        combined[f"background_slice{index + 1}"] = metrics['background']
    return combined



def background_entries(metrics: Dict[str, float]) -> Dict[str, float]:
    """The flat background(s) of an evaluation for its record: 'background', or with several wavelength slices (TOF)
    'background_slice<n>' of every slice."""
    slice_keys = [key for key in metrics if key.startswith('background_slice')]
    return {key: metrics[key] for key in slice_keys} if slice_keys else {'background': metrics['background']}


_MC_WARNING_ISSUED = [False]



def _warn_if_mc_uncertainty_large(metrics: Dict[str, float], args: Any) -> None:
    """
    Warn once per run if the simulation's Monte Carlo variance is not small compared to the
    counting variance: in more than 5% of the pixels (95th percentile of sigma_MC^2 / m above
    MC_TO_POISSON_WARNING_RATIO), or in few pixels where it lowers the loss of the fit
    (poisson_deviance, reduced_chi2) by more than MC_DISCOUNT_WARNING_FRACTION, which hides misfit
    there (e.g. where the pattern is steep compared to the outgoing-direction grid). With
    --fit_objective 1d, the loss of the fit is that of the Qy profile of the Qz band (suffix _1d).
    """
    if _MC_WARNING_ISSUED[0]:
        return
    ratio = metrics.get('mc_to_poisson_variance', np.nan)
    loss_function = getattr(args, 'loss_function', 'poisson_deviance')
    suffix = '_1d' if getattr(args, 'fit_objective', '2d') == '1d' else ''
    discount = metrics.get(f'mc_discount_{loss_function}{suffix}', np.nan)
    many_pixels = np.isfinite(ratio) and ratio > MC_TO_POISSON_WARNING_RATIO
    large_discount = np.isfinite(discount) and discount > MC_DISCOUNT_WARNING_FRACTION
    if not (many_pixels or large_discount):
        return
    _MC_WARNING_ISSUED[0] = True
    fraction = metrics.get('mc_dominated_fraction', np.nan)
    loss_str = ''
    if np.isfinite(discount):
        loss_str = (f" Including it lowers the {loss_function}{suffix} from {metrics[f'{loss_function}_without_mc{suffix}']:.4g} "
                    f"to {metrics[loss_function + suffix]:.4g} ({discount:.0%} lower).")
    logger.warning(f"WARNING: the Monte Carlo variance of the simulation exceeds the expected counting (Poisson) variance "
                   f"in {fraction:.1%} of the unmasked pixels (95th percentile of their ratio: {ratio:.2f}).{loss_str} "
                   f"The loss accounts for it, but the comparison is limited by the simulation statistics there and a "
                   f"misfit of the model is penalised less; consider more simulated statistics (more --outgoing_directions, "
                   f"especially along the direction in which the pattern is steep, or more incident neutrons). Loss values "
                   f"from different outgoing-direction grids or MCPL files are not directly comparable.")
