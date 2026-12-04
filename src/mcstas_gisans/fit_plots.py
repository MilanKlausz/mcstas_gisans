"""
Figures of mg_fit: the comparison of the measured and the simulated data of an evaluation (single and joint fits) and the GIF of the fit evolution. (Split from fit.py, review D-01.)
"""
import logging
import numpy as np
import os
from typing import Any, Dict, List, Optional
from .fit_loss import band_description

logger = logging.getLogger(__name__)


def profile_plot_data(counts: np.ndarray, expected: np.ndarray, mc_error: np.ndarray, args: Any) -> Dict[str, Any]:
    """The 1D panel of save_comparison_plot from the profiles of qz_band_profile (--band_exit_angle): the measured
    counts with their Poisson error and the expected counts with the expected spread of a measurement (Poisson + Monte
    Carlo), in the Qy bins with used pixels."""
    used = np.isfinite(counts)
    return {
        'counts': counts,
        'counts_error': np.sqrt(np.where(used, counts, 0.0)),
        'expected': np.where(used, expected, np.nan),
        'expected_error': np.where(used, np.sqrt(np.maximum(expected, 0.0) + mc_error ** 2), 0.0),
        'title': f"Qy profile of {band_description(args)}",
    }



def format_parameter_label(grid_point: Dict[str, Any]) -> str:
    """Short, readable parameter list for plot titles: 4 significant digits (e.g. 'radius = 77.22, microgel_sld = 4.404e-06')."""
    def value(v):
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
            return str(v)
        return str(int(v)) if float(v).is_integer() and abs(v) < 1e6 else f"{float(v):.4g}"
    return ", ".join(f"{k} = {value(v)}" for k, v in grid_point.items())



def save_comparison_plot(
    hist_nxs: np.ndarray,
    hist_nxs_error: np.ndarray,
    y_edges_nxs: np.ndarray,
    z_edges_nxs: np.ndarray,
    hist_sim: np.ndarray,
    hist_sim_error: np.ndarray,
    y_edges_sim: np.ndarray,
    z_edges_sim: np.ndarray,
    q_min: float,
    q_max: float,
    y_plot_range: List[float],
    z_plot_range: List[float],
    savename: str,
    label_sim: str,
    intensity_min: Optional[float] = None,
    split_view: bool = False,
    label_nxs: str = "D22 measurement",
    profile: Optional[Dict[str, Any]] = None
) -> None:
    """
    Save a 2x2 comparison plot of experimental and simulated data (with split_view: one 2D map
    with the measurement for Qy < 0 and the simulation for Qy > 0, above the 1D slice of the
    same width). The axes of the 2D maps and the Qy axis of the 1D slice are shared (zooming one
    zooms all in the interactive viewer).

    Parameters
    ----------
    hist_nxs : np.ndarray
        NeXus data histogram.
    hist_nxs_error : np.ndarray
        NeXus data errors.
    y_edges_nxs : np.ndarray
        NeXus y edges.
    z_edges_nxs : np.ndarray
        NeXus z edges.
    hist_sim : np.ndarray
        Simulated data histogram.
    hist_sim_error : np.ndarray
        Simulated data errors.
    y_edges_sim : np.ndarray
        Simulation y edges.
    z_edges_sim : np.ndarray
        Simulation z edges.
    q_min : float
        Minimum Qz for 1D slice extraction.
    q_max : float
        Maximum Qz for 1D slice extraction.
    y_plot_range : list of float
        Plotting range for y axis.
    z_plot_range : list of float
        Plotting range for z axis.
    savename : str
        Path to save the generated plot.
    label_sim : str
        Description of the simulation (e.g. its parameters), shown wrapped as the title of the simulated map;
        the curves are labelled 'D22 measurement' and 'Simulation'.
    intensity_min : float, optional
        Minimum intensity for color scaling.
    split_view : bool, optional
        One split 2D map instead of two separate maps.
    label_nxs : str, optional
        Label for the measured data.
    profile : dict, optional
        The 1D panel when it is not a Qz range of the maps (--band_exit_angle, profile_plot_data): the Qy
        profiles 'counts', 'counts_error', 'expected', 'expected_error' (per Qy bin of y_edges_sim) and the
        'title'; q_min and q_max are then not used.
    """
    import textwrap
    import matplotlib.pyplot as plt
    from .plotting_utils import plot_q_1d, log_plot_2d, extract_range_to_1d, split_plot_2d, link_axes

    if intensity_min is not None:
        intensity_min = float(intensity_min)
    else:
        intensity_min = 1.0
    intensity_max = hist_nxs[~np.isnan(hist_nxs)].max()

    if split_view:
        # one column: the 1D slice has the width of the map above it (the colorbar is attached
        # to the right of the map instead of taking its width, so that the Qy axes line up)
        fig, (ax_map, ax_bottom) = plt.subplots(2, 1, figsize=(10, 12))
        split_plot_2d(hist_nxs, y_edges_nxs, z_edges_nxs, hist_sim, y_edges_sim, z_edges_sim,
                      label_left=label_nxs, label_right="Simulation", title_text=textwrap.fill(label_sim, 90), ax=ax_map,
                      intensity_min=intensity_min, intensity_max=intensity_max,
                      y_range=y_plot_range, z_range=z_plot_range, match_horizontal_axes=True)
        map_axes = [ax_map]
    else:
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # Plot 2D maps (no grid is added to these)
        log_plot_2d(hist_nxs, y_edges_nxs, z_edges_nxs, label_nxs, ax=axes[0, 0],
                    intensity_min=intensity_min, intensity_max=intensity_max,
                    y_range=y_plot_range, z_range=z_plot_range, output='none')

        log_plot_2d(hist_sim, y_edges_sim, z_edges_sim, textwrap.fill(label_sim, 70), ax=axes[0, 1],
                    intensity_min=intensity_min, intensity_max=intensity_max,
                    y_range=y_plot_range, z_range=z_plot_range, output='none')
        map_axes = [axes[0, 0], axes[0, 1]]

        gs = axes[1, 0].get_gridspec()
        axes[1, 0].remove()
        axes[1, 1].remove()
        ax_bottom = fig.add_subplot(gs[1:, :])
    # zooming one map zooms all of them, and the Qy axis of the 1D slice
    link_axes(map_axes, ax_bottom)

    if profile is not None:
        y_bins = 0.5 * (y_edges_sim[1:] + y_edges_sim[:-1])
        values_nxs, errors_nxs, y_bins_nxs = profile['counts'], profile['counts_error'], y_bins
        values_sim, errors_sim, y_bins_sim = profile['expected'], profile['expected_error'], y_bins
        title, z_limits = profile['title'], []
    else:
        qz_min_index = np.digitize(q_min, z_edges_sim) - 1
        qz_max_index = np.digitize(q_max, z_edges_sim) - 1

        # For 1D extraction, replace NaN with 0 so np.sum works properly
        hist_nxs_1d = np.nan_to_num(hist_nxs, nan=0.0)
        hist_sim_1d = np.nan_to_num(hist_sim, nan=0.0)

        values_nxs, errors_nxs, y_bins_nxs, z_limits = extract_range_to_1d(
            hist_nxs_1d, hist_nxs_error, y_edges_nxs, z_edges_nxs, [qz_min_index, qz_max_index]
        )
        values_sim, errors_sim, y_bins_sim, _ = extract_range_to_1d(
            hist_sim_1d, hist_sim_error, y_edges_sim, z_edges_sim, [qz_min_index, qz_max_index]
        )
        title = f"Qz=[{z_limits[0]:.4f} 1/nm, {z_limits[1]:.4f} 1/nm]"
    plot_q_1d(values_nxs, errors_nxs, y_bins_nxs, 'Qy [1/nm]', color='blue',
              title_text='', label=label_nxs, ax=ax_bottom, limits=y_plot_range, output='none')
    plot_q_1d(values_sim, errors_sim, y_bins_sim, 'Qy [1/nm]', color='green',
              label='Simulation', ax=ax_bottom, limits=y_plot_range, output='none')

    for ax in map_axes:
        for z_limit in z_limits:  # the summed Qz range
            ax.axhline(z_limit, color='magenta', linestyle='--')

    # Format 1D overlay plot (grid only on the major ticks of this plot)
    ax_bottom.set_title(title)
    ax_bottom.grid(True, which='major')
    ax_bottom.legend(loc='upper left')

    plt.tight_layout()
    plt.savefig(savename, dpi=300)
    plt.close(fig)
    logger.info(f"Created comparison plot: {savename}")



def save_joint_comparison_plot(
    hist_nxs1: np.ndarray,
    hist_nxs_error1: np.ndarray,
    y_edges_nxs1: np.ndarray,
    z_edges_nxs1: np.ndarray,
    hist_sim_masked1: np.ndarray,
    hist_sim_error_masked1: np.ndarray,
    edges_sim1_0: np.ndarray,
    edges_sim1_1: np.ndarray,
    hist_nxs2: np.ndarray,
    hist_nxs_error2: np.ndarray,
    y_edges_nxs2: np.ndarray,
    z_edges_nxs2: np.ndarray,
    hist_sim_masked2: np.ndarray,
    hist_sim_error_masked2: np.ndarray,
    edges_sim2_0: np.ndarray,
    edges_sim2_1: np.ndarray,
    q_min: float,
    q_max: float,
    y_plot_range: List[float],
    z_plot_range: List[float],
    savename: str,
    label_sim1: str = "Sample 1 Sim",
    label_sim2: str = "Sample 2 Sim",
    split_view: bool = False
) -> None:
    """
    Save a 3x2 joint comparison plot of experimental and simulated data for two samples (with
    split_view: one 2D map per sample, the measurement for Qy < 0 and the simulation for Qy > 0).
    The axes of the 2D maps and the Qy axis of the 1D slice are shared.

    Parameters
    ----------
    hist_nxs1 : np.ndarray
        NeXus data histogram for sample 1.
    hist_nxs_error1 : np.ndarray
        NeXus data errors for sample 1.
    y_edges_nxs1 : np.ndarray
        NeXus y edges for sample 1.
    z_edges_nxs1 : np.ndarray
        NeXus z edges for sample 1.
    hist_sim_masked1 : np.ndarray
        Simulated data histogram for sample 1.
    hist_sim_error_masked1 : np.ndarray
        Simulated data errors for sample 1.
    edges_sim1_0 : np.ndarray
        Simulation y edges for sample 1.
    edges_sim1_1 : np.ndarray
        Simulation z edges for sample 1.
    hist_nxs2 : np.ndarray
        NeXus data histogram for sample 2.
    hist_nxs_error2 : np.ndarray
        NeXus data errors for sample 2.
    y_edges_nxs2 : np.ndarray
        NeXus y edges for sample 2.
    z_edges_nxs2 : np.ndarray
        NeXus z edges for sample 2.
    hist_sim_masked2 : np.ndarray
        Simulated data histogram for sample 2.
    hist_sim_error_masked2 : np.ndarray
        Simulated data errors for sample 2.
    edges_sim2_0 : np.ndarray
        Simulation y edges for sample 2.
    edges_sim2_1 : np.ndarray
        Simulation z edges for sample 2.
    q_min : float
        Minimum Qz for 1D slice extraction.
    q_max : float
        Maximum Qz for 1D slice extraction.
    y_plot_range : list of float
        Plotting range for y axis.
    z_plot_range : list of float
        Plotting range for z axis.
    savename : str
        Path to save the generated plot.
    label_sim1 : str, optional
        Label for the sample 1 simulated data plot.
    label_sim2 : str, optional
        Label for the sample 2 simulated data plot.
    split_view : bool, optional
        One split 2D map per sample instead of two separate maps.
    """
    import matplotlib.pyplot as plt
    from .plotting_utils import joint_comparison_figure

    samples = [
        {'measured': (hist_nxs1, hist_nxs_error1, y_edges_nxs1, z_edges_nxs1),
         'simulated': (hist_sim_masked1, hist_sim_error_masked1, edges_sim1_0, edges_sim1_1),
         'title': None, 'map_labels': ("Sample 1 Measurement", label_sim1),
         'legend_labels': ("Sample 1 Measurement", label_sim1)},
        {'measured': (hist_nxs2, hist_nxs_error2, y_edges_nxs2, z_edges_nxs2),
         'simulated': (hist_sim_masked2, hist_sim_error_masked2, edges_sim2_0, edges_sim2_1),
         'title': None, 'map_labels': ("Sample 2 Measurement", label_sim2),
         'legend_labels': ("Sample 2 Measurement", label_sim2)},
    ]
    fig = joint_comparison_figure(samples, q_min, q_max, y_plot_range, z_plot_range, split_view=split_view)
    fig.savefig(savename, dpi=300)
    plt.close(fig)
    logger.info(f"Created joint comparison plot: {savename}")



def create_fit_evolution_gif(
    output_dir: str,
    gif_name: str = "fit_evolution.gif",
    duration: int = 500,
    is_joint: bool = False
) -> None:
    """
    Find all fit_eval_*.png files in output_dir, sort them by evaluation index,
    and compile them into an animated GIF.

    Parameters
    ----------
    output_dir : str
        Directory containing the PNG files.
    gif_name : str, optional
        Filename of the output GIF. Default is 'fit_evolution.gif'.
    duration : int, optional
        Duration of each frame in milliseconds. Default is 500.
    is_joint : bool, optional
        Whether the fitting process was joint (dual-sample).
    """
    import glob
    import re
    from PIL import Image

    if is_joint:
        pattern = os.path.join(output_dir, "fit_eval_joint_*.png")
        png_files = glob.glob(pattern)
        if not png_files:
            pattern = os.path.join(output_dir, "fit_eval_*.png")
            png_files = [f for f in glob.glob(pattern) if "_s1_" not in os.path.basename(f) and "_s2_" not in os.path.basename(f)]
    else:
        pattern = os.path.join(output_dir, "fit_eval_*.png")
        # (TOF: the plots of the first wavelength slice; those of the others have the suffix _slice<n>)
        png_files = [f for f in glob.glob(pattern) if "_joint_" not in os.path.basename(f) and "_slice" not in os.path.basename(f)]

    if not png_files:
        logger.info("No fit evaluation PNG figures found to create GIF.")
        return

    def get_eval_index(filepath):
        basename = os.path.basename(filepath)
        match = re.search(r'(\d+)', basename)
        if match:
            return int(match.group(1))
        return 0

    png_files.sort(key=get_eval_index)

    images = [Image.open(f) for f in png_files]
    gif_path = os.path.join(output_dir, gif_name)

    images[0].save(
        gif_path,
        save_all=True,
        append_images=images[1:],
        duration=duration,
        loop=0
    )
    logger.info(f"Created animated fit evolution GIF: {gif_path}")
