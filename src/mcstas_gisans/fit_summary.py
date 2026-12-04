"""
The summaries of mg_fit: the CSV of all evaluations and the readable table of the results (.txt). (Split from fit.py, review D-01.)
"""
import logging
import csv
import numpy as np
import os
from typing import Any, Dict, List, Optional, Union

logger = logging.getLogger(__name__)


def format_time(seconds: Optional[float]) -> str:
    """
    Format time in seconds to a human-readable string (hours, minutes, seconds).

    Parameters
    ----------
    seconds : float or None
        Time in seconds.

    Returns
    -------
    str
        Formatted time string.
    """
    if seconds is None or seconds < 0:
        return "N/A"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}h {m}m {s}s"
    elif m > 0:
        return f"{m}m {s}s"
    else:
        return f"{seconds:.2f}s"



def convert_val(value_str: str) -> Union[int, float, str]:
    """
    Convert a string value to integer or float if possible.

    Parameters
    ----------
    value_str : str
        The string to convert.

    Returns
    -------
    int, float, or str
        The converted value, or the original string if conversion fails.
    """
    try:
        return int(value_str)
    except ValueError:
        try:
            return float(value_str)
        except ValueError:
            return value_str



def format_fit_value(v: float) -> str:
    """Format a fitted parameter value with 4 decimal places, falling back to
    scientific notation for nonzero values too small to show at that precision
    (e.g. an SLD on the order of 1e-6), which would otherwise print as 0.0000."""
    text = f"{v:.4f}"
    if v != 0 and float(text) == 0.0:
        return f"{v:.4e}"
    return text



def save_summary_csv(records: List[Dict[str, Any]], output_dir: str, filename: str) -> None:
    """
    Save evaluation records to a CSV file.

    Parameters
    ----------
    records : list of dict
        List of evaluation records.
    output_dir : str
        Output directory.
    filename : str
        Output CSV file name.
    """
    if not records:
        return
    os.makedirs(output_dir, exist_ok=True)
    summary_path = os.path.join(output_dir, filename)
    fieldnames = list(dict.fromkeys(key for r in records for key in r))  # all columns (continued fits: earlier records first)
    # written to a temporary file and renamed: a fit killed while writing leaves the previous complete file, never a
    # truncated one (the fit's own record, fit_evaluations.jsonl, is appended and synced per evaluation; this table is
    # the readable view of it, rewritten after every evaluation so that a running fit can be followed)
    tmp_path = f"{summary_path}.{os.getpid()}.tmp"
    with open(tmp_path, mode='w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow(r)
    os.replace(tmp_path, summary_path)



def save_and_print_summary(
    records: List[Dict[str, Any]],
    output_dir: str,
    filename: str,
    title_header: str,
    extra_summary_text: Optional[str] = None,
    sort_key: str = 'poisson_deviance'
) -> None:
    """
    Save evaluation records to CSV (only the rows of the evaluations, readable by any CSV reader) and the readable
    results table with the fit results and runtimes to a text file of the same name with .txt (review NEW-09), and
    print the table.

    Parameters
    ----------
    records : list of dict
        Evaluation records.
    output_dir : str
        Output directory path.
    filename : str
        CSV filename.
    title_header : str
        Header text for the summary section.
    extra_summary_text : str, optional
        Additional text to append to the summary output.
    """
    if records and sort_key in records[0]:
        records.sort(key=lambda r: (np.isnan(r[sort_key]), r[sort_key]))

    save_summary_csv(records, output_dir, filename)
    summary_path = os.path.join(output_dir, filename)

    text_path = os.path.splitext(summary_path)[0] + '.txt'

    summary_lines = []
    summary_lines.append(f"--- {title_header} Results (Sorted by {sort_key}) ---")
    if records:
        headers = list(records[0].keys())
        col_widths = {h: max(len(h), 12) for h in headers}

        for r in records:
            for h in headers:
                val_str = f"{r[h]:.4e}" if isinstance(r[h], float) else str(r[h])
                col_widths[h] = max(col_widths[h], len(val_str))

        header_row = " | ".join(f"{h:<{col_widths[h]}}" for h in headers)
        separator = "-+-".join("-" * col_widths[h] for h in headers)
        summary_lines.append(header_row)
        summary_lines.append(separator)
        for r in records:
            row_str = " | ".join(
                (f"{r[h]:<{col_widths[h]}.4e}" if isinstance(r[h], float)
                 else f"{str(r[h]):<{col_widths[h]}}")
                for h in headers
            )
            summary_lines.append(row_str)
    else:
        summary_lines.append("No records to display.")

    if extra_summary_text:
        summary_lines.append("\n--- Fit Results ---")
        summary_lines.append(extra_summary_text)

    summary_text_block = "\n".join(summary_lines)
    logger.info("\n" + summary_text_block)
    with open(text_path, 'w') as f:
        f.write(summary_text_block + "\n")
    logger.info(f"\n{title_header} complete! Evaluations saved to {summary_path}, the results table to {text_path}")
