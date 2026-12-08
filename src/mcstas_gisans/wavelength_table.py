"""
Wavelength lookup tables (review A-01): the wavelength of a neutron from its time of flight and flight path, with the
emission time of the moderator (and, for tables made by ESS, the chopper cascade), in the format of the ESS reduction
(essreduce ``ess.reduce.unwrap`` LookupTable, saved with ``LookupTable.save_hdf5``).

Without a table mcstas_gisans converts a time of flight t over the flight path L = L1 + L2 as
lambda = h t / (m_n L), as the facility reductions of the short-pulse instruments do (Mantid ConvertUnits for ISIS,
the CSNS VSANS script): it neglects the emission time, a bias of 1-2 % in wavelength (and Q) at short wavelengths.
The bias is the same for the measurement and the simulation, so the comparison is consistent but biased. With a
table (``--instrument_wavelength_table FILE``, or ``"wavelength_table"`` in an instrument definition), the wavelength of
every (pixel, TOF bin) and of every event comes from the table instead, for the measurement and the simulation alike.

A table maps (distance from the source [m], event_time_offset = time since the pulse modulo the frame [us]) to the
mean wavelength [Angstrom] (with its standard deviation). ESS provides the tables of its instruments (long pulse,
choppers: there the table is required). For other sources a table can be made from the neutrons of the McStas
model with essreduce (Python >= 3.12): ``python -m mcstas_gisans.wavelength_table`` (build_table_from_mcpl). Reading
and using a table needs scipp and scipy only.
"""
import argparse
import logging
from functools import lru_cache
from typing import Optional, Sequence

import numpy as np

from .gisans_graph import H_OVER_MN

logger = logging.getLogger(__name__)

#: cells of a table whose relative standard deviation of the wavelength exceeds this are not used (NaN): there the
#: time of flight does not determine the wavelength (frame overlap, closed choppers)
DEFAULT_RELATIVE_ERROR_LIMIT = 0.01


class WavelengthTable:
    """A wavelength lookup table (essreduce format), evaluated by bilinear interpolation in (distance, time)."""

    def __init__(self, distance_m: np.ndarray, time_us: np.ndarray, wavelength: np.ndarray,
                 stddev: Optional[np.ndarray], pulse_period_s: float, pulse_stride: int = 1,
                 relative_error_limit: float = DEFAULT_RELATIVE_ERROR_LIMIT, source: str = ''):
        from scipy.interpolate import RegularGridInterpolator
        values = np.array(wavelength, dtype=np.float64)
        if stddev is not None:
            with np.errstate(invalid='ignore', divide='ignore'):
                values[np.asarray(stddev) / values > relative_error_limit] = np.nan
        self.distance = np.asarray(distance_m, dtype=np.float64)
        self.time = np.asarray(time_us, dtype=np.float64)
        self.values = values
        self.frame_s = float(pulse_period_s) * int(pulse_stride)
        self.pulse_period_s, self.pulse_stride = float(pulse_period_s), int(pulse_stride)
        self.source = source
        self._interpolate = RegularGridInterpolator((self.distance, self.time), values, bounds_error=False,
                                                    fill_value=np.nan)

    @classmethod
    def load(cls, path: str, relative_error_limit: float = DEFAULT_RELATIVE_ERROR_LIMIT) -> 'WavelengthTable':
        """A table saved with essreduce's LookupTable.save_hdf5 (a scipp DataGroup: array, pulse_period, pulse_stride)."""
        import scipp as sc
        dg = sc.io.load_hdf5(path)
        if not isinstance(dg, sc.DataGroup) or 'array' not in dg or 'pulse_period' not in dg:
            raise ValueError(f"{path} is not a wavelength lookup table (essreduce LookupTable.save_hdf5).")
        array = dg['array']
        if set(array.dims) != {'distance', 'event_time_offset'}:
            raise ValueError(f"{path}: the table must have the dimensions distance and event_time_offset, got {array.dims}")
        array = array.transpose(['distance', 'event_time_offset'])
        wavelength = array.data.to(unit='angstrom')
        stddev = sc.stddevs(wavelength).values if wavelength.variances is not None else None
        return cls(array.coords['distance'].to(unit='m').values, array.coords['event_time_offset'].to(unit='us').values,
                   wavelength.values, stddev, float(dg['pulse_period'].to(unit='s').value), int(dg.get('pulse_stride', 1)),
                   relative_error_limit, source=str(path))

    def __call__(self, tof_s, path_length_m) -> np.ndarray:
        """The wavelength [Angstrom] of times of flight [s] since the pulse (any frame: folded into the table's frame)
        over flight paths [m] from the source; NaN outside the table or where it is masked."""
        tof, path = np.broadcast_arrays(np.asarray(tof_s, dtype=np.float64), np.asarray(path_length_m, dtype=np.float64))
        eto = np.mod(tof, self.frame_s) * 1e6
        points = np.stack([path.reshape(-1), eto.reshape(-1)], axis=-1)
        return self._interpolate(points).reshape(tof.shape)

    def emission_offsets(self, distance_m: float) -> np.ndarray:
        """The apparent emission times [us] along the table at a distance: t - L lambda m / h (for checks)."""
        row = self._interpolate(np.stack([np.full_like(self.time, distance_m), self.time], axis=-1))
        return self.time - distance_m * row / H_OVER_MN * 1e6


@lru_cache(maxsize=8)
def load_table(path: str, relative_error_limit: float = DEFAULT_RELATIVE_ERROR_LIMIT) -> WavelengthTable:
    return WavelengthTable.load(path, relative_error_limit)


def build_table_from_mcpl(mcpl_path: str, distance: float, ltotal_range: Sequence[float], pulse_frequency: float,
                          pulse_stride: int = 1, distance_resolution: float = 0.1, time_resolution_us: float = 50.0,
                          output: Optional[str] = None):
    """
    A wavelength lookup table from the neutrons of a McStas MCPL file (essreduce, Python >= 3.12): every neutron with
    its time (since the pulse), wavelength and weight at the distance `distance` [m] from the source (e.g. the MCPL
    plane before the sample: the nominal source-sample distance of the instrument minus the MCPL-sample distance), for
    flight paths ltotal_range = (min, max) [m] from the source (to the nearest and farthest pixel), the source
    frequency [Hz] and the pulse stride (2 for frame skipping). Beyond the MCPL plane the neutrons fly freely, so the
    table holds the emission time of the source and the selection of the instrument before the plane. Saved to
    `output` (LookupTable.save_hdf5) if given; returns the essreduce LookupTable.
    """
    try:
        import scipp as sc
        from ess.reduce.nexus.types import SampleRun
        from ess.reduce.unwrap import lut
    except ImportError as error:
        raise ImportError("Building a wavelength lookup table needs essreduce (>= 26.9, Python >= 3.12): "
                          f"pip install essreduce ({error})") from None
    import mcpl
    times, wavelengths, weights = [], [], []
    with mcpl.MCPLFile(mcpl_path) as f:
        for block in f.particle_blocks:
            keep = block.pdgcode == 2112
            times.append(np.asarray(block.time[keep], dtype=np.float64) * 1e3)            # ms -> us
            ekin_mev = np.asarray(block.ekin[keep], dtype=np.float64) * 1e9                # MeV -> meV
            wavelengths.append(9.044567 / np.sqrt(ekin_mev))                               # Angstrom
            weights.append(np.asarray(block.weight[keep], dtype=np.float64))
    time_us, wavelength, weight = (np.concatenate(v) for v in (times, wavelengths, weights))
    if len(time_us) == 0:
        raise ValueError(f"{mcpl_path}: no neutrons")
    reading = lut.BeamlineComponentReading(
        time_of_arrival=sc.array(dims=['event'], values=time_us, unit='us'),   # essreduce needs us here
        wavelength=sc.array(dims=['event'], values=wavelength, unit='angstrom'),
        weight=sc.array(dims=['event'], values=weight, unit='counts'),
        distance=sc.scalar(float(distance), unit='m'))
    low = max(float(ltotal_range[0]), float(distance) + 2 * float(distance_resolution))
    if low > float(ltotal_range[0]):   # essreduce pads the range by the distance step; it must start after the MCPL plane
        logger.info(f"The table starts at {low:g} m (2 distance steps after the MCPL plane at {distance:g} m).")
    ltotal_range = (low, float(ltotal_range[1]))
    table = lut.make_wavelength_lut_from_simulation(
        simulation=lut.SimulationResults[SampleRun](readings={'mcpl': reading}),
        ltotal_range=(sc.scalar(float(ltotal_range[0]), unit='m'), sc.scalar(float(ltotal_range[1]), unit='m')),
        distance_resolution=sc.scalar(float(distance_resolution), unit='m'),
        time_resolution=sc.scalar(float(time_resolution_us), unit='us'),
        pulse_period=(1.0 / sc.scalar(float(pulse_frequency), unit='Hz')).to(unit='us'),
        pulse_stride=int(pulse_stride))
    if output:
        table.save_hdf5(output)
        logger.info(f"Saved the wavelength lookup table to {output}")
    return table


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog='python -m mcstas_gisans.wavelength_table',
        description="Make a wavelength lookup table (essreduce format, review A-01) from the neutrons of a McStas MCPL "
                    "file; use it with --instrument_wavelength_table. Needs essreduce (Python >= 3.12).")
    parser.add_argument('mcpl', help='MCPL file of the McStas model (neutrons with their time since the pulse).')
    parser.add_argument('--distance', type=float, required=True, help='Distance of the MCPL plane from the source (the time zero) [m].')
    parser.add_argument('--ltotal', type=float, nargs=2, required=True, metavar=('MIN', 'MAX'), help='Range of the flight paths from the source to the pixels [m].')
    parser.add_argument('--frequency', type=float, required=True, help='Source frequency [Hz] (e.g. 14 ESS, 10 ISIS TS2, 25 CSNS).')
    parser.add_argument('--stride', type=int, default=1, help='Pulse stride: 2 for frame skipping (default 1).')
    parser.add_argument('--distance_resolution', type=float, default=0.1, help='Distance step of the table [m] (default 0.1).')
    parser.add_argument('--time_resolution', type=float, default=50.0, help='Time step of the table [us] (default 50).')
    parser.add_argument('-o', '--output', required=True, help='Output file (.h5).')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    build_table_from_mcpl(args.mcpl, args.distance, args.ltotal, args.frequency, args.stride, args.distance_resolution,
                          args.time_resolution, args.output)


if __name__ == '__main__':
    main()
