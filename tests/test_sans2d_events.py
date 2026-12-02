import os
import scipp as sc
import h5py
import numpy as np
import pytest

from mcstas_gisans.nexus_reader import read_sans2d_events, sans2d_rear_pixel_row


def _write_raw_with_events(path, event_spectra, event_tof_us):
    # spectra 9, 10, 11: rear (pixel 5, row 0), rear (pixel 7, row 25), front detector
    detector_ids = np.array([1100005, 1201007, 2100000])
    with h5py.File(path, 'w') as f:
        raw = f.create_group('raw_data_1')
        raw['beamline'] = np.array([b'SANS2D'])
        raw['title'] = np.array([b'test run'])
        raw['duration'] = np.array([10.0], dtype=np.float32)
        raw['detector_1/spectrum_index'] = np.array([9, 10, 11], dtype=np.int32)
        raw['isis_vms_compat/UDET'] = np.concatenate([np.arange(1, 9), detector_ids]).astype(np.int32)
        # NXevent_data as in the real files (one pulse here): read with scippnexus
        raw.attrs['NX_class'] = 'NXentry'
        events = raw.create_group('detector_1_events')
        events.attrs['NX_class'] = 'NXevent_data'
        events['event_id'] = np.asarray(event_spectra, dtype=np.uint32)
        events['event_time_offset'] = np.asarray(event_tof_us, dtype=np.float32)
        events['event_time_offset'].attrs['units'] = 'microsecond'
        events['event_time_zero'] = np.array([0.0])
        events['event_time_zero'].attrs.update(units='second', offset='2019-10-10T13:01:44')
        events['event_index'] = np.array([0], dtype=np.uint64)


def test_pixel_row_of_the_detector_ids():
    pixel, row = sans2d_rear_pixel_row([1100000, 1101511, 1102000, 1523511])
    assert list(pixel) == [0, 511, 0, 511]
    assert list(row) == [0, 1, 2, 119]  # left tube 0, right tube 0, left tube 1, last right tube


def test_events_are_binned_per_rear_pixel_in_seconds(tmp_path):
    pytest.importorskip('scipp')
    path = tmp_path / 'raw.nxs'
    _write_raw_with_events(path, [10, 9, 11, 10], [1000.0, 2000.0, 3000.0, 4000.0])
    da = read_sans2d_events(path)
    per_pixel = da.bins.size().values
    assert per_pixel.sum() == 3  # the front-detector event is dropped
    assert per_pixel[7 * 120 + 25] == 2 and per_pixel[5 * 120 + 0] == 1
    tof = np.sort(da.bins.constituents['data'].coords['tof'].values)
    assert tof == pytest.approx([1e-3, 2e-3, 4e-3])


def test_mg_plot_reduces_measured_events_like_simulated_ones(tmp_path):
    pytest.importorskip('scipp')
    pytest.importorskip('scippneutron')
    from mcstas_gisans.plot_cli import create_argparser
    from mcstas_gisans.plot import get_datasets
    path = tmp_path / 'raw.nxs'
    # two rear events at 50 ms (~6.3 AA over ~31.3 m), one at 70 ms (~8.9 AA), one front-detector event
    _write_raw_with_events(path, [9, 10, 10, 11], [50000.0, 50000.0, 70000.0, 50000.0])
    wide_bins = ['--qy_bins', '-5', '5', '40', '--qz_bins', '-5', '5', '25']   # every event inside the bins
    args = create_argparser().parse_args(['--nxs', str(path), '--instrument', 'sans2d', '--alpha', '0.3',
                                          '--sample_orientation', '1', '--wavelength_slice', '6.0', '7.0'] + wide_bins)
    hist, _, _, _, _ = get_datasets(args)[0]
    assert hist.sum() == pytest.approx(2.0)
    args = create_argparser().parse_args(['--nxs', str(path), '--instrument', 'sans2d', '--alpha', '0.3',
                                          '--sample_orientation', '1'])
    assert get_datasets(args)[0][0].sum() == pytest.approx(3.0)


def _tof_dataset(path, extra):
    from mcstas_gisans.plot_cli import create_argparser
    from mcstas_gisans.plot import get_datasets
    args = create_argparser().parse_args(['--nxs', str(path), '--instrument', 'sans2d', '--alpha', '0.3',
                                          '--sample_orientation', '1'] + extra)
    return get_datasets(args)[0]


def test_tof_q_bins_do_not_depend_on_the_plot_range(tmp_path):
    # the plot range only sets the axis limits (as in Mantid / esssans, the Q bins are a separate choice): zooming
    # must not make the bins narrower than a pixel (combs of empty bins)
    pytest.importorskip('scipp')
    pytest.importorskip('scippneutron')
    path = tmp_path / 'raw.nxs'
    _write_raw_with_events(path, [9, 10, 10, 11], [50000.0, 50000.0, 70000.0, 50000.0])
    hist, _, y_edges, z_edges, _ = _tof_dataset(path, [])
    zoomed, _, y_zoomed, z_zoomed, _ = _tof_dataset(path, ['--y_plot_range', '-0.05', '0.05', '--z_plot_range', '0', '0.1'])
    np.testing.assert_array_equal(y_zoomed, y_edges)
    np.testing.assert_array_equal(z_zoomed, z_edges)
    np.testing.assert_array_equal(zoomed, hist)


def test_tof_q_bins_option_sets_the_bin_edges(tmp_path):
    pytest.importorskip('scipp')
    pytest.importorskip('scippneutron')
    path = tmp_path / 'raw.nxs'
    _write_raw_with_events(path, [9, 10, 10, 11], [50000.0, 50000.0, 70000.0, 50000.0])
    hist, _, y_edges, z_edges, _ = _tof_dataset(path, ['--qy_bins', '-5', '5', '40', '--qz_bins', '-5', '5', '25'])
    np.testing.assert_allclose(y_edges, np.linspace(-5, 5, 41))
    np.testing.assert_allclose(z_edges, np.linspace(-5, 5, 26))
    assert hist.shape == (40, 25)
    assert hist.sum() == pytest.approx(3.0)  # all rear events inside the bins


@pytest.mark.parametrize('bins', [['0.2', '-0.2', '10'], ['-0.2', '0.2', '0'], ['-0.2', '0.2', '2.5']])
def test_invalid_q_bins_are_rejected(monkeypatch, bins):
    from mcstas_gisans.plot_cli import create_argparser, parse_args
    monkeypatch.setattr('sys.argv', ['mg_plot', '--nxs', 'x.nxs', '--qy_bins'] + bins)
    with pytest.raises(SystemExit):
        parse_args(create_argparser())


def test_default_tof_q_grid_of_a_slice_covers_the_slice(tmp_path, capsys):
    """mg_plot --wavelength_slice (review A-06, NEW-04): by default the Q bins are those of the slice in mg_fit
    (tof_slices.slice_q_edges: uniform, one pixel wide at the centre wavelength, covering the detector at every
    wavelength of the slice), whatever the events are, so no event of the slice is lost."""
    pytest.importorskip('scipp')
    pytest.importorskip('scippneutron')
    from mcstas_gisans.plot_cli import create_argparser
    from mcstas_gisans.plot import get_datasets, build_plot_instrument
    from mcstas_gisans.tof_slices import slice_q_edges
    path = tmp_path / 'raw.nxs'
    _write_raw_with_events(path, [9, 10, 10, 11], [50000.0, 50000.0, 70000.0, 50000.0])
    argv = ['--nxs', str(path), '--instrument', 'sans2d', '--alpha', '0.3', '--sample_orientation', '1',
            '--wavelength_slice', '6.0', '7.0']
    args = create_argparser().parse_args(argv)
    hist, _, y_edges, z_edges, _ = get_datasets(args)[0]
    instrument, _, _ = build_plot_instrument(args, {})
    y_grid, z_grid = slice_q_edges(instrument, 6.0, 7.0)
    np.testing.assert_allclose(y_edges, y_grid, rtol=1e-12)
    np.testing.assert_allclose(z_edges, z_grid, rtol=1e-12)
    np.testing.assert_allclose(np.diff(y_edges), np.diff(y_edges)[0], rtol=1e-9)  # uniform
    # both events of the slice are counted, also that of detector row 0 at ~6.3 AA (outside the old pixel grid)
    assert hist.sum() == pytest.approx(2.0)
    assert "covering the slice" in capsys.readouterr().out
    # the same edges for any other data set of the same instrument and slice (here: other events)
    _write_raw_with_events(path, [10, 10], [52000.0, 54000.0])
    _, _, y_other, z_other, _ = get_datasets(create_argparser().parse_args(argv))[0]
    np.testing.assert_array_equal(y_other, y_edges)
    np.testing.assert_array_equal(z_other, z_edges)


RUN_60998 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'sans2d_local', 'SANS2D00060998.nxs')


@pytest.mark.skipif(not os.path.exists(RUN_60998), reason="needs the local SANS2D run 60998 (not in the repository)")
def test_read_sans2d_has_monitors_proton_charge_logs_and_pulse_times():
    """Review A-07: the raw file read with scippnexus: events with their pulse time, the 8 monitors, the proton charge
    (total and per pulse) and the detector position logs."""
    from mcstas_gisans.nexus_reader import read_sans2d
    dg = read_sans2d(RUN_60998)
    events = dg['data']
    assert int(events.bins.size().sum().value) == 1558820
    assert 'event_time_zero' in events.bins.coords
    assert sorted(dg['monitors']) == [f'monitor_{i}' for i in range(1, 9)]
    assert dg['proton_charge'].unit == sc.Unit('uAh') and dg['proton_charge'].value == pytest.approx(142.203, abs=1e-3)
    assert dg['proton_charge_per_pulse'].sizes['time'] == 129037
    assert dg['logs']['Rear_Det_Z'].to(unit='m').value == pytest.approx(11.998928, abs=1e-6)
