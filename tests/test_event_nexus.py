"""
TOF events in the NeXus layout (event_nexus, review C-01): the file is standard NXevent_data (scippnexus reads the
detector, pixel offsets and events), the McStas weights and times of flight round-trip exactly, every event stays in
its pixel, and the metadata collections round-trip with their types and units.
"""
import h5py
import numpy as np
import pytest
import scipp as sc

from mcstas_gisans.event_nexus import is_tof_events_file, load_tof_events, tof_events, write_tof_events


def _events(n=5000, n_pixels=60, seed=2):
    rng = np.random.default_rng(seed)
    return (rng.integers(0, n_pixels, n), rng.uniform(0.005, 0.1, n), rng.uniform(0.01, 3.0, n),
            np.stack([rng.uniform(-0.5, 0.5, n_pixels), rng.uniform(-0.5, 0.5, n_pixels), np.full(n_pixels, 12.0)], 1))


METADATA = {'instrument': {'name': sc.scalar('sans2d'), 'alpha_inc_deg': sc.scalar(0.321, unit='deg'),
                           'sample_orientation': sc.scalar(1), 'no_gravity': sc.scalar(False),
                           'sample_position': sc.vector([0.0, 0.0, 0.0], unit='m'),
                           'parameters_json': sc.scalar('{"a": 1}')},
            'provenance': {'cli_command': sc.scalar('mg_run x.mcpl'), 'random_seed': sc.scalar('None')},
            'sample': {'name': sc.scalar('model'), 'arguments_json': sc.scalar('"r=1"')}}


def test_round_trip_of_events_and_metadata(tmp_path):
    event_id, tof, weight, positions = _events()
    path = str(tmp_path / 'events.nxs')
    write_tof_events(path, event_id, tof, weight, positions, 19.2625, 'sans2d', METADATA, sample_name='model')
    assert is_tof_events_file(path)
    dg = load_tof_events(path)
    data = dg['data']
    assert data.sizes == {'detector_number': len(positions)}
    np.testing.assert_array_equal(data.coords['position'].values, positions)
    assert data.coords['source_position'].value.tolist() == [0.0, 0.0, -19.2625]
    for pixel in (0, 17, len(positions) - 1):
        mine = event_id == pixel
        events = data['detector_number', pixel].values
        np.testing.assert_array_equal(events.coords['tof'].values, tof[mine])  # exact, in the order of the simulation
        np.testing.assert_array_equal(events.values, weight[mine])
        np.testing.assert_array_equal(events.variances, weight[mine] ** 2)
    # the metadata with types and units
    inst = dg['instrument']
    assert inst['name'].value == 'sans2d' and inst['alpha_inc_deg'].unit == sc.Unit('deg')
    assert inst['sample_orientation'].value == 1 and bool(inst['no_gravity'].value) is False
    assert inst['sample_position'].dtype == sc.DType.vector3
    assert dg['provenance']['cli_command'].value == 'mg_run x.mcpl'
    assert 'mcpl' not in dg


def test_the_file_is_standard_nxevent_data(tmp_path):
    """scippnexus (the ESS NeXus reader) loads the detector with its pixel offsets and the events, and the source
    position from its transformation; only event_weight is our own field."""
    import scippnexus as snx
    event_id, tof, weight, positions = _events()
    path = str(tmp_path / 'events.nxs')
    write_tof_events(path, event_id, tof, weight, positions, 19.2625, 'sans2d', METADATA)
    with snx.File(path) as f:
        assert f['entry'].attrs['NX_class'] == 'NXentry'
        detector = f['entry/instrument/detector'][()]
        source = snx.compute_positions(f['entry/instrument/source'][()])
    events = detector['events']
    assert events.bins.size().sum().value == len(event_id)
    np.testing.assert_array_equal(events.bins.size().values, np.bincount(event_id, minlength=len(positions)))
    np.testing.assert_allclose(events.coords['x_pixel_offset'].values, positions[:, 0])
    assert events.bins.coords['event_time_offset'].bins.constituents['data'].unit == sc.Unit('s')
    assert source['position'].value.tolist() == pytest.approx([0.0, 0.0, -19.2625])
    with h5py.File(path, 'r') as f:
        assert f['entry/instrument/detector/events'].attrs['NX_class'] == 'NXevent_data'
        assert f['entry/instrument/detector/events/event_weight'].attrs['units'] == 'counts'


def test_no_events(tmp_path):
    _, _, _, positions = _events()
    path = str(tmp_path / 'empty.nxs')
    write_tof_events(path, np.zeros(0, dtype=int), np.zeros(0), np.zeros(0), positions, 10.0, 'x', {})
    data = load_tof_events(path)['data']
    assert data.bins.size().sum().value == 0


def test_in_memory_form_equals_the_file_form(tmp_path):
    """tof_events (e.g. measured SANS2D events) and load_tof_events give the same events per pixel."""
    event_id, tof, weight, positions = _events()
    path = str(tmp_path / 'events.nxs')
    write_tof_events(path, event_id, tof, weight, positions, 19.2625, 'sans2d', {})
    from_file = load_tof_events(path)['data']
    in_memory = tof_events(event_id, tof, weight, positions)
    assert sc.identical(from_file.bins.sum().data, in_memory.bins.sum().data)
    for pixel in (3, 40):
        np.testing.assert_array_equal(np.sort(from_file['detector_number', pixel].values.coords['tof'].values),
                                      np.sort(in_memory['detector_number', pixel].values.coords['tof'].values))


def test_pixel_outside_the_detector_is_refused(tmp_path):
    _, _, _, positions = _events(n_pixels=4)
    with pytest.raises(ValueError, match='outside the detector'):
        write_tof_events(str(tmp_path / 'x.nxs'), np.array([0, 4]), np.ones(2), np.ones(2), positions, 1.0, 'x', {})


def test_mg_plot_info_prints_the_metadata(tmp_path, capsys):
    """mg_plot --info (review E-10/H-02): the metadata of a simulation file without plotting."""
    import sys
    from mcstas_gisans import plot
    event_id, tof, weight, positions = _events()
    path = str(tmp_path / 'events.nxs')
    metadata = dict(METADATA)
    metadata['provenance'] = dict(METADATA['provenance'], settings_json=sc.scalar('{"alpha": 0.3}'))
    write_tof_events(path, event_id, tof, weight, positions, 19.2625, 'sans2d', metadata)
    argv = sys.argv
    try:
        sys.argv = ['mg_plot', '-f', path, '--info']
        plot.main()
    finally:
        sys.argv = argv
    out = capsys.readouterr().out
    assert f"data: TOF events, {len(event_id)} events" in out
    assert "alpha_inc_deg: 0.321 deg" in out and "cli_command: mg_run x.mcpl" in out
    assert 'settings_json: {"alpha": 0.3}' in out and 'arguments_json: "r=1"' in out
