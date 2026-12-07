"""
TOF frames (review A-05): --tof_frame_period / --tof_frame_start fold the simulated time since the pulse (one McStas
pulse) into the recorded window, as a data acquisition with that window records the steady state of a pulse train
(frame overlap, frame skipping).
"""
import numpy as np
import pytest

from mcstas_gisans.run import fold_into_frame
from test_run import COMMON_ARGV, _prepare_run, _read_events

TOF_ARGV = COMMON_ARGV + ["-i", "skadi", "--no_mcpl_filtering", "--no_t0_correction"]


def test_fold_into_frame():
    t = np.array([0.010, 0.0167, 0.050, 0.0968, 0.110, 0.200])
    np.testing.assert_array_equal(fold_into_frame(t, None), t)
    folded = fold_into_frame(t, (0.0167, 0.080))
    np.testing.assert_allclose(folded, [0.090, 0.0167, 0.050, 0.0168, 0.030, 0.040], atol=1e-12)
    assert np.all((folded >= 0.0167) & (folded < 0.0967))
    assert fold_into_frame(np.array([0.0167 - 1e-18]), (0.0167, 0.080))[0] < 0.0967   # never the upper edge


def test_folding_one_pulse_equals_the_steady_state_of_a_pulse_train():
    """The window of a long pulse train (pulses every `period`, each with the same arrival-time distribution) records
    the histogram of the folded arrival times of one pulse."""
    rng = np.random.default_rng(1)
    t = rng.gamma(4.0, 0.012, 20000)             # arrivals of one pulse, spread over several frames [s]
    start, period = 0.0167, 0.040
    edges = np.linspace(start, start + period, 41)
    train = sum(np.histogram(t + k * period, edges)[0] for k in range(-20, 21))   # window of pulse 0, pulses -20..20
    np.testing.assert_array_equal(np.histogram(fold_into_frame(t, (start, period)), edges)[0], train)


@pytest.mark.parametrize('cli, message', [(['--tof_frame_period', '0'], 'must be positive'),
                                          (['--tof_frame_start', '16'], 'give both')])
def test_invalid_frame_options(cli, message, capsys):
    with pytest.raises(SystemExit):
        _prepare_run(TOF_ARGV + cli)
    assert message in capsys.readouterr().err


def test_frame_options_need_a_tof_instrument():
    with pytest.raises(ValueError, match='not a TOF instrument'):
        _prepare_run(COMMON_ARGV + ["-i", "d22", "--wavelength_selected", "6.0", "--tof_frame_period", "40"])


def test_simulated_events_and_tof_histograms_are_folded():
    """Same seed: the events (and the (pixel, TOF bin) histograms of mg_fit) of a run with a frame are those of the
    run without it, folded."""
    from mcstas_gisans.run import process_particles
    particles, params = _prepare_run(TOF_ARGV + ['--seed', '2'])
    particles = particles[:60]
    plain = _read_events([process_particles(particles, params)['temp_h5_path']])
    assert len(plain) > 0
    lo, hi = plain['tof'].min(), plain['tof'].max()
    start, period = lo + 0.3 * (hi - lo), 0.3 * (hi - lo)   # folds events from both sides of the window
    _, framed_params = _prepare_run(TOF_ARGV + ['--seed', '2', '--tof_frame_period', str(period * 1e3),
                                                '--tof_frame_start', str(start * 1e3)])
    assert framed_params['tof_frame'] == pytest.approx((start, period))
    framed = _read_events([process_particles(particles, framed_params)['temp_h5_path']])
    expected = plain.copy()
    expected['tof'] = fold_into_frame(plain['tof'], framed_params['tof_frame'])
    expected = np.sort(expected, order=['detector_id', 'tof', 'weight'])
    np.testing.assert_array_equal(framed['detector_id'], expected['detector_id'])
    np.testing.assert_allclose(framed['tof'], expected['tof'], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(framed['weight'], expected['weight'])
    assert np.any(framed['tof'] != np.sort(plain, order=['detector_id', 'tof', 'weight'])['tof'])

    # TOF histogram mode (mg_fit --wavelength_slice)
    frame_start, frame_period = framed_params['tof_frame']
    edges = np.linspace(frame_start, frame_start + frame_period, 7)
    framed_params['tof_bin_edges'] = edges
    hist = process_particles(particles, framed_params)['tofHist']
    reference = np.zeros_like(hist)
    tof_bin = np.searchsorted(edges, expected['tof'], 'right') - 1
    inside = (tof_bin >= 0) & (tof_bin < 6)
    np.add.at(reference, (expected['detector_id'][inside], tof_bin[inside]), expected['weight'][inside])
    np.testing.assert_allclose(hist, reference, rtol=1e-12)
    assert hist.sum() == pytest.approx(plain['weight'].sum())   # nothing is lost: every event is inside the window
