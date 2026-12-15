"""
Tests for command line overrides of instrument parameters in the plot CLI
"""
import os
import pytest
import sys
import copy
from mcstas_gisans.plot_cli import create_argparser, parse_args
from mcstas_gisans.instrument_defaults import instrument_defaults
from mcstas_gisans.nexus_reader import read_nexus_raw
from mcstas_gisans.instrument import Instrument

@pytest.fixture
def patch_instrument_defaults(monkeypatch):
    """Fixture to ensure instrument_defaults are restored after each test."""
    original = copy.deepcopy(instrument_defaults)
    monkeypatch.setattr("mcstas_gisans.instrument_defaults.instrument_defaults", instrument_defaults)
    yield instrument_defaults
    # restore
    instrument_defaults.clear()
    instrument_defaults.update(original)

@pytest.mark.parametrize("instrument_name, sample_dist, pixels, size, centre_offset", [
    ("d22", "15.5", ["512", "256"], ["2.048", "2.048"], ["0.1", "-0.2"]),
    ("skadi", "10.0", ["1024", "1024"], ["4.0", "4.0"], ["0.0", "0.0"]),
])
def test_plot_instrument_overrides(patch_instrument_defaults, monkeypatch, instrument_name, sample_dist, pixels, size, centre_offset):
    # We need to pass required args: --nxs and instrument overrides
    argv = [
        "scan",
        "--nxs", "data/paper/d22_measurement/073174.nxs",
        "-i", instrument_name,
        "--instrument_sample_detector_distance", sample_dist,
        "--instrument_detector_pixels", *pixels,
        "--instrument_detector_size", *size,
        "--instrument_detector_centre_offset", *centre_offset,
    ]

    monkeypatch.setattr(sys, "argv", argv)
    defaults_before = copy.deepcopy(instrument_defaults)
    args = parse_args(create_argparser())

    # The overrides are applied to the instrument built for plotting, never to the defaults
    from mcstas_gisans.plot import build_plot_instrument
    instrument, current_inst, _ = build_plot_instrument(args, {})
    assert instrument_defaults == defaults_before
    assert current_inst['sample_detector_distance'] == float(sample_dist)
    assert current_inst['detector']['pixels'] == [int(p) for p in pixels]
    assert current_inst['detector']['size'] == [float(s) for s in size]
    assert current_inst['detector']['direct_beam_centre_offset'] == [float(c) for c in centre_offset]

    if instrument_name == "d22":
        # the interpretation of a measured image uses the overridden settings
        instrument = Instrument(current_inst, alpha_inc_deg=0.24, wavelength_selected=6.0, sample_orientation=2)
        q_y, q_z = instrument.get_q_pixel_limits()
        # a measured image that does not match the overridden pixel count is rejected
        with pytest.raises(ValueError):
            instrument.image_in_sample_frame(read_nexus_raw("data/paper/d22_measurement/073174.nxs"))

        # sample_orientation=2 rotates the detector 90 degrees, so the NeXus x/y pixel
        # counts (pixels[0]/pixels[1]) map to the BornAgain frame's z/y (not y/z) axes.
        assert len(q_y) == int(pixels[1]) + 1
        assert len(q_z) == int(pixels[0]) + 1


def test_default_labels_are_file_names(tmp_path):
    """Review NEW-07: without --label/--nxs_label the plots are labelled with the file names (full paths overlapped
    the subplot titles); files of the same name get their paths relative to the common directory."""
    from mcstas_gisans.plot import default_labels
    assert default_labels(['/a/b/run1.h5', 'c/run2.h5']) == ['run1.h5', 'run2.h5']
    assert default_labels([str(tmp_path / 'x' / 'sim.h5'), str(tmp_path / 'y' / 'sim.h5'), 'other.h5']) == \
        [os.path.join('x', 'sim.h5'), os.path.join('y', 'sim.h5'), 'other.h5']
