"""
Tests for the command line interfaces
"""
import os
import pytest
import subprocess
import sys

@pytest.mark.parametrize("script", ["run", "plot", "fit_monitor"])
def test_cli_help(script):
    """
    Test calling all scripts with the -h flag, expecting the output to start with 'usage:'.
    """
    result = subprocess.run([sys.executable, "-m", f"mcstas_gisans.{script}", "-h"], capture_output=True, text=True)
    assert result.returncode == 0
    assert result.stdout.startswith("usage:"), f"Unexpected beginning of help text for {script}"

@pytest.mark.parametrize("script", ["run", "plot", "fit_monitor"])
def test_cli_missing_args(script):
    """
    Test calling scripts without required arguments, expecting a non-zero exit code.
    """
    result = subprocess.run([sys.executable, "-m", f"mcstas_gisans.{script}"], capture_output=True, text=True)
    assert result.returncode != 0
    assert "usage:" in result.stderr, f"Expected usage in stderr for {script} missing args"

def test_nxs_data_path_option_present_in_all_nxs_reading_clis():
    """
    --nxs_data_path lets a user override the hard-coded HDF5 paths tried by
    nexus_reader.read_nexus_data(). Every CLI that reads a --nxs file should
    expose it.
    """
    from mcstas_gisans.fit_cli import create_fit_parser
    from mcstas_gisans.plot_cli import create_argparser as create_plot_parser
    from mcstas_gisans.beam_centre_correction import create_argparser as create_bcc_parser

    for parser in (create_fit_parser(), create_plot_parser(), create_bcc_parser()):
        assert '--nxs_data_path' in parser._option_string_actions, (
            f"--nxs_data_path missing from {parser.prog}"
        )


if __name__ == "__main__":
    pytest.main([__file__])


SHARED_FIT_PLOT_OPTIONS = ['--y_plot_range', '--z_plot_range', '--intensity_min', '--nxs_data_path']


def test_options_shared_by_mg_fit_and_mg_plot_are_defined_identically():
    """The options of cli_common (review F-03) have the same definition and help in mg_fit and mg_plot."""
    from mcstas_gisans.fit_cli import create_fit_parser
    from mcstas_gisans.plot_cli import create_argparser as create_plot_parser
    fit_actions = {s: a for a in create_fit_parser()._actions for s in a.option_strings}
    plot_actions = {s: a for a in create_plot_parser()._actions for s in a.option_strings}
    for option in SHARED_FIT_PLOT_OPTIONS:
        a, b = fit_actions[option], plot_actions[option]
        for attribute in ('option_strings', 'dest', 'nargs', 'type', 'default', 'help', 'required'):
            assert getattr(a, attribute) == getattr(b, attribute), (option, attribute)


def test_no_option_is_defined_twice_in_one_tool():
    from collections import Counter
    from mcstas_gisans.fit_cli import create_fit_parser
    from mcstas_gisans.plot_cli import create_argparser as create_plot_parser
    from mcstas_gisans.run_cli import create_argparser as create_run_parser
    for parser in (create_run_parser(), create_fit_parser(), create_plot_parser()):
        counts = Counter(s for a in parser._actions for s in a.option_strings)
        assert not [s for s, n in counts.items() if n > 1]


# modules documented by doc/source/cli_reference.rst (sphinx-argparse) instead of the API reference
CLI_ONLY_MODULES = {'fit_cli', 'fit_monitor_cli', 'plot_cli', 'run_cli'}


def test_every_module_is_in_the_api_reference():
    """A new module of the package must be listed in doc/source/api_reference.rst (review G-03)."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    package = os.path.join(root, 'src', 'mcstas_gisans')
    modules = {name[:-3] for name in os.listdir(package) if name.endswith('.py') and name != '__init__.py'}
    with open(os.path.join(root, 'doc', 'source', 'api_reference.rst')) as f:
        listed = {line.strip().split('.', 1)[1] for line in f if line.strip().startswith('mcstas_gisans.')}
    assert sorted(modules - listed - CLI_ONLY_MODULES) == []
    assert sorted(listed - modules) == []
