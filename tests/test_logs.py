"""The output format of the package logging (logs.py, review F-08)."""
import logging

from mcstas_gisans.logs import setup_logging

log = logging.getLogger('mcstas_gisans.test')


def test_format_of_the_levels(capsys):
    setup_logging()
    log.info("Fit Eval #1/3: radius=51 --> poisson_deviance = 4.2")
    log.warning("the MC variance is large")
    log.warning("\nWARNING: already prefixed")
    log.warning("    WARNING: indented")
    log.debug("hidden without verbose")
    assert capsys.readouterr().out.splitlines() == [
        "Fit Eval #1/3: radius=51 --> poisson_deviance = 4.2", "WARNING: the MC variance is large", "",
        "WARNING: already prefixed", "    WARNING: indented"]
    setup_logging(verbose=True)
    log.debug("shown")
    assert capsys.readouterr().out == "DEBUG: shown\n"


def test_worker_lines_carry_the_label(capsys):
    setup_logging(label='node1:123')
    log.info("chunk done\nsecond line")
    assert capsys.readouterr().out.splitlines() == ["[node1:123] chunk done", "[node1:123] second line"]
