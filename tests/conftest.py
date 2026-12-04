"""Test configuration: the package logs to the standard output as the command line tools do (mcstas_gisans.logs), so
that the tests see the messages (capsys) also when they call the functions directly."""
import pytest

from mcstas_gisans.logs import setup_logging


@pytest.fixture(autouse=True)
def package_logging():
    setup_logging()
    yield
