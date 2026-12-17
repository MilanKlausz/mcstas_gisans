"""
Environment for the subprocesses of the tests (workers, mg_fit): they import the same mcstas_gisans as the test
process, the checkout's src/ or an installed copy (CI: pip install .), never a mix (the cluster coordinator refuses
workers of another code version).
"""
import os

import mcstas_gisans

PACKAGE_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(mcstas_gisans.__file__)))


def package_env(**extra):
    """os.environ with the folder of the imported mcstas_gisans first on PYTHONPATH, plus `extra`."""
    path = PACKAGE_PARENT + os.pathsep + os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else PACKAGE_PARENT
    return dict(os.environ, PYTHONPATH=path, **extra)
