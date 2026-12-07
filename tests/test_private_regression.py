"""
Regression tests on unpublished data (review D-09): the losses of seeded mg_fit evaluations of the liquid-surface
models against measurements that cannot be published yet. The cases (command line + pinned values) and the data are
kept outside this repository, in a directory given by the environment variable MCSTAS_GISANS_PRIVATE_TESTS that holds
regression_cases.json:

    {"cases": [{"name": ..., "argv": [mg_fit arguments, with {repo} = this checkout, {private} = that directory,
                glob patterns expanded], "expected": {"poisson_deviance": ..., ...}, "rel": 1e-3}]}

Every case runs one mg_fit evaluation (e.g. --scan radius 72.81) and compares the columns of scan_summary.csv /
fit_summary.csv with "expected". Without the directory the test is reported as SKIPPED with the reason (pytest -rs),
never as passed. With the variable set they run with the other tests (minutes per case); only them: pytest -m private.
"""
import csv
import glob
import json
import os
import subprocess
from pathlib import Path

import pytest

ENV = 'MCSTAS_GISANS_PRIVATE_TESTS'
REPO = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.private


def _load_cases():
    directory = os.environ.get(ENV)
    if not directory:
        return None, f"private regression data not available: set {ENV} to the directory with regression_cases.json"
    path = Path(directory).expanduser() / 'regression_cases.json'
    if not path.is_file():
        return None, f"private regression data not available: {path} does not exist ({ENV})"
    return json.loads(path.read_text())['cases'], str(path.parent)


CASES, SOURCE = _load_cases()


def _expand(argv, private_dir):
    out = []
    for arg in argv:
        arg = arg.replace('{repo}', str(REPO)).replace('{private}', private_dir)
        matches = sorted(glob.glob(arg)) if any(c in arg for c in '*?[') else []
        out.extend(matches or [arg])
    return out


@pytest.mark.parametrize('case', CASES or [None], ids=[c['name'] for c in CASES] if CASES else ['no_private_data'])
def test_private_regression(case, tmp_path):
    if case is None:
        pytest.skip(SOURCE)
    argv = _expand(case['argv'], SOURCE)
    res = subprocess.run(['mg_fit'] + argv + ['--output_dir', str(tmp_path / 'out')], capture_output=True, text=True,
                         cwd=REPO)
    assert res.returncode == 0, res.stderr[-3000:] + res.stdout[-3000:]
    summary = next(p for p in (tmp_path / 'out' / 'scan_summary.csv', tmp_path / 'out' / 'fit_summary.csv') if p.exists())
    with open(summary) as f:
        row = next(csv.DictReader(f))
    got = {key: float(row[key]) for key in case['expected']}
    print(case['name'], got)
    assert got == pytest.approx(case['expected'], rel=case.get('rel', 1e-3)), case.get('description', '')
