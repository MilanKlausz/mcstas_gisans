"""
The user's model directory (--model_dir, review F-06/H-03): models outside the package, with the layout of the
built-in models (version folders ba<N>/ and files directly in the directory), found by name, listed in --help, and
imported in the worker processes of a parallel run.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import scipp as sc

from mcstas_gisans.sample import MODEL_DIR_ENV, Sample, bornagain_major_version, builtin_implementations

BUILTIN = Path(Sample.get_models_dir())


def _builtin_file(name):
    """The file of the built-in model name for the installed BornAgain version."""
    major = bornagain_major_version()
    for versions, folder in builtin_implementations()[name]:
        if versions is None or versions[0] <= major <= versions[1]:
            return BUILTIN / folder / f"{name}.py", folder
    pytest.skip(f"no implementation of {name} for BornAgain {major}")


@pytest.fixture
def model_dir(tmp_path, monkeypatch):
    """A model directory with a version-folder model (my_silica) and an unversioned one (my_flat)."""
    monkeypatch.delenv(MODEL_DIR_ENV, raising=False)
    source, folder = _builtin_file('silica_100nm_air')
    directory = tmp_path / 'private_models'
    (directory / folder).mkdir(parents=True)
    shutil.copy(source, directory / folder / 'my_silica.py')
    shutil.copy(source, directory / 'my_flat.py')
    return directory


def test_models_of_the_directory_are_found_by_name(model_dir):
    for name in ('my_silica', 'my_flat'):
        sample = Sample(0.1, 0.1, name, 'radius=50', model_dir=str(model_dir))
        assert hasattr(sample.get_module(), 'get_sample')
    assert Path(Sample(0.1, 0.1, 'my_silica', None, model_dir=str(model_dir))._local_path).parent.name.startswith('ba')
    # the built-in models are still found
    Sample(0.1, 0.1, 'silica_100nm_air', None, model_dir=str(model_dir)).get_module()


def test_the_environment_variable_is_the_default(model_dir, monkeypatch):
    with pytest.raises(ValueError, match='not found'):
        Sample(0.1, 0.1, 'my_silica', None)
    monkeypatch.setenv(MODEL_DIR_ENV, str(model_dir))
    Sample(0.1, 0.1, 'my_silica', None).get_module()


def test_a_name_in_both_places_and_a_missing_directory_are_errors(model_dir, tmp_path):
    shutil.copy(model_dir / 'my_flat.py', model_dir / 'silica_100nm_air.py')
    with pytest.raises(ValueError, match='both a built-in model and a model in'):
        Sample(0.1, 0.1, 'silica_100nm_air', None, model_dir=str(model_dir))
    with pytest.raises(ValueError, match='does not exist'):
        Sample(0.1, 0.1, 'silica_100nm_air', None, model_dir=str(tmp_path / 'nowhere'))
    with pytest.raises(ValueError, match='or in the model directory'):
        Sample(0.1, 0.1, 'unknown_model', None, model_dir=str(model_dir))


def test_help_lists_the_models_of_the_directory(model_dir):
    for module in ('run', 'fit'):
        out = subprocess.run([sys.executable, '-m', f'mcstas_gisans.{module}', '--model_dir', str(model_dir), '-h'],
                             capture_output=True, text=True, check=True).stdout
        flat = ' '.join(out.split())
        assert 'my_silica (BornAgain' in flat and 'my_flat' in flat, module
    out = subprocess.run([sys.executable, '-m', 'mcstas_gisans.run', '-h'], capture_output=True, text=True,
                         check=True).stdout
    assert 'my_silica' not in out


def _run(tmp_path, name, extra):
    savename = str(tmp_path / name)
    cmd = ['mg_run', 'tests/data/d22_1e8/test_events.mcpl.gz', '--instrument', 'd22', '--intensity_factor', '0.2084',
           '--wavelength_selected', '6.0', '--sample_arguments', 'radius=51;interferenceRange=5;latticeParameter=114',
           '--sample_size_y', '0.10', '--sample_size_x', '0.10', '--alpha', '0.24', '--outgoing_directions', '10',
           '--allow_sample_miss', '--sample_orientation', '2', '--seed', '3', '--parallel_processes', '2',
           '--bornagain_number_of_threads', '1', '--savename', savename] + extra
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr + res.stdout
    return sc.io.load_hdf5(f"{savename}.h5")


def test_a_parallel_run_with_a_model_of_the_directory_equals_the_builtin_model(model_dir, tmp_path):
    """The model is imported from its file in every worker process; same file, same seed: the same image."""
    builtin = _run(tmp_path, 'builtin', ['--model', 'silica_100nm_air'])
    private = _run(tmp_path, 'private', ['--model', 'my_silica', '--model_dir', str(model_dir)])
    key = next(k for k, v in builtin.items() if isinstance(v, sc.DataArray))
    np.testing.assert_array_equal(builtin[key].values, private[key].values)
    assert builtin[key].values.sum() > 0
