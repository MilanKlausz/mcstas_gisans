
"""
This module defines the Sample class, which encapsulates sample related
parameters and methods (e.g., parsing the --sample_argument input string)
"""

import logging
import ast
import os
import re
import sys
from pathlib import Path
from importlib import import_module, util
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


BUILTIN_SAMPLE_DIR = 'bornagain_samples'
# Built-in models live in version folders bornagain_samples/ba<N>/ (N: the first BornAgain major version of the API
# the files are written for), see bornagain_samples/README.md. A file that declares the major versions it is tested
# with, BORNAGAIN_VERSIONS = (first, last), is only used with a BornAgain version in that range (no silent fallback
# to an implementation that was not tested with the running version); a file without it is used with any version.
# Files directly in a models folder are not version-checked.
# A model directory of the user (--model_dir, default: the environment variable MCSTAS_GISANS_MODEL_DIR; e.g. private
# models kept in their own repository) is searched after the built-in models, with the same layout (version folders
# ba<N>/ and files directly in it). A name found in both is an error.
MODEL_DIR_ENV = 'MCSTAS_GISANS_MODEL_DIR'
_UNTESTED_WARNED = set()  # (model, folder) already warned about in this process
VERSION_DIR = re.compile(r'^ba(\d+)$')


def bornagain_version() -> Tuple[int, int]:
    """(major, minor) version of the installed BornAgain (e.g. (25, 1) for 25.1.0, (23, 0) for 23.0)."""
    import bornagain
    version = getattr(bornagain, 'version_str', None)
    if version is None:
        from importlib.metadata import version as package_version
        version = package_version('bornagain')
    parts = str(version).split('.')
    return int(parts[0]), int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0


def bornagain_major_version() -> int:
    """Major version of the installed BornAgain."""
    return bornagain_version()[0]


def declared_bornagain_versions(path: str) -> Optional[Tuple[int, int]]:
    """BORNAGAIN_VERSIONS = (first, last) of a model file, read without importing it (None if not declared)."""
    tree = ast.parse(Path(path).read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'BORNAGAIN_VERSIONS' for t in node.targets):
            first, last = ast.literal_eval(node.value)
            return int(first), int(last)
    return None


def builtin_implementations(models_dir: Optional[str] = None) -> Dict[str, List[Tuple[Optional[Tuple[int, int]], str]]]:
    """All version-folder implementations: {model name: [((first, last) or None if not declared, folder), ...]}
    sorted by folder."""
    models_dir = models_dir or Sample.get_models_dir()
    result: Dict[str, List[Tuple[Tuple[int, int], str]]] = {}
    for folder in sorted(os.listdir(models_dir)) if os.path.isdir(models_dir) else []:
        if not VERSION_DIR.match(folder) or not os.path.isdir(os.path.join(models_dir, folder)):
            continue
        for f in os.listdir(os.path.join(models_dir, folder)):
            if not f.endswith('.py') or f == '__init__.py':
                continue
            path = os.path.join(models_dir, folder, f)
            result.setdefault(Path(f).stem, []).append((declared_bornagain_versions(path), folder))
    for implementations in result.values():
        implementations.sort(key=lambda impl: int(VERSION_DIR.match(impl[1]).group(1)))
    return result


def unversioned_models(models_dir: str) -> List[str]:
    """Model files directly in models_dir (not version-checked)."""
    if not models_dir or not os.path.isdir(models_dir):
        return []
    return sorted(Path(f).stem for f in os.listdir(models_dir) if f.endswith('.py') and f != '__init__.py')


def resolve_model_dir(model_dir: Optional[str] = None) -> Optional[str]:
    """The user's model directory: model_dir, else the environment variable MCSTAS_GISANS_MODEL_DIR, else None."""
    model_dir = model_dir or os.environ.get(MODEL_DIR_ENV) or None
    if model_dir is None:
        return None
    model_dir = os.path.abspath(os.path.expanduser(model_dir))
    if not os.path.isdir(model_dir):
        raise ValueError(f"The model directory {model_dir} (--model_dir or {MODEL_DIR_ENV}) does not exist.")
    return model_dir


def model_dir_from_argv(argv: Optional[List[str]] = None) -> Optional[str]:
    """--model_dir of a command line (before it is parsed, for the list of models in the --help text), else the
    environment variable; None if neither is given or the directory does not exist."""
    argv = sys.argv[1:] if argv is None else argv
    value = None
    for i, arg in enumerate(argv):
        if arg == '--model_dir' and i + 1 < len(argv):
            value = argv[i + 1]
        elif arg.startswith('--model_dir='):
            value = arg.split('=', 1)[1]
    try:
        return resolve_model_dir(value)
    except ValueError:
        return None


def describe_models(models_dir: str) -> List[str]:
    """'name (BornAgain 22-23, 24)' for every version-folder model of models_dir, and its unversioned model files."""
    described = [f"{name} (BornAgain {', '.join(_span(versions) for versions, _ in impls)})"
                 for name, impls in sorted(builtin_implementations(models_dir).items())]
    return described + unversioned_models(models_dir)


def _span(versions):
    if versions is None:
        return 'any version'
    first, last = versions
    return f"{first}" if first == last else f"{first}-{last}"


def select_implementation(name: str, implementations: List[Tuple[Tuple[int, int], str]], major: int,
                          allow_untested: bool = False) -> Tuple[str, bool]:
    """
    The version folder of the implementation of a built-in model for BornAgain `major`: (folder, tested). An
    implementation declaring a range that contains `major` is preferred; an implementation without a declared range
    is assumed to work with any version (the newest folder not newer than `major`). Without either, an error; with
    allow_untested, the newest implementation for an older version (or the oldest one) with tested=False.
    """
    for versions, folder in implementations:
        if versions is not None and versions[0] <= major <= versions[1]:
            return folder, True
    undeclared = [folder for versions, folder in implementations if versions is None]
    if undeclared:
        older = [f for f in undeclared if int(VERSION_DIR.match(f).group(1)) <= major]
        return (older[-1] if older else undeclared[0]), True
    available = ', '.join(f"{folder}/ (BornAgain {_span(versions)})" for versions, folder in implementations)
    if not allow_untested:
        raise ValueError(
            f"The built-in sample model '{name}' has no implementation tested with BornAgain {major} "
            f"(available: {available}). Use another BornAgain version, write the model for BornAgain {major}, or run "
            f"an implementation for another version anyway with --allow_untested_bornagain_version.")
    older = [impl for impl in implementations if impl[0][0] <= major]
    _, folder = older[-1] if older else implementations[0]
    return folder, False


class Sample:
    """
    Sample geometry and BornAgain sample model.

    Parameters
    ----------
    size_y, size_x : float
        Sample size [m] along the BornAgain y (in-plane, perpendicular to the beam) and x (along the
        beam) axes.
    sim_module_name : str
        Name of a built-in model in ``bornagain_samples`` or path to a Python file defining
        ``get_sample(**kwargs)``.
    sample_arguments : str or None
        ``'name=value;name=value'`` keyword arguments passed to ``get_sample``.
    allow_untested_bornagain_version : bool
        Use an implementation of a built-in model that is not tested with the installed BornAgain version
        (the newest one for an older version) instead of stopping with an error.
    model_dir : str or None
        The user's model directory (--model_dir; None: the environment variable MCSTAS_GISANS_MODEL_DIR, if set),
        searched after the built-in models, with the same layout.
    """
    def __init__(self, size_y, size_x, sim_module_name, sample_arguments, allow_untested_bornagain_version=False,
                 model_dir=None):
        self.sim_module_name = sim_module_name
        self.allow_untested_bornagain_version = allow_untested_bornagain_version
        self.model_dir = resolve_model_dir(model_dir)
        self.get_module = self._resolve_sample_source()

        self.size_y = size_y
        self.size_x = size_x
        self.kwargs = self.parse_sample_arguments(sample_arguments) if sample_arguments else {}
        self.validate_kwargs()

    def validate_kwargs(self):
        """Validate sample keyword arguments against get_sample() function signature.
        Ignores unsupported parameters and prints a warning for the user."""
        if not self.kwargs:
            return

        # errors in the model file surface here, in the main process, rather than later in a worker
        module = self.get_module()
        if not hasattr(module, 'get_sample'):
            raise ValueError(f"The sample model '{self.sim_module_name}' does not define a get_sample() function.")

        import inspect
        sig = inspect.signature(module.get_sample)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

        if not has_var_kw:
            valid_kwargs = {}
            ignored_params = []
            for k, v in self.kwargs.items():
                if k in sig.parameters:
                    valid_kwargs[k] = v
                else:
                    ignored_params.append(k)

            if ignored_params:
                ignored_str = ", ".join(f"'{p}'" for p in ignored_params)
                accepted = ", ".join(sig.parameters)
                logger.warning(f"WARNING: The following sample argument(s) are IGNORED because sample model '{self.sim_module_name}' does not accept them in get_sample(): {ignored_str} (accepted: {accepted})")

            self.kwargs = valid_kwargs

    @staticmethod
    def get_models_dir():
        """Return the path to the sample models inside the installed package."""
        script_dir = os.path.dirname(os.path.abspath(__file__))
        return os.path.join(script_dir, BUILTIN_SAMPLE_DIR)

    @staticmethod
    def list_builtin_samples(major: Optional[int] = None):
        """Built-in sample models (without .py) with an implementation tested with BornAgain `major` (default:
        the installed version), and the model files directly in bornagain_samples/."""
        major = bornagain_major_version() if major is None else major
        tested = [name for name, impls in builtin_implementations().items()
                  if any(versions is None or versions[0] <= major <= versions[1] for versions, _ in impls)]
        return sorted(set(tested) | set(unversioned_models(Sample.get_models_dir())))

    @staticmethod
    def describe_builtin_samples():
        """'name (BornAgain 22-23, 24)' for every built-in version-folder model, and the unversioned model files."""
        return describe_models(Sample.get_models_dir())

    def parse_sample_arguments(self, sample_arguments):
        """Parse the sample_arguments string into keyword arguments."""
        kwargs = {}
        pairs = [p for p in sample_arguments.split(';') if p.strip()]
        for pair in pairs:
            if '=' in pair:
                key, value = pair.split('=', 1)
                kwargs[key.strip()] = self.convert_numbers(value.strip())
            else:
                logger.warning(f"WARNING: Invalid sample argument format '{pair}'. Expected 'key=value'.")
        return kwargs

    def convert_numbers(self, value):
        """Convert strings to int, float, bool (true/false) or None (none); otherwise keep the string."""
        lowered = value.lower()
        if lowered in ('true', 'false'):
            return lowered == 'true'
        if lowered == 'none':
            return None
        try:
            return int(value)
        except ValueError:
            try:
                return float(value)
            except ValueError:
                return value

    def sample_missed(self, x, y, z, vz):
        """Decide whether a (preconditioned) particle misses the sample: particles hitting the
        sample have been propagated onto the surface (z = 0) by propagate_to_sample_surface;
        a particle is missed if it is not on the surface, outside the sample area, or not
        approaching the surface (vz >= 0).
        In BornAgain coordinates: x is forward (longitudinal), y is left (horizontal), z is up (vertical).
        Works for single particles and element-wise for arrays of particles."""
        return (
            (abs(z) > 1e-9) |               # Not on the sample surface (missed particles are not propagated)
            (abs(x) > 0.5 * self.size_x) |  # Outside longitudinal bounds
            (abs(y) > 0.5 * self.size_y) |  # Outside horizontal bounds
            (vz >= 0)                       # Moving away from or parallel to surface
        )

    def _resolve_sample_source(self):
        """
        Determine if the sample is local or built-in, and return the suitable
        sample model loader function.
        """
        name = self.sim_module_name
        path = Path(name)
        if not path.suffix:
            path = path.with_suffix('.py')

        # Attempt to resolve a local file (absolute or relative)
        if not path.is_absolute():
            path = Path.cwd() / path

        if path.exists():
            self._local_path = path
            return self._get_local_sample_module

        builtin_dir = self.get_models_dir()
        in_builtin = name in builtin_implementations(builtin_dir) or name in unversioned_models(builtin_dir)
        in_user = self.model_dir is not None and (name in builtin_implementations(self.model_dir)
                                                  or name in unversioned_models(self.model_dir))
        if in_builtin and in_user:
            raise ValueError(f"The sample model '{name}' is both a built-in model and a model in {self.model_dir} "
                             f"(--model_dir): rename the one in the model directory.")
        if not (in_builtin or in_user):
            where = f" or in the model directory {self.model_dir}" if self.model_dir else ""
            raise ValueError(f"Sample model '{name}' not found as a local file, a built-in model{where}.\n"
                             f"To see the models, run with '--help' (with --model_dir DIR for the models in DIR).")
        models_dir = builtin_dir if in_builtin else self.model_dir

        # A model in a version folder: the implementation tested with the installed BornAgain version
        implementations = builtin_implementations(models_dir).get(name)
        if implementations:
            major = bornagain_major_version()
            folder, tested = select_implementation(name, implementations, major, self.allow_untested_bornagain_version)
            if not tested and (name, folder) not in _UNTESTED_WARNED:
                _UNTESTED_WARNED.add((name, folder))
                logger.warning(f"WARNING: the sample model '{name}' is not tested with BornAgain {major}; using its "
                               f"implementation in {os.path.join(models_dir, folder)}/ "
                               f"(--allow_untested_bornagain_version). Its results may be wrong.")
            relative = (folder, name)
        else:  # a model file directly in the models folder (not version-checked)
            relative = (name,)
        if in_builtin:
            self._builtin_module = '.' + '.'.join((BUILTIN_SAMPLE_DIR,) + relative)
            return self._get_builtin_sample_module
        self._local_path = Path(os.path.join(self.model_dir, *relative) + '.py')
        return self._get_local_sample_module

    def _get_local_sample_module(self):
        """Load the user-defined sample model from a local file."""
        spec = util.spec_from_file_location("user_sample_model", self._local_path)
        module = util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def _get_builtin_sample_module(self):
        """Import a built-in sample model from the package."""
        return import_module(self._builtin_module, package=__package__)
