Standard installation
=====================

The recommended way to install `mcstas_gisans` is through Conda, using the provided `conda.yml` environment file.

Instead of Conda, `mcstas_gisans` can also be installed using `pip` as described in [# Alternative Installation with requirements.txt](#alternative-installation-with-requirementstxt).

> [!NOTE]
> **BornAgain Versioning & `conda.yml`**
> By default, **BornAgain 23.0** is written in the `conda.yml` file, the version `mcstas_gisans` is mainly developed and tested with. `mcstas_gisans` works with BornAgain 21 to 25, but the Python API of the sample models differs between BornAgain versions, so not every built-in sample model is available with every version (`src/mcstas_gisans/bornagain_samples/README.md`): all of them with BornAgain 22 and 23 (22.2 passes the test suite as well); `silica_100nm_air`, `silica_100nm_D2O`, `silica_air`, `hexagonal_spheres`, `lamellas_and_spheres` and `depthsensitivitysample` with BornAgain 21 (whose wheels need NumPy 1: replace `numpy>=1.0` by `numpy<2` in `conda.yml`); `silica_100nm_air` and the two liquid-surface models with BornAgain 24 (24.1). With BornAgain 24 these give the same results as with 23.0 with average materials (the default of `mcstas_gisans`, see `--use_avg_materials`), and `--specular specular_simulation` gives the same reflectivity; `--specular include_specular` puts a value differing by up to a few per cent into the specular bin, and without average materials (`--no_use_avg_materials`) particles inside a lower layer give a much lower intensity. BornAgain 25 (25.0.0) runs the same models as 24 with the same results above the sample horizon; it corrects the waves through the substrate (scattering below the horizon, and particles inside a lower layer without average materials). The requirement of the package is `bornagain>=21.0,<26` (`requirements.txt`, `pyproject.toml`). BornAgain 25.1 corrects the flat-panel geometry of its detector (BornAgain #1465): the directions at which the intensities are evaluated move by ~1e-6 rad (a small fraction of a direction bin), which changes the coarse reference tests by up to 0.6 % (the tests have references per version).
>
> **Warning (macOS Users):** PyPI provides pre-built BornAgain 23.0 wheels for Linux (x86_64, glibc >= 2.31; 24.1: glibc >= 2.35) and Windows (x86_64); for macOS only BornAgain 21.x is available there (with the limitations above). On macOS, BornAgain therefore has to be built from source into a local wheel, as described in [# Installing BornAgain on macOS (Build Guide)](#installing-bornagain-on-macos-build-guide), and the `- bornagain==23.0` line in `conda.yml` replaced with the path of that wheel (with `pip`, install the wheel before `requirements.txt`).

To create the environment using Conda, run:
```bash
conda env create -f conda.yml
```

Then activate the environment:
```bash
conda activate mcstas_gisans
```

---

# Alternative Installation with requirements.txt

Alternatively, `mcstas_gisans` can be installed with `pip`—preferably in a virtual environment created and activated by the commands:
```bash
python -m venv myenv
source myenv/bin/activate
```

The required Python packages can be installed using the `requirements.txt` file (on macOS, first install a locally built BornAgain wheel with `pip install <path to the .whl file>`, see [# Installing BornAgain on macOS (Build Guide)](#installing-bornagain-on-macos-build-guide)):
```bash
pip install -r requirements.txt
```

Without a locally built wheel, `pip` installs BornAgain 21.2 on macOS (the only version on PyPI there), which needs NumPy 1: install with `pip install "numpy<2" -r requirements.txt` in that case.

`mcstas_gisans` can then be installed with:
```bash
pip install .
```
or in editable mode for developers:
```bash
pip install -e .
```

---

# Installing BornAgain on macOS (Build Guide)

PyPI has no macOS wheels of BornAgain 23.0 or newer, so on macOS the default BornAgain 23.0 has to be built from source. The official BornAgain instructions for building from source on Unix systems (https://bornagainproject.org, "Build and install") describe the dependencies. The steps are below; on Apple silicon they are scripted.

## Apple silicon: the scripted build (`tools/bornagain_macos`)

The scripts in `tools/bornagain_macos` do steps 1-3 below on Apple silicon (arm64) Macs. They were used for the wheels of
BornAgain 23.0, 24.1 and 25.0.0 for Python 3.11 and 3.12 (25.1.0 for Python 3.12) (an M4 Pro Mac, November-December 2026; the wheels need macOS 14 or newer).

1. Create the build environment (conda-forge compilers, CMake, Ninja, GSL, FFTW, Boost, libtiff, delocate). Its
   Python is the Python of the wheel; for Python 3.12 change `python=3.11` and the name (e.g. `ba_builder_py312`):
   ```bash
   conda env create -f tools/bornagain_macos/builder_env.yml          # environment ba_builder
   ```
2. Build libcerf, libheinz, libformfactor and BornAgain in a folder outside the repository (the sources are cloned
   into `repositories/` there; a few minutes on an M4 Pro):
   ```bash
   mkdir -p ~/bornagain_build
   BA_BUILD_DIR=~/bornagain_build bash tools/bornagain_macos/build_arm64.sh ba23      # or ba24, ba25, ba251
   # Python 3.12: BUILD_ENV_NAME=ba_builder_py312 BA_BUILD_DIR=~/bornagain_build bash tools/bornagain_macos/build_arm64.sh ba23
   ```
   The wheel is written to `~/bornagain_build/wheels/plain/`; it still loads its libraries from the build folders.
3. Make it self-contained, with the Python of the same build environment:
   ```bash
   $(conda info --base)/envs/ba_builder/bin/python tools/bornagain_macos/fix_wheel_arm64.py \
       ~/bornagain_build/wheels/plain/bornagain-23.0-cp311-cp311-macosx_14_0_arm64.whl ~/bornagain_build/wheels/
   ```
   It redirects the references between BornAgain's own modules, bundles the external libraries with delocate (not
   libpython, libomp and libc++, which come from the environment the wheel is installed into), removes the absolute
   library search paths and re-signs the changed libraries (the details are in step 3 below). It stops without
   writing a wheel if absolute references remain.
4. Use the wheel in `conda.yml` (step 4 below) and check it: `python -c "import bornagain"`, and the tests of
   mcstas_gisans.

## The steps

1. **Build and install the two BornAgain libraries, then BornAgain** (each with CMake and Ninja, installing into one prefix directory and passing it to the next build with `-DCMAKE_PREFIX_PATH=<prefix>`). The library versions must match the BornAgain version:

   | BornAgain | libheinz | libformfactor |
   |---|---|---|
   | 23.0 | v2.0.1 | v0.3.2 |
   | 24.1 | v4.1.0 | v0.4.0 |
   | 25.0.0 | v4.1.0 | v0.5.1 |
   | 25.1.0 | v4.1.0 | v0.5.1 |

   Configure BornAgain with the Python interpreter of the target environment (`-DPython3_EXECUTABLE=<python 3.11>`), then build the wheel with `ninja ba_wheel`.

   The other dependencies (C++ compiler, CMake, Ninja, GSL, FFTW, Boost, libtiff, libcerf) can come from one dedicated Conda environment (conda-forge). **Apple silicon:** conda-forge has no `cerf` (libcerf) package for osx-arm64 (checked November 2026; it exists for Linux and Intel macOS). Build libcerf from source into the same prefix before the two libraries: https://jugit.fz-juelich.de/mlz/libcerf, tag `v3.2` (the version used with 23.0 and 24.1), configured with `-DCERF_CPP=ON` (BornAgain links the C++ library `cerfcpp`), `-DLIB_MAN=OFF -DLIB_RUN=OFF`.

2. **Locate the generated `.whl` file** (in `<build_directory>/py/wheel/`):
   ```bash
   find <build_directory> -name "*.whl"
   ```

3. **Make the wheel self-contained.** On macOS the wheel made by `ba_wheel` does not include the external libraries (libformfactor, GSL, FFTW, libcerf, ...) and, for 24.1, not even all of BornAgain's own libraries: it loads them from the build and prefix directories by absolute path. If these directories are moved or deleted later, `import bornagain` fails (e.g. `libformfactor.*.dylib` not found). Either keep the build directory, the prefix directory and the dependency environment where they are, or bundle the libraries into the wheel with [delocate](https://github.com/matthew-brett/delocate):
   ```bash
   delocate-wheel --exclude libpython3.11.dylib --exclude libomp.dylib --exclude libc++.1 -w <output_dir> <wheel>
   ```
   Do not bundle `libomp`: a second copy next to the one of the Conda environment (used by SciPy) aborts with `OMP: Error #15`. For 24.1, and on Apple silicon also for 23.0, the references between BornAgain's own modules (`@rpath/_libBornAgain*.<version>.so`, while the wheel holds them as `_libBornAgain*.so`) have to be redirected to the copies inside the wheel (`install_name_tool -id @rpath/_libBornAgainX.so` and `-change ... @loader_path/_libBornAgainX.so`) before running delocate, otherwise delocate bundles every module a second time and both copies are loaded. Further points seen on Apple silicon (November 2026):
   - The `WHEEL` metadata written by `ba_wheel` says `Tag: py3-none-any` (purelib) although the file name carries the `cp311-...-macosx_..._arm64` tag; set `Root-Is-Purelib: false` and the platform tag before repacking (`wheel unpack` / `wheel pack`).
   - The `lib/extra` copies of GSL, FFTW, libtiff and libcerf in the wheel find their own dependencies only through `@rpath`: run delocate with `DYLD_LIBRARY_PATH` set to the `lib` folder of the build environment, from inside Python (macOS removes `DYLD_*` variables when they pass through `/bin/bash` or `/usr/bin/env`).
   - After delocate, remove the absolute `LC_RPATH` entries that still point to the build, prefix or build-environment folders (`install_name_tool -delete_rpath`), so that `libc++`/`libomp`/`libpython` are taken from the environment the wheel is installed into, and re-sign every changed library (`codesign -f -s - <library>`): Apple silicon refuses to load a library whose signature was invalidated by `install_name_tool`.
   - Check the installed wheel: `python -c "import bornagain"` in the target environment, and that no loaded library comes from the build folders (e.g. with `DYLD_PRINT_LIBRARIES=1`).

4. **Edit `conda.yml` to point to the local wheel:**
   In `conda.yml`, locate the `- pip:` block. Replace the default `- bornagain==23.0` line with the path to your local wheel file (keep the wheel outside the repository), for example:
   ```yaml
     - pip:
       # - bornagain==23.0
       - /path/to/wheels/bornagain-23.0-cp311-cp311-macosx_11_0_x86_64.whl   # Intel Mac
       # - /path/to/wheels/bornagain-23.0-cp311-cp311-macosx_14_0_arm64.whl  # Apple silicon
   ```

5. **Create and activate the environment:**
   ```bash
   conda env create -f conda.yml
   conda activate mcstas_gisans
   ```