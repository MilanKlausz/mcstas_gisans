# BornAgain wheels for Apple silicon

PyPI has no macOS wheels of BornAgain 23.0 or newer. These scripts build one from source on an Apple silicon (arm64)
Mac and make it self-contained:

- `builder_env.yml`: the conda-forge build environment (its Python is the Python of the wheel).
- `build_arm64.sh ba23|ba24|ba25|ba251`: clones and builds libcerf, libheinz, libformfactor and BornAgain in `BA_BUILD_DIR`.
- `fix_wheel_arm64.py <plain wheel> <output folder>`: bundles the external libraries and removes the references to
  the build folders.

The walkthrough is in [INSTALL.md](../../INSTALL.md) ("Apple silicon: the scripted build").
