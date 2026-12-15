"""Make a BornAgain wheel built by build_arm64.sh self-contained (Apple silicon, tested 2026-11/12).

Usage: <build env>/bin/python fix_wheel_arm64.py <BA_BUILD_DIR>/wheels/plain/<wheel> <BA_BUILD_DIR>/wheels/
       Run it with the Python of the build environment of the wheel (e.g. <conda base>/envs/ba_builder/bin/python):
       the libraries of that environment are the ones bundled.

1. References between BornAgain's own modules (absolute paths to <build>/lib/_libBornAgainX.<ver>.so) are redirected
   (also the @rpath/_libBornAgainX.<ver>.so form) to the module copies inside the wheel (@loader_path/_libBornAgainX.so); otherwise delocate copies the modules a
   second time and both copies are loaded (see INSTALL.md).
2. delocate bundles the external libraries (gsl, fftw, cerf, formfactor, tiff, openblas, ...), except libpython,
   libomp and libc++, which come from the conda environment the wheel is installed into (loaded through the Python
   executable's rpath; a second libomp aborts with OMP Error #15).
3. Absolute LC_RPATH entries (build folders, the ba24_builder env) are removed, so nothing is loaded from there.
4. Every modified binary is ad-hoc re-signed (required on arm64 after install_name_tool).
"""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

BUILDER_LIB = Path(sys.prefix) / 'lib'   # the build environment = the environment of the Python running this script
BUILDER_BIN = Path(sys.prefix) / 'bin'


def run(*cmd):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"{cmd}: {r.stdout}{r.stderr}")
    return r.stdout


def binaries(root):
    return [p for p in Path(root).rglob('*') if p.is_file() and p.suffix in ('.so', '.dylib')]


def deps(path):
    return [line.split()[0] for line in run('otool', '-L', path).splitlines()[1:]]


def rpaths(path):
    out = run('otool', '-l', path).splitlines()
    return [out[i + 2].split()[1] for i, line in enumerate(out) if 'LC_RPATH' in line]


def unpack(wheel, dest):
    run(BUILDER_BIN / 'wheel', 'unpack', '-d', dest, wheel)
    return next(Path(dest).iterdir())


def set_platform_tag(unpacked, wheel_name):
    # ba_wheel writes 'py3-none-any' / purelib into WHEEL although the file name has the cp311 macOS arm64 tag
    tag = '-'.join(Path(wheel_name).stem.split('-')[2:])
    meta = next(Path(unpacked).glob('*.dist-info')) / 'WHEEL'
    lines = [l for l in meta.read_text().splitlines() if l.strip() and not l.startswith(('Tag:', 'Root-Is-Purelib:'))]
    meta.write_text('\n'.join(lines + ['Root-Is-Purelib: false', f'Tag: {tag}']) + '\n')


def pack(unpacked, dest):
    Path(dest).mkdir(parents=True, exist_ok=True)
    out = run(BUILDER_BIN / 'wheel', 'pack', '-d', dest, unpacked)
    return Path(re.search(r'Repacking wheel as (\S+?)\.\.\.', out).group(1))


def redirect_own_modules(root):
    pattern = re.compile(r'^(?:/.*/|@rpath/)_libBornAgain(\w+)(?:\.\d+){2,3}\.so$')  # 23.0 / 25.0.0
    for f in binaries(root):
        changed = False
        if f.name.startswith('_libBornAgain'):
            run('install_name_tool', '-id', f'@rpath/{f.name}', f)
            changed = True
        for d in deps(f)[1:] if f.name.startswith('_libBornAgain') else deps(f):
            m = pattern.match(d)
            if m:
                target = f'@loader_path/_libBornAgain{m.group(1)}.so'
                if f.parent.name == 'extra':
                    target = f'@loader_path/../_libBornAgain{m.group(1)}.so'
                run('install_name_tool', '-change', d, target, f)
                changed = True
        if changed:
            run('codesign', '-f', '-s', '-', f)


def drop_absolute_rpaths(root):
    for f in binaries(root):
        absolute = [r for r in rpaths(f) if r.startswith('/')]
        for r in absolute:
            run('install_name_tool', '-delete_rpath', r, f)
        if absolute:
            run('codesign', '-f', '-s', '-', f)


def check(root):
    bad = []
    for f in binaries(root):
        for d in deps(f):
            if d.startswith('/') and not d.startswith(('/usr/lib', '/System', '/DLC')):
                bad.append(f'{f.relative_to(root)}: {d}')
        bad += [f'{f.relative_to(root)}: RPATH {r}' for r in rpaths(f) if r.startswith('/')]
    dup = [f.name for f in binaries(root) if f.parent.name == '.dylibs' and f.name.startswith('_libBornAgain')]
    return bad + [f'duplicate module copy .dylibs/{d}' for d in dup]


def main():
    wheel, outdir = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        root = unpack(wheel, tmp / 'a')
        set_platform_tag(root, wheel.name)
        redirect_own_modules(root)
        step1 = pack(root, tmp / 'b')
        # delocate resolves @rpath dependencies of the bundled lib/extra copies through DYLD_LIBRARY_PATH
        os.environ['DYLD_LIBRARY_PATH'] = os.environ['DYLD_FALLBACK_LIBRARY_PATH'] = str(BUILDER_LIB)
        from delocate.cmd.delocate_wheel import main as delocate_main
        (tmp / 'c').mkdir()
        sys.argv = ['delocate-wheel', '--exclude', f'libpython{sys.version_info[0]}.{sys.version_info[1]}.dylib', '--exclude', 'libomp.dylib',
                    '--exclude', 'libc++.1', '-w', str(tmp / 'c'), str(step1)]
        delocate_main()
        delocated = next((tmp / 'c').glob('*.whl'))
        root = unpack(delocated, tmp / 'd')
        drop_absolute_rpaths(root)
        problems = check(root)
        if problems:
            print('\n'.join(problems))
            sys.exit('wheel still has absolute references or duplicate modules, not written')
        final = pack(root, outdir)
        print('written', final)


if __name__ == '__main__':
    main()
