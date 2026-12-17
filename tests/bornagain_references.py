"""
Reference values of the tests that depend on the BornAgain version: a table keyed by the first BornAgain version
('MAJOR' or 'MAJOR.MINOR') whose results they are; the entry of the newest key not newer than the installed version
applies. A key is added only where a BornAgain version changes the results for a known reason (a BornAgain
correction; say so next to the table and in the CHANGELOG).
"""
from typing import Dict, Tuple, TypeVar

from mcstas_gisans.sample import bornagain_version

T = TypeVar('T')


def version_key(key: str) -> Tuple[int, int]:
    """'25.1' -> (25, 1), '24' -> (24, 0)."""
    parts = [int(p) for p in str(key).split('.')]
    return parts[0], parts[1] if len(parts) > 1 else 0


def for_installed_bornagain(table: Dict[str, T], version: Tuple[int, int] = None) -> T:
    """The entry of the newest key not newer than the installed BornAgain version (or `version`)."""
    version = bornagain_version() if version is None else version
    keys = [k for k in table if version_key(k) <= version]
    if not keys:
        raise KeyError(f"no reference for BornAgain {version[0]}.{version[1]} (references from {sorted(table)})")
    return table[max(keys, key=version_key)]
