"""Locate project files on any machine.

The project root is $FLOW_PROJECT_ROOT if set, otherwise the nearest
directory at or above the working directory that contains a '.flowproj' file.
The pulling script does not import this module: it uses --root, else
$FLOW_PROJECT_ROOT, else its own folder.
"""
import os
from functools import lru_cache
from pathlib import Path

SUBDIR = {"start": "structures_start", "min": "structures_minimised"}


@lru_cache(maxsize=1)
def project_root() -> Path:
    """Absolute path to the top of the project."""
    env = os.environ.get("FLOW_PROJECT_ROOT")
    if env:
        root = Path(env).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"FLOW_PROJECT_ROOT={env!r} is not a directory")
        return root

    here = Path.cwd().resolve()
    for d in (here, *here.parents):
        if (d / ".flowproj").exists():
            return d
    raise FileNotFoundError(f"No '.flowproj' file at or above {here}; create one "
                            f"in the project root or set FLOW_PROJECT_ROOT")


def runs_dir() -> Path:
    """Pulling runs, one sub-directory each (pilots in runs/pilots)."""
    return project_root() / "runs"


def structure(name: str, kind: str) -> Path:
    """Structure file of one system.

    kind is 'start' (PDBFixer output) or 'min' (the minimised reference, §2.4).
    """
    if kind not in SUBDIR:
        raise ValueError(f"kind must be one of {sorted(SUBDIR)}, not {kind!r}")
    path = project_root() / SUBDIR[kind] / f"{name}_{kind}.pdb"
    if not path.exists():
        raise FileNotFoundError(f"No such structure: {path}")
    return path