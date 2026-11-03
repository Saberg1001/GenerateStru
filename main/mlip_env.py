"""Interpreter selection for the optional MLIP backends.

A task uses one MLIP backend.  Most backends live in the project ``.venv``;
MACE needs its own environment because it pins ``e3nn==0.4.4`` while
MatterSim requires ``e3nn>=0.5.0``.  Orb now shares the main environment,
whose torch version is >=2.6.  The entry points call
``ensure_mlip_env`` before loading a model so the whole run happens in the
interpreter that can actually import the selected backend.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PYTHON = PROJECT_ROOT / ".venv" / "bin" / "python"
MACE_PYTHON = PROJECT_ROOT / ".venv-mace" / "bin" / "python"

MLIP_PYTHON = {
    "mattersim": DEFAULT_PYTHON,
    "chgnet": DEFAULT_PYTHON,
    "sevenn": DEFAULT_PYTHON,
    "grace": DEFAULT_PYTHON,
    "mace": MACE_PYTHON,
    "orb": DEFAULT_PYTHON,
}


def resolve_mlip_python(mlip, default=None):
    """Return the interpreter that should run ``mlip``.

    ``MLIP_PYTHON_<NAME>`` overrides the built-in mapping.  If the mapped
    interpreter does not exist, fall back to ``default`` (or the current
    interpreter) so the backend can raise a useful missing-package error.
    """
    fallback = str(default or sys.executable)
    if mlip in (None, "none"):
        return fallback

    override = os.environ.get(f"MLIP_PYTHON_{str(mlip).upper()}")
    if override:
        return override

    path = MLIP_PYTHON.get(str(mlip))
    if path is not None and path.is_file():
        return str(path)
    return fallback


def ensure_mlip_env(mlip) -> None:
    """Re-exec the current script under the interpreter for ``mlip``.

    A no-op when the current interpreter is already correct, or for
    ``mlip='none'`` / ``None``.
    """
    if mlip in (None, "none"):
        return

    target = resolve_mlip_python(mlip)
    # Do not use Path.resolve() here: virtualenv ``bin/python`` entries are
    # usually symlinks to the same base interpreter, so resolving would make
    # different environments compare equal.
    if Path(target).absolute() == Path(sys.executable).absolute():
        return

    print(f"[MLIP] switching to {mlip} environment: {target}", flush=True)
    os.execv(target, [target, *sys.argv])
