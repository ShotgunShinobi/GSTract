"""Start Python child processes the same way on every platform."""

from __future__ import annotations

import os
import sys


def python_command(env: dict[str, str] | None = None) -> tuple[str, dict[str, str]]:
    """(executable, environment) for a child Python that keeps this virtual environment.

    On Windows a venv's python.exe only launches the real interpreter as a second process, so limits set on
    the child, or killing it, would hit the launcher. Start the real interpreter and name the venv instead,
    as multiprocessing does.
    """
    env = dict(os.environ if env is None else env)
    base = getattr(sys, "_base_executable", None)
    if sys.platform == "win32" and base and base != sys.executable:
        env["__PYVENV_LAUNCHER__"] = sys.executable
        return base, env
    return sys.executable, env
