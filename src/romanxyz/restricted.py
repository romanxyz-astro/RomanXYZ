"""Guard for restricted (non-public) calibration assets.

Some inputs may not leave the machine they live on -- for example a trace or
optical model calibrated on Roman commissioning data, or foundation-model
weights.  Such assets are kept under one *restricted root* directory, set by
``restricted_root`` in the configuration or the ``ROMANXYZ_RESTRICTED_ROOT``
environment variable; RomanXYZ never ships, downloads or copies them.

Anything computed from a restricted asset is itself restricted (the wavelength
tables and trace Jacobians in the products describe the trace model).  So when
a configuration uses a restricted asset, :func:`enforce` requires the output
root to lie under the restricted root too, and products are stamped
``RESTRICT = T``.  The repository's ``.gitignore`` and
``scripts/check_restricted.py`` (a pre-commit check) keep such files out of git.
"""

from __future__ import annotations

import os
import stat
import warnings
from pathlib import Path

ENV_VAR = "ROMANXYZ_RESTRICTED_ROOT"


class RestrictedDataError(RuntimeError):
    """A restricted asset would be used to write products outside the restricted root."""


def restricted_root(config: dict | None = None) -> Path | None:
    """The restricted root directory, or ``None`` when none is configured."""

    value = (config or {}).get("restricted_root") or os.environ.get(ENV_VAR)
    return Path(value).expanduser().resolve() if value else None


def is_under(path, root: Path | None) -> bool:
    if root is None or path is None:
        return False
    try:
        Path(str(path)).expanduser().resolve().relative_to(root)
        return True
    except (ValueError, OSError):
        return False


def restricted_inputs(config: dict, root: Path | None = None) -> list[str]:
    """Every path-like string in ``config`` that points into the restricted root (``key.path: value``)."""

    root = root if root is not None else restricted_root(config)
    found: list[str] = []

    def walk(node, prefix):
        if isinstance(node, dict):
            for k, v in node.items():
                if k in ("restricted_root", "output_root"):
                    continue
                walk(v, f"{prefix}.{k}" if prefix else str(k))
        elif isinstance(node, (list, tuple)):
            for i, v in enumerate(node):
                walk(v, f"{prefix}[{i}]")
        elif isinstance(node, (str, Path)) and ("/" in str(node) or os.sep in str(node)) and is_under(node, root):
            found.append(f"{prefix}: {node}")

    walk(config, "")
    return found


def enforce(config: dict) -> bool:
    """Check a configuration; returns True when the run uses restricted assets.

    Raises :class:`RestrictedDataError` if restricted assets are used and the
    output root is not under the restricted root.  Marks the configuration
    (``config["_restricted"]``) so writers can stamp their products.
    """

    root = restricted_root(config)
    if root is None:
        config["_restricted"] = False
        return False
    inputs = restricted_inputs(config, root)
    if not inputs:
        config["_restricted"] = False
        return False
    output_root = config.get("output_root")
    if not is_under(output_root, root):
        raise RestrictedDataError(
            f"restricted assets are used ({'; '.join(inputs)}), so outputs must be written under {root}, "
            f"not {output_root}")
    if root.exists() and (root.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO)):
        warnings.warn(f"{root} is readable by group/others; restricted data should be mode 700", stacklevel=2)
    config["_restricted"] = True
    return True


def stamp_header(header, config: dict | None) -> None:
    """Mark a FITS header as derived from restricted assets (no-op otherwise)."""

    if config and config.get("_restricted"):
        header["RESTRICT"] = (True, "restricted calibration: do not share")
