"""Small status-table helpers (ported from SAPPHIRES)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from astropy.table import Table

STATUS_COLUMNS = ["step", "input_file", "output_file", "status", "notes"]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def status_row(step, input_file="", output_file="", status="completed", notes="") -> dict:
    return {
        "step": str(step),
        "input_file": str(input_file),
        "output_file": str(output_file),
        "status": str(status),
        "notes": str(notes),
    }


def write_status(rows: list[dict], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        table = Table(rows=rows, names=STATUS_COLUMNS)
    else:
        table = Table(names=STATUS_COLUMNS, dtype=[str] * len(STATUS_COLUMNS))
    table.meta["written"] = utc_now()
    table.write(path, format="ascii.ecsv", overwrite=True)
    return path


def read_status(path: str | Path) -> Table:
    path = Path(path)
    if not path.exists():
        return Table(names=STATUS_COLUMNS, dtype=[str] * len(STATUS_COLUMNS))
    return Table.read(path, format="ascii.ecsv")


def step_succeeded(path: str | Path, step: str) -> bool:
    table = read_status(path)
    rows = [row for row in table if str(row["step"]) == step]
    return bool(rows) and all(str(row["status"]) in {"completed", "skipped_existing"} for row in rows)


def error_note(exc) -> str:
    """Status note of a failed step: the exception first, then the innermost frames (where it happened)."""

    import traceback

    return f"{type(exc).__name__}: {exc} | " + traceback.format_exc(limit=-3).replace("\n", " ")
