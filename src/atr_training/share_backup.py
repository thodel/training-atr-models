"""A UBELIX job's weights, copied to the share before scratch forgets them (#441).

A Slurm job never writes the registry (#17): its weights stay under
``$SCRATCH/runs/trained/<model_id>/`` and the record says how to register them
by hand. Scratch deletes every file that has not changed for 30 days. On
06.12.2026 that took the weights of at least 20 finished runs, among them the
whole medieval ladder right of the held-out boundary, because the hand copy to
the share (docs/ASTERAIX_AND_UBELIX.md, step 2) had not happened (#440).

So the register stage of a Slurm job copies the weights itself, to
``<backup root>/<model_id>/`` on the share, and checks the copy file by file
before it says so. The copy is written beside the target and renamed into
place only once it is checked: a half copy never carries the model's name.
A target that already exists — a retrain under the same id — is renamed
aside, never deleted.
"""

from __future__ import annotations

import os
import shutil
from datetime import UTC, datetime
from pathlib import Path

#: The share as UBELIX mounts it, and as asteraix and idhefix mount it. A path
#: in a registration is opened on idhefix, so a copy made on UBELIX is named
#: there by the second.
UBELIX_SHARE_PREFIX = Path("/storage/research")
SERVICE_SHARE_PREFIX = Path("/mnt")


class BackupError(RuntimeError):
    """The copy is missing or differs from the weights it was made from."""


def inventory(root: Path) -> dict[str, int]:
    """Every regular file under ``root``, relative path to size in bytes."""
    out: dict[str, int] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            out[path.relative_to(root).as_posix()] = path.stat().st_size
    return out


def difference(source: dict[str, int], copy: dict[str, int]) -> list[str]:
    """What the copy lacks, has in excess, or holds at another size; empty if equal."""
    problems = [f"missing {name}" for name in sorted(source.keys() - copy.keys())]
    problems += [f"unexpected {name}" for name in sorted(copy.keys() - source.keys())]
    problems += [f"{name}: {copy[name]} bytes, not {source[name]}"
                 for name in sorted(source.keys() & copy.keys()) if source[name] != copy[name]]
    return problems


def as_seen_on_service_hosts(path: Path) -> Path:
    """``path`` as asteraix and idhefix open it: ``/storage/research/…`` → ``/mnt/…``.

    A path outside the UBELIX mount of the share is returned as it is.
    """
    try:
        return SERVICE_SHARE_PREFIX / path.relative_to(UBELIX_SHARE_PREFIX)
    except ValueError:
        return path


def back_up(weights_dir: Path, backup_root: Path, model_id: str,
            now: datetime | None = None) -> Path:
    """Copy ``weights_dir`` to ``backup_root/model_id`` and check it; return the copy.

    Contents only, no timestamps or modes: the share refuses ``utime`` and
    ``chmod`` from UBELIX ("preserving times … Operation not permitted", seen
    08.12.2026), and a copy that fails on its metadata after writing every
    byte is a copy nobody trusts.

    Raises :class:`BackupError` when the weights are missing or empty, or
    when the copy differs from them; :class:`OSError` when the share cannot be
    written. Either way the weights on scratch are untouched.
    """
    if not weights_dir.is_dir():
        raise BackupError(f"{weights_dir} is not a directory: nothing to back up")
    source = inventory(weights_dir)
    if not source:
        raise BackupError(f"{weights_dir} holds no files: nothing to back up")
    target = backup_root / model_id
    partial = backup_root / f".{model_id}.partial-{os.getpid()}"
    if partial.exists():
        shutil.rmtree(partial)
    backup_root.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copytree(weights_dir, partial, copy_function=shutil.copyfile,
                        symlinks=False)
        problems = difference(source, inventory(partial))
        if problems:
            raise BackupError(f"the copy of {weights_dir} in {partial} differs: "
                              + "; ".join(problems[:5])
                              + (f" (and {len(problems) - 5} more)" if len(problems) > 5 else ""))
        if target.exists():
            stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
            target.rename(backup_root / f"{model_id}.previous-{stamp}")
        partial.rename(target)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    return target
