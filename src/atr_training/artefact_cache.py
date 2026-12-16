"""Reusing a compiled corpus across jobs (#109).

`prepare` and `compile` write into ``jobs/<job-id>/``, so every submission starts
from the hub — even when the selection is byte-for-byte the one compiled ten
minutes earlier. Between 24 August and 5 September the same four-dataset German
corpus was compiled **eight times**: 12,300 pages, 325,700 lines, ~41 GB of arrow,
about 2.5 hours each. Five of those runs differ from their predecessor only in a
hyperparameter the *train* stage reads.

The pair on 5 September is the plainest case: two jobs twelve minutes apart, the
same 12,301 pages and 325,768 lines, the second rebuilding all 41 GB before
failing in exactly the same place as the first.

What this module owns is the **key** — the question "would compiling this spec
again produce what is already on disk?" — and a store addressed by it. What it
deliberately does not own is compiling; the backends keep that, because only they
know what compiling means.

Two decisions are load-bearing:

**The key is the spec, never the job id.** A job id is unique by construction, so
keying on it would cache nothing. The key covers every input that changes the
artefact — the repo and its revision, the projects, the split, granularity,
partition and seed (which decide *which* pages land on each side), any page cap,
and the engine, since two backends turn the same pages into different things.

**An unpinned revision expires.** ``revision: null`` means "whatever the dataset
is today", and a cache that ignores that would serve last month's pages while
reporting a fresh compile — worse than the waste it replaces. Entries built from
an unpinned spec are reusable only within :data:`UNPINNED_MAX_AGE_DAYS`; a spec
that names a revision is reusable indefinitely, because it cannot have moved.

**But the deadline is for new runs, not for a run already under way.** A job that
adopted an entry **claims** it, and from then on that one job may keep reusing it
however old it has become, while every other job still faces the deadline. The
case is the two-stage UBELIX flow: stage 1 adopts an entry in eight seconds,
stage 2 waits days in the Slurm queue and resolves the same key again in a fresh
process — and a job that adopted has nothing in its own directory to fall back
on. Job 16191742 was submitted with five days left on its corpus and an estimated
start that slipped a day at a time (#96). The caution behind the deadline is about
choosing data that may have moved; this job chose already.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

__all__ = [
    "ArtefactCacheError",
    "BUILDING_DIR",
    "sweep_builds",
    "UNPINNED_MAX_AGE_DAYS",
    "KEY_VERSION",
    "ArtefactKey",
    "CacheEntry",
    "ArtefactCache",
    "heldout_fingerprint",
    "key_for",
    "key_for_specs",
]


#: Subdirectory of the cache root where a job builds the corpus it will store
#: (#309), one directory per job id. Dot-named, so :meth:`ArtefactCache.entries`
#: never mistakes a half-built corpus for an entry, and on the cache's own
#: filesystem, so storing it is a rename.
BUILDING_DIR = ".building"


def sweep_builds(build_root: str | Path, is_live: Callable[[str], bool]) -> list[str]:
    """Remove the build directories of jobs that will never store them (#309).

    A runner removes its own build when the job fails or is cancelled. One that
    was killed outright — SIGKILL, a reboot — cannot, and its corpus would sit
    on the system disk, outside the budget and invisible to eviction. So the
    service calls this at startup and after each DELETE.

    ``is_live`` answers for one job id: True keeps the directory. It is the
    caller's to decide, because only the job store knows a record; an id it
    cannot answer for must be answered True, since a corpus deleted under a
    running job is far worse than one left a day too long.
    """
    root = Path(build_root)
    removed: list[str] = []
    if not root.is_dir():
        return removed
    for child in sorted(root.iterdir()):
        if not child.is_dir() or is_live(child.name):
            continue
        shutil.rmtree(child, ignore_errors=True)
        removed.append(child.name)
    return removed


def _same_filesystem(a, b) -> bool:
    """Do ``a`` and ``b`` live on one device — can a hard link join them?"""
    try:
        return os.stat(a).st_dev == os.stat(b).st_dev
    except OSError:
        return False


def _size_of(path) -> int | None:
    """Bytes at ``path``, or None when it cannot be read.

    Its own function so the failure has one name and one place to be stubbed —
    the alternative, a test that patches ``os.stat``, also patches the copy that
    is being measured.
    """
    try:
        return os.stat(path, follow_symlinks=False).st_size
    except OSError:
        return None


def _tree_bytes(root: Path) -> int:
    """Every file under ``root``, summed. The fallback, not the normal path."""
    return sum(f.stat().st_size for f in Path(root).rglob("*") if f.is_file())


class _Counter:
    """A ``copy_function`` for :func:`shutil.copytree` that adds up what it copied.

    ``copytree`` walks the tree once and copies each file; the size of each one
    is known at that moment and was being thrown away, to be recovered by a
    second walk. The copy still happens through ``copy2``, so permissions and
    times are preserved exactly as before.

    ``total`` is None once anything could not be measured — a symlink to nowhere,
    a file that vanished between the walk and the stat. Unknown is not zero, and
    a manifest claiming 0 bytes would make the cache evict the wrong entry first.
    """

    def __init__(self, link: bool = False) -> None:
        self.total: int | None = 0
        # Called from COPY_WORKERS threads at once (#238); the sum and the link
        # switch are the only shared state.
        self._lock = threading.Lock()
        #: Hard-link instead of copying, when source and cache share a
        #: filesystem — see :meth:`ArtefactCache.put`. Switched off for good at
        #: the first refusal, and that file is copied instead.
        self.link = link
        self.linked = 0

    def __call__(self, src, dst, *, follow_symlinks: bool = True):
        result = None
        if self.link:
            try:
                os.link(src, dst, follow_symlinks=follow_symlinks)
                result = dst
                with self._lock:
                    self.linked += 1
            except OSError:
                # EXDEV, EPERM, ENOTSUP: a filesystem that does not do it, or a
                # mount boundary under the walk. Copying is always right.
                with self._lock:
                    self.link = False
        if result is None:
            result = shutil.copy2(src, dst, follow_symlinks=follow_symlinks)
        written = _size_of(dst)
        with self._lock:
            if self.total is not None:
                self.total = None if written is None else self.total + written
        return result


#: Files copied at once when a directory goes into the cache (#238). The share is
#: CIFS and one stream is latency-bound: measured on asteraix, 17.10.2026, from a
#: job directory on the share to the NVMe cache —
#:
#:   line crops (~34 KB)   1 thread  109 files/s    32 threads  548–756 files/s
#:   page images (~1.2 MB) 1 thread   22 MB/s        8 threads  95 MB/s, 32: 105 MB/s
#:
#: The first XIX VLM artefact (87.5 GB, 1,019,120 files) took 14.5 h one file
#: at a time. 32 is past the knee for the small files and at the link for the
#: large ones.
COPY_WORKERS = 32


def _copytree_parallel(source: Path, target: Path, copy_function,
                       workers: int = COPY_WORKERS) -> None:
    """``shutil.copytree(source, target, copy_function=…)``, with the files copied
    by ``workers`` threads instead of one.

    Same result: every directory is created first, every file goes through
    ``copy_function`` (``copy2``, so times and modes survive), and directories get
    their stat copied last, deepest first, as ``copytree`` does. The first
    exception from any file is raised, after the pool has finished, so the
    caller's "not stored" path sees the same error it saw before.
    """
    source, target = Path(source), Path(target)
    pairs: list[tuple[str, str]] = []
    dirs: list[tuple[str, str]] = []
    for here, subdirs, files in os.walk(source, followlinks=True):
        rel = os.path.relpath(here, source)
        dest = target if rel == "." else target / rel
        dest.mkdir(parents=True, exist_ok=False if rel == "." else True)
        dirs.append((here, str(dest)))
        pairs.extend((os.path.join(here, f), str(dest / f)) for f in files)
    if workers <= 1:
        for src, dst in pairs:
            copy_function(src, dst)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for future in [pool.submit(copy_function, src, dst) for src, dst in pairs]:
                future.result()
    for src, dst in reversed(dirs):
        shutil.copystat(src, dst)


class ArtefactCacheError(RuntimeError):
    """The cache cannot answer, and the caller should compile instead."""


#: How long an artefact built from a spec with no ``revision`` may be reused.
#: A dataset can be republished at any time; seven days keeps a retry loop cheap
#: — the case this exists for is minutes apart — without letting a corpus drift
#: silently across a month of work.
UNPINNED_MAX_AGE_DAYS = 7

#: How long a claim holds. A job that dies without releasing its claim — killed
#: with SIGKILL, or a host that went away — must not pin 40 GB for ever, and no
#: Slurm queue is a month long.
CLAIM_MAX_AGE_DAYS = 30.0

#: An entry used more recently than this is never evicted, whatever the budget
#: says. A cached arrow is read throughout training, not just at the start, so
#: "nothing has opened it in three days" is the only cheap evidence available
#: that no run depends on it.
EVICT_MIN_IDLE_HOURS = 72.0

#: Bumped whenever the meaning of the key changes, so old entries are never
#: served under new semantics. Cheaper than a migration and impossible to get
#: subtly wrong.
#:
#: 2 — 33f55fc. Everything compiled before it was built from ``line_texts``,
#: which returned a word-segmented line's **first word** and dropped the rest:
#: 28 % of the v3 corpus, 63 % of the Rats- und Richtebücher (#125). The specs
#: did not change, so nothing else would tell a cached artefact apart from a
#: correct one — including the kraken and TrOCR line crops, which carried the
#: same mislabelling through ``line_boxes``.
#: 3 — 697ce82. Everything compiled before it still contains the pages of the
#: documents reserved for evaluation: the reservation is applied in ``_prepare``,
#: and a cache hit skips ``prepare`` altogether (#98). An artefact built without
#: it is a different corpus, and nothing in the specs says so.
#: 4 — pages of uncorrected recogniser output are left out of ``materialize``.
#: An artefact compiled before still holds them: 4,125 of the 12,301 pages of the
#: German evaluation pool.
KEY_VERSION = 4


@dataclass(frozen=True)
class ArtefactKey:
    """Everything that decides what compiling a spec produces."""

    digest: str
    pinned: bool
    #: Kept for the manifest, so an entry can be read by a human and matched by eye.
    describes: dict[str, Any] = field(default_factory=dict, compare=False)

    def __str__(self) -> str:
        return f"{self.digest[:12]}{'' if self.pinned else ' (unpinned)'}"


def _describe(spec) -> dict[str, Any]:
    """One spec, reduced to the fields that change what compiling it produces."""
    return {
        "hf_repo": getattr(spec, "hf_repo", None),
        "revision": getattr(spec, "revision", None),
        "split": getattr(spec, "split", "train"),
        "granularity": getattr(spec, "granularity", "page"),
        "partition": getattr(spec, "partition", None),
        "seed": getattr(spec, "seed", None),
        "max_pages": getattr(spec, "max_pages", None),
        "all_projects": bool(getattr(spec, "all_projects", False)),
        "allow_machine_text": bool(getattr(spec, "allow_machine_text", False)),
        # Sorted: the selection is a set. Two configs listing the same projects in
        # a different order describe the same corpus and must share one artefact.
        "train_projects": sorted(getattr(spec, "train_projects", None) or []),
        "eval_projects": sorted(getattr(spec, "eval_projects", None) or []),
    }


def heldout_fingerprint() -> str:
    """A short digest of the documents currently reserved for evaluation.

    ``"none"`` when nothing is reserved, so a box with no registry keeps the keys
    it had rather than getting a new namespace for an empty set.
    """
    from atr_training.heldout import load_heldout

    documents = load_heldout().documents
    if not documents:
        return "none"
    payload = "\n".join(sorted(documents)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def key_for_specs(specs: Sequence[Any], engine: str, *,
                  extra: dict[str, Any] | None = None) -> ArtefactKey:
    """The content key for a whole job's dataset list compiled by ``engine``.

    Spec **order is preserved**, unlike the projects inside one spec: a
    multi-dataset run materializes into one pool with a per-dataset index offset,
    so reordering the list changes which page gets which index and therefore how
    the seeded split falls.

    ``extra`` carries backend options that change the output — kraken's binary
    ``format_type``, say. Anything the *train* stage reads must stay out of it:
    changing ``batch_size`` or ``epochs`` must reuse the artefact, which is the
    entire point of this.
    """
    described = [_describe(s) for s in specs]
    describes = {
        "version": KEY_VERSION,
        "engine": engine,
        "datasets": described,
        "extra": dict(sorted((extra or {}).items())),
        # Which documents were withheld is part of what compiling produced (#98),
        # and a cache hit skips the prepare stage that withholds them. Folded in
        # as a digest rather than as another KEY_VERSION bump per edit: a manual
        # bump that somebody forgets is precisely the "subtly wrong" this key is
        # meant to be impossible to get.
        "heldout": heldout_fingerprint(),
    }
    payload = json.dumps(describes, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":")).encode("utf-8")
    # Pinned only when *every* spec names a revision — one moving dataset is
    # enough to make the whole compiled corpus a moving target.
    pinned = bool(described) and all(d["revision"] for d in described)
    return ArtefactKey(digest=hashlib.sha256(payload).hexdigest(),
                       pinned=pinned, describes=describes)


def key_for(spec, engine: str, *, extra: dict[str, Any] | None = None) -> ArtefactKey:
    """The content key for a single ``DatasetSpec``. See :func:`key_for_specs`."""
    return key_for_specs([spec], engine, extra=extra)


@dataclass(frozen=True)
class CacheEntry:
    key: str
    path: Path
    built_at: float
    pinned: bool
    bytes_: int = 0
    job_id: str | None = None
    #: When a job last took this entry instead of compiling. Not the same as
    #: ``built_at``: an artefact reused today is live even if it was built weeks
    #: ago, and that is exactly what eviction must not touch.
    last_used: float = 0.0
    #: Whatever the backend needs to hand back to a job that reuses this — the
    #: line and page counts the guards read, and the geometry measurement, none of
    #: which can be recomputed once the pages that produced them are gone.
    payload: dict[str, Any] = field(default_factory=dict)
    #: ``job_id -> when it adopted this entry``. A claim is a job saying "I am
    #: training against this", which outranks the expiry deadline for that job
    #: and keeps eviction off the entry entirely (#96).
    claims: dict[str, float] = field(default_factory=dict)

    @property
    def age_days(self) -> float:
        return max(0.0, (time.time() - self.built_at) / 86400.0)

    @property
    def idle_hours(self) -> float:
        return max(0.0, (time.time() - max(self.last_used, self.built_at)) / 3600.0)

    def open_claims(self, max_age_days: float = CLAIM_MAX_AGE_DAYS) -> list[str]:
        """Jobs still holding this entry, newest claim first."""
        cutoff = time.time() - max_age_days * 86400.0
        fresh = {job: at for job, at in self.claims.items() if at >= cutoff}
        return sorted(fresh, key=lambda job: fresh[job], reverse=True)

    def claimed_by(self, job_id: str | None,
                   max_age_days: float = CLAIM_MAX_AGE_DAYS) -> bool:
        return bool(job_id) and job_id in self.open_claims(max_age_days)

    def usable(self, max_age_days: float = UNPINNED_MAX_AGE_DAYS,
               *, for_job: str | None = None) -> tuple[bool, str]:
        """Whether this entry may be served, and why not when it may not.

        Existence is not checked here: :meth:`ArtefactCache.entry` only builds one
        of these from a readable manifest, and ``put`` writes the manifest last
        and then renames into place — so a directory that has a manifest is a
        complete artefact, and one that does not is simply not an entry.

        ``for_job`` is the job asking. A job that has claimed this entry is served
        past the deadline, and only that job: the deadline protects a run from
        *choosing* data that may have moved, and this one chose it days ago. Said
        out loud in the reason, because knowingly training on an expired corpus
        belongs in the log.
        """
        if self.pinned:
            return True, "revision is pinned"
        if self.age_days > max_age_days:
            if self.claimed_by(for_job):
                return True, (f"built {self.age_days:.1f} days ago, past the "
                              f"{max_age_days:.0f}-day limit, but {for_job} claimed it "
                              f"before it expired and is still running")
            return False, (f"built {self.age_days:.1f} days ago from an unpinned "
                           f"revision (limit {max_age_days:.0f}) — the dataset may "
                           f"have moved since")
        return True, f"unpinned but only {self.age_days:.1f} days old"


class ArtefactCache:
    """A directory of compiled artefacts, addressed by content key.

    Lives outside ``jobs/<job-id>/`` on purpose: the job directory is the wrong
    home for something meant to outlive the job, and cleaning up finished jobs —
    which is how 221 GB of dead arrows were removed on 2026-09-08 — must not take
    the cache with it.
    """

    MANIFEST = "artefact.json"

    def __init__(self, root: str | Path, *, max_bytes: int | None = None,
                 max_age_days: float = UNPINNED_MAX_AGE_DAYS) -> None:
        self.root = Path(root)
        self.max_bytes = max_bytes
        self.max_age_days = max_age_days

    # ── reading ─────────────────────────────────────────────────────────────
    def _dir(self, key: ArtefactKey | str) -> Path:
        digest = key.digest if isinstance(key, ArtefactKey) else key
        return self.root / digest

    def entry(self, key: ArtefactKey | str) -> CacheEntry | None:
        manifest = self._dir(key) / self.MANIFEST
        if not manifest.is_file():
            return None
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return CacheEntry(
            key=data.get("key", ""), path=self._dir(key),
            built_at=float(data.get("built_at", 0.0)),
            pinned=bool(data.get("pinned", False)),
            bytes_=int(data.get("bytes", 0)),
            job_id=data.get("job_id"),
            last_used=float(data.get("last_used", 0.0)),
            payload=dict(data.get("payload") or {}),
            claims={str(job): float(at)
                    for job, at in (data.get("claims") or {}).items()},
        )

    def lookup(self, key: ArtefactKey, *, for_job: str | None = None
               ) -> tuple[CacheEntry | None, str]:
        """The entry to reuse, and a sentence saying why it was or was not.

        A hit stamps ``last_used``, which is what keeps eviction from removing an
        artefact a running job is still reading. ``for_job`` lets the job that
        already claimed this entry have it past the deadline (see
        :meth:`CacheEntry.usable`).
        """
        found = self.entry(key)
        if found is None:
            return None, "not cached"
        ok, why = found.usable(self.max_age_days, for_job=for_job)
        if ok:
            self.touch(key)
        return (found if ok else None), why

    def claim(self, key: ArtefactKey | str, job_id: str) -> None:
        """Record that ``job_id`` is training against this entry (#96).

        Best-effort, like :meth:`touch`: a cache is an optimisation, and a job
        must not fail because a manifest could not be rewritten. The cost of a
        lost claim is the old behaviour — a refusal after the queue wait.
        """
        self._amend(key, lambda data: data.setdefault("claims", {}).update(
            {job_id: time.time()}))

    def release(self, key: ArtefactKey | str, job_id: str) -> None:
        """Drop ``job_id``'s claim: it is finished, failed or cancelled.

        Called on a terminal state rather than trusted to expire, so an entry
        goes back to the ordinary deadline as soon as nothing needs it.
        """
        self._amend(key, lambda data: data.get("claims", {}).pop(job_id, None))

    def _amend(self, key: ArtefactKey | str, change) -> None:
        """Read the manifest, apply ``change``, write it back. Never raises.

        Read-modify-write without a lock, like :meth:`touch`, and for the same
        reason it is safe enough: the cache root is local disk on one host, and
        the worst a lost race can cost is one claim or one ``last_used`` stamp.
        """
        manifest = self._dir(key) / self.MANIFEST
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            data.setdefault("claims", {})
            change(data)
            manifest.write_text(json.dumps(data, indent=2, ensure_ascii=False),
                                encoding="utf-8")
        except (OSError, ValueError):
            pass

    def touch(self, key: ArtefactKey | str) -> None:
        """Record that this entry is in use. Best-effort: never fails a job."""
        manifest = self._dir(key) / self.MANIFEST
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            data["last_used"] = time.time()
            manifest.write_text(json.dumps(data, indent=2, ensure_ascii=False),
                                encoding="utf-8")
        except (OSError, ValueError):
            pass

    # ── writing ─────────────────────────────────────────────────────────────
    def put(self, key: ArtefactKey, source: str | Path | Sequence[str | Path], *,
            job_id: str | None = None, move: bool = False, inner: str | None = None,
            payload: dict[str, Any] | None = None) -> CacheEntry:
        """Store ``source`` under ``key``: a directory, or the files to collect.

        ``inner`` names a subdirectory to put the copy under, so the entry can
        reproduce a layout its consumer depends on. The VLM backend needs it: its
        samples name images as ``data/pages/<file>.jpg`` relative to a corpus
        root, so an entry has to *contain* a ``data`` directory for that path to
        resolve against ``entry.path``. Copying the job's ``data`` directory
        straight in would put ``pages`` at the top and leave every sample pointing
        one level above the entry.

        The **file-list form is the one the trainer uses**, and it exists because
        of where this box puts things: ``jobs_root`` is on the CIFS share and the
        cache is in ``/home``. Gathering the arrows into a staging directory next
        to the job first, and only then moving that to the cache, would send 41 GB
        over SMB twice. Given the files directly, each one is copied once, to its
        final filesystem.

        Either way the write goes to a temporary name and is renamed into place,
        so a crash partway cannot leave a half-artefact that a later lookup would
        serve as complete: a directory that has a manifest is a whole one.
        """
        self.root.mkdir(parents=True, exist_ok=True)
        final = self._dir(key)
        staging = self.root / f".incoming-{key.digest[:16]}-{os.getpid()}"
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)

        if inner and (Path(inner).is_absolute() or ".." in Path(inner).parts):
            raise ArtefactCacheError(f"inner must be a plain relative name: {inner!r}")
        target = staging / inner if inner else staging

        # The size is accumulated while the bytes go past, not measured after
        # (#22). The second pass was a full metadata walk of the staging tree —
        # 966,748 files for the xix-v2 corpus, one stat each, on GPFS, right
        # after the copy that had just touched every one of them. `None` means
        # "this path could not account for it", and only then is the walk done.
        size: int | None = 0
        linked = 0

        if isinstance(source, (str, Path)):
            source = Path(source)
            if not source.is_dir():
                raise ArtefactCacheError(f"not a directory: {source}")
            if inner:
                target.parent.mkdir(parents=True, exist_ok=True)
            if move:
                # The source is about to stop existing, so it is measured first
                # — and a move is one rename, so this walk is the only one.
                size = _tree_bytes(source)
                shutil.move(str(source), str(target))
            else:
                # Same filesystem: hard links, not copies (#238). The job keeps
                # its own paths — which resume, the promotion gate and the page
                # manifests read, and which a move would take away (#22) — and
                # the entry gets the same inodes under its own names. No byte is
                # written twice and no byte is stored twice; on UBELIX, where the
                # job directory and the cache are both on /scratch, storing
                # xix-v2's 966,748 files took 14 of its 16.5 hours as copies.
                # Nothing rewrites these files after compile, so sharing the
                # inode cannot change the entry under a later reader.
                counted = _Counter(link=_same_filesystem(source, self.root))
                _copytree_parallel(source, target, counted)
                size = counted.total
                linked = counted.linked
        else:
            files = [Path(f) for f in source]
            missing = [f for f in files if not f.is_file()]
            if not files or missing:
                raise ArtefactCacheError(
                    f"cannot store {len(files)} file(s): {missing or 'none given'}")
            target.mkdir(parents=True)
            for one in files:
                size += one.stat().st_size      # before a move takes it away
                (shutil.move if move else shutil.copy2)(str(one), str(target / one.name))

        if size is None:
            size = _tree_bytes(staging)
        (staging / self.MANIFEST).write_text(json.dumps({
            "key": key.digest,
            "pinned": key.pinned,
            "built_at": time.time(),
            "bytes": size,
            # How many of those bytes are hard links to the producing job's
            # files (#238): they occupy no extra disk while that job directory
            # exists, and the budget still counts them — the cache cannot know
            # when the job directory goes.
            "linked_files": linked,
            "last_used": time.time(),
            "job_id": job_id,
            "payload": dict(payload or {}),
            "claims": {},
            "describes": key.describes,
        }, indent=2, ensure_ascii=False), encoding="utf-8")

        if final.exists():
            shutil.rmtree(final, ignore_errors=True)
        staging.rename(final)
        return CacheEntry(key=key.digest, path=final, built_at=time.time(),
                          pinned=key.pinned, bytes_=size, job_id=job_id,
                          last_used=time.time(), payload=dict(payload or {}))

    # ── housekeeping ────────────────────────────────────────────────────────
    def entries(self) -> list[CacheEntry]:
        if not self.root.is_dir():
            return []
        out = []
        for child in self.root.iterdir():
            if child.is_dir() and not child.name.startswith(".") \
                    and (found := self.entry(child.name)):
                out.append(found)
        return out

    def total_bytes(self) -> int:
        return sum(e.bytes_ for e in self.entries())

    def evict(self, *, min_idle_hours: float = EVICT_MIN_IDLE_HOURS
              ) -> tuple[list[CacheEntry], str]:
        """Drop expired entries, then the least recently used, to meet the budget.

        These are ~40 GB each, so an unbounded cache trades one way of filling the
        share for another. Three rules the size budget does not get to override:

        An entry used within ``min_idle_hours`` is never removed. A kraken run
        reads its arrow for its whole length, so "nothing has opened it in three
        days" is the cheap evidence that no run depends on it.

        **A claimed entry is never removed, expired or not** (#96). A claim is a
        job saying it is training against this corpus, and a job waiting days in a
        Slurm queue opens nothing in the meantime — idle time cannot see it, which
        is what made the deletion of a corpus a queued job still needed possible.
        Claims older than :data:`CLAIM_MAX_AGE_DAYS` do not hold, so a job that
        died without releasing cannot pin 40 GB for ever.

        And what was removed is returned, with a sentence on where it stopped,
        because a cache that quietly deletes 40 GB is its own kind of problem.
        """
        removed: list[CacheEntry] = []
        held = 0
        for entry in self.entries():
            ok, _ = entry.usable(self.max_age_days)
            if ok:
                continue
            if entry.open_claims():
                held += 1
                continue
            shutil.rmtree(entry.path, ignore_errors=True)
            removed.append(entry)

        note_held = f", {held} expired but claimed" if held else ""
        if self.max_bytes is None:
            return removed, f"no size budget; removed {len(removed)} expired{note_held}"

        surviving = sorted(self.entries(), key=lambda e: max(e.last_used, e.built_at))
        # The budget counts every byte on disk, claimed or not — that is what the
        # disk holds. Only the unclaimed ones may be deleted to get under it.
        total = sum(e.bytes_ for e in surviving)
        candidates = [e for e in surviving if not e.open_claims()]
        while total > self.max_bytes and candidates:
            oldest = candidates.pop(0)
            if oldest.idle_hours < min_idle_hours:
                return removed, (
                    f"over budget by {(total - self.max_bytes) / 1e9:.1f} GB, but the "
                    f"least recently used entry {oldest.key[:12]} was used "
                    f"{oldest.idle_hours:.1f}h ago and may still be in use — "
                    f"stopping after {len(removed)} removal(s)")
            shutil.rmtree(oldest.path, ignore_errors=True)
            removed.append(oldest)
            total -= oldest.bytes_
        return removed, (f"removed {len(removed)} entry(s), {total / 1e9:.1f} GB "
                         f"remain{note_held}")
