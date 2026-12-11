"""What every training backend's runner does the same way.

A runner is a **detached** child of the training service (``start_new_session``),
so a ``systemctl --user restart atr-train`` does not kill a three-hour run.
Everything it knows is written to the job directory as it goes; the service reads
that back.

The five stages, the order they run in, how a stage is recorded, and the rule
that *every* failure lands on the job record are identical for kraken and for the
VLM backend — so they live here, and a backend supplies only the four stage
bodies that differ. ``prepare`` is shared outright: both backends want the same
pages materialized from the same HuggingFace slice, split the same seeded,
page-level way.

Heavy imports (``datasets``, torch, kraken) are deliberately kept out of module
scope in this package and its subclasses — they live behind
:class:`~atr_training.prepare.PageSource` and behind the subprocesses the
stages spawn — so a pipeline is importable and testable in the repo venv with
fakes, without a GPU or a network.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
import signal
import threading
import subprocess
import time
from abc import ABC, abstractmethod
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, ClassVar, Protocol

from loguru import logger

from atr_training.artefact_cache import BUILDING_DIR, ArtefactCache, ArtefactCacheError
from atr_training.chunking import CHUNK_PLAN_FILENAME, is_plan
from atr_training.codeversion import current_code, current_runtime, describe_drift
from atr_training.contracts import (
    DatasetCounts,
    DatasetSelectionError,
    DatasetSpec,
    JobStage,
    Metrics,
    StageRecord,
    TrainJob,
    utcnow,
)
from atr_training.convergence import check_convergence, guaranteed_epochs, plan_steps
from atr_training.gpu import Peak, PeakSampler, read_ledger
from atr_training.heldout import load_heldout
from atr_training.hf_source import (data_files_for, granularity_files,
                                            keep_projects_for, only_projects,
                                            keep_pages_for, only_pages)
from atr_training.jobstore import SLURM_HOST, JobStore
from atr_training.manifests import read_manifest, split_pages, write_manifest
from atr_training.prepare import (
    HFPageSource,
    LinePreparedSet,
    PageSource,
    materialize,
    materialize_lines,
    split_line_samples,
    transcribed_lines_of,
)
from atr_training.pagexml import line_boxes
from atr_training.promote import PromotionResult, score_gate
from atr_training.registration import (
    CorpusCount,
    RegistrationError,
    describe_training,
    manual_registration,
    read_registration,
    set_enabled,
    vllm_launch_defaults,
    write_registration,
)
from atr_training.settings import TrainerSettings
from atr_training.shared_registry import RegistryUnavailable, load_shared_registry
from atr_training.vgsl_geometry import (
    LineGeometryError,
    aspect_per_char,
    check_line_geometry,
)

#: The research share, as the two machines spell it (#441): a Slurm job runs on
#: UBELIX, where it is mounted under ``/storage/research``; the registration
#: happens on asteraix, where the same tree is under ``/mnt``. A note that
#: names the share copy names the spelling the machine that acts on it can open.
UBELIX_SHARE_PREFIX = "/storage/research/"
ASTERAI_SHARE_PREFIX = "/mnt/"

__all__ = [
    "Cancelled",
    "StageFailed",
    "CommandRunner",
    "SubprocessRunner",
    "BasePipeline",
    "tail",
    "install_cancel_handler",
    "run_job",
    "Preempted",
]


class Cancelled(BaseException):
    """Raised in the runner when the service asks the job to stop.

    Inherits BaseException so an ``except Exception`` in a stage cannot swallow a
    cancellation and report it as a training failure.
    """


class Preempted(BaseException):
    """Raised when the scheduler takes the node back mid-training.

    Deliberately NOT :class:`Cancelled`. A cancellation is a decision — the job
    is over and its record says so. A preemption is an interruption: the work so
    far is still valid, the last checkpoint is still on disk, and the job is
    expected to run again. Recording the second as the first would mark days of
    GPU time as abandoned and start the next attempt from zero, which on a
    multi-day run means it never finishes at all.

    BaseException for the same reason as ``Cancelled``: an ``except Exception``
    inside a stage must not be able to swallow it.
    """


class StageFailed(RuntimeError):
    """A stage command exited non-zero, or produced nothing usable."""


class CommandRunner(Protocol):
    def run(self, cmd: list[str], share_log: Path, env: dict[str, str] | None = None,
            on_start: Callable[[int], None] | None = None) -> int:
        """``on_start`` receives the child's pid as soon as it exists (#163).

        Part of the contract rather than an attribute discovered with
        ``getattr``: a GPU peak that silently went unmeasured would be
        indistinguishable from a card that stayed empty.
        """
        ...




class SubprocessRunner:
    """Runs a command, streaming stdout+stderr into the stage log.

    **The local copy is the one the process writes (#21).** On asteraix the jobs
    root is the share, and when the network went on 09.09. the log of the run it
    killed ended mid-progress-line at step 628, with no traceback: the failure
    that ended the run also erased its description. The child now writes into a
    pipe; a reader thread appends every chunk to a log beside the checkpoint
    root, then mirrors it to the share.

    Two things the issue says must not break, and do not:

    * **Live tailing.** ``/train/jobs/{id}`` and :func:`tail` read the share log
      while the job runs, so the mirror is per chunk and flushed, not a copy at
      the end of the stage.
    * **Throughput.** A share write that fails or hangs must not stop the
      trainer: the share half is best-effort and dropped on error, and the local
      half continues.

    Without a distinct local root — a box whose jobs root is already local — it
    writes the one file directly, exactly as it did before.
    """

    def __init__(self, local_root: Path | None = None,
                 share_root: Path | None = None) -> None:
        self.local_root = local_root
        self.share_root = share_root

    def _local_path(self, share_log: Path) -> Path | None:
        """Where the authoritative copy goes, or ``None`` for "same file" —
        :func:`local_log_path`, the one rule both logs follow (#21)."""
        return local_log_path(share_log, self.local_root, self.share_root)

    def run(self, cmd: list[str], share_log: Path, env: dict[str, str] | None = None,
            on_start: Callable[[int], None] | None = None) -> int:
        """Spawn ``cmd``, mirror its output, and return its exit code.

        ``on_start`` is called with the child's pid as soon as it exists. It is
        how a GPU peak gets measured for an engine that holds no torch handle:
        ``kraken`` drives ``ketos`` as an external CLI, so the only way to the
        number #163 asks for is to watch from out here while it runs. Called
        before ``wait``, so a sampler sees the whole life of the process; raising
        from it would lose a running child, so the caller must not.
        """
        share_log.parent.mkdir(parents=True, exist_ok=True)
        # Unbuffered (#328): a Python child's own `print` goes to a pipe here and
        # is block-buffered, so its warnings would arrive hours after the
        # progress lines around them, or only at exit.
        full_env = {**os.environ, "PYTHONUNBUFFERED": "1", **(env or {})}
        header = f"\n$ {' '.join(cmd)}\n".encode()

        local_path = self._local_path(share_log)
        if local_path is None:
            with share_log.open("ab") as log:
                log.write(header)
                log.flush()
                proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                        env=full_env, start_new_session=True)
                _notify_start(on_start, proc.pid)
                return _wait_or_stop(proc)

        local_path.parent.mkdir(parents=True, exist_ok=True)
        with local_path.open("ab") as local, share_log.open("ab") as share:
            for handle in (local, share):
                _write_best_effort(handle, header)
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, env=full_env,
                                    start_new_session=True)
            _notify_start(on_start, proc.pid)
            # The thread owns proc.stdout: reading it here as well would race for
            # the same buffer, and closing it from the other side is how a reader
            # ends up with a file descriptor somebody else has reused.
            mirror = threading.Thread(target=_mirror, args=(proc.stdout, local, share),
                                      daemon=True)
            mirror.start()
            exit_code = _wait_or_stop(proc)
            # The child is gone, so the pipe is at EOF and the thread returns on
            # its own. Bounded anyway: a hung share write must not hold the stage.
            mirror.join(timeout=MIRROR_JOIN_TIMEOUT_S)
            return exit_code


#: How long a stage child gets to leave after the runner was told to stop
#: (#171). Under Slurm the batch file has 120 s from the signal to the kill
#: (``--signal=B:TERM@120``); kraken needs one training step to notice the
#: SIGTERM and a few seconds to write ``checkpoint_abort.ckpt``.
CHILD_STOP_GRACE_S = 90.0


def _wait_or_stop(proc: subprocess.Popen, grace_s: float | None = None) -> int:
    """``proc.wait()``, and if the runner is stopped meanwhile, stop the child too.

    The child leads its own session (``start_new_session``), so neither the
    service's cancel — ``killpg`` on the *runner's* group — nor Slurm's SIGTERM
    to the batch script reaches it: both end in :class:`Cancelled` or
    :class:`Preempted` raised here, in the runner, while ``ketos`` trains on and
    holds the card with nobody left to report it (the orphan of #24). So the
    exception is passed on to the child's group as SIGTERM, the child gets
    :data:`CHILD_STOP_GRACE_S` to leave — enough for kraken to write
    ``checkpoint_abort.ckpt``, which a requeued attempt resumes from — then
    SIGKILL, and the exception goes on up as before.
    """
    try:
        return proc.wait()
    except BaseException:
        _stop_child(proc, CHILD_STOP_GRACE_S if grace_s is None else grace_s)
        raise


def _stop_child(proc: subprocess.Popen, grace_s: float) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except OSError:
        return
    logger.warning("stopping stage child pid {} (SIGTERM to its group, {:.0f} s to leave)",
                   proc.pid, grace_s)
    deadline = time.monotonic() + grace_s
    while proc.poll() is None and time.monotonic() < deadline:
        try:
            proc.wait(timeout=max(0.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            break
        except BaseException:  # noqa: BLE001 — a second signal must not cut the grace short
            continue
    if proc.poll() is None:
        logger.warning("stage child pid {} still there after {:.0f} s — SIGKILL",
                       proc.pid, grace_s)
        try:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            pass


#: How long a stage waits for the mirror thread after the child has exited. The
#: thread is a daemon, so a share that never returns costs this much and no more.
MIRROR_JOIN_TIMEOUT_S = 5.0

#: File name prefix of the energy ledger a stage's sampler keeps in the job
#: directory, ``energy-pending.<stage>.<runner pid>.json`` (#184).
ENERGY_LEDGER_PREFIX = "energy-pending."
#: File name prefix of the energy time series the same sampler appends to,
#: ``energy-series.<stage>.jsonl`` — one line per flush, cumulative over every
#: attempt of the stage, never removed (#334).
ENERGY_SERIES_PREFIX = "energy-series."


def local_log_path(share_log: Path, local_root: Path | None,
                   share_root: Path | None) -> Path | None:
    """Where the authoritative copy of *share_log* goes, or ``None`` for "same file".

    The rule the stage log has followed since #52 and ``runner.log`` since #21:
    the local file mirrors the share file's place under the share root. ``None``
    whenever the two would be the same path, or the share log lies outside the
    share root — mirroring a file onto itself would write every line twice,
    which is the mistake the first cut of the stage log made.
    """
    if local_root is None or share_root is None:
        return None
    try:
        local = Path(local_root) / Path(share_log).relative_to(share_root)
    except ValueError:
        return None
    return None if local == Path(share_log) else local


@dataclass(frozen=True)
class RunnerLog:
    """Where ``runner.log`` is written: the file that has to survive, and the mirror."""

    #: The authoritative file — local when there is a distinct local root.
    path: Path
    #: The best-effort copy on the share, or None when there is none: the paths
    #: coincide, or the share could not be opened when the sinks were set up.
    mirror: Path | None
    #: loguru's handler ids, so a caller (a test) can remove the sinks again.
    sink_ids: tuple[int, ...]


def install_runner_log_sinks(store: JobStore, job_id: str, settings: TrainerSettings,
                             level: str = "INFO") -> RunnerLog:
    """Attach ``runner.log`` as two loguru sinks: local first, the share best effort (#21).

    ``prepare`` and the VLM ``compile`` run in-process and write nothing but
    ``runner.log``; on asteraix that file sat on the share, so the network
    failure that killed an 11½-hour prepare was the one that could not keep its
    reason. The local sink beside the checkpoint root is the one that has to
    survive; the share sink is a convenience for ``tail`` and the API, and a
    share that is already gone at start must not keep the run from starting
    — loguru opens the file in ``add``, so that is where the ``except`` sits.
    Where the two paths coincide (a box whose jobs root is local) there is one
    file and one sink: the rule in :func:`local_log_path`.
    """
    share = store.paths(job_id).logs / "runner.log"
    local = local_log_path(share, settings.checkpoint_root, store.root)
    if local is None:
        return RunnerLog(path=share, mirror=None, sink_ids=(logger.add(share, level=level),))
    local.parent.mkdir(parents=True, exist_ok=True)
    local_id = logger.add(local, level=level)
    try:
        mirror_id = logger.add(share, level=level)
    except OSError as exc:
        logger.warning("runner.log mirror on the share could not be opened ({}): {} — "
                       "the local copy at {} is the only one", share, exc, local)
        return RunnerLog(path=local, mirror=None, sink_ids=(local_id,))
    return RunnerLog(path=local, mirror=share, sink_ids=(local_id, mirror_id))



def _notify_start(on_start: Callable[[int], None] | None, pid: int) -> None:
    """Hand the child's pid to a watcher, and never let that lose the child.

    The one caller starts a GPU peak sampler here (#163). If it raised, the
    process would already be running and nothing would be left holding it — so a
    measurement that cannot start is logged and the stage goes on without it.
    """
    if on_start is None:
        return
    try:
        on_start(pid)
    except Exception as exc:  # noqa: BLE001 — a watcher must not cost a stage
        logger.warning("could not start the GPU peak sampler for pid {}: {}", pid, exc)

def _write_best_effort(handle, chunk: bytes) -> None:
    """Write and flush, or give up on this handle. Never raises.

    The share is the half that disappears; losing it must not cost the run, and
    must not cost the local copy either.
    """
    try:
        handle.write(chunk)
        handle.flush()
    except (OSError, ValueError):
        pass


def _mirror(reader, local, share) -> None:
    """Pump the child's output into the local log, then the share. Never raises.

    Local first, deliberately: it is the copy that has to survive, and a share
    write that blocks must not delay it.

    ``read1``, not ``read`` (#328). ``read(65536)`` on a buffered pipe returns
    only once 64 KiB are together or the child has exited: a VLM page run at
    64 s a step writes some 70 bytes a step, and its ``train.log`` stayed empty
    for 12.7 hours on UBELIX, then arrived at once when the wall killed it.
    ``read1`` hands over whatever the child has written, as it writes it.
    """
    read = getattr(reader, "read1", reader.read)
    try:
        with reader:
            while True:
                chunk = read(65536)
                if not chunk:
                    return
                _write_best_effort(local, chunk)
                _write_best_effort(share, chunk)
    except Exception:                       # noqa: BLE001 — a logger may not kill a run
        logger.exception("stage log mirror stopped early")


def tail(path: Path, lines: int = 50) -> list[str]:
    if not path.exists():
        return []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return text.splitlines()[-lines:]


def _filesystem_of(path: Path) -> int | None:
    """``st_dev`` of ``path``, or None when it cannot be looked at."""
    try:
        return os.stat(path).st_dev
    except OSError:
        return None


def slurm_job_id() -> str | None:
    """The Slurm job this process runs in, or None outside Slurm.

    ``SLURM_JOB_ID`` is set by Slurm for every batch step and inherited by the
    runner and its children, and nothing else sets it — it is the one signal that
    needs no configuration on UBELIX and cannot be true on asteraix or idhefix.
    """
    return os.environ.get("SLURM_JOB_ID") or None


def _not_beside_the_registry(weights_dir: Path, registry_root: Path) -> str | None:
    """Why weights at ``weights_dir`` cannot be registered in ``registry_root``, or None.

    Both machines mount one share at one path, so weights on the registry's
    filesystem are weights idhefix can open, and weights on any other are not.
    A registry that cannot be looked at is left to the write, which says the
    share is not mounted.
    """
    registry_dev = _filesystem_of(registry_root)
    weights_dev = _filesystem_of(weights_dir)
    if registry_dev is None or weights_dev is None or registry_dev == weights_dev:
        return None
    return (f"the weights at {weights_dir} are not on the filesystem of the registry "
            f"{registry_root} (ATR_TRAIN_TRAINED_ROOT is not on the share)")


def _previous_registration(root: Path, model_id: str) -> str:
    """A sentence about a registration a failed write leaves behind, or ""."""
    try:
        previous = read_registration(root, model_id)
    except (RegistrationError, ValueError):
        return ""
    if previous is None:
        return ""
    return (f" A previous registration of {model_id} is still on the share "
            f"(enabled: {str(previous.enabled).lower()}) and now names these new weights; "
            "replace it, or disable it.")


class BasePipeline(ABC):
    """Executes one job. One instance per job, in the detached runner process."""

    #: The engine this pipeline trains; used in messages and to pick an interpreter.
    engine: ClassVar[str] = "unknown"
    #: Can this backend compile a chunk at a time, so pages can be discarded as it
    #: goes (#39)? Only kraken can today: ``ketos train -t`` reads a manifest of
    #: several binary datasets as one set, so the chunks recombine for free.
    supports_chunked_prepare: ClassVar[bool] = False

    def __init__(
        self,
        store: JobStore,
        settings: TrainerSettings,
        runner: CommandRunner | None = None,
        source: PageSource | None = None,
    ) -> None:
        self.store = store
        self.settings = settings
        # The roots, not defaults: without them the runner cannot tell a share
        # path from a local one, and #21's whole point is which file the child
        # process writes. On asteraix jobs_root is the share and checkpoint_root
        # is the NVMe; on a box where both are local the runner notices that the
        # two paths coincide and writes one file, as before.
        self.runner = runner or SubprocessRunner(
            local_root=settings.checkpoint_root, share_root=settings.jobs_root)
        self.source = source or HFPageSource(settings.cache_datasets)
        #: ``SLURM_JOB_ID`` as read once at the start of :meth:`execute` (#41);
        #: None until then.
        self._slurm_job_id: str | None = None

    # ── stage bookkeeping ───────────────────────────────────────────────────
    @contextmanager
    def _stage(self, job: TrainJob, name: JobStage):
        record = StageRecord(name=name, status="running", started_at=utcnow(),
                             log=f"logs/{name}.log", code=current_code(),
                             runtime=current_runtime())
        drift = describe_drift(job.code, record.code)
        if drift:
            # Not a failure: a resumed job legitimately runs newer code. It is the
            # thing to know when a result surprises, so it goes into the log the
            # stage writes and the record keeps both commits (#147).
            logger.warning("stage {}: {}", name, drift)
        job.stages = [s for s in job.stages if s.name != name] + [record]
        self.store.save(job)
        try:
            yield record
        except BaseException:
            record.status = "failed"
            record.finished_at = utcnow()
            self._model_cpu_if_unmodelled(job, record)
            self.store.save(job)
            raise
        record.status = "completed"
        record.finished_at = utcnow()
        self._model_cpu_if_unmodelled(job, record)
        self.store.save(job)

    def _model_cpu_if_unmodelled(self, job: TrainJob, record: StageRecord) -> None:
        """Model the stage's CPU energy unless :meth:`_run` already did (#331, point 4).

        ``_run`` models the stage around its subprocess, but ``prepare``,
        ``compile`` and ``register`` run in this process and never pass through
        it — so the CPU-heaviest stage of a job, the one the model was made for,
        was the one left unmodelled, and nothing could be put on a dataset card.
        A stage ``_run`` modelled carries the dict already and is not counted
        twice.
        """
        if record.energy_cpu_modelled is None:
            self._record_cpu_model(job, record)

    def _run(self, job: TrainJob, stage: JobStage, cmd: list[str], record: StageRecord,
             on_start: Callable[[int], None] | None = None,
             env: dict[str, str] | None = None) -> None:
        # Watch the card while the subprocess runs (#163). This is the only route
        # to a peak for kraken, which drives `ketos` as an external CLI and holds
        # no torch handle, and it is the figure comparable to a card's capacity
        # for the engines that do — torch's own marks exclude the CUDA context.
        # ``on_start`` is a second watcher on the same pid (the collapse watch,
        # #131); it must not raise, since that would lose a running child.
        sampler: PeakSampler | None = None
        self._recover_energy(job)
        ledger = self.store.paths(job.id).root / f"{ENERGY_LEDGER_PREFIX}{stage}.{os.getpid()}.json"
        series = self.store.paths(job.id).root / f"{ENERGY_SERIES_PREFIX}{stage}.jsonl"

        def started(pid: int) -> None:
            nonlocal sampler
            sampler = PeakSampler(pid, ledger=ledger, series=series).start()
            if on_start is not None:
                try:
                    on_start(pid)
                except Exception as exc:  # noqa: BLE001 — see above
                    logger.warning("{}: a watcher on pid {} failed to start: {}", stage, pid, exc)

        log_path = self.store.paths(job.id).log(stage)
        try:
            # The cards the scheduler allocated to THIS job, not the box-wide
            # fallback: `env_for_child()` without them is `ATR_TRAIN_GPU`, which
            # is 1 on asteraix. Since two cards were scheduled (22.10.2026) every
            # job given card 0 ran its stages on card 1 — the runner itself saw
            # CUDA_VISIBLE_DEVICES=0, its ketos child 1 — so card 0 sat idle, the
            # scheduler refused card 1 as busy, and a job still in prepare could
            # have had a second one put on the same card (#162, 26.10.2026).
            code = self.runner.run(cmd, log_path,
                                   env={**self.settings.env_for_child(job.gpus),
                                        **(env or {})},
                                   on_start=started)
        finally:
            if sampler is not None:
                self._record_peak(job, record, sampler.stop())
                # Gone before the record is saved: a kill in between loses this
                # stage's energy rather than counting it twice. The figure is a
                # floor (see footprint), so the error may only point down.
                ledger.unlink(missing_ok=True)
            self._record_cpu_model(job, record)
        record.exit_code = code
        if code != 0:
            raise StageFailed(
                f"{stage} failed: {Path(cmd[0]).name} exited {code}. "
                f"Last lines of {record.log}:\n" + "\n".join(tail(log_path, 20))
            )

    def _record_cpu_model(self, job: TrainJob, record: StageRecord) -> None:
        """Model the stage's CPU and memory energy and keep it apart (#331).

        The cards are measured; the cores cannot be (RAPL is root-only on both
        boxes), so this writes a modelled figure with its parameters into the
        stage record and the job's own ``*_modelled`` fields — never into
        ``energy_wh``. Never raises: a model must not fail a stage, and an
        unmodelled stage says so by leaving the fields alone.
        """
        try:
            from atr_training.cpu_energy import model_stage

            started = record.started_at or utcnow()
            hours = max((utcnow() - started).total_seconds(), 0.0) / 3600.0
            request = getattr(job, "request", None)
            params = getattr(request, "params", None)
            workers = getattr(params, "workers", None)
            model = model_stage(hours, workers=workers)
            record.energy_cpu_modelled = model.as_record()
            if model.cpu_wh is not None:
                job.progress.energy_cpu_wh_modelled = round(
                    job.progress.energy_cpu_wh_modelled + model.cpu_wh, 2)
                job.progress.cpu_w_per_core_modelled = model.w_per_core
                job.progress.cpu_model_name = model.cpu_model
            if model.ram_wh is not None:
                job.progress.energy_ram_wh_modelled = round(
                    job.progress.energy_ram_wh_modelled + model.ram_wh, 2)
        except Exception as exc:  # noqa: BLE001 — a model must not fail a stage
            logger.warning("could not model the CPU energy of {}: {}", record.name, exc)

    def _recover_energy(self, job: TrainJob) -> None:
        """Add what interrupted attempts drew, from the ledgers they left (#184).

        A ledger outlives its stage only when the process died before
        :meth:`_run` reached its ``finally`` — preemption, a requeue at the wall,
        the OOM killer. Its total never reached ``progress``, so it is added here
        and the file removed. One that cannot be read is logged and left in
        place: not 0 Wh, and not a reason to fail the stage.
        """
        try:
            root = self.store.paths(job.id).root
            for path in sorted(root.glob(f"{ENERGY_LEDGER_PREFIX}*.json")):
                read = read_ledger(path)
                if read is None:
                    logger.warning("energy ledger {} is unreadable; not counted", path.name)
                    continue
                wh, shared, hours = read
                job.progress.energy_wh = round(job.progress.energy_wh + wh, 2)
                job.progress.gpu_hours = round(job.progress.gpu_hours + hours, 4)
                job.progress.energy_recovered_wh = round(
                    job.progress.energy_recovered_wh + wh, 2)
                job.progress.gpu_shared = job.progress.gpu_shared or shared
                logger.info("{:.1f} Wh recovered from an interrupted attempt ({})",
                            wh, path.name)
                path.unlink(missing_ok=True)
                self.store.save(job)
        except Exception as exc:  # noqa: BLE001 — a measurement must not fail a stage
            logger.warning("could not recover energy ledgers for {}: {}", job.id, exc)

    def _record_peak(self, job: TrainJob, record: StageRecord, peak: Peak) -> None:
        """Put a sampled peak on the stage and keep the job's maximum beside it.

        Per stage because the peaks differ and the smaller is not the harmless
        one — the OOM behind ``drop_long_samples`` was in an eval loop whose
        training steps had all fitted. Per job as well, because the table #163
        asks for has one row per run.

        Merged rather than assigned: an engine that reports torch's own marks
        writes different keys into the same mapping, and a row carrying both the
        allocator's floor and the card's figure is the row worth having. Kept by
        maximum, so a later, cheaper stage cannot lower a peak already seen.

        Never raises: this is a measurement, and the stage it describes has
        already run.
        """
        try:
            if not peak.readings and not peak.failures:
                return
            logger.info("{} {}", record.name, peak.summary())
            sampled = {f"gpu{index}": {"own_mib": peak.own_mib.get(index, 0),
                                       "card_mib": peak.card_mib.get(index, 0)}
                       for index in sorted(set(peak.own_mib) | set(peak.card_mib))}
            if peak.own_is_unknown:
                # #165: the card was busy and none of it traced back to our pid —
                # a PID namespace, most likely. 0 MiB would read as "used
                # nothing" when it means "could not look", so the key goes away.
                # An *idle* card is a different case and keeps its measured zero.
                for marks in sampled.values():
                    marks.pop("own_mib", None)
            record.peak_gpu_mib = sampled
            for card, marks in sampled.items():
                into = job.progress.peak_gpu_mib.setdefault(card, {})
                for key, value in marks.items():
                    into[key] = max(into.get(key, 0), value)

            # Energy ADDS where memory takes the maximum (#184): two stages draw
            # the sum of their power, not the larger of it. Only recorded where a
            # wattage was actually read — a card that answers [N/A] gives 0 Wh,
            # and 0 must not enter a total as if it had been measured.
            if peak.total_energy_wh > 0:
                record.energy_wh = {f"gpu{i}": round(wh, 2)
                                    for i, wh in sorted(peak.energy_wh.items())}
                record.gpu_shared = peak.cards_shared
                job.progress.energy_wh = round(
                    job.progress.energy_wh + peak.total_energy_wh, 2)
                job.progress.gpu_hours = round(
                    job.progress.gpu_hours + peak.total_card_hours, 4)
                job.progress.gpu_shared = job.progress.gpu_shared or peak.cards_shared
            if job.progress.slurm_job_id is None:
                job.progress.slurm_job_id = self._slurm_job_id
        except Exception as exc:  # noqa: BLE001 — a measurement must not fail a stage
            logger.warning("could not record the GPU peak for {}: {}", record.name, exc)

    # ── the shared stage ────────────────────────────────────────────────────
    def _prepare(self, job: TrainJob) -> tuple[Path, Path]:
        """Materialize pages and write the two page manifests.

        The split is **page-level and seeded**, for both backends. Splitting at
        line level would put lines from the same page — same hand, same layout,
        often the same words — on both sides and quietly flatter the score,
        whether those lines end up as kraken crops or as VLM samples.

        At ``granularity='line'`` the dataset is already one-row-per-line (e.g.
        towerbooks). No page files are written; a JSONL manifest is produced
        instead and the page-level train/val split is skipped (the lines ARE the
        samples, not an intermediate representation).

        When multiple datasets are given, pages from all sources are accumulated
        into **one** page pool with a per-dataset index offset. Page stems carry
        that index, so uniqueness across the pool is guaranteed.
        """
        paths = self.store.paths(job.id)
        datasets = job.request.datasets

        if len(datasets) == 1:
            spec = datasets[0]
            if spec.granularity == "line":
                train, val = self._prepare_lines_single(job, spec, paths)
            else:
                train, val = self._prepare_pages_single(job, spec, paths)
        else:
            # Multi-dataset: page-level only for now (line-level multi-dataset is TBD).
            train, val = self._prepare_multi(job, datasets, paths)
        return self._reserve_eval_documents(job, train), val

    def _reserve_eval_documents(self, job: TrainJob, train_manifest: Path) -> Path:
        """Drop pages of documents reserved for evaluation (#98).

        Here rather than in the selection, because selection is by *project* and
        the hold-out is by *document*: the two do not line up, and the check that
        matters is the one against the pages a run is actually about to train on.
        Every backend and every prepare path goes through this method.

        Dropping, not refusing: the reserved documents live inside the corpora the
        run is meant to train on. The count goes on the job record — a hold-out
        that quietly removed data would be its own kind of unmeasured run.
        """
        from atr_training.artefact_cache import heldout_fingerprint

        job.progress.heldout_fingerprint = heldout_fingerprint()
        reserved_set = load_heldout()
        if not reserved_set:
            # Consulted, and it holds nothing back. That is a measurement too —
            # the alternative reading, "nobody looked", is what `None` is for.
            job.progress.reserved_pages = 0
            job.progress.reserved_pages_source = "prepare (registry empty)"
            self.store.save(job)
            return train_manifest
        if is_plan(train_manifest):
            # A chunked run defers the train side to `compile`, so what arrives
            # here is `train_plan.json` — nine lines of JSON, not a page list.
            # Read as one, it names no document, nothing is reserved, and the
            # record used to say `0`: "consulted, held nothing back". The pages
            # exist only per chunk, inside the compile loop, so enforcement
            # belongs there; until it is built this says so instead of counting.
            job.progress.reserved_pages = None
            job.progress.reserved_pages_source = (
                "not checked: chunked prepare defers the train side to compile")
            logger.warning(
                "held-out documents: {} is a chunk plan, not a page manifest — the "
                "train side is materialised per chunk in compile and is NOT checked "
                "against the registry (#98)", train_manifest.name)
            self.store.save(job)
            return train_manifest

        entries = [line for line in
                   train_manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
        result = reserved_set.reserve(entries)
        keep, reserved = result.keep, result.reserved
        if not result.measurable:
            # Nothing in this manifest named a document, so a count would be a
            # statement about the registry that this manifest cannot support —
            # a line-level corpus whose pages are foreign scans, for instance.
            # `0` would read as "checked, nothing held back" (#119).
            job.progress.reserved_pages = None
            job.progress.reserved_pages_source = (
                f"not checked: no document id in any of {result.total} entries of "
                f"{train_manifest.name}")
            logger.warning(
                "held-out documents: none of the {} entries in {} names a document — "
                "this selection cannot be checked against the registry, and the "
                "record says so rather than claiming nothing is reserved (#98)",
                result.total, train_manifest.name)
            self.store.save(job)
            return train_manifest
        job.progress.reserved_pages = len(reserved)
        job.progress.reserved_pages_source = "prepare"
        if not reserved:
            logger.info("held-out documents: none of {} training pages are reserved "
                        "({} of them name a document; {} documents in the registry)",
                        result.total, result.identified, len(reserved_set.documents))
            self.store.save(job)
            return train_manifest
        if not keep:
            raise DatasetSelectionError(
                f"every one of the {result.total} selected training pages belongs to a "
                f"document reserved for evaluation ({', '.join(reserved_set.sets)}). "
                "This selection is the eval set, not a training corpus."
            )
        logger.warning(
            "held-out documents: dropped {} of {} training pages, reserved for "
            "evaluation by {} (#98)",
            len(reserved), result.total, ", ".join(sorted(reserved_set.sets)),
        )
        self._drop_reserved_from_train_lines(job, train_manifest, reserved)
        train_manifest.write_text("\n".join(keep) + "\n", encoding="utf-8")
        (train_manifest.parent / "pages_reserved.lst").write_text(
            "\n".join(reserved) + "\n", encoding="utf-8")
        self.store.save(job)
        return train_manifest

    @staticmethod
    def _drop_reserved_from_train_lines(job: TrainJob, train_manifest: Path,
                                        reserved: list[str]) -> None:
        """Take the reserved material back out of ``train_lines`` (#256).

        ``train_lines`` is set by whichever prepare path ran, **before** the
        reservation — and its own comment says why it exists: "the step-count
        guard (#72) divides by the lines actually trained on, and counting the
        held-out ones would flatter every configuration". It did count them.
        Three producers write the field and all three funnel through here, so
        the correction is made once, at the only point that knows what was
        dropped.

        **The unit follows the manifest.** A page manifest lists pages, and a
        page holds many lines, so they are counted out of the files with
        :func:`~atr_training.prepare.transcribed_lines_of`. A line manifest
        lists *samples*, one line each, so the count is the number of entries.
        Subtracting pages from a line count — or line counts from a sample
        count — is the kind of arithmetic that produces a plausible number out
        of two different units.

        In the 0.9-split path ``train_lines`` is an estimate
        (``lines * partition``, approximate by its own comment) and stays one:
        an exact subtraction from an estimate is still closer than no
        subtraction. Clamped at zero, because a negative line count would be
        read as a sentinel somewhere downstream.
        """
        if job.progress.train_lines is None:
            return
        if train_manifest.suffix == ".jsonl":
            removed = len(reserved)          # one sample per entry
        else:
            removed = transcribed_lines_of(reserved)
        if not removed:
            # Nothing dropped, or nothing countable among what was: either way
            # the field already says what it should. This also covers the empty
            # case, so there is no second guard for it.
            return
        before = job.progress.train_lines
        job.progress.train_lines = max(0, before - removed)
        logger.info("train_lines: {} → {} after removing {} held-out line(s) (#256)",
                    before, job.progress.train_lines, removed)

    def _chunk_pages(self, spec) -> int:
        """The chunk size this run uses: the spec's ``chunk_size``, else the box's.

        ``DatasetSpec.chunk_size`` outranks ``TrainerSettings.chunk_pages`` (#25):
        a value written into the request is a decision about this run, the
        setting is the trainer's default. 0 means unchunked. The size guard
        (``hf_source.chunk_pages_for``) applies the same rule at submit.
        """
        if spec.chunk_size is not None:
            return int(spec.chunk_size)
        return int(self.settings.chunk_pages or 0)

    def _chunked(self, spec) -> bool:
        """Should this run materialize a chunk at a time?

        Three conditions, and the third is a real restriction. Chunking defers the
        train side to ``compile``, which means the validation pages cannot come
        from splitting the train stream — they have to exist before the stream is
        consumed and discarded. So chunking applies to specs with explicit
        ``eval_projects``, which is how a corpus-scale run is selected anyway. A
        spec without them falls back to materializing everything, and says so
        rather than silently ignoring the setting.
        """
        chunk_pages = self._chunk_pages(spec)
        if chunk_pages <= 0 or not self.supports_chunked_prepare:
            return False
        if not spec.eval_projects:
            logger.warning(
                "chunk_pages={} is set but this spec has no eval_projects, so the "
                "validation set can only come from splitting the train stream — "
                "materializing everything instead", chunk_pages)
            return False
        return True

    def _prepare_chunked(self, job: TrainJob, spec, paths) -> tuple[Path, Path]:
        """Materialize only the held-out side; leave the train side to ``compile``.

        Peak page-disk is what this buys: materializing the whole selection first
        costs ~6.96 TB for the 548,322-page corpus on a share with ~6.2 TB free
        (#39). Deleting pages after a full materialize saves nothing — the peak has
        already happened — so the train side is streamed, compiled and discarded a
        chunk at a time inside ``compile``, and what prepare writes here is the
        plan for doing that.
        """
        files = data_files_for(spec)
        eval_set = materialize(
            self.source.stream(spec.hf_repo, files["eval"], spec.revision),
            paths.pages, role="eval", max_pages=spec.max_pages,
            min_free_disk_gb=self.settings.min_free_disk_gb,
        )
        val_manifest = write_manifest(paths.data / "pages_val.lst",
                                      [str(p) for p in eval_set.xml_paths])

        plan = paths.data / CHUNK_PLAN_FILENAME
        plan.write_text(json.dumps({
            "hf_repo": spec.hf_repo,
            "data_files": files["train"],
            "revision": spec.revision,
            "max_pages": spec.max_pages,
            "chunk_pages": self._chunk_pages(spec),
        }, indent=2), encoding="utf-8")

        job.progress.pages_written = eval_set.pages_written
        job.progress.lines_written = eval_set.lines
        self.store.save(job)
        logger.info("prepared {} val pages; train side deferred to compile in "
                    "chunks of {}", eval_set.pages_written, self._chunk_pages(spec))
        return plan, val_manifest

    def _prepare_pages_single(self, job: TrainJob, spec, paths) -> tuple[Path, Path]:
        """Page-level materialize + split for one dataset (original behaviour)."""
        if self._chunked(spec):
            return self._prepare_chunked(job, spec, paths)
        files = data_files_for(spec)

        train_set = materialize(
            only_pages(only_projects(
                self.source.stream(spec.hf_repo, files["train"], spec.revision),
                keep_projects_for(spec)), keep_pages_for(spec)),
            paths.pages, role="train", max_pages=spec.max_pages,
            min_free_disk_gb=self.settings.min_free_disk_gb,
        )
        job.progress.pages_written = train_set.pages_written
        job.progress.lines_written = train_set.lines
        job.progress.dataset_counts = [
            DatasetCounts(
                hf_repo=spec.hf_repo,
                pages_written=train_set.pages_written,
                pages_skipped=train_set.pages_skipped,
                lines=train_set.lines,
                chars=train_set.chars,
                wide_lines=train_set.wide_lines,
                max_aspect=train_set.max_aspect,
            )
        ]
        # Held separately from lines_written, which goes on to include the eval
        # side: the step-count guard (#72) divides by the lines actually trained
        # on, and counting the held-out ones would flatter every configuration.
        job.progress.train_lines = train_set.lines

        if "eval" in files:
            eval_set = materialize(
                self.source.stream(spec.hf_repo, files["eval"], spec.revision),
                paths.pages, role="eval", max_pages=spec.max_pages,
                start_index=train_set.pages_written + train_set.pages_skipped,
                min_free_disk_gb=self.settings.min_free_disk_gb,
            )
            train_pages = [str(p) for p in train_set.xml_paths]
            val_pages = [str(p) for p in eval_set.xml_paths]
            job.progress.pages_written += eval_set.pages_written
            job.progress.lines_written += eval_set.lines
            job.progress.dataset_counts[0].pages_written += eval_set.pages_written
            job.progress.dataset_counts[0].pages_skipped += eval_set.pages_skipped
            job.progress.dataset_counts[0].lines += eval_set.lines
            job.progress.dataset_counts[0].chars += eval_set.chars
        else:
            train_pages, val_pages = split_pages(
                [str(p) for p in train_set.xml_paths], spec.partition, spec.seed
            )
            # The split is by page, so the line count follows it only
            # approximately — good enough to tell 400 steps from 5,900, which is
            # the distinction the guard exists to make.
            job.progress.train_lines = round(train_set.lines * spec.partition)
        self.store.save(job)

        train_manifest = write_manifest(paths.data / "pages_train.lst", train_pages)
        val_manifest = write_manifest(paths.data / "pages_val.lst", val_pages)
        logger.info("prepared {} train / {} val pages", len(train_pages), len(val_pages))
        return train_manifest, val_manifest

    def _prepare_lines_single(self, job: TrainJob, spec, paths) -> tuple[Path, Path]:
        """Line-level source: rows are already crops, so nothing is cropped.

        The rows are written to one pool and then split into **disjoint** train
        and validation manifests, by source page wherever the dataset records one
        (see :func:`prepare.split_line_samples`). The split is the whole point:
        evaluating on the lines you trained on returns a number that looks like a
        result and is not one.
        """
        files = granularity_files(spec)

        pool: LinePreparedSet = materialize_lines(
            only_projects(
                self.source.stream(spec.hf_repo, files["train"], spec.revision),
                keep_projects_for(spec)),
            paths.data, root=paths.corpus_root, role="pool",
            max_lines=spec.max_pages,  # reused as sample cap at line granularity
            min_free_disk_gb=self.settings.min_free_disk_gb,
        )
        assert pool.manifest_path is not None
        train_manifest, val_manifest = split_line_samples(
            pool.manifest_path, paths.data, spec.partition, spec.seed
        )

        # lines, not pages: a line-level dataset materializes no page scans, and
        # `pages_written` is published — publish_to_hub prints "Materialized from
        # that selection: N pages" onto the model card, so filling it with a line
        # count puts a false statement on the hub.
        job.progress.samples_written = pool.samples_written
        job.progress.lines_written = pool.samples_written
        job.progress.train_lines = round(pool.samples_written * spec.partition)
        job.progress.pages_written = None
        job.progress.dataset_counts = [
            DatasetCounts(
                hf_repo=spec.hf_repo,
                samples_written=pool.samples_written,
                chars=pool.chars,
            )
        ]
        self.store.save(job)

        logger.info("prepared {} line samples → {} / {}",
                    pool.samples_written, train_manifest.name, val_manifest.name)
        return train_manifest, val_manifest

    # ── the guard between prepare and the expensive part ────────────────────
    def _train_samples(self, job: TrainJob, train_artifact: Any) -> int | None:
        """How many samples one training epoch iterates over (#264).

        ``train_artifact`` is the train manifest prepare wrote, or the compiled
        training set of an adopted artefact. The default is right for every
        backend that trains on lines — kraken, TrOCR — where a sample *is* a
        line and ``train_lines`` already counts them. A backend whose sample is
        something else overrides this; None means "could not count", and the
        guard then has nothing to judge rather than a number in the wrong unit.
        """
        return job.progress.train_lines

    def _guard_convergence(self, job: TrainJob, train_artifact: Any = None) -> None:
        """Refuse a configuration that cannot converge (#72).

        Runs after ``prepare``, which is the first moment the sample count exists,
        and before ``compile`` — the issue says "before train", but compile costs
        real time and produces nothing worth having if the run is doomed.

        It divides by **samples**, not lines (#264): a page run steps once per
        batch of pages, and dividing its transcribed lines by the batch recorded
        19,161 steps an epoch for a run that took 506.

        A missing sample count is not a refusal: that would block a job for a
        reason about us rather than about the configuration.
        """
        params = job.request.params
        job.progress.train_samples = self._train_samples(job, train_artifact)
        verdict = check_convergence(
            engine=job.request.engine,
            from_scratch=not job.request.base_model,
            train_samples=job.progress.train_samples,
            effective_batch=params.effective_batch_size,
            epochs=params.epochs,
            max_steps=getattr(params, "max_steps", None),
            # kraken's `quit: early` (#171); the VLM and TrOCR params have no quit.
            early_stop_epochs=guaranteed_epochs(params.epochs, getattr(params, "quit", None),
                                                getattr(params, "min_epochs", None),
                                                getattr(params, "lag", None)),
        )
        if verdict is None:
            self.store.save(job)
            return

        job.progress.steps_per_epoch = verdict.budget.steps_per_epoch
        # What the trainer is told, as _record_step_budget writes it — not the
        # shorter guaranteed budget the verdict judged an early-stopping run by.
        job.progress.total_steps = plan_steps(
            job.progress.train_samples, params.effective_batch_size, params.epochs,
            cap=getattr(params, "max_steps", None)).total_steps
        self.store.save(job)

        if verdict.ok:
            logger.info("convergence: {} steps/epoch × {} epochs = {} steps (floor {})",
                        verdict.budget.steps_per_epoch, verdict.budget.epochs,
                        verdict.budget.total_steps, verdict.floor)
            return

        if job.request.force:
            # Deliberate smoke test. Recorded, so a CER from a run known not to
            # converge is never read as an ordinary one.
            job.convergence_override = verdict.reason
            self.store.save(job)
            logger.warning("convergence guard OVERRIDDEN by force=true: {}", verdict.reason)
            return

        raise StageFailed(verdict.reason)

    def _record_step_budget(self, job: TrainJob) -> None:
        """Rewrite the planned cost from the count compile actually wrote.

        The guard judged an estimate: before compile, a page that is later
        dropped for being too long to afford still counts. Compile knows the
        exact number, and the record should say what the trainer will do — 506
        steps an epoch, not 507. No second verdict: the decision was made on the
        estimate, and refusing a run after its corpus is built would only waste
        the build.
        """
        samples = job.progress.train_samples
        if not samples or job.progress.steps_per_epoch is None:
            return
        params = job.request.params
        budget = plan_steps(samples, params.effective_batch_size, params.epochs,
                            cap=getattr(params, "max_steps", None))
        job.progress.steps_per_epoch = budget.steps_per_epoch
        job.progress.total_steps = budget.total_steps
        self.store.save(job)

    #: How many prepared pages to sample when measuring line geometry. The
    #: statistic is a percentile over thousands of lines, so a couple of hundred
    #: pages is ample and keeps the guard well under a second.
    GEOMETRY_SAMPLE_PAGES = 200

    def _line_samples(self, job: TrainJob) -> list[tuple[float, float, int]]:
        """``(width, height, characters)`` for lines of the prepared pages.

        Reads the PageXML ``prepare`` just wrote rather than the corpus on the
        hub: what matters is the geometry of the lines *this run* will train on,
        after any dropping #90 did.
        """
        pages_dir = self.store.paths(job.id).data / "pages"
        if not pages_dir.is_dir():
            return []
        samples: list[tuple[float, float, int]] = []
        for xml in sorted(pages_dir.glob("*.xml"))[: self.GEOMETRY_SAMPLE_PAGES]:
            try:
                boxes = line_boxes(xml.read_text(encoding="utf-8", errors="replace"))
            except Exception:  # a single unreadable page must not fail the guard
                continue
            for box in boxes:
                chars = len(box.text.strip())
                if chars and box.width > 0 and box.height > 0:
                    samples.append((float(box.width), float(box.height), chars))
        return samples

    def _guard_line_geometry(self, job: TrainJob) -> None:
        """Refuse a spec that leaves CTC too few timesteps for this material (#91, S10).

        Runs after ``prepare`` for the same reason the convergence guard does:
        that is the first moment the actual lines exist, and it is before
        ``compile`` spends hours producing a dataset for a doomed configuration.

        Three cases return without judging, all of them because the spec does not
        govern the geometry:

        * **not kraken** — the VLM backend has no VGSL spec;
        * **fine-tuning** — kraken ignores ``--spec`` when ``--load`` is given, so
          the loaded network's own architecture decides, and this spec is dead
          text;
        * **no PageXML** — line-level datasets (#45) arrive as crops with no
          geometry to measure. A guard that cannot measure must not refuse.
        """
        if job.request.engine != "kraken" or job.request.base_model:
            return
        spec = getattr(job.request.params, "spec", None)
        if not spec:
            return
        samples = self._line_samples(job)
        try:
            if samples:
                measured = aspect_per_char(samples)
            elif (cached := job.progress.aspect_per_char) is not None:
                # Reused artefact (#109): the pages are long gone, but the number
                # they yielded travelled with the artefact. The VGSL spec is a
                # *train* parameter and so is not part of the cache key — a reused
                # corpus can arrive under a new spec, which is precisely when this
                # guard has something to say.
                measured = cached
                logger.info("line geometry: measured {:.3f} carried with the reused "
                            "artefact", measured)
            else:
                logger.info("line geometry: no PageXML to measure, guard skipped")
                return
            verdict = check_line_geometry(spec, measured)
        except LineGeometryError as exc:
            # An unparseable spec is ketos' business to reject, with its own error.
            logger.warning("line geometry: not checked ({})", exc)
            return

        if job.progress.aspect_per_char is None:
            job.progress.aspect_per_char = measured
            self.store.save(job)

        if verdict.severity == "ok":
            logger.info("line geometry: {}", verdict)
            return
        if verdict.severity == "warn":
            logger.warning("line geometry: {}", verdict)
            return

        if job.request.force:
            job.geometry_override = verdict.reason
            self.store.save(job)
            logger.warning("line geometry guard OVERRIDDEN by force=true: {}", verdict.reason)
            return
        raise StageFailed(verdict.reason)

    def _prepare_multi(
        self, job: TrainJob, specs: list, paths
    ) -> tuple[Path, Path]:
        """Multi-dataset materialize: one pool with per-dataset index offsets.

        Projects with ``eval_projects`` set contribute dedicated eval pages.
        Projects without eval are split page-level from their train pages.
        The seeded split uses the seed from the first dataset (conventional
        behaviour; a multi-dataset run has one seed).
        """
        all_train_xml: list[str] = []
        all_val_xml: list[str] = []
        # ``total_written`` is used for the running page count that goes into the
        # job record. ``total_consumed`` tracks every page that consumed an index —
        # written *and* skipped — so that the index space stays non-overlapping
        # across datasets and :func:`eval_subset.source_spans` can correctly
        # attribute pages to their source (#28f).
        total_written = 0
        total_consumed = 0
        total_lines_written = 0
        # Lines attributed to the train split, for the convergence guard (#72).
        # Mirrors the single-dataset path: after a seeded split ``train_lines`` is
        # the train fraction; with a dedicated eval the full line count trains.
        total_train_lines = 0
        dataset_counts: list[DatasetCounts] = []

        for spec in specs:
            files = data_files_for(spec)

            train_set = materialize(
                only_pages(only_projects(
                    self.source.stream(spec.hf_repo, files["train"], spec.revision),
                    keep_projects_for(spec)), keep_pages_for(spec)),
                paths.pages, role="train", max_pages=spec.max_pages,
                start_index=total_consumed,
                min_free_disk_gb=self.settings.min_free_disk_gb,
            )
            train_page_paths = [str(p) for p in train_set.xml_paths]

            dc = DatasetCounts(
                hf_repo=spec.hf_repo,
                pages_written=train_set.pages_written,
                pages_skipped=train_set.pages_skipped,
                lines=train_set.lines,
                chars=train_set.chars,
                wide_lines=train_set.wide_lines,
                max_aspect=train_set.max_aspect,
            )

            consumed_this_dataset = train_set.pages_written + train_set.pages_skipped

            if "eval" in files:
                # Dedicated eval pages materialised with offset after all pages
                # consumed from this dataset's train side so far, keeping the two
                # roles' index ranges adjacent and non-overlapping.
                eval_start = total_consumed + train_set.pages_skipped
                eval_set = materialize(
                    self.source.stream(spec.hf_repo, files["eval"], spec.revision),
                    paths.pages, role="eval", max_pages=spec.max_pages,
                    start_index=eval_start,
                    min_free_disk_gb=self.settings.min_free_disk_gb,
                )
                all_train_xml.extend(train_page_paths)
                all_val_xml.extend(str(p) for p in eval_set.xml_paths)
                dc.pages_written += eval_set.pages_written
                dc.pages_skipped += eval_set.pages_skipped
                dc.lines += eval_set.lines
                dc.chars += eval_set.chars
                total_written += train_set.pages_written + eval_set.pages_written
                total_consumed += consumed_this_dataset + (
                    eval_set.pages_written + eval_set.pages_skipped
                )
                total_train_lines += train_set.lines
            else:
                # No eval projects: split train pages into train/val.
                subset_train, subset_val = split_pages(
                    train_page_paths, spec.partition, spec.seed
                )
                all_train_xml.extend(subset_train)
                all_val_xml.extend(subset_val)
                total_written += train_set.pages_written
                total_consumed += consumed_this_dataset
                # An estimate, and knowingly so: `split_pages` divides PAGES, not
                # lines, so the train share of the lines is only proportional on
                # average. The guard it feeds (#72) asks whether a run is orders
                # of magnitude too small, and that question survives the error.
                total_train_lines += round(train_set.lines * spec.partition)

            total_lines_written += train_set.lines
            dataset_counts.append(dc)

        if not all_train_xml:
            raise DatasetSelectionError(
                f"multi-dataset run: no usable pages found across {len(specs)} datasets"
            )

        job.progress.pages_written = total_written
        job.progress.lines_written = total_lines_written
        job.progress.train_lines = total_train_lines
        job.progress.dataset_counts = dataset_counts
        self.store.save(job)

        train_manifest = write_manifest(paths.data / "pages_train.lst", all_train_xml)
        val_manifest = write_manifest(paths.data / "pages_val.lst", all_val_xml)
        logger.info(
            "prepared {} train / {} val pages across {} datasets",
            len(all_train_xml), len(all_val_xml), len(specs)
        )
        return train_manifest, val_manifest

    # ── benchmarks (#124) ───────────────────────────────────────────────────
    def _benchmark_pages(self, job: TrainJob, benchmark) -> tuple[Path, int]:
        """Materialise one benchmark project's pages, and name the manifest.

        In the base class because it is the same work for every backend: the
        difference is what each makes of the pages — a JSONL of crops for the VLM
        evaluator, a compiled arrow for ``ketos test``. It lived in the VLM runner
        until kraken needed it too (#124), and a second private copy would have
        measured a second pipeline.

        Idempotent: a manifest that is already there is returned as it stands, so
        a resumed job does not re-download a benchmark it already has.
        """
        from atr_training.prepare import materialize
        from atr_training.preflight import PreflightError

        paths = self.store.paths(job.id)
        manifest_path = paths.data / f"pages_benchmark_{benchmark.project}.lst"
        if manifest_path.is_file():
            pages = read_manifest(manifest_path)
            return manifest_path, len(pages)

        # The revision of the request's own entry for this repo, when it has one:
        # a benchmark pinned to a different revision than the corpus would be a
        # different dataset wearing the same name.
        known = next((d for d in job.request.datasets
                      if d.hf_repo == benchmark.hf_repo), None)
        spec = DatasetSpec(hf_repo=benchmark.hf_repo, split=benchmark.split,
                           train_projects=[benchmark.project],
                           revision=known.revision if known else None)
        label = f"{benchmark.hf_repo}/{benchmark.project}"
        try:
            prepared = materialize(
                self.source.stream(spec.hf_repo, data_files_for(spec)["train"],
                                   spec.revision),
                paths.data / "benchmarks" / benchmark.project, role="eval",
                min_free_disk_gb=self.settings.min_free_disk_gb)
        except PreflightError as exc:
            # materialize says "role eval", which is also what the corpus's own
            # validation pages are called. Name the benchmark, or the message
            # sends the reader to the wrong half of the run.
            raise StageFailed(f"benchmark {label} produced no pages: {exc}") from exc
        if not prepared.pages_written:
            raise StageFailed(
                f"benchmark {label} produced no pages: {prepared.pages_skipped} "
                "page(s) were read and every one was skipped.")

        write_manifest(manifest_path, [str(path) for path in prepared.xml_paths])
        return manifest_path, prepared.pages_written

    def _refuse_contaminated_benchmark(self, job: TrainJob, benchmark) -> None:
        """Do not score a benchmark whose documents the model trained on (#23).

        ``BenchmarkSpec`` claimed the held-out registration took care of this. It
        does not: ``_reserve_eval_documents`` drops only the ``docId``s written
        into ``config/heldout_eval_documents.json`` by hand, and a benchmark named
        in the request never reaches that file. So the evaluation ran
        unconditionally and ``measured_on`` was set regardless — and a CER
        measured on documents the model trained on is not an error rate but a
        feat of memory, printed first on the model card.

        **Documents, not pages.** Pages of one manuscript share a hand, ink and
        layout, so an overlap at page level would already have leaked the hand.
        The unit is the Transkribus ``docId``, resolved by
        :func:`atr_training.heldout.document_of` — the one place in the repo that
        takes a materialised page name apart, and not re-implemented here.

        **A name it cannot resolve is not a clean bill.** ``document_of`` returns
        None for a line crop and for any naming scheme it does not know. Where
        nothing on either side resolves, the check is skipped and **says so**: a
        guard that reports green on an unfamiliar format is worse than no guard,
        because the number then carries a reassurance nobody checked.

        Refusing rather than downgrading is deliberate. The alternative — score
        it, leave ``measured_on`` unset — puts a contaminated CER in
        ``benchmark_cer`` where the next reader takes it for a held-out number.
        """
        from atr_training.heldout import document_of

        paths = self.store.paths(job.id)
        bench_manifest = paths.data / f"pages_benchmark_{benchmark.project}.lst"
        train_manifest = paths.data / "pages_train.lst"
        label = f"{benchmark.hf_repo}/{benchmark.project}"

        if not bench_manifest.is_file() or not train_manifest.is_file():
            logger.warning(
                "benchmark {}: cannot check for training overlap — {} is missing; "
                "the score is reported without that check",
                label,
                bench_manifest.name if not bench_manifest.is_file() else train_manifest.name)
            return

        bench_pages = read_manifest(bench_manifest)
        train_pages = read_manifest(train_manifest)
        bench_docs = {d for d in map(document_of, bench_pages) if d}
        train_docs = {d for d in map(document_of, train_pages) if d}

        if not bench_docs or not train_docs:
            unresolved = "benchmark" if not bench_docs else "training"
            logger.warning(
                "benchmark {}: no document id could be read from the {} manifest "
                "({} of {} benchmark pages, {} of {} training pages resolved) — "
                "the overlap check is SKIPPED, and the score below is not known to "
                "be held out",
                label, unresolved, len(bench_docs), len(bench_pages),
                len(train_docs), len(train_pages))
            return

        shared = sorted(bench_docs & train_docs)
        if shared:
            named = ", ".join(shared[:5])
            more = f" and {len(shared) - 5} more" if len(shared) > 5 else ""
            raise StageFailed(
                f"benchmark {label} shares {len(shared)} document(s) with the "
                f"training set: {named}{more}. A CER measured there is a memory "
                "test, not an error rate, so it is not measured at all. Remove "
                "those documents from the training corpus, or name a benchmark "
                "that does not overlap it.")

        logger.info("benchmark {}: {} document(s) against {} in training, no overlap",
                    label, len(bench_docs), len(train_docs))

    # ── the stages a backend supplies ───────────────────────────────────────
    @abstractmethod
    def _compile(self, job: TrainJob, pages_train: Path, pages_val: Path,
                 record: StageRecord) -> tuple[Any, Any]:
        """Materialized pages → whatever this backend's trainer consumes.

        Returns the train and validation artifacts, which are handed straight to
        :meth:`_train` and :meth:`_test`.
        """

    @abstractmethod
    def _train(self, job: TrainJob, train_artifact: Any, val_artifact: Any,
               record: StageRecord) -> Path:
        """Run the training command. Returns the weights/adapter it produced.

        Must raise :class:`StageFailed` when the command exits 0 without producing
        anything — an exit code alone is not evidence of a trained model.
        """

    @abstractmethod
    def _test(self, job: TrainJob, model_artifact: Path, val_artifact: Any,
              record: StageRecord) -> Metrics:
        """Score the trained model. Must raise unless it can report a CER."""

    @abstractmethod
    def _register(self, job: TrainJob, model_artifact: Path, metrics: Metrics) -> Path:
        """Copy the model out of the job's scratch and register it in the shared
        registry (:meth:`_write_registration`), ``enabled: false`` until something
        has actually served it."""

    def _curated_clash(self, model_id: str) -> str | None:
        """Why ``model_id`` cannot be a trained registration, or None.

        The gateway skips ``trained/<id>.yaml`` when the id is curated
        (serving ``shared_registry._trained``), and its promotion gate resolves
        that id to the CURATED spec — so a gate on it passes on someone else's
        weights, and ``set_enabled`` flips a file nobody reads. Reproduced
        against the gateway's app in the #14 review: the engine was handed the
        curated Zenodo DOI and the job said ``promoted``. The overlay's merge()
        used to refuse this; nothing here did once it was gone.

        An unreadable curated file is not a reason to fail a run: the check is
        skipped, and the log says so.
        """
        try:
            curated = load_shared_registry(self.settings.models_config)
        except RegistryUnavailable as exc:
            logger.warning("could not check {} against the curated registry, going ahead: {}",
                           model_id, exc)
            return None
        if curated.get(model_id) is None:
            return None
        return (f"{model_id!r} is a curated id in {curated.path}, and the gateway skips a "
                f"trained/{model_id}.yaml that shadows one — it could never be told apart "
                "from the curated model's weights")

    def _before_register(self, job: TrainJob, model_artifact: Path) -> None:
        """What must hold before ``_register`` touches ``<trained_root>/<id>``.

        Both refusals happen before a byte is copied, so the message can say
        truthfully that nothing changed on the share.

        * A **curated id** (see :meth:`_curated_clash`). Submit refuses it too;
          this is for a curated list that changed while the job ran.
        * A **registration that is already there** is disabled first. Resubmitting
          a finished model_id is allowed, ``_register`` replaces the weights in
          place, and the registration is rewritten last — so if that last write
          failed, an ``enabled: true`` left by an earlier promotion would go on
          advertising weights that never passed the gate. If it cannot be
          disabled, the weights are not replaced.
        """
        model_id = job.request.model_id
        root = self.settings.registry_root
        untouched = self._refuse_curated(job, model_artifact)
        try:
            current = read_registration(root, model_id)
            if current is not None and current.enabled:
                set_enabled(root, model_id, False)
                logger.warning("{} was registered and enabled; disabled it before replacing "
                               "its weights, the gate re-enables it", model_id)
        except RegistrationError as exc:
            raise StageFailed(
                f"{model_id} is already registered, and that registration could not be read "
                f"or disabled before its weights are replaced: {exc}\n{untouched} Fix or "
                f"remove {exc.path}, then resubmit.") from exc

    def _refuse_curated(self, job: TrainJob, model_artifact: Path) -> str:
        """Fail on a curated id; return the "nothing changed" sentence otherwise.

        Read-only, so it is also the whole of :meth:`_before_register` on a Slurm
        job, which may look at the registry but never write it (#17).
        """
        root = self.settings.registry_root
        untouched = (f"Nothing was copied or registered. The trained weights are still at "
                     f"{model_artifact} (until DELETE /jobs/{job.id}).")
        clash = self._curated_clash(job.request.model_id)
        if clash is not None:
            raise StageFailed(
                f"{clash}. {untouched} To keep them, copy them to a directory named after "
                f"a new model_id under {self.settings.trained_root} and register that id by "
                f"hand (python -m atr_training.registration --root {root}).")
        return untouched

    def _enabled_weights_clash(self, model_id: str) -> str | None:
        """Why a Slurm job may not write ``<trained_root>/<model_id>`` — or ``None``.

        A Slurm job never writes the registry (#17): not the disable before its
        weights are replaced, not the registration, not the gate's enable. So if
        ``model_id`` is registered **and enabled** with its ``local_path`` inside
        the directory this job writes to, the job would swap the weights under an
        enable the gate gave to other weights. On the service path the same state
        is prevented by disabling first (:meth:`_before_register`); on Slurm the
        only safe answer is not to write (#41).

        Read-only. An unreadable registration raises :class:`StageFailed` — the
        weights under it cannot be judged safe to replace.
        """
        root = self.settings.registry_root
        try:
            current = read_registration(root, model_id)
        except RegistrationError as exc:
            raise StageFailed(
                f"{model_id} is already registered, and that registration could not be "
                f"read: {exc}. Fix or remove {exc.path}, then resubmit.") from exc
        if current is None or not current.enabled or not current.local_path:
            return None
        target = self.settings.trained_root / model_id
        if not Path(current.local_path).is_relative_to(target):
            return None
        return (f"{model_id} is registered and enabled with local_path "
                f"{current.local_path}, inside {target}, where this Slurm job writes. "
                "A Slurm job cannot disable a registration before replacing its weights "
                "(#17), so the served model would change under an enable the gate never "
                "gave these weights (#41). Train under a new model_id, or disable the "
                "registration first")

    def _guard_slurm_retrain(self, job: TrainJob) -> None:
        """Refuse, before any stage, a Slurm retrain onto enabled weights (#41).

        Checked up front because the condition is known before training starts.
        Checking it only at register would let a UBELIX job train for hours and
        then be turned away — the weights kept, the GPU time lost.
        :meth:`_finish` checks again, for a registration enabled while this job
        ran.
        """
        if not self._slurm_job_id:
            return
        clash = self._enabled_weights_clash(job.request.model_id)
        if clash:
            raise StageFailed(f"{clash}. Refused before training: nothing was trained.")

    def _guard_slurm_host(self, job: TrainJob) -> None:
        """Refuse a service host's job that finds itself inside a Slurm job.

        ``SLURM_JOB_ID`` is what switches the register stage to leave the registry
        alone (#17). On a job that belongs to asteraix or idhefix it can only be a
        leak — a trainer started from inside an allocation — and following it
        would train for hours and then never register. A record without a host
        passes here: who it belongs to is the store's ``legacy_host`` — ``ubelix``
        on the scratch store, ``idhefix`` (``LEGACY_JOB_HOST``) on the shared one,
        where every host-less record came from the old trainer (#15) — and that
        answer is read through :meth:`JobStore.host_of`, not guessed here.
        """
        slurm = self._slurm_job_id
        if slurm and job.host and job.host != SLURM_HOST:
            raise StageFailed(
                f"SLURM_JOB_ID={slurm} is set, but job {job.id} belongs to host {job.host!r}, "
                f"not {SLURM_HOST!r}. A Slurm job never registers its model (#17), so this "
                "run would train and then leave the registry alone. Unset SLURM_JOB_ID in "
                "the trainer's environment, or submit the job to UBELIX.")

    @staticmethod
    def _describe(job: TrainJob, metrics: "Metrics | None") -> str:
        """The one-line ``description`` a registration carries (#151).

        From the job record alone: the request names the corpora and the base,
        ``progress.dataset_counts`` says how much of each arrived, the params
        say the granularity, and *metrics* is what the test stage measured.
        """
        counts = {c.hf_repo: c for c in job.progress.dataset_counts}
        corpora = []
        for dataset in job.request.datasets:
            count = counts.get(dataset.hf_repo)
            corpora.append(CorpusCount(
                hf_repo=dataset.hf_repo,
                projects=None if dataset.all_projects else len(dataset.train_projects),
                pages=None if count is None else count.pages_written,
                lines=None if count is None else count.lines,
            ))
        granularity = getattr(job.request.params, "granularity", None) \
            or job.request.datasets[0].granularity
        return describe_training(
            engine=job.request.engine, base_model=job.request.base_model,
            corpora=corpora, granularity=granularity,
            cer=None if metrics is None else metrics.cer)

    @classmethod
    def _asteraix_view(cls, path: Path) -> str:
        """A path on the research share as asteraix spells it (#441).

        ``/storage/research/wbkolleg_dh_1/…`` (UBELIX) is ``/mnt/wbkolleg_dh_1/…``
        (asteraix, idhefix). Anything else — a redirected target, a test — comes
        back unchanged, so a note never spells a path the machine that reads it
        cannot open.
        """
        text = str(path)
        return ASTERAI_SHARE_PREFIX + text[len(UBELIX_SHARE_PREFIX):] \
            if text.startswith(UBELIX_SHARE_PREFIX) else text

    @staticmethod
    def _tree_fingerprint(root: Path) -> dict[str, int]:
        """Every regular file under root as ``{relative path: size in bytes}``.

        The comparison a share copy verifies with (#441): a copy is what the
        source's file list and sizes say it is — nothing more checked, nothing
        less.
        """
        return {str(path.relative_to(root)): path.stat().st_size
                for path in sorted(root.rglob("*")) if path.is_file()}

    def _stage_weights_on_share(self, job: TrainJob, weights_dir: Path) -> Path | None:
        """Copy a Slurm job's weights to the research share and verify the copy (#441).

        The copy goes to ``<ubelix_share_trained>/<model_id>/``, file by file
        with ``copyfile`` — the CIFS rule the registry copy lives by, since a
        ``copy2`` replicates mode and mtime and EPERMs on files that are not
        ours. A stale copy of the same model id is removed first, exactly as the
        engines remove a stale ``trained_root/<id>``: a mixed directory is worse
        than none. The file list and sizes of both sides are compared
        afterwards, and a mismatch fails the stage: the scratch weights are
        untouched, and the error names what differs.

        Returns the copy as seen from this host — or None when the target is
        unreachable or unwritable. That does **not** fail the job: the weights
        are still on scratch until the 30-day purge, and a run whose training
        and test both succeeded is not failed for a share that will come back
        (the rule #17 set for the registry). The caller writes the warning the
        record carries in that case.
        """
        target = self.settings.ubelix_share_trained / job.request.model_id
        try:
            if target.exists():
                shutil.rmtree(target)
            target.mkdir(parents=True)
        except OSError as exc:
            logger.warning(
                "register: the share target {} is unreachable or not writable "
                "({}); the weights stay on scratch and the record carries the "
                "warning (#441)", target, exc)
            return None
        try:
            for source in sorted(weights_dir.rglob("*")):
                if not source.is_file():
                    continue
                destination = target / source.relative_to(weights_dir)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)
        except OSError as exc:
            logger.warning(
                "register: the share copy of {} to {} failed ({}); the weights "
                "stay on scratch and the record carries the warning (#441)",
                weights_dir, target, exc)
            return None
        source_tree = self._tree_fingerprint(weights_dir)
        target_tree = self._tree_fingerprint(target)
        missing = sorted(set(source_tree) - set(target_tree))
        extra = sorted(set(target_tree) - set(source_tree))
        resized = sorted(key for key in set(source_tree) & set(target_tree)
                         if source_tree[key] != target_tree[key])
        if missing or extra or resized:
            details = []
            if missing:
                details.append("missing: " + ", ".join(missing[:5])
                               + (" …" if len(missing) > 5 else ""))
            if extra:
                details.append("extra: " + ", ".join(extra[:5])
                               + (" …" if len(extra) > 5 else ""))
            if resized:
                details.append("size differs: " + ", ".join(resized[:5])
                               + (" …" if len(resized) > 5 else ""))
            raise StageFailed(
                f"the share copy of the weights to {target} does not match the "
                f"source {weights_dir}: " + "; ".join(details) + " — the scratch "
                "weights are untouched, and neither copy should be registered "
                "until the mismatch is understood (#441)")
        return target

    def _write_registration(self, job: TrainJob, spec: dict[str, Any],
                            weights_dir: Path, metrics: "Metrics | None" = None) -> Path | None:
        """Write ``trained/<id>.yaml``; a failure fails the job, and says so usefully.

        ``description`` is filled in here from the job when the runner did not
        write one (#151): every trained model then says in ``/models`` what it
        is, the way every curated one does.

        Called last in ``_register``, after the weights and ``metadata.json``
        are in place — so the weights survive the startup cleanup, which removes
        only directories without ``metadata.json``.

        Failing is the point (#14). From the split until this issue, every
        registration went into a file the gateway never read, and the job still
        read ``completed``. A job whose model nobody can serve is not complete.
        But the expensive half — up to a day of GPU — did succeed, so the message
        says where it is and how to finish by hand instead of suggesting a rerun.
        """
        root = self.settings.registry_root
        spec.setdefault("description", self._describe(job, metrics))
        # What the base needs at launch (#357), before either way out: the file
        # written here and the hand registration a Slurm job prints both carry it.
        for field, value in vllm_launch_defaults(spec.get("engine"),
                                                 spec.get("base_model")).items():
            spec.setdefault(field, value)
        # Before the write, so a failed job's record points at the weights too.
        job.model_path = spec.get("local_path") or str(weights_dir)
        slurm_job = self._slurm_job_id
        if slurm_job:
            # The record names the weights on scratch either way (#441): it is
            # what deadlines() tracks against the 30-day purge.
            job.model_path = str(weights_dir)
            # A Slurm job never writes the registry (#17). Its weights sit on
            # UBELIX scratch, a path idhefix cannot open, and the registry's
            # /mnt path does not exist there — so trying would fail a run whose
            # training and test both succeeded. asteraix registers after the job
            # ends. The copy to the share is the job's own since #441: the note
            # points at the copy under the /mnt spelling asteraix opens, and
            # when it did not happen, at the scratch path — with a warning.
            share_copy = self._stage_weights_on_share(job, weights_dir)
            if share_copy is not None:
                job.model_path_share = str(share_copy)
                copy_spec = dict(spec)
                copy_spec["local_path"] = self._asteraix_view(share_copy)
                job.registration = (
                    f"not registered: this ran as Slurm job {slurm_job}, and a Slurm job "
                    "never writes the registry (#17). The weights and metadata.json are at "
                    f"{weights_dir}; this job copied them to {share_copy} and verified "
                    "the copy — file list and sizes, #441. To serve them: register that "
                    "copy on asteraix, where it is " + self._asteraix_view(share_copy)
                    + ":\n" + manual_registration(root, copy_spec))
            else:
                job.registration = (
                    f"not registered: this ran as Slurm job {slurm_job}, and a Slurm job "
                    "never writes the registry (#17). WARNING (#441): the automatic "
                    "copy of the weights to the share did not happen — the configured "
                    "target "
                    f"{self.settings.ubelix_share_trained / job.request.model_id} was "
                    "unreachable or not writable — so the weights survive only until "
                    "the 30-day scratch purge, and deadlines() lists this run as "
                    "unsecured until a copy exists. The weights and metadata.json are "
                    f"at {weights_dir}. To serve them: copy that directory to the share "
                    "by hand, then register it there with local_path naming the copy:\n"
                    + manual_registration(root, spec))
                job.error_hint = (
                    "the share copy of the weights did not happen: the target was "
                    "unreachable or not writable; the weights survive only until "
                    "the 30-day scratch purge — see the registration note (#441)")
                logger.warning(
                    "register: the share copy of {} did not happen either (#441) "
                    "— the record carries the warning", weights_dir)
            logger.warning("register: skipped the registry — Slurm job {} (#17)", slurm_job)
            return None
        where = (f"Its weights are already at {weights_dir} (with metadata.json) — nothing "
                 "needs retraining.")
        elsewhere = _not_beside_the_registry(weights_dir, root)
        if elsewhere is not None:
            # trained_root defaults to ~/atr-cache/trained. A trainer without
            # ATR_TRAIN_TRAINED_ROOT would register a local_path idhefix cannot
            # open; the gateway logs it and serves the id anyway, merge_loras.py
            # finds no adapter, and the job read `completed` — #14's silent
            # failure with one more step.
            raise StageFailed(
                f"the model is trained but NOT registered: {elsewhere}, so the gateway "
                f"could not open them.\n{where} Move them to a directory on the share, then "
                "register by hand with local_path naming the new place:\n"
                + manual_registration(root, spec))
        try:
            written = write_registration(root, spec)
        except RegistrationError as exc:
            previous = _previous_registration(root, spec.get("id", ""))
            raise StageFailed(
                f"the model is trained but NOT registered: {exc}\n{where}{previous} Once the "
                "registry is writable, register it by hand:\n"
                + manual_registration(root, spec)
            ) from exc
        job.registration = f"registered: {written}"
        return written

    def _maybe_publish(self, job: TrainJob, model_path: Path) -> str:
        """Publish to the Hub when the score clears the threshold (#88).

        The decision is in ``training.autopublish``; this only carries it out.
        Returns what happened, in words, because the job record is where anyone
        will look for why a model is or is not on the hub.

        Private, always. ``publish.py`` refuses a model without ``metadata.json``
        and invents no licence, and automation gets less latitude than the human
        running ``scripts/publish_to_hub.py``, not more.
        """
        from atr_training.autopublish import decide

        accuracy = job.metrics.char_accuracy if job.metrics else None
        verdict = decide(accuracy, self.settings.auto_publish_min_accuracy,
                         self.settings.auto_publish_org)
        logger.info("auto-publish: {}", verdict)
        if not verdict.publish:
            return str(verdict)

        from atr_training.publish import (
            HubUploader, plan, publish_one, scan_trained,
        )

        scan = scan_trained(Path(self.settings.trained_root))
        wanted = [m for m in scan.models if m.model_id == job.request.model_id]
        if not wanted:
            return (f"not published: {job.request.model_id} is not in "
                    f"{self.settings.trained_root} after register")
        publications = plan(wanted, org=verdict.org, private=verdict.private)
        result = publish_one(publications[0], HubUploader())
        logger.info("auto-publish: {} -> {}", result.status, result.url or result.detail)
        return f"{result.status}: {result.url or result.detail}"

    def _promote(self, job: TrainJob, model_artifact: Path) -> PromotionResult:
        """The promotion gate (#36): prove the box can serve this, then advertise it.

        The default refuses, because "we did not check" must never read as "it
        works" — a backend that can be served says so by overriding this. The
        outcome never fails the job: the model trained and is registered; whether
        the serving side can run it today is a different fact, and one that
        ``/models`` reflects by staying quiet.
        """
        return PromotionResult(
            False, f"the {self.engine} backend has no promotion gate; the model stays "
                   "registered but disabled"
        )

    # ── reusing a compiled corpus (#109) ────────────────────────────────────
    #: Subdirectory to store a cacheable artefact under, when the backend's own
    #: files resolve against a root one level above them. None stores the files
    #: at the top of the entry, which is what kraken's arrows want.
    ARTEFACT_INNER: str | None = None
    #: Whether a job that is going to store its corpus may build it on the
    #: cache's disk in the first place (#309), so the store is a rename. Only a
    #: backend whose whole ``data/`` becomes the entry can: the VLM backend.
    #: kraken stores a list of arrows and already moves them.
    BUILD_IN_CACHE: bool = False

    def _cache(self) -> ArtefactCache | None:
        """The artefact cache, or None when this box has it switched off."""
        if not getattr(self.settings, "artefact_cache", False):
            return None
        budget = getattr(self.settings, "artefact_cache_max_gb", 0) or 0
        return ArtefactCache(self.settings.artefact_cache_root,
                             max_bytes=int(budget * 1e9) if budget > 0 else None)

    def _store_cache(self, job: TrainJob) -> ArtefactCache | None:
        """The cache to **write** to, or None when this run does not store (#22).

        Separate from :meth:`_cache` because the request's switch is about
        paying, not about reading. A run that says ``artefact_cache: false``
        still *reuses* an entry that is already there — refusing that would make
        it recompile a corpus somebody else already built, which costs more than
        the storing it was trying to avoid. What it declines is producing one:
        for ``qwen3vl-german-xix-v2`` that was 14 of the job's 16.5 hours, for a
        copy nothing has ever read.

        Unset means the box decides, which is what every request written before
        this field says.
        """
        wanted = getattr(job.request, "artefact_cache", None)
        if wanted is False:
            logger.info("job {}: artefact cache off for this run — the compiled "
                        "corpus will not be stored", job.id)
            return None
        cache = self._cache()
        if cache is None and wanted is True:
            logger.warning("job {}: asked for the artefact cache, but this box has "
                           "it switched off; nothing will be stored", job.id)
        return cache

    def _begin_local_build(self, job: TrainJob) -> None:
        """Build this job's corpus on the cache's disk, if that is where it will end up (#309).

        On asteraix the job directory is on the CIFS share and the cache on the
        local NVMe, so storing a corpus built in the job directory is a copy
        across the wire, one file at a time: 2 h 45 for the 979,596 files of the
        #238 line corpus, and the corpus then sits on both disks. Built in
        ``<cache>/.building/<job>/data`` instead, prepare and compile write to
        local disk, the store is one rename, and nothing is left twice.

        Never fails the job. Every condition that is not met leaves it building
        in the job directory as before, and says which:

        * the backend's entry is its whole ``data/`` (:attr:`BUILD_IN_CACHE`),
          and the runner's store knows where builds go;
        * this run stores at all, and the backend has a key for it;
        * job directory and cache are on **different** filesystems. On one
          filesystem (UBELIX ``/scratch``) the store already hard-links, and a
          job directory without its pages is a loss there, not a saving;
        * the job directory holds no corpus yet. A job re-entering ``compiling``
          (#72) continues where its pages are, and splitting a corpus across
          two disks would make it two half-corpora;
        * the cache's disk has room for one entry the size of the budget. A
          compile that fills the system disk fails hours in; one that is sent
          to the share is only slower.
        """
        build = self.store.build_dir(job.id)
        if not self.BUILD_IN_CACHE or build is None:
            return
        if build.is_dir():
            logger.info("job {}: continuing the local build in {}", job.id, build)
            return
        cache = self._store_cache(job)
        if cache is None or self._cache_key(job) is None:
            return
        try:
            cache.root.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.info("job {}: building in the job directory — the cache root "
                        "cannot be created ({})", job.id, exc)
            return
        if _filesystem_of(self.store.root) == _filesystem_of(cache.root):
            return
        data = self.store.paths(job.id).data
        if data.is_dir() and any(c.name != "pages" or any(c.iterdir())
                                 for c in data.iterdir()):
            logger.info("job {}: building in the job directory, which already "
                        "holds part of this corpus", job.id)
            return
        need_gb = max(getattr(self.settings, "artefact_cache_max_gb", 0) or 0,
                      self.settings.min_free_disk_gb)
        free_gb = shutil.disk_usage(cache.root).free / 1e9
        if free_gb < need_gb:
            logger.warning(
                "job {}: building in the job directory — {:.0f} GB free on the "
                "cache's disk, {:.0f} GB wanted for a local build; the store "
                "will be a copy", job.id, free_gb, need_gb)
            return
        try:
            (build / "data" / "pages").mkdir(parents=True)
        except OSError as exc:
            logger.info("job {}: building in the job directory — {} cannot be "
                        "created ({})", job.id, build, exc)
            shutil.rmtree(build, ignore_errors=True)
            return
        logger.info("job {}: building the corpus in {} ({:.0f} GB free), to be "
                    "stored by a rename", job.id, build, free_gb)

    def _drop_local_build(self, job: TrainJob) -> None:
        """Remove this job's local build. Never fails the job.

        Only on a terminal state: a corpus a preempted job will come back for
        must stay. After a successful store there is nothing left to remove.
        """
        build = self.store.build_dir(job.id)
        if build is None or not build.is_dir():
            return
        logger.info("job {} ended {}: removing its local build {}", job.id,
                    job.status, build)
        shutil.rmtree(build, ignore_errors=True)

    def _resume_artifacts(self, job: TrainJob) -> tuple[Any, Any] | None:
        """The artefacts a requeued job should carry on training against.

        The default is the content-addressed lookup: the same key the job's own
        compile used, so what comes back is the corpus this run started with and
        not a recompiled one — which is what the refusal in :meth:`execute`
        exists to protect. A backend that can answer from the job directory
        overrides this and falls back here; the VLM backend does both, because a
        run that adopted a cached corpus has nothing in its own directory to
        resume from (#100). When neither has it, this returns None and the job is
        refused rather than silently restarted.
        """
        return self._reuse_artefact(job)

    def _cache_key(self, job: TrainJob):
        """The content key for this job's compiled corpus, or None to not cache.

        None is the default and means "this backend does not reuse artefacts",
        not "caching is off". A backend may only override this if what its
        ``_compile`` writes is *relocatable*. The VLM backend's samples were not,
        until #117 gave the trainer an explicit ``--data-root``: they have named
        ``data/pages/<file>.jpg`` relative to that root ever since, and the whole
        of ``data/`` moves as a unit, so it overrides this (see its ``_cache_key``).
        """
        return None

    def _adopt_cached(self, job: TrainJob, entry) -> tuple[Any, Any]:
        """Turn a cache entry back into the artefacts ``_train`` expects."""
        raise NotImplementedError

    def _cacheable(self, job: TrainJob, train_artifact: Any,
                   val_artifact: Any) -> Path | None:
        """The directory to store, or None if this run produced nothing reusable."""
        return None

    def _reuse_artefact(self, job: TrainJob) -> tuple[Any, Any] | None:
        """Try to skip prepare and compile entirely. Never fails the job.

        A cache is an optimisation; every way it can go wrong has to end in
        "compile it then", because a run that fails because of the cache is
        strictly worse than one that was slow.
        """
        cache = self._cache()
        key = self._cache_key(job) if cache else None
        if cache is None or key is None:
            return None
        try:
            # With the job id: an entry this job claimed in an earlier stage is
            # served past the expiry deadline, and only to this job (#96).
            entry, why = cache.lookup(key, for_job=job.id)
        except OSError as exc:
            logger.warning("artefact cache unreadable ({}), compiling", exc)
            return None
        if entry is None:
            logger.info("artefact cache: {} — compiling {}", why, key)
            return None

        try:
            artefacts = self._adopt_cached(job, entry)
        except (OSError, StageFailed) as exc:
            logger.warning("artefact cache: {} could not be adopted ({}), compiling",
                           entry.key[:12], exc)
            return None

        # The counts the guards read cannot be recomputed — the pages are gone.
        payload = dict(entry.payload or {})
        counts = payload.pop("dataset_counts", None)
        for field, value in payload.items():
            if hasattr(job.progress, field):
                setattr(job.progress, field, value)
        if counts:
            job.progress.dataset_counts = [DatasetCounts.model_validate(c) for c in counts]
        # Say where the reservation count came from, rather than letting a number
        # this job never measured read like one it did (#119). An artefact built
        # under a different held-out registry has a different cache key and is
        # never adopted, so the corpus really is clean — but only this line makes
        # the job record able to say so.
        if payload.get("reserved_pages") is not None:
            job.progress.reserved_pages_source = (
                f"artefact {entry.key[:12]} built by "
                f"{payload.get('job_id') or entry.job_id}")
        job.progress.artefact = (
            f"{entry.key[:12]} reused, built by "
            f"{entry.payload.get('job_id') or entry.job_id}")
        self.store.save(job)
        # This job now depends on the entry: it is training against the corpus
        # where it lies, and on the two-stage path it will come back for it in a
        # fresh process, days later. The claim is what survives that wait (#96).
        cache.claim(key, job.id)
        logger.info("artefact cache HIT {} ({}) — skipping prepare and compile",
                    entry.key[:12], why)
        return artefacts

    def _release_artefact(self, job: TrainJob) -> None:
        """Drop this job's claim on a cached corpus. Never fails the job.

        On a terminal state only: a job left in ``training`` by
        ``--stop-after compile``, or requeued after a preemption, is exactly the
        one whose claim has to hold.
        """
        try:
            self._drop_local_build(job)
        except OSError as exc:      # pragma: no cover - rmtree ignores errors
            logger.warning("job {}: local build not removed ({})", job.id, exc)
        cache = self._cache()
        key = self._cache_key(job) if cache else None
        if cache is None or key is None:
            return
        cache.release(key, job.id)

    def _store_artefact(self, job: TrainJob, train_artifact: Any,
                        val_artifact: Any) -> tuple[Any, Any]:
        """Offer what compile just built to the cache. Never fails the job.

        Returns the artefacts to train on. They change: the store **moves** the
        files rather than copying them — duplicating 41 GB to cache 41 GB is not
        an optimisation — so what train reads afterwards lives in the cache, and
        the backend rebinds to it through the same :meth:`_adopt_cached` a later
        job would use. One path, exercised on the run that fills the cache as well
        as on the runs that hit it.

        Every failure here returns the original artefacts untouched. A cache is an
        optimisation, and a run that fails because of one is strictly worse than a
        run that was slow.
        """
        cache = self._store_cache(job)
        key = self._cache_key(job) if cache else None
        if cache is None or key is None:
            return train_artifact, val_artifact
        try:
            source = self._cacheable(job, train_artifact, val_artifact)
            if source is None:
                return train_artifact, val_artifact
            # A corpus built on the cache's disk (#309) is moved: one rename, and
            # the job then reads it from the entry like any job that adopted it.
            build = self.store.build_dir(job.id)
            local = (build is not None and isinstance(source, (str, Path))
                     and Path(source).parent == build)
            if local:
                adopted = self._adopt_existing_instead(job, cache, key, build)
                if adopted is not None:
                    return adopted
            # Move, not copy, when the source is a flat file list (kraken arrows)
            # and source + cache are on the same filesystem — a rename is one
            # syscall instead of one copy per file (41 GB over SMB otherwise).
            # The directory form (VLM pages) built in the job directory stays as
            # copy: the job keeps its pages directory and a move would rob it of
            # the path a later resume looks up.  A failed move on the list form
            # would leave the job holding manifests for arrows that are gone, so
            # we only move when we know both sides of the rename are on the same
            # device.
            do_move = local or (
                isinstance(source, (list, tuple))
                and _filesystem_of(Path(source[0]).parent) == _filesystem_of(cache.root)
            )
            started = time.monotonic()
            entry = cache.put(key, source, job_id=job.id,
                              move=do_move, inner=self.ARTEFACT_INNER, payload={
                "train_lines": job.progress.train_lines,
                "lines_written": job.progress.lines_written,
                "pages_written": job.progress.pages_written,
                "aspect_per_char": job.progress.aspect_per_char,
                # What was true about how this corpus was made has to travel with
                # it (#119, and #108 for the second one): a job that adopts the
                # artefact skips the stage that produced these, and without them
                # its record states a default as if it were a finding.
                "reserved_pages": job.progress.reserved_pages,
                "heldout_fingerprint": job.progress.heldout_fingerprint,
                "dataset_counts": [c.model_dump(mode="json")
                                   for c in job.progress.dataset_counts],
                "job_id": job.id,
            })
            if local:
                self._leave_manifests(job, build, Path(source), entry)
            rebound = self._adopt_cached(job, entry)
            # "Which corpus did this run actually train on" has to stay answerable
            # from the job record: after this the arrows live in the cache, not in
            # the job directory anyone would look in first.
            # With the time it took (#238): the copy into the cache is a stage of
            # its own in all but name, and 14.5 h of it once read as "training,
            # no train.log" in every report.
            minutes = (time.monotonic() - started) / 60
            job.progress.artefact = (f"{entry.key[:12]} built by this job, stored in "
                                     f"{minutes:.0f} min")
            self.store.save(job)
            # Claimed by the job that built it, for the same reason a job that
            # adopts one claims it (#96): after this the corpus lives in the
            # cache, so a resume days later resolves it by key, and the entry
            # must not have expired out from under the run that made it.
            cache.claim(key, job.id)
            logger.info("artefact cache: stored {} ({:.1f} GB in {:.0f} min)",
                        entry.key[:12], entry.bytes_ / 1e9, minutes)
            removed, note = cache.evict()
            if removed:
                logger.info("artefact cache eviction: {}", note)
            return rebound
        except (OSError, ValueError, NotImplementedError, ArtefactCacheError) as exc:
            logger.warning("artefact cache: not stored ({})", exc)
            return train_artifact, val_artifact

    def _adopt_existing_instead(self, job: TrainJob, cache: ArtefactCache, key,
                                build: Path) -> tuple[Any, Any] | None:
        """Another job stored this key while this one was building it (#309).

        :meth:`ArtefactCache.put` would replace that entry, and the job that
        stored it may be training from it right now. Same key, same corpus: this
        job trains from the entry that is there and drops its own build. None
        when there is no such entry, or it is not usable, and the store goes on.
        """
        existing = cache.entry(key)
        if existing is None:
            return None
        try:
            rebound = self._adopt_cached(job, existing)
        except (OSError, StageFailed) as exc:
            logger.warning("artefact cache: {} exists but cannot be adopted ({}); "
                           "replacing it with this job's build", existing.key[:12], exc)
            return None
        builder = existing.payload.get("job_id") or existing.job_id
        job.progress.artefact = f"{existing.key[:12]} reused, built by {builder}"
        self.store.save(job)
        cache.claim(key, job.id)
        logger.info("artefact cache: {} was stored by {} while this job built it; "
                    "training from that entry and removing {}",
                    existing.key[:12], builder, build)
        shutil.rmtree(build, ignore_errors=True)
        return rebound

    def _leave_manifests(self, job: TrainJob, build: Path, built_data: Path,
                         entry) -> None:
        """After the rename: repoint the manifests, and leave a copy with the job (#309).

        The page manifests name pages by absolute path, and the paths they were
        written with are in a build directory that no longer exists — so in the
        entry they are rewritten to where the pages now are.

        The job directory gets the small top-level files back: ``heldout_boundary``
        finds the train side of every run that adopted this corpus through the
        builder's ``data/`` (``_find_builder``), and the benchmark overlap check
        reads ``pages_train.lst`` from there. **Not** ``train.jsonl`` and
        ``val.jsonl``: a resume takes those first, and their samples resolve
        against the job directory, where there are no images. Without them it
        falls back to the entry, as for any job that adopted one.

        Never fails the job — the corpus is already safe in the entry.
        """
        shutil.rmtree(build, ignore_errors=True)        # empty now, but for the dir
        stored = entry.path / (self.ARTEFACT_INNER or "")
        old, new = str(built_data), str(stored)
        target = self.store.paths(job.id).data
        try:
            target.mkdir(parents=True, exist_ok=True)
            for item in sorted(stored.iterdir()):
                if not item.is_file() or item.name in ("train.jsonl", "val.jsonl"):
                    continue
                if item.suffix == ".lst":
                    text = item.read_text(encoding="utf-8")
                    if old in text:
                        item.write_text(text.replace(old, new), encoding="utf-8")
                shutil.copyfile(item, target / item.name)
        except OSError as exc:
            logger.warning("artefact cache: the manifests of {} were not left in the "
                           "job directory ({}); the entry has them", entry.key[:12], exc)

    def _skip_stage(self, job: TrainJob, name: JobStage, why: str | None) -> None:
        """Record a stage that did not have to run, rather than one that did.

        The difference between "compiled in 0 seconds" and "reused an artefact" is
        the first thing anyone debugging a surprising CER needs to see. It is
        carried in ``log``, not in ``status``: ``StageRecord.status`` has no
        ``skipped`` value, and adding one would change a contract every consumer
        of the job API reads. So the status stays ``completed`` — the stage's work
        is done — and ``log`` says how, naming the artefact and the job that built
        it.
        """
        record = StageRecord(name=name, status="completed",
                             started_at=utcnow(), finished_at=utcnow(),
                             log=f"skipped: reused artefact {why}")
        job.stages = [st for st in job.stages if st.name != name] + [record]
        self.store.save(job)
        logger.info("stage {} skipped — reused artefact {}", name, why)

    # ── entry point ─────────────────────────────────────────────────────────
    def execute(self, job_id: str, stop_after: str | None = None) -> TrainJob:
        """Run the job. ``stop_after="compile"`` stops once the corpus exists.

        Splitting the pipeline across machines is the point. ``prepare`` and
        ``compile`` are CPU, network and disk — 1 h 40 and 1 h 27 on the German
        corpus — and doing them inside a scarce GPU allocation wastes the scarce
        half. A box that already mounts the share can do them while the GPU job
        is still queued, and the GPU job then does only what needs a GPU.

        The job is left in ``training``, which is exactly the state a preempted
        job is left in, so the machine that picks it up takes the **same** resume
        path (:meth:`_resume_artifacts`) and needs no new contract. The one thing
        that must hold is that both machines see the same job directory: the
        compiled JSONL names its crops *relative* to the job root, so the tree is
        relocatable as long as it moves whole.
        """
        job = self.store.load(job_id)
        if job.is_terminal:
            # A requeue that lands after the run ended (#153). `--requeue` puts a
            # Slurm job back whenever the node is taken, and that includes the
            # hours after the runner wrote `completed`: job 16298912 finished
            # with CER 11.1 % after sixteen attempts, and a seventeenth then
            # fell through to `advance(job, "preparing")`, threw
            # IllegalTransition twice (once more from the failure path, which
            # tried to set `failed`), and `sacct` recorded a week of work as
            # FAILED. Nothing here is a failure: the record is the result, it is
            # left byte for byte, and `run_job` exits 0 on it as it would have
            # on attempt sixteen. Not even the pid is written — a finished
            # record that names a live process would read as a running job.
            logger.info("job {} re-entered in terminal state {!r} — nothing to do, the "
                        "record stands (a requeue after the run ended, #153)",
                        job.id, job.status)
            return job
        job.pid = os.getpid()
        job.queued_reason = None
        self.store.save(job)
        # Read once for the whole run (#41): the two guards, the register stage
        # and the progress record all ask the same question of the same
        # environment, and four reads invited four answers.
        self._slurm_job_id = slurm_job_id()

        # A job found already in `training` was interrupted, not started: the
        # scheduler requeued it and this is the same attempt continuing. Its
        # pages and crops are still on disk and its checkpoint is still in the
        # checkpoint root, so the only honest thing to do is skip straight to
        # train and let the trainer pick the checkpoint up.
        resuming = job.status == "training"
        # `compiling` is a continuation too, and a different one (#72). The
        # corpus is *not* ready, so this must not take the route above — that one
        # skips to train and would hand `_finish` a half-built corpus. It re-runs
        # prepare and compile, and the chunked compile skips the chunks it
        # already finished. Said out loud because a silent restart from chunk 0
        # is what this looked like for months: hours of work repeated, and
        # nothing in the log naming it as a repeat.
        recompiling = job.status == "compiling"

        try:
            self._guard_slurm_host(job)
            self._guard_slurm_retrain(job)
            if recompiling:
                logger.warning(
                    "job {} re-entered while `compiling` — it was interrupted "
                    "mid-corpus. Chunks whose compile finished are kept; the rest "
                    "is built again.", job.id)
            if resuming:
                # Two routes lead here and both are ordinary: a preemption or
                # walltime requeue, or a job built off the GPU by
                # `--stop-after compile` (and any fan-out clone of one). The
                # message used to say "after preemption", which was true only of
                # the first and misleading in every log from the second.
                logger.warning(
                    "job {} re-entered while `training` — resuming (after a "
                    "preemption, or from a corpus built off the GPU)", job.id)
                resumed = self._resume_artifacts(job)
                if resumed is None:
                    raise StageFailed(
                        "cannot resume: the corpus this job compiled is no longer on "
                        "disk. Resubmit as a new job — resuming against a corpus "
                        "recompiled from scratch would silently change the seeded "
                        "split, and the run would no longer be the one that started.")
                train_artifact, val_artifact = resumed
                finished = self._finish(job, train_artifact, val_artifact)
                self._release_artefact(finished)
                return finished

            # #109: an identical selection compiled before is handed straight to
            # train. Both stages are skipped together — reusing the arrow while
            # still downloading the pages that produced it would save the ~20
            # minutes of ketos compile and none of the two hours of prepare.
            reused = self._reuse_artefact(job)
            if reused is not None:
                self.store.advance(job, "preparing")
                self._skip_stage(job, "prepare", job.progress.artefact)
                self._guard_convergence(job, reused[0])
                self._guard_line_geometry(job)
                self.store.advance(job, "compiling")
                self._skip_stage(job, "compile", job.progress.artefact)
                train_artifact, val_artifact = reused
            else:
                self._begin_local_build(job)
                self.store.advance(job, "preparing")
                with self._stage(job, "prepare"):
                    pages_train, pages_val = self._prepare(job)

                self._guard_convergence(job, pages_train)
                self._guard_line_geometry(job)

                self.store.advance(job, "compiling")
                with self._stage(job, "compile") as rec:
                    train_artifact, val_artifact = self._compile(
                        job, pages_train, pages_val, rec)
                self._record_step_budget(job)

                # Before the store, not after. The store is minutes to hours on
                # a network filesystem, and a job that spends them in `compiling`
                # ends as TIMEOUT with a corpus that was finished the whole time
                # — which is what happened to xix-v2's 14-hour store (#22). The
                # corpus exists at this point; the status should say so.
                self.store.advance(job, "training")
                train_artifact, val_artifact = self._store_artefact(
                    job, train_artifact, val_artifact)

            if stop_after == "compile":
                # Not "finished" and not failed: the corpus is built and training
                # is the next thing that has to happen, somewhere else.
                self.store.advance(job, "training")
                logger.info("job {} stopped after compile — the corpus is ready "
                            "at {}; a GPU host can now resume it", job.id,
                            self.store.paths(job.id).data)
                return self.store.load(job.id)

            finished = self._finish(job, train_artifact, val_artifact)
            self._release_artefact(finished)
            return finished

        except Preempted:
            # Leave the status exactly where it is — `training` — so the next
            # attempt is recognised as a continuation. Nothing is written that
            # would make this look finished.
            logger.warning("job {} preempted; leaving it in `training` to resume", job.id)
            raise
        except Cancelled:
            logger.warning("job {} cancelled", job.id)
            job.error = "cancelled on request"
            self._release_artefact(job)
            return self.store.advance(job, "cancelled")
        except BaseException as exc:  # noqa: BLE001 — every failure must land on the record
            if job.is_terminal:
                # The record was written and *then* something failed (a release
                # of the artefact cache, a log tail on a vanished share). The
                # run's outcome is on disk and true; rewriting it as `failed`
                # would be a lie, and `advance` refuses it anyway (#153). Said
                # in the log, kept out of the record.
                logger.exception("job {} ended {!r} and then failed after the fact; "
                                 "the record stands", job.id, job.status)
                return job
            # Before any stage has started (a guard refused), the label says so:
            # "StageFailed in prepare" named a stage that never ran (#41).
            stage = job.stage or "preflight"
            logger.exception("job {} failed in {}", job.id, stage)
            self._release_artefact(job)
            return self.store.fail(
                job, f"{type(exc).__name__} in {stage}: {exc}",
                log_tail=tail(self._failure_log(job, stage), self.settings.log_tail_lines),
            )


    def _finish(self, job: TrainJob, train_artifact: Any, val_artifact: Any) -> TrainJob:
        """Train, score, register, promote, publish — the half that can resume.

        Split out of :meth:`execute` so the normal path and the
        resume-after-preemption path run **the same code**. A resumed job that
        took a different route through registration or the promotion gate would
        be a different job wearing the same id.

        ``advance(job, "training")`` is a no-op edge on a resumed job and a real
        one otherwise; the self-edge in TRANSITIONS exists for exactly this.
        """
        self.store.advance(job, "training")
        with self._stage(job, "train") as rec:
            model = self._train(job, train_artifact, val_artifact, rec)

        self.store.advance(job, "testing")
        with self._stage(job, "test") as rec:
            job.metrics = self._test(job, model, val_artifact, rec)
        self.store.save(job)

        # Decided once per run, in execute() (#41): a Slurm job reads the registry
        # but never writes it (#17) — not the disable before replacing weights,
        # not the registration, not the gate's enable.
        slurm = self._slurm_job_id
        self.store.advance(job, "registering")
        with self._stage(job, "register"):
            if slurm:
                untouched = self._refuse_curated(job, model)
                # Again at the end: the registration can have been promoted by
                # another host while this job trained (#41).
                clash = self._enabled_weights_clash(job.request.model_id)
                if clash:
                    raise StageFailed(f"{clash}. {untouched}")
            else:
                self._before_register(job, model)
            model_path = self._register(job, model, job.metrics)

        if slurm:
            verdict = PromotionResult(
                False, f"not registered: Slurm job {slurm} (#17); the gate runs once "
                       "asteraix has registered it")
        else:
            # Outside the stage: a model that will not serve is not a failed run,
            # so this may not take the job down with it (see training/promote.py).
            try:
                # Here, not in each backend's _promote: no engine advertises a
                # model that reads worse than the threshold (#313).
                verdict = score_gate(
                    job.metrics.char_accuracy if job.metrics else None,
                    self.settings.promote_min_accuracy,
                ) or self._promote(job, model_path)
            except BaseException as exc:  # noqa: BLE001 - never let the gate fail a run
                verdict = PromotionResult(False, f"{type(exc).__name__}: {exc}")
        job.promoted = verdict.promoted
        job.promotion_reason = verdict.reason
        logger.info("promotion gate: {} — {}",
                    "PASSED" if verdict.promoted else "not promoted", verdict.reason)

        # Same rule as the gate above, for the same reason: a model that was
        # trained and scored is not a failed run because an upload did not
        # happen. Never inside the stage, never raising (#88).
        try:
            job.published = self._maybe_publish(job, model_path)
        except BaseException as exc:  # noqa: BLE001
            job.published = f"not published: {type(exc).__name__}: {exc}"
            logger.warning("auto-publish failed: {}", exc)
        self.store.save(job)

        return self.store.advance(job, "completed")


    def _failure_log(self, job: TrainJob, stage: str) -> Path:
        """The log most likely to explain a failure in ``stage``.

        Only stages that spawn a subprocess have a ``logs/<stage>.log`` — ``_run``
        creates it. ``prepare`` and the VLM backend's ``compile`` run in-process
        and write to ``logs/runner.log`` through loguru, so reading the stage log
        for those yields nothing and the job record's ``log_tail`` comes back
        **empty** on a failed job. That happened for real: an 11½-hour prepare
        died with ``DatasetGenerationError`` and the record carried the exception
        type and not one line of context, while the actual cause sat in
        runner.log the whole time.

        A failed job must carry its reason (:meth:`JobStore.fail` insists on one);
        this makes the same true of the evidence.
        """
        paths = self.store.paths(job.id)
        stage_log = paths.log(stage)
        try:
            if stage_log.is_file() and stage_log.stat().st_size:
                return stage_log
        except OSError:
            pass
        share = paths.logs / "runner.log"
        # The share copy when it is there and readable; else the local one,
        # which is the file that was written when the share was not (#21).
        local = local_log_path(share, self.settings.checkpoint_root, self.store.root)
        if local is not None:
            try:
                share_usable = share.is_file() and share.stat().st_size > 0
            except OSError:
                share_usable = False
            if not share_usable and local.is_file():
                return local
        return share


def install_cancel_handler(preemptable: bool = False) -> None:
    """Turn SIGTERM/SIGINT into :class:`Cancelled` inside the runner.

    With ``preemptable`` set, **SIGTERM** raises :class:`Preempted` instead —
    the scheduler is taking the node back and the job should resume, not end.
    SIGINT keeps meaning cancel either way: a person pressing Ctrl-C means stop,
    whatever queue the job happens to be on.

    Slurm sends SIGTERM before it kills a preempted or requeued job, which is
    the signal this exists to catch; on the ``job_gpu_preemptable`` QoS a
    multi-day run will see it repeatedly, and every one of those has to be a
    continuation rather than a cancellation.
    """

    def _cancel(signum, frame):  # noqa: ARG001
        raise Cancelled()

    def _preempt(signum, frame):  # noqa: ARG001
        raise Preempted()

    signal.signal(signal.SIGTERM, _preempt if preemptable else _cancel)
    signal.signal(signal.SIGINT, _cancel)


def run_job(pipeline_cls: type[BasePipeline], description: str,
            argv: list[str] | None = None) -> int:  # pragma: no cover - process entry point
    """``python -m <backend>.runner --root … --job-id …``."""
    import argparse

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--root", required=True, help="jobs root directory")
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--stop-after", choices=["compile"], default=None,
                        help="build the corpus and stop, leaving the job "
                             "resumable by a GPU host (see BasePipeline.execute)")
    args = parser.parse_args(argv)

    settings = TrainerSettings()
    store = JobStore(args.root,
                     build_root=Path(settings.artefact_cache_root) / BUILDING_DIR)
    install_runner_log_sinks(store, args.job_id, settings)

    # Set by the batch script on a preemptable queue. Off by default, so the
    # asteraix service keeps treating SIGTERM as "stop this job".
    preemptable = os.environ.get("ATR_TRAIN_PREEMPTABLE", "") not in ("", "0", "false")
    install_cancel_handler(preemptable=preemptable)

    try:
        job = pipeline_cls(store, settings).execute(args.job_id, stop_after=args.stop_after)
    except Preempted:
        # 75 is EX_TEMPFAIL: "try again later", and the batch script requeues on
        # it. A plain 1 would be indistinguishable from a genuine failure, and
        # requeueing those forever is how a broken job burns a week of GPU.
        logger.warning("job {} preempted — exiting {} for requeue", args.job_id, 75)
        return 75

    logger.info("job {} finished: {}", job.id, job.status)
    if args.stop_after:
        # `completed` too: a prepare attempt requeued onto a record that a GPU
        # host has since trained to the end found its corpus — and more (#153).
        return 0 if job.status in ("training", "completed") else 1
    return 0 if job.status == "completed" else 1
