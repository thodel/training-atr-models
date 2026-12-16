"""The kraken stage bodies: compile → train → test → register.

The lifecycle, the stage bookkeeping and the ``prepare`` stage are shared with
every other backend (:class:`atr_training.runner_base.BasePipeline`);
what lives here is the four stages that are actually about ketos.

Heavy imports (kraken, ``htrmopo``) are deliberately kept out of module scope —
they are behind the ketos subprocesses and one lazy import — so this pipeline is
importable and testable in the repo venv with fakes, without a GPU or a network.

Invoked as::

    python -m kraken_train_svc.runner --root <jobs_root> --job-id <id>
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

from loguru import logger

from atr_training.shared_registry import RegistryUnavailable, load_shared_registry
from atr_training.artefact_cache import key_for_specs
from atr_training.base_models import BaseModelError, resolve_base_model
from atr_training.contracts import (DatasetSelectionError, Metrics, StageRecord,
                                    TrainJob, utcnow)
from atr_training.ketos_cmd import (
    checkpoint_state,
    compile_cmd,
    compile_workers,
    evaluate_cmd,
    find_best_weights,
    parse_test_report,
    RESUME_ENV,
    resume_point,
    set_aside_failed_abort,
    train_cmd,
    weights_suffix,
)
from atr_training.collapse_watch import CollapseWatch, LengthProbe
from atr_training.convergence import COLLAPSE_LENGTH_RATIO, COLLAPSE_PATIENCE, FLOOR_FROM_SCRATCH
from atr_training.curves import CURVE_FILENAME, curve_from_checkpoints, write_training_json
from atr_training.chunking import (chunk_record, chunks, finished_chunk,
                                   is_plan, read_plan)
from atr_training.manifests import binary_manifest, write_manifest
from atr_training.heldout import load_heldout
from atr_training.line_ceiling import ArrowCut, cut_arrow
from atr_training.prepare import materialize, transcribed_lines_of
from atr_training.promote import PromotionResult, held_out_page, http_recognizer, promote
from atr_training.registration import RegistrationError, set_enabled, weights_mib
from atr_training.weights_digest import WeightsUnreadable, digest_weights
from atr_training.runner_base import (
    BasePipeline,
    Cancelled,
    CommandRunner,
    StageFailed,
    SubprocessRunner,
    run_job,
    tail,
)

__all__ = [
    "Cancelled", "StageFailed", "CommandRunner", "SubprocessRunner", "tail",
    "Pipeline", "main",
]


#: How often the collapse watch reads the checkpoint directory (#131). A module
#: constant so a test can make it fast.
COLLAPSE_POLL_S = 60.0

#: The record and the rule for reading it live in :mod:`atr_training.chunking`,
#: because the observer in :mod:`atr_training.runtime_probe` has to call a chunk
#: finished on exactly the same evidence this loop does (#250).
_chunk_record = chunk_record


def _finished_chunk(arrow: Path) -> dict | None:
    """The record of a finished chunk, or None — in which case it is rebuilt.

    The rule is :func:`atr_training.chunking.finished_chunk`; what is added here
    is the warning, which belongs to the loop that pays for the rebuild rather
    than to the predicate.
    """
    data = finished_chunk(arrow)
    if data is None and _chunk_record(arrow).exists() and (
            not arrow.exists() or arrow.stat().st_size == 0):
        logger.warning("chunk record {} names an arrow that is missing or empty — "
                       "recompiling the chunk", _chunk_record(arrow).name)
    return data


class Pipeline(BasePipeline):
    """Executes one kraken job."""

    #: How the gate waits between requests; a seam so the tests do not sleep.
    _gate_sleep = staticmethod(time.sleep)

    engine = "kraken"
    #: kraken can compile a chunk at a time: ``ketos train -t`` reads a manifest of
    #: several binary datasets as one training set, so chunks recombine for free
    #: and the pages behind them can be deleted as we go (#39).
    supports_chunked_prepare = True

    def _workers_for(self, job: TrainJob, manifest: Path) -> int:
        """``--workers`` for this manifest, tapered by how many pages it holds (#85).

        A fixed 8 was fine for the 238-page test case and is how a 461 K-page
        manifest got itself SIGKILLed. Counting lines is a cheap read of a file we
        just wrote.
        """
        requested = job.request.params.workers
        try:
            with manifest.open("r", encoding="utf-8") as fh:
                pages = sum(1 for line in fh if line.strip())
        except OSError:
            return requested          # let ketos report the unreadable manifest
        allowed = compile_workers(requested, pages)
        if allowed < requested:
            logger.info("compile: {} pages in {} — {} workers instead of {}",
                        pages, manifest.name, allowed, requested)
        return allowed

    def _compile(self, job: TrainJob, pages_train: Path, pages_val: Path,
                 record: StageRecord) -> tuple[Path, Path]:
        if is_plan(pages_train):
            return self._compile_chunked(job, read_plan(pages_train), pages_val, record)
        paths = self.store.paths(job.id)
        out = []
        for name, manifest in (("train", pages_train), ("val", pages_val)):
            arrow = paths.data / f"{name}.arrow"
            self._run(job, "compile",
                      compile_cmd(self.settings.ketos, manifest=manifest, output=arrow,
                                  device=job.request.params.device,
                                  workers=self._workers_for(job, manifest)),
                      record)
            if not arrow.exists() or arrow.stat().st_size == 0:
                raise StageFailed(
                    f"compile produced no {name} dataset at {arrow} — ketos exited 0 but "
                    "wrote nothing, which usually means every line was empty or the "
                    "images could not be resolved from the PageXML"
                )
            if name == "train":
                removed = self._cut_to_ceiling(job, arrow, "train")
                if removed:
                    # Trained on is what the step budget divides by (#72).
                    job.progress.train_lines = max(0, (job.progress.train_lines or 0) - removed)
                    if job.progress.train_samples:
                        job.progress.train_samples = max(1, job.progress.train_samples - removed)
                    self.store.save(job)
            out.append(binary_manifest(paths.data / f"{name}_bin.lst", arrow))
        return out[0], out[1]

    # ── the ceiling where it binds (#145) ───────────────────────────────────
    def _cut_to_ceiling(self, job: TrainJob, arrow: Path, what: str) -> int:
        """Cut ``arrow`` in place to ``settings.image_ceiling``; lines removed.

        The PageXML ceiling bounds the box, and kraken pads a batch to the
        widest *extracted image*: on the German sweep corpus 0 boxes and 4.97 %
        of the images were over 60:1, up to 177:1, and four fine-tunes died of
        OOM mid-epoch. So the train arrows are cut right after ``ketos compile``,
        where the quantity is exact rather than predicted.

        Measured first and rewritten only when something goes: a corpus with
        nothing over the ceiling is not copied. The rewrite goes to a temporary
        name and replaces the arrow in one rename, so a crash leaves either the
        uncut file or the cut one — and a chunk's record, which says it is
        finished, is written only after this returns. What was cut is appended
        to ``line_ceiling.json`` in the job directory; characters that only
        occurred on a removed line are said, because the codec is built from
        the kept ones and the model can then never emit them.
        """
        ceiling = self.settings.image_ceiling
        if not ceiling:
            return 0
        measured = cut_arrow(arrow, ceiling=ceiling, dry_run=True)
        if measured.removed:
            partial = arrow.with_name(arrow.name + ".ceiling.part")
            partial.unlink(missing_ok=True)
            cut = cut_arrow(arrow, partial, ceiling=ceiling)
            os.replace(partial, arrow)
        else:
            cut = measured
        self._record_cut(job, what, ceiling, cut)
        logger.info("image ceiling {}:1, {}: {}", ceiling, what, cut)
        if cut.characters_lost:
            logger.warning("{}: {} character(s) occur only on lines over the ceiling and "
                           "leave the alphabet with them: {}", what,
                           len(cut.characters_lost), "".join(cut.characters_lost))
        return cut.removed

    def _record_cut(self, job: TrainJob, what: str, ceiling: float, cut: ArrowCut) -> None:
        path = self.store.paths(job.id).root / "line_ceiling.json"
        try:
            entries = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(entries, list):
                entries = []
        except (OSError, ValueError):
            entries = []
        entries = [e for e in entries if e.get("what") != what] + [{
            "what": what, "ceiling": ceiling, "lines_before": cut.lines_before,
            "removed": cut.removed, "widest_before": round(cut.widest_before, 1),
            "widest_after": round(cut.widest_after, 1),
            "characters_lost": "".join(cut.characters_lost),
        }]
        path.write_text(json.dumps(entries, indent=1, ensure_ascii=False) + "\n",
                        encoding="utf-8")

    # ── reusing a compiled corpus (#109) ────────────────────────────────────
    #: A ketos binary dataset embeds the line images it was compiled from, so an
    #: ``.arrow`` is self-contained and can be read from anywhere. That is what
    #: makes kraken the backend that can do this: the VLM's JSONL samples name
    #: image paths inside the job directory and do not survive being moved.
    def _cache_key(self, job: TrainJob):
        return key_for_specs(job.request.datasets, self.engine, extra={
            # Chunked and unchunked compile write different numbers of arrows from
            # the same selection, and the chunk size decides where the boundaries
            # fall. Everything else ketos compile is given is derived from the
            # manifest, not from the request. The request's own chunk_size
            # outranks the setting (#25); a multi-dataset request has none.
            "chunk_pages": self._chunk_pages(job.request.datasets[0]),
            # A corpus cut to the image ceiling is a different corpus (#145): an
            # entry compiled before the cut, or at another ceiling, is not it.
            "image_ceiling": self.settings.image_ceiling or None,
        })

    def _adopt_cached(self, job: TrainJob, entry) -> tuple[Path, Path]:
        """Point this job's binary manifests at arrows in the cache.

        The arrows are read where they lie — nothing is copied back. ``ketos``
        only reads them, and a 41 GB copy per job would give back most of what the
        cache saves.
        """
        paths = self.store.paths(job.id)
        paths.data.mkdir(parents=True, exist_ok=True)
        val = entry.path / "val.arrow"
        train = sorted(entry.path.glob("train*.arrow"))
        if not train or not val.exists():
            raise StageFailed(
                f"cached artefact {entry.key[:12]} has {len(train)} train arrow(s) and "
                f"{'a' if val.exists() else 'no'} val arrow — not usable")
        manifests = (binary_manifest(paths.data / "train_bin.lst", train),
                     binary_manifest(paths.data / "val_bin.lst", val))

        # On the run that *filled* the cache, the job still holds its own copies —
        # and nothing points at them any more. Dropping one hard link costs
        # nothing where linking worked; where it did not, it is the 41 GB the copy
        # cost. On a plain cache hit there is nothing here to remove.
        for stale in [*paths.data.glob("train*.arrow"), paths.data / "val.arrow"]:
            if stale.exists():
                stale.unlink()
        return manifests

    def _resume_artifacts(self, job: TrainJob) -> tuple[Path, Path] | None:
        """The corpus this job compiled, read from its own directory (#171).

        The UBELIX path is two jobs: ``--stop-after compile`` on a CPU node, then
        the train stage on a GPU node with the same id, which re-enters while
        `training` and asks for this. Asking only the artefact cache made that
        depend on the cache being on and the store having succeeded; the job's
        own manifests are the first answer, and the cache the fallback. Every
        arrow they name has to exist — a manifest pointing at a purged file is
        not a corpus to resume against.
        """
        data = self.store.paths(job.id).data
        train, val = data / "train_bin.lst", data / "val_bin.lst"
        if train.is_file() and val.is_file():
            arrows = [Path(line) for manifest in (train, val)
                      for line in manifest.read_text(encoding="utf-8").splitlines()
                      if line.strip()]
            if arrows and all(a.is_file() and a.stat().st_size > 0 for a in arrows):
                return train, val
            logger.warning("job {}: its manifests name arrows that are gone — asking "
                           "the artefact cache instead", job.id)
        return super()._resume_artifacts(job)

    def _cacheable(self, job: TrainJob, train_bin: Path, val_bin: Path
                   ) -> list[Path] | None:
        """The arrows this run compiled, for the cache to collect.

        The files themselves, not a directory staged next to them: ``jobs_root``
        is on the CIFS share and the cache is in ``/home``, so gathering them
        first and moving the result would send 41 GB over SMB twice. The originals
        are left in place — :meth:`_adopt_cached` removes them once the store has
        succeeded and this job's manifests point at the cache instead.
        """
        paths = self.store.paths(job.id)
        arrows = sorted(paths.data.glob("train*.arrow"))
        val = paths.data / "val.arrow"
        if not arrows or not val.exists():
            logger.info("artefact cache: no arrows in {} to store", paths.data)
            return None
        return [*arrows, val]

    def _compile_one(self, job: TrainJob, manifest: Path, arrow: Path,
                     record: StageRecord, what: str) -> Path:
        """``ketos compile`` one page manifest into one ``.arrow``.

        Written under ``.part`` and renamed on success, so **the final name is
        the proof** (#72). ketos killed partway — `-9` from the OOM killer is the
        case that started this — leaves a truncated file behind, and a resume
        that trusted `exists() and st_size > 0` would hand that to `ketos train`.
        Under the temporary name it cannot be mistaken for a finished chunk.
        """
        partial = arrow.with_name(arrow.name + ".part")
        partial.unlink(missing_ok=True)
        self._run(job, "compile",
                  compile_cmd(self.settings.ketos, manifest=manifest, output=partial,
                              device=job.request.params.device,
                              workers=self._workers_for(job, manifest)),
                  record)
        if not partial.exists() or partial.stat().st_size == 0:
            raise StageFailed(
                f"compile produced no {what} dataset at {arrow} — ketos exited 0 but "
                "wrote nothing, which usually means every line was empty or the "
                "images could not be resolved from the PageXML"
            )
        os.replace(partial, arrow)
        return arrow

    @staticmethod
    def _reserve_chunk(reserved_set, xml_paths: list[Path]) -> tuple[list[Path], list[Path], int]:
        """``(keep, reserved, reserved_lines)`` for one chunk's materialised pages.

        The lines are counted back out by
        :func:`~atr_training.prepare.transcribed_lines_of`, which is where that
        count is defined — a chunk's ``written.lines`` counts every page it
        materialised, and the reserved ones are not trained on. Counting them
        into ``train_lines`` is what its own comment in ``runner_base`` forbids:
        the step-count guard divides by it, so held-out lines there flatter every
        configuration. The page path makes the same correction through
        ``_drop_reserved_from_train_lines`` (#256), with the same function.
        """
        result = reserved_set.reserve([str(path) for path in xml_paths])
        reserved = [Path(entry) for entry in result.reserved]
        return ([Path(entry) for entry in result.keep], reserved,
                transcribed_lines_of(reserved))

    def _compile_chunked(self, job: TrainJob, plan, pages_val: Path,
                         record: StageRecord) -> tuple[Path, Path]:
        """Materialize, compile and discard the train side a chunk at a time.

        Peak page-disk is one chunk. The stream is consumed once across all
        chunks — a fresh stream per chunk would re-download the parquet shards
        every time, which is the disk problem again as a bandwidth problem.

        Each chunk's pages are removed **after** its arrow exists and is
        non-empty, so a failure leaves the pages that produced it in place to be
        looked at.
        """
        paths = self.store.paths(job.id)
        rows = self.source.stream(plan.hf_repo, plan.data_files, plan.revision)
        arrows: list[Path] = []
        pages_total = lines_total = 0
        remaining = plan.max_pages

        # The held-out boundary, enforced here because this is where the pages
        # exist (#255). `prepare` had nothing to check: in chunked mode it writes
        # `train_plan.json` and defers the train side to this loop, so the
        # registry was never consulted and the record said `reserved_pages: 0`.
        reserved_set = load_heldout()
        reserved_total = 0
        #: False once a chunk is adopted whose record predates the count. The sum
        #: is then partial, and a partial count of held-out pages is exactly the
        #: number that must not be published as a measurement (#119).
        reserved_known = True

        for index, batch in enumerate(chunks(rows, plan.chunk_pages)):
            if remaining is not None and remaining <= 0:
                break
            arrow = paths.data / f"train_{index:04d}.arrow"
            chunk_dir = paths.pages / f"chunk_{index:04d}"

            # A chunk this job already finished is not rebuilt (#72). The batch
            # is still drawn from the stream — the chunk boundaries have to stay
            # where they were, and the source is consumed once across all chunks
            # — but neither its pages nor its ketos compile are paid for twice.
            if (done := _finished_chunk(arrow)) is not None:
                ceiling = self.settings.image_ceiling
                if ceiling and done.get("image_ceiling") != ceiling:
                    # Finished before the cut existed, or at another ceiling:
                    # cut now, and let the record say so from here on.
                    removed = self._cut_to_ceiling(job, arrow, f"train chunk {index}")
                    done = {**done, "lines": done["lines"] - removed,
                            "image_ceiling": ceiling,
                            "ceiling_removed": done.get("ceiling_removed", 0) + removed}
                    _chunk_record(arrow).write_text(json.dumps(done), encoding="utf-8")
                arrows.append(arrow)
                pages_total += done["pages_written"]
                lines_total += done["lines"]
                if remaining is not None:
                    remaining -= done["pages_written"]
                adopted_reserved = done.get("reserved")
                if isinstance(adopted_reserved, int):
                    reserved_total += adopted_reserved
                else:
                    # A record written before this count existed. Its pages are
                    # compiled and cannot be re-examined — the chunk directory is
                    # long gone — so the total for this run is unknowable rather
                    # than lower than it is.
                    reserved_known = False
                    logger.warning(
                        "chunk {}: its record predates the held-out count, so this "
                        "run's reserved_pages cannot be totalled (#255)", index)
                logger.info("chunk {}: already compiled ({} pages, {} lines) — skipped",
                            index, done["pages_written"], done["lines"])
                continue

            # An interrupted attempt leaves pages numbered from *its*
            # start_index. They are in no manifest, nothing will ever read them,
            # and they sit on exactly the scratch this chunking exists to spare.
            shutil.rmtree(chunk_dir, ignore_errors=True)

            written = materialize(
                iter(batch), chunk_dir, role="train",
                max_pages=remaining, start_index=pages_total,
                allow_machine_text=plan.allow_machine_text, allow_empty=True,
                min_free_disk_gb=self.settings.min_free_disk_gb,
            )
            if not written.pages_written:
                shutil.rmtree(chunk_dir, ignore_errors=True)
                continue

            keep_paths, chunk_reserved, reserved_lines = self._reserve_chunk(
                reserved_set, written.xml_paths)
            reserved_total += len(chunk_reserved)
            if chunk_reserved:
                logger.warning(
                    "chunk {}: dropped {} of {} pages, reserved for evaluation by {} "
                    "(#98)", index, len(chunk_reserved), written.pages_written,
                    ", ".join(sorted(reserved_set.sets)))
            if not keep_paths:
                # Every page of this chunk is eval material. Not an error on its
                # own — the next chunk may hold nothing but training pages — and
                # the refusal for a selection that is *entirely* the eval set is
                # made once, after the loop, where that can be known.
                logger.warning("chunk {}: every page is reserved for evaluation — "
                               "nothing to compile", index)
                shutil.rmtree(chunk_dir, ignore_errors=True)
                continue

            manifest = write_manifest(paths.data / f"pages_train_{index:04d}.lst",
                                      [str(p) for p in keep_paths])
            arrows.append(self._compile_one(
                job, manifest, arrow, record, f"train chunk {index}"))
            removed = self._cut_to_ceiling(job, arrow, f"train chunk {index}")

            # Pages and lines as *trained on*, not as materialised: the reserved
            # ones are on disk and in no manifest. `train_lines` divides the step
            # count (#72), so counting them would flatter the configuration —
            # which is what the field exists to prevent.
            pages_total += len(keep_paths)
            lines_total += written.lines - reserved_lines - removed
            if remaining is not None:
                # The budget counts what the stream gave up, reserved or not: it
                # caps the materialisation, and those pages were materialised.
                remaining -= written.pages_written
            # The record last, after the arrow is at its final name: it is what a
            # re-entry believes, so it must not exist a moment before it is true.
            _chunk_record(arrow).write_text(json.dumps({
                "pages_written": len(keep_paths),
                "lines": written.lines - reserved_lines - removed,
                # #145: what the arrow was cut to, so a resume under another
                # ceiling knows to cut again rather than trust it.
                "image_ceiling": self.settings.image_ceiling or None,
                "ceiling_removed": removed,
                "start_index": pages_total - len(keep_paths),
                "arrow": arrow.name,
                # New key (#255). A resume reads it back rather than recounting,
                # because the pages are discarded once the arrow exists. Absent
                # in records written before this, which `reserved_known` handles.
                "reserved": len(chunk_reserved),
            }), encoding="utf-8")
            # Only now: the arrow is written and non-empty, so these pages have
            # been turned into something durable.
            shutil.rmtree(chunk_dir, ignore_errors=True)
            job.progress.pages_written = pages_total
            job.progress.lines_written = lines_total
            job.progress.train_lines = lines_total
            self.store.save(job)
            logger.info("chunk {}: {} pages → {} (pages discarded)",
                        index, written.pages_written, arrows[-1].name)

        if not arrows:
            if reserved_total:
                # Every page the stream gave up is eval material. The same
                # refusal the page path makes, and for the same reason: this
                # selection is the eval set, not a training corpus.
                raise DatasetSelectionError(
                    f"every one of the {reserved_total} pages materialised from "
                    f"{plan.hf_repo} belongs to a document reserved for evaluation "
                    f"({', '.join(sorted(reserved_set.sets))}). This selection is the "
                    "eval set, not a training corpus."
                )
            raise StageFailed(
                f"chunked compile produced no training data from {plan.hf_repo} — "
                "the stream yielded no page with a transcribed line"
            )

        # Once more, outside the loop: a resume can finish without building a
        # single chunk, and then nothing above has run. The totals it carries are
        # the same ones — read back from the chunk records rather than recounted
        # — and `train_lines` goes into check_convergence and the artefact-cache
        # payload, so "the loop happened to write it" is not good enough (#72).
        job.progress.pages_written = pages_total
        job.progress.lines_written = lines_total
        job.progress.train_lines = lines_total
        # What `prepare` could not say (#255). Three-valued, as everywhere this
        # field is written: a number when every chunk of this run was counted,
        # `None` when a resume adopted a chunk whose record predates the count.
        job.progress.reserved_pages = reserved_total if reserved_known else None
        job.progress.reserved_pages_source = (
            "compile (per chunk)" if reserved_known
            else "compile (per chunk); incomplete — a resumed chunk predates the count")
        self.store.save(job)

        val_arrow = self._compile_one(job, pages_val, paths.data / "val.arrow",
                                      record, "val")
        logger.info("compiled {} train chunk(s) ({} pages) + val", len(arrows), pages_total)
        return (binary_manifest(paths.data / "train_bin.lst", arrows),
                binary_manifest(paths.data / "val_bin.lst", val_arrow))

    def _resolve_base_model(self, base_model: str) -> Path:
        """A local weights file, a registry id, or a Zenodo DOI.

        Registry ids resolve through :func:`resolve_base_model` to the entry's
        ``zenodo_id`` — which is what serving-atr-inference/docs/TRAINING_PLAN.md §4 always described,
        and what a run lost an hour to when it did not (#76). The reference is
        already validated at submit, so reaching here with a bad one means the
        registry changed under a queued job; it still fails with the same message
        rather than htrmopo's.
        """
        registry, why_not = self._registry()
        try:
            resolved = resolve_base_model(
                base_model, engine="kraken", registry=registry,
                registry_error=why_not)
        except BaseModelError as exc:
            raise StageFailed(str(exc)) from exc

        if resolved.kind == "path":
            return Path(resolved.ref)

        import htrmopo  # heavy; trainer venv only

        dest = self.settings.trained_root.parent / "bases" / resolved.ref.replace("/", "_")
        dest.mkdir(parents=True, exist_ok=True)
        existing = sorted(dest.glob("*.mlmodel")) + sorted(dest.glob("*.safetensors"))
        if existing:
            return existing[0]
        logger.info("fetching base model {} ({})", resolved, resolved.kind)
        got = Path(htrmopo.get_model(resolved.ref, path=str(dest)))
        candidates = sorted(got.rglob("*.mlmodel")) if got.is_dir() else [got]
        if not candidates:
            raise StageFailed(
                f"base model {resolved} resolved to {got} with no weights file")
        return candidates[0]

    def _registry(self):
        """``(registry, why_not)`` — the published registry on the share (#5).

        Unreadable means "resolve DOIs only" rather than a failure: a job that
        names a DOI has no business failing because the registry is missing. The
        reason is kept, so a job that names an id fails with the actual cause.
        """
        try:
            return load_shared_registry(self.settings.models_config), None
        except RegistryUnavailable as exc:
            logger.warning("registry unavailable for base_model lookup: {}", exc)
            return None, str(exc)

    def _train(self, job: TrainJob, train_bin: Path, val_bin: Path,
               record: StageRecord) -> Path:
        params = job.request.params
        # Local scratch, NOT the job dir on the share: lightning's checkpoint save
        # is a temp-file + rename, which is cross-device when the target is CIFS.
        ckpt_dir = self.settings.checkpoint_root / job.id
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        job.checkpoint_dir = str(ckpt_dir)
        self.store.save(job)
        # An interrupted attempt — preempted, walltime-requeued, or a service
        # restart — left its checkpoints here; continue from the newest instead
        # of training from epoch 0 into the same directory (#171). Only a run
        # re-entered while `training` can find any: the directory is per job id.
        resume = resume_point(ckpt_dir)
        if resume is not None:
            logger.warning("train: resuming from {} — this attempt continues an "
                           "interrupted one", resume.name)
            load = None
        else:
            load = (self._resolve_base_model(job.request.base_model)
                    if job.request.base_model else None)
        watch = self._collapse_watch(job, ckpt_dir,
                                     from_scratch=not job.request.base_model)
        before = checkpoint_state(ckpt_dir)
        try:
            self._run(job, "train",
                      train_cmd(self.settings.ketos, params=params,
                                training_manifest=train_bin, evaluation_manifest=val_bin,
                                checkpoint_dir=ckpt_dir, load=load, resume=resume),
                      record, on_start=watch.start if watch is not None else None,
                      env=RESUME_ENV if resume is not None else None)
        except StageFailed as exc:
            if resume is not None:
                aside = set_aside_failed_abort(ckpt_dir, before)
                if aside is not None:
                    logger.warning("train: the resume failed before an epoch; its abort "
                                   "checkpoint is set aside as {}", aside.name)
            if watch is not None and watch.reason:
                raise StageFailed(f"train stopped: {watch.reason}") from exc
            raise
        finally:
            if watch is not None:
                watch.stop()
        if watch is not None and watch.reason:
            # Lightning can leave on SIGTERM with exit 0; a stopped run must not
            # go on to test and register as if it had finished.
            raise StageFailed(f"train stopped: {watch.reason}")
        weights = find_best_weights(ckpt_dir, params.weights_format)
        if weights is None:
            raise StageFailed(
                f"training exited 0 but wrote no best_*{weights_suffix(params.weights_format)} "
                f"in {ckpt_dir} — there is nothing to serve or evaluate"
            )
        # The per-epoch record (#38), read off the checkpoint filenames because
        # ketos renders its metrics through rich and the log keeps none of them
        # (#51). Written here, while the checkpoint dir is still populated —
        # DELETE /jobs/{id} removes it.
        curve = curve_from_checkpoints(ckpt_dir)
        write_training_json(self.store.paths(job.id).root / CURVE_FILENAME, curve, job.id)
        if curve.best is not None:
            job.progress.epoch = curve.last_epoch
            job.progress.val_accuracy = curve.best.val_metric
            self.store.save(job)
            logger.info("curve: {} epochs kept, best {:.4f} at epoch {}{}",
                        len(curve.points), curve.best.val_metric, curve.best.epoch,
                        "" if curve.still_improving is None
                        else (" — still improving" if curve.still_improving
                              else " — peaked early"))
        logger.info("best weights: {}", weights)
        return weights

    def _collapse_watch(self, job: TrainJob, ckpt_dir: Path, *,
                        from_scratch: bool) -> CollapseWatch | None:
        """The watch that stops a collapsed run from scratch (#131), or None.

        It measures each checkpoint past the floor on a sample of this job's
        validation pages, on the job's own card, beside the training.

        Only from scratch: a fine-tune starts from weights that already read,
        and its zero would mean something else. Not with ``force``, which is how
        a run from scratch is let go on regardless. Not without a step count,
        because the floor is in steps.
        """
        steps = job.progress.steps_per_epoch
        if not from_scratch or job.request.force or not steps:
            if from_scratch:
                logger.info("collapse watch: off ({})", "force" if job.request.force
                            else "no steps_per_epoch to place the floor")
            return None
        logger.info("collapse watch: on — stops at {} checkpoints past {:,} steps with a length "
                    "ratio at or below {:.2f} ({} steps/epoch)", COLLAPSE_PATIENCE, FLOOR_FROM_SCRATCH,
                    COLLAPSE_LENGTH_RATIO, steps)
        params = job.request.params
        # Inside the checkpoint directory, so DELETE /jobs/{id} takes it along; the
        # globs for checkpoints and best weights do not descend into it.
        probe = LengthProbe(self.settings.ketos, self.store.paths(job.id).data / "pages_val.lst",
                            ckpt_dir / "collapse_probe", device=params.device,
                            workers=params.workers, normalization=params.normalization,
                            env=self.settings.env_for_child(job.gpus))
        return CollapseWatch(ckpt_dir, steps, probe, poll_s=COLLAPSE_POLL_S)

    def _test(self, job: TrainJob, weights: Path, val_bin: Path,
              record: StageRecord) -> Metrics:
        paths = self.store.paths(job.id)
        params = job.request.params
        self._run(job, "test",
                  evaluate_cmd(self.settings.ketos, model=weights, manifest=val_bin,
                               device=params.device, workers=params.workers,
                               normalization=params.normalization),
                  record)
        metrics = parse_test_report(paths.log("test").read_text(encoding="utf-8", errors="replace"))
        if metrics.cer is None:
            raise StageFailed(
                "ketos test exited 0 but its report could not be parsed — refusing to "
                "report a model with an unknown error rate as trained"
            )
        logger.info("CER {:.4f} / WER {}", metrics.cer, metrics.wer)
        return self._benchmark(job, weights, metrics, record)

    def _benchmark(self, job: TrainJob, weights: Path, metrics: Metrics,
                   record: StageRecord) -> Metrics:
        """Score a named held-out set beside the validation split (#124).

        Until this existed the benchmark stage was the VLM backend's alone, so
        ``benchmark_cer`` was never anything but None for kraken and the model
        card's benchmark row stayed empty. What a kraken run could report was
        ``cer`` on its own validation split — a different set per job, comparable
        with nothing outside that job. It is why the only trustworthy German CER
        this project has, 0.2131 for ``kraken-medieval-german-v2``, was measured
        by hand afterwards and carried a hand-written ``measured_on``.

        The route is the one that measurement took: materialise the benchmark's
        pages, compile them the way the corpus is compiled, and run the same
        ``ketos test`` the split is scored with. A second, private evaluation path
        would measure that path as much as it measures the model, and the number
        is meant to sit next to the split's.

        A run without benchmarks is unchanged, down to the stage log.
        """
        params = job.request.params
        benchmarks = getattr(params, "benchmarks", None)
        if not benchmarks:
            return metrics

        paths = self.store.paths(job.id)
        first = benchmarks[0]
        label = first.label or f"{first.hf_repo} / {first.project}"
        manifest, pages = self._benchmark_pages(job, first)
        # Before the evaluation, not after: a contaminated benchmark must produce
        # no number at all, rather than one that is then explained.
        self._refuse_contaminated_benchmark(job, first)

        arrow = paths.data / f"benchmark_{first.project}.arrow"
        if not arrow.exists():
            self._run(job, "compile (benchmark)",
                      compile_cmd(self.settings.ketos, manifest=manifest, output=arrow,
                                  format_type="page", device=params.device,
                                  workers=compile_workers(params.workers, pages)),
                      record)
        if not arrow.exists():
            raise StageFailed(
                f"benchmark {label}: ketos compile exited 0 but wrote no {arrow.name}")

        self._run(job, "test (benchmark)",
                  evaluate_cmd(self.settings.ketos, model=weights,
                               manifest=binary_manifest(
                                   paths.data / f"benchmark_{first.project}_bin.lst", arrow),
                               device=params.device, workers=params.workers,
                               normalization=params.normalization),
                  record)
        bm = parse_test_report(
            paths.log("test (benchmark)").read_text(encoding="utf-8", errors="replace"))
        if bm.cer is None:
            # Loud, and not fatal: the split CER is already measured and the run
            # is a trained model either way. What must not happen is a missing
            # benchmark passing for a clean one.
            logger.warning("benchmark {}: ketos test exited 0 but its report could not "
                           "be parsed — reporting the split CER without a benchmark", label)
            return metrics

        metrics = metrics.model_copy(deep=True)
        metrics.benchmark_cer = bm.cer
        metrics.benchmark_wer = bm.wer
        metrics.benchmark_samples = bm.chars
        metrics.measured_on = label
        logger.info("benchmark CER {:.4f} / WER {} over {} characters (measured on {})",
                    bm.cer, bm.wer, bm.chars, label)
        return metrics

    def _register(self, job: TrainJob, weights: Path, metrics: Metrics) -> Path:
        """Copy the weights out of local scratch and register them on the share.

        The registration is written **disabled**: registering is not evidence that the
        gateway can serve it. The promotion gate (#36) flips it after one real
        recognition — the lesson of #30/#31.

        Atomic registration: ``metadata.json`` is written to a temp file first,
        then renamed over the weights copy. Any failure between the copy and the
        rename (full disk, CIFS hiccup, cancellation) leaves no partial artifact:
        a directory without a ``metadata.json`` is an orphan, and the service
        removes it once it has been left alone long enough that it cannot be a
        registration still under way (``kraken_train_svc.app._cleanup_orphaned_weights``).
        """
        model_id = job.request.model_id
        dest_dir = self.settings.trained_root / model_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / f"{model_id}{weights.suffix}"
        tmp_meta = dest_dir / f"{model_id}.metadata.json.tmp"

        # copyfile, NOT copy2/copy: those also replicate mode and timestamps, and
        # on the CIFS share (files owned by root:research) chmod/utime by a
        # non-owner fails with EPERM — "PermissionError: [Errno 1] Operation not
        # permitted" after a successful training run. Only the bytes matter here.
        shutil.copyfile(weights, dest)

        # Write metadata to a temp file first, then atomically rename.  The
        # weights are already on disk so an in-flight rename failure cannot
        # produce a partial metadata.json — only a weights file alone, which is
        # indistinguishable from a cancelled job and is cleaned up as an orphan.
        tmp_meta.write_text(
            json.dumps(
                {
                    "model_id": model_id,
                    "job_id": job.id,
                    "engine": "kraken",
                    # The commit behind each stage; "test" is the evaluator that
                    # measured the metrics below (#147).
                    "code": job.code_summary(),
                    "created": utcnow().isoformat(),
                    "weights": dest.name,
                    "source_weights": str(weights),
                    "metrics": metrics.model_dump(),
                    "request": job.request.model_dump(mode="json"),
                    # How much of the selected dataset actually became training
                    # material. The request says which projects were asked for;
                    # this says what arrived — the two differ whenever a page is
                    # dropped or ``max_pages`` bites, and the model card publishes
                    # the second, not the first.
                    "progress": job.progress.model_dump(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        tmp_meta.rename(dest_dir / "metadata.json")

        if self._write_registration(job, {
            "id": model_id,
            "engine": "kraken",
            # Opened by the kraken engine beside the gateway, on the other
            # machine: absolute, and under the mount both of them share.
            "local_path": str(dest),
            "enabled": False,  # promotion gate: #36
            "task": "htr",
            "level": "page",
            # The weights as the gateway understands vram_mb — the .mlmodel
            # file, ~16 MiB — never the training peak, and never 0 (#225).
            "vram_mb": weights_mib(dest),
        }, dest_dir, metrics=metrics) is not None:
            logger.info(
                "registered {} -> {} (disabled until promoted)", model_id, dest)
        return dest

    def _promote(self, job: TrainJob, model_path: Path) -> PromotionResult:
        """Serve one held-out page through the gateway; advertise only if it works.

        kraken models are servable the moment they are registered — the engine
        resolves ``local_path`` to the weights directly (#36) — so this backend
        can actually run the gate, unlike the VLM one whose adapters need merging
        first.
        """
        if not self.settings.gateway_api_key:
            return PromotionResult(
                False, "no gateway_api_key configured, so the gate could not run; the "
                       "model stays registered but disabled (set ATR_TRAIN_GATEWAY_API_KEY)"
            )
        model_id = job.request.model_id
        # Checked again here, not only before registering: a gate on a curated
        # id is answered by the curated model and would pass on its weights.
        clash = self._curated_clash(model_id)
        if clash is not None:
            return PromotionResult(False, f"{clash}; the gate did not run")
        page = held_out_page(self.store.paths(job.id).data)
        # The registration was written moments ago, and the gateway has not
        # read it yet — see promote.py for why the gate asks more than once.
        verdict = promote(
            model_id, page,
            http_recognizer(self.settings.gateway_url, self.settings.gateway_api_key),
            wait_s=self.settings.gateway_registry_wait_s,
            retry_every_s=self.settings.gateway_registry_retry_s,
            sleep=self._gate_sleep,
        )
        if not verdict.promoted:
            return verdict
        # The gate just proved *these* bytes servable, and this is the last
        # moment they are in hand: the next rung overwrites them, and #200's
        # incident was two readings nobody could tell apart afterwards. So the
        # digest is measured here and written in the same rewrite as
        # ``enabled`` (#259). Unreadable weights write no digest, and the
        # promotion stands: a missing field means "not measured", and the gate
        # has already shown the gateway can serve the file.
        weights_digest = self._digest_weights(model_path)
        # The model served, but it is advertised only once its file says so. A
        # rewrite that fails is reported as "not promoted", never raised: the
        # gate never fails a run (runner_base._finish), and the record must not
        # claim a promotion the gateway cannot see.
        try:
            flipped = set_enabled(self.settings.registry_root, model_id, True,
                                  weights_digest=weights_digest)
        except RegistrationError as exc:
            return PromotionResult(
                False, f"the gate passed, but enabling the registration failed: {exc}",
                sample=verdict.sample)
        if not flipped:
            return PromotionResult(
                False, f"the gate passed, but {model_id} has no registration under "
                       f"{self.settings.registry_root} to enable any more",
                sample=verdict.sample)
        logger.info("{} promoted: {!r} (weights {})", model_id, verdict.sample,
                    weights_digest.short() if weights_digest else "not measured")
        return verdict

    def _digest_weights(self, model_path: Path):
        """The digest of what was just registered, or None with the reason logged.

        None is "not measured", and the registration then carries no field —
        never an empty digest, which would validate as a hash of nothing on
        neither side. ``host`` is this trainer's identity, not the hostname:
        the same bytes under the share must read the same from asteraix and
        from a UBELIX node.
        """
        try:
            return digest_weights(model_path, host=self.settings.host_id)
        except (WeightsUnreadable, OSError) as exc:
            logger.warning("{}: weights not digested, the registration carries none: {}",
                           model_path, exc)
            return None


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - process entry point
    return run_job(Pipeline, "Run one kraken training job.", argv)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
