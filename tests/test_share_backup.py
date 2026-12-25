"""A Slurm job backs its weights up to the share before scratch forgets them (#441)."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pytest

from atr_training import share_backup
from atr_training.contracts import DatasetSpec, Metrics, TrainRequest
from atr_training.jobstore import JobStore
from atr_training.registration import registration_path
from atr_training.settings import TrainerSettings
from atr_training.share_backup import (
    BackupError,
    as_seen_on_service_hosts,
    back_up,
    back_up_record,
    difference,
    inventory,
)

REPO = Path(__file__).resolve().parents[1]
QWEN35 = "Qwen/Qwen3.5-9B"


def _weights(root: Path, model_id: str = "m") -> Path:
    w = root / "scratch" / "trained" / model_id
    (w / "sub").mkdir(parents=True)
    (w / "adapter_model.safetensors").write_bytes(b"\0" * 1000)
    (w / "sub" / "tokenizer.json").write_text("{}")
    (w / "metadata.json").write_text('{"model_id": "m"}')
    return w


# ── the copy ────────────────────────────────────────────────────────────────

def test_the_copy_holds_every_file_at_its_size(tmp_path):
    w = _weights(tmp_path)
    copy = back_up(w, tmp_path / "share" / "trained-ubelix", "m")
    assert copy == tmp_path / "share" / "trained-ubelix" / "m"
    assert inventory(copy) == inventory(w) and len(inventory(copy)) == 3
    assert not list(copy.parent.glob(".m.partial-*")), "no half copy left behind"


def test_nothing_to_copy_is_refused(tmp_path):
    with pytest.raises(BackupError, match="not a directory"):
        back_up(tmp_path / "absent", tmp_path / "share", "m")
    (tmp_path / "empty").mkdir()
    with pytest.raises(BackupError, match="holds no files"):
        back_up(tmp_path / "empty", tmp_path / "share", "m")


def test_an_earlier_copy_is_renamed_aside_not_deleted(tmp_path):
    w = _weights(tmp_path)
    share = tmp_path / "share"
    old = share / "m"
    old.mkdir(parents=True)
    (old / "adapter_model.safetensors").write_text("the earlier run")
    now = datetime(2026, 12, 14, 8, 0, tzinfo=UTC)
    back_up(w, share, "m", now=now)
    kept = share / "m.previous-20261214T080000Z" / "adapter_model.safetensors"
    assert kept.read_text() == "the earlier run"
    assert (share / "m" / "metadata.json").exists()


def test_a_copy_that_differs_is_refused_and_leaves_nothing_named(tmp_path, monkeypatch):
    w = _weights(tmp_path)
    real = shutil.copyfile

    def short(src, dst, *a, **k):
        out = real(src, dst, *a, **k)
        if str(src).endswith(".safetensors"):
            Path(dst).write_bytes(b"\0" * 10)     # a truncated write
        return out

    monkeypatch.setattr(share_backup.shutil, "copyfile", short)
    with pytest.raises(BackupError, match="adapter_model.safetensors: 10 bytes, not 1000"):
        back_up(w, tmp_path / "share", "m")
    assert not (tmp_path / "share" / "m").exists()
    assert not list((tmp_path / "share").glob(".m.partial-*"))
    assert inventory(w)["adapter_model.safetensors"] == 1000, "the source is untouched"


def test_an_unwritable_share_raises_and_leaves_scratch_alone(tmp_path, monkeypatch):
    w = _weights(tmp_path)

    def refuse(*a, **k):
        raise PermissionError("read-only")

    monkeypatch.setattr(share_backup.shutil, "copytree", refuse)
    with pytest.raises(OSError):
        back_up(w, tmp_path / "share", "m")
    assert len(inventory(w)) == 3


def test_difference_names_what_is_missing_extra_and_short():
    assert difference({"a": 1, "b": 2}, {"a": 1, "b": 2}) == []
    assert difference({"a": 1, "b": 2}, {"b": 3, "c": 1}) == [
        "missing a", "unexpected c", "b: 3 bytes, not 2"]


def test_the_share_is_named_as_asteraix_mounts_it():
    p = Path("/storage/research/wbkolleg_dh_1/Textrecognition_Training/trained-ubelix/m")
    assert as_seen_on_service_hosts(p) == Path(
        "/mnt/wbkolleg_dh_1/Textrecognition_Training/trained-ubelix/m")
    assert as_seen_on_service_hosts(Path("/scratch/x")) == Path("/scratch/x")


# ── the setting ─────────────────────────────────────────────────────────────

def test_an_empty_backup_root_is_unset_and_a_relative_one_refused(tmp_path):
    base = {"_env_file": None, "trained_root": tmp_path / "t", "registry_root": tmp_path / "r"}
    assert TrainerSettings(**base, share_backup_root="").share_backup_root is None
    assert TrainerSettings(**base).share_backup_root is None
    with pytest.raises(ValueError, match="share_backup_root must be an absolute path"):
        TrainerSettings(**base, share_backup_root="trained-ubelix")


# ── the register stage of a Slurm job ───────────────────────────────────────

def _pipeline(tmp_path: Path, backup_root: Path | None):
    from vlm_train_svc.runner import Pipeline
    registry_root = tmp_path / "share-mnt" / "registry"
    registry_root.mkdir(parents=True)
    settings = TrainerSettings(
        _env_file=None, jobs_root=tmp_path / "jobs", trained_root=tmp_path / "scratch" / "trained",
        registry_root=registry_root, checkpoint_root=tmp_path / "ckpt",
        share_backup_root=backup_root)
    store = JobStore(settings.jobs_root, host_id=settings.host_id)
    pipeline = Pipeline(store, settings)
    pipeline._slurm_job_id = "20261214"
    return pipeline, store, registry_root


def _job(store, model_id="ladder-med-qwen35-9b-v3"):
    return store.create(TrainRequest(
        engine="vllm", model_id=model_id, force=True, base_model=QWEN35,
        dataset=DatasetSpec(hf_repo="dh-unibe/x", train_projects=["p"])))


def _spec(weights: Path, model_id: str) -> dict:
    return {"id": model_id, "engine": "vllm", "local_path": str(weights),
            "base_model": QWEN35, "enabled": False, "level": "line"}


def test_a_slurm_job_backs_up_and_names_the_copy(tmp_path):
    share = tmp_path / "share-ubelix" / "trained-ubelix"
    pipeline, store, root = _pipeline(tmp_path, share)
    job = _job(store)
    w = _weights(tmp_path, "ladder-med-qwen35-9b-v3")
    assert pipeline._write_registration(job, _spec(w, job.request.model_id), w,
                                        metrics=Metrics(cer=0.14)) is None
    assert job.share_copy == str(share / "ladder-med-qwen35-9b-v3")
    assert inventory(Path(job.share_copy)) == inventory(w)
    note = job.registration
    assert "checked file by file" in note and "ON SCRATCH ONLY" not in note
    served = root.parent / "training_folder" / "trained" / "ladder-med-qwen35-9b-v3"
    assert f"cp -r {share / 'ladder-med-qwen35-9b-v3'} {served.parent}/" in note
    assert f"local_path: {served}" in note, "the hand registration names the served copy"
    assert "max_num_seqs: 64" in note and "vllm_venv: vllm-next" in note
    assert not registration_path(root, "ladder-med-qwen35-9b-v3").exists(), "never the registry (#17)"


def test_a_failed_backup_does_not_fail_the_run_and_says_so_first(tmp_path):
    blocker = tmp_path / "share-ubelix"
    blocker.write_text("a file where the share should be")
    pipeline, store, _ = _pipeline(tmp_path, blocker / "trained-ubelix")
    job = _job(store)
    w = _weights(tmp_path, "ladder-med-qwen35-9b-v3")
    assert pipeline._write_registration(job, _spec(w, job.request.model_id), w) is None
    assert job.share_copy is None
    assert "THE WEIGHTS ARE ON SCRATCH ONLY (the copy to" in job.registration
    assert "after 30 days" in job.registration and str(w) in job.registration


def test_without_a_backup_root_the_note_says_scratch_only(tmp_path):
    pipeline, store, _ = _pipeline(tmp_path, None)
    job = _job(store)
    w = _weights(tmp_path, "ladder-med-qwen35-9b-v3")
    pipeline._write_registration(job, _spec(w, job.request.model_id), w)
    assert job.share_copy is None
    assert "no share_backup_root is set (ATR_TRAIN_SHARE_BACKUP_ROOT)" in job.registration


def test_the_share_copy_survives_the_record(tmp_path):
    share = tmp_path / "share-ubelix" / "trained-ubelix"
    pipeline, store, _ = _pipeline(tmp_path, share)
    job = _job(store)
    w = _weights(tmp_path, "ladder-med-qwen35-9b-v3")
    pipeline._write_registration(job, _spec(w, job.request.model_id), w)
    store.save(job)
    assert store.load(job.id).share_copy == str(share / "ladder-med-qwen35-9b-v3")


# ── the record: which pages the run trained on (serving-atr-inference#182) ───

BUILDER = "20261026T204200Z-builder"
ADOPTER = "20261027T051642Z-adopter"


def _run(jobs: Path, job_id: str, *lists: str, artefact: str | None = None) -> Path:
    job_dir = jobs / job_id
    (job_dir / "data").mkdir(parents=True)
    (job_dir / "job.json").write_text(json.dumps({"id": job_id, "progress": {"artefact": artefact}}))
    for name in lists:
        (job_dir / "data" / name).write_text(f"{name} of {job_id}\n")
    return job_dir


def _files(root: Path) -> list[str]:
    return sorted(inventory(root))


def test_the_record_holds_the_lists_and_not_the_compiled_corpus(tmp_path):
    run = _run(tmp_path / "jobs", BUILDER, "pages_train.lst", "pages_val.lst",
               "pages_reserved.lst", "train.jsonl", "lines_train.jsonl")
    copy = back_up_record(run, tmp_path / "share")
    assert copy == tmp_path / "share" / "_jobs" / BUILDER
    assert _files(copy) == ["data/pages_reserved.lst", "data/pages_train.lst",
                            "data/pages_val.lst", "job.json"]
    assert (copy / "data" / "pages_train.lst").read_text() == f"pages_train.lst of {BUILDER}\n"


def test_a_chunked_run_and_a_line_run_bring_what_they_have(tmp_path):
    chunked = _run(tmp_path / "jobs", BUILDER, "pages_train_0.lst", "pages_train_1.lst",
                   "train_plan.json")
    assert "data/train_plan.json" in _files(back_up_record(chunked, tmp_path / "share"))
    lines = _run(tmp_path / "jobs", ADOPTER, "lines_train.jsonl")
    assert "data/lines_train.jsonl" in _files(back_up_record(lines, tmp_path / "share"))


def test_an_adopted_corpus_brings_the_builders_record(tmp_path):
    """olmocr2-…-px4m-native-v1 trained on the corpus of blb-page-v1: its own
    directory never held a list, and only the builder's says what it saw."""
    _run(tmp_path / "jobs", BUILDER, "pages_train.lst",
         artefact="a13c1a924f9a built by this job, stored in 2 min")
    run = _run(tmp_path / "jobs", ADOPTER, artefact=f"a13c1a924f9a reused, built by {BUILDER}")
    back_up_record(run, tmp_path / "share")
    assert _files(tmp_path / "share" / "_jobs") == [
        f"{BUILDER}/data/pages_train.lst", f"{BUILDER}/job.json", f"{ADOPTER}/job.json"]


def test_the_copied_record_answers_the_boundary_check(tmp_path):
    """The reason for the layout: the check reads the copy as a job store."""
    from atr_training.heldout_boundary import Verdict, check_run, load_today
    held = load_today()
    document = sorted(held.documents)[0]
    run = _run(tmp_path / "jobs", BUILDER)
    (run / "data" / "pages_train.lst").write_text(
        f"data/pages/000001_{document}_0001_1.xml\n")
    there = check_run(back_up_record(run, tmp_path / "share"), store="share", held=held)
    here = check_run(run, store="scratch", held=held)
    assert there.verdict is here.verdict is not Verdict.GONE
    assert there.manifest == "pages_train.lst" and there.entries == here.entries == 1


def test_a_slurm_job_leaves_its_record_on_the_share(tmp_path):
    share = tmp_path / "share-ubelix" / "trained-ubelix"
    pipeline, store, _ = _pipeline(tmp_path, share)
    job = _job(store)
    (store.paths(job.id).root / "data").mkdir(exist_ok=True)
    (store.paths(job.id).root / "data" / "pages_train.lst").write_text("a.xml\n")
    w = _weights(tmp_path, "ladder-med-qwen35-9b-v3")
    pipeline._write_registration(job, _spec(w, job.request.model_id), w)
    assert _files(share / "_jobs" / job.id) == ["data/pages_train.lst", "job.json"]
    assert "PAGE LISTS" not in job.registration


def test_a_record_that_cannot_be_copied_costs_neither_the_run_nor_the_weights(tmp_path):
    share = tmp_path / "share-ubelix" / "trained-ubelix"
    share.mkdir(parents=True)
    (share / "_jobs").write_text("a file where the records should be")
    pipeline, store, _ = _pipeline(tmp_path, share)
    job = _job(store)
    w = _weights(tmp_path, "ladder-med-qwen35-9b-v3")
    pipeline._write_registration(job, _spec(w, job.request.model_id), w)
    assert job.share_copy == str(share / "ladder-med-qwen35-9b-v3")
    assert "THE PAGE LISTS ARE ON SCRATCH ONLY" in job.registration
    assert "checked file by file" in job.registration


# ── the sbatch files ────────────────────────────────────────────────────────

@pytest.mark.parametrize("name", ["train.sbatch", "train_resumable.sbatch", "prepare.sbatch",
                                  "kraken_train.sbatch", "kraken_prepare.sbatch"])
def test_every_ubelix_job_that_registers_passes_the_backup_root(name):
    text = (REPO / "ubelix" / name).read_text()
    assert ("export ATR_TRAIN_SHARE_BACKUP_ROOT=/storage/research/wbkolleg_dh_1/"
            "Textrecognition_Training/trained-ubelix") in text
    assert '--env ATR_TRAIN_SHARE_BACKUP_ROOT="$ATR_TRAIN_SHARE_BACKUP_ROOT"' in text
    assert "--bind /storage/research:/storage/research" in text, "the container must see the share"
