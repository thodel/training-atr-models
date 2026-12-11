"""The trainer's stage pipeline, end to end with fakes (#34).

No GPU, no network, no kraken: ``kraken_train_svc.runner`` keeps ``datasets`` and
the ketos subprocess behind injectable seams, so the whole prepare → compile →
train → test → register sequence runs here. (The older engine services import
torch at module scope and can only be AST-tested — see
tests/test_issue30_engine_failures.py.)
"""

import os
from pathlib import Path

import pytest

from atr_training.contracts import DatasetSpec, KrakenTrainParams, TrainRequest
from atr_training.jobstore import JobStore
from atr_training.registration import read_registration, registration_path, trained_dir

from kraken_train_svc.runner import Pipeline
from atr_training.settings import TrainerSettings

REPO = "dh-unibe/image-text_medieval-scripts_xiv-xv-xvi"
THUN_TRAIN = "GT_Thun-Training_(TEST-DEMO)"
THUN_TEST = "GT_Thun-Test_(DEMO_TEST)"

PAGE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15">
  <Page imageFilename="original.jpg" imageWidth="1600" imageHeight="1067">
    <TextRegion id="r1">
      <TextLine id="l1"><Baseline points="10,40 200,40"/>
        <TextEquiv><Unicode>Item ontfaen van Janne</Unicode></TextEquiv></TextLine>
      <TextLine id="l2"><Baseline points="10,80 200,80"/>
        <TextEquiv><Unicode>van der Straten</Unicode></TextEquiv></TextLine>
    </TextRegion>
  </Page>
</PcGts>
"""
EMPTY_XML = PAGE_XML.replace("Item ontfaen van Janne", "").replace("van der Straten", "")

REPORT = """=== report best_0.9550.mlmodel ===

24680\tCharacters
1234\tErrors
95.00%\tCharacter Accuracy
95.42%\tCharacter Accuracy (Case-insensitive)
81.25%\tWord Accuracy

210\tInsertions
418\tDeletions
606\tSubstitutions
"""


class FakeSource:
    """Yields dataset rows shaped like the real ``Image(decode=False)`` column."""

    def __init__(self, per_role: dict[str, int], empty_every: int | None = None) -> None:
        self.per_role = per_role
        self.empty_every = empty_every
        self.calls: list[tuple[str, list[str]]] = []

    def stream(self, hf_repo, data_files, revision=None):
        self.calls.append((hf_repo, list(data_files)))
        role = "eval" if any(THUN_TEST in f for f in data_files) else "train"
        for i in range(self.per_role.get(role, 0)):
            empty = self.empty_every is not None and i % self.empty_every == 0
            yield {
                "image": {"bytes": b"\xff\xd8" + f"{role}{i}".encode(), "path": f"{i}.jpg"},
                "xml_content": EMPTY_XML if empty else PAGE_XML,
                "filename": f"{role}_{i}.jpg",
                "project_name": THUN_TRAIN if role == "train" else THUN_TEST,
            }


class FakeRunner:
    """Records ketos invocations and fabricates the artifacts each would write."""

    def __init__(self, *, fail_on: str | None = None, exit_code: int = 1,
                 write_arrow: bool = True, write_weights: bool = True,
                 report: str = REPORT) -> None:
        self.commands: list[list[str]] = []
        self.fail_on = fail_on
        self.exit_code = exit_code
        self.write_arrow = write_arrow
        self.write_weights = write_weights
        self.report = report

    def run(self, cmd, log_path: Path, env=None, on_start=None):
        self.commands.append(list(cmd))
        self.env = env
        sub = next(c for c in cmd if c in {"compile", "train", "test"})
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if self.fail_on == sub:
            log_path.write_text(f"boom in {sub}\n", encoding="utf-8")
            return self.exit_code
        if sub == "compile" and self.write_arrow:
            Path(cmd[cmd.index("--output") + 1]).write_bytes(b"ARROW")
        if sub == "train" and self.write_weights:
            out = Path(cmd[cmd.index("--output") + 1])
            out.mkdir(parents=True, exist_ok=True)
            (out / "checkpoint_04-0.9550.ckpt").touch()
            (out / "best_0.9550.mlmodel").write_bytes(b"WEIGHTS")
        if sub == "test":
            log_path.write_text(self.report, encoding="utf-8")
        else:
            log_path.write_text(f"{sub} ok\n", encoding="utf-8")
        return 0

    def commands_named(self, name: str) -> list[list[str]]:
        return [c for c in self.commands if name in c]


@pytest.fixture
def settings(tmp_path: Path) -> TrainerSettings:
    # The registry root exists, as the gateway leaves it; trained/ is the
    # trainer's to create.
    (tmp_path / "registry").mkdir()
    return TrainerSettings(
        jobs_root=tmp_path / "training",
        trained_root=tmp_path / "trained",
        registry_root=tmp_path / "registry",
        checkpoint_root=tmp_path / "local-scratch" / "checkpoints",
        ketos=tmp_path / "ketos",
        min_free_disk_gb=0.0,
        gpu=1,
        # Off by default: these tests are about what each stage does, and a cache
        # hit means two of them do not run. The reuse tests below turn it on
        # deliberately. The root is redirected regardless, so nothing here can
        # reach the real ~/atr-cache even if the flag is flipped by accident.
        artefact_cache=False,
        artefact_cache_root=tmp_path / "artefacts",
    )


@pytest.fixture
def store(settings: TrainerSettings) -> JobStore:
    return JobStore(settings.jobs_root, host_id=settings.host_id)


def request_with(**kw) -> TrainRequest:
    """A request for the pipeline tests.

    ``force=True`` by default: these fixtures run two or three fake pages through
    the whole lifecycle, which is far below what the step-count guard (#72) will
    let through — and rightly so. The guard has its own suite
    (tests/test_training_convergence.py) and its own pipeline tests below; these
    are about the stages, so they opt out rather than pretending to be real runs.
    """
    dataset = kw.pop("dataset", DatasetSpec(
        hf_repo=REPO, train_projects=[THUN_TRAIN], eval_projects=[THUN_TEST]))
    return TrainRequest(model_id=kw.pop("model_id", "kraken-thun-missiven-v1"),
                        dataset=dataset, force=kw.pop("force", True), **kw)


def run_pipeline(store, settings, source, runner, request=None):
    job = store.create(request or request_with())
    return Pipeline(store, settings, runner=runner, source=source).execute(job.id)


# ── happy path ──────────────────────────────────────────────────────────────
def test_full_run_completes_with_metrics(store, settings):
    source = FakeSource({"train": 6, "eval": 2})
    runner = FakeRunner()
    job = run_pipeline(store, settings, source, runner)

    assert job.status == "completed", job.error
    assert job.metrics.cer == pytest.approx(1234 / 24680)
    assert job.metrics.wer == pytest.approx(1 - 0.8125)
    assert [s.name for s in job.stages] == ["prepare", "compile", "train", "test", "register"]
    assert all(s.status == "completed" for s in job.stages)
    assert store.load(job.id).status == "completed"


def test_pages_are_materialized_with_rewritten_xml(store, settings):
    source = FakeSource({"train": 4, "eval": 2})
    job = run_pipeline(store, settings, source, FakeRunner())
    pages = store.paths(job.id).pages

    jpgs = sorted(pages.glob("*.jpg"))
    xmls = sorted(pages.glob("*.xml"))
    assert len(jpgs) == len(xmls) == 6
    assert job.progress.pages_written == 6
    assert job.progress.lines_written == 12  # 2 transcribed lines per page
    # the original bytes are passed through, and the XML points at its sibling
    assert jpgs[0].read_bytes().startswith(b"\xff\xd8")
    assert f'imageFilename="{jpgs[0].name}"' in xmls[0].read_text(encoding="utf-8")
    assert "original.jpg" not in xmls[0].read_text(encoding="utf-8")


def test_eval_projects_become_the_validation_set(store, settings):
    source = FakeSource({"train": 5, "eval": 3})
    job = run_pipeline(store, settings, source, FakeRunner())
    data = store.paths(job.id).data
    train_pages = data.joinpath("pages_train.lst").read_text().splitlines()
    val_pages = data.joinpath("pages_val.lst").read_text().splitlines()

    assert len(train_pages) == 5 and len(val_pages) == 3
    assert not set(train_pages) & set(val_pages)
    # the eval role is streamed from its own data_files glob
    assert any(THUN_TEST in files[0] for _, files in [(r, f) for r, f in source.calls])


def test_without_eval_projects_the_pages_are_split(store, settings):
    source = FakeSource({"train": 10})
    request = request_with(dataset=DatasetSpec(hf_repo=REPO, train_projects=[THUN_TRAIN],
                                               partition=0.8, seed=7))
    job = run_pipeline(store, settings, source, FakeRunner(), request)
    data = store.paths(job.id).data
    assert len(data.joinpath("pages_train.lst").read_text().splitlines()) == 8
    assert len(data.joinpath("pages_val.lst").read_text().splitlines()) == 2


def test_untranscribed_pages_are_skipped(store, settings):
    source = FakeSource({"train": 6, "eval": 2}, empty_every=2)  # half the pages empty
    job = run_pipeline(store, settings, source, FakeRunner())
    assert job.progress.pages_written == 4  # 3 train + 1 eval kept
    assert len(list(store.paths(job.id).pages.glob("*.xml"))) == 4


def test_max_pages_caps_materialization(store, settings):
    source = FakeSource({"train": 50, "eval": 10})
    request = request_with(dataset=DatasetSpec(
        hf_repo=REPO, train_projects=[THUN_TRAIN], eval_projects=[THUN_TEST], max_pages=4))
    job = run_pipeline(store, settings, source, FakeRunner(), request)
    assert job.progress.pages_written == 8  # 4 per role


# ── the commands actually issued ────────────────────────────────────────────
def test_commands_are_the_expected_ketos_calls(store, settings):
    runner = FakeRunner()
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), runner)
    data = store.paths(job.id).data

    compiles = runner.commands_named("compile")
    assert len(compiles) == 2
    assert compiles[0][compiles[0].index("--files") + 1] == str(data / "pages_train.lst")
    assert compiles[0][compiles[0].index("--output") + 1] == str(data / "train.arrow")
    assert compiles[0][compiles[0].index("--format-type") + 1] == "page"

    train = runner.commands_named("train")[0]
    assert train[train.index("--format-type") + 1] == "binary"
    assert train[train.index("--training-data") + 1] == str(data / "train_bin.lst")
    assert train[train.index("--evaluation-data") + 1] == str(data / "val_bin.lst")
    assert train[train.index("--batch-size") + 1] == "256"
    assert train[train.index("--schedule") + 1] == "cosine"   # not 1cycle (#96)
    assert "--load" not in train and "--spec" in train

    test = runner.commands_named("test")[0]
    assert test[test.index("--model") + 1].endswith("best_0.9550.mlmodel")
    assert test[test.index("--test-data") + 1] == str(data / "val_bin.lst")


def test_binary_manifest_points_at_the_arrow_file(store, settings):
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())
    data = store.paths(job.id).data
    assert data.joinpath("train_bin.lst").read_text().strip() == str(data / "train.arrow")


def test_checkpoints_go_to_local_scratch_not_the_job_dir(store, settings):
    """Lightning saves checkpoints via temp-file + rename, which is cross-device
    when the job dir is on the CIFS share — and the fsspec datasets<4 pins cannot
    fall back to a copy."""
    runner = FakeRunner()
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), runner)
    expected = settings.checkpoint_root / job.id

    train = runner.commands_named("train")[0]
    assert train[train.index("--output") + 1] == str(expected)
    assert job.checkpoint_dir == str(expected)
    assert (expected / "best_0.9550.mlmodel").exists()
    # nothing heavy was written into the job directory on the share
    assert not any(store.paths(job.id).checkpoints.iterdir())


@pytest.mark.parametrize("card", [0, 1])
def test_every_stage_runs_on_the_card_the_scheduler_gave_the_job(store, settings, card):
    """26.10.2026 on asteraix: a job allocated card 0 (record `gpus: [0]`, runner
    started with CUDA_VISIBLE_DEVICES=0) ran `ketos train` on card 1, because the
    stage env fell back to ATR_TRAIN_GPU=1. Card 0 idled, the scheduler refused
    card 1 as full, and the next job waited for nothing (#162)."""
    runner = FakeRunner()
    job = store.create(request_with())
    job.gpus = [card]
    store.save(job)
    Pipeline(store, settings, runner=runner,
             source=FakeSource({"train": 4, "eval": 2})).execute(job.id)
    assert runner.env["CUDA_VISIBLE_DEVICES"] == str(card)


def test_child_env_pins_the_training_gpu(store, settings):
    runner = FakeRunner()
    run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), runner)
    assert runner.env["CUDA_VISIBLE_DEVICES"] == "1"  # GPU 0 (RAG) untouched
    # Fragmentation, not the fix for it: 5.72 GiB were reserved-but-unallocated at
    # the OOM in #110, and the hand-run sweep on the box already set this.
    assert runner.env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"


def test_finetuning_passes_a_local_base_model(store, settings, tmp_path):
    base = tmp_path / "base.mlmodel"
    base.write_bytes(b"BASE")
    runner = FakeRunner()
    request = request_with(base_model=str(base),
                           params=KrakenTrainParams(resize="union"))
    run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), runner, request)
    train = runner.commands_named("train")[0]
    assert train[train.index("--load") + 1] == str(base)
    assert train[train.index("--resize") + 1] == "union"
    assert "--spec" not in train


# ── failure modes: nothing may report success it did not earn ───────────────
def test_a_failing_stage_fails_the_job_with_the_log_tail(store, settings):
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}),
                       FakeRunner(fail_on="train", exit_code=3))
    assert job.status == "failed"
    assert "ketos exited 3" in job.error
    assert any("boom in train" in line for line in job.log_tail)
    assert [s.status for s in job.stages if s.name == "train"] == ["failed"]


def test_compile_that_writes_nothing_is_a_failure(store, settings):
    """ketos exiting 0 without an .arrow means every line was empty or the images
    could not be resolved — not a dataset."""
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}),
                       FakeRunner(write_arrow=False))
    assert job.status == "failed" and "produced no train dataset" in job.error


def test_training_without_weights_is_a_failure(store, settings):
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}),
                       FakeRunner(write_weights=False))
    assert job.status == "failed" and "wrote no best_" in job.error


def test_an_unparsable_test_report_is_a_failure(store, settings):
    """No silent success: a model whose error rate we cannot read is not trained."""
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}),
                       FakeRunner(report="Traceback...\nRuntimeError: CUDA OOM\n"))
    assert job.status == "failed"
    assert "could not be parsed" in job.error
    assert job.model_path is None


def test_a_selection_with_no_usable_page_fails(store, settings):
    job = run_pipeline(store, settings, FakeSource({"train": 3, "eval": 1}, empty_every=1),
                       FakeRunner())
    assert job.status == "failed" and "no usable page" in job.error


def test_an_empty_project_selection_never_reaches_the_hub(store, settings):
    source = FakeSource({"train": 4})
    job = run_pipeline(store, settings, source, FakeRunner(),
                       request_with(dataset=DatasetSpec(hf_repo=REPO)))
    assert job.status == "failed" and "selects no train_projects" in job.error
    assert source.calls == []


# ── registration ────────────────────────────────────────────────────────────
def test_register_copies_weights_and_writes_metadata(store, settings):
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())
    dest = settings.trained_root / "kraken-thun-missiven-v1"
    weights = dest / "kraken-thun-missiven-v1.mlmodel"

    assert weights.read_bytes() == b"WEIGHTS"
    assert job.model_path == str(weights)
    meta = (dest / "metadata.json").read_text(encoding="utf-8")
    assert "kraken-thun-missiven-v1" in meta and job.id in meta
    assert '"cer"' in meta


def test_register_does_not_copy_file_metadata(store, settings, monkeypatch):
    """copy2/copy replicate mode+times; on the CIFS share that is EPERM for a
    non-owner, which failed a run that had already trained and evaluated."""
    import shutil as _shutil

    def forbidden(*a, **k):  # pragma: no cover - only runs if the guard fails
        raise AssertionError("register must use copyfile, not copy2/copy")

    monkeypatch.setattr(_shutil, "copy2", forbidden)
    monkeypatch.setattr(_shutil, "copy", forbidden)
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())
    assert job.status == "completed", job.error
    weights = settings.trained_root / "kraken-thun-missiven-v1" / "kraken-thun-missiven-v1.mlmodel"
    assert weights.read_bytes() == b"WEIGHTS"


def test_registered_model_is_disabled_until_promoted(store, settings):
    """Registering is not evidence the gateway can serve it (#36 promotes)."""
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())
    assert sorted(p.name for p in trained_dir(settings.registry_root).iterdir()) == [
        "kraken-thun-missiven-v1.yaml"]
    spec = read_registration(settings.registry_root, "kraken-thun-missiven-v1")
    assert spec.enabled is False
    assert spec.engine == "kraken"
    # Absolute, and the very file the job reports: the kraken engine on the
    # other machine opens this path.
    assert spec.local_path == job.model_path
    assert Path(spec.local_path).is_absolute()
    assert spec.local_path.endswith("kraken-thun-missiven-v1.mlmodel")


def test_a_failed_job_registers_nothing(store, settings):
    run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}),
                 FakeRunner(fail_on="train"))
    assert not trained_dir(settings.registry_root).exists()
    assert not settings.trained_root.joinpath("kraken-thun-missiven-v1").exists()


def test_a_failed_registration_fails_the_job_and_says_where_the_weights_are(
        store, settings, tmp_path):
    """Until #14 a registration that reached nobody still read `completed`.

    Here the registry root is missing — the share not mounted. The job fails,
    and the record says the expensive half is safe and how to finish by hand.
    """
    settings = settings.model_copy(update={"registry_root": tmp_path / "unmounted" / "registry"})
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())

    weights_dir = settings.trained_root / "kraken-thun-missiven-v1"
    weights = weights_dir / "kraken-thun-missiven-v1.mlmodel"
    assert job.status == "failed"
    assert job.error.startswith("StageFailed in register")
    assert [s.status for s in job.stages if s.name == "register"] == ["failed"]
    assert "NOT registered" in job.error
    assert f"weights are already at {weights_dir}" in job.error
    assert "-m atr_training.registration --root" in job.error
    assert str(tmp_path / "unmounted" / "registry") in job.error
    # ... and they are: the startup cleanup keeps a directory with metadata.json.
    assert weights.read_bytes() == b"WEIGHTS"
    assert (weights_dir / "metadata.json").is_file()
    assert job.model_path == str(weights)
    assert not (tmp_path / "unmounted").exists(), "the missing share was built locally"


def test_the_command_in_a_failed_registration_registers_the_model(store, settings, tmp_path):
    """The advice in the message works as written, once the share is back —
    pasted into a shell from another directory, with nothing else on the path."""
    import re
    import subprocess

    missing = tmp_path / "later" / "registry"
    failed = run_pipeline(store, settings.model_copy(update={"registry_root": missing}),
                          FakeSource({"train": 4, "eval": 2}), FakeRunner())
    command = re.search(r"^PYTHONPATH=.*?^EOF$", failed.error, re.S | re.M)
    assert command, failed.error

    missing.mkdir(parents=True)                       # the share is back
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    done = subprocess.run(["bash", "-c", command.group(0)], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    spec = read_registration(missing, "kraken-thun-missiven-v1")
    assert spec.local_path == failed.model_path and spec.enabled is False


# ── the promotion gate's write (#36, #14) ───────────────────────────────────
def _gate_answers(monkeypatch, text: str = "Item ontfaen van Janne",
                  unknown_first: int = 0) -> list[str]:
    """Stand in for the gateway: ``unknown_first`` answers of "404 unknown
    model" (None = forever), then ``text``. Also records the gate's sleeps in
    ``asked.slept`` instead of sleeping."""
    import kraken_train_svc.runner as kraken_runner
    from atr_training.promote import NotYetVisible

    class Asked(list):
        slept: list[float]

    asked = Asked()
    asked.slept = []

    def recognizer(url, key):
        def recognize(model_id, image):
            asked.append(model_id)
            if unknown_first is None or len(asked) <= unknown_first:
                raise NotYetVisible(f"404 unknown model '{model_id}'")
            return text
        return recognize

    monkeypatch.setattr(kraken_runner, "http_recognizer", recognizer)
    monkeypatch.setattr(Pipeline, "_gate_sleep", staticmethod(asked.slept.append))
    return asked


def test_a_passed_gate_enables_the_registration(store, settings, monkeypatch):
    asked = _gate_answers(monkeypatch)
    settings = settings.model_copy(update={"gateway_api_key": "k"})
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())

    assert asked == ["kraken-thun-missiven-v1"]
    assert job.status == "completed", job.error
    assert job.promoted is True
    assert read_registration(settings.registry_root, "kraken-thun-missiven-v1").enabled is True


def test_a_passed_gate_records_the_digest_of_the_weights_it_served(
        store, settings, monkeypatch):
    """#259: the gate is the last moment the weights are in hand, so the file
    that says `enabled: true` also says which bytes that was proven for — the
    digest of the registered copy, with the trainer's host_id and a time."""
    from atr_training.weights_digest import digest_weights

    _gate_answers(monkeypatch)
    settings = settings.model_copy(update={"gateway_api_key": "k", "host_id": "asteraix"})
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())

    assert job.promoted is True, job.promotion_reason
    written = read_registration(settings.registry_root, "kraken-thun-missiven-v1")
    assert written.weights_digest is not None, "the gate wrote no digest"
    assert written.weights_digest.sha256 == digest_weights(written.local_path).sha256, (
        "the digest is not the registered weights'")
    assert written.weights_digest.host == "asteraix"
    assert written.weights_digest.measured_at
    assert [f.name for f in written.weights_digest.files] == ["kraken-thun-missiven-v1.mlmodel"]


def test_weights_rewritten_between_two_promotions_get_two_digests(
        store, settings, monkeypatch):
    """The incident behind serving#200: a finetune rewritten under the same id.
    Two gates over two byte sets must leave two different digests."""
    import kraken_train_svc.runner as kraken_runner

    settings = _promoted_once(store, settings, monkeypatch)
    first = read_registration(settings.registry_root, "kraken-thun-missiven-v1").weights_digest
    real_copy = kraken_runner.shutil.copyfile

    def other_bytes(src, dst):
        real_copy(src, dst)
        Path(dst).write_bytes(b"WEIGHTS, retrained")

    monkeypatch.setattr(kraken_runner.shutil, "copyfile", other_bytes)
    second_job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())

    assert second_job.promoted is True, second_job.promotion_reason
    second = read_registration(settings.registry_root, "kraken-thun-missiven-v1").weights_digest
    assert first is not None and second is not None
    assert first.sha256 != second.sha256


def test_a_gate_over_unreadable_weights_writes_no_digest_and_still_promotes(
        store, settings, monkeypatch):
    """Absent means "not measured". The gate has shown the gateway serves the
    file; an unmeasurable digest is not a reason to hide a model that works,
    and an empty digest would validate as a hash of nothing on neither side."""
    import kraken_train_svc.runner as kraken_runner
    from atr_training.weights_digest import WeightsUnreadable

    _gate_answers(monkeypatch)

    def nothing_here(path, **kw):
        raise WeightsUnreadable(f"{path} holds no weights")

    monkeypatch.setattr(kraken_runner, "digest_weights", nothing_here)
    settings = settings.model_copy(update={"gateway_api_key": "k"})
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())

    assert job.status == "completed", job.error
    assert job.promoted is True, job.promotion_reason
    written = read_registration(settings.registry_root, "kraken-thun-missiven-v1")
    assert written.enabled is True
    assert written.weights_digest is None
    raw = registration_path(settings.registry_root, "kraken-thun-missiven-v1").read_text()
    assert "weights_digest" not in raw


def test_a_gate_that_cannot_rewrite_the_file_does_not_claim_a_promotion(
        store, settings, monkeypatch):
    """The model served, but the gateway advertises what the file says. A
    record saying `promoted` over a file saying `enabled: false` would be the
    #30/#31 confusion again, from the other side. The run itself still counts."""
    import kraken_train_svc.runner as kraken_runner
    from atr_training.registration import RegistrationError

    _gate_answers(monkeypatch)

    def share_gone(root, model_id, enabled=True, **kw):
        raise RegistrationError(registration_path(root, model_id), "Host is down")

    monkeypatch.setattr(kraken_runner, "set_enabled", share_gone)
    settings = settings.model_copy(update={"gateway_api_key": "k"})
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())

    assert job.status == "completed", job.error
    assert job.promoted is False
    assert "gate passed" in job.promotion_reason and "Host is down" in job.promotion_reason
    assert read_registration(settings.registry_root, "kraken-thun-missiven-v1").enabled is False


def test_a_gate_whose_registration_vanished_does_not_claim_a_promotion(
        store, settings, monkeypatch):
    import kraken_train_svc.runner as kraken_runner

    _gate_answers(monkeypatch)
    real = kraken_runner.set_enabled

    def withdrawn_first(root, model_id, enabled=True, **kw):
        registration_path(root, model_id).unlink()
        return real(root, model_id, enabled, **kw)

    monkeypatch.setattr(kraken_runner, "set_enabled", withdrawn_first)
    settings = settings.model_copy(update={"gateway_api_key": "k"})
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())

    assert job.status == "completed", job.error
    assert job.promoted is False
    assert "no registration" in job.promotion_reason


#: What the collapsed probe for #131 scored: the gate got text back and
#: advertised it (#313).
COLLAPSED_REPORT = REPORT.replace("95.00%\tCharacter Accuracy\n", "0.83%\tCharacter Accuracy\n")


def test_a_model_below_the_promotion_threshold_is_not_promoted(
        store, settings, monkeypatch):
    """#313: non-empty text is not enough. Below the threshold the gateway is not
    asked at all, and the registration stays disabled."""
    asked = _gate_answers(monkeypatch, text="d\nd\nd\n¬")
    settings = settings.model_copy(update={"gateway_api_key": "k"})
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}),
                       FakeRunner(report=COLLAPSED_REPORT))

    assert job.status == "completed", job.error
    assert job.metrics.char_accuracy == 0.83
    assert job.promoted is False
    assert "char_accuracy 0.83% is below the 79.00% promotion threshold" in job.promotion_reason
    assert asked == []
    assert read_registration(settings.registry_root, "kraken-thun-missiven-v1").enabled is False


def test_a_promotion_threshold_of_zero_leaves_only_the_gate(store, settings, monkeypatch):
    asked = _gate_answers(monkeypatch)
    settings = settings.model_copy(update={"gateway_api_key": "k",
                                           "promote_min_accuracy": 0.0})
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}),
                       FakeRunner(report=COLLAPSED_REPORT))

    assert job.promoted is True, job.promotion_reason
    assert asked == ["kraken-thun-missiven-v1"]


def test_the_gate_waits_until_the_gateway_has_read_the_registration(
        store, settings, monkeypatch):
    """The gateway learns of trained/<id>.yaml only from a look that a request
    starts and does not wait for, so the first gate request is always a 404
    (#14 review). Asked again, it passes, and the file is flipped."""
    asked = _gate_answers(monkeypatch, unknown_first=2)
    settings = settings.model_copy(update={"gateway_api_key": "k"})
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())

    assert job.status == "completed", job.error
    assert job.promoted is True, job.promotion_reason
    assert len(asked) == 3
    assert asked.slept == [settings.gateway_registry_retry_s] * 2
    assert read_registration(settings.registry_root, "kraken-thun-missiven-v1").enabled is True


def test_a_gateway_that_never_reads_the_registration_leaves_it_disabled(
        store, settings, monkeypatch):
    asked = _gate_answers(monkeypatch, unknown_first=None)
    settings = settings.model_copy(update={
        "gateway_api_key": "k", "gateway_registry_wait_s": 30.0,
        "gateway_registry_retry_s": 10.0})
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())

    assert job.status == "completed", job.error
    assert job.promoted is False
    assert len(asked) == 4 and asked.slept == [10.0] * 3
    assert "never saw trained/kraken-thun-missiven-v1.yaml" in job.promotion_reason
    assert "over 30 s" in job.promotion_reason
    assert read_registration(settings.registry_root, "kraken-thun-missiven-v1").enabled is False


# ── a model_id the gateway will never serve as a trained model ───────────────
CURATED = """models:
  - id: kraken-thun-missiven-v1
    engine: kraken
    zenodo_id: "10.5281/zenodo.1"
"""


def test_a_curated_model_id_is_refused_before_anything_is_copied(store, settings):
    """The gateway skips a trained/<id>.yaml that shadows a curated id, and the
    gate on that id is answered by the curated weights. The overlay's merge()
    refused this (test_shadowing_a_tracked_id_is_a_hard_error); this is where
    that rule lives now."""
    settings.models_config.write_text(CURATED, encoding="utf-8")
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())

    assert job.status == "failed"
    assert job.error.startswith("StageFailed in register")
    assert "is a curated id" in job.error and "Nothing was copied" in job.error
    scratch = Path(job.checkpoint_dir) / "best_0.9550.mlmodel"
    assert f"still at {scratch}" in job.error
    assert scratch.read_bytes() == b"WEIGHTS"
    assert not settings.trained_root.joinpath("kraken-thun-missiven-v1").exists()
    assert not trained_dir(settings.registry_root).exists()


def test_a_gate_on_a_curated_id_does_not_run(store, settings, monkeypatch):
    """Should the id become curated between registering and the gate, the gate
    would pass on the curated model's weights and flip a file nobody reads."""
    asked = _gate_answers(monkeypatch)
    real_register = Pipeline._register

    def register_then_curate(self, job, weights, metrics):
        path = real_register(self, job, weights, metrics)
        settings.models_config.write_text(CURATED, encoding="utf-8")
        return path

    monkeypatch.setattr(Pipeline, "_register", register_then_curate)
    settings = settings.model_copy(update={"gateway_api_key": "k"})
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())

    assert job.status == "completed", job.error
    assert asked == []
    assert job.promoted is False and "is a curated id" in job.promotion_reason
    assert read_registration(settings.registry_root, "kraken-thun-missiven-v1").enabled is False


def test_an_unreadable_curated_registry_does_not_stop_a_registration(store, settings):
    settings.models_config.write_text("models: [unclosed", encoding="utf-8")
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())
    assert job.status == "completed", job.error
    assert read_registration(settings.registry_root, "kraken-thun-missiven-v1") is not None


# ── retraining a model_id that is already registered ────────────────────────
def _promoted_once(store, settings, monkeypatch) -> TrainerSettings:
    _gate_answers(monkeypatch)
    settings = settings.model_copy(update={"gateway_api_key": "k"})
    first = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())
    assert first.promoted is True, first.promotion_reason
    assert read_registration(settings.registry_root, "kraken-thun-missiven-v1").enabled
    return settings


def test_retraining_disables_the_old_registration_before_replacing_its_weights(
        store, settings, monkeypatch):
    """If the final write fails, an `enabled: true` from the earlier promotion
    must not go on advertising weights that never passed the gate."""
    import atr_training.runner_base as runner_base
    import kraken_train_svc.runner as kraken_runner
    from atr_training.registration import RegistrationError

    settings = _promoted_once(store, settings, monkeypatch)
    enabled_at_copy = []
    real_copy = kraken_runner.shutil.copyfile

    def watching_copy(src, dst):
        enabled_at_copy.append(
            read_registration(settings.registry_root, "kraken-thun-missiven-v1").enabled)
        return real_copy(src, dst)

    def share_gone(root, spec):
        raise RegistrationError(registration_path(root, spec["id"]), "Host is down")

    monkeypatch.setattr(kraken_runner.shutil, "copyfile", watching_copy)
    monkeypatch.setattr(runner_base, "write_registration", share_gone)
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())

    assert enabled_at_copy == [False]
    assert job.status == "failed" and "Host is down" in job.error
    assert "previous registration of kraken-thun-missiven-v1 is still on the share " \
           "(enabled: false)" in job.error
    assert read_registration(settings.registry_root, "kraken-thun-missiven-v1").enabled is False


def test_a_registration_that_cannot_be_disabled_keeps_its_weights(
        store, settings, monkeypatch):
    import atr_training.runner_base as runner_base
    import kraken_train_svc.runner as kraken_runner
    from atr_training.registration import RegistrationError

    settings = _promoted_once(store, settings, monkeypatch)
    weights = settings.trained_root / "kraken-thun-missiven-v1" / "kraken-thun-missiven-v1.mlmodel"
    weights.write_bytes(b"PROMOTED")

    def share_gone(root, model_id, enabled=True):
        raise RegistrationError(registration_path(root, model_id), "Host is down")

    def no_copy(src, dst):  # pragma: no cover - only runs if the guard fails
        raise AssertionError("weights replaced under an enabled registration")

    monkeypatch.setattr(runner_base, "set_enabled", share_gone)
    monkeypatch.setattr(kraken_runner.shutil, "copyfile", no_copy)
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())

    assert job.status == "failed"
    assert "could not be read or disabled" in job.error and "Host is down" in job.error
    assert "Nothing was copied" in job.error
    assert weights.read_bytes() == b"PROMOTED"
    assert read_registration(settings.registry_root, "kraken-thun-missiven-v1").enabled is True


# ── weights the gateway could not open ──────────────────────────────────────
def test_weights_off_the_share_are_not_registered(store, settings, monkeypatch):
    """trained_root defaults to local disk. Registered from there, local_path
    names a file idhefix cannot open, and the job used to read `completed`."""
    import atr_training.runner_base as runner_base

    real = runner_base._filesystem_of
    monkeypatch.setattr(runner_base, "_filesystem_of", lambda path: (
        -1 if Path(path).is_relative_to(settings.trained_root) else real(path)))
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())

    weights_dir = settings.trained_root / "kraken-thun-missiven-v1"
    assert job.status == "failed"
    assert "NOT registered" in job.error
    assert f"the weights at {weights_dir} are not on the filesystem of the registry" in job.error
    assert "ATR_TRAIN_TRAINED_ROOT" in job.error
    assert "-m atr_training.registration --root" in job.error
    assert (weights_dir / "metadata.json").is_file()
    assert not trained_dir(settings.registry_root).exists()


def test_weights_beside_the_registry_are_registered(store, settings):
    """The same check passes on one filesystem — every other test here, too."""
    import atr_training.runner_base as runner_base

    assert runner_base._not_beside_the_registry(settings.trained_root.parent,
                                                settings.registry_root) is None
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())
    assert job.status == "completed", job.error


# ── a failed job must carry its evidence, not just its exception type ────────
def test_a_prepare_failure_still_gets_a_log_tail(store, settings):
    """prepare runs in-process and writes no logs/prepare.log, so reading the
    stage log gave an EMPTY log_tail on exactly the failures that are hardest to
    diagnose. A real 11.5-hour prepare died with DatasetGenerationError and the
    record carried the exception type and nothing else."""
    class Exploding:
        calls: list = []

        def stream(self, hf_repo, data_files, revision=None):
            raise RuntimeError("An error occurred while generating the dataset")
            yield  # pragma: no cover - makes this a generator

    job = store.create(request_with())
    # runner.log is where loguru writes for in-process stages
    paths = store.paths(job.id)
    paths.logs.mkdir(parents=True, exist_ok=True)
    (paths.logs / "runner.log").write_text(
        "\n".join(f"line {i}" for i in range(10)) + "\nValueError: I/O operation on closed file\n",
        encoding="utf-8")

    done = Pipeline(store, settings, runner=FakeRunner(), source=Exploding()).execute(job.id)

    assert done.status == "failed"
    assert "DatasetGenerationError" in done.error or "generating the dataset" in done.error
    assert done.log_tail, "a failed job must carry evidence, not just an exception type"
    assert any("closed file" in line for line in done.log_tail)


def test_a_subprocess_stage_still_prefers_its_own_log(store, settings):
    """The fallback must not shadow the stage log when there is one."""
    job = store.create(request_with())
    paths = store.paths(job.id)
    paths.logs.mkdir(parents=True, exist_ok=True)
    (paths.logs / "runner.log").write_text("runner noise\n", encoding="utf-8")

    done = Pipeline(store, settings, runner=FakeRunner(fail_on="train", exit_code=3),
                    source=FakeSource({"train": 4, "eval": 2})).execute(job.id)
    assert done.status == "failed"
    assert any("boom in train" in line for line in done.log_tail)
    assert not any("runner noise" in line for line in done.log_tail)


# ── the step-count guard (#72) ──────────────────────────────────────────────
class TestConvergenceGuard:
    """The guard that would have stopped kraken-thun-missiven-v1 before it spent
    three GPU-hours producing CER 0.98."""

    def test_a_doomed_configuration_never_reaches_compile(self, store, settings):
        """Refused after prepare: compile costs real time and produces nothing
        worth having if the run cannot converge."""
        source = FakeSource({"train": 6, "eval": 2})
        runner = FakeRunner()
        job = run_pipeline(store, settings, source, runner,
                           request=request_with(force=False))

        assert job.status == "failed"
        assert runner.commands_named("compile") == []
        assert runner.commands_named("train") == []

    def test_the_refusal_carries_the_arithmetic(self, store, settings):
        source = FakeSource({"train": 6, "eval": 2})
        job = run_pipeline(store, settings, source, FakeRunner(),
                           request=request_with(force=False))

        assert "step(s) per epoch" in job.error
        assert "optimizer steps" in job.error
        assert "base_model" in job.error          # and how to fix it

    def test_force_runs_it_anyway_and_says_so_on_the_record(self, store, settings):
        """A deliberate smoke test must stay possible — but a CER from a run known
        not to converge should never be read as an ordinary one."""
        source = FakeSource({"train": 6, "eval": 2})
        job = run_pipeline(store, settings, source, FakeRunner(),
                           request=request_with(force=True))

        assert job.status == "completed"
        assert job.convergence_override is not None
        assert "optimizer steps" in job.convergence_override

    def test_a_configuration_that_converges_is_left_alone(self, store, settings):
        """Same pages, batch 1, 500 epochs — enough steps to clear even the
        from-scratch floor, so the guard has nothing to say."""
        source = FakeSource({"train": 6, "eval": 2})
        request = request_with(
            force=False,
            params=KrakenTrainParams(batch_size=1, epochs=500),
        )
        job = run_pipeline(store, settings, source, FakeRunner(), request=request)

        assert job.status == "completed"
        assert job.convergence_override is None
        assert job.progress.total_steps and job.progress.total_steps >= 500

    def test_the_planned_cost_is_recorded_either_way(self, store, settings):
        source = FakeSource({"train": 6, "eval": 2})
        job = run_pipeline(store, settings, source, FakeRunner(),
                           request=request_with(force=True))
        assert job.progress.steps_per_epoch == 1
        assert job.progress.total_steps == job.request.params.epochs

    def test_training_lines_exclude_the_held_out_side(self, store, settings):
        """The guard divides by what is trained on; counting the eval lines too
        would flatter every configuration."""
        source = FakeSource({"train": 6, "eval": 2})
        job = run_pipeline(store, settings, source, FakeRunner(),
                           request=request_with(force=True))
        assert job.progress.train_lines < job.progress.lines_written

    def test_a_line_trainer_counts_its_samples_in_lines(self, store, settings):
        """The counter-test to #264: kraken trains on lines, so the sample count
        the guard divides by is `train_lines` itself and the budget is what it
        always was."""
        source = FakeSource({"train": 6, "eval": 2})
        request = request_with(force=True, params=KrakenTrainParams(batch_size=1, epochs=2))
        job = run_pipeline(store, settings, source, FakeRunner(), request=request)

        assert job.progress.train_samples == job.progress.train_lines > 0
        assert job.progress.steps_per_epoch == job.progress.train_lines
        assert job.progress.total_steps == 2 * job.progress.train_lines


# ── chunked prepare → compile → discard (#39) ───────────────────────────────
class TestChunkedCompile:
    """Peak page-disk is the whole point. Materializing everything and deleting
    afterwards saves nothing — the peak has already happened."""

    @staticmethod
    def chunking_settings(settings, chunk_pages=2):
        settings.chunk_pages = chunk_pages
        return settings

    class WatchingRunner(FakeRunner):
        """Records how many page files exist at each compile call."""

        def __init__(self, pages_root, **kw):
            super().__init__(**kw)
            self.pages_root = pages_root
            self.pages_on_disk: list[int] = []

        def run(self, cmd, log_path, env=None, on_start=None):
            if "compile" in cmd:
                self.pages_on_disk.append(len(list(Path(self.pages_root).rglob("*.jpg"))))
            return super().run(cmd, log_path, env)

    def test_peak_page_disk_never_exceeds_one_chunk(self, store, settings):
        """The assertion #39 asks for. Six train pages at chunk 2: no compile call
        ever sees more than one chunk's pages plus the held-out set."""
        settings = self.chunking_settings(settings, chunk_pages=2)
        source = FakeSource({"train": 6, "eval": 2})
        job = store.create(request_with(force=True))
        runner = self.WatchingRunner(store.paths(job.id).pages)
        Pipeline(store, settings, runner=runner, source=source).execute(job.id)

        train_peaks = runner.pages_on_disk[:-1]          # the last call is val
        assert train_peaks, "no chunk was compiled"
        assert max(train_peaks) <= 2 + 2                 # one chunk + the eval pages

    def test_every_chunk_is_compiled_and_listed_as_one_training_set(self, store, settings):
        """kraken reads a manifest of several binary datasets as one set, so the
        chunks never have to be merged."""
        settings = self.chunking_settings(settings, chunk_pages=2)
        source = FakeSource({"train": 6, "eval": 2})
        job = store.create(request_with(force=True))
        runner = FakeRunner()
        job = Pipeline(store, settings, runner=runner, source=source).execute(job.id)

        assert job.status == "completed"
        arrows = (store.paths(job.id).data / "train_bin.lst").read_text().split()
        assert len(arrows) == 3                          # 6 pages / chunk 2
        assert all(a.endswith(".arrow") for a in arrows)

    def test_the_pages_are_gone_afterwards(self, store, settings):
        settings = self.chunking_settings(settings, chunk_pages=2)
        source = FakeSource({"train": 6, "eval": 2})
        job = store.create(request_with(force=True))
        Pipeline(store, settings, runner=FakeRunner(), source=source).execute(job.id)

        chunk_dirs = list((store.paths(job.id).pages).glob("chunk_*"))
        assert chunk_dirs == []

    def test_without_eval_projects_it_falls_back_and_says_so(self, store, settings):
        """The validation set cannot come from splitting a stream that is being
        consumed and discarded, so a spec without eval_projects materializes
        everything rather than silently ignoring the setting."""
        settings = self.chunking_settings(settings, chunk_pages=2)
        source = FakeSource({"train": 4})
        request = request_with(
            force=True,
            dataset=DatasetSpec(hf_repo=REPO, train_projects=[THUN_TRAIN]),
        )
        job = run_pipeline(store, settings, source, FakeRunner(), request=request)

        assert job.status == "completed"
        assert not (store.paths(job.id).data / "train_plan.json").exists()

    def test_the_request_s_chunk_size_chunks_on_a_trainer_that_does_not(self, store, settings):
        """#25, acceptance 3: ATR_TRAIN_CHUNK_PAGES=0 and chunk_size=2 in the
        request → three chunks of two from six pages, and the plan says 2."""
        assert settings.chunk_pages == 0
        source = FakeSource({"train": 6, "eval": 2})
        request = request_with(force=True, dataset=DatasetSpec(
            hf_repo=REPO, train_projects=[THUN_TRAIN], eval_projects=[THUN_TEST], chunk_size=2))
        job = run_pipeline(store, settings, source, FakeRunner(), request=request)

        assert job.status == "completed"
        arrows = (store.paths(job.id).data / "train_bin.lst").read_text().split()
        assert len(arrows) == 3

    def test_the_request_s_chunk_size_outranks_the_setting(self, store, settings):
        settings = self.chunking_settings(settings, chunk_pages=3)
        source = FakeSource({"train": 6, "eval": 2})
        request = request_with(force=True, dataset=DatasetSpec(
            hf_repo=REPO, train_projects=[THUN_TRAIN], eval_projects=[THUN_TEST], chunk_size=2))
        job = run_pipeline(store, settings, source, FakeRunner(), request=request)
        arrows = (store.paths(job.id).data / "train_bin.lst").read_text().split()
        assert len(arrows) == 3, "chunks of 2, not of 3"

    def test_chunking_off_is_the_old_single_compile(self, store, settings):
        source = FakeSource({"train": 6, "eval": 2})
        job = run_pipeline(store, settings, source, FakeRunner(),
                           request=request_with(force=True))
        arrows = (store.paths(job.id).data / "train_bin.lst").read_text().split()
        assert len(arrows) == 1


# ── reusing a compiled corpus (#109) ────────────────────────────────────────
@pytest.fixture
def caching(settings: TrainerSettings) -> TrainerSettings:
    """The same settings, with the artefact cache on."""
    return settings.model_copy(update={"artefact_cache": True})


def _compiles(runner: FakeRunner) -> int:
    return sum(1 for cmd in runner.commands if "compile" in cmd)


def test_an_identical_selection_is_not_compiled_twice(store, caching):
    # The case this exists for: between 24 August and 5 September the same
    # four-dataset German corpus was compiled eight times, five of those runs
    # differing only in a parameter the train stage reads.
    first = run_pipeline(store, caching, FakeSource({"train": 4, "eval": 2}), FakeRunner())
    second_runner = FakeRunner()
    second = run_pipeline(store, caching, FakeSource({"train": 4, "eval": 2}),
                          second_runner, request_with(model_id="kraken-second-v1"))

    assert first.status == "completed" and second.status == "completed", second.error
    assert _compiles(second_runner) == 0
    assert second.progress.artefact.endswith(first.id)
    assert "reused artefact" in _stage_named(second, "compile").log
    assert "reused artefact" in _stage_named(second, "prepare").log


def test_a_reused_run_trains_on_the_cached_arrows(store, caching):
    # Not copied back into the job: ketos only reads them, and a 41 GB copy per
    # job would give back most of what the cache saves.
    run_pipeline(store, caching, FakeSource({"train": 4, "eval": 2}), FakeRunner())
    second = run_pipeline(store, caching, FakeSource({"train": 4, "eval": 2}),
                          FakeRunner(), request_with(model_id="kraken-second-v1"))

    listed = store.paths(second.id).data.joinpath("train_bin.lst").read_text().strip()
    assert Path(listed).exists()
    assert Path(listed).is_relative_to(caching.artefact_cache_root)


def test_prepare_still_runs_when_the_selection_differs(store, caching):
    run_pipeline(store, caching, FakeSource({"train": 4, "eval": 2}), FakeRunner())
    other = request_with(model_id="kraken-other-v1")
    other.datasets[0].seed = 4242  # a different split of the same pages
    runner = FakeRunner()
    job = run_pipeline(store, caching, FakeSource({"train": 4, "eval": 2}), runner, other)

    assert job.status == "completed", job.error
    assert _compiles(runner) > 0
    assert "built by this job" in job.progress.artefact


def test_the_guards_still_run_against_a_reused_artefact(store, caching):
    # Skipping prepare deletes what both guards measure. The counts and the
    # geometry measurement travel with the artefact so they keep working — a VGSL
    # spec is a *train* parameter and is not part of the key, so a reused corpus
    # can arrive under a spec the guard has something to say about.
    first = run_pipeline(store, caching, FakeSource({"train": 4, "eval": 2}), FakeRunner())
    second = run_pipeline(store, caching, FakeSource({"train": 4, "eval": 2}),
                          FakeRunner(), request_with(model_id="kraken-second-v1"))

    assert second.progress.train_lines == first.progress.train_lines
    assert second.progress.aspect_per_char == pytest.approx(first.progress.aspect_per_char)


def test_a_cache_that_cannot_be_read_only_costs_time(store, caching):
    # Every way this can go wrong has to end in "compile it then". A run that
    # fails because of the cache is strictly worse than one that was slow.
    run_pipeline(store, caching, FakeSource({"train": 4, "eval": 2}), FakeRunner())
    for entry in caching.artefact_cache_root.iterdir():
        (entry / "artefact.json").write_text("{ not json", encoding="utf-8")

    runner = FakeRunner()
    job = run_pipeline(store, caching, FakeSource({"train": 4, "eval": 2}),
                       runner, request_with(model_id="kraken-second-v1"))
    assert job.status == "completed", job.error
    assert _compiles(runner) > 0


def test_caching_off_compiles_every_time(store, settings):
    run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())
    runner = FakeRunner()
    run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}),
                 runner, request_with(model_id="kraken-second-v1"))
    assert _compiles(runner) > 0
    assert not settings.artefact_cache_root.exists()


def _stage_named(job, name):
    return next(s for s in job.stages if s.name == name)


def test_the_run_that_fills_the_cache_moves_its_arrows_there(store, caching):
    # The store moves rather than copies — duplicating 41 GB to cache 41 GB is
    # not an optimisation — so the job that built the artefact reads it from the
    # cache too, through the same path a later job will.
    job = run_pipeline(store, caching, FakeSource({"train": 4, "eval": 2}), FakeRunner())
    data = store.paths(job.id).data

    assert list(data.glob("*.arrow")) == []
    listed = data.joinpath("train_bin.lst").read_text().strip()
    assert Path(listed).is_relative_to(caching.artefact_cache_root)
    assert "built by this job" in job.progress.artefact


# ── a Slurm job and an existing registration (#17, #41) ─────────────────────
def _count_enable_writes(monkeypatch) -> list[tuple]:
    """Every set_enabled the job makes. Byte-identical is not enough on its own:
    disable-then-enable leaves the same bytes behind."""
    import atr_training.registration as registration
    import atr_training.runner_base as runner_base
    import kraken_train_svc.runner as kraken_runner
    writes: list[tuple] = []

    def recording(root, model_id, enabled=True, **kw):
        writes.append((model_id, enabled))
        return registration.set_enabled(root, model_id, enabled, **kw)

    monkeypatch.setattr(runner_base, "set_enabled", recording)
    monkeypatch.setattr(kraken_runner, "set_enabled", recording)
    return writes


def _reregister(settings, model_id, **changes):
    from atr_training.registration import write_registration
    spec = read_registration(settings.registry_root, model_id).model_dump(exclude_none=True)
    spec.update(changes)
    write_registration(settings.registry_root, spec)


def test_a_slurm_retrain_onto_enabled_weights_is_refused_before_training(
        store, settings, monkeypatch):
    """#41: the id is registered and enabled, its local_path inside
    trained_root/<id>. A Slurm job cannot disable it first (#17), so writing there
    would swap the served weights under an enable the gate gave to others.

    Refused up front: nothing compiled, nothing trained, nothing written — a
    UBELIX job must not train for hours to be turned away at register."""
    settings = _promoted_once(store, settings, monkeypatch)
    path = registration_path(settings.registry_root, "kraken-thun-missiven-v1")
    before = path.read_bytes()
    writes = _count_enable_writes(monkeypatch)

    monkeypatch.setenv("SLURM_JOB_ID", "15480898")
    runner = FakeRunner()
    job = store.create(request_with(), host="ubelix")
    job = Pipeline(store, settings, runner=runner,
                   source=FakeSource({"train": 4, "eval": 2})).execute(job.id)

    assert job.status == "failed", job.error
    assert "Refused before training" in job.error
    assert "kraken-thun-missiven-v1 is registered and enabled" in job.error
    assert runner.commands == [], "the job compiled or trained before being refused"
    assert writes == []
    assert path.read_bytes() == before
    assert read_registration(settings.registry_root, "kraken-thun-missiven-v1").enabled


def test_a_slurm_job_leaves_a_registration_elsewhere_alone(store, settings, monkeypatch):
    """#17 still holds where #41 does not apply: an enabled registration whose
    weights live outside this job's directory is neither blocked nor touched —
    no disable, no enable, no registration, the file byte-identical."""
    settings = _promoted_once(store, settings, monkeypatch)
    elsewhere = settings.trained_root.parent / "archive" / "kraken-thun-missiven-v1.mlmodel"
    elsewhere.parent.mkdir(parents=True, exist_ok=True)
    elsewhere.write_bytes(b"OLD")
    _reregister(settings, "kraken-thun-missiven-v1", local_path=str(elsewhere))
    path = registration_path(settings.registry_root, "kraken-thun-missiven-v1")
    before = path.read_bytes()
    writes = _count_enable_writes(monkeypatch)

    monkeypatch.setenv("SLURM_JOB_ID", "15480898")
    job = store.create(request_with(), host="ubelix")
    job = Pipeline(store, settings, runner=FakeRunner(),
                   source=FakeSource({"train": 4, "eval": 2})).execute(job.id)

    assert job.status == "completed", job.error
    assert writes == []
    assert path.read_bytes() == before
    assert elsewhere.read_bytes() == b"OLD"
    assert job.promoted is False
    assert "Slurm job 15480898" in job.promotion_reason
    assert job.registration.startswith("not registered: this ran as Slurm job 15480898")


def test_a_disabled_registration_does_not_block_a_slurm_job(store, settings, monkeypatch):
    """Nothing is advertised, so nothing can be advertised wrongly."""
    from atr_training.registration import set_enabled
    settings = _promoted_once(store, settings, monkeypatch)
    set_enabled(settings.registry_root, "kraken-thun-missiven-v1", False)

    monkeypatch.setenv("SLURM_JOB_ID", "15480898")
    job = store.create(request_with(), host="ubelix")
    job = Pipeline(store, settings, runner=FakeRunner(),
                   source=FakeSource({"train": 4, "eval": 2})).execute(job.id)
    assert job.status == "completed", job.error


def test_a_registration_enabled_while_the_job_ran_is_caught_at_register(
        store, settings, monkeypatch):
    """The up-front check saw a disabled registration; another host promoted it
    while this job trained. The check at register catches that, before a byte
    is copied — and says where the new weights still are."""
    from atr_training.registration import set_enabled
    settings = _promoted_once(store, settings, monkeypatch)
    set_enabled(settings.registry_root, "kraken-thun-missiven-v1", False)
    served = Path(read_registration(settings.registry_root,
                                    "kraken-thun-missiven-v1").local_path)
    served_before = served.read_bytes()

    class PromotedMeanwhile(FakeRunner):
        def run(self, cmd, log_path, env=None, on_start=None):
            if "test" in cmd:
                set_enabled(settings.registry_root, "kraken-thun-missiven-v1", True)
            return super().run(cmd, log_path, env)

    monkeypatch.setenv("SLURM_JOB_ID", "15480898")
    runner = PromotedMeanwhile()
    job = store.create(request_with(), host="ubelix")
    job = Pipeline(store, settings, runner=runner,
                   source=FakeSource({"train": 4, "eval": 2})).execute(job.id)

    assert job.status == "failed", job.error
    assert "is registered and enabled" in job.error
    assert "Nothing was copied or registered" in job.error
    assert any("train" in c for c in runner.commands), "this one did train"
    assert served.read_bytes() == served_before, "the served weights were replaced"


def test_a_slurm_job_still_refuses_a_curated_id(store, settings, monkeypatch):
    # Reading the registry is allowed on UBELIX; the curated check is a read.
    import atr_training.runner_base as runner_base
    monkeypatch.setenv("SLURM_JOB_ID", "15480898")
    monkeypatch.setattr(runner_base.BasePipeline, "_curated_clash",
                        lambda self, model_id: f"{model_id} is curated")
    job = store.create(request_with(), host="ubelix")
    job = Pipeline(store, settings, runner=FakeRunner(),
                   source=FakeSource({"train": 4, "eval": 2})).execute(job.id)
    assert job.status == "failed" and "is curated" in job.error



# ── the Slurm job's copy of the weights to the share (#441) ─────────────────
def test_slurm_job_stages_a_verified_copy_of_the_weights_on_the_share(
        store, settings, monkeypatch):
    """#441: the register stage copies the weights to the share and verifies the
    copy — file list and sizes — and the record and the note name it."""
    monkeypatch.setenv("SLURM_JOB_ID", "900001")
    share = settings.trained_root.parent / "share-tracked"
    settings.ubelix_share_trained = share
    job = store.create(request_with(), host="ubelix")
    job = Pipeline(store, settings, runner=FakeRunner(),
                   source=FakeSource({"train": 4, "eval": 2})).execute(job.id)
    assert job.status == "completed", job.error
    weights = settings.trained_root / "kraken-thun-missiven-v1"
    copied = share / "kraken-thun-missiven-v1"
    assert job.model_path_share == str(copied)
    for name in ("kraken-thun-missiven-v1.mlmodel", "metadata.json"):
        assert (copied / name).read_bytes() == (weights / name).read_bytes()
    assert job.error_hint is None
    assert job.registration.startswith("not registered: this ran as Slurm job 900001")
    assert "verified the copy" in job.registration
    assert str(copied) in job.registration


def test_slurm_job_replaces_a_stale_share_copy_of_the_same_model_id(
        store, settings, monkeypatch):
    """#441: a rerun of the same model id gets a clean copy, not a mixture of old
    and new — the same rule the engines apply to a stale trained_root/<id>.
    """
    monkeypatch.setenv("SLURM_JOB_ID", "900002")
    share = settings.trained_root.parent / "share-tracked"
    settings.ubelix_share_trained = share
    stale = share / "kraken-thun-missiven-v1"
    stale.mkdir(parents=True)
    (stale / "old-file-that-no-longer-exists.bin").write_bytes(b"OLD")
    job = store.create(request_with(), host="ubelix")
    job = Pipeline(store, settings, runner=FakeRunner(),
                   source=FakeSource({"train": 4, "eval": 2})).execute(job.id)
    assert job.status == "completed", job.error
    assert not (stale / "old-file-that-no-longer-exists.bin").exists()
    assert (stale / "kraken-thun-missiven-v1.mlmodel").read_bytes() == b"WEIGHTS"


def test_slurm_job_fails_the_stage_when_the_share_copy_does_not_match(
        store, settings, monkeypatch):
    """#441: a torn copy fails the register stage with the difference named; the
    scratch weights are untouched, so nothing half-copied gets served."""
    import shutil
    real_copyfile = shutil.copyfile
    share_dir = settings.trained_root.parent / "share-tracked" / "kraken-thun-missiven-v1"

    def torn_copyfile(src, dst, *args, **kwargs):
        real_copyfile(src, dst, *args, **kwargs)
        if str(dst).startswith(str(share_dir)) and str(src).endswith(".mlmodel"):
            Path(dst).write_bytes(b"WEIG")  # a torn copy, the way a share can tear

    monkeypatch.setattr(shutil, "copyfile", torn_copyfile)
    monkeypatch.setenv("SLURM_JOB_ID", "900003")
    settings.ubelix_share_trained = settings.trained_root.parent / "share-tracked"
    job = store.create(request_with(), host="ubelix")
    job = Pipeline(store, settings, runner=FakeRunner(),
                   source=FakeSource({"train": 4, "eval": 2})).execute(job.id)
    assert job.status == "failed"
    assert "does not match the source" in job.error
    assert "size differs" in job.error
    assert job.model_path_share is None
    weights = settings.trained_root / "kraken-thun-missiven-v1"
    assert (weights / "kraken-thun-missiven-v1.mlmodel").read_bytes() == b"WEIGHTS"


def test_slurm_job_completes_with_a_warning_when_the_share_target_is_unreachable(
        store, settings, monkeypatch):
    """#441: an unreachable share does not fail the run — the record says so
    loudly (error_hint plus the note) and the weights stay on scratch until the
    30-day purge decides for them."""
    monkeypatch.setenv("SLURM_JOB_ID", "900004")
    blocked = settings.trained_root.parent / "blocked"
    blocked.write_bytes(b"not a directory")
    settings.ubelix_share_trained = blocked / "trained-ubelix"
    job = store.create(request_with(), host="ubelix")
    job = Pipeline(store, settings, runner=FakeRunner(),
                   source=FakeSource({"train": 4, "eval": 2})).execute(job.id)
    assert job.status == "completed", job.error
    assert job.model_path_share is None
    assert "share copy" in job.error_hint
    assert job.registration.startswith("not registered: this ran as Slurm job 900004")
    assert "WARNING (#441)" in job.registration
    assert "unreachable or not writable" in job.registration
    weights = settings.trained_root / "kraken-thun-missiven-v1"
    assert (weights / "kraken-thun-missiven-v1.mlmodel").read_bytes() == b"WEIGHTS"


def test_asteraix_view_translates_only_the_share_prefix(tmp_path):
    """#441: the note spells the share the way the acting machine opens it — and
    never rewrites a path that is not on the share."""
    share = Path("/storage/research/wbkolleg_dh_1/Textrecognition_Training/trained-ubelix/m")
    assert Pipeline._asteraix_view(share) == \
        "/mnt/wbkolleg_dh_1/Textrecognition_Training/trained-ubelix/m"
    other = tmp_path / "somewhere" / "else"
    assert Pipeline._asteraix_view(other) == str(other)


# ── two datasets share one index space (#28) ────────────────────────────────
class TwoRepos:
    """Two repos, both selected whole from their train projects.

    ``empty_in_a`` marks pages of the first repo that carry no text line;
    ``materialize`` skips those — and still spends an index on each.
    """

    def __init__(self, rows_a: int, empty_in_a: set[int], rows_b: int) -> None:
        self.rows_a, self.empty_in_a, self.rows_b = rows_a, empty_in_a, rows_b

    def stream(self, hf_repo, data_files, revision=None):
        first = hf_repo.endswith("_a")
        count = self.rows_a if first else self.rows_b
        for i in range(count):
            empty = first and i in self.empty_in_a
            yield {
                "image": {"bytes": b"\xff\xd8" + f"{hf_repo}{i}".encode(),
                          "path": f"{i}.jpg"},
                "xml_content": EMPTY_XML if empty else PAGE_XML,
                "filename": f"{'a' if first else 'b'}_{i}.jpg",
                "project_name": THUN_TRAIN,
            }


def _two_dataset_run(store, settings, source) -> tuple:
    """Run only the multi-dataset materialize, and report the indices it used."""
    from atr_training.contracts import DatasetSpec
    specs = [DatasetSpec(hf_repo="dh-unibe/image-text_a", train_projects=[THUN_TRAIN]),
             DatasetSpec(hf_repo="dh-unibe/image-text_b", train_projects=[THUN_TRAIN])]
    job = store.create(request_with(datasets=specs))
    paths = store.paths(job.id)
    paths.pages.mkdir(parents=True, exist_ok=True)
    Pipeline(store, settings, runner=FakeRunner(), source=source)._prepare_multi(
        job, specs, paths)
    indices = sorted(int(p.name.split("_")[0]) for p in paths.pages.glob("*.xml"))
    return job, indices


def test_the_second_dataset_starts_after_every_index_the_first_consumed(store, settings):
    """A skipped page still spends an index (``prepare.materialize`` counts both).

    Numbering the second dataset from the pages *written* made the two ranges
    overlap: here B would start at 4 while A's pages run to 6, so three indices
    would carry a page from each dataset and no reader could tell them apart.
    """
    job, indices = _two_dataset_run(store, settings,
                                    TwoRepos(rows_a=7, empty_in_a={1, 3, 5}, rows_b=4))
    # A: 7 rows, 3 of them empty → written at 0, 2, 4, 6; B starts at 7.
    assert indices == [0, 2, 4, 6, 7, 8, 9, 10]
    counts = [dc.model_dump() if hasattr(dc, "model_dump") else dict(dc)
              for dc in job.progress.dataset_counts]
    assert [(c["pages_written"], c["pages_skipped"]) for c in counts] == [(4, 3), (4, 0)]


def test_the_spans_of_that_run_hold_exactly_their_own_pages(store, settings):
    """The writer's arithmetic and eval_subset's reader agree, page for page."""
    from atr_training.eval_subset import attribute, source_spans
    job, indices = _two_dataset_run(store, settings,
                                    TwoRepos(rows_a=7, empty_in_a={1, 3, 5}, rows_b=4))
    counts = [dc.model_dump() if hasattr(dc, "model_dump") else dict(dc)
              for dc in job.progress.dataset_counts]
    spans = source_spans(counts)
    assert spans == [("a", 0, 7), ("b", 7, 11)]
    # One document per page: `attribute` places a document by majority vote, so a
    # single document spanning both datasets would be ambiguous by construction.
    owner = attribute([f"data/pages/{i:06d}_d{i}_0001_999.jpg" for i in indices], spans)
    assert sorted(owner.values()).count("a") == 4
    assert sorted(owner.values()).count("b") == 4
    assert len(owner) == len(indices), "a page fell outside every span"


def test_the_convergence_guard_gets_a_line_count_for_a_multi_dataset_run(store, settings):
    """#72 reads ``train_lines``; without it the guard returns None and refuses
    nothing, however small the run."""
    job, _ = _two_dataset_run(store, settings,
                              TwoRepos(rows_a=7, empty_in_a={1, 3, 5}, rows_b=4))
    assert job.progress.train_lines > 0
    assert job.progress.train_lines <= job.progress.lines_written


# ── the benchmark stage, which kraken did not have (#124) ───────────────────
#
# Until #124 `benchmark_cer` was the VLM backend's alone, so no kraken run could
# report a number against a named held-out set. What it could report was `cer` on
# its own validation split — a different set per job. That is why
# kraken-medieval-german-v2's 0.2131 had to be measured by hand afterwards.

BENCHMARK_REPORT = """=== report best_0.9550.mlmodel ===

882255\tCharacters
188022\tErrors
78.69\t%Character Accuracy
40.30%\tWord Accuracy
"""


class BenchmarkRunner(FakeRunner):
    """Answers the split test and the benchmark test with different reports."""

    def run(self, cmd, log_path: Path, env=None, on_start=None):
        code = super().run(cmd, log_path, env=env)
        if "test" in cmd and "benchmark" in log_path.name:
            log_path.write_text(BENCHMARK_REPORT, encoding="utf-8")
        return code


def benchmark_request(**kw):
    from atr_training.contracts import BenchmarkSpec, KrakenTrainParams

    return request_with(params=KrakenTrainParams(benchmarks=[BenchmarkSpec(
        hf_repo=REPO, project=THUN_TEST, label="german-medieval-v1")]), **kw)


def test_a_run_without_benchmarks_is_unchanged(store, settings):
    """Down to the stage list: the whole point is that this path is opt-in."""
    job = run_pipeline(store, settings, FakeSource({"train": 6, "eval": 2}), FakeRunner())
    assert job.status == "completed", job.error
    assert [s.name for s in job.stages] == ["prepare", "compile", "train", "test", "register"]
    assert job.metrics.benchmark_cer is None and job.metrics.measured_on is None


def test_a_benchmark_is_compiled_and_scored(store, settings):
    runner = BenchmarkRunner()
    job = run_pipeline(store, settings, FakeSource({"train": 6, "eval": 2}), runner,
                       request=benchmark_request())

    assert job.status == "completed", job.error
    assert job.metrics.benchmark_cer == pytest.approx(188022 / 882255)
    assert job.metrics.measured_on == "german-medieval-v1"
    # The split CER is still the split's, and still reported beside it.
    assert job.metrics.cer == pytest.approx(1234 / 24680)


def test_the_benchmark_goes_through_the_same_ketos_calls_as_the_corpus(store, settings):
    """A second, private evaluation route would measure that route as much as it
    measures the model, and the number is meant to sit next to the split's."""
    runner = BenchmarkRunner()
    run_pipeline(store, settings, FakeSource({"train": 6, "eval": 2}), runner,
                 request=benchmark_request())

    compiles = [c for c in runner.commands_named("compile")
                if Path(c[c.index("--output") + 1]).name.startswith("benchmark_")]
    tests = [c for c in runner.commands_named("test")
             if Path(c[c.index("--test-data") + 1]).name.startswith("benchmark_")]
    assert len(compiles) == 1 and len(tests) == 1
    assert compiles[0][compiles[0].index("--format-type") + 1] == "page"
    assert tests[0][tests[0].index("--format-type") + 1] == "binary"
    assert tests[0][tests[0].index("--normalization") + 1] == "NFD"


def test_a_contaminated_benchmark_is_refused_before_it_is_measured(store, settings):
    """A CER over documents the model trained on is a memory test. It must
    produce no number at all, not one that is then explained.

    The benchmark here names the project the run trains on, which is the mistake
    the guard exists for: `BenchmarkSpec` used to claim the held-out registry
    prevented it, and the registry only knows the docIds written into it by hand.
    """
    from atr_training.contracts import BenchmarkSpec, KrakenTrainParams

    request = request_with(
        dataset=DatasetSpec(hf_repo=REPO, train_projects=[THUN_TRAIN]),
        params=KrakenTrainParams(benchmarks=[BenchmarkSpec(
            hf_repo=REPO, project=THUN_TRAIN, label="contaminated")]))
    job = run_pipeline(store, settings, FakeSource({"train": 6}), BenchmarkRunner(),
                       request=request)

    assert job.status == "failed"
    assert "shares" in job.error and "document" in job.error


def test_an_unparsable_benchmark_report_does_not_lose_the_run(store, settings):
    """The split CER is already measured and the model is trained either way.
    What must not happen is a missing benchmark passing for a clean one."""
    class Mute(FakeRunner):
        def run(self, cmd, log_path: Path, env=None, on_start=None):
            code = super().run(cmd, log_path, env=env)
            if "test" in cmd and "benchmark" in log_path.name:
                log_path.write_text("no report here\n", encoding="utf-8")
            return code

    job = run_pipeline(store, settings, FakeSource({"train": 6, "eval": 2}), Mute(),
                       request=benchmark_request())
    assert job.status == "completed", job.error
    assert job.metrics.cer == pytest.approx(1234 / 24680)
    assert job.metrics.benchmark_cer is None and job.metrics.measured_on is None
