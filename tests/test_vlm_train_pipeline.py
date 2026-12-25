"""The VLM stage pipeline, end to end with fakes.

No GPU, no network, no transformers: ``vlm_train_svc.runner`` keeps ``datasets``
and the training subprocesses behind injectable seams, so the whole
prepare → compile → train → test → register sequence runs here. The counterpart
of tests/test_train_svc_pipeline.py, and deliberately shaped like it — the two
backends share a lifecycle, so they should be provably the same lifecycle.

PIL is a gateway dependency (pyproject), so the real cropping runs here too.
"""

import json
from pathlib import Path

import pytest
from PIL import Image

from atr_training.contracts import (
    VLM_MAX_SAMPLE_CHARS,
    VLM_PIXEL_BUDGET,
    DatasetSpec,
    TrainRequest,
    VlmTrainParams,
)
from atr_training.jobstore import JobStore
from atr_training.registration import read_registration, trained_dir
from atr_training.settings import TrainerSettings
from atr_training.vlm_cmd import ADAPTER_CONFIG
from atr_training.vlm_dataset import read_jsonl

from vlm_train_svc.runner import Pipeline

REPO = "dh-unibe/image-text_medieval-scripts_xiv-xv-xvi"
THUN_TRAIN = "GT_Thun-Training_(TEST-DEMO)"
THUN_TEST = "GT_Thun-Test_(DEMO_TEST)"

PAGE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15">
  <Page imageFilename="original.jpg" imageWidth="400" imageHeight="300">
    <TextRegion id="r1">
      <TextLine id="l1"><Coords points="10,20 380,20 380,70 10,70"/>
        <TextEquiv><Unicode>Item ontfaen van Janne</Unicode></TextEquiv></TextLine>
      <TextLine id="l2"><Coords points="10,100 380,100 380,150 10,150"/>
        <TextEquiv><Unicode>van der Straten</Unicode></TextEquiv></TextLine>
    </TextRegion>
  </Page>
</PcGts>
"""
EMPTY_XML = PAGE_XML.replace("Item ontfaen van Janne", "").replace("van der Straten", "")


def _jpeg_bytes(width: int = 400, height: int = 300) -> bytes:
    import io

    buf = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(buf, format="JPEG")
    return buf.getvalue()


REPORT = {
    "samples": 4, "chars": 1000, "errors": 55, "words": 200, "word_errors": 20,
    "cer": 0.055, "wer": 0.1,
}


class FakeSource:
    """Yields dataset rows shaped like the real ``Image(decode=False)`` column."""

    def __init__(self, per_role: dict[str, int], empty_every: int | None = None,
                 long_page_chars: int | None = None,
                 short_page_chars: int | None = None) -> None:
        self.per_role = per_role
        self.empty_every = empty_every
        #: Make the first page of each role carry a transcription this long, to
        #: stand in for the 32,477-character page that killed the German run.
        self.long_page_chars = long_page_chars
        #: Make the *second* page of each role carry a transcription this short,
        #: to stand in for the medieval corpus's folio numbers and marginalia.
        self.short_page_chars = short_page_chars
        self.calls: list[tuple[str, list[str]]] = []

    def stream(self, hf_repo, data_files, revision=None):
        self.calls.append((hf_repo, list(data_files)))
        role = "eval" if any(THUN_TEST in f for f in data_files) else "train"
        for i in range(self.per_role.get(role, 0)):
            empty = self.empty_every is not None and i % self.empty_every == 0
            xml = EMPTY_XML if empty else PAGE_XML
            if self.long_page_chars and i == 0 and not empty:
                xml = PAGE_XML.replace("Item ontfaen van Janne",
                                       "w" * self.long_page_chars)
            if self.short_page_chars and i == 1 and not empty:
                # Both lines, so the *page* sample is short too — the real short
                # samples are folio numbers on an otherwise empty leaf.
                xml = (PAGE_XML.replace("Item ontfaen van Janne", "w" * self.short_page_chars)
                               .replace("van der Straten", "w" * self.short_page_chars))
            yield {
                "image": {"bytes": _jpeg_bytes(), "path": f"{i}.jpg"},
                "xml_content": xml,
                "filename": f"{role}_{i}.jpg",
                "project_name": THUN_TRAIN if role == "train" else THUN_TEST,
            }


class FakeRunner:
    """Records the training/eval invocations and fabricates what each would write."""

    def __init__(self, *, fail_on: str | None = None, exit_code: int = 1,
                 write_adapter: bool = True, write_report: bool = True,
                 report: dict | str | None = None,
                 processor_config: dict | None = None) -> None:
        self.commands: list[list[str]] = []
        #: What ``processor.save_pretrained`` would leave beside the adapter.
        self.processor_config = processor_config
        self.env: dict | None = None
        self.fail_on = fail_on
        self.exit_code = exit_code
        self.write_adapter = write_adapter
        self.write_report = write_report
        self.report = REPORT if report is None else report

    def _kind(self, cmd: list[str]) -> str:
        return "train" if "train_qlora" in cmd[cmd.index("-m") + 1] else "test"

    def run(self, cmd, log_path: Path, env=None, on_start=None):
        self.commands.append(list(cmd))
        self.env = env
        kind = self._kind(cmd)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if self.fail_on == kind:
            log_path.write_text(f"boom in {kind}\n", encoding="utf-8")
            return self.exit_code
        if kind == "train" and self.write_adapter:
            out = Path(cmd[cmd.index("--output-dir") + 1])
            out.mkdir(parents=True, exist_ok=True)
            (out / ADAPTER_CONFIG).write_text('{"r": 64}', encoding="utf-8")
            (out / "adapter_model.safetensors").write_bytes(b"ADAPTER")
            (out / "checkpoint-10").mkdir(exist_ok=True)  # must not be copied
            if self.processor_config is not None:
                (out / "processor_config.json").write_text(
                    json.dumps(self.processor_config), encoding="utf-8")
        if kind == "test" and self.write_report:
            report = Path(cmd[cmd.index("--report") + 1])
            report.parent.mkdir(parents=True, exist_ok=True)
            body = self.report if isinstance(self.report, str) else json.dumps(self.report)
            report.write_text(body, encoding="utf-8")
        log_path.write_text(f"{kind} ok\n", encoding="utf-8")
        return 0

    def command(self, kind: str) -> list[str]:
        return next(c for c in self.commands if self._kind(c) == kind)


@pytest.fixture
def settings(tmp_path: Path) -> TrainerSettings:
    venvs = tmp_path / "venvs"
    (venvs / "vlm-train" / "bin").mkdir(parents=True)
    (venvs / "vlm-train" / "bin" / "python").touch()
    (tmp_path / "registry").mkdir()
    return TrainerSettings(
        jobs_root=tmp_path / "training",
        trained_root=tmp_path / "trained",
        registry_root=tmp_path / "registry",
        checkpoint_root=tmp_path / "local-scratch" / "checkpoints",
        venvs_root=venvs,
        min_free_disk_gb=0.0,
        gpu=1,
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
    return TrainRequest(engine="vllm", model_id=kw.pop("model_id", "qwen3vl-thun-v1"),
                        dataset=dataset, force=kw.pop("force", True), **kw)


def run_pipeline(store, settings, source, runner, request=None):
    job = store.create(request or request_with())
    return Pipeline(store, settings, runner=runner, source=source).execute(job.id)


# ── happy path ──────────────────────────────────────────────────────────────
def test_full_run_completes_with_metrics(store, settings):
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())

    assert job.status == "completed", job.error
    assert job.metrics.cer == pytest.approx(55 / 1000)
    assert job.metrics.wer == pytest.approx(0.1)
    assert job.metrics.samples == 4
    assert [s.name for s in job.stages] == ["prepare", "compile", "train", "test", "register"]
    assert all(s.status == "completed" for s in job.stages)


def test_the_lifecycle_matches_the_kraken_backend(store, settings):
    """Same five stages, same statuses — the envelope is engine-agnostic by design
    (docs/TRAINING_PLAN.md §4), and a divergence here would break that promise."""
    from kraken_train_svc.runner import Pipeline as KrakenPipeline

    assert [s.name for s in run_pipeline(
        store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner()).stages] == \
        ["prepare", "compile", "train", "test", "register"]
    from atr_training.runner_base import BasePipeline

    # the same BasePipeline; kraken has the gateway gate in front of it (#37)
    assert Pipeline.__mro__[1] is BasePipeline and BasePipeline in KrakenPipeline.__mro__


# ── compile: samples and crops ──────────────────────────────────────────────
def test_line_granularity_writes_one_crop_per_transcribed_line(store, settings):
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())
    paths = store.paths(job.id)

    train = list(read_jsonl(paths.data / "train.jsonl"))
    val = list(read_jsonl(paths.data / "val.jsonl"))
    assert len(train) == 8 and len(val) == 4      # 2 lines per page
    assert job.progress.samples_written == 12
    assert all(s.source_type == "line" and s.bbox is None for s in train)

    # every crop is a real JPEG of the right region: x 10..380 and y 20..70,
    # padded by 8 and clamped to the 400×300 page → 2..388 by 12..78
    first = paths.root / train[0].image
    assert first.exists()
    with Image.open(first) as crop:
        assert crop.size == (386, 66)
    assert train[0].text == "Item ontfaen van Janne"


def test_a_crop_never_runs_off_the_page(store, settings):
    """PIL pads an out-of-bounds box with black, and a black band is a worse
    training signal than a slightly tighter crop."""
    source = FakeSource({"train": 4, "eval": 2})
    original = source.stream
    # a line flush against the right and bottom edges of the 400×300 page
    edge = PAGE_XML.replace('points="10,100 380,100 380,150 10,150"',
                            'points="10,250 400,250 400,300 10,300"')

    def stream(hf_repo, data_files, revision=None):
        for row in original(hf_repo, data_files, revision):
            yield {**row, "xml_content": edge}

    source.stream = stream
    job = run_pipeline(store, settings, source, FakeRunner())
    paths = store.paths(job.id)
    for sample in read_jsonl(paths.data / "train.jsonl"):
        with Image.open(paths.root / sample.image) as crop:
            assert crop.width <= 400 and crop.height <= 300


def test_page_granularity_trains_on_whole_pages(store, settings):
    request = request_with(params=VlmTrainParams(granularity="page"))
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}),
                       FakeRunner(), request)
    samples = list(read_jsonl(store.paths(job.id).data / "train.jsonl"))

    assert len(samples) == 4  # one per page, not per line
    assert samples[0].text == "Item ontfaen van Janne\nvan der Straten"
    assert all(s.source_type == "page" for s in samples)
    assert not (store.paths(job.id).data / "crops").exists()


def test_the_split_is_page_disjoint(store, settings):
    """Line samples from one page must not straddle the split: same hand, same
    layout, often the same words — it would flatter the CER."""
    request = request_with(dataset=DatasetSpec(hf_repo=REPO, train_projects=[THUN_TRAIN],
                                               partition=0.75, seed=7))
    job = run_pipeline(store, settings, FakeSource({"train": 8}), FakeRunner(), request)
    data = store.paths(job.id).data
    train_pages = {s.page for s in read_jsonl(data / "train.jsonl")}
    val_pages = {s.page for s in read_jsonl(data / "val.jsonl")}
    assert train_pages and val_pages
    assert not train_pages & val_pages


# ── the commands actually issued ────────────────────────────────────────────
def test_commands_use_the_vlm_venv_and_the_compiled_jsonl(store, settings):
    runner = FakeRunner()
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), runner)
    data = store.paths(job.id).data
    expected_python = str(settings.venvs_root / "vlm-train" / "bin" / "python")

    train = runner.command("train")
    assert train[0] == expected_python
    assert train[train.index("--base-model") + 1] == "Qwen/Qwen3-VL-8B-Instruct"

    # The corpus is stored in the artefact cache as compile finishes, and the run
    # that filled it trains against it there — one path, exercised on the run
    # that builds an entry as well as on the runs that hit it (#109). What has to
    # hold either way is that --data-root is the directory the manifests resolve
    # against, not the job.
    train_jsonl = Path(train[train.index("--train-jsonl") + 1])
    val_jsonl = Path(train[train.index("--val-jsonl") + 1])
    assert train_jsonl.name == "train.jsonl" and val_jsonl.parent == train_jsonl.parent
    assert train[train.index("--data-root") + 1] == str(train_jsonl.parent.parent)
    assert (train_jsonl.parent.parent / "data" / "pages").is_dir()

    test = runner.command("test")
    assert test[0] == expected_python
    assert test[test.index("--adapter") + 1] == str(settings.checkpoint_root / job.id)
    assert test[test.index("--report") + 1] == str(data / "eval_report.json")


def test_checkpoints_go_to_local_scratch_not_the_job_dir(store, settings):
    """Same reason as the kraken backend: the trainer saves via temp-file+rename,
    which is cross-device when the job dir is on the CIFS share."""
    runner = FakeRunner()
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), runner)
    expected = settings.checkpoint_root / job.id

    assert runner.command("train")[runner.command("train").index("--output-dir") + 1] == \
        str(expected)
    assert job.checkpoint_dir == str(expected)
    assert not any(store.paths(job.id).checkpoints.iterdir())


def test_child_env_pins_the_training_gpu(store, settings):
    runner = FakeRunner()
    run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), runner)
    assert runner.env["CUDA_VISIBLE_DEVICES"] == "1"  # GPU 0 (RAG) untouched
    # Fragmentation, not the fix for it: 5.72 GiB were reserved-but-unallocated at
    # the OOM in #110, and the hand-run sweep on the box already set this.
    assert runner.env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"


# ── failure modes: nothing may report success it did not earn ───────────────
def test_a_failing_stage_fails_the_job_with_the_log_tail(store, settings):
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}),
                       FakeRunner(fail_on="train", exit_code=3))
    assert job.status == "failed"
    assert "exited 3" in job.error
    assert any("boom in train" in line for line in job.log_tail)


def test_training_without_an_adapter_is_a_failure(store, settings):
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}),
                       FakeRunner(write_adapter=False))
    assert job.status == "failed" and "no LoRA adapter" in job.error


def test_a_missing_report_is_a_failure(store, settings):
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}),
                       FakeRunner(write_report=False))
    assert job.status == "failed" and "wrote no report" in job.error


def test_an_unparsable_report_is_a_failure(store, settings):
    """No silent success: a model whose error rate we cannot read is not trained."""
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}),
                       FakeRunner(report="Traceback...\nRuntimeError: CUDA OOM\n"))
    assert job.status == "failed"
    assert "no readable CER" in job.error
    assert job.model_path is None


def test_pages_without_line_geometry_fail_compile(store, settings):
    """A PageXML with transcriptions but no Coords and no Baseline cannot produce
    a crop — better a named failure than an empty training set."""
    source = FakeSource({"train": 4, "eval": 2})
    no_coords = PAGE_XML.replace('<Coords points="10,20 380,20 380,70 10,70"/>', "") \
                        .replace('<Coords points="10,100 380,100 380,150 10,150"/>', "")
    original = source.stream

    def stream(hf_repo, data_files, revision=None):
        for row in original(hf_repo, data_files, revision):
            yield {**row, "xml_content": no_coords}

    source.stream = stream
    job = run_pipeline(store, settings, source, FakeRunner())
    assert job.status == "failed" and "no usable line geometry" in job.error


def test_an_empty_project_selection_never_reaches_the_hub(store, settings):
    source = FakeSource({"train": 4})
    job = run_pipeline(store, settings, source, FakeRunner(),
                       request_with(dataset=DatasetSpec(hf_repo=REPO)))
    assert job.status == "failed" and "selects no train_projects" in job.error
    assert source.calls == []


# ── registration ────────────────────────────────────────────────────────────
def test_register_copies_the_adapter_and_writes_metadata(store, settings):
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())
    dest = settings.trained_root / "qwen3vl-thun-v1"

    assert (dest / "adapter_model.safetensors").read_bytes() == b"ADAPTER"
    assert (dest / ADAPTER_CONFIG).exists()
    assert not (dest / "checkpoint-10").exists()  # trainer state is not the adapter
    assert job.model_path == str(dest)

    meta = json.loads((dest / "metadata.json").read_text(encoding="utf-8"))
    assert meta["engine"] == "vllm"
    assert meta["base_model"] == "Qwen/Qwen3-VL-8B-Instruct"
    assert meta["granularity"] == "line"
    assert meta["metrics"]["cer"] == pytest.approx(0.055)
    assert "merge_loras" in meta["adapter"]


def test_a_rerun_replaces_the_adapter_rather_than_mixing_it(store, settings):
    """An adapter is a set of files; leaving a previous run's behind would serve a
    silent mixture of two trainings."""
    run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())
    stale = settings.trained_root / "qwen3vl-thun-v1" / "stale_shard.safetensors"
    stale.write_bytes(b"OLD")

    run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())
    assert not stale.exists()


def test_registered_model_is_disabled_and_carries_its_prompt(store, settings):
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())
    assert [p.name for p in trained_dir(settings.registry_root).iterdir()] == [
        "qwen3vl-thun-v1.yaml"]
    spec = read_registration(settings.registry_root, "qwen3vl-thun-v1")

    assert spec.engine == "vllm"
    assert spec.enabled is False        # not servable until merged, then promoted
    assert spec.base_model == "Qwen/Qwen3-VL-8B-Instruct"
    assert spec.level == "line"
    # scripts/merge_loras.py on idhefix finds the adapter here
    assert spec.local_path == job.model_path == str(settings.trained_root / "qwen3vl-thun-v1")
    # serving with different wording than it was tuned on is a silent shift
    assert spec.prompt and "ranscribe" in spec.prompt


def test_the_registration_carries_the_scale_the_model_trained_at(store, settings):
    """The gateway replays spec.max_pixels, else its level default. A job
    trained at its own budget and served at the default is the silent shift
    behind the 3-to-36-character readings (serving#140) — so the budget the
    job trained at is written, whether it was set or defaulted."""
    run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner(),
                 request=request_with(model_id="qwen3vl-default-v1"))
    run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner(),
                 request=request_with(model_id="qwen3vl-own-budget-v1",
                                      params=VlmTrainParams(max_pixels=512 * 32 * 32)))

    default = read_registration(settings.registry_root, "qwen3vl-default-v1")
    own = read_registration(settings.registry_root, "qwen3vl-own-budget-v1")
    assert default.max_pixels == VLM_PIXEL_BUDGET["line"]
    assert own.max_pixels == 512 * 32 * 32


GEMMA4 = "google/gemma-4-E4B-it"
#: transformers 5.17's layout of a saved Gemma 4 processor: the image settings
#: nested under image_processor, the step apply_visual_budget set among them.
GEMMA4_PROCESSOR = {"image_processor": {"max_soft_tokens": 140, "patch_size": 16,
                                        "pooling_kernel_size": 3}}


def _gemma_settings(settings) -> None:
    tf5 = settings.venvs_root / "vlm-train-tf5" / "bin"
    tf5.mkdir(parents=True, exist_ok=True)
    (tf5 / "python").touch()


def test_a_gemma_registration_carries_its_trained_step_and_its_pixels(store, settings):
    """#83/#86: a Gemma 4 LoRA must be served at the max_soft_tokens step it
    trained at. Asked for the line budget (262 144 px), the processor rounded up
    to step 140, which carries 140 * 48**2 = 322 560 px — that, not the request,
    is what the registration says, and the step goes to vLLM as a kwarg."""
    _gemma_settings(settings)
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}),
                       FakeRunner(processor_config=GEMMA4_PROCESSOR),
                       request=request_with(model_id="gemma4-line-v1", base_model=GEMMA4))
    assert job.status == "completed", job.error

    spec = read_registration(settings.registry_root, "gemma4-line-v1")
    assert spec.max_pixels == 140 * 48 * 48 != VLM_PIXEL_BUDGET["line"]
    assert spec.vllm_args == ["--mm-processor-kwargs", '{"max_soft_tokens": 140}']
    assert spec.vllm_venv == "vllm-next"


def test_a_gemma_adapter_without_its_processor_config_is_not_registered(store, settings):
    """No step to serve at means no registration, rather than one vLLM would
    serve at its default 1120 — the CER 0.90 of #86."""
    _gemma_settings(settings)
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner(),
                       request=request_with(model_id="gemma4-noproc-v1", base_model=GEMMA4))
    assert job.status == "failed"
    assert "max_soft_tokens" in job.error
    assert not (trained_dir(settings.registry_root) / "gemma4-noproc-v1.yaml").exists()


def test_a_qwen_registration_keeps_the_requested_budget_and_no_kwarg(store, settings):
    """A Qwen processor bounds pixels rather than stepping them: its saved
    config has no max_soft_tokens, and nothing about its registration changes."""
    run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}),
                 FakeRunner(processor_config={"image_processor": {
                     "patch_size": 16, "merge_size": 2, "max_pixels": 262144}}))
    spec = read_registration(settings.registry_root, "qwen3vl-thun-v1")
    assert spec.max_pixels == VLM_PIXEL_BUDGET["line"]
    assert spec.vllm_args is None


def test_the_trained_step_is_read_from_either_processor_file(tmp_path):
    from vlm_train_svc.runner import trained_soft_tokens

    assert trained_soft_tokens(tmp_path) is None
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(
        {"max_soft_tokens": 560, "patch_size": 16, "pooling_kernel_size": 3}),
        encoding="utf-8")
    assert trained_soft_tokens(tmp_path) == (560, 560 * 48 * 48)
    (tmp_path / "processor_config.json").write_text(json.dumps(GEMMA4_PROCESSOR),
                                                    encoding="utf-8")
    assert trained_soft_tokens(tmp_path) == (140, 322560)


def test_the_registration_carries_a_generation_budget_only_when_the_job_set_one(
        store, settings):
    """1536 is this repo's evaluation default for a page; the gateway's serving
    default is 4096, clamped to the context. Writing ours for every model would
    cut served pages short (#131); a budget someone chose travels with the model."""
    run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner(),
                 request=request_with(model_id="qwen3vl-default-v1"))
    run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner(),
                 request=request_with(model_id="qwen3vl-long-v1",
                                      params=VlmTrainParams(max_new_tokens=700)))

    default_file = trained_dir(settings.registry_root) / "qwen3vl-default-v1.yaml"
    assert "max_new_tokens" not in default_file.read_text(encoding="utf-8")
    assert read_registration(settings.registry_root, "qwen3vl-long-v1").max_new_tokens == 700


def test_a_failed_job_registers_nothing(store, settings):
    run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}),
                 FakeRunner(fail_on="train"))
    assert not trained_dir(settings.registry_root).exists()
    assert not settings.trained_root.joinpath("qwen3vl-thun-v1").exists()


def test_a_failed_registration_fails_the_job_and_says_where_the_adapter_is(
        store, settings, tmp_path):
    """A day of QLoRA is not lost because the share was away for a minute."""
    settings = settings.model_copy(update={"registry_root": tmp_path / "unmounted"})
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())

    dest = settings.trained_root / "qwen3vl-thun-v1"
    assert job.status == "failed"
    assert f"weights are already at {dest}" in job.error
    assert "-m atr_training.registration --root" in job.error
    assert (dest / "adapter_model.safetensors").read_bytes() == b"ADAPTER"
    assert (dest / "metadata.json").is_file()


# ── samples too long to afford (#110) ───────────────────────────────────────
def test_an_unaffordable_page_is_dropped_at_compile(store, settings):
    # One page of 32,477 characters tokenized to 14,411 tokens and asked
    # cross-entropy for 8.16 GiB in a single allocation, killing
    # 20260908T101611Z-qwen3vl-german-pages-v1 at step 785 of 2355, 11h24m in.
    request = request_with(params=VlmTrainParams(granularity="page"))
    job = run_pipeline(store, settings,
                       FakeSource({"train": 4, "eval": 2}, long_page_chars=32477),
                       FakeRunner(), request)

    assert job.status == "completed", job.error
    samples = list(read_jsonl(store.paths(job.id).data / "train.jsonl"))
    assert len(samples) == 3  # the fourth was the long one
    assert all(len(s.text) <= VLM_MAX_SAMPLE_CHARS["page"] for s in samples)


def test_the_validation_side_is_filtered_too(store, settings):
    # The page that killed the German run was in val, not train — it died in the
    # eval loop at 927/1396.
    request = request_with(params=VlmTrainParams(granularity="page"))
    job = run_pipeline(store, settings,
                       FakeSource({"train": 4, "eval": 2}, long_page_chars=32477),
                       FakeRunner(), request)
    val = list(read_jsonl(store.paths(job.id).data / "val.jsonl"))
    assert all(len(s.text) <= VLM_MAX_SAMPLE_CHARS["page"] for s in val)


def test_the_drop_and_the_outlier_land_on_the_job_record(store, settings):
    # Measured before the drop: the record has to show what the corpus contained,
    # not what survived. The outlier is the finding.
    request = request_with(params=VlmTrainParams(granularity="page"))
    job = run_pipeline(store, settings,
                       FakeSource({"train": 4, "eval": 2}, long_page_chars=32477),
                       FakeRunner(), request)

    assert job.progress.long_samples == 2  # one per role
    assert job.progress.max_sample_chars >= 32477


def test_an_ordinary_corpus_loses_nothing(store, settings):
    request = request_with(params=VlmTrainParams(granularity="page"))
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}),
                       FakeRunner(), request)
    assert job.progress.long_samples == 0
    assert job.progress.max_sample_chars == len("Item ontfaen van Janne\nvan der Straten")


# ── recovery snapshots (#119) ───────────────────────────────────────────────
#
# `20260909T190659Z-qwen3vl-german-pages-v2` trained 8 h 50 m, reached step 628 of
# 2352, died in a network outage, and left an empty checkpoint directory:
# `save_strategy="epoch"` with `epochs: 1` is one write, after the last step.

from vlm_train_svc.train_qlora import recovery_interval  # noqa: E402


def test_the_german_corpus_run_lands_on_the_floor():
    """The real numbers, measured on `…-german-pages-v3`: 12,538 train samples at
    batch 1 x accumulate 16 is **784 steps per epoch** — not the 2,352 on the
    progress bar, which is the three-epoch ceiling from `max_epochs`. 784 // 20 is
    39, below the floor, so for this corpus the floor decides and a snapshot lands
    every 50 steps, about every 45 minutes.

    The fraction earns its keep on a longer epoch, not this one."""
    assert recovery_interval(784) == 50
    assert 784 // 20 < 50          # the fraction is not what is binding here


def test_the_fraction_binds_once_an_epoch_is_long_enough():
    assert recovery_interval(2352) == 117
    assert recovery_interval(4000) == 200


def test_a_short_epoch_gets_none():
    """A snapshot at step 50 of 52 is written work that saves nothing — the
    Trainer's own epoch-end save is a few steps away."""
    assert recovery_interval(52) == 0
    assert recovery_interval(99) == 0


def test_the_interval_is_bounded_at_both_ends():
    assert recovery_interval(100) == 50           # floor, not 100//20 == 5
    assert recovery_interval(1_000_000) == 500    # ceiling


def test_it_scales_with_the_epoch_rather_than_being_a_constant():
    """The whole defect: a constant that suits a 52-step smoke run is worthless on
    a 2,352-step corpus run."""
    assert recovery_interval(4000) > recovery_interval(2000) > recovery_interval(1000)


# ── samples too short to teach anything but stopping ────────────────────────
def test_a_short_training_sample_is_dropped_when_a_floor_is_set(store, settings):
    request = request_with(params=VlmTrainParams(granularity="page", min_train_chars=8))
    job = run_pipeline(store, settings,
                       FakeSource({"train": 4, "eval": 2}, short_page_chars=3),
                       FakeRunner(), request)

    assert job.status == "completed", job.error
    train = list(read_jsonl(store.paths(job.id).data / "train.jsonl"))
    assert all(len(s.text) >= 8 for s in train)
    assert job.progress.short_samples == 1


def test_the_validation_side_keeps_its_short_samples(store, settings):
    # The opposite of the long filter, and deliberately so. Dropping the short
    # tail from validation would remove the samples the model finds easiest and
    # flatter the CER, and would make it incomparable with every earlier run.
    request = request_with(params=VlmTrainParams(granularity="page", min_train_chars=8))
    job = run_pipeline(store, settings,
                       FakeSource({"train": 4, "eval": 2}, short_page_chars=3),
                       FakeRunner(), request)

    val = list(read_jsonl(store.paths(job.id).data / "val.jsonl"))
    assert any(len(s.text) < 8 for s in val), "validation must not be filtered"


def test_no_floor_by_default_keeps_every_short_sample(store, settings):
    request = request_with(params=VlmTrainParams(granularity="page"))
    job = run_pipeline(store, settings,
                       FakeSource({"train": 4, "eval": 2}, short_page_chars=3),
                       FakeRunner(), request)

    train = list(read_jsonl(store.paths(job.id).data / "train.jsonl"))
    assert any(len(s.text) < 8 for s in train)
    assert job.progress.short_samples in (0, None)


def test_a_floor_that_empties_the_training_set_fails_the_job(store, settings):
    # Better a failed compile than a run that trains on nothing and reports a
    # CER against a validation set it never saw a comparable sample of.
    request = request_with(params=VlmTrainParams(granularity="page",
                                                 min_train_chars=100_000))
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}),
                       FakeRunner(), request)
    assert job.status == "failed"
    assert "min_train_chars" in (job.error or "")


# ── reusing a compiled corpus (#109) ─────────────────────────────────────────

def _corpus_of(runner) -> Path:
    """Where the train command says the corpus is."""
    train = runner.command("train")
    return Path(train[train.index("--train-jsonl") + 1]).parent


def test_the_compiled_corpus_is_stored_in_the_cache(store, settings):
    """The backend was held out of the cache on a reason that expired.

    "The VLM backend's JSONL samples name image paths inside the job directory"
    stopped being true when #117 gave the trainer an explicit --data-root: the
    samples have named data/pages/<file>.jpg relative to that root ever since.
    The docstring outlived the reason, and every page-level run re-materialized
    36 GB — v4 paid 80 minutes for it three times on 15.09.2026.
    """
    runner = FakeRunner()
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), runner)
    corpus = _corpus_of(runner)

    assert corpus != store.paths(job.id).data          # it trained out of the cache
    assert corpus.name == "data"                       # …and the layout survived
    assert (corpus / "pages").is_dir()
    assert job.progress.artefact and "built by this job" in job.progress.artefact


def test_a_second_job_skips_prepare_and_compile(store, settings):
    """The point of the whole thing: the same selection is materialized once."""
    first = FakeRunner()
    run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), first)

    second = FakeRunner()
    source = FakeSource({"train": 4, "eval": 2})
    job = run_pipeline(store, settings, source, second)

    assert job.status == "completed", job.error
    logs = {s.name: (s.log or "") for s in job.stages}
    assert logs["prepare"].startswith("skipped:") and logs["compile"].startswith("skipped:")
    assert _corpus_of(second) == _corpus_of(first)
    assert "reused" in (job.progress.artefact or "")


def test_a_reused_corpus_is_what_data_root_points_at(store, settings):
    """A hit that trained against the cache but resolved images against the job
    would read every sample from a directory that was never written."""
    run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())

    runner = FakeRunner()
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), runner)
    for stage in ("train", "test"):
        cmd = runner.command(stage)
        root = Path(cmd[cmd.index("--data-root") + 1])
        assert root == _corpus_of(runner).parent
        assert (root / "data" / "pages").is_dir()
    # …and the job that reused it never materialized pages of its own. The
    # directory may exist — the job lays out its own data/ regardless — but
    # nothing was written into it, which is the 36 GB and the 80 minutes.
    own_pages = store.paths(job.id).data / "pages"
    assert not own_pages.exists() or not any(own_pages.iterdir())


def test_a_different_granularity_does_not_share_a_corpus(store, settings):
    """compile reads ``params.granularity``, so the key has to carry it.

    Serving a page corpus to a line run would train on whole scans labelled as
    lines, and nothing downstream would notice.
    """
    from atr_training.contracts import VlmTrainParams

    run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())

    other = FakeRunner()
    job = run_pipeline(
        store, settings, FakeSource({"train": 4, "eval": 2}), other,
        request=request_with(params=VlmTrainParams(granularity="page")))
    logs = {s.name: (s.log or "") for s in job.stages}
    assert not logs["compile"].startswith("skipped:")
    assert any((store.paths(job.id).data / "pages").iterdir())


def test_the_sample_length_cap_is_part_of_the_key(store, settings):
    """drop_long_samples runs inside compile, so a corpus is cut to a cap.

    Reusing one built under a different cap would train on a selection nobody
    asked for — and #110 is what that cap is for.
    """
    from atr_training.contracts import VLM_MAX_SAMPLE_CHARS, VlmTrainParams
    from vlm_train_svc.runner import Pipeline

    pipeline = Pipeline(store, settings, runner=FakeRunner(),
                        source=FakeSource({"train": 4, "eval": 2}))
    job = store.create(request_with())
    line = pipeline._cache_key(job)
    assert line.describes["extra"]["granularity"] == "line"      # the params default
    assert line.describes["extra"]["max_sample_chars"] == VLM_MAX_SAMPLE_CHARS["line"]
    assert "min_train_chars" in line.describes["extra"]

    page = store.create(request_with(params=VlmTrainParams(granularity="page")))
    assert pipeline._cache_key(page).digest != line.digest


def test_block_lines_is_part_of_the_key_at_block_granularity_only(store, settings):
    """Two block sizes cut two different corpora; a line or page key must not move
    because the field exists (every cache entry already built would be orphaned)."""
    from atr_training.contracts import VlmTrainParams
    from vlm_train_svc.runner import Pipeline

    pipeline = Pipeline(store, settings, runner=FakeRunner(),
                        source=FakeSource({"train": 4, "eval": 2}))
    four = pipeline._cache_key(store.create(request_with(
        params=VlmTrainParams(granularity="block", block_lines=4))))
    six = pipeline._cache_key(store.create(request_with(
        params=VlmTrainParams(granularity="block", block_lines=6))))
    assert four.digest != six.digest and four.describes["extra"]["block_lines"] == 4

    line = pipeline._cache_key(store.create(request_with()))
    assert "block_lines" not in line.describes["extra"]
    line_other = pipeline._cache_key(store.create(request_with(
        params=VlmTrainParams(block_lines=3))))
    assert line_other.digest == line.digest


def test_a_mix_is_part_of_the_key_and_registers_at_page_level(store, settings):
    """Two mixes are two corpora; and a mixed model that saw pages can serve them."""
    from atr_training.contracts import VlmTrainParams
    from vlm_train_svc.runner import Pipeline, _sample_char_cap

    pipeline = Pipeline(store, settings, runner=FakeRunner(),
                        source=FakeSource({"train": 4, "eval": 2}))
    half = pipeline._cache_key(store.create(request_with(
        params=VlmTrainParams(granularity="mixed", granularity_mix={"line": 1, "page": 1}))))
    other = pipeline._cache_key(store.create(request_with(
        params=VlmTrainParams(granularity="mixed", granularity_mix={"line": 3, "page": 1}))))
    assert half.digest != other.digest
    assert half.describes["extra"]["granularity_mix"] == {"line": 0.5, "page": 0.5}
    # the cap has to admit the longest kind, or compile drops every page
    assert _sample_char_cap(VlmTrainParams(granularity="mixed")) == 8000
    assert _sample_char_cap(VlmTrainParams()) == 1000


# ── which code ran (#147) ───────────────────────────────────────────────────
def _pin_code(monkeypatch, created: str, running: str) -> None:
    from atr_training import codeversion, runner_base
    from atr_training.contracts import CodeVersion
    monkeypatch.setattr(codeversion, "current_code", lambda: CodeVersion(commit=created, dirty=False))
    monkeypatch.setattr(runner_base, "current_code", lambda: CodeVersion(commit=running, dirty=False))


def test_the_job_and_every_stage_record_their_code(store, settings, monkeypatch):
    _pin_code(monkeypatch, "c" * 40, "c" * 40)
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())

    assert job.status == "completed", job.error
    assert job.code.commit == "c" * 40
    assert [s.code.commit for s in job.stages] == ["c" * 40] * len(job.stages)
    # and it survives the round trip through job.json
    assert store.load(job.id).stages[-1].code.commit == "c" * 40


def test_a_stage_on_newer_code_is_recorded_and_warned_about(store, settings, monkeypatch):
    from loguru import logger
    _pin_code(monkeypatch, "a" * 40, "b" * 40)
    seen: list[str] = []
    sink = logger.add(lambda m: seen.append(str(m)), level="WARNING")
    try:
        job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())
    finally:
        logger.remove(sink)

    assert job.status == "completed", job.error  # drift is information, not failure
    assert job.code.commit == "a" * 40
    assert {s.code.commit for s in job.stages} == {"b" * 40}
    assert any("stage test" in m and "aaaaaaaaaaaa" in m and "bbbbbbbbbbbb" in m for m in seen)


def test_the_published_metadata_names_the_evaluator_commit(store, settings, monkeypatch):
    _pin_code(monkeypatch, "a" * 40, "b" * 40)
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())

    meta = json.loads((settings.trained_root / job.request.model_id / "metadata.json").read_text())
    assert meta["code"]["created"]["commit"] == "a" * 40
    assert meta["code"]["test"]["commit"] == "b" * 40
    # register writes metadata.json while its own stage is still running
    assert "register" in meta["code"]

# ── a Slurm job never writes the registry (#17) ─────────────────────────────
def run_on_slurm(store, settings, source, runner, host="ubelix"):
    """A job as ubelix/submit_job.py writes it, run as the batch job runs it."""
    job = store.create(request_with(), host=host)
    return Pipeline(store, settings, runner=runner, source=source).execute(job.id)


def test_the_slurm_job_never_writes_the_registry(store, settings, monkeypatch):
    # On UBELIX the registry's /mnt path does not exist and the weights sit on
    # scratch; writing would fail a run whose training and test both passed.
    monkeypatch.setenv("SLURM_JOB_ID", "15450030")
    job = run_on_slurm(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())

    assert job.status == "completed", job.error
    assert not any(settings.registry_root.rglob("*.yaml"))
    weights = settings.trained_root / job.request.model_id
    assert (weights / "metadata.json").is_file()
    assert job.model_path == str(weights)


def test_the_record_says_why_and_how_to_register_by_hand(store, settings, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "15450030")
    job = run_on_slurm(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())

    assert job.registration.startswith("not registered: this ran as Slurm job 15450030")
    assert "#17" in job.registration
    assert str(settings.trained_root / job.request.model_id) in job.registration
    assert "qwen3vl-thun-v1" in job.registration        # the hand-registration spec
    assert store.load(job.id).registration == job.registration


def test_outside_slurm_the_registration_is_written_and_recorded(store, settings):
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())

    assert job.status == "completed", job.error
    assert job.registration.startswith("registered: ")
    assert job.registration.endswith("qwen3vl-thun-v1.yaml")


def test_the_promotion_gate_does_not_run_on_slurm(store, settings, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "15450030")
    job = run_on_slurm(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())
    assert job.promoted is False
    assert job.promotion_reason.startswith("not registered: Slurm job 15450030 (#17)")


def test_a_legacy_record_without_host_still_runs_on_slurm(store, settings, monkeypatch):
    # Every UBELIX record from before #15 has no host; they are still resumed there.
    monkeypatch.setenv("SLURM_JOB_ID", "15450030")
    job = store.create(request_with(), host="ubelix")
    job.host = None
    store.save(job)
    done = Pipeline(store, settings, runner=FakeRunner(),
                    source=FakeSource({"train": 4, "eval": 2})).execute(job.id)
    assert done.status == "completed", done.error
    assert done.registration.startswith("not registered")


def test_a_service_job_with_a_leaked_slurm_job_id_fails_before_training(
        store, settings, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "15450030")
    runner = FakeRunner()
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), runner)

    assert job.status == "failed"
    assert "SLURM_JOB_ID=15450030" in job.error and "'test-trainer'" in job.error
    assert [s.name for s in job.stages] == []          # nothing ran, not even prepare
    assert not settings.trained_root.exists() or not any(settings.trained_root.iterdir())
    # The label says so: "StageFailed in prepare" named a stage that never ran (#41).
    assert job.error.startswith("StageFailed in preflight:"), job.error


def test_the_slurm_job_id_is_read_once_per_run(store, settings, monkeypatch):
    """Two guards, the register stage and the progress record all ask the same
    question; four reads invited four answers (#41). One read, in execute()."""
    import atr_training.runner_base as runner_base
    reads: list[int] = []

    def counting():
        reads.append(1)
        return None

    monkeypatch.setattr(runner_base, "slurm_job_id", counting)
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner())

    assert job.status == "completed", job.error
    assert len(reads) == 1, f"slurm_job_id() was read {len(reads)} times in one run"


# ── a held-out benchmark beside the split (#23) ─────────────────────────────
BENCH_PROJECT = "TEST_federal_minutes"
BENCH_REPO = "dh-unibe/image-text_federal-minutes-testset"


class SourceWithBenchmark(FakeSource):
    """Also serves a benchmark project, from its own repo.

    The benchmark pages carry a different transcription, so a JSONL built from
    the corpus instead of the benchmark is visible in the test rather than
    plausible.
    """

    # Both lines: at line granularity every sample is its own row, so leaving
    # one line from the corpus fixture would make half the JSONL indistinguishable.
    BENCH_XML = (PAGE_XML.replace("Item ontfaen van Janne", "Der Bundesrat beschliesst")
                         .replace("van der Straten", "in Anwesenheit des Kanzlers"))

    def __init__(self, per_role, bench_pages: int = 3) -> None:
        super().__init__(per_role)
        self.bench_pages = bench_pages

    def stream(self, hf_repo, data_files, revision=None):
        if hf_repo == BENCH_REPO:
            self.calls.append((hf_repo, list(data_files)))
            for i in range(self.bench_pages):
                yield {
                    "image": {"bytes": _jpeg_bytes(), "path": f"b{i}.jpg"},
                    "xml_content": self.BENCH_XML,
                    "filename": f"bench_{i}.jpg",
                    "project_name": BENCH_PROJECT,
                }
            return
        yield from super().stream(hf_repo, data_files, revision)


def _benchmark_request(**kw):
    from atr_training.contracts import BenchmarkSpec, VlmTrainParams
    params = VlmTrainParams(benchmarks=[BenchmarkSpec(
        hf_repo=BENCH_REPO, project=BENCH_PROJECT, label="Federal minutes 1848-1903")])
    return request_with(params=params, **kw)


def test_a_benchmark_is_compiled_from_its_own_project_and_scored(store, settings):
    """The whole point of #23: a number measured on documents the run never saw.

    Before this, the builder called `materialize` with a signature it does not
    have and read row keys the source does not produce — so the first real
    benchmark run would have raised TypeError after the training was already
    paid for. No test exercised it.
    """
    source = SourceWithBenchmark({"train": 4, "eval": 2})
    runner = FakeRunner()
    job = run_pipeline(store, settings, source, runner, _benchmark_request())

    assert job.status == "completed", job.error
    jsonl = store.paths(job.id).data / f"benchmark_{BENCH_PROJECT}.jsonl"
    assert jsonl.is_file(), "no benchmark JSONL was built"
    rows = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines()]
    assert rows, "the benchmark JSONL is empty"
    texts = " ".join(r["text"] for r in rows)
    assert "Bundesrat" in texts
    assert "ontfaen" not in texts and "Straten" not in texts, \
        "the JSONL carries corpus lines: it was built from the wrong project"
    assert (BENCH_REPO, [f"data/train/{BENCH_PROJECT}/*.parquet"]) in [
        (repo, files) for repo, files in source.calls], source.calls


def test_the_benchmark_is_evaluated_as_its_own_run_and_recorded_separately(store, settings):
    """Two evaluations, two reports: the split score stays, the benchmark is
    labelled with what it was measured on."""
    runner = FakeRunner()
    job = run_pipeline(store, settings, SourceWithBenchmark({"train": 4, "eval": 2}),
                       runner, _benchmark_request())

    evaluations = [c for c in runner.commands if runner._kind(c) == "test"]
    assert len(evaluations) == 2, "the benchmark did not get its own evaluation"
    scored = [Path(c[c.index("--val-jsonl") + 1]).name for c in evaluations]
    assert f"benchmark_{BENCH_PROJECT}.jsonl" in scored
    assert any(name.startswith("val") for name in scored), scored

    assert job.metrics.cer == REPORT["cer"], "the split CER was lost"
    assert job.metrics.benchmark_cer == REPORT["cer"]
    assert job.metrics.measured_on == "Federal minutes 1848-1903"


def test_a_run_without_benchmarks_is_unchanged(store, settings):
    """Optional means optional: no extra evaluation, no benchmark fields."""
    runner = FakeRunner()
    job = run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), runner)

    assert len([c for c in runner.commands if runner._kind(c) == "test"]) == 1
    assert job.metrics.cer == REPORT["cer"]
    assert job.metrics.benchmark_cer is None and job.metrics.measured_on is None


def test_a_benchmark_that_yields_no_page_fails_the_run_rather_than_scoring_nothing(
        store, settings):
    """An empty benchmark must not pass as a held-out result."""
    source = SourceWithBenchmark({"train": 4, "eval": 2}, bench_pages=0)
    job = run_pipeline(store, settings, source, FakeRunner(), _benchmark_request())

    assert job.status == "failed"
    assert "produced no pages" in job.error


# ── a benchmark the model trained on is not a benchmark (#23) ────────────────
#
# `BenchmarkSpec` said the held-out registration handled this. It does not:
# `_reserve_eval_documents` drops only the docIds hand-written into
# config/heldout_eval_documents.json, and a benchmark named in the request never
# reaches that file. So the second evaluation ran unconditionally and
# `measured_on` was set regardless of whether the same documents were in
# training — and that number is printed first on the model card.
#
# The unit is the document, not the page: pages of one manuscript share a hand,
# an ink and a layout, so an overlap caught only at page level has already
# leaked the hand. The fixtures below therefore use real materialised page names,
# `<pool>_<docId>_<folio>_<image>`, which is the only form `document_of` reads.

class NamedSource(SourceWithBenchmark):
    """Pages named the way a materialised corpus names them.

    `materialize` prepends the pool index itself (`hf_source.page_stem`), so the
    filename a source yields is `<docId>_<folio>_<image>` and the materialised
    page is `<pool>_<docId>_<folio>_<image>` — the one form `document_of` reads.

    The fixtures elsewhere in this file use `train_0.jpg`, which materialises to
    `000000_train_0` and so resolves to the document "train": disjoint from the
    benchmark's "bench" by accident rather than by design, and no test of an
    overlap.
    """

    def __init__(self, per_role, train_doc: str = "1627569",
                 bench_doc: str = "9900001", **kw) -> None:
        super().__init__(per_role, **kw)
        self.train_doc = train_doc
        self.bench_doc = bench_doc

    def stream(self, hf_repo, data_files, revision=None):
        if hf_repo == BENCH_REPO:
            self.calls.append((hf_repo, list(data_files)))
            for i in range(self.bench_pages):
                name = f"{self.bench_doc}_{i:04d}_8{i:07d}"
                yield {"image": {"bytes": _jpeg_bytes(), "path": f"{name}.jpg"},
                       "xml_content": self.BENCH_XML,
                       "filename": f"{name}.jpg",
                       "project_name": BENCH_PROJECT}
            return
        role = "eval" if any(THUN_TEST in f for f in data_files) else "train"
        self.calls.append((hf_repo, list(data_files)))
        for i in range(self.per_role.get(role, 0)):
            name = f"{self.train_doc}_{i:04d}_6{i:07d}"
            yield {"image": {"bytes": _jpeg_bytes(), "path": f"{name}.jpg"},
                   "xml_content": PAGE_XML,
                   "filename": f"{name}.jpg",
                   "project_name": THUN_TRAIN if role == "train" else THUN_TEST}


def _warnings_during(fn):
    """Run ``fn`` collecting loguru WARNINGs — the guard's skip has to be audible."""
    from loguru import logger
    seen: list[str] = []
    sink = logger.add(lambda m: seen.append(str(m)), level="WARNING")
    try:
        return fn(), seen
    finally:
        logger.remove(sink)


def test_a_benchmark_sharing_a_document_with_training_is_not_scored(store, settings):
    """Acceptance 3. The run fails; no number reaches the job record, because a
    contaminated CER in `benchmark_cer` is one the next reader takes as held out."""
    source = NamedSource({"train": 4, "eval": 2}, train_doc="1627569",
                         bench_doc="1627569")
    job = run_pipeline(store, settings, source, FakeRunner(), _benchmark_request())

    assert job.status == "failed"
    assert job.metrics is None or job.metrics.benchmark_cer is None
    assert job.metrics is None or job.metrics.measured_on is None


def test_the_refusal_names_how_many_documents_and_which(store, settings):
    """"They overlap" sends somebody to compare two manifests by hand."""
    source = NamedSource({"train": 4, "eval": 2}, train_doc="1627569",
                         bench_doc="1627569")
    job = run_pipeline(store, settings, source, FakeRunner(), _benchmark_request())

    assert "1 document(s)" in job.error
    assert "1627569" in job.error


def test_a_disjoint_benchmark_is_scored_exactly_as_before(store, settings):
    """Acceptance 2. The guard must cost the good case nothing."""
    source = NamedSource({"train": 4, "eval": 2}, train_doc="1627569",
                         bench_doc="9900001")
    job = run_pipeline(store, settings, source, FakeRunner(), _benchmark_request())

    assert job.status == "completed", job.error
    assert job.metrics.benchmark_cer == REPORT["cer"]
    assert job.metrics.measured_on == "Federal minutes 1848-1903"


def _guard_over(store, settings, bench_lines: list[str], train_lines: list[str]):
    """Run the guard alone, over manifests written by hand.

    At pipeline level every manifest resolves: `materialize` names each page
    `<pool>_<original stem>`, so `document_of` always finds a field 1. The case
    this guards against is the other kind of manifest — line crops, whose names
    are a bare counter (`0000000.jpg`) — and a missing one. Neither can be
    produced by driving the pipeline, so the guard is called directly.
    """
    from atr_training.contracts import BenchmarkSpec

    job = store.create(_benchmark_request())
    pipeline = Pipeline(store, settings, runner=FakeRunner(),
                        source=FakeSource({"train": 4, "eval": 2}))
    data = store.paths(job.id).data
    data.mkdir(parents=True, exist_ok=True)
    if bench_lines is not None:
        (data / f"pages_benchmark_{BENCH_PROJECT}.lst").write_text(
            "\n".join(bench_lines) + "\n", encoding="utf-8")
    if train_lines is not None:
        (data / "pages_train.lst").write_text(
            "\n".join(train_lines) + "\n", encoding="utf-8")
    spec = BenchmarkSpec(hf_repo=BENCH_REPO, project=BENCH_PROJECT)
    return pipeline._refuse_contaminated_benchmark(job, spec)


def test_line_crop_names_skip_the_check_out_loud(store, settings):
    """Acceptance 4. `document_of` returns None for a line crop. A guard that
    reported green there would attach a reassurance nobody checked — so it skips,
    and says which manifest defeated it."""
    _, warnings = _warnings_during(lambda: _guard_over(
        store, settings,
        bench_lines=["/d/crops/0000000.jpg", "/d/crops/0000001.jpg"],
        train_lines=["/d/pages/000000_1627569_0001_6000000.xml"]))

    assert any("overlap check is SKIPPED" in w for w in warnings), warnings


def test_the_skip_says_how_many_names_it_could_read(store, settings):
    """The counts are what tells a reader whether this is a line-granularity run
    or a naming scheme nobody has taught the resolver."""
    _, warnings = _warnings_during(lambda: _guard_over(
        store, settings,
        bench_lines=["/d/crops/0000000.jpg", "/d/crops/0000001.jpg"],
        train_lines=["/d/pages/000000_1627569_0001_6000000.xml"]))

    skip = next(w for w in warnings if "overlap check is SKIPPED" in w)
    assert "0 of 2 benchmark pages" in skip


def test_a_missing_manifest_skips_out_loud_rather_than_passing(store, settings):
    """Nothing to compare is not "nothing in common"."""
    _, warnings = _warnings_during(lambda: _guard_over(
        store, settings, bench_lines=None,
        train_lines=["/d/pages/000000_1627569_0001_6000000.xml"]))

    assert any("cannot check for training overlap" in w for w in warnings), warnings


def test_the_guard_passes_disjoint_documents_without_a_warning(store, settings):
    _, warnings = _warnings_during(lambda: _guard_over(
        store, settings,
        bench_lines=["/d/pages/000000_9900001_0001_8000000.xml"],
        train_lines=["/d/pages/000000_1627569_0001_6000000.xml"]))

    assert warnings == []


def test_the_guard_refuses_when_one_document_is_on_both_sides(store, settings):
    """The same page stem on both sides — the unit test of the refusal itself,
    without a pipeline around it."""
    from atr_training.runner_base import StageFailed

    with pytest.raises(StageFailed, match="1 document"):
        _guard_over(store, settings,
                    bench_lines=["/d/pages/000000_1627569_0009_8000000.xml"],
                    train_lines=["/d/pages/000000_1627569_0001_6000000.xml"])


def test_the_refusal_lists_at_most_five_documents(store, settings):
    """A refusal that prints two hundred ids is a refusal nobody reads to the
    end; the count carries the scale, five ids carry the shape."""
    from atr_training.runner_base import StageFailed

    shared = [f"/d/pages/000000_{1600000 + i}_0001_6000000.xml" for i in range(8)]
    with pytest.raises(StageFailed) as exc:
        _guard_over(store, settings, bench_lines=shared, train_lines=shared)

    assert "8 document(s)" in str(exc.value)
    assert "and 3 more" in str(exc.value)


def test_a_clean_run_records_the_comparison_it_made(store, settings):
    """Silence on the good path would leave "was it even checked?" unanswerable
    from the log — the question this issue is about."""
    from loguru import logger
    seen: list[str] = []
    sink = logger.add(lambda m: seen.append(str(m)), level="INFO")
    try:
        run_pipeline(store, settings, NamedSource({"train": 4, "eval": 2}),
                     FakeRunner(), _benchmark_request())
    finally:
        logger.remove(sink)

    assert any("no overlap" in m for m in seen), seen


def test_the_check_runs_before_the_benchmark_evaluation(store, settings):
    """Not after. A contaminated benchmark must produce no number at all, rather
    than one that is produced and then explained away."""
    runner = FakeRunner()
    source = NamedSource({"train": 4, "eval": 2}, train_doc="1627569",
                         bench_doc="1627569")
    run_pipeline(store, settings, source, runner, _benchmark_request())

    scored = [Path(c[c.index("--val-jsonl") + 1]).name
              for c in runner.commands if runner._kind(c) == "test"]
    assert f"benchmark_{BENCH_PROJECT}.jsonl" not in scored, scored


def test_the_split_evaluation_still_happened_before_the_refusal(store, settings):
    """The refusal is about the benchmark. Losing the split score with it would
    throw away a measurement that is not in question."""
    runner = FakeRunner()
    source = NamedSource({"train": 4, "eval": 2}, train_doc="1627569",
                         bench_doc="1627569")
    run_pipeline(store, settings, source, runner, _benchmark_request())

    assert len([c for c in runner.commands if runner._kind(c) == "test"]) == 1



# ── the step-count guard divides by samples, not lines (#264) ────────────────
# Every page FakeSource writes carries two transcribed lines, so a corpus of four
# training pages is eight `train_lines` and four page samples. The guard used to
# divide the eight; the trainer steps over the four. On the medieval page corpus
# that was 19,161 recorded steps an epoch against the 506 the trainer took.
def _sampled_run(store, settings, source=None, *, granularity="page", force=True,
                 batch_size=1, epochs=1):
    params = VlmTrainParams(granularity=granularity, batch_size=batch_size,
                            accumulate_grad_batches=1, epochs=epochs)
    runner = FakeRunner()
    job = run_pipeline(store, settings, source or FakeSource({"train": 4, "eval": 2}),
                       runner, request_with(force=force, params=params))
    return job, runner


def _trained_rows(runner) -> int:
    """Rows of the train.jsonl the trainer was handed — in the cache, by then."""
    return sum(1 for _ in read_jsonl(_corpus_of(runner) / "train.jsonl"))


def test_a_page_run_is_judged_by_its_pages_not_its_lines(store, settings):
    """4 pages × 4 epochs at batch 1 is 16 steps, under the VLM floor of 25.
    Counted in lines it was 32 and went through."""
    job, runner = _sampled_run(store, settings, force=False, epochs=4)

    assert job.status == "failed"
    assert "4 training samples" in (job.error or "")
    assert runner.commands == []                   # refused before train
    assert job.progress.train_lines == 8           # still lines: the corpus fact
    assert job.progress.train_samples == 4


def test_the_same_corpus_at_line_granularity_still_passes(store, settings):
    """The counter-test: at `line` a sample is a line, so the eight lines are the
    eight samples and 32 steps clear the floor exactly as before."""
    job, runner = _sampled_run(store, settings, granularity="line", force=False, epochs=4)

    assert job.status == "completed", job.error
    assert job.convergence_override is None
    assert job.progress.train_samples == _trained_rows(runner) == 8


@pytest.mark.parametrize("granularity", ["page", "block"])
def test_the_recorded_budget_is_what_the_trainer_steps_over(store, settings, granularity):
    job, runner = _sampled_run(store, settings, granularity=granularity, batch_size=2)

    assert job.status == "completed", job.error
    assert _trained_rows(runner) == 4              # one sample per page / block
    assert job.progress.train_samples == 4
    assert job.progress.steps_per_epoch == 2       # ceil(4 / 2), not ceil(8 / 2)
    assert job.progress.total_steps == 2


def test_the_record_is_rewritten_from_what_compile_kept(store, settings):
    """The guard counts four pages; compile drops the unaffordable one. The record
    has to say three — what the trainer will iterate over — not the estimate."""
    job, runner = _sampled_run(
        store, settings, FakeSource({"train": 4, "eval": 2}, long_page_chars=32477))

    assert job.status == "completed", job.error
    assert _trained_rows(runner) == 3
    assert job.progress.train_samples == 3
    assert job.progress.steps_per_epoch == 3


def test_an_adopted_corpus_is_counted_as_it_stands(store, settings):
    """Ten of the fifteen affected records adopted their corpus from the cache and
    copied `train_lines` out of its payload. The adopter counts the compiled
    `train.jsonl` instead, so it records what the producer recorded."""
    first, _ = _sampled_run(store, settings)
    second, runner = _sampled_run(store, settings)

    assert "reused" in (second.progress.artefact or "")
    assert second.progress.train_lines == 8
    assert second.progress.train_samples == first.progress.train_samples == 4
    assert _trained_rows(runner) == 4
    assert second.progress.steps_per_epoch == first.progress.steps_per_epoch == 4


def test_a_strip_model_registers_the_strips_it_trained_on(store, settings):
    """A block model trained on enlarged crops is served as strips of the same
    size and scale (serving-atr-inference#241, training-atr-models#316)."""
    run_pipeline(store, settings, FakeSource({"train": 4, "eval": 2}), FakeRunner(),
                 request=request_with(model_id="strip-probe-v1", params=VlmTrainParams(
                     granularity="block", block_lines=4, crop_scale=2.0,
                     max_pixels=1_000_000)))
    spec = read_registration(settings.registry_root, "strip-probe-v1")
    assert spec.level == "line"
    assert spec.lines_per_crop == 4 and spec.crop_scale == 2.0
    assert spec.max_pixels == 1_000_000
