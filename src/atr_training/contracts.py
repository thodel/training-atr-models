"""Training wire contracts — **pydantic only, zero heavy deps**.

Shared by the gateway proxy (#35) and the trainer service (#34), so this module
follows the same rule as :mod:`atr_serving.contracts`: no yaml, no httpx, no ML.

The envelope is deliberately engine-agnostic (``engine`` + ``dataset`` + ``params``)
so TrOCR and VLM-LoRA jobs can reuse the store, the API and the prepare stage —
only ``params`` and the stage commands differ per engine. ``vllm`` (QLoRA
fine-tuning of a Qwen3-VL base) is the second backend to take that route; it
shares the job store, the state machine, the five stage names and the whole
prepare stage with kraken.
"""

from __future__ import annotations

from pathlib import Path

import re
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# ── the default architecture (serving-atr-inference/docs/TRAINING_PLAN.md §3a) ─────────────────────
# "kraken+". Input block = batch 256, line height 64, variable width, grayscale.
# NOTE: kraken parses the leading 256 only into ``example_input_array`` — the real
# batch size comes from ``-B``. KrakenTrainParams keeps the two in sync.
# NOTE: kraken appends its own output layer (``O1c<codec+1>``) on a from-scratch
# run, so the trailing ``Cr255,1,85,1,1`` is a hidden layer of width 85, NOT an
# 85-symbol alphabet.
KRAKEN_PLUS_SPEC = (
    "[256,64,0,1 Cr4,2,8,4,2 Cr4,2,32,1,1 Mp4,2,4,2 Cr3,3,64,1,1 Mp1,2,1,2 "
    "S1(1x0)1,3 Lbx256 Do0.5 Lbx256 Do0.5 Lbx256 Do0.5 Cr255,1,85,1,1]"
)

# ── the VLM defaults ─────────────────────────────────────────────────────────
# Qwen3-VL-8B is what the serving box already *serves* (three fine-tunes of it are
# in its config/models.yaml at 18 GB resident), and what its scripts/merge_loras.py
# knows how to bake an adapter into. Training the model that machine can serve keeps
# the loop closed; the 30B-A3B MoE that lassberg/vlm_training targets is selectable
# but has nowhere to be served — vLLM 0.11 would need a whole card there.
VLM_BASE_MODEL = "Qwen/Qwen3-VL-8B-Instruct"

#: TrOCR fine-tunes always start from a pretrained encoder-decoder; there is no
#: from-scratch case. Mirrors VLM_BASE_MODEL so the two backends read alike.
TROCR_BASE_MODEL = "microsoft/trocr-base-handwritten"

#: Instruction given to the VLM for every training and evaluation example. It is
#: stored on the trained ModelSpec (``prompt``) so serving replays exactly the
#: wording the model was tuned on — a different prompt at inference is a silent
#: distribution shift.
VLM_PROMPT = "Transcribe the handwritten text in this image exactly as written."

#: Visual-token budget per sample kind, in pixels. A processor divides by the area
#: of one merged patch to get visual tokens, and **that area is model-specific**:
#: 28² is Qwen2-VL (patch 14 x merge 2), while Qwen3-VL is patch 16 x merge 2 = 32².
#: These figures carry the intended *token* counts — 256 for a line, 2048 for a page,
#: as in lassberg/vlm_training's collator — against Qwen3-VL's grid, because that is
#: what ``TrainRequest.base_model`` defaults to. The runtime does not trust this: it
#: re-derives the cap from the processor's own patch_size/merge_size and reports it
#: (``vlm_dataset.apply_visual_budget``), so a base with a different grid cannot
#: quietly train at another budget than the one written here (#86). Counted on a
#: real line and a real page (#278, ``scripts/count_image_tokens.py``): Qwen3-VL
#: and Qwen3.5 spend 252/1008/2040 of 256/1024/2048 on a page (the resize rounds
#: both edges down to the 32 px cell) and 120 on a 631x178 line crop; olmOCR-2
#: (28 px cell) spends 320/1312/2668 for the same pixels; Gemma 4 charges its
#: step — 130–132, 528–546, 1071–1073 — whatever the image.
#: ``block`` (#57) — up to ``DEFAULT_BLOCK_LINES`` consecutive lines — sits between
#: the two. Measured on the 19th-c. corpus on 2026-09-22: a line crop is ~119 px
#: tall at its native size (crops are never upscaled, so they rarely fill their
#: 256 tokens); six such lines of ~2000 px fit 1024 tokens at ~0.85 of that
#: height, and a whole page fits 2048 at ~0.75.
VLM_PIXEL_BUDGET: dict[str, int] = {"line": 256 * 32 * 32, "block": 1024 * 32 * 32,
                                    "page": 2048 * 32 * 32}
#: Token budget per sample kind (prompt + image + transcription). The image share
#: is counted against Qwen3-VL's grid, like ``VLM_PIXEL_BUDGET``; Gemma 4's step
#: (140/560/1120) is smaller than Qwen's 256/1024/2048 at each of these budgets,
#: so for Gemma the figures are an upper bound and need no family of their own.
VLM_MAX_SEQ_LEN: dict[str, int] = {"line": 512, "block": 2048, "page": 4096}
#: Tokens the model may *generate* at evaluation, per sample kind. This has to
#: scale with granularity for the same reason the input budget does, and it did
#: not: a flat 256 was right for a line and cut a page in half (#92).
#:
#: The failure is invisible, which is what makes it dangerous — it surfaces as a
#: bad CER, not as an error. `qwen3vl-sg-missiven-v1` was recorded at CER 0.5921
#: with `length_ratio` 0.515; re-scored at 1536 tokens the same adapter gives
#: **0.2785** at `length_ratio` 1.027. Half the reference was never generated.
#:
#: A St. Gallen missive page averages 967 reference characters at roughly 2
#: characters per token in this orthography, so ~500 tokens; 1536 leaves room for
#: the long ones without inviting a runaway generation.
#:
#: A block of six lines is ~90 tokens at the 19th-c. corpus's ~3 characters per
#: token (p90 of a page is ~560); 768 leaves the long ones room.
VLM_MAX_NEW_TOKENS: dict[str, int] = {"line": 256, "block": 768, "page": 1536}
#: Transcription length past which a sample is dropped at compile rather than
#: trained on (#110). **This is not `VLM_MAX_SEQ_LEN` in other units** — the two
#: answer different questions, and conflating them is what cost eleven hours.
#:
#: `VLM_MAX_SEQ_LEN` is the budget the visual sizing targets; a sample over it is
#: reported and trained anyway, and samples at 4–8 k tokens trained fine.
#: This is the point where one sample's loss tensor stops being affordable at
#: all: cross-entropy upcasts the logits to fp32, so a sequence costs
#: ``tokens × 151,936 × 4`` bytes in a single allocation.
#: `20260908T101611Z-qwen3vl-german-pages-v1` died in its eval loop 11 h 24 m in,
#: at step 785 of 2355, on **one page of 32,477 characters** — 88× the median of
#: 383 — which tokenized to 14,411 tokens and asked for **8.16 GiB** at once.
#:
#: 8,000 was chosen from that corpus's own distribution (13,953 pages: median 383,
#: p90 ~2,200, p99 ~5,000, max 32,477). It drops **24 samples, 0.17 %**, and caps
#: the loss allocation at ~3.4 GiB. The next threshold down, 6,000, saves 0.5 GiB
#: and costs three times as many pages; 12,000 keeps 18 more pages and gives back
#: a third of the headroom.
#:
#: A "line" longer than 1,000 characters is not a line — it is a mis-segmented
#: block, and it was never going to train usefully.
VLM_MAX_SAMPLE_CHARS: dict[str, int] = {"line": 1000, "block": 3000, "page": 8000}
#: The kinds a sample can be. ``mixed`` is not one of them: it is a *job* that
#: draws from all three (#59), and every sample still carries one of these.
VLM_SAMPLE_KINDS: tuple[str, ...] = ("line", "block", "page")
#: Shares of a mixed corpus when the job does not say otherwise. Line-heavy on
#: purpose: the line is what the CER is measured against on the serving side, and
#: `block-v1` showed that a middle unit already carries much of the range
#: (training-atr-models#60).
DEFAULT_GRANULARITY_MIX: dict[str, float] = {"line": 0.5, "block": 0.3, "page": 0.2}

# A model id doubles as a directory name and a registry id — keep it boring.
MODEL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")

TrainEngine = Literal["kraken", "trocr", "vllm"]

JobStatus = Literal[
    "queued", "preparing", "compiling", "training", "testing", "registering",
    "completed", "failed", "cancelled",
]
#: The five stages every backend goes through. ``compile`` is the point where a
#: backend turns materialized pages into whatever its trainer eats: for kraken
#: that is ``ketos compile`` → ``.arrow``; for the VLM backend it is line
#: cropping / page assembly → ``.jsonl``. Deliberately the same name, because it
#: is the same step in the same state machine — a job's status means the same
#: thing whichever engine is running.
JobStage = Literal["prepare", "compile", "train", "test", "register"]

#: Stage → the status a job carries while that stage runs.
STAGE_STATUS: dict[str, JobStatus] = {
    "prepare": "preparing",
    "compile": "compiling",
    "train": "training",
    "test": "testing",
    "register": "registering",
}

TERMINAL_STATUSES: frozenset[str] = frozenset({"completed", "failed", "cancelled"})


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


# ── request ─────────────────────────────────────────────────────────────────

# ── exceptions ──────────────────────────────────────────────────────────────

class DatasetNotOnHub(LookupError):
    """The repo (or the pinned revision) is not there."""


class MultipleDatasets(AttributeError):
    """Raised when single-dataset code meets a job that has several (#40).

    An AttributeError subclass so it reads naturally where ``.dataset`` used to
    be an attribute, and so ``getattr(req, "dataset", None)`` still degrades.
    """


class DatasetSelectionError(ValueError):
    """Raised when a DatasetSpec selects nothing, or something unsafe."""


class ProjectListingError(RuntimeError):
    """Raised when the hub cannot be reached to enumerate projects."""


class DatasetSpec(BaseModel):
    """Which slice of a HuggingFace dataset to train on.

    Selection is by **project directory**, because
    ``dh-unibe/image-text_medieval-scripts_xiv-xv-xvi`` is ~6.6 TB laid out as
    ``data/<split>/<project>/*.parquet`` over 694 projects. Resolving this to
    explicit ``data_files`` globs (see :mod:`atr_training.hf_source`) is
    what keeps a job from pulling the whole repo onto a disk that cannot hold it
    — neither asteraix's ``/`` nor the share the HF cache lives on.
    """

    model_config = ConfigDict(validator=False)

    hf_repo: str
    split: str = "train"
    #: Project directories under ``data/<split>/`` used for training.
    #: Optional — a dataset with no project directories is selected whole.
    train_projects: list[str] = Field(default_factory=list)
    #: Project directories used for evaluation. Empty → split ``train_projects``
    #: by ``partition`` instead.
    eval_projects: list[str] = Field(default_factory=list)
    #: Cap on materialized pages (per role). None = everything selected.
    max_pages: int | None = Field(default=None, ge=1)
    #: Train fraction of the seeded page-level split, used only when
    #: ``eval_projects`` is empty. Mirrors ketos' ``-p/--partition``.
    partition: float = Field(default=0.9, gt=0.0, lt=1.0)
    seed: int = 42
    revision: str | None = None
    #: Source shape. ``page`` — the standard dh-unibe layout with PageXML columns —
    #: goes through materialization and cropping. ``line`` — a dataset that already
    #: has one row per line crop with a plain text column — skips cropping entirely
    #: (there is nothing to crop). The declared value is validated against the
    #: actual dataset schema on the hub before any data is downloaded, so a mismatch
    #: between what the user wrote and what the dataset actually has is an error,
    #: not a silent failure that surfaces 47 rows in, as the original lassberg
    #: config did.
    granularity: Literal["page", "line"] = "page"
    #: Select all project directories under ``data/<split>/`` on the hub.
    #: Requires ``max_pages`` to be set (a bounded selection is always deliberate;
    #: an unbounded one defeats the purpose of the guard). Mutually exclusive with
    #: ``train_projects``.
    all_projects: bool = False
    #: Select every row of the split of a dataset laid out as **flat shards**
    #: (``data/<split>-NNNNN-of-NNNNN.parquet``, what ``Dataset.push_to_hub``
    #: writes) — a dataset with no project directories, which ``all_projects``
    #: cannot reach and ``train_projects`` cannot name (#201: three dh-unibe
    #: datasets, found after 2 h 35 of compute). The same rule as ``all_projects``:
    #: a selection of everything is deliberate and bounded, so ``max_pages`` is
    #: required; mutually exclusive with ``train_projects``, ``eval_projects`` and
    #: ``all_projects``. An empty selection still never means "everything".
    whole_split: bool = False
    #: When set, pages are materialized in chunks of this many pages each:
    #: materialize → compile → discard → next chunk. Keeps peak disk bounded.
    #: Must be ≥ 1. The rank (#25): this value when set, else the trainer's
    #: ``ATR_TRAIN_CHUNK_PAGES`` (``TrainerSettings.chunk_pages``); None here
    #: with 0 there means unchunked. Only the kraken backend chunks, only the
    #: page path of a **single** dataset chunks, and chunking needs explicit
    #: ``eval_projects``: a request that sets this where it cannot act — a vllm
    #: or trocr engine, ``granularity: line``, several datasets — is refused at
    #: submit (``verify_dataset_spec``, ``app.request_problems``), because the
    #: alternative was a job that took the value and ignored it.
    chunk_size: int | None = Field(default=None, ge=1)
    #: Keep only the pages whose ``filename`` column is in this list — a pinned,
    #: reviewable excerpt of the selected projects. ``max_pages`` alone takes the
    #: *first* N pages in shard order, which for a register is its opening
    #: quires, not a sample of it. Drawn outside the trainer (seeded) and written
    #: into the request, so the excerpt is the same on every rebuild. Page
    #: granularity and ``train_projects`` only: the dedicated eval side and
    #: chunking are not filtered, so a request combining them is refused.
    pages: list[str] = Field(default_factory=list)
    #: Keep pages whose text is a recogniser's uncorrected output. They are left
    #: out by default (:func:`pagexml.recognition`): 3,595 of the 3,940 pages of
    #: the Rats- und Richtebücher turned out to be raw Transkribus output. Set it
    #: only for a run that wants pseudo-labels. It needs ``eval_projects``, whose
    #: pages are checked regardless: a seeded split would put machine text into
    #: the validation side, and a CER against it measures agreement with a model.
    allow_machine_text: bool = False

    @model_validator(mode="after")
    def _check_machine_text_guard(self):
        if self.allow_machine_text and self.granularity != "page":
            raise ValueError("allow_machine_text needs granularity='page': a line row "
                             "carries no PageXML, so nothing is checked or left out.")
        if self.allow_machine_text and not self.eval_projects:
            raise ValueError("allow_machine_text needs eval_projects: a split of the "
                             "training pages would validate against recogniser output.")
        return self

    @model_validator(mode="after")
    def _check_pages_guard(self):
        if not self.pages:
            return self
        if self.granularity != "page":
            raise ValueError("pages selects page rows; it needs granularity='page'.")
        if not self.train_projects:
            raise ValueError(
                "pages needs train_projects: the excerpt is drawn from named projects, "
                "and without them the selection would read every shard to find it.")
        if self.eval_projects or self.chunk_size or self.whole_split or self.all_projects:
            raise ValueError(
                "pages cannot be combined with eval_projects, chunk_size, whole_split "
                "or all_projects: those paths do not filter by page, so the excerpt "
                "would silently not apply.")
        if len(set(self.pages)) != len(self.pages):
            raise ValueError("pages lists a filename more than once.")
        return self

    @model_validator(mode="after")
    def _check_whole_split_guard(self):
        if not self.whole_split:
            return self
        if self.max_pages is None:
            raise ValueError(
                "whole_split=True requires max_pages to be set: a selection of everything "
                "is deliberate and bounded, like all_projects."
            )
        if self.train_projects or self.eval_projects or self.all_projects:
            raise ValueError(
                "whole_split=True selects the split as it lies and cannot be combined with "
                "train_projects, eval_projects or all_projects."
            )
        return self

    @model_validator(mode="after")
    def _check_all_projects_guard(self):
        if not self.all_projects:
            return self
        if self.max_pages is None:
            raise ValueError(
                "all_projects=True requires max_pages to be set. "
                "Pass max_pages to bound the selection; without it, all_projects "
                "would select all 694 projects (~6.6 TB), which is larger than the disk."
            )
        if self.train_projects:
            raise ValueError(
                "all_projects=True and train_projects cannot both be set. "
                "Use one or the other, not both."
            )
        return self


#: Alias so that callers can refer to the schema by name rather than as
#: ``DatasetSpec`` everywhere.
DatasetSelection = DatasetSpec


class DatasetCounts(BaseModel):
    """Per-dataset materialisation counts written to the job record."""

    hf_repo: str
    pages_written: int = 0
    pages_skipped: int = 0
    lines: int = 0
    chars: int = 0
    samples_written: int = 0
    #: Lines whose aspect ratio marks them as probably mis-segmented (#90).
    #: Three-valued, for the reason ``reserved_pages`` is (#119): ``n`` lines
    #: dropped, ``0`` checked and none found, ``None`` **this prepare did not
    #: look**. Read back from an artefact built before 17.09.2026 a default of
    #: ``0`` states a finding about a check that never ran, and a number
    #: measured on such a corpus is not reproducible by today's pipeline
    #: (#115 — ``sweep_train.arrow`` still holds a 177:1 line).
    wide_lines: int | None = None
    #: The widest ratio seen, measured *before* the drop so the tail is
    #: reported. ``None`` for the same reason; ``0.0`` would read as "no line
    #: was wider than nothing".
    max_aspect: float | None = None
    #: Pages of uncorrected recogniser output found, left out unless the spec
    #: says ``allow_machine_text``. ``None``: this prepare did not look.
    machine_pages: int | None = None


class KrakenTrainParams(BaseModel):
    """Hyperparameters for a kraken recognition run (defaults = §3a of the plan)."""

    model_config = ConfigDict(protected_namespaces=())

    spec: str = KRAKEN_PLUS_SPEC
    batch_size: int = Field(default=256, ge=1)
    #: ``cosine``, not ``1cycle``: kraken 7.0.2 hands ``OneCycleLR`` a
    #: ``steps_per_epoch`` counted in **samples**, so the cycle is ``batch_size``
    #: times too long and no run ever leaves the warmup — every kraken run this
    #: project did before 2026-09-15 trained at a near-constant ``lrate / 25``
    #: (#96). ``1cycle`` stays in the type so job records written then still load;
    #: :func:`ketos_cmd.train_cmd` refuses to build a new run with it.
    schedule: Literal[
        "constant", "1cycle", "exponential", "step", "reduceonplateau", "cosine"
    ] = "cosine"
    lrate: float = Field(default=1e-4, gt=0.0)
    quit: Literal["early", "fixed"] = "fixed"
    epochs: int = Field(default=50, ge=1)
    min_epochs: int | None = Field(default=None, ge=0)
    lag: int = Field(default=10, ge=1)
    augment: bool = True
    normalization: Literal["NFD", "NFKD", "NFC", "NFKC"] | None = "NFD"
    normalize_whitespace: bool = True
    # coreml until #36 switches kraken_svc to kraken.models.load_models —
    # kraken 7.0.2 serves only CoreML through load_any, though ketos writes
    # safetensors by default.
    weights_format: Literal["safetensors", "coreml"] = "coreml"
    #: Codec handling when fine-tuning (``--load``); irrelevant from scratch.
    resize: Literal["add", "union", "both", "new", "fail"] = "fail"
    freeze_backbone: int | None = Field(default=None, ge=0)
    accumulate_grad_batches: int = Field(default=1, ge=1)
    pad: int | None = Field(default=None, ge=0)
    warmup: int | None = Field(default=None, ge=0)
    seed: int = 42
    workers: int = Field(default=8, ge=0)
    #: Always ``cuda:0``: the scheduler allocates a physical card and sets
    #: ``CUDA_VISIBLE_DEVICES`` to it for the child, so the card the job got is
    #: the only one the process can see (#12). Which card that was is on the
    #: job record as ``TrainJob.gpu``, not here — this is what the process
    #: addresses, that is where it ran.
    device: str = "cuda:0"
    #: Held-out benchmarks scored after the validation split (#124). Until this
    #: existed only the VLM backend had them, so no kraken run could report a
    #: number against a named held-out set — `cer` was its own split, which is a
    #: different set per job and comparable with nothing outside it. That is what
    #: left `kraken-medieval-german-v2`'s 0.2131 a figure measured by hand.
    benchmarks: list["BenchmarkSpec"] = Field(default_factory=list)

    @model_validator(mode="after")
    def _one_cycle_needs_a_full_cycle(self) -> "KrakenTrainParams":
        """kraken derives the 1cycle length from ``--epochs``, so early stopping
        can cut the cycle off mid-ramp and leave the LR nowhere near its annealed
        value. If someone asks for both anyway, hold the run to the full cycle by
        defaulting ``min_epochs`` to ``epochs``.

        This was written believing OneCycleLR is stepped per batch. It is stepped
        per batch, but kraken sizes the cycle in **samples** (#96), so the cycle
        is ``batch_size`` times too long and cutting it short is the smaller of
        the two problems by far. The guard is kept for the day the sizing is
        fixed upstream; until then ``train_cmd`` does not let a 1cycle run start.
        """
        if self.schedule == "1cycle" and self.quit == "early" and self.min_epochs is None:
            object.__setattr__(self, "min_epochs", self.epochs)
        return self

    @property
    def effective_batch_size(self) -> int:
        return self.batch_size * self.accumulate_grad_batches


#: Never adapt the vision or audio encoder. A regex, because peft matches an
#: exclusion *list* by suffix and would silently exclude nothing; see
#: :attr:`VlmTrainParams.exclude_modules`.
#:
#: Three names, and the alternation at the front rather than ``.*\.``: a tower is
#: not always nested. Qwen2.5-VL — and therefore ``allenai/olmOCR-2-7B-1025``,
#: which is one — carries its encoder at the **top level**, as
#: ``visual.blocks.0.mlp.gate_proj``, so a pattern that demands a leading dot
#: matches none of its 96 tower modules. Read off the weight index on
#: 2026-10-01: 292 of olmOCR's weights carry one of our ``target_modules``
#: names, 196 under ``model.`` and 96 under ``visual.``.
DEFAULT_EXCLUDE_MODULES = r"(?:^|.*\.)(vision_tower|audio_tower|visual)\..*"


class VlmTrainParams(BaseModel):
    """Hyperparameters for a QLoRA fine-tune of a Qwen3-VL base.

    Defaults follow ``lassberg/vlm_training`` (the pipeline these numbers were
    tuned in) except where this machine forces a different choice — each such
    deviation is noted on the field. The memory arguments below were made when
    training shared a card with the serving engines; since 16.09.2026 a run owns
    its card.

    **One of them has now been measured** (#137, 03.10.2026): the footprint, see
    :attr:`load_in_4bit`. The rest — ``batch_size``, ``accumulate_grad_batches``,
    ``max_seq_len`` — have not, and that is #138. They are a search over one axis
    (batch × accumulation is the effective batch, and
    :func:`atr_training.convergence.epochs_for` reads the product), not four
    fields to turn up one at a time.
    """

    model_config = ConfigDict(protected_namespaces=())

    #: ``line`` crops every transcribed ``TextLine`` out of the page by its
    #: PageXML ``Coords``; ``page`` trains on whole pages with the lines joined by
    #: newlines; ``block`` (#57) on runs of ``block_lines`` consecutive lines of
    #: one region, cropped as one image. Line is the default because it is what the
    #: CER is measured against on the serving side for these models, and because a
    #: page sample costs 8× the visual tokens for one training signal.
    #:
    #: A model trained at ``line`` reads lines only: whole pages came back at CER
    #: 0.98-1.00 (serving-atr-inference#165). Train at ``block`` or ``page`` for a
    #: model that reads more than one line per call.
    #: ``mixed`` trains on all three at once, in the shares of
    #: ``granularity_mix`` — the answer to a model that reads one unit and
    #: collapses (line-trained) or over-generates (page-trained) on the others
    #: (#59, measured in #60).
    granularity: Literal["line", "block", "page", "mixed"] = "line"
    #: Lines per sample at ``granularity: block`` and in a mix; ignored otherwise.
    block_lines: int = Field(default=6, ge=1, le=16)
    #: Enlarge every line and block crop this many times when it is cut, within
    #: the kind's pixel budget. None = native pixels. Only for crops: a page
    #: sample is never enlarged, so the field is refused at ``granularity: page``.
    #:
    #: It adds no information, and that is not what it is for. Apertus 1.5 sees
    #: an image as one discrete code per 16 x 16 pixels, and a letter smaller than
    #: a cell does not survive the quantisation (training-atr-models#314). On the
    #: 166 settled GT pages, four-line strips read at 22.4 % CER enlarged 2x
    #: against 30.4 % at native size and 31.1 % for the whole page; on Basel's
    #: small scans 16.1 % against 36.3 % (#317). Training has to see the scale
    #: serving reads at, so the registry entry carries it as well.
    crop_scale: float | None = Field(default=None, gt=1.0, le=4.0)
    #: Shares per sample kind at ``granularity: mixed``; None takes
    #: :data:`DEFAULT_GRANULARITY_MIX`. Refused for any other granularity, so a
    #: mix that is silently ignored cannot happen.
    granularity_mix: dict[str, float] | None = None
    prompt: str = VLM_PROMPT

    # ── QLoRA ────────────────────────────────────────────────────────────────
    #: 4-bit NF4 + double quant. ``False`` = LoRA on a bf16 base, which did not fit
    #: an 8B beside the serving engines on the shared box.
    #:
    #: **Measured on a card a run owns alone** (asteraix, 03.10.2026, #137):
    #: Qwen3-VL-8B with the default adapters and gradient checkpointing, before
    #: the first step, holds **17.31 GiB of 44.42** in bf16 against **9.25 GiB**
    #: in 4-bit. So bf16 fits with 27.1 GiB left for activations, and the epic's
    #: question — does an 8B train without 4-bit if 92 GB are reachable — is
    #: answered one level down: 44 is enough, NVLink is not needed for it.
    #:
    #: And it is **slower**. 96 page samples, batch 1 x accumulate 16, one epoch:
    #: bf16 took 247.6 s against 4-bit's 301.5 s — **22 % faster** — peaking at
    #: 27,763 MiB against 21,675 of 45,486. nf4 dequantises every weight on every
    #: pass, and an A40 runs bf16 matmuls natively, so the quantisation was buying
    #: memory at the cost of time.
    #:
    #: The default stays ``True`` until a run says otherwise, because neither
    #: number is a CER. What is measured is that `False` fits, with 17.3 GiB free
    #: at batch 1, and costs less time; what is not measured is what either does
    #: to a trained model. That comparison is #138's, and it is the one that may
    #: move this default.
    load_in_4bit: bool = True
    lora_r: int = Field(default=64, ge=1)
    lora_alpha: int = Field(default=128, ge=1)
    lora_dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    target_modules: list[str] = Field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj",
                                 "gate_proj", "up_proj", "down_proj"]
    )
    #: Modules the adapters must not touch, as a **regular expression** matched
    #: against the full module path. A list would be the obvious type and is the
    #: wrong one: peft matches a list by suffix, so ``["vision_tower"]`` excludes
    #: nothing at all and does it silently (measured against peft 0.20.0) — the
    #: same shape of failure as the visual budget that looked set and was not
    #: (#86). A regex is the only form that can name a subtree.
    #:
    #: The default freezes the vision and audio encoders, which is what every run
    #: so far has done without saying so: ``target_modules`` matches by suffix
    #: too, and in Qwen3-VL-4B and Qwen3.5-4B all 252 and 128 matches are inside
    #: ``model.language_model`` — their towers do not use these names. Qwen2.5-VL
    #: does: 96 of olmOCR-2-7B's 292 matches sit in a top-level ``visual.``
    #: subtree, which is why the pattern also anchors at the start. Gemma 4's
    #: do: E4B has 112 in ``model.vision_tower`` and 36 in ``model.audio_tower``,
    #: wrapped in ``Gemma4ClippableLinear``, which peft refuses outright
    #: (training-atr-models#95). So this default changes nothing for any measured
    #: run and makes the families comparable rather than accidentally different.
    exclude_modules: str = DEFAULT_EXCLUDE_MODULES
    #: lassberg trains ``lm_head`` as well, which helps when the ground truth has
    #: characters the tokenizer rarely saw. It is off here by default: at Qwen3-VL's
    #: 151 k vocab that single module is ~620 M trainable parameters, whose fp32
    #: master weights and optimizer state add several GB. That was decisive on the
    #: shared card; on asteraix a run owns its card, so this is now a question about
    #: the run's own budget — worth trying when the ground truth has such characters.
    modules_to_save: list[str] = Field(default_factory=list)

    # ── optimisation ─────────────────────────────────────────────────────────
    #: Minimum epochs. With ``max_epochs`` set this is a floor, not a count.
    epochs: int = Field(default=3, ge=1)
    #: Ceiling for the continuation policy (#88). None = train exactly ``epochs``
    #: and stop, the old behaviour. Set it and the run keeps going while the
    #: validation loss still improves, the way kraken's ``--quit early`` does —
    #: ``kraken-medieval-shard00-std`` ran to epoch 66 under a 30-epoch schedule
    #: and peaked at 21, which a fixed count would have missed by 45 epochs.
    max_epochs: int | None = Field(default=None, ge=1)
    #: Evaluations without a real improvement before stopping.
    patience: int = Field(default=2, ge=1)
    #: How much better counts as better. Without it a loss that improves in the
    #: fifth decimal reads as improvement and the run never stops on its own.
    min_delta: float = Field(default=1e-4, ge=0.0)
    #: A budget in optimizer steps that ends the run before the epochs do. None
    #: = train the epochs. Set, it overrides them on the Trainer (``max_steps``)
    #: and the learning-rate schedule spans the capped run. A sweep rung budgets
    #: in steps, and on a 405k-line corpus at effective batch 16 the smallest
    #: epoch count is already ~25,000 of them — so without this a "3,000-step"
    #: screening rung silently ran a whole epoch (#138, found 12.10.2026).
    max_steps: int | None = Field(default=None, ge=1)
    #: Page samples can exceed 4 k tokens, so >1 risks OOM; scale with grad accum.
    batch_size: int = Field(default=1, ge=1)
    accumulate_grad_batches: int = Field(default=16, ge=1)
    lrate: float = Field(default=2e-4, gt=0.0)
    lr_scheduler: Literal["cosine", "linear", "constant"] = "cosine"
    warmup_ratio: float = Field(default=0.05, ge=0.0, lt=1.0)
    weight_decay: float = Field(default=0.0, ge=0.0)
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    optim: str = "paged_adamw_8bit"
    gradient_checkpointing: bool = True

    # ── budgets ──────────────────────────────────────────────────────────────
    #: None = the granularity's entry in VLM_PIXEL_BUDGET / VLM_MAX_SEQ_LEN.
    #: Checkpoint every N optimizer steps. 0 keeps the per-epoch strategy, which
    #: is right when an epoch is minutes. It is useless on a preemptable queue at
    #: corpus scale: one epoch over 10 M line crops is days, the walltime is 24 h,
    #: and a job preempted at hour 23 with epoch-only checkpoints resumes from
    #: nothing. Set it to something that costs a few minutes of redone work.
    save_steps: int = Field(default=0, ge=0)
    max_pixels: int | None = Field(default=None, ge=32 * 32)
    #: None takes the granularity's entry in :data:`VLM_MAX_SEQ_LEN` (line 512,
    #: page 4096). It **dimensions nothing**: the collator calls the processor
    #: without ``truncation`` or ``max_length``, because truncating a multimodal
    #: sequence severs the image tokens from the placeholders indexing them and
    #: yields an invalid sample rather than a short one (#86). It reaches exactly
    #: one place, the collator's threshold, and what it produces is the count a
    #: reader of an OOM needs.
    #:
    #: **Measured, 11.10.2026** (#138, `scripts/measure_sequence_lengths.py`) on
    #: 200 of the 9,441 page samples of
    #: ``20260916T115939Z-qwen3vl-german-pages-v5-asteraix``, Qwen3-VL-4B's
    #: processor, against the page budget of 4096:
    #:
    #: =====================  ======  ===  =======  ===========
    #: half of the draw       median  p90  longest  over budget
    #: =====================  ======  ===  =======  ===========
    #: 100 random              2,428  2,955   4,076      **0**
    #: 100 worst-case          3,419  5,109   5,539      48
    #: =====================  ======  ===  =======  ===========
    #:
    #: So **4096 fits the corpus and not its tail.** An ordinary page sits at 59 %
    #: of the budget and the random half crossed it not once — its longest came
    #: 20 tokens short, which is chance over 100 samples and also says the budget
    #: sits right at the edge of the ordinary distribution. The expensive tail
    #: crosses it in nearly half of its samples, and the worst sample costs
    #: **35 % more than planned**.
    #:
    #: It therefore **stays at 4096**, which #138 allows as an answer: raising it
    #: would move a warning threshold and allocate nothing, and a warning that
    #: fires on the tail is the useful one. What the numbers add is the figure an
    #: OOM is read against — a page sample can cost 5,539 tokens, not 4,096.
    #:
    #: Counts are per tokeniser: another base is another number.
    max_seq_len: int | None = Field(default=None, ge=32)
    #: Drop training samples whose transcription is shorter than this. 0 = off.
    #: **Training only** — validation keeps every sample, so a CER stays
    #: comparable with runs made before the filter existed.
    #:
    #: For the reason it exists, see the medieval corpus: 20.9 % of its lines are
    #: 1-3 characters (folio numbers, column figures, marginalia), against 0.8 %
    #: in the 19th-century one. A model trained on them learns to emit
    #: end-of-turn early and then writes only the first word of every real line -
    #: output/reference length ran 1.70 at 1-3 chars, 0.67 at 4-15, 0.14 at
    #: 16-40, for a corpus-wide length_ratio of 0.48 and a CER near 0.55 that had
    #: nothing to do with the hyperparameters.
    min_train_chars: int = Field(default=0, ge=0)

    # ── evaluation ───────────────────────────────────────────────────────────
    #: Generating a transcription per sample is ~1 s; a full validation split of
    #: 20 k lines would take longer than the training. Capped, and the cap is
    #: recorded in the report so a CER is never quietly measured on a subset the
    #: reader did not know about.
    eval_samples: int = Field(default=200, ge=1)
    #: Which ``eval_samples`` of the validation set are scored. None = drawn with
    #: ``seed``, the old behaviour — which made every noise-floor run of #138
    #: score a *different* 200 lines: four seeds, four draws (md5 3cf6…, c8c3…,
    #: b7ab…, 4bd3…), and a spread that mixed the model's variance with the
    #: draw's. Runs that are to be compared set the same ``eval_seed`` and vary
    #: ``seed`` alone. Measured 14.10.2026.
    eval_seed: int | None = None
    #: None = the granularity's entry in VLM_MAX_NEW_TOKENS. An explicit value
    #: overrides it, the same contract ``max_pixels`` and ``max_seq_len`` follow.
    max_new_tokens: int | None = Field(default=None, ge=1)

    # ── run ──────────────────────────────────────────────────────────────────
    seed: int = 42
    workers: int = Field(default=4, ge=0)
    #: Always ``cuda:0``: the scheduler allocates a physical card and sets
    #: ``CUDA_VISIBLE_DEVICES`` to it for the child, so the card the job got is
    #: the only one the process can see (#12). Which card that was is on the
    #: job record as ``TrainJob.gpu``, not here — this is what the process
    #: addresses, that is where it ran.
    device: str = "cuda:0"
    #: Weights & Biases run name; None = reporting off (the box has no wandb key).
    wandb_run: str | None = None

    @model_validator(mode="after")
    def _check_epoch_bounds(self):
        if self.max_epochs is not None and self.max_epochs < self.epochs:
            raise ValueError(
                f"max_epochs={self.max_epochs} is below epochs={self.epochs}. "
                "`epochs` is the floor and `max_epochs` the ceiling (#88)."
            )
        return self

    # ── benchmarks ──────────────────────────────────────────────────────────
    #: Optional held-out benchmarks evaluated alongside the validation split.
    #: Each entry is a (dataset, project) pair from which a JSONL is built in
    #: the ``prepare`` stage and evaluated in ``test``. The score surfaces on
    #: the model card as the primary quality claim; the split CER is preserved
    #: below it.
    benchmarks: list[BenchmarkSpec] = Field(default_factory=list)

    @property
    def continuation(self):
        """The policy this run trains under, or None for a fixed epoch count."""
        from atr_training.continuation import ContinuationPolicy

        if self.max_epochs is None:
            return None
        return ContinuationPolicy(
            min_epochs=self.epochs, max_epochs=self.max_epochs,
            patience=self.patience, min_delta=self.min_delta,
            greater_is_better=False,          # the metric is eval_loss
        )

    @property
    def effective_batch_size(self) -> int:
        return self.batch_size * self.accumulate_grad_batches

    def kinds(self) -> tuple[str, ...]:
        """The sample kinds this job trains on, in a stable order."""
        if self.granularity != "mixed":
            return (self.granularity,)
        return tuple(k for k in VLM_SAMPLE_KINDS if k in self.mix())

    def mix(self) -> dict[str, float]:
        """The shares per kind, normalised to 1. A single granularity is its own mix."""
        if self.granularity != "mixed":
            return {self.granularity: 1.0}
        raw = self.granularity_mix or DEFAULT_GRANULARITY_MIX
        total = sum(raw.values())
        return {k: v / total for k, v in raw.items()}

    def pixel_budget(self) -> int:
        """The ceiling for the processor. Each kind is fitted to its own budget
        before it reaches the processor (``kind_budgets``), so this is the largest
        of them — a smaller ceiling would shrink the page samples a second time."""
        if self.max_pixels:
            return self.max_pixels
        return max(VLM_PIXEL_BUDGET[k] for k in self.kinds())

    def kind_budgets(self) -> dict[str, int]:
        """Pixels per sample kind, which is what a mixed batch needs."""
        if self.max_pixels:
            return {k: self.max_pixels for k in self.kinds()}
        return {k: VLM_PIXEL_BUDGET[k] for k in self.kinds()}

    def sequence_budget(self) -> int:
        if self.max_seq_len:
            return self.max_seq_len
        return max(VLM_MAX_SEQ_LEN[k] for k in self.kinds())

    def generation_budget(self) -> int:
        """How many tokens evaluation may generate for one sample."""
        if self.max_new_tokens:
            return self.max_new_tokens
        return max(VLM_MAX_NEW_TOKENS[k] for k in self.kinds())

    @model_validator(mode="after")
    def _check_crop_scale(self) -> "VlmTrainParams":
        if self.crop_scale is not None and self.granularity == "page":
            raise ValueError("crop_scale enlarges line and block crops; a page sample "
                             "is not cut and is never enlarged")
        return self

    @model_validator(mode="after")
    def _check_mix(self) -> "VlmTrainParams":
        if self.granularity_mix is not None:
            if self.granularity != "mixed":
                raise ValueError(
                    f"granularity_mix is only meaningful at granularity: mixed, "
                    f"not {self.granularity!r}"
                )
            unknown = sorted(set(self.granularity_mix) - set(VLM_SAMPLE_KINDS))
            if unknown:
                raise ValueError(f"granularity_mix: unknown kind(s) {unknown}; "
                                 f"pick from {list(VLM_SAMPLE_KINDS)}")
            if not self.granularity_mix or any(v <= 0 for v in self.granularity_mix.values()):
                raise ValueError("granularity_mix: every share must be greater than 0 "
                                 "(leave a kind out instead of asking for none of it)")
        return self


class TrOCRTrainParams(BaseModel):
    """Hyperparameters for a TrOCR fine-tune (microsoft/trocr-* or dh-unibe/*)."""

    model_config = ConfigDict(protected_namespaces=())

    # ── model ────────────────────────────────────────────────────────────────
    #: TrOCR is a fine-tune only — a base model is always required. Copied up to
    #: ``TrainRequest.base_model`` at validation, which is what the runner and the
    #: step-count guard read.
    base_model: str = TROCR_BASE_MODEL

    # ── seq2seq optimisation ─────────────────────────────────────────────────
    epochs: int = Field(default=3, ge=1)
    batch_size: int = Field(default=1, ge=1)
    accumulate_grad_batches: int = Field(default=8, ge=1)
    lrate: float = Field(default=5e-5, gt=0.0)
    lr_scheduler: Literal["cosine", "linear", "constant"] = "cosine"
    warmup_ratio: float = Field(default=0.1, ge=0.0, lt=1.0)
    weight_decay: float = Field(default=0.0, ge=0.0)
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    optim: str = "adamw_torch"
    gradient_checkpointing: bool = True

    # ── generation at eval time ──────────────────────────────────────────────
    #: Tokens to generate at most per sample during evaluation.
    max_new_tokens: int = Field(default=256, ge=1)
    #: Beam width for beam search at eval. 1 = greedy. 4 by default since
    #: 25.10.2026: on the first real run (#37) greedy decoding ran on after short
    #: lines — "1780 Januar 20." came back with eighty dots — and beam search with
    #: early stopping took the same checkpoint on the same 500 lines from CER
    #: 1.01 to 0.74, and to 0.54 with :attr:`no_repeat_ngram_size` beside it.
    beam_size: int = Field(default=4, ge=1)
    #: Length penalty passed to ``model.generate`` in beam search. Positive values
    #: encourage longer sequences; negative encourage shorter. 1.0 is
    #: transformers' own default and what the 0.54 above was measured at; the
    #: former 0.0 scores beams by their summed log-probability, which favours
    #: the shortest hypothesis — the opposite of the error it is meant to fix.
    length_penalty: float = Field(default=1.0, ge=-2.0, le=2.0)
    #: No token n-gram of this size may occur twice in one output; 0 turns the
    #: block off. 3 by default because it was measured, on the same checkpoint
    #: and the same 500 lines (#37): beam 4 alone read at CER 0.737, with the
    #: block at 0.543. The obvious cost — a line that genuinely repeats, like a
    #: table of contents' ". . . . 76" — did not show: on the 37 references with
    #: a repeated token trigram the block took the CER from 1.49 to 0.70, because
    #: the model's own loops cost far more than one suppressed real repeat.
    no_repeat_ngram_size: int = Field(default=3, ge=0)

    # ── evaluation ───────────────────────────────────────────────────────────
    eval_samples: int = Field(default=200, ge=1)

    # ── run ──────────────────────────────────────────────────────────────────
    seed: int = 42
    workers: int = Field(default=4, ge=0)
    #: Always ``cuda:0``: the scheduler allocates a physical card and sets
    #: ``CUDA_VISIBLE_DEVICES`` to it for the child, so the card the job got is
    #: the only one the process can see (#12). Which card that was is on the
    #: job record as ``TrainJob.gpu``, not here — this is what the process
    #: addresses, that is where it ran.
    device: str = "cuda:0"
    #: Weights & Biases run name; None = reporting off.
    wandb_run: str | None = None
    #: Precision. TrOCR's ViT backbone benefits from amp (bf16); fp32 is slower.
    precision: Literal["fp32", "fp16", "bf16"] = "bf16"

    @property
    def effective_batch_size(self) -> int:
        return self.batch_size * self.accumulate_grad_batches


#: Which params model each engine's ``params`` block is parsed as.
PARAMS_BY_ENGINE: dict[str, type[BaseModel]] = {
    "kraken": KrakenTrainParams,
    "trocr": TrOCRTrainParams,
    "vllm": VlmTrainParams,
}


class TrainRequest(BaseModel):
    """A submitted training job."""

    #: Store this run's compiled corpus in the artefact cache? None = whatever
    #: the box is set to (``TrainerSettings.artefact_cache``); set is set (#22).
    #:
    #: A per-run answer because the cost and the benefit are per run. Storing the
    #: corpus of ``qwen3vl-german-xix-v2`` took **14 of the job's 16.5 hours** on
    #: GPFS — 966,748 files, one metadata operation each — for a copy no run has
    #: ever read, and which that corpus will very likely never need again. The
    #: global switch could not say that: it is the box's policy, and a box serves
    #: runs that want the cache and runs that do not.
    artefact_cache: bool | None = None

    model_config = ConfigDict(protected_namespaces=())

    engine: TrainEngine = "kraken"
    model_id: str
    #: The datasets to train on. At least one; each entry selects a HuggingFace
    #: repo and a list of projects (or ``all_projects``).
    #: For backwards compatibility a single ``dataset`` field is also accepted
    #: and normalised to a one-element list.
    datasets: list[DatasetSpec] = Field(min_length=1)

    @property
    def dataset(self) -> DatasetSpec:
        """The single dataset — for the paths that only make sense with one.

        Reading this on a multi-dataset job **raises** rather than quietly
        returning the first. Most of the subsystem was written when a job had
        exactly one dataset, and silently handing back ``datasets[0]`` would turn
        every un-migrated call site into a wrong answer instead of an error: a
        model card naming one corpus for a model trained on three, a spec
        verified while two others were not. Loud is the whole point — this repo's
        recurring failure is a plausible number from a path nobody checked.
        """
        if len(self.datasets) != 1:
            raise MultipleDatasets(
                f"this job has {len(self.datasets)} datasets, so `.dataset` is "
                "ambiguous. The caller needs to handle `.datasets` explicitly — "
                "verifying, reporting or publishing only the first would be wrong "
                "in a way that reads as correct."
            )
        return self.datasets[0]
    #: kraken: registry id or raw Zenodo DOI to fine-tune from, None = from
    #: scratch. vllm: the HF base checkpoint the LoRA adapts — never None, since
    #: there is no such thing as training a VLM from scratch here; it defaults to
    #: :data:`VLM_BASE_MODEL`.
    base_model: str | None = None
    params: KrakenTrainParams | TrOCRTrainParams | VlmTrainParams = Field(
        default_factory=KrakenTrainParams
    )
    #: Run even when the step-count guard says the configuration cannot converge
    #: (#72). For a deliberate smoke test; the override is recorded on the job so
    #: the resulting CER is never read as an ordinary one.
    force: bool = False
    notes: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _normalise_datasets_and_params(cls, data):
        """Accept both the old ``dataset`` field and the new ``datasets`` list.

        ``dataset`` (singular) is normalised to a one-element ``datasets`` list so
        that every code path downstream only has to handle ``datasets``.
        """
        if not isinstance(data, dict):
            return data

        # Normalise singular ``dataset`` → ``datasets`` for backwards compat.
        if "datasets" not in data and "dataset" in data:
            data = {**data, "datasets": [data["dataset"]]}

        # Parse ``params`` as the model belonging to ``engine``.
        engine = data.get("engine", "kraken")
        model = PARAMS_BY_ENGINE.get(engine)
        if model is None:
            return data  # unknown engine: let the Literal produce the error
        params = data.get("params")
        if params is None:
            return {**data, "params": model()}
        if isinstance(params, dict):
            return {**data, "params": model(**params)}
        if not isinstance(params, model):
            raise ValueError(
                f"engine {engine!r} takes {model.__name__}, got {type(params).__name__}"
            )
        return data

    @model_validator(mode="after")
    def _check_model_id(self) -> "TrainRequest":
        if not MODEL_ID_RE.match(self.model_id):
            raise ValueError(
                f"model_id {self.model_id!r} must match {MODEL_ID_RE.pattern} "
                "(it becomes a directory name and a registry id)"
            )
        if self.engine == "vllm" and not self.base_model:
            object.__setattr__(self, "base_model", VLM_BASE_MODEL)
        if self.engine == "trocr" and not self.base_model:
            # TrOCR is a fine-tune only, and its base sat on the *params* model
            # while the runner and the convergence guard both read
            # ``request.base_model``. Left unfilled, a submitted job passed
            # ``--base-model None`` to the training script, and #72 judged it
            # "from scratch" — the 2,000-step floor rather than the 500 a
            # fine-tune needs. One field is the source of truth; params supplies
            # the default.
            object.__setattr__(self, "base_model",
                               getattr(self.params, "base_model", TROCR_BASE_MODEL))
        return self


# ── job record ──────────────────────────────────────────────────────────────


class BenchmarkSpec(BaseModel):
    """A named held-out evaluation set evaluated alongside the validation split.

    A benchmark differs from the validation split in one crucial respect: its
    documents do not appear in training at all. A value computed over material
    that overlaps training is not a held-out score and must not be published as
    one.

    This docstring used to say the held-out registry enforced that. It does not:
    :func:`atr_training.runner_base._reserve_eval_documents` drops only the
    ``docId``s hand-written into ``config/heldout_eval_documents.json``, and a
    benchmark named in a request never reaches that file — so for two months the
    evaluation ran unconditionally and ``measured_on`` was set regardless (#23).
    What enforces it is the check before the benchmark evaluation itself,
    ``vlm_train_svc.runner.Pipeline._refuse_contaminated_benchmark``, which
    compares the two manifests by document and fails the stage rather than
    producing a number. Naming a benchmark here does **not** hold its documents
    out of training; it asks for them to be checked.

    Benchmarks are optional: a run without benchmarks produces a split-only
    ``cer`` as before. A run with benchmarks produces both and ``publish.py``
    surfaces the benchmark score as the primary claim.
    """

    model_config = ConfigDict(protected_namespaces=())

    #: HF dataset id, e.g. ``dh-unibe/image-text_federal-minutes-testset``.
    hf_repo: str
    #: Project directory name inside that dataset, e.g. ``TEST_federal_minutes``.
    project: str
    #: Split the project lives under, as in ``data/<split>/<project>/``. Named
    #: rather than assumed: a set built to be held out is often published under
    #: ``test``, and a wrong guess here reads as "the benchmark has no pages".
    split: str = "train"
    #: Human-readable label for the model card. None = ``"<repo> / <project>"``.
    label: str | None = None


class Metrics(BaseModel):
    """The evaluation result, whichever backend produced it.

    kraken fills it from the ``ketos test`` report, which states *accuracies*;
    ``cer``/``wer`` are the error rates derived from them (fractions, not
    percent), so a lower number is always better. The VLM backend computes the
    same two directly from generated vs. reference text and leaves kraken's
    accuracy/edit-op fields empty — ``cer`` is the field both agree on, and the
    one the job store insists on before a job may complete.
    """

    chars: int | None = None
    errors: int | None = None
    char_accuracy: float | None = None      # percent, as kraken prints it
    char_accuracy_ci: float | None = None   # case-insensitive, percent
    word_accuracy: float | None = None      # percent
    cer: float | None = None                # 1 - char_accuracy/100
    wer: float | None = None                # 1 - word_accuracy/100
    insertions: int | None = None
    deletions: int | None = None
    substitutions: int | None = None
    #: Ratio of hypothesis chars / reference chars. 1.0 = no over-generation.
    #: > 1.0 = autoregressive model emitting past the reference; < 1.0 = premature
    #: stopping. Primary signal for the stopping vs. reading distinction (#55).
    length_ratio: float | None = None
    #: Truncated CER: hypothesis clipped to reference length before scoring.
    #: Isolates reading ability from stopping ability (#55).
    truncated_cer: float | None = None
    #: How many samples the score is over. The VLM backend caps evaluation
    #: (``VlmTrainParams.eval_samples``), so a CER without this number would hide
    #: that it was measured on a subset.
    samples: int | None = None
    #: Held-out benchmark scores. Present when the request included benchmarks.
    #: A benchmark score is the primary quality claim; ``cer`` is a secondary
    #: check on the validation split, which overlaps training projects.
    benchmark_cer: float | None = None
    benchmark_wer: float | None = None
    benchmark_samples: int | None = None
    #: The benchmark these scores were measured on. None when no benchmark ran.
    measured_on: str | None = None


class Progress(BaseModel):
    epoch: int | None = None
    epochs: int | None = None
    val_accuracy: float | None = None
    pages_written: int | None = None
    lines_written: int | None = None
    #: Transcribed lines trained on, after the split and the reservation (#256).
    #: Distinct from ``lines_written``, which counts every transcribed line found,
    #: evaluation included. A statement about the corpus, and **not** what the
    #: step-count guard divides by — that is ``train_samples`` (#264).
    train_lines: int | None = None
    #: What one training epoch iterates over, in the run's own unit: a line for
    #: kraken, TrOCR and ``granularity: line``, a page at ``page``, a block at
    #: ``block``. The step-count guard (#72) divides by this. The two fields agree
    #: for a line-level run and differ by ~27× on the medieval page corpus
    #: (221,523 lines, 8,088 pages). None = not counted, which every record
    #: written before #264 is.
    train_samples: int | None = None
    #: What the configuration will actually cost, computed once prepare knows the
    #: sample count (#72), and again from the exact count once compile wrote it.
    steps_per_epoch: int | None = None
    total_steps: int | None = None
    #: VLM backend: training examples built in ``compile`` (one per cropped line,
    #: or one per page at ``granularity: page``). Distinct from ``lines_written``,
    #: which counts transcribed lines found while materializing — the two differ
    #: whenever a line is dropped for being unusable as a crop.
    samples_written: int | None = None
    #: Per-dataset materialisation counts (pages, skipped, lines, chars).
    #: Supersedes the flat counters above when multiple datasets are used.
    dataset_counts: list[DatasetCounts] = Field(default_factory=list)
    #: Training pages dropped because their document is reserved for evaluation
    #: (#98). Three-valued on purpose (#119):
    #:
    #: * ``n`` — the registry was consulted and dropped n pages;
    #: * ``0`` — the registry was consulted and matched nothing;
    #: * ``None`` — nothing was checked *in this job*.
    #:
    #: It defaulted to ``0``, so a run that adopted a cached artefact and skipped
    #: ``prepare`` carried a number saying "checked, nothing found" that nobody
    #: had produced. Measured on ``20260916T205123Z-qwen3vl-german-pages-v5``:
    #: ``reserved_pages: 0`` on a job whose corpus was in fact reserved down by
    #: 3,187 pages in the run that built its artefact. In a sweep of dozens of
    #: runs that nobody reads individually, a zero that can mean two things is
    #: not recoverable afterwards.
    reserved_pages: int | None = None
    #: Where that number comes from: ``"prepare"`` when this job measured it, or
    #: ``"artefact <key> built by <job>"`` when it came across with a reused
    #: corpus. ``None`` alongside ``reserved_pages: None`` means nothing checked.
    reserved_pages_source: str | None = None
    #: The held-out registry the corpus was built under, as
    #: ``artefact_cache.heldout_fingerprint`` computes it. Already part of the
    #: cache key, so an artefact built under a different reservation is never
    #: adopted — but the key is not in the job record and this is.
    heldout_fingerprint: str | None = None
    #: Aspect ratio per character over the prepared lines — what the line-geometry
    #: guard compares against the VGSL spec. Recorded so it can travel with a
    #: cached artefact (#109), whose pages are deleted once it is stored.
    aspect_per_char: float | None = None
    #: VLM: samples dropped at compile for a transcription past
    #: ``VLM_MAX_SAMPLE_CHARS``, and the longest one seen *before* the drop (#110).
    #: Measured before so the record shows what the corpus contained, not what
    #: survived — the outlier is the finding.
    long_samples: int | None = None
    #: VLM: training samples dropped at compile for being shorter than
    #: ``min_train_chars``. Validation is never filtered, so this counts the
    #: training split alone.
    short_samples: int | None = None
    max_sample_chars: int | None = None
    #: VLM: samples whose tokenized sequence exceeded ``max_seq_len``, and the
    #: longest one seen (#138). Recorded for the same reason ``long_samples``
    #: above is: the number existed only as a line the training subprocess
    #: printed, kept at most every hundredth time, and a run that OOMed could not
    #: be read against how far over budget its corpus had been.
    #:
    #: Note what this is NOT: ``max_seq_len`` does not truncate. The collator
    #: passes an over-budget sample through whole and says so, because truncating
    #: a multimodal sequence severs the image tokens from the placeholders that
    #: index them and yields an invalid sample rather than a short one — which
    #: killed 20260814T192904Z at step 2 of 774 (#86). So these count samples
    #: that cost more than planned, not samples that lost their tail.
    over_budget_samples: int | None = None
    max_sequence_tokens: int | None = None
    #: The ``max_seq_len`` the two numbers above were measured against, so the
    #: record stays readable after the default moves.
    sequence_budget: int | None = None
    #: Peak GPU memory of the training loop, per card, in MiB — ``{"gpu0":
    #: {"reserved_mib": …, "allocated_mib": …}}``. Read from the allocator's
    #: high-water marks after the last step, with the marks reset just before the
    #: first so model load does not count (#163).
    #:
    #: It exists because the first branch of ``docs/WHERE_A_RUN_RUNS.md`` — does
    #: this run fit on one A40's 44.42 GiB — was a number nobody had tabulated:
    #: one hand-run measurement for one 8B model on page samples, and none at all
    #: for kraken or trocr. Every run now contributes a row.
    #:
    #: ``reserved`` is the deciding figure on the torch side — the caching
    #: allocator keeps freed blocks, so the reserve is what the process holds;
    #: ``allocated`` sits beside it because the difference is fragmentation.
    #:
    #: A **floor**, not occupancy: the CUDA context and every non-torch allocation
    #: are outside these marks, and ``expandable_segments:True`` (set for every
    #: training child, see :meth:`Settings.env_for_child`) accounts the reserve
    #: differently from the driver. So it ranks batch geometries against each
    #: other and does not by itself settle whether a run fits the 45,486 MiB an
    #: A40 makes usable — for that the comparable number is the nvidia-smi sample
    #: taken by ``scripts/measure_vlm_arms.py``.
    #:
    #: Empty on a CPU run and on every engine that trains in a grandchild
    #: process: kraken drives ``ketos`` as an external CLI and imports no torch,
    #: so its peak can only be sampled from outside.
    peak_gpu_mib: dict[str, dict[str, int]] = Field(default_factory=dict)
    #: Watt-hours over the whole job, summed across stages and cards (#184).
    #: Measured, not modelled: :mod:`atr_training.footprint` turns it into carbon
    #: and keeps the factor beside the result, so a later correction to the factor
    #: does not need the run again.
    energy_wh: float = 0.0
    #: The part of ``energy_wh`` recovered from attempts that were preempted or
    #: requeued before their stage ended, read from the ledger the sampler writes
    #: every minute (#184). Before it existed an interrupted run kept only the
    #: energy of its last attempt — 880 Wh for a run that drew on ~46 GPU-hours.
    energy_recovered_wh: float = 0.0
    #: Card-hours over the same intervals as ``energy_wh``, recovered attempts
    #: included: what :mod:`atr_training.footprint` apportions the hardware's
    #: manufacture by (the SCI's M). 0.0 on every record written before it was
    #: kept, which reads as "not counted", not as "no hardware used".
    gpu_hours: float = 0.0
    #: True when any stage shared a card, so part of ``energy_wh`` is not this
    #: job's. Reported and labelled rather than dropped.
    gpu_shared: bool = False
    #: CPU and memory energy over the whole job, **modelled** (#331): allocated
    #: cores × watts per core at TDP × hours, memory at 3 W per 8 GB allocated.
    #: Kept apart from ``energy_wh`` and never summed with it — a measurement and
    #: a model do not add. 0.0 means "not modelled" (unknown processor, or a
    #: record from before the field), which is not "cost nothing".
    energy_cpu_wh_modelled: float = 0.0
    energy_ram_wh_modelled: float = 0.0
    #: The watts per core the model used, and the processor it read, so the
    #: figure can be recomputed when a better rate is known.
    cpu_w_per_core_modelled: float | None = None
    cpu_model_name: str | None = None
    #: The Slurm job this ran as, or None off a scheduler — the one signal that
    #: tells UBELIX from asteraix without configuration (see
    #: :func:`runner_base.slurm_job_id`). It decides whether a model card carries
    #: the cluster's acknowledgement, which is a condition of using it.
    slurm_job_id: str | None = None
    #: The cached artefact (#109) this run's compiled corpus lives in, and
    #: whether this job built it or reused one. Set on both paths, because after
    #: compile the arrows are in the cache rather than in the job directory anyone
    #: would look in first — "which corpus did this run actually train on" has to
    #: stay answerable from the job record alone.
    artefact: str | None = None


class CodeVersion(BaseModel):
    """Which code did something: the git commit of the checkout it was imported from.

    A job record says what was trained and what it scored, and until #147 not
    with which code — so a CER could not be tied to the evaluator that measured
    it. On UBELIX that mattered twice: the container imports the training code from
    a checkout via ``PYTHONPATH``, a job runs whatever that checkout holds when it
    **starts**, and two runs started on a checkout a day behind ``main``.

    ``commit`` is ``None`` when the code does not run from a git checkout (an
    installed wheel) or git is unavailable: unknown is recorded as unknown, never
    guessed. ``dirty`` means tracked files differed from ``commit``.
    """

    commit: str | None = None
    dirty: bool | None = None

    def short(self) -> str:
        if not self.commit:
            return "unknown"
        return self.commit[:12] + ("+dirty" if self.dirty else "")


class Runtime(BaseModel):
    """Where a stage ran: the container image and the transformers it imported (#206).

    Two images run VLM stages on UBELIX, and they differ by a transformers
    major version — ``vlm-train.sif`` (4.57) cannot load ``qwen3_5`` at all,
    ``vlm-train-tf5.sif`` (5.17) can — and a major version changes tokenisation,
    generation defaults and the attention implementation, which is to say the
    CER. Until 10.10.2026 nothing recorded which image a number came from; from
    then on the batch script printed it into the Slurm log, and from this field
    on the record carries it, per stage, beside ``code``.

    ``image`` is what the container runtime says (``APPTAINER_CONTAINER``, the
    path of the image that is running this process), or the ``SIF`` the batch
    script exported; ``None`` means **no container** — asteraix runs its engine
    venvs bare — which is a measured fact, not an unknown. ``transformers`` is
    the installed distribution's version, ``None`` where none is installed
    (kraken's venv). A stage recorded before this field existed has no
    ``runtime`` at all, and readers say "unknown" for it, never "no container".
    """

    image: str | None = None
    transformers: str | None = None

    def short(self) -> str:
        where = Path(self.image).name if self.image else "no container"
        return f"{where} / transformers {self.transformers or 'none'}"


class StageRecord(BaseModel):
    name: JobStage
    status: Literal["pending", "running", "completed", "failed", "cancelled"] = "pending"
    started_at: datetime | None = None
    finished_at: datetime | None = None
    exit_code: int | None = None
    log: str | None = None  # path, relative to the job dir
    #: The code this stage actually ran with, which on a resumed or requeued job
    #: need not be the code the job was created with (#147).
    code: CodeVersion | None = None
    #: The image and transformers this stage ran in (#206); absent on records
    #: from before the field, which readers report as unknown.
    runtime: Runtime | None = None
    #: Peak GPU memory sampled from outside while this stage's subprocess ran,
    #: per card: ``{"gpu0": {"own_mib": …, "card_mib": …}}``. Per stage rather
    #: than per job because the two peaks differ and the smaller one is not the
    #: harmless one: the OOM that forced :func:`vlm_dataset.drop_long_samples`
    #: happened in an *eval* loop, eleven hours into a run whose training steps
    #: had all fitted.
    #:
    #: ``own_mib`` sums only compute apps whose ancestor chain contains the pid
    #: this stage spawned; ``card_mib`` is what the card reported in use at the
    #: same moment, neighbours included. Empty where no reading could be taken —
    #: see :class:`gpu.Peak`, which distinguishes that from a measured zero.
    peak_gpu_mib: dict[str, dict[str, int]] = Field(default_factory=dict)
    #: Watt-hours drawn per card while this stage ran, integrated from
    #: `power.draw` against the real time between samples (#184). The card's
    #: energy, which is the stage's only when the card was not shared —
    #: ``gpu_shared`` says when it was. Empty where no wattage could be read: a
    #: card that answers ``[N/A]`` must not arrive as 0 Wh.
    energy_wh: dict[str, float] = Field(default_factory=dict)
    gpu_shared: bool = False
    #: The stage's CPU and memory energy as modelled (#331), with the cores,
    #: watts per core, hours, memory and the assumption written beside the
    #: figures; None where no processor could be modelled. Never part of
    #: ``energy_wh``.
    energy_cpu_modelled: dict | None = None


class TrainJob(BaseModel):
    """The on-disk record (``job.json``) and the API's job representation."""

    model_config = ConfigDict(protected_namespaces=())

    id: str
    request: TrainRequest
    #: The code the job was created with (#147). Each stage records its own in
    #: ``StageRecord.code``; see :meth:`code_summary`.
    code: CodeVersion | None = None
    status: JobStatus = "queued"
    stage: JobStage | None = None
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
    started_at: datetime | None = None
    finished_at: datetime | None = None
    #: The host whose service accepted the job (``TrainerSettings.host_id``), or
    #: ``ubelix`` for a record Slurm supervises. Only that host may spawn,
    #: reconcile or signal it, because ``pid`` below means nothing anywhere else
    #: (#15). None on the records written before the field existed; read those
    #: through :meth:`JobStore.host_of`, never directly.
    host: str | None = None
    #: The PHYSICAL cards the scheduler allocated (#12). Empty on a job that was
    #: never started, and on every job recorded before cards were allocated —
    #: which is why the scheduler treats empty as "holds no card" rather than as
    #: "holds the default one": guessing would let a second job onto a card an
    #: older run is still using.
    #:
    #: A **list**, although nothing requests two cards today — ``device_map`` is
    #: hardcoded to ``{"": 0}`` in both VLM entry points and `train_qlora` says
    #: "single card by design". It is a list because the alternative is worse in
    #: one specific way: a job over two cards would hold one card according to
    #: the record and two in fact, and the next job would be put on a card it is
    #: already using. That is the shape of the 15.09 failure, and it is cheaper
    #: to carry a list now than to find it then (#137).
    gpus: list[int] = Field(default_factory=list)
    #: PID of the detached runner process group leader — on ``host``.
    pid: int | None = None
    #: Why a queued job has not started yet (e.g. another job is running, or the
    #: GPU is busy). Never a failure — a queued job is still going to run.
    queued_reason: str | None = None
    progress: Progress = Field(default_factory=Progress)
    metrics: Metrics | None = None
    stages: list[StageRecord] = Field(default_factory=list)
    #: Set on failure — a human-readable reason, plus the log tail (never empty
    #: on a failed job; a job that fails silently is the bug we are avoiding).
    error: str | None = None
    log_tail: list[str] = Field(default_factory=list)
    #: Populated by the register stage.
    model_path: str | None = None
    #: The promotion gate (#36): True once a real transcription came back through
    #: the gateway for this model. False with a reason is a normal outcome, not a
    #: failure — the model is trained and registered, it is simply not advertised.
    promoted: bool | None = None
    #: What auto-publish did, in words — including why it did nothing (#88). The
    #: job record is where anyone looks for why a model is or is not on the hub.
    published: str | None = None
    #: What the register stage did with the shared registry, in words: where it
    #: wrote, or why it did not. A Slurm job on UBELIX never writes the registry
    #: (#17) — asteraix registers after the job ends — and this says so, with the
    #: steps to register by hand until that exists.
    registration: str | None = None
    #: Where a Slurm job's weights were copied on the share, checked file by
    #: file, as UBELIX sees it (#441). None when no copy was made — the
    #: ``registration`` note then says why, and that scratch forgets in 30 days.
    share_copy: str | None = None
    promotion_reason: str | None = None
    #: Set when the step-count guard refused the configuration and ``force`` ran it
    #: anyway (#72) — so a CER from a run that was known not to converge is never
    #: mistaken for an ordinary one.
    convergence_override: str | None = None
    #: Set when the line-geometry guard refused the spec and ``force`` ran it
    #: anyway (#91, S10). Kept separate from ``convergence_override``: they refuse
    #: for unrelated reasons — too few optimizer steps versus too few CTC
    #: timesteps — and a record that conflated them could not say which.
    geometry_override: str | None = None
    #: Local scratch holding this run's checkpoints (outside the job directory —
    #: see TrainerSettings.checkpoint_root). Recorded so it is discoverable and
    #: can be cleaned up with the job.
    checkpoint_dir: str | None = None

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_STATUSES

    def code_summary(self) -> dict[str, dict[str, Any] | None]:
        """``{"created": …, "<stage>": …}`` — the code behind each part of this job.

        Written into ``metadata.json`` by the register stage, so a published CER
        names the commit of the evaluator that measured it (the ``test`` entry),
        not only the one the job was submitted with.
        """
        out: dict[str, dict[str, Any] | None] = {
            "created": self.code.model_dump() if self.code else None}
        for record in self.stages:
            out[record.name] = record.code.model_dump() if record.code else None
        return out
