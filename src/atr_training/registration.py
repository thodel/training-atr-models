"""Registering a trained model: one file per model in the shared registry (#14).

Until 16.09.2026 the three runners registered a model by rewriting
``config/models.local.yaml`` (``overlay.upsert_entry``). After the split (#3) that
file sat in *this* checkout, and the gateway on idhefix never read it: every
registration went nowhere, without a word, because a missing overlay was read as
"nothing trained yet".

The handover is now a directory on the research share, read by the gateway
(serving-atr-inference#138, ``atr_serving/shared_registry.py``)::

    <registry_root>/models.yaml        curated, published by the gateway (#5)
    <registry_root>/trained/<id>.yaml  one trained model per file — written here

Its rules, which this module keeps:

* **The file name is the id.** The gateway skips a file whose ``id`` differs, so
  a hand-made copy cannot give one id two sets of weights. The path is derived
  from the id here, never passed in.
* **One mapping, not a list** — the fields of one entry under ``models:``.
* **Atomic.** A tmp file in the *same* directory, then ``os.replace``. The tmp
  name starts with ``.`` and ends with ``.tmp``; the gateway reads neither, so a
  half-written file is never served. The job store has written every
  ``job.json`` on this mount the same way for weeks (``jobstore.py``).
* **One file per model**, because two trainers doing read-modify-write on one
  shared file lose each other's updates (#12) — the job store's answer, one
  level up.
* **``local_path`` is absolute.** The gateway skips a relative one: it names a
  different file on every machine.

What this deliberately does not do on the share (CIFS, ``uid=0``,
``gid=research``, ``forcegid``): no ``chmod``, no ``copy2``, no ``utime`` — a
non-owner gets EPERM, which is how a finished run once failed after training
(see the kraken runner). No rename across filesystems either: the tmp file is a
sibling of its target.

The schema below is this repo's own, not an import of the gateway's
``ModelSpec`` (E3: a thin seam, no shared package). It is kept in step by a
contract test against the gateway's example file, copied to
``tests/fixtures/registry/trained/example.yaml``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import shlex
import socket
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import yaml
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from atr_training.backends import (
    is_gemma4_base,
    is_hybrid_base,
    needs_apertus_fork,
    needs_transformers_5,
)
from atr_training.contracts import MODEL_ID_RE
from atr_training.weights_digest import WeightsDigest

__all__ = [
    "CorpusCount",
    "Describing",
    "HYBRID_MAX_NUM_SEQS",
    "HYBRID_VLLM_VENV",
    "MM_PROCESSOR_KWARGS",
    "describe_registrations",
    "describe_training",
    "TRAINED_DIRNAME",
    "WEIGHT_SUFFIXES",
    "Registration",
    "RegistrationError",
    "Sizing",
    "VramMeasurement",
    "is_registration_name",
    "launch_problems",
    "manual_registration",
    "read_registration",
    "registration_path",
    "served_soft_tokens",
    "set_enabled",
    "size_weights",
    "soft_token_args",
    "trained_dir",
    "vllm_launch_defaults",
    "weights_mib",
    "write_registration",
]

#: What counts as weights when :func:`weights_mib` sizes a directory. Everything
#: else beside them (``metadata.json``, a README, tokenizer files, the kraken
#: training log) is not what a card has to hold.
WEIGHT_SUFFIXES = frozenset({".mlmodel", ".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf"})


def weights_mib(path: str | Path) -> int | None:
    """The size of the weights at ``path`` in MiB, rounded up — or None.

    This is what ``vram_mb`` means on the gateway (``atr_serving/manager.py``):
    the weights, on top of which vLLM adds its KV cache and scratch. It is not
    the training peak from ``StageRecord.peak_gpu_mib``, which measures a
    different thing (#163) and must not be written here.

    A file is sized as it is; a directory as the sum of its weight files
    (:data:`WEIGHT_SUFFIXES`). None when there is nothing to size — a missing
    path, or a directory without weight files — because "could not measure" is
    not "needs nothing" (#165, #225).
    """
    target = Path(path)
    try:
        if target.is_file():
            size = target.stat().st_size
        elif target.is_dir():
            size = sum(f.stat().st_size for f in target.rglob("*")
                       if f.is_file() and f.suffix.lower() in WEIGHT_SUFFIXES)
        else:
            return None
    except OSError:
        return None
    if size <= 0:
        return None
    return max(1, math.ceil(size / 2 ** 20))

#: ``<registry_root>/trained`` — the gateway's ``TRAINED_DIRNAME``.
TRAINED_DIRNAME = "trained"
SUFFIX = ".yaml"

#: A venv directory name under the gateway's ``.venvs/``, and nothing that could
#: climb out of it. The gateway's ``_VENV_NAME``, restated (serving 58f678a).
VENV_NAME_RE = re.compile(r"[A-Za-z0-9._-]+")

#: The ``vllm serve`` flags the gateway's launcher sets itself
#: (serving ``registry._LAUNCHER_OWNED_ARGS``): a registration overriding them
#: would serve on a port or with a memory share the manager does not know.
LAUNCHER_OWNED_ARGS = frozenset({
    "--host", "--port", "--served-model-name", "--gpu-memory-utilization",
})


class RegistrationError(RuntimeError):
    """A registration could not be written or read. Carries the path and why."""

    def __init__(self, path: Path, reason: str) -> None:
        super().__init__(f"{path}: {reason}")
        self.path = path
        self.reason = reason


class VramMeasurement(BaseModel):
    """The gateway's ``VramMeasurement`` (serving#130), field for field.

    Never written by a runner: it is what ``scripts/measure_vram.py`` on the
    gateway records against a card. It is here so a registration an operator
    has measured by hand is one ``set_enabled`` can still rewrite — the same
    reason ``max_pixels`` is here (see :class:`Registration`).
    """

    model_config = ConfigDict(extra="forbid")

    total_mib: int
    weights_mib: int | None = None
    kv_cache_mib: int | None = None
    max_model_len: int | None = None
    gpu_memory_utilization: float | None = None
    host: str
    measured_at: str
    gpu: int | None = None
    note: str | None = None


class DecoderLmSource(BaseModel):
    """The gateway's ``DecoderLmSource`` (serving#309/#310), field for field."""

    model_config = ConfigDict(extra="forbid")

    #: On the host that runs the kraken engine.
    path: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    order: int = Field(ge=1, le=14)
    weight: float = Field(default=1.0, gt=0, le=1)


class DecoderLm(BaseModel):
    """The gateway's ``DecoderLm`` (serving#309/#310), field for field.

    Never written by a runner: set by hand on validation pages, for one kraken
    model. Here so that a registration carrying one is one ``set_enabled`` can
    still rewrite, as with :class:`VramMeasurement`.
    """

    model_config = ConfigDict(extra="forbid")

    sources: list[DecoderLmSource] = Field(min_length=1, max_length=2)
    alpha: float = Field(gt=0)
    beta: float
    beam: int = Field(ge=1, le=1024)

    @model_validator(mode="after")
    def _shares_add_up(self) -> "DecoderLm":
        total = sum(s.weight for s in self.sources)
        if abs(total - 1) > 1e-6:
            raise ValueError(f"the weights of the sources add up to {total:g}, not 1")
        return self


class Registration(BaseModel):
    """One trained model, as the gateway's ``ModelSpec`` reads it.

    The field names, types and defaults are the gateway's (``atr_serving/
    registry.py`` on serving-atr-inference main at 567c125, 21.10.2026). Unknown
    fields are **refused**, the opposite of
    :class:`~atr_training.shared_registry.BaseEntry`: the reader here ignores
    what it does not need, but a writer that emitted a field the gateway does not
    know would have it dropped without a word — and a misspelt ``enabeld: true``
    would be a model that never gets promoted.

    The price of refusing is that a field the gateway gains and this class lacks
    turns a file the gateway serves into one this repo cannot touch. It happened
    within the hour: ``max_pixels`` reached the gateway (serving 3d74ba3) twelve
    minutes before this class was written without it, and ``set_enabled`` then
    refused every registration an operator had given a pixel budget. The field
    list is therefore pinned against a copy of the gateway's
    (``tests/fixtures/registry/modelspec_fields.txt``), which
    ``scripts/refresh_gateway_fixtures.py`` writes from the gateway's main and
    ``tests/test_gateway_drift.py`` compares with it on every run that has the
    network (#151) — the copy went stale by hand twice. After a refresh,
    ``test_registration`` says what to add here.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    engine: Literal["vllm", "trocr", "kraken", "party"]
    #: One line naming the weights, for ``/models`` (serving#101): there from
    #: a Zenodo title, here from what the run knows — engine, base, corpus,
    #: counts, granularity and the held-out CER (:func:`describe_training`,
    #: #151). Every runner writes one; a file written by hand may carry its own.
    description: str | None = None
    hf_repo: str | None = None
    zenodo_id: str | None = None
    local_path: str | None = None
    enabled: bool = True
    disabled_reason: str | None = None
    base_model: str | None = None
    task: Literal["ocr", "htr"] = "ocr"
    level: Literal["page", "line"] = "page"
    languages: list[str] = Field(default_factory=list)
    scripts: list[str] = Field(default_factory=list)
    centuries: list[int] = Field(default_factory=list)
    #: The weights in MiB (:func:`weights_mib`), or absent. Never 0: until #225
    #: the default was ``0`` and no register stage set the field, so every
    #: trained registration carried a number where there was no measurement,
    #: and each reader had to guess whether it meant "small" or "unknown" (the
    #: gateway reads ``<= 0`` as missing, the MCP's headroom says "unrecorded,
    #: not zero", ``/models`` shows the 0). A 0 read from an existing file is
    #: that legacy and becomes None; the writer omits None (``exclude_none``),
    #: and the gateway's own default takes over, as it did for the 0.
    vram_mb: int | None = Field(default=None, gt=0)
    #: The measurement behind ``vram_mb`` when the gateway took one (serving#130).
    vram_measured: VramMeasurement | None = None
    max_new_tokens: int | None = None
    #: Pixels one image may carry into the model; None = the level's default on
    #: the gateway. The VLM runner writes the budget the job trained at, because
    #: serving at another scale is a silent distribution shift (serving#140).
    max_pixels: int | None = None
    #: Line level and vLLM only: read this many consecutive lines as one strip
    #: (serving ``ModelSpec.lines_per_crop``, training-atr-models#315/#317).
    lines_per_crop: int | None = Field(default=None, ge=2)
    #: Line level and vLLM only: enlarge every crop this many times before it is
    #: sent (serving ``ModelSpec.crop_scale``).
    crop_scale: float | None = Field(default=None, gt=1.0, le=4.0)
    residency: Literal["pinned", "lazy"] = "lazy"
    gpu_affinity: int | None = None
    prompt: str | None = None
    #: The venv the gateway launches this model's vLLM from, as a directory name
    #: under its ``.venvs/`` — ``vllm-next`` for a model whose vLLM the older venv
    #: cannot serve (serving#132). A trained model gets it from its base
    #: (:func:`vllm_launch_defaults`, #357).
    vllm_venv: str | None = None
    #: ``--max-num-seqs`` for that launch: how many sequences the server batches.
    #: A hybrid base needs it below vLLM's 256 (:func:`vllm_launch_defaults`).
    max_num_seqs: int | None = Field(default=None, ge=1)
    #: Further ``vllm serve`` flags only this model needs (serving: Apertus 1.5's
    #: ``--chat-template-content-format string``) — never the ones the launcher
    #: owns (:data:`LAUNCHER_OWNED_ARGS`). None rather than the gateway's ``[]``,
    #: so it is written only where a model needs it — absent reads as ``[]``
    #: there, and every kraken registration does not grow an empty list.
    vllm_args: list[str] | None = None
    #: Seconds a cold start may take before the gateway gives up; None = the
    #: gateway's box-wide default.
    startup_timeout_s: int | None = Field(default=None, gt=0)
    #: kraken only: the language model this recogniser may be decoded with
    #: (serving#309). Set by hand, never by a runner; see :class:`DecoderLm`.
    decoder_lm: DecoderLm | None = None
    #: The weights' identity (#259, serving#200): sha256 over the hashed files'
    #: lines, with ``host`` and ``measured_at``. Measured at the promotion gate
    #: on the file the gate just proved servable, and written in the same
    #: rewrite as ``enabled: true`` (:func:`set_enabled`). Absent means nobody
    #: measured — never "unversioned". The gateway recomputes it from ``files``
    #: on load and refuses one that does not follow, as :class:`WeightsDigest`
    #: does here first.
    weights_digest: WeightsDigest | None = None
    training_datasets: list[str] = Field(default_factory=list)

    @field_validator("vram_mb", mode="before")
    @classmethod
    def _zero_is_unrecorded(cls, value: Any) -> Any:
        # Every registration written before #225 carried ``vram_mb: 0`` from
        # the old default: five of the six files under trained/ when
        # :func:`size_weights` (#242) first ran on asteraix on 14.10.2026 (#225
        # had guessed thirteen). Read as "unrecorded", so a promotion by hand
        # (``set_enabled`` rewrites the file as it is) drops the 0 rather than
        # refusing a file the gateway has been serving for weeks. A 0 can still
        # arrive from an old copy or a hand-written entry; this keeps reading it.
        if value == 0:
            return None
        return value

    @model_validator(mode="after")
    def _check(self) -> "Registration":
        # The id becomes the file name. The contracts rule already keeps job
        # model ids boring; here it also keeps them out of what the gateway never
        # reads — a leading dot would be a registration that is silently ignored.
        if not MODEL_ID_RE.match(self.id):
            raise ValueError(
                f"id {self.id!r} must match {MODEL_ID_RE.pattern}: it is the file name "
                "under trained/")
        # The gateway's own rule (ModelSpec._check_source).
        if not self.hf_repo and not self.zenodo_id and not self.local_path:
            raise ValueError(f"model {self.id!r}: needs one of hf_repo, zenodo_id or local_path")
        # The gateway skips a relative local_path (shared_registry._local_path_is_usable):
        # it names a different file on every machine. Refused here, before writing,
        # rather than discovered as an ERROR line in another machine's log.
        if self.local_path is not None and not Path(self.local_path).is_absolute():
            raise ValueError(
                f"local_path {self.local_path!r} is relative. It must be an absolute path "
                "under the shared mount, valid on both machines.")
        # The gateway's own rule for the strip fields (ModelSpec._check_strips).
        for field in ("lines_per_crop", "crop_scale"):
            if getattr(self, field) is not None and self.level != "line":
                raise ValueError(f"model {self.id!r}: {field} is only meaningful at level line")
            if getattr(self, field) is not None and self.engine != "vllm":
                raise ValueError(f"model {self.id!r}: {field} is only served for engine vllm")
        # The gateway's own rules for the two vLLM launch fields
        # (ModelSpec._check_vllm_venv). Kept here so a registration this repo
        # writes cannot be one the gateway refuses to read.
        if self.engine != "vllm":
            for field in ("vllm_venv", "max_num_seqs", "startup_timeout_s"):
                if getattr(self, field) is not None:
                    raise ValueError(
                        f"model {self.id!r}: {field} is only meaningful for engine vllm")
            if self.vllm_args:
                raise ValueError(
                    f"model {self.id!r}: vllm_args is only meaningful for engine vllm")
        # The gateway's own rule (ModelSpec._check_decoder_lm).
        if self.decoder_lm is not None and self.engine != "kraken":
            raise ValueError(f"model {self.id!r}: decoder_lm is only served for engine kraken")
        owned = {a.split("=", 1)[0] for a in self.vllm_args or ()} & LAUNCHER_OWNED_ARGS
        if owned:
            raise ValueError(
                f"model {self.id!r}: vllm_args may not set {sorted(owned)}; "
                "the launcher sets those itself")
        if self.vllm_venv is not None and (
                not VENV_NAME_RE.fullmatch(self.vllm_venv) or self.vllm_venv in {".", ".."}):
            raise ValueError(
                f"model {self.id!r}: vllm_venv {self.vllm_venv!r} must be a directory "
                "name under .venvs/ (letters, digits, '.', '_', '-')")
        return self


# ── what a base needs at launch (#357) ──────────────────────────────────────
#
# A Qwen3.5 base is hybrid: vLLM keeps one Mamba-style state block per running
# sequence and allocates them up front. At vLLM's default of 256 sequences the
# engine refuses to start on the share of the card idhefix gives it — "max_num_seqs
# (256) exceeds available Mamba cache blocks (130)", on 21.09. and again on
# 02.11.2026 for qwen3.5-4b-german-kurrent-xvi-xix-blb-page-v1, whose hand
# registration named the venv and forgot this. The gateway's curated Qwen3.5
# entries carry the same two values (serving config/models.yaml); a trained
# model gets them from its base instead of from whoever writes the file.

#: The serving venv whose vLLM can load a ``qwen3_5`` base (serving#132), and a
#: Gemma 4 one (#83).
HYBRID_VLLM_VENV = "vllm-next"
#: The ceiling the curated Qwen3.5 entries use. The gateway sends a handful of
#: requests at a time, so a lower one costs nothing there.
HYBRID_MAX_NUM_SEQS = 64
#: The serving venv with swiss-ai's vLLM fork, the only one that loads an
#: Apertus 1.5 base (serving-atr-inference#234).
APERTUS_VLLM_VENV = "vllm-apertus"
#: What every Apertus entry in the gateway's config/models.yaml launches with,
#: and each flag was a failure on idhefix first: the fork's content format; a
#: context above the box's 8192 for a ~7 750-token page (#234); the checkpoint
#: read in one pass from the share (#237); a whole prompt in one prefill chunk
#: (#238); and a KV cache of 3 GiB so the fp32 vision encoder has its peak
#: (#239). Copied, not imported: this repo cannot read the gateway's file, and
#: tests/test_registration.py pins the copy.
APERTUS_VLLM_ARGS = ["--chat-template-content-format", "string", "--max-model-len", "16384",
                     "--safetensors-load-strategy", "prefetch",
                     "--max-num-batched-tokens", "16384",
                     "--kv-cache-memory-bytes", "3221225472"]
#: A cold start reads ~17 GB from the research share, then compiles: ~6 min
#: cached, ~10 min the first time (serving#237).
APERTUS_STARTUP_TIMEOUT_S = 900
#: Mamba blocks idhefix had for a 4B Qwen3.5 on 02.11.2026. It moves with the
#: card's share and the model's size, so above it is a warning, not a refusal.
HYBRID_MAMBA_BLOCKS_SEEN = 130
#: The ``vllm serve`` flag that sets a Gemma 4 model's soft-token step. A Gemma
#: processor resizes every image, small ones **up**, to fill the step it is
#: given, so the step is part of what the model learnt: a line LoRA trained at
#: 140 and served at vLLM's 1120 read even lines at CER 0.90/1.04 (#86,
#: 05.11.2026). The runner writes the trained step (:func:`soft_token_args`).
MM_PROCESSOR_KWARGS = "--mm-processor-kwargs"


def soft_token_args(step: int) -> list[str]:
    """The ``vllm_args`` that serve a Gemma 4 model at soft-token ``step``."""
    return [MM_PROCESSOR_KWARGS, json.dumps({"max_soft_tokens": int(step)})]


def served_soft_tokens(vllm_args: list[str] | None) -> int | None:
    """The ``max_soft_tokens`` that ``vllm_args`` serve at, or None if they set none.

    Reads both spellings vLLM accepts, ``--mm-processor-kwargs '{...}'`` and
    ``--mm-processor-kwargs={...}``. A value that is not a JSON object with an
    integer ``max_soft_tokens`` counts as none.
    """
    args = list(vllm_args or ())
    for i, arg in enumerate(args):
        if arg == MM_PROCESSOR_KWARGS:
            value = args[i + 1] if i + 1 < len(args) else ""
        elif arg.startswith(MM_PROCESSOR_KWARGS + "="):
            value = arg.split("=", 1)[1]
        else:
            continue
        try:
            kwargs = json.loads(value)
        except ValueError:
            continue
        step = kwargs.get("max_soft_tokens") if isinstance(kwargs, dict) else None
        if isinstance(step, int) and not isinstance(step, bool):
            return step
    return None


def vllm_launch_defaults(engine: str | None, base_model: str | None) -> dict[str, Any]:
    """The launch fields a model on ``base_model`` needs and vLLM does not default.

    Empty for every engine but vLLM and every base transformers 4 can load
    (:func:`~atr_training.backends.needs_transformers_5`, the same test that
    picks the training venv). A hybrid ``qwen3_5`` base also needs a lower
    ``max_num_seqs``; Gemma 4 only the venv. Meant for ``setdefault``: a value a
    runner or an operator set on purpose stays.
    """
    if engine != "vllm":
        return {}
    if needs_apertus_fork(base_model):
        return {"vllm_venv": APERTUS_VLLM_VENV, "vllm_args": list(APERTUS_VLLM_ARGS),
                "startup_timeout_s": APERTUS_STARTUP_TIMEOUT_S}
    if not needs_transformers_5(base_model):
        return {}
    if not is_hybrid_base(base_model):
        return {"vllm_venv": HYBRID_VLLM_VENV}
    return {"vllm_venv": HYBRID_VLLM_VENV, "max_num_seqs": HYBRID_MAX_NUM_SEQS}


def launch_problems(spec: Registration) -> list[str]:
    """Why the gateway could not start ``spec`` on its base — empty if it can.

    Checked when a registration is **written**, not when one is read: a file
    that is already there stays readable (and can be disabled), but a new one
    that would only fail on the card is refused before it exists.
    """
    needed = vllm_launch_defaults(spec.engine, spec.base_model)
    problems = []
    if needs_apertus_fork(spec.base_model) and spec.engine == "vllm" \
            and spec.vllm_venv != APERTUS_VLLM_VENV:
        problems.append(
            f"{spec.base_model} is an Apertus 1.5 base, which only swiss-ai's vLLM fork "
            f"loads; set vllm_venv: {APERTUS_VLLM_VENV}")
        return problems
    if "vllm_venv" in needed and spec.vllm_venv is None:
        problems.append(
            f"{spec.base_model} needs transformers 5, which the gateway's default vLLM "
            f"does not have; set vllm_venv: {HYBRID_VLLM_VENV}")
    if "max_num_seqs" in needed and spec.max_num_seqs is None:
        problems.append(
            f"{spec.base_model} is a hybrid (qwen3_5) base; at vLLM's default of 256 "
            "sequences it does not start (\"max_num_seqs (256) exceeds available Mamba "
            f"cache blocks\"). Set max_num_seqs: {HYBRID_MAX_NUM_SEQS}")
    if spec.engine == "vllm" and is_gemma4_base(spec.base_model) \
            and served_soft_tokens(spec.vllm_args) is None:
        # Not a launch failure: vLLM starts and serves at its default of 1120,
        # and a model trained at another step reads nothing (#86). There is no
        # default to fill in — the step is the training's, not the base's.
        problems.append(
            f"{spec.base_model} is a Gemma 4 base, which must be served at the "
            "max_soft_tokens step it was trained on (processor_config.json beside "
            "the adapter); set vllm_args: ['--mm-processor-kwargs', "
            "'{\"max_soft_tokens\": <step>}']")
    return problems


# ── paths ───────────────────────────────────────────────────────────────────
def trained_dir(root: str | Path) -> Path:
    return Path(root) / TRAINED_DIRNAME


def registration_path(root: str | Path, model_id: str) -> Path:
    return trained_dir(root) / f"{model_id}{SUFFIX}"


def is_registration_name(name: str) -> bool:
    """The gateway's rule for which names in ``trained/`` it reads at all."""
    return name.endswith(SUFFIX) and not name.startswith(".")


def _tmp_path(target: Path) -> Path:
    # A dot in front AND .tmp at the end: either alone keeps the gateway off it.
    # Host, pid and a random part: the directory is shared by two machines, and a
    # fixed name would let two writers (a register and a promotion, or two
    # trainers) interleave their bytes in one tmp file and rename the mixture.
    unique = f"{socket.gethostname()}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    return target.with_name(f".{target.name}.{unique}.tmp")


# ── validating ──────────────────────────────────────────────────────────────
def _validate(spec: dict[str, Any], where: Path) -> Registration:
    try:
        return Registration.model_validate(spec)
    except ValidationError as exc:
        raise RegistrationError(where, f"not a valid registration: {exc}") from None


def _document(spec: Registration) -> str:
    header = (
        "# One trained model (training-atr-models#14), read by the gateway from the\n"
        "# shared registry (serving-atr-inference#138). The file name is the id.\n"
        f"# Written by the trainer on {socket.gethostname()} at "
        f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}.\n"
    )
    body = yaml.safe_dump(spec.model_dump(mode="json", exclude_none=True),
                          sort_keys=False, allow_unicode=True)
    return header + body


# ── writing ─────────────────────────────────────────────────────────────────
def _replace_atomically(target: Path, text: str) -> None:
    """Write ``text`` to ``target`` via a sibling tmp file. Raises RegistrationError."""
    directory = target.parent
    try:
        # trained/ and nothing above it. An unmounted share leaves an empty
        # mountpoint, and mkdir(parents=True) would quietly build the tree on the
        # local disk and register into it — where the gateway never looks. The
        # gateway's publish_curated makes the same choice for the registry itself.
        directory.mkdir(exist_ok=True)
    except FileNotFoundError:
        raise RegistrationError(
            target, f"{directory.parent} does not exist. Is the share mounted, and is "
                    "ATR_TRAIN_REGISTRY_ROOT the gateway's ATR_REGISTRY_ROOT?") from None
    except OSError as exc:
        raise RegistrationError(
            target, f"cannot create {directory} ({type(exc).__name__}: {exc})") from exc

    tmp = _tmp_path(target)
    try:
        # write_text, not copy2 or chmod: the bytes are all that matter, and on
        # this mount anything that touches mode or times is EPERM for a non-owner.
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, target)
    except OSError as exc:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise RegistrationError(
            target, f"could not be written ({type(exc).__name__}: {exc})") from exc


@dataclass(frozen=True)
class CorpusCount:
    """One dataset of a run, as far as the run counted it.

    ``projects`` is the number asked for, or None for ``all_projects``; the
    counts are what the prepare stage actually wrote (``Progress.dataset_counts``)
    and None when it never reported — "0 pages" is a different claim.
    """

    hf_repo: str
    projects: int | None = None
    pages: int | None = None
    lines: int | None = None


def _n(value: int) -> str:
    """Thousands separated by a thin space, as the model cards print them."""
    return f"{value:,}".replace(",", "\u202f")


def _corpus(count: CorpusCount) -> str:
    parts: list[str] = []
    if count.projects is None:
        parts.append("all projects")
    else:
        parts.append(f"{count.projects} project{'s' if count.projects != 1 else ''}")
    if count.pages is not None:
        parts.append(f"{_n(count.pages)} page{'s' if count.pages != 1 else ''}")
    if count.lines is not None:
        parts.append(f"{_n(count.lines)} line{'s' if count.lines != 1 else ''}")
    return f"{count.hf_repo} ({', '.join(parts)})"


#: Above this many corpora the line names them briefly and sums the counts:
#: four corpora with their counts were 450 characters on asteraix (23.10.2026),
#: and /models shows one line, not a model card.
COMPACT_FROM = 3
_COMMON_PREFIX = "dh-unibe/image-text_"


def _corpora_compact(corpora: list[CorpusCount]) -> str:
    """``N corpora (a, b, c; P pages, L lines)`` — names without the shared
    ``dh-unibe/image-text_`` prefix when every corpus carries it, counts summed
    where every corpus was counted and said to be partial otherwise."""
    shared = all(c.hf_repo.startswith(_COMMON_PREFIX) for c in corpora)
    names = [c.hf_repo[len(_COMMON_PREFIX):] if shared else c.hf_repo for c in corpora]
    head = f"{len(corpora)} dh-unibe corpora" if shared else f"{len(corpora)} corpora"
    parts: list[str] = []
    pages = [c.pages for c in corpora]
    lines = [c.lines for c in corpora]
    if all(p is not None for p in pages):
        parts.append(f"{_n(sum(pages))} pages")
    if all(ln is not None for ln in lines):
        parts.append(f"{_n(sum(lines))} lines")
    if any(p is None for p in pages) or any(ln is None for ln in lines):
        parts.append("counts partly unrecorded")
    return f"{head} ({', '.join(names)}; {', '.join(parts)})"


def describe_training(*, engine: str, base_model: str | None, corpora: list[CorpusCount],
                      granularity: str | None, cer: float | None) -> str:
    """One line saying what a trained model is, for ``/models`` (#151).

    The gateway shows a description for every curated model — the Zenodo title,
    verbatim, since serving#101, because an id was once the only thing a reader
    had and ``kraken-late_medieval_german`` loaded "Bifrost: Old Norse". A
    model trained here had none at all. The trainer is the one place an honest
    one can be written: it knows the engine, the base, the corpus and how much
    of it arrived, the granularity, and the CER it measured on held-out pages.

    Short, because it is one line in a list, not the model card. ``cer`` is a
    fraction (``Metrics.cer``) and prints as a percentage; None prints as "not
    measured", never as a number.
    """
    if not corpora:
        raise ValueError("a training description names at least one corpus")
    what = {"vllm": f"LoRA on {base_model}" if base_model else "LoRA fine-tune",
            "trocr": f"TrOCR fine-tune of {base_model}" if base_model else "TrOCR fine-tune",
            "kraken": f"kraken fine-tune of {base_model}" if base_model
            else "kraken model trained from scratch",
            }.get(engine, f"{engine} fine-tune of {base_model}" if base_model else f"{engine} model")
    on = (_corpora_compact(corpora) if len(corpora) >= COMPACT_FROM
          else " + ".join(_corpus(c) for c in corpora))
    level = f", {granularity} level" if granularity else ""
    score = "CER not measured" if cer is None else f"held-out CER {cer * 100:.1f}\u202f%"
    return f"{what}, trained on {on}{level}; {score}"


def write_registration(root: str | Path, spec: dict[str, Any]) -> Path:
    """Register one model: ``<root>/trained/<id>.yaml``, atomically.

    ``spec`` is validated before anything is touched — a refused registration
    creates neither the file nor ``trained/``. That includes a vLLM model the
    gateway could not start on its base (:func:`launch_problems`, #357). Writing the same id again
    replaces that file and no other. Returns the path written.
    """
    where = trained_dir(root)
    registration = _validate(spec, where)
    problems = launch_problems(registration)
    if problems:
        raise RegistrationError(where, "the gateway could not start this model: "
                                + "; ".join(problems) + " (#357)")
    if (registration.max_num_seqs or 0) > HYBRID_MAMBA_BLOCKS_SEEN \
            and is_hybrid_base(registration.base_model):
        logger.warning("registering {} with max_num_seqs {}: idhefix had {} Mamba cache "
                       "blocks for a 4B Qwen3.5, and above that vLLM does not start",
                       registration.id, registration.max_num_seqs, HYBRID_MAMBA_BLOCKS_SEEN)
    target = registration_path(root, registration.id)
    if registration.local_path is not None and not os.path.exists(registration.local_path):
        # Not refused: the gateway serves it regardless and says so, because on
        # CIFS the weights and the registration can become visible in either
        # order. Here it is the one cheap moment to notice a wrong path.
        logger.warning("registering {} with local_path {}, which does not exist on {}",
                       registration.id, registration.local_path, socket.gethostname())
    _replace_atomically(target, _document(registration))
    logger.info("registered {} in {} (enabled: {})", registration.id, target,
                registration.enabled)
    return target


def read_registration(root: str | Path, model_id: str) -> Registration | None:
    """The registration for ``model_id``, or None if there is none.

    Raises :class:`RegistrationError` for a file that exists but cannot be used
    — the same checks the gateway makes, so what reads here is what it serves.
    """
    path = registration_path(root, model_id)
    raw = _load(path)
    if raw is None:
        return None
    return _validate(raw, path)


def _load(path: Path) -> dict[str, Any] | None:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise RegistrationError(path, f"cannot be read ({type(exc).__name__}: {exc})") from exc
    if not isinstance(raw, dict):
        raise RegistrationError(
            path, f"expected ONE model as a mapping, got {type(raw).__name__}")
    if raw.get("id") != path.name.removesuffix(SUFFIX):
        raise RegistrationError(
            path, f"declares id {raw.get('id')!r}; the gateway skips a file not named "
                  "after its id")
    return raw


def set_enabled(root: str | Path, model_id: str, enabled: bool = True, *,
                weights_digest: WeightsDigest | None = None) -> bool:
    """Rewrite ``enabled`` in one registration. False if ``model_id`` has none.

    What the promotion gate is allowed to write, and nothing else: it proves a
    model can be served, so it may advertise that model — and, since #259, say
    which bytes it served, the *weights_digest* it measured on the way. One
    rewrite carries both, so the file never says "enabled" with the digest of
    an earlier promotion beside it. Only this one file is rewritten — every
    other registration is left byte for byte, and so is every other field of
    this one (read as it is, not rebuilt from defaults). A digest already in
    the file is kept when none is passed: disabling a model does not forget
    what its weights were.
    """
    path = registration_path(root, model_id)
    raw = _load(path)
    if raw is None:
        return False
    raw["enabled"] = enabled
    if weights_digest is not None:
        raw["weights_digest"] = weights_digest.model_dump(mode="json", exclude_none=True)
    _replace_atomically(path, _document(_validate(raw, path)))
    logger.info("{}: enabled is now {}{}", path, enabled,
                f", weights {weights_digest.short()}" if weights_digest else "")
    return True


# ── sizing what was registered before #225 ─────────────────────────────────
#
# Every registration the trainer wrote before #236 carries ``vram_mb: 0`` from
# the old default. Both readers understand the 0 as "unrecorded" by now, but the
# files are unchanged, and for a kraken or trocr model among them there is a
# number that could stand there since #236: :func:`weights_mib` of its
# ``local_path``, the rule every new registration is written with. Until #242 an
# old model got its number only when somebody rewrote the file for another
# reason, and even then only the 0 went away.

@dataclass(frozen=True)
class Sizing:
    """What :func:`size_weights` did, or would do, to one registration."""

    model_id: str
    engine: str
    #: ``vram_mb`` as the file carries it (None = absent) and as it ends up.
    before: int | None
    after: int | None
    #: ``sized`` (a number written), ``dropped`` (the 0 removed, no number),
    #: ``kept`` (a positive or measured value, untouched), ``unchanged`` (nothing
    #: to size and nothing to drop), ``skipped`` (a file this module cannot
    #: read or write; the reason says why).
    action: str
    reason: str
    #: False on a dry run, and for every action that writes nothing.
    written: bool = False

    def line(self) -> str:
        before = "-" if self.before is None else str(self.before)
        after = "-" if self.after is None else str(self.after)
        mark = "" if self.written or self.action not in {"sized", "dropped"} else " (dry run)"
        return (f"{self.model_id:40s} {self.engine:7s} {before:>6} -> {after:<6} "
                f"{self.action:9s} {self.reason}{mark}")


def size_weights(root: str | Path, *, write: bool = False) -> list[Sizing]:
    """One pass over ``trained/``: replace ``vram_mb: 0`` with the weights' size.

    Per file, with ``vram_mb`` read as the file carries it:

    * a positive value, or a ``vram_measured`` block beside it, is **kept** — a
      number somebody measured on a card beats one weighed on disk, and the
      gateway's ``scripts/measure_vram.py`` owns the measured ones;
    * otherwise (0, or absent) a kraken, trocr or party model whose
      ``local_path`` has weight files here is **sized** to :func:`weights_mib`;
    * otherwise a 0 is **dropped**: for a vLLM adapter because the merge on
      idhefix writes the merged size (serving-atr-inference#216), for the rest
      because "could not size" is not "needs nothing" (#225);
    * a file absent of ``vram_mb`` with nothing to size is **unchanged**.

    Only the one field changes, through the same read, validation and atomic
    write as :func:`set_enabled`; a file this module cannot read or write is
    **skipped** and the reason says why. With ``write`` False nothing is
    touched and each entry says what would happen. Sorted by file name, so two
    runs read the same.
    """
    directory = trained_dir(root)
    try:
        names = sorted(n for n in os.listdir(directory) if is_registration_name(n))
    except FileNotFoundError:
        return []
    results = []
    for name in names:
        path = directory / name
        try:
            raw = _load(path)
        except RegistrationError as exc:
            results.append(Sizing(name.removesuffix(SUFFIX), "?", None, None, "skipped",
                                  exc.reason))
            continue
        if raw is None:  # withdrawn between the listing and the read
            continue
        results.append(_size_one(path, raw, write=write))
    return results


def _size_one(path: Path, raw: dict[str, Any], *, write: bool) -> Sizing:
    model_id = str(raw.get("id"))
    engine = str(raw.get("engine"))
    before = raw.get("vram_mb")
    present = "vram_mb" in raw
    if isinstance(before, int) and before > 0:
        return Sizing(model_id, engine, before, before, "kept", "declared or measured")
    if "vram_measured" in raw:
        return Sizing(model_id, engine, before, before, "kept",
                      "measured (vram_measured); scripts/measure_vram.py owns it")
    before = before if isinstance(before, int) else None

    local_path = raw.get("local_path")
    size = None
    if engine != "vllm" and isinstance(local_path, str):
        size = weights_mib(local_path)

    if size is not None:
        action, after = "sized", size
        reason = f"weights at {local_path}"
    elif engine == "vllm":
        if not present:
            return Sizing(model_id, engine, None, None, "unchanged",
                          "a merge on idhefix writes the merged size (serving#216)")
        action, after = "dropped", None
        reason = "an adapter is not what is served; the merge writes the merged size (serving#216)"
    else:
        where = local_path if isinstance(local_path, str) else "no local_path"
        reason = f"no weight files to size at {where} on {socket.gethostname()}"
        if not present:
            return Sizing(model_id, engine, None, None, "unchanged", reason)
        action, after = "dropped", None

    if not write:
        return Sizing(model_id, engine, before, after, action, reason)
    if after is None:
        raw.pop("vram_mb", None)
    else:
        raw["vram_mb"] = after
    try:
        _replace_atomically(path, _document(_validate(raw, path)))
    except RegistrationError as exc:
        return Sizing(model_id, engine, before, before, "skipped", exc.reason)
    logger.info("{}: vram_mb {} -> {} ({})", path, before, after, reason)
    return Sizing(model_id, engine, before, after, action, reason, written=True)


# ── descriptions for the registrations written before #151 ─────────────────
@dataclass(frozen=True)
class Describing:
    """What one pass over a registration did, or would do, to ``description``."""

    model_id: str
    engine: str
    before: str | None
    after: str | None
    #: ``kept`` (has one), ``described`` (from metadata.json), ``unchanged`` (no
    #: metadata to describe from), ``skipped`` (unreadable or unwritable).
    action: str
    reason: str
    written: bool = False

    def line(self) -> str:
        mark = "" if self.written or self.action != "described" else " (dry run)"
        after = "-" if self.after is None else self.after
        return f"{self.model_id:40s} {self.engine:7s} {self.action:10s} {after}{mark}\n" \
               f"{'':40s} {'':7s} {'':10s} {self.reason}"


def _metadata_beside(local_path: str | None) -> Path | None:
    """``metadata.json`` as the runners write it: in the weights' directory."""
    if not local_path:
        return None
    path = Path(local_path)
    directory = path if path.is_dir() else path.parent
    candidate = directory / "metadata.json"
    return candidate if candidate.is_file() else None


def description_from_metadata(metadata: dict[str, Any]) -> str:
    """The line :func:`describe_training` writes, from a run's ``metadata.json``.

    The runners record ``engine``, ``base_model``, ``request`` (with its
    ``datasets``, or the older single ``dataset``), ``progress`` (with
    ``dataset_counts``) and ``metrics`` there — the same facts
    ``runner_base._describe`` reads off the live job (#151).
    """
    request = metadata.get("request") or {}
    datasets = request.get("datasets") or ([request["dataset"]] if request.get("dataset") else [])
    if not datasets:
        raise ValueError("metadata.json names no dataset")
    counts = {c.get("hf_repo"): c for c in (metadata.get("progress") or {}).get("dataset_counts") or []}
    corpora = []
    for dataset in datasets:
        count = counts.get(dataset.get("hf_repo"))
        corpora.append(CorpusCount(
            hf_repo=str(dataset.get("hf_repo")),
            projects=None if dataset.get("all_projects") else len(dataset.get("train_projects") or []),
            pages=None if count is None else count.get("pages_written"),
            lines=None if count is None else count.get("lines"),
        ))
    params = request.get("params") or {}
    granularity = params.get("granularity") or datasets[0].get("granularity")
    cer = (metadata.get("metrics") or {}).get("cer")
    return describe_training(
        engine=str(metadata.get("engine") or request.get("engine") or "?"),
        base_model=metadata.get("base_model") or request.get("base_model"),
        corpora=corpora, granularity=granularity, cer=cer)


def describe_registrations(root: str | Path, *, write: bool = False) -> list[Describing]:
    """One pass over ``trained/``: give every registration without a
    ``description`` the line its ``metadata.json`` supports (#151).

    A description already there is **kept**, whoever wrote it. A registration
    whose weights carry no ``metadata.json`` on this host (the share not
    mounted, weights moved) is **unchanged** and says so — "could not describe"
    is not "nothing to say". The one field changes through the same read,
    validation and atomic write as :func:`set_enabled`; with ``write`` False
    nothing is touched.
    """
    directory = trained_dir(root)
    try:
        names = sorted(n for n in os.listdir(directory) if is_registration_name(n))
    except FileNotFoundError:
        return []
    results = []
    for name in names:
        path = directory / name
        try:
            raw = _load(path)
        except RegistrationError as exc:
            results.append(Describing(name.removesuffix(SUFFIX), "?", None, None, "skipped",
                                      exc.reason))
            continue
        if raw is None:
            continue
        model_id, engine = str(raw.get("id")), str(raw.get("engine"))
        before = raw.get("description")
        if before:
            results.append(Describing(model_id, engine, before, before, "kept", "has one"))
            continue
        metadata_path = _metadata_beside(raw.get("local_path"))
        if metadata_path is None:
            results.append(Describing(model_id, engine, None, None, "unchanged",
                                      f"no metadata.json beside {raw.get('local_path')} on "
                                      f"{socket.gethostname()} — nothing to describe from"))
            continue
        try:
            after = description_from_metadata(json.loads(metadata_path.read_text(encoding="utf-8")))
        except (OSError, ValueError) as exc:
            results.append(Describing(model_id, engine, None, None, "skipped",
                                      f"{metadata_path}: {exc}"))
            continue
        reason = f"from {metadata_path}"
        if not write:
            results.append(Describing(model_id, engine, None, after, "described", reason))
            continue
        raw["description"] = after
        try:
            _replace_atomically(path, _document(_validate(raw, path)))
        except RegistrationError as exc:
            results.append(Describing(model_id, engine, None, None, "skipped", exc.reason))
            continue
        logger.info("{}: description written ({})", path, reason)
        results.append(Describing(model_id, engine, None, after, "described", reason, written=True))
    return results


# ── by hand ─────────────────────────────────────────────────────────────────
def manual_registration(root: str | Path, spec: dict[str, Any]) -> str:
    """A shell command that registers ``spec`` — for the message of a failed register.

    Spelled with this interpreter and this ``src/``, so it can be pasted as it
    stands: the runner's venv has no ``atr_training`` installed, and the unit
    puts ``src/`` on ``PYTHONPATH`` (deploy/systemd/atr-train.service), which an
    operator's shell does not.
    """
    # Plain values only: this runs on the way to failing a job, and a YAML error
    # here would replace the message that says where the weights are.
    plain = {k: v if isinstance(v, (str, int, float, bool, list, type(None))) else str(v)
             for k, v in spec.items()}
    body = yaml.safe_dump(plain, sort_keys=False, allow_unicode=True)
    src = Path(__file__).resolve().parents[1]
    return (f"PYTHONPATH={shlex.quote(str(src))} {shlex.quote(sys.executable)} "
            f"-m atr_training.registration --root {shlex.quote(str(root))} <<'EOF'\n"
            f"{body}EOF")


def main(argv: list[str] | None = None) -> int:
    """Register one model by hand: the spec as YAML on stdin.

    The same validation and the same atomic write as the trainer — a copy made
    with an editor is a half-written file for as long as the editor takes.
    """
    parser = argparse.ArgumentParser(
        description="Write <root>/trained/<id>.yaml from one model spec (YAML) on stdin, "
                    "or, with --size-weights, replace every vram_mb: 0 under trained/ "
                    "with the size of the weights (#242).")
    parser.add_argument("--root", required=True, type=Path,
                        help="the registry root (ATR_TRAIN_REGISTRY_ROOT)")
    parser.add_argument("--size-weights", action="store_true",
                        help="list every registration with what sizing would do to its "
                             "vram_mb; nothing is written without --write")
    parser.add_argument("--describe", action="store_true",
                        help="list every registration without a description with the line "
                             "its metadata.json supports (#151); nothing is written without "
                             "--write")
    parser.add_argument("--write", action="store_true",
                        help="with --size-weights or --describe: rewrite the registrations "
                             "that change")
    args = parser.parse_args(argv)
    if args.write and not (args.size_weights or args.describe):
        parser.error("--write goes with --size-weights or --describe")
    if args.describe:
        results = describe_registrations(args.root, write=args.write)
        if not results:
            print(f"nothing registered under {trained_dir(args.root)}")
            return 0
        for result in results:
            print(result.line())
        changed = sum(1 for r in results if r.action == "described")
        skipped = sum(1 for r in results if r.action == "skipped")
        if args.write:
            print(f"{changed} described, {skipped} skipped, {len(results)} read")
        else:
            print(f"{changed} would be described, {skipped} skipped, {len(results)} read "
                  "— nothing written; re-run with --write")
        return 1 if skipped else 0
    if args.size_weights:
        results = size_weights(args.root, write=args.write)
        if not results:
            print(f"nothing registered under {trained_dir(args.root)}")
            return 0
        for result in results:
            print(result.line())
        changed = sum(1 for r in results if r.action in {"sized", "dropped"})
        skipped = sum(1 for r in results if r.action == "skipped")
        if args.write:
            print(f"{changed} rewritten, {skipped} skipped, {len(results)} read")
        else:
            print(f"{changed} would change, {skipped} skipped, {len(results)} read "
                  "— nothing written; re-run with --write")
        return 1 if skipped else 0
    try:
        spec = yaml.safe_load(sys.stdin.read())
    except yaml.YAMLError as exc:
        print(f"not YAML: {exc}", file=sys.stderr)
        return 2
    if not isinstance(spec, dict):
        print("expected ONE model as a YAML mapping on stdin", file=sys.stderr)
        return 2
    try:
        print(write_registration(args.root, spec))
    except RegistrationError as exc:
        print(f"not registered: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
