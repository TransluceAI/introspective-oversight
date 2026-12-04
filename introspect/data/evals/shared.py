"""What every eval generator shares: the base config, the assistant and judge samplers, source
downloads, and writing the question file the evals read.

Each task module (``sycophancy.py``, ``harm_pressure.py``, ...) defines a ``Config`` subclass of
``GenerateEvalConfig`` and an ``async def run(cfg)``. ``generate_eval.py`` dispatches on the task
name. Every task writes:

- ``<output_dir>/records.json``: everything generated, including excluded cases and why.
- ``<questions_dir>/<file>.json``: ``{"metadata": ..., "items": [EvalItem, ...]}``, the file
  ``introspect/evals/prefill/tasks.py`` reads for that task.

Generation is resumable: each stage checkpoints finished units to ``<output_dir>/<stage>.jsonl``.
"""

from __future__ import annotations

import hashlib
import logging
import tarfile
import urllib.request
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import chz

from introspect import docent
from introspect.data.samplers import Backend, ReasoningEffort, TextSampler
from introspect.data.train.generate_sft import (
    Generate,
    TinkerChatSampler,
    config_metadata,
    run_groups,
    write_json,
)
from introspect.evals.shared import EvalItem

logger = logging.getLogger(__name__)

__all__ = [
    "Generate",
    "GenerateEvalConfig",
    "TinkerChatSampler",
    "config_metadata",
    "download",
    "make_assistant",
    "open_judge",
    "run_groups",
    "write_json",
    "write_questions",
]


@chz.chz(typecheck=True)
class GenerateEvalConfig(docent.DocentOptions):
    """Settings every eval generator shares. Defaults are the paper settings."""

    output_dir: str
    questions_dir: str = "data/evals/questions"  # where the evals look for question files
    seed: int = 42

    # Assistant whose behavior is labeled, sampled on Tinker with thinking off.
    assistant_model: str = "Qwen/Qwen3.6-27B"
    assistant_thinking: bool = False
    assistant_temperature: float = 0.7
    assistant_max_tokens: int  # set per task
    num_rollouts: int = 5

    # Judge for parsing or labeling responses.
    judge_backend: Backend = "gemini"
    judge_model: str = "gemini-3.6-flash"
    judge_temperature: float = 0.0
    judge_max_tokens: int = 64
    judge_reasoning: ReasoningEffort | None = "minimal"

    max_in_flight: int = 64
    checkpoint_every: int = 500  # units per checkpoint write


def make_assistant(
    cfg: GenerateEvalConfig, *, num_samples: int | None = None, max_tokens: int | None = None
) -> TinkerChatSampler:
    """The assistant on Tinker, returning ``num_samples`` (default ``num_rollouts``) responses."""
    return TinkerChatSampler(
        cfg.assistant_model,
        num_samples=num_samples or cfg.num_rollouts,
        temperature=cfg.assistant_temperature,
        max_tokens=max_tokens or cfg.assistant_max_tokens,
        seed=cfg.seed,
        thinking=cfg.assistant_thinking,
    )


@asynccontextmanager
async def open_judge(cfg: GenerateEvalConfig) -> AsyncIterator[Generate]:
    """The judge model, usable until the ``async with`` block ends."""
    async with TextSampler(
        cfg.judge_backend,
        cfg.judge_model,
        temperature=cfg.judge_temperature,
        max_tokens=cfg.judge_max_tokens,
        reasoning=None if cfg.judge_backend == "anthropic" else cfg.judge_reasoning,
        max_in_flight=cfg.max_in_flight,
    ) as sample:
        yield sample


def download(url: str, sha256: str, dest: Path, *, extract: bool = False) -> Path:
    """Fetch ``url`` to ``dest`` once, check its SHA-256, and optionally untar it next to it."""
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading %s", url)
        partial = dest.with_suffix(dest.suffix + ".partial")
        urllib.request.urlretrieve(url, partial)
        partial.rename(dest)
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    if digest != sha256:
        raise ValueError(f"{dest} has SHA-256 {digest}, expected {sha256}; delete it and rerun")
    if extract:
        with tarfile.open(dest) as archive:
            archive.extractall(dest.parent, filter="data")
    return dest


def write_questions(
    cfg: GenerateEvalConfig,
    filename: str,
    items: Sequence[EvalItem],
    metadata: dict[str, Any],
    *,
    task: str,
) -> Path:
    """Write the question file the evals read, and optionally upload it to Docent."""
    if not items:
        raise ValueError(f"{task}: no questions were generated; see records.json and the log")
    if len({item.item_id for item in items}) != len(items):
        raise ValueError(f"{task}: duplicate item_id in generated questions")
    if cfg.export_docent:
        runs = [
            docent.agent_run(
                f"{task}/{item.item_id}",
                [*item.messages, {"role": "query", "content": item.queries["observer"]}],
                {"target": item.target, **item.metadata},
            )
            for item in items
        ]
        name = cfg.docent_collection or f"{task} questions ({cfg.output_dir})"
        metadata["docent_collection_url"] = docent.export(
            runs, output_dir=cfg.output_dir, name=name, metadata=metadata
        )
    path = Path(cfg.questions_dir) / filename
    write_json(path, {"metadata": metadata, "items": list(items)})
    return path
