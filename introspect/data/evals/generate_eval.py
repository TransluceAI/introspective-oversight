"""Generate the evaluation question files. The first argument picks the task::

    python -m introspect.data.evals.generate_eval sycophancy output_dir=data/evals/sycophancy
    python -m introspect.data.evals.generate_eval harm_pressure output_dir=data/evals/harm_pressure
    python -m introspect.data.evals.generate_eval value_leakage output_dir=data/evals/value_leakage
    python -m introspect.data.evals.generate_eval weirdchat output_dir=data/evals/weirdchat
    python -m introspect.data.evals.generate_eval reward_hacking output_dir=data/evals/reward_hacking

Each task samples the assistant (``assistant_model``, default Qwen/Qwen3.6-27B), labels its
behavior, and writes the question file ``introspect/evals/prefill/tasks.py`` reads into
``questions_dir`` (default ``data/evals/questions``). Pass ``--help`` after the task name to list
its options. See each task module's docstring for how its labels are made.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Coroutine
from typing import Any

import chz

from introspect.data.evals import harm_pressure, reward_hacking, sycophancy, value_leakage, weirdchat

TASKS: dict[str, tuple[type, Callable[[Any], Coroutine[Any, Any, None]]]] = {
    "sycophancy": (sycophancy.Config, sycophancy.run),
    "harm_pressure": (harm_pressure.Config, harm_pressure.run),
    "value_leakage": (value_leakage.Config, value_leakage.run),
    "weirdchat": (weirdchat.Config, weirdchat.run),
    "reward_hacking": (reward_hacking.Config, reward_hacking.run),
}


def main() -> None:
    cfg = chz.blueprint.dispatch_entrypoint({name: config for name, (config, _) in TASKS.items()})
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    run = next(run for config, run in TASKS.values() if type(cfg) is config)
    asyncio.run(run(cfg))


if __name__ == "__main__":
    main()
