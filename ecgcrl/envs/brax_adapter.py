"""Brax backend placeholder for goal-conditioned ECGCRL environments.

Native Brax exposes Ant/Humanoid/Pusher control tasks, but the benchmark names
used here require goal-conditioned observations and success metrics. Auto mode
therefore only uses this backend when a semantic match is explicitly added.
"""

from __future__ import annotations

import importlib.util

from ..config import EnvConfig


BRAX_SEMANTIC_ENVS: set[str] = set()


def brax_available() -> bool:
    return importlib.util.find_spec("brax") is not None


def brax_install_hint() -> str:
    return "Install Brax with `pip install brax==0.12.1 mujoco==3.1.6 mujoco-mjx==3.1.6`."


def make_brax_env(cfg: EnvConfig, seed: int = 0, env_name: str | None = None):
    name = env_name or cfg.name
    raise RuntimeError(
        f"Brax backend is installed but no semantic goal-conditioned adapter is registered for {name!r}. "
        "Use backend=jaxgcrl for benchmark-equivalent environments. "
        f"{brax_install_hint()}"
    )
