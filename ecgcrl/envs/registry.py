"""Environment registry and backend selection for ECGCRL."""

from __future__ import annotations

from ..config import EnvConfig
from .brax_adapter import BRAX_SEMANTIC_ENVS, brax_available, brax_install_hint, make_brax_env
from .jaxgcrl_adapter import (
    JAXGCRL_ALIASES,
    canonical_jaxgcrl_name,
    jaxgcrl_available,
    jaxgcrl_install_hint,
    make_jaxgcrl_env,
)
from .point_reach import PointReachEnv
from .point_reach import make_env as make_point_env


POINT_ALIASES = {
    "point_reach": "point_reach",
    "point": "point_reach",
}

SUPPORTED_BACKENDS = ("auto", "point", "jaxgcrl", "brax")


def available_env_names() -> list[str]:
    return sorted(set(POINT_ALIASES) | set(JAXGCRL_ALIASES))


def available_backends() -> list[str]:
    result = ["point"]
    if jaxgcrl_available():
        result.append("jaxgcrl")
    if brax_available():
        result.append("brax")
    result.append("auto")
    return result


def canonical_env_name(name: str) -> str:
    if name in POINT_ALIASES:
        return POINT_ALIASES[name]
    if name in JAXGCRL_ALIASES:
        return JAXGCRL_ALIASES[name]
    raise_env_error(name=name, backend="auto")
    raise AssertionError("unreachable")


def _format_env_error(name: str, backend: str, details: list[str] | None = None) -> str:
    pieces = [
        f"Unknown or unavailable environment {name!r} for backend {backend!r}.",
        f"Available env names: {', '.join(available_env_names())}.",
        f"Available backends in this process: {', '.join(available_backends())}.",
        f"JaxGCRL: {jaxgcrl_install_hint()}",
        f"Brax: {brax_install_hint()}",
    ]
    if details:
        pieces.append("Backend errors: " + " | ".join(details))
    return " ".join(pieces)


def raise_env_error(name: str, backend: str, details: list[str] | None = None) -> None:
    raise ValueError(_format_env_error(name, backend, details))


def make_env(cfg: EnvConfig, seed: int = 0):
    name = cfg.name
    requested_backend = cfg.backend or "auto"
    if requested_backend not in SUPPORTED_BACKENDS:
        raise_env_error(name=name, backend=requested_backend, details=[f"backend must be one of {SUPPORTED_BACKENDS}"])

    if name in POINT_ALIASES:
        canonical = POINT_ALIASES[name]
        if requested_backend not in {"auto", "point"}:
            raise_env_error(name=name, backend=requested_backend, details=["point_reach is only available on backend=point"])
        cfg.name = canonical
        cfg.backend = "point"
        return make_point_env(cfg, seed=seed)

    if name not in JAXGCRL_ALIASES:
        raise_env_error(name=name, backend=requested_backend)
    canonical = canonical_jaxgcrl_name(name)

    errors: list[str] = []
    if requested_backend in {"auto", "jaxgcrl"}:
        if jaxgcrl_available(cfg):
            try:
                cfg.name = canonical
                cfg.backend = "jaxgcrl"
                return make_jaxgcrl_env(cfg, seed=seed, env_name=canonical)
            except Exception as exc:
                errors.append(f"jaxgcrl failed: {type(exc).__name__}: {exc}")
                if requested_backend == "jaxgcrl":
                    raise_env_error(name=name, backend=requested_backend, details=errors)
        else:
            errors.append("jaxgcrl unavailable: source checkout not found")
            if requested_backend == "jaxgcrl":
                raise_env_error(name=name, backend=requested_backend, details=errors)

    if requested_backend in {"auto", "brax"}:
        if canonical in BRAX_SEMANTIC_ENVS and brax_available():
            cfg.name = canonical
            cfg.backend = "brax"
            return make_brax_env(cfg, seed=seed, env_name=canonical)
        errors.append(f"brax has no registered semantic goal-conditioned adapter for {canonical!r}")
        if requested_backend == "brax":
            raise_env_error(name=name, backend=requested_backend, details=errors)

    raise_env_error(name=name, backend=requested_backend, details=errors)


__all__ = [
    "PointReachEnv",
    "available_backends",
    "available_env_names",
    "canonical_env_name",
    "make_env",
]
