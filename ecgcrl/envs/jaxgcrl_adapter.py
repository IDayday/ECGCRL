"""Stateful ECGCRL adapter for local JaxGCRL/Brax-style environments."""

from __future__ import annotations

from contextlib import contextmanager
import importlib
import importlib.util
import inspect
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType
from typing import Any

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
_ENABLE_XLA_CACHE = os.environ.get("ECGCRL_ENABLE_XLA_CACHE", "").lower() in {"1", "true", "yes"}
_ENABLE_XLA_CACHE = _ENABLE_XLA_CACHE or bool(os.environ.get("JAX_COMPILATION_CACHE_DIR"))
if _ENABLE_XLA_CACHE:
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str((Path.cwd() / ".jax_cache" / "ecgcrl_v2").resolve()))
    os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "1")

import jax
import jax.numpy as jnp
import numpy as np

try:
    if _ENABLE_XLA_CACHE:
        Path(os.environ["JAX_COMPILATION_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
        jax.config.update("jax_enable_compilation_cache", True)
        jax.config.update("jax_compilation_cache_dir", os.environ["JAX_COMPILATION_CACHE_DIR"])
        jax.config.update(
            "jax_persistent_cache_min_compile_time_secs",
            float(os.environ.get("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "1")),
        )
except Exception:
    pass

from ..config import EnvConfig
from .wrappers import BoxSpace


JAXGCRL_ALIASES = {
    "ant": "ant",
    "ant_reach": "ant",
    "ant_u_maze": "ant_u_maze",
    "ant_umaze": "ant_u_maze",
    "ant_u4_maze": "ant_u_maze",
    "ant_big_maze": "ant_big_maze",
    "ant_hardest_maze": "ant_hardest_maze",
    "ant_push": "ant_push",
    "pusher_easy": "pusher_easy",
    "pusher_hard": "pusher_hard",
    "arm_push_easy": "arm_push_easy",
    "arm_push_hard": "arm_push_hard",
    "humanoid": "humanoid",
}


_ENV_SPECS: dict[str, tuple[str, str, dict[str, Any]]] = {
    "ant": ("ant.py", "Ant", {"backend": "spring"}),
    "ant_u_maze": (
        "ant_maze.py",
        "AntMaze",
        {"backend": "spring", "maze_layout_name": "u_maze", "exclude_current_positions_from_observation": False},
    ),
    "ant_big_maze": (
        "ant_maze.py",
        "AntMaze",
        {"backend": "spring", "maze_layout_name": "big_maze", "exclude_current_positions_from_observation": False},
    ),
    "ant_hardest_maze": (
        "ant_maze.py",
        "AntMaze",
        {"backend": "spring", "maze_layout_name": "hardest_maze", "exclude_current_positions_from_observation": False},
    ),
    "ant_push": ("ant_push.py", "AntPush", {"backend": "mjx"}),
    "pusher_easy": ("pusher.py", "Pusher", {"backend": "generalized", "kind": "easy"}),
    "pusher_hard": ("pusher.py", "Pusher", {"backend": "generalized", "kind": "hard"}),
    "arm_push_easy": ("manipulation/arm_push_easy.py", "ArmPushEasy", {"backend": "mjx"}),
    "arm_push_hard": ("manipulation/arm_push_hard.py", "ArmPushHard", {"backend": "mjx"}),
    "humanoid": ("humanoid.py", "Humanoid", {"backend": "spring"}),
}

_MODULE_CACHE: dict[tuple[str, str], ModuleType] = {}


class JaxGCRLError(RuntimeError):
    pass


@contextmanager
def _temporary_cwd(path: Path):
    old = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def _has_jaxgcrl_layout(root: Path) -> bool:
    return (root / "jaxgcrl" / "envs").is_dir()


def _has_scaling_crl_layout(root: Path) -> bool:
    return (root / "envs").is_dir()


def _envs_dir(root: Path) -> Path:
    if _has_jaxgcrl_layout(root):
        return root / "jaxgcrl" / "envs"
    if _has_scaling_crl_layout(root):
        return root / "envs"
    return root / "jaxgcrl" / "envs"


def env_runtime_cwd(root: Path) -> Path:
    if _has_jaxgcrl_layout(root):
        return root / "jaxgcrl"
    return root


def _default_goal_indices(name: str, goal_dim: int) -> np.ndarray:
    if name in {"ant_u_maze", "ant_big_maze", "ant_hardest_maze"}:
        return np.arange(goal_dim, dtype=np.int32)
    raise JaxGCRLError(f"{name} does not expose goal_indices; add an explicit adapter mapping.")


def canonical_jaxgcrl_name(name: str) -> str:
    try:
        return JAXGCRL_ALIASES[name]
    except KeyError as exc:
        raise KeyError(f"JaxGCRL backend does not know environment {name!r}") from exc


def candidate_jaxgcrl_roots(cfg: EnvConfig | None = None) -> list[Path]:
    roots: list[Path] = []
    if cfg is not None and cfg.jaxgcrl_path:
        roots.append(Path(cfg.jaxgcrl_path).expanduser())
    env_path = os.environ.get("JAXGCRL_PATH")
    if env_path:
        roots.append(Path(env_path).expanduser())
    repo_root = Path(__file__).resolve().parents[2]
    repo_parent = Path(__file__).resolve().parents[3]
    roots.append(repo_parent / "JaxGCRL")
    roots.append(repo_root / "third_party" / "scaling_crl_ours")
    roots.append(Path.cwd().parent / "JaxGCRL")
    roots.append(Path("/root/remote/project/JaxGCRL"))
    deduped: list[Path] = []
    for root in roots:
        resolved = root.resolve()
        if resolved not in deduped:
            deduped.append(resolved)
    return deduped


def find_jaxgcrl_root(cfg: EnvConfig | None = None) -> Path | None:
    for root in candidate_jaxgcrl_roots(cfg):
        if _has_jaxgcrl_layout(root) or _has_scaling_crl_layout(root):
            return root
    return None


def jaxgcrl_available(cfg: EnvConfig | None = None) -> bool:
    return find_jaxgcrl_root(cfg) is not None


def jaxgcrl_install_hint() -> str:
    return (
        "Install JaxGCRL with `pip install -e /path/to/JaxGCRL "
        "-f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html` "
        "or set env.jaxgcrl_path / JAXGCRL_PATH to a local checkout."
    )


def _load_env_module(root: Path, filename: str) -> ModuleType:
    key = (str(root), filename)
    if key in _MODULE_CACHE:
        return _MODULE_CACHE[key]
    if _has_scaling_crl_layout(root) and not _has_jaxgcrl_layout(root):
        module_path = "envs." + Path(filename).with_suffix("").as_posix().replace("/", ".")
        root_str = str(root)
        inserted = False
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
            inserted = True
        try:
            module = importlib.import_module(module_path)
        except Exception as exc:
            raise JaxGCRLError(f"Could not import scaling-crl env module {module_path!r} from {root}") from exc
        finally:
            if inserted:
                try:
                    sys.path.remove(root_str)
                except ValueError:
                    pass
        if filename.startswith("manipulation/"):
            _patch_manipulation_mjcf_loader("envs.manipulation", root)
        _MODULE_CACHE[key] = module
        return module
    if "/" in filename:
        package_dir = _envs_dir(root) / Path(filename).parent
        package_name = f"_ecgcrl_jaxgcrl_envs_{Path(filename).parent.as_posix().replace('/', '_')}_{abs(hash(str(root))) % 1_000_000}"
        if package_name not in sys.modules:
            package = ModuleType(package_name)
            package.__path__ = [str(package_dir)]  # type: ignore[attr-defined]
            sys.modules[package_name] = package
        path = _envs_dir(root) / filename
        if not path.exists():
            raise JaxGCRLError(f"Missing JaxGCRL environment file: {path}")
        module_name = f"{package_name}.{Path(filename).stem}"
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise JaxGCRLError(f"Could not load JaxGCRL module from {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        if filename.startswith("manipulation/"):
            _patch_manipulation_mjcf_loader(package_name, root)
        _MODULE_CACHE[key] = module
        return module
    path = _envs_dir(root) / filename
    if not path.exists():
        raise JaxGCRLError(f"Missing JaxGCRL environment file: {path}")
    module_name = f"_ecgcrl_jaxgcrl_{filename.replace('.', '_')}_{abs(hash(str(root))) % 1_000_000}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise JaxGCRLError(f"Could not load JaxGCRL module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _MODULE_CACHE[key] = module
    return module


def _patch_manipulation_mjcf_loader(package_name: str, root: Path) -> None:
    arm_envs = sys.modules.get(f"{package_name}.arm_envs")
    if arm_envs is None or not hasattr(arm_envs, "mjcf"):
        return
    mjcf_module = arm_envs.mjcf
    if hasattr(mjcf_module, "_ecgcrl_original_load"):
        return
    original_load = mjcf_module.load
    mjcf_module._ecgcrl_original_load = original_load

    def load_compat(path, *args, **kwargs):
        path_obj = Path(path)
        if path_obj.is_absolute():
            source = path_obj
        else:
            source = env_runtime_cwd(root) / path_obj
            if not source.exists():
                source = root / path_obj
        if source.exists():
            text = source.read_text(encoding="utf-8")
            if "implicitfast" in text:
                with tempfile.TemporaryDirectory(prefix="ecgcrl_mjcf_") as tmp:
                    tmp_dir = Path(tmp)
                    patched = tmp_dir / source.name
                    patched.write_text(text.replace('integrator="implicitfast"', 'integrator="Euler"'), encoding="utf-8")
                    original_parent = source.parent
                    for child in original_parent.iterdir():
                        if child.is_dir():
                            link = tmp_dir / child.name
                            if not link.exists():
                                os.symlink(child, link, target_is_directory=True)
                    return original_load(str(patched), *args, **kwargs)
        return original_load(path, *args, **kwargs)

    mjcf_module.load = load_compat


def _to_np(x: Any) -> np.ndarray:
    return np.asarray(jax.device_get(x), dtype=np.float32)


class JaxGCRLEnvAdapter:
    """Bridge JaxGCRL's functional JAX env API to ECGCRL's stateful API."""

    def __init__(self, cfg: EnvConfig, seed: int = 0, env_name: str | None = None) -> None:
        self.cfg = cfg
        self.name = canonical_jaxgcrl_name(env_name or cfg.name)
        self.root = find_jaxgcrl_root(cfg)
        if self.root is None:
            raise JaxGCRLError(f"JaxGCRL source checkout not found. {jaxgcrl_install_hint()}")
        filename, class_name, kwargs = _ENV_SPECS[self.name]
        kwargs = dict(kwargs)
        if cfg.jaxgcrl_backend:
            kwargs["backend"] = cfg.jaxgcrl_backend
        module = _load_env_module(self.root, filename)
        env_cls = getattr(module, class_name)
        self._device = self._resolve_device(cfg.device)
        with self._device_context():
            if filename.startswith("manipulation/"):
                with _temporary_cwd(env_runtime_cwd(self.root)):
                    self._env = env_cls(**kwargs)
            else:
                with _temporary_cwd(env_runtime_cwd(self.root)):
                    self._env = env_cls(**kwargs)
        self.physics_backend = kwargs.get("backend")
        self.backend_name = "jaxgcrl"
        self._key = jax.random.PRNGKey(int(seed))
        self._state = None
        self._batch_state = None
        self.batch_t: np.ndarray | None = None
        self.t = 0

        self.raw_obs_dim = int(getattr(self._env, "observation_size"))
        self.action_dim = int(getattr(self._env, "action_size"))
        if hasattr(self._env, "goal_indices"):
            self.goal_indices = np.asarray(jax.device_get(getattr(self._env, "goal_indices")), dtype=np.int32)
            self.goal_dim = int(self.goal_indices.shape[0])
        else:
            self.goal_dim = 2 if self.name in {"ant_u_maze", "ant_big_maze", "ant_hardest_maze"} else 0
            self.goal_indices = _default_goal_indices(self.name, self.goal_dim)
        self.state_dim = int(getattr(self._env, "state_dim", self.raw_obs_dim - self.goal_dim))
        self.obs_dim = self.state_dim
        expected_raw = self.state_dim + self.goal_dim
        if self.raw_obs_dim != expected_raw:
            raise JaxGCRLError(
                f"Unexpected JaxGCRL obs shape for {self.name}: observation_size={self.raw_obs_dim}, "
                f"state_dim={self.state_dim}, goal_dim={self.goal_dim}"
            )

        threshold = cfg.success_threshold
        if threshold is None:
            threshold = float(jax.device_get(getattr(self._env, "goal_reach_thresh", cfg.goal_threshold)))
        self.success_threshold = float(threshold)
        self.cfg.goal_threshold = self.success_threshold
        self.cfg.success_threshold = self.success_threshold
        if self.cfg.episode_length is not None:
            self.cfg.max_episode_steps = int(self.cfg.episode_length)

        self.observation_space = BoxSpace((self.obs_dim,), -np.inf, np.inf)
        self.goal_space = BoxSpace((self.goal_dim,), -np.inf, np.inf)
        self.action_space = BoxSpace((self.action_dim,), -1.0, 1.0)
        self._get_obs_arity = len(inspect.signature(self._env._get_obs).parameters)
        self._reset_fn = self._jit(self._env.reset)
        self._step_fn = self._jit(self._env.step)
        self._reset_batch_fn = self._jit(jax.vmap(self._env.reset))
        self._step_batch_fn = self._jit(jax.vmap(self._env.step))
        self._pipeline_init_batch_fn = self._jit(jax.vmap(self._env.pipeline_init))

        def raw_obs_from_pipeline_single(pipeline_state, goal):
            if self._get_obs_arity == 1:
                return self._env._get_obs(pipeline_state)
            if self._get_obs_arity == 2:
                zero_action = jnp.zeros((self.action_dim,), dtype=jnp.float32)
                return self._env._get_obs(pipeline_state, zero_action)
            return self._env._get_obs(pipeline_state, goal, jnp.asarray(0.0, dtype=jnp.float32))

        self._raw_obs_batch_fn = self._jit(jax.vmap(raw_obs_from_pipeline_single))
        self._update_goal_visualization_batch_fn = None
        if hasattr(self._env, "_update_goal_visualization"):
            self._update_goal_visualization_batch_fn = self._jit(jax.vmap(self._env._update_goal_visualization))

    def _resolve_device(self, device: str) -> jax.Device | None:
        if device in {"", "auto", None}:  # type: ignore[comparison-overlap]
            return None
        if device == "cpu":
            return jax.devices("cpu")[0]
        if device.startswith("gpu") or device.startswith("cuda"):
            devices = jax.devices("gpu")
            if ":" in device:
                return devices[int(device.split(":", 1)[1])]
            return devices[0]
        raise JaxGCRLError(f"Unknown env.device={device!r}; use auto, cpu, gpu, or gpu:N")

    def _jit(self, fn):
        if self._device is None:
            return jax.jit(fn)
        return jax.jit(fn, device=self._device)

    @contextmanager
    def _device_context(self):
        if self._device is None:
            yield
        else:
            with jax.default_device(self._device):
                yield

    def _split_key(self):
        self._key, subkey = jax.random.split(self._key)
        return subkey

    def _split_raw_obs(self, raw_obs: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        raw = _to_np(raw_obs)
        if raw.ndim == 1:
            obs = raw[: self.state_dim].astype(np.float32)
            goal = raw[self.state_dim : self.state_dim + self.goal_dim].astype(np.float32)
        else:
            obs = raw[..., : self.state_dim].astype(np.float32)
            goal = raw[..., self.state_dim : self.state_dim + self.goal_dim].astype(np.float32)
        return obs, goal, raw

    def achieved_goal(self, obs: np.ndarray) -> np.ndarray:
        obs_arr = np.asarray(obs, dtype=np.float32)
        return obs_arr[..., self.goal_indices].astype(np.float32)

    def distance(self, obs: np.ndarray, goal: np.ndarray):
        distance = np.linalg.norm(self.achieved_goal(obs) - np.asarray(goal, dtype=np.float32), axis=-1)
        return float(distance) if np.ndim(distance) == 0 else distance.astype(np.float32)

    def sample_goal(self) -> np.ndarray:
        key = self._split_key()
        if hasattr(self._env, "_random_target"):
            target = self._env._random_target(key)
            if isinstance(target, tuple):
                target = target[-1]
            goal = _to_np(target).reshape(-1)
            if goal.shape[0] < self.goal_dim:
                extra = np.zeros((self.goal_dim - goal.shape[0],), dtype=np.float32)
                if self.name == "humanoid":
                    extra[:] = 1.25
                goal = np.concatenate([goal, extra], axis=0)
            return goal[: self.goal_dim].astype(np.float32)
        state = self._reset_fn(key)
        _, goal, _ = self._split_raw_obs(state.obs)
        return goal

    def reset(self, goal: np.ndarray | None = None, state: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        if state is not None:
            return self.reset_to(state, goal if goal is not None else self.sample_goal())
        with self._device_context():
            self._state = self._reset_fn(self._split_key())
        self.t = 0
        obs, sampled_goal, _ = self._split_raw_obs(self._state.obs)
        if goal is not None:
            obs, sampled_goal = self.reset_to(obs, np.asarray(goal, dtype=np.float32), reset_state=self.get_reset_state())
        return obs, sampled_goal

    def reset_batch(self, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
        batch_size = int(batch_size)
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        self._key, subkey = jax.random.split(self._key)
        keys = jax.random.split(subkey, batch_size)
        with self._device_context():
            self._batch_state = self._reset_batch_fn(keys)
        self.batch_t = np.zeros((batch_size,), dtype=np.int32)
        obs, goal, _ = self._split_raw_obs(self._batch_state.obs)
        return obs, goal

    def get_reset_state(self) -> np.ndarray | None:
        if self._state is None or self._state.pipeline_state is None:
            return None
        q = _to_np(self._state.pipeline_state.q).reshape(-1)
        qd = _to_np(self._state.pipeline_state.qd).reshape(-1)
        return np.concatenate([q, qd], axis=0).astype(np.float32)

    def get_reset_state_batch(self) -> np.ndarray | None:
        if self._batch_state is None or self._batch_state.pipeline_state is None:
            return None
        q = _to_np(self._batch_state.pipeline_state.q)
        qd = _to_np(self._batch_state.pipeline_state.qd)
        if q.ndim == 1:
            q = q[None, :]
        if qd.ndim == 1:
            qd = qd[None, :]
        return np.concatenate([q, qd], axis=-1).astype(np.float32)

    def _set_goal_in_q(self, q: Any, goal: np.ndarray):
        goal_arr = jnp.asarray(goal, dtype=jnp.float32).reshape(-1)
        if goal_arr.shape[0] < 2:
            raise JaxGCRLError(f"Goal for {self.name} must have at least 2 coordinates; got shape {goal_arr.shape}")
        return q.at[-2:].set(goal_arr[:2])

    def _set_goal_in_q_batch(self, q: Any, goals: np.ndarray):
        goal_arr = jnp.asarray(goals, dtype=jnp.float32)
        if goal_arr.ndim != 2 or goal_arr.shape[-1] < 2:
            raise JaxGCRLError(f"Batched goals for {self.name} must have shape [N, >=2]; got {goal_arr.shape}")
        return q.at[:, -2:].set(goal_arr[:, :2])

    def _uses_virtual_goal(self) -> bool:
        return self._get_obs_arity >= 3

    def _raw_obs_from_pipeline(self, pipeline_state: Any, goal: np.ndarray | jax.Array | None = None):
        if self._get_obs_arity == 1:
            return self._env._get_obs(pipeline_state)
        if self._get_obs_arity == 2:
            zero_action = jnp.zeros((self.action_dim,), dtype=jnp.float32)
            return self._env._get_obs(pipeline_state, zero_action)
        if goal is None:
            raise JaxGCRLError(f"{self.name} _get_obs requires a goal")
        goal_arr = jnp.asarray(goal, dtype=jnp.float32)
        return self._env._get_obs(pipeline_state, goal_arr, jnp.asarray(0.0, dtype=jnp.float32))

    def _state_info_with_goal(self, info: dict[str, Any], goal: np.ndarray | jax.Array, *, batch: bool = False) -> dict[str, Any]:
        updated = dict(info)
        updated["goal"] = jnp.asarray(goal, dtype=jnp.float32)
        if "timestep" in updated:
            if batch:
                updated["timestep"] = jnp.zeros((updated["goal"].shape[0],), dtype=jnp.float32)
            else:
                updated["timestep"] = jnp.asarray(0.0, dtype=jnp.float32)
        return updated

    def _pipeline_with_goal(self, pipeline_state: Any, goal: np.ndarray | jax.Array):
        if self._uses_virtual_goal() and hasattr(self._env, "_update_goal_visualization"):
            return self._env._update_goal_visualization(pipeline_state, jnp.asarray(goal, dtype=jnp.float32))
        return pipeline_state

    def _pipeline_with_goal_batch(self, pipeline_state: Any, goals: np.ndarray | jax.Array):
        if self._uses_virtual_goal() and self._update_goal_visualization_batch_fn is not None:
            return self._update_goal_visualization_batch_fn(pipeline_state, jnp.asarray(goals, dtype=jnp.float32))
        zero_action = jnp.zeros((self.action_dim,), dtype=jnp.float32)
        del zero_action
        return pipeline_state

    def reset_to(
        self,
        state: np.ndarray,
        goal: np.ndarray,
        reset_state: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if reset_state is None:
            raise JaxGCRLError(
                f"{self.name} reset_to requires a simulator reset_state snapshot; "
                "the flat observation alone cannot reconstruct a Brax/MJX state."
            )
        q_size = int(self._env.sys.q_size())
        qd_size = int(self._env.sys.qd_size())
        snapshot = np.asarray(reset_state, dtype=np.float32).reshape(-1)
        if snapshot.shape[0] < q_size + qd_size:
            raise JaxGCRLError(
                f"reset_state for {self.name} has shape {snapshot.shape}, expected at least {q_size + qd_size}"
            )
        with self._device_context():
            goal_j = jnp.asarray(goal, dtype=jnp.float32)
            q = jnp.asarray(snapshot[:q_size], dtype=jnp.float32)
            qd = jnp.asarray(snapshot[q_size : q_size + qd_size], dtype=jnp.float32)
            if not self._uses_virtual_goal():
                q = self._set_goal_in_q(q, np.asarray(goal, dtype=np.float32))
            pipeline_state = self._env.pipeline_init(q, qd)
            pipeline_state = self._pipeline_with_goal(pipeline_state, goal_j)
            raw_obs = self._raw_obs_from_pipeline(pipeline_state, goal_j)
            base_state = self._reset_fn(self._split_key())
            self._state = base_state.replace(
                pipeline_state=pipeline_state,
                obs=raw_obs,
                reward=jnp.asarray(0.0, dtype=jnp.float32),
                done=jnp.asarray(0.0, dtype=jnp.float32),
                info=self._state_info_with_goal(base_state.info, goal_j),
            )
        self.t = 0
        obs, desired_goal, _ = self._split_raw_obs(self._state.obs)
        return obs, desired_goal

    def reset_to_batch(self, reset_states: np.ndarray, goals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        snapshots = np.asarray(reset_states, dtype=np.float32)
        if snapshots.ndim == 1:
            snapshots = snapshots[None, :]
        goal_arr = np.asarray(goals, dtype=np.float32)
        if goal_arr.ndim == 1:
            goal_arr = goal_arr[None, :]
        if snapshots.shape[0] != goal_arr.shape[0]:
            raise JaxGCRLError(
                f"reset_to_batch got reset_states batch {snapshots.shape[0]} and goals batch {goal_arr.shape[0]}"
            )
        batch_size = int(snapshots.shape[0])
        q_size = int(self._env.sys.q_size())
        qd_size = int(self._env.sys.qd_size())
        if snapshots.shape[-1] < q_size + qd_size:
            raise JaxGCRLError(
                f"reset_states for {self.name} have shape {snapshots.shape}, expected at least {q_size + qd_size}"
            )
        self._key, subkey = jax.random.split(self._key)
        keys = jax.random.split(subkey, batch_size)
        with self._device_context():
            goals_j = jnp.asarray(goal_arr, dtype=jnp.float32)
            q = jnp.asarray(snapshots[:, :q_size], dtype=jnp.float32)
            qd = jnp.asarray(snapshots[:, q_size : q_size + qd_size], dtype=jnp.float32)
            if not self._uses_virtual_goal():
                q = self._set_goal_in_q_batch(q, goal_arr)
            pipeline_state = self._pipeline_init_batch_fn(q, qd)
            pipeline_state = self._pipeline_with_goal_batch(pipeline_state, goals_j)
            raw_obs = self._raw_obs_batch_fn(pipeline_state, goals_j)
            base_state = self._reset_batch_fn(keys)
            self._batch_state = base_state.replace(
                pipeline_state=pipeline_state,
                obs=raw_obs,
                reward=jnp.zeros((batch_size,), dtype=jnp.float32),
                done=jnp.zeros((batch_size,), dtype=jnp.float32),
                info=self._state_info_with_goal(base_state.info, goals_j, batch=True),
            )
        self.batch_t = np.zeros((batch_size,), dtype=np.int32)
        obs, desired_goal, _ = self._split_raw_obs(self._batch_state.obs)
        return obs, desired_goal

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, float]]:
        if self._state is None:
            raise RuntimeError("Call reset() before step().")
        action_arr = np.asarray(action, dtype=np.float32)
        if self.cfg.clip_actions:
            action_arr = np.clip(action_arr, -1.0, 1.0)
        with self._device_context():
            self._state = self._step_fn(self._state, jnp.asarray(action_arr, dtype=jnp.float32))
        self.t += 1
        obs, goal, _ = self._split_raw_obs(self._state.obs)
        metrics = {k: float(np.asarray(jax.device_get(v))) for k, v in self._state.metrics.items()}
        distance = float(metrics.get("dist", self.distance(obs, goal)))
        success = float(metrics.get("success", distance <= self.success_threshold))
        raw_done = bool(float(np.asarray(jax.device_get(self._state.done))) > 0.5)
        timeout = self.t >= int(self.cfg.max_episode_steps)
        done = bool(raw_done or success >= 0.5 or timeout)
        reward = float(np.asarray(jax.device_get(self._state.reward)))
        info = dict(metrics)
        info.update(
            {
                "success": float(success),
                "distance": distance,
                "timeout": float(timeout),
                "raw_done": float(raw_done),
                "truncation": float(timeout and not raw_done and success < 0.5),
                "t": float(self.t),
            }
        )
        return obs, reward, done, info

    def step_batch(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        if self._batch_state is None or self.batch_t is None:
            raise RuntimeError("Call reset_batch() before step_batch().")
        action_arr = np.asarray(actions, dtype=np.float32)
        if action_arr.ndim != 2 or action_arr.shape[-1] != self.action_dim:
            raise ValueError(f"Expected batched actions with shape [N, {self.action_dim}], got {action_arr.shape}")
        batch_size = int(self.batch_t.shape[0])
        active_size = int(action_arr.shape[0])
        if active_size <= 0 or active_size > batch_size:
            raise ValueError(f"Active action batch must be in [1, {batch_size}], got {active_size}")
        if self.cfg.clip_actions:
            action_arr = np.clip(action_arr, -1.0, 1.0)
        state_to_step = self._batch_state
        if active_size != batch_size:
            state_to_step = jax.tree_util.tree_map(
                lambda x: x[:active_size] if hasattr(x, "shape") and x.shape and x.shape[0] == batch_size else x,
                self._batch_state,
            )
        with self._device_context():
            next_state = self._step_batch_fn(state_to_step, jnp.asarray(action_arr, dtype=jnp.float32))
        if active_size == batch_size:
            self._batch_state = next_state
        else:
            self._batch_state = jax.tree_util.tree_map(
                lambda new, old: old.at[:active_size].set(new)
                if hasattr(old, "shape")
                and hasattr(new, "shape")
                and old.shape
                and new.shape
                and old.shape[0] == batch_size
                and new.shape[0] == active_size
                else old,
                next_state,
                self._batch_state,
            )
        self.batch_t[:active_size] = self.batch_t[:active_size] + 1
        obs, goal, _ = self._split_raw_obs(next_state.obs)
        metrics = {k: _to_np(v).reshape(-1) for k, v in next_state.metrics.items()}
        distance = metrics.get("dist", self.distance(obs, goal))
        distance = np.asarray(distance, dtype=np.float32).reshape(-1)
        success = metrics.get("success", (distance <= self.success_threshold).astype(np.float32))
        success = np.asarray(success, dtype=np.float32).reshape(-1)
        raw_done = _to_np(next_state.done).reshape(-1) > 0.5
        timeout = self.batch_t[:active_size] >= int(self.cfg.max_episode_steps)
        done = np.asarray(raw_done | (success >= 0.5) | timeout, dtype=bool)
        reward = _to_np(next_state.reward).reshape(-1).astype(np.float32)
        info = dict(metrics)
        info.update(
            {
                "success": success,
                "distance": distance,
                "timeout": timeout.astype(np.float32),
                "raw_done": raw_done.astype(np.float32),
                "truncation": (timeout & ~raw_done & (success < 0.5)).astype(np.float32),
                "t": self.batch_t.astype(np.float32),
            }
        )
        return obs, reward, done, info

    def reset_done(self, done: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._batch_state is None or self.batch_t is None:
            raise RuntimeError("Call reset_batch() before reset_done().")
        done_arr = np.asarray(done, dtype=bool).reshape(-1)
        if not np.any(done_arr):
            obs, goal, _ = self._split_raw_obs(self._batch_state.obs)
            return obs, goal
        self._key, subkey = jax.random.split(self._key)
        keys = jax.random.split(subkey, done_arr.shape[0])
        with self._device_context():
            reset_state = self._reset_batch_fn(keys)
        mask = jnp.asarray(done_arr)

        def choose(new_leaf, old_leaf):
            if not hasattr(old_leaf, "shape") or not old_leaf.shape or old_leaf.shape[0] != done_arr.shape[0]:
                return old_leaf
            view_shape = (done_arr.shape[0],) + (1,) * (old_leaf.ndim - 1)
            return jnp.where(mask.reshape(view_shape), new_leaf, old_leaf)

        self._batch_state = jax.tree_util.tree_map(choose, reset_state, self._batch_state)
        self.batch_t = np.where(done_arr, 0, self.batch_t)
        obs, goal, _ = self._split_raw_obs(self._batch_state.obs)
        return obs, goal


def make_jaxgcrl_env(cfg: EnvConfig, seed: int = 0, env_name: str | None = None) -> JaxGCRLEnvAdapter:
    return JaxGCRLEnvAdapter(cfg, seed=seed, env_name=env_name)
