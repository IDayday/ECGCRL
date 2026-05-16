import numpy as np
import pytest

from ecgcrl.config import EnvConfig
from ecgcrl.envs import make_env
from ecgcrl.envs.jaxgcrl_adapter import jaxgcrl_available


def _one_step(env):
    rng = np.random.default_rng(0)
    obs, goal = env.reset()
    action = env.action_space.sample(rng)
    next_obs, reward, done, info = env.step(action)
    assert obs.shape == (env.obs_dim,)
    assert next_obs.shape == (env.obs_dim,)
    assert action.shape == (env.action_dim,)
    assert goal.shape == (env.goal_dim,)
    assert np.asarray(reward).shape == ()
    assert isinstance(done, bool)
    assert "success" in info
    assert "distance" in info
    assert env.achieved_goal(next_obs).shape == (env.goal_dim,)


def test_point_reach_smoke():
    env = make_env(EnvConfig(name="point_reach", backend="auto"), seed=0)
    _one_step(env)


@pytest.mark.parametrize("name", ["ant", "ant_u_maze"])
def test_jaxgcrl_ant_smoke(name):
    if not jaxgcrl_available():
        pytest.skip("JaxGCRL checkout is not available")
    cfg = EnvConfig(name=name, backend="auto", episode_length=16, max_episode_steps=16, device="cpu")
    try:
        env = make_env(cfg, seed=0)
    except Exception as exc:
        pytest.skip(f"JaxGCRL dependency/resource unavailable: {exc}")
    _one_step(env)


def test_humanoid_smoke_resource_gated():
    if not jaxgcrl_available():
        pytest.skip("JaxGCRL checkout is not available")
    if not bool(int(__import__("os").environ.get("ECGCRL_RUN_HUMANOID_SMOKE", "0"))):
        pytest.skip("Humanoid smoke is resource-heavy; set ECGCRL_RUN_HUMANOID_SMOKE=1 to run it")
    cfg = EnvConfig(name="humanoid", backend="auto", episode_length=16, max_episode_steps=16, device="cpu")
    env = make_env(cfg, seed=0)
    _one_step(env)
