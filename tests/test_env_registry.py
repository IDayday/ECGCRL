import pytest

from ecgcrl.config import EnvConfig
from ecgcrl.envs.registry import available_env_names, make_env


def test_registry_lists_expected_aliases():
    names = available_env_names()
    for name in ["point_reach", "point", "ant", "ant_reach", "ant_u_maze", "ant_umaze", "ant_big_maze", "ant_push", "pusher_hard", "humanoid"]:
        assert name in names


def test_unknown_env_error_is_clear():
    with pytest.raises(ValueError) as excinfo:
        make_env(EnvConfig(name="does_not_exist", backend="auto"), seed=0)
    msg = str(excinfo.value)
    assert "Available env names" in msg
    assert "Available backends" in msg
    assert "JaxGCRL" in msg


def test_point_alias_routes_to_point_backend():
    cfg = EnvConfig(name="point", backend="auto")
    env = make_env(cfg, seed=0)
    assert cfg.name == "point_reach"
    assert cfg.backend == "point"
    assert env.obs_dim == 2
    assert env.goal_dim == 2
