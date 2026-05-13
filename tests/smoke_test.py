import numpy as np

from ecgcrl.agent import ECGCRLAgent
from ecgcrl.config import AlgorithmConfig, ClosureConfig, EnvConfig, NetworkConfig, OptimConfig
from ecgcrl.envs import make_env
from ecgcrl.replay_buffer import EpisodeBuilder, TrajectoryReplayBuffer


def test_one_update_smoke():
    env = make_env(EnvConfig(max_episode_steps=8), seed=0)
    agent = ECGCRLAgent(
        obs_dim=env.obs_dim,
        goal_dim=env.goal_dim,
        action_dim=env.action_dim,
        network_cfg=NetworkConfig(hidden_dims=(16, 16)),
        algo_cfg=AlgorithmConfig(),
        optim_cfg=OptimConfig(),
        closure_cfg=ClosureConfig(),
        seed=0,
    )
    replay = TrajectoryReplayBuffer(capacity=1000, goal_dim=env.goal_dim, seed=0)
    rng = np.random.default_rng(0)
    for _ in range(20):
        obs, goal = env.reset()
        ep = EpisodeBuilder()
        done = False
        while not done:
            action = env.action_space.sample(rng)
            next_obs, _, done, info = env.step(action)
            ep.add(obs, action, next_obs, goal, done, bool(info["success"]))
            obs = next_obs
        replay.add_episode(ep.build())
    batch = replay.sample(32)
    metrics = agent.update(batch)
    assert "critic_loss" in metrics
    assert "actor_loss" in metrics
    assert np.isfinite(metrics["critic_loss"])
    assert np.isfinite(metrics["actor_loss"])
