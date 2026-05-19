import os
import jax
import flax
import tyro
import time
import optax
import wandb
import pickle
import random
import wandb_osh
import numpy as np
import flax.linen as nn
import jax.numpy as jnp

from brax import envs
from etils import epath
from dataclasses import dataclass
from typing import NamedTuple, Any
from wandb_osh.hooks import TriggerWandbSyncHook
from flax.training.train_state import TrainState
from flax.linen.initializers import variance_scaling
from brax.io import html

from evaluator import CrlEvaluator
from buffer import TrajectoryUniformSamplingQueue

SUPPORTED_METHODS = (
    "ScaledCRL_base",
    "ScaledCRL_E1_evidence",
    "ScaledCRL_E2_policy_score",
    "ScaledCRL_E3_anchor",
    "ScaledCRL_E4_calibration",
)

OURS_ALGO_FLAG_FIELDS = (
    "algo_enable_evidence_lower_bound",
    "algo_enable_weak_negatives",
    "algo_use_policy_score_head",
    "algo_enable_action_anchor",
    "algo_enable_online_calibration",
    "algo_enable_high_score_failure_probe",
)

@dataclass
class Args:
    exp_name: str = "train"
    seed: int = 1000
    torch_deterministic: bool = True
    cuda: bool = True
    track: bool = True
    wandb_project_name: str = "clean_JaxGCRL_test"
    wandb_entity: str = 'wang-kevin3290-princeton-university'
    wandb_mode: str = 'offline'
    wandb_dir: str = '.'
    wandb_group: str = '.'
    capture_vis: bool = True
    vis_length: int = 1000
    checkpoint: bool = True

    #environment specific arguments
    env_id: str = "humanoid" # "ant_big_maze" "humanoid_u_maze" "arm_binpick_hard"
    episode_length: int = 1000
    # to be filled in runtime
    obs_dim: int = 0
    goal_start_idx: int = 0
    goal_end_idx: int = 0

    # Algorithm specific arguments
    total_env_steps: int = 100000000 # 50000000
    num_epochs: int = 100 # 50
    num_envs: int = 512
    eval_env_id: str = ""
    num_eval_envs: int = 128
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4
    batch_size: int = 256
    gamma: float = 0.99
    logsumexp_penalty_coeff: float = 0.1

    max_replay_size: int = 10000
    min_replay_size: int = 1000
    
    unroll_length: int  = 62

    critic_network_width: int = 256
    actor_network_width: int = 256
    actor_depth: int = 4
    critic_depth: int = 4
    actor_skip_connections: int = 0 # 0 for no skip connections, >= 0 means the frequency of skip connections (every N layers)
    critic_skip_connections: int = 0 # 0 for no skip connections, >= 0 means the frequency of skip connections (every N layers)
    
    num_episodes_per_env: int = 1 #recommended to keep at 1
    training_steps_multiplier: int = 1 #recommended to keep at 1
    use_all_batches: int = 0 # recommended to keep at 0
    num_sgd_batches_per_training_step: int = 800
    
    eval_actor: int = 0 # recommended to keep at 0
    # if 0, use deterministic actor for evaluation
    # if 1, use stochastic actor for evaluation
    # if 2, sample two actions and take the one with the higher Q value
    # if K >= 2, sample K actions and take the one with the highest Q value
    expl_actor: int = 1 # recommended to keep at 1
    # if 0, use deterministic actor for exploration/collecting data
    # if 1, use stochastic actor for exploration/collecting data
    # if 2, sample two actions and take the one with the higher Q value
    # if K >= 2, sample K actions and take the one with the highest Q value
    
    entropy_param: float = 0.5
    disable_entropy: int = 0
    use_relu: int = 0
    num_render: int = 10
    save_buffer: int = 0

    # ECGCRL method-selection scaffold. These default to the upstream-equivalent
    # ScaledCRL_base path and are intentionally unused by the base losses.
    algo_method: str = "ScaledCRL_base"
    algo_enable_evidence_lower_bound: bool = False
    algo_enable_weak_negatives: bool = False
    algo_use_policy_score_head: bool = False
    algo_enable_action_anchor: bool = False
    algo_enable_online_calibration: bool = False
    algo_enable_high_score_failure_probe: bool = False
    algo_enable_extra_diagnostics: bool = False
    algo_evidence_lower_bound_weight: float = 0.03
    algo_weak_negative_weight: float = 0.01
    algo_future_positive_weighting: str = "none"
    algo_evidence_margin: float = -1.0
    algo_log_evidence_score_stats: bool = True
    algo_actor_uses_policy_score: bool = False
    algo_actor_uses_evidence_score: bool = True
    algo_policy_score_weight: float = 1.0
    algo_evidence_score_weight: float = 1.0
    algo_score_gap_penalty_weight: float = 0.01
    algo_detach_evidence_for_policy_head: bool = True
    algo_action_anchor_weight: float = 0.05
    algo_action_anchor_mode: str = "evidence_horizon_weighted"
    algo_action_anchor_decay_steps: int = 0
    algo_action_anchor_max_horizon: int = 1000
    algo_action_anchor_stop_gradient_weight: bool = True
    algo_action_anchor_use_tanh_space: bool = True
    algo_calibration_budget_ratio: float = 0.02
    algo_calibration_start_step: int = 0
    algo_calibration_interval_steps: int = 1
    algo_calibration_rollout_horizon: int = 50
    algo_calibration_num_probes: int = 16
    algo_calibration_target_selector: str = "score_gap"
    algo_calibration_loss_weight: float = 0.1
    algo_calibration_failure_penalty: float = 0.5
    algo_calibration_success_bonus: float = 0.25
    algo_calibration_count_steps_in_total: bool = True
    algo_calibration_buffer_max_size: int = 512
    
    # to be filled in runtime
    env_steps_per_actor_step : int = 0
    """number of env steps per actor step (computed in runtime)"""
    num_prefill_env_steps : int = 0
    """number of env steps to fill the buffer before starting training (computed in runtime)"""
    num_prefill_actor_steps : int = 0
    """number of actor steps to fill the buffer before starting training (computed in runtime)"""
    num_training_steps_per_epoch : int = 0
    """the number of training steps per epoch(computed in runtime)"""

def resolve_algo_flags(args: Args) -> dict:
    return {
        "method": args.algo_method,
        "enable_evidence_lower_bound": args.algo_enable_evidence_lower_bound,
        "enable_weak_negatives": args.algo_enable_weak_negatives,
        "use_policy_score_head": args.algo_use_policy_score_head,
        "enable_action_anchor": args.algo_enable_action_anchor,
        "enable_online_calibration": args.algo_enable_online_calibration,
        "enable_high_score_failure_probe": args.algo_enable_high_score_failure_probe,
        "enable_extra_diagnostics": args.algo_enable_extra_diagnostics,
    }

def validate_algo_config(args: Args) -> None:
    if args.algo_method not in SUPPORTED_METHODS:
        raise ValueError(f"Unsupported algo_method={args.algo_method}. Supported: {SUPPORTED_METHODS}")
    if args.algo_method == "ScaledCRL_base":
        enabled = [name for name in OURS_ALGO_FLAG_FIELDS if getattr(args, name)]
        if enabled:
            raise ValueError(f"ScaledCRL_base must not enable ours loss flags: {enabled}")
    if args.algo_future_positive_weighting not in ("none", "gamma_h", "inverse_h", "exp_decay"):
        raise ValueError(f"Unsupported future_positive_weighting={args.algo_future_positive_weighting}")
    if args.algo_action_anchor_mode not in (
        "constant",
        "evidence_weighted",
        "horizon_weighted",
        "evidence_horizon_weighted",
    ):
        raise ValueError(f"Unsupported action_anchor_mode={args.algo_action_anchor_mode}")
    if args.algo_actor_uses_policy_score and not args.algo_use_policy_score_head:
        raise ValueError("algo_actor_uses_policy_score requires algo_use_policy_score_head.")
    if args.algo_enable_online_calibration and not args.algo_use_policy_score_head:
        raise ValueError("online calibration requires algo_use_policy_score_head.")
    if args.algo_enable_online_calibration and not args.algo_calibration_count_steps_in_total:
        raise ValueError("online calibration env steps must be counted in total_env_steps.")
    if args.algo_enable_action_anchor and args.algo_action_anchor_weight < 0:
        raise ValueError("algo_action_anchor_weight must be non-negative.")
    if args.algo_enable_evidence_lower_bound and args.algo_evidence_lower_bound_weight < 0:
        raise ValueError("algo_evidence_lower_bound_weight must be non-negative.")
    if args.algo_enable_weak_negatives and args.algo_weak_negative_weight < 0:
        raise ValueError("algo_weak_negative_weight must be non-negative.")
    if args.algo_calibration_target_selector not in (
        "score_gap",
        "high_evidence_low_policy",
        "uncertainty",
        "random_control",
    ):
        raise ValueError(f"Unsupported calibration selector={args.algo_calibration_target_selector}")
    if args.algo_calibration_budget_ratio < 0:
        raise ValueError("algo_calibration_budget_ratio must be non-negative.")

def future_positive_weights(mode: str, horizon: jnp.ndarray, gamma: float) -> jnp.ndarray:
    horizon = jnp.maximum(horizon, 1.0)
    if mode == "gamma_h":
        return gamma ** horizon
    if mode == "inverse_h":
        return 1.0 / horizon
    if mode == "exp_decay":
        return jnp.exp(-0.01 * horizon)
    return jnp.ones_like(horizon)

def anchor_weights(args: Args, evidence_score: jnp.ndarray, horizon: jnp.ndarray) -> jnp.ndarray:
    horizon = jnp.maximum(horizon, 1.0)
    horizon_mask = horizon <= float(args.algo_action_anchor_max_horizon)
    evidence_weight = jnp.exp(jnp.clip(evidence_score, -10.0, 0.0))
    horizon_weight = 1.0 / jnp.sqrt(horizon)
    if args.algo_action_anchor_mode == "constant":
        weight = jnp.ones_like(evidence_score)
    elif args.algo_action_anchor_mode == "evidence_weighted":
        weight = evidence_weight
    elif args.algo_action_anchor_mode == "horizon_weighted":
        weight = horizon_weight
    else:
        weight = evidence_weight * horizon_weight
    weight = weight * horizon_mask.astype(weight.dtype)
    if args.algo_action_anchor_stop_gradient_weight:
        weight = jax.lax.stop_gradient(weight)
    return weight

def needs_future_horizon(args: Args) -> bool:
    return (
        args.algo_enable_evidence_lower_bound
        or args.algo_enable_action_anchor
        or args.algo_future_positive_weighting != "none"
    )

def compute_training_steps_per_epoch(args: Args) -> tuple[int, int, int]:
    calibration_budget_steps = int(args.total_env_steps * args.algo_calibration_budget_ratio) if args.algo_enable_online_calibration else 0
    if args.algo_enable_online_calibration:
        effective_prefill_env_steps = int(np.ceil(args.min_replay_size / args.unroll_length)) * args.env_steps_per_actor_step
        regular_training_budget = max(
            0,
            args.total_env_steps - effective_prefill_env_steps - calibration_budget_steps,
        )
        steps_per_epoch = regular_training_budget // (args.num_epochs * args.env_steps_per_actor_step)
        return int(steps_per_epoch), int(calibration_budget_steps), int(effective_prefill_env_steps)
    steps_per_epoch = (args.total_env_steps - args.num_prefill_env_steps) // (args.num_epochs * args.env_steps_per_actor_step)
    return int(steps_per_epoch), 0, int(args.num_prefill_env_steps)

def compute_evidence_auxiliary_losses(
    logits: jnp.ndarray,
    horizon: jnp.ndarray,
    args: Args,
) -> tuple[jnp.ndarray, jnp.ndarray, dict]:
    pos_scores = jnp.diag(logits)
    batch_size = logits.shape[0]
    off_diag_mask = 1.0 - jnp.eye(batch_size, dtype=logits.dtype)
    neg_count = jnp.maximum(jnp.sum(off_diag_mask), 1.0)
    neg_scores = jnp.sum(logits * off_diag_mask) / neg_count

    pos_weights = future_positive_weights(args.algo_future_positive_weighting, horizon, args.gamma)
    lower_bound_loss = jnp.mean(pos_weights * jax.nn.softplus(args.algo_evidence_margin - pos_scores))

    weak_margin = logits - jax.lax.stop_gradient(pos_scores[:, None]) + args.algo_evidence_margin
    weak_negative_loss = jnp.sum(jax.nn.softplus(weak_margin) * off_diag_mask) / neg_count

    metrics = {
        "evidence_pos_score": jnp.mean(pos_scores),
        "evidence_neg_score": neg_scores,
        "evidence_score_gap": jnp.mean(pos_scores) - neg_scores,
        "evidence_lower_bound_loss": lower_bound_loss,
        "weak_negative_loss": weak_negative_loss,
    }
    return lower_bound_loss, weak_negative_loss, metrics

def compute_policy_score_auxiliary_loss(
    policy_score: jnp.ndarray,
    evidence_score: jnp.ndarray,
    args: Args,
) -> tuple[jnp.ndarray, jnp.ndarray, dict]:
    target = evidence_score
    if args.algo_detach_evidence_for_policy_head:
        target = jax.lax.stop_gradient(target)
    policy_score_loss = jnp.mean((policy_score - target) ** 2)
    score_gap = target - policy_score
    score_gap_penalty = jnp.mean(jax.nn.relu(policy_score - target) ** 2)
    metrics = {
        "evidence_score": jnp.mean(evidence_score),
        "policy_score": jnp.mean(policy_score),
        "score_gap": jnp.mean(score_gap),
        "policy_score_loss": policy_score_loss,
        "score_gap_penalty": score_gap_penalty,
    }
    return policy_score_loss, score_gap_penalty, metrics

def select_actor_score(
    evidence_score: jnp.ndarray,
    policy_score: jnp.ndarray,
    args: Args,
) -> jnp.ndarray:
    if args.algo_use_policy_score_head and args.algo_actor_uses_policy_score and args.algo_actor_uses_evidence_score:
        return args.algo_policy_score_weight * policy_score + args.algo_evidence_score_weight * evidence_score
    if args.algo_use_policy_score_head and args.algo_actor_uses_policy_score:
        return policy_score
    return evidence_score

def compute_action_anchor_loss(
    policy_action: jnp.ndarray,
    replay_action: jnp.ndarray,
    evidence_score: jnp.ndarray,
    horizon: jnp.ndarray,
    args: Args,
) -> tuple[jnp.ndarray, dict]:
    weights = anchor_weights(args, evidence_score, horizon)
    per_sample_l2 = jnp.sqrt(jnp.sum((policy_action - replay_action) ** 2, axis=-1) + 1e-8)
    per_sample_l2_sq = jnp.mean((policy_action - replay_action) ** 2, axis=-1)
    anchor_loss = jnp.mean(weights * per_sample_l2_sq)
    metrics = {
        "action_anchor_loss": anchor_loss,
        "action_anchor_weight_mean": jnp.mean(weights),
        "action_anchor_weight_max": jnp.max(weights),
        "policy_action_l2_to_replay_action": jnp.mean(per_sample_l2),
        "policy_action_l2_by_horizon": jnp.sum(per_sample_l2 * weights) / jnp.maximum(jnp.sum(weights), 1e-8),
    }
    return anchor_loss, metrics

def compute_calibration_policy_loss(
    policy_score: jnp.ndarray,
    evidence_score: jnp.ndarray,
    success: jnp.ndarray,
    mask: jnp.ndarray,
    args: Args,
) -> tuple[jnp.ndarray, dict]:
    target_success = jax.lax.stop_gradient(evidence_score + args.algo_calibration_success_bonus)
    success_loss = (policy_score - target_success) ** 2
    failure_ceiling = jax.lax.stop_gradient(evidence_score - args.algo_calibration_failure_penalty)
    failure_loss = jax.nn.relu(policy_score - failure_ceiling) ** 2
    per_sample_loss = success * success_loss + (1.0 - success) * failure_loss
    denom = jnp.maximum(jnp.sum(mask), 1.0)
    calibration_policy_loss = jnp.sum(per_sample_loss * mask) / denom
    metrics = {
        "calibration_policy_loss": calibration_policy_loss,
        "calibration_buffer_size": jnp.sum(mask),
    }
    return calibration_policy_loss, metrics

lecun_unfirom = variance_scaling(1/3, "fan_in", "uniform")
bias_init = nn.initializers.zeros
def residual_block(x, width, normalize, activation):
    identity = x
    x = nn.Dense(width, kernel_init=lecun_unfirom, bias_init=bias_init)(x)
    x = normalize(x)
    x = activation(x)
    x = nn.Dense(width, kernel_init=lecun_unfirom, bias_init=bias_init)(x)
    x = normalize(x)
    x = activation(x)
    x = nn.Dense(width, kernel_init=lecun_unfirom, bias_init=bias_init)(x)
    x = normalize(x)
    x = activation(x)
    x = nn.Dense(width, kernel_init=lecun_unfirom, bias_init=bias_init)(x)
    x = normalize(x)
    x = activation(x)
    x = x + identity
    return x

class SA_encoder(nn.Module):
    norm_type = "layer_norm"
    network_width: int = 1024
    network_depth: int = 4
    skip_connections: int = 0
    use_relu: int = 0
    @nn.compact
    def __call__(self, s: jnp.ndarray, a: jnp.ndarray):

        lecun_unfirom = variance_scaling(1/3, "fan_in", "uniform")
        bias_init = nn.initializers.zeros
        
        if self.norm_type == "layer_norm":
            normalize = lambda x: nn.LayerNorm()(x)
        else:
            normalize = lambda x: x
        
        if self.use_relu:
            activation = nn.relu
        else:
            activation = nn.swish
            
        x = jnp.concatenate([s, a], axis=-1)
        #Initial layer
        x = nn.Dense(self.network_width, kernel_init=lecun_unfirom, bias_init=bias_init)(x)
        x = normalize(x)
        x = activation(x)
        #Residual blocks
        for i in range(self.network_depth // 4):
            x = residual_block(x, self.network_width, normalize, activation)
        #Final layer
        x = nn.Dense(64, kernel_init=lecun_unfirom, bias_init=bias_init)(x)
        return x
    
class G_encoder(nn.Module):
    norm_type = "layer_norm"
    network_width: int = 1024
    network_depth: int = 4
    skip_connections: int = 0
    use_relu: int = 0
    @nn.compact
    def __call__(self, g: jnp.ndarray):

        lecun_unfirom = variance_scaling(1/3, "fan_in", "uniform")
        bias_init = nn.initializers.zeros

        if self.norm_type == "layer_norm":
            normalize = lambda x: nn.LayerNorm()(x)
        else:
            normalize = lambda x: x
        
        if self.use_relu:
            activation = nn.relu
        else:
            activation = nn.swish
        
        x = g
        #Initial layer
        x = nn.Dense(self.network_width, kernel_init=lecun_unfirom, bias_init=bias_init)(x)
        x = normalize(x)
        x = activation(x)
        #Residual blocks
        for i in range(self.network_depth // 4):
            x = residual_block(x, self.network_width, normalize, activation)
        #Final layer
        x = nn.Dense(64, kernel_init=lecun_unfirom, bias_init=bias_init)(x)
        return x

class PolicyScoreHead(nn.Module):
    hidden_width: int = 64
    use_relu: int = 0
    @nn.compact
    def __call__(self, sa_repr: jnp.ndarray, g_repr: jnp.ndarray):
        activation = nn.relu if self.use_relu else nn.swish
        x = jnp.concatenate([sa_repr, g_repr], axis=-1)
        x = nn.Dense(self.hidden_width, kernel_init=lecun_unfirom, bias_init=bias_init)(x)
        x = activation(x)
        x = nn.Dense(1, kernel_init=lecun_unfirom, bias_init=bias_init)(x)
        return jnp.squeeze(x, axis=-1)
  
class Actor(nn.Module):
    action_size: int
    norm_type = "layer_norm"
    network_width: int = 1024
    network_depth: int = 4
    skip_connections: int = 0
    use_relu: int = 0
    LOG_STD_MAX = 2
    LOG_STD_MIN = -5

    @nn.compact
    def __call__(self, x):
        if self.norm_type == "layer_norm":
            normalize = lambda x: nn.LayerNorm()(x)
        else:
            normalize = lambda x: x
            
        if self.use_relu:
            activation = nn.relu
        else:
            activation = nn.swish

        lecun_unfirom = variance_scaling(1/3, "fan_in", "uniform")
        bias_init = nn.initializers.zeros
    
        #Initial layer
        x = nn.Dense(self.network_width, kernel_init=lecun_unfirom, bias_init=bias_init)(x)
        x = normalize(x)
        x = activation(x)
        #Residual blocks
        for i in range(self.network_depth // 4):
            x = residual_block(x, self.network_width, normalize, activation)
        #Final layer
        mean = nn.Dense(self.action_size, kernel_init=lecun_unfirom, bias_init=bias_init)(x)
        log_std = nn.Dense(self.action_size, kernel_init=lecun_unfirom, bias_init=bias_init)(x)
        
        log_std = nn.tanh(log_std)
        log_std = self.LOG_STD_MIN + 0.5 * (self.LOG_STD_MAX - self.LOG_STD_MIN) * (log_std + 1)  # From SpinUp / Denis Yarats

        return mean, log_std


@flax.struct.dataclass
class TrainingState:
    """Contains training state for the learner"""
    env_steps: jnp.ndarray
    gradient_steps: jnp.ndarray
    actor_state: TrainState
    critic_state: TrainState
    alpha_state: TrainState

class Transition(NamedTuple):
    """Container for a transition"""
    observation: jnp.ndarray
    action: jnp.ndarray
    reward: jnp.ndarray
    discount: jnp.ndarray
    extras: jnp.ndarray = ()

def load_params(path: str):
    with epath.Path(path).open('rb') as fin:
        buf = fin.read()
    return pickle.loads(buf)

def save_params(path: str, params: Any):
    """Saves parameters in flax format."""
    with epath.Path(path).open('wb') as fout:
        fout.write(pickle.dumps(params))

if __name__ == "__main__":

    args = tyro.cli(Args)
    validate_algo_config(args)
    
    # Print every arg
    print("Arguments:", flush=True)
    for arg, value in vars(args).items():
        print(f"{arg}: {value}", flush=True)
    print("\n", flush=True)

    args.env_steps_per_actor_step = args.num_envs * args.unroll_length
    print(f"env_steps_per_actor_step: {args.env_steps_per_actor_step}", flush=True)

    args.num_prefill_env_steps = args.min_replay_size * args.num_envs
    print(f"num_prefill_env_steps: {args.num_prefill_env_steps}", flush=True)

    args.num_prefill_actor_steps = np.ceil(args.min_replay_size / args.unroll_length)
    print(f"num_prefill_actor_steps: {args.num_prefill_actor_steps}", flush=True)

    args.num_training_steps_per_epoch, calibration_budget_steps, effective_prefill_env_steps = compute_training_steps_per_epoch(args)
    if args.algo_enable_online_calibration:
        regular_training_budget = max(
            0,
            args.total_env_steps - effective_prefill_env_steps - calibration_budget_steps,
        )
        print(f"calibration_budget_steps: {calibration_budget_steps}", flush=True)
        print(f"effective_prefill_env_steps: {effective_prefill_env_steps}", flush=True)
        print(f"regular_training_budget: {regular_training_budget}", flush=True)
    print(f"num_training_steps_per_epoch: {args.num_training_steps_per_epoch}", flush=True)
    
    run_name = f"{args.env_id}{'_' + args.eval_env_id if args.eval_env_id else ''}_{args.batch_size}_{args.total_env_steps}_nenvs:{args.num_envs}_criticwidth:{args.critic_network_width}_actorwidth:{args.actor_network_width}_criticdepth:{args.critic_depth}_actordepth:{args.actor_depth}_actorskip:{args.actor_skip_connections}_criticskip:{args.critic_skip_connections}_{args.seed}"
    print(f"run_name: {run_name}", flush=True)
    
    if args.track:

        if args.wandb_group ==  '.':
            args.wandb_group = None
            
        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            mode=args.wandb_mode,
            group=args.wandb_group,
            dir=args.wandb_dir,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )

        if args.wandb_mode == 'offline':
            wandb_osh.set_log_level("ERROR")
            trigger_sync = TriggerWandbSyncHook()
        
    if args.checkpoint:
        from pathlib import Path
        from datetime import datetime
        short_run_name = f"runs/{args.env_id}_{args.seed}_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        save_path = Path(args.wandb_dir) / Path(short_run_name)
        os.mkdir(path=save_path)

    random.seed(args.seed)
    np.random.seed(args.seed)
    key = jax.random.PRNGKey(args.seed)
    if args.algo_use_policy_score_head:
        key, buffer_key, env_key, eval_env_key, actor_key, sa_key, g_key, policy_score_key = jax.random.split(key, 8)
    else:
        key, buffer_key, env_key, eval_env_key, actor_key, sa_key, g_key = jax.random.split(key, 7)
        policy_score_key = None

    def make_env(env_id=args.env_id):
        print(f"making env with env_id: {env_id}", flush=True)
        if env_id == "reacher":
            from envs.reacher import Reacher
            env = Reacher(
                backend="spring",
            )
            args.obs_dim = 10
            args.goal_start_idx = 4
            args.goal_end_idx = 7
        elif env_id == "pusher":
            from envs.pusher import Pusher
            env = Pusher(
                backend="spring",
            )
            args.obs_dim = 20
            args.goal_start_idx = 10
            args.goal_end_idx = 13
        elif env_id == "ant":
            from envs.ant import Ant
            env = Ant(
                backend="spring",
                exclude_current_positions_from_observation=False,
                terminate_when_unhealthy=True,
            )

            args.obs_dim = 29
            args.goal_start_idx = 0
            args.goal_end_idx = 2

        elif "ant" in env_id and "maze" in env_id: #needed the add the ant check to differentiate with humanoid maze
            if "gen" not in env_id:
                from envs.ant_maze import AntMaze
                env = AntMaze(
                    backend="spring",
                    exclude_current_positions_from_observation=False,
                    terminate_when_unhealthy=True,
                    maze_layout_name=env_id[4:]
                )

                args.obs_dim = 29
                args.goal_start_idx = 0
                args.goal_end_idx = 2
            else:
                from envs.ant_maze_generalization import AntMazeGeneralization
                gen_idx = env_id.find("gen")
                maze_layout_name = env_id[4:gen_idx-1]
                generalization_config = env_id[gen_idx+4:]
                print(f"maze_layout_name: {maze_layout_name}, generalization_config: {generalization_config}", flush=True)
                env = AntMazeGeneralization(
                    backend="spring",
                    exclude_current_positions_from_observation=False,
                    terminate_when_unhealthy=True,
                    maze_layout_name=maze_layout_name,
                    generalization_config=generalization_config
                )

                args.obs_dim = 29
                args.goal_start_idx = 0
                args.goal_end_idx = 2
        
        elif env_id == "ant_ball":
            from envs.ant_ball import AntBall
            env = AntBall(
                backend="spring",
                exclude_current_positions_from_observation=False,
                terminate_when_unhealthy=True,
            )

            args.obs_dim = 31
            args.goal_start_idx = 28
            args.goal_end_idx = 30

        elif env_id == "ant_push":
            from envs.ant_push import AntPush
            env = AntPush(
                backend="mjx",
            )

            args.obs_dim = 31
            args.goal_start_idx = 0
            args.goal_end_idx = 2
            
        elif env_id == "humanoid":
            from envs.humanoid import Humanoid
            env = Humanoid(
                backend="spring",
                exclude_current_positions_from_observation=False,
                terminate_when_unhealthy=True,
            )

            args.obs_dim = 268
            args.goal_start_idx = 0
            args.goal_end_idx = 3
            
        elif "humanoid" in env_id and "maze" in env_id:
            from envs.humanoid_maze import HumanoidMaze
            env = HumanoidMaze(
                backend="spring",
                maze_layout_name=env_id[9:]
            )

            args.obs_dim = 268
            args.goal_start_idx = 0
            args.goal_end_idx = 3

            
        elif env_id == "arm_reach":
            from envs.manipulation.arm_reach import ArmReach
            env = ArmReach(
                backend="mjx",
            )

            args.obs_dim = 13
            args.goal_start_idx = 7
            args.goal_end_idx = 10
            
        elif env_id == "arm_binpick_easy":
            from envs.manipulation.arm_binpick_easy import ArmBinpickEasy
            env = ArmBinpickEasy(
                backend="mjx",
            )

            args.obs_dim = 17
            args.goal_start_idx = 0
            args.goal_end_idx = 3
            
        elif env_id == "arm_binpick_hard":
            from envs.manipulation.arm_binpick_hard import ArmBinpickHard
            env = ArmBinpickHard(
                backend="mjx",
            )

            args.obs_dim = 17
            args.goal_start_idx = 0
            args.goal_end_idx = 3
            
        elif env_id == "arm_binpick_easy_EEF":
            from envs.manipulation.arm_binpick_easy_EEF import ArmBinpickEasyEEF
            env = ArmBinpickEasyEEF(
                backend="mjx",
            )

            args.obs_dim = 11
            args.goal_start_idx = 0
            args.goal_end_idx = 3
        
        elif "arm_grasp" in env_id: # either arm_grasp or arm_grasp_0.5, etc
            from envs.manipulation.arm_grasp import ArmGrasp
            cube_noise_scale = float(env_id[10:]) if len(env_id) > 9 else 0.3
            env = ArmGrasp(
                cube_noise_scale=cube_noise_scale,
                backend="mjx",
            )

            args.obs_dim = 23
            args.goal_start_idx = 16
            args.goal_end_idx = 23
        
        elif env_id == "arm_push_easy":
            from envs.manipulation.arm_push_easy import ArmPushEasy
            env = ArmPushEasy(
                backend="mjx",
            )

            args.obs_dim = 17
            args.goal_start_idx = 0
            args.goal_end_idx = 3
        
        elif env_id == "arm_push_hard":
            from envs.manipulation.arm_push_hard import ArmPushHard
            env = ArmPushHard(
                backend="mjx",
            )

            args.obs_dim = 17
            args.goal_start_idx = 0
            args.goal_end_idx = 3

        else:
            raise NotImplementedError
        
        return env
        
    env = make_env()
    env = envs.training.wrap(
        env,
        episode_length=args.episode_length,
    )

    obs_size = env.observation_size
    action_size = env.action_size
    env_keys = jax.random.split(env_key, args.num_envs)
    env_state = jax.jit(env.reset)(env_keys)
    env.step = jax.jit(env.step)
    
    print(f"obs_size: {obs_size}, action_size: {action_size}", flush=True)
    
    
    if not args.eval_env_id:
        args.eval_env_id = args.env_id
        
    # make eval env
    eval_env = make_env(args.eval_env_id)
    eval_env = envs.training.wrap(
        eval_env,
        episode_length=args.episode_length,
    )
    eval_env_keys = jax.random.split(eval_env_key, args.num_envs)
    eval_env_state = jax.jit(eval_env.reset)(eval_env_keys)
    eval_env.step = jax.jit(eval_env.step)


    # Network setup
    # Actor
    actor = Actor(action_size=action_size, network_width=args.actor_network_width, network_depth=args.actor_depth, skip_connections=args.actor_skip_connections, use_relu=args.use_relu)
    actor_state = TrainState.create(
        apply_fn=actor.apply,
        params=actor.init(actor_key, np.ones([1, obs_size])),
        tx=optax.adam(learning_rate=args.actor_lr)
    )

    # Critic
    sa_encoder = SA_encoder(network_width=args.critic_network_width, network_depth=args.critic_depth, skip_connections=args.critic_skip_connections, use_relu=args.use_relu)
    sa_encoder_params = sa_encoder.init(sa_key, np.ones([1, args.obs_dim]), np.ones([1, action_size]))
    g_encoder = G_encoder(network_width=args.critic_network_width, network_depth=args.critic_depth, skip_connections=args.critic_skip_connections, use_relu=args.use_relu)
    g_encoder_params = g_encoder.init(g_key, np.ones([1, args.goal_end_idx - args.goal_start_idx]))
    policy_score_head = PolicyScoreHead(use_relu=args.use_relu)
    critic_params = {
        "sa_encoder": sa_encoder_params,
        "g_encoder": g_encoder_params,
    }
    if args.algo_use_policy_score_head:
        dummy_sa = np.ones([1, 64])
        dummy_g = np.ones([1, 64])
        critic_params["policy_score_head"] = policy_score_head.init(policy_score_key, dummy_sa, dummy_g)
    
    critic_state = TrainState.create(
        apply_fn=None,
        params=critic_params,
        tx=optax.adam(learning_rate=args.critic_lr),
    )

    # Entropy coefficient
    target_entropy = -args.entropy_param * action_size # action_size = 8 for ant, 17 for humanoid, etc
    log_alpha = jnp.asarray(0.0, dtype=jnp.float32)
    alpha_state = TrainState.create(
        apply_fn=None,
        params={"log_alpha": log_alpha},
        tx=optax.adam(learning_rate=args.alpha_lr),
    )
    
    # Trainstate
    training_state = TrainingState(
        env_steps=jnp.zeros(()),
        gradient_steps=jnp.zeros(()),
        actor_state=actor_state,
        critic_state=critic_state,
        alpha_state=alpha_state,
    )

    #Replay Buffer
    dummy_obs = jnp.zeros((obs_size,))
    dummy_action = jnp.zeros((action_size,))

    dummy_transition = Transition(
        observation=dummy_obs,
        action=dummy_action,
        reward=0.0,
        discount=0.0,
        extras={
            "state_extras": {
                "truncation": 0.0,
                "seed": 0.0,
            }
        },
    )

    def jit_wrap(buffer):
        buffer.insert_internal = jax.jit(buffer.insert_internal)
        buffer.sample_internal = jax.jit(buffer.sample_internal)
        return buffer
    
    replay_buffer = jit_wrap(
            TrajectoryUniformSamplingQueue(
                max_replay_size=args.max_replay_size,
                dummy_data_sample=dummy_transition,
                sample_batch_size=args.batch_size,
                num_envs=args.num_envs,
                episode_length=args.episode_length,
            )
        )
    buffer_state = jax.jit(replay_buffer.init)(buffer_key)

    def deterministic_actor_step(training_state, env, env_state, extra_fields):
        means, _ = actor.apply(training_state.actor_state.params, env_state.obs)
        actions = nn.tanh( means )

        nstate = env.step(env_state, actions)
        state_extras = {x: nstate.info[x] for x in extra_fields}
        
        return nstate, Transition(
            observation=env_state.obs,
            action=actions,
            reward=nstate.reward,
            discount=1-nstate.done,
            extras={"state_extras": state_extras},
        )
    
    def actor_step(training_state, env, env_state, key, extra_fields):
        means, log_stds = actor.apply(training_state.actor_state.params, env_state.obs)
        stds = jnp.exp(log_stds)
        actions = nn.tanh( means + stds * jax.random.normal(key, shape=means.shape, dtype=means.dtype) )

        nstate = env.step(env_state, actions)
        state_extras = {x: nstate.info[x] for x in extra_fields}
        
        return nstate, Transition(
            observation=env_state.obs,
            action=actions,
            reward=nstate.reward,
            discount=1-nstate.done,
            extras={"state_extras": state_extras},
        )
        
    def multi_sample_actor_step(training_state, env, env_state, key, K, extra_fields):
        # Get K sets of actions from the actor
        keys = jax.random.split(key, K)
        means, log_stds = actor.apply(training_state.actor_state.params, env_state.obs)
        stds = jnp.exp(log_stds)
        
        actions = jnp.stack([
            nn.tanh(means + stds * jax.random.normal(k, shape=means.shape, dtype=means.dtype))
            for k in keys
        ])
        
        state = env_state.obs[:, :args.obs_dim]
        goal = env_state.obs[:, args.obs_dim:]
        
        sa_reprs = jax.vmap(
            lambda a: sa_encoder.apply(
                training_state.critic_state.params["sa_encoder"], 
                state, 
                a
            )
        )(actions)
        
        g_repr = g_encoder.apply(
            training_state.critic_state.params["g_encoder"], 
            goal
        ) 

        q_values = -jnp.sqrt(
            jnp.sum((sa_reprs - g_repr) ** 2, axis=-1)
        )
        
        best_action_idx = jnp.argmax(q_values, axis=0)
        best_actions = jnp.take_along_axis(
            actions,
            best_action_idx[None, :, None],
            axis=0
        )[0]
        
        # Step environment with best actions
        nstate = env.step(env_state, best_actions)
        state_extras = {x: nstate.info[x] for x in extra_fields}
        
        return nstate, Transition(
            observation=env_state.obs,
            action=best_actions,
            reward=nstate.reward,
            discount=1-nstate.done,
            extras={"state_extras": state_extras},
        )
    
    

    @jax.jit
    def get_experience(training_state, env_state, buffer_state, key):
        @jax.jit
        def f(carry, unused_t): #conducts a single actor step in environment
            env_state, current_key = carry
            current_key, next_key = jax.random.split(current_key)
            if args.expl_actor == 1:
                env_state, transition = actor_step(training_state, env, env_state, current_key, extra_fields=("truncation", "seed"))
            elif args.expl_actor == 0:
                env_state, transition = deterministic_actor_step(training_state, env, env_state, extra_fields=("truncation", "seed"))
            else:
                env_state, transition = multi_sample_actor_step(training_state, env, env_state, current_key, args.expl_actor, extra_fields=("truncation", "seed"))
            return (env_state, next_key), transition

        (env_state, _), data = jax.lax.scan(f, (env_state, key), (), length=args.unroll_length)

        buffer_state = replay_buffer.insert(buffer_state, data)
        return env_state, buffer_state

    def prefill_replay_buffer(training_state, env_state, buffer_state, key):
        @jax.jit
        def f(carry, unused):
            del unused
            training_state, env_state, buffer_state, key = carry
            key, new_key = jax.random.split(key)
            env_state, buffer_state = get_experience(
                training_state,
                env_state,
                buffer_state,
                key,
            
            )
            training_state = training_state.replace(
                env_steps=training_state.env_steps + args.env_steps_per_actor_step,
            )
            return (training_state, env_state, buffer_state, new_key), ()

        return jax.lax.scan(f, (training_state, env_state, buffer_state, key), (), length=args.num_prefill_actor_steps)[0]

    @jax.jit
    def update_actor_and_alpha(transitions, training_state, key):
        actor_batch_size = args.batch_size
        transitions = jax.tree_util.tree_map(
            lambda x: x[:actor_batch_size], 
            transitions
        )
        def actor_loss(actor_params, critic_params, log_alpha, transitions, key):
            obs = transitions.observation           # expected_shape = batch_size, obs_size + goal_size
            state = obs[:, :args.obs_dim]
            future_state = transitions.extras["future_state"]
            goal = future_state[:, args.goal_start_idx : args.goal_end_idx]
            observation = jnp.concatenate([state, goal], axis=1)

            means, log_stds = actor.apply(actor_params, observation)
            stds = jnp.exp(log_stds)
            x_ts = means + stds * jax.random.normal(key, shape=means.shape, dtype=means.dtype)
            action = nn.tanh(x_ts)
            log_prob = jax.scipy.stats.norm.logpdf(x_ts, loc=means, scale=stds)
            log_prob -= jnp.log((1 - jnp.square(action)) + 1e-6)
            log_prob = log_prob.sum(-1)           # dimension = B

            sa_encoder_params, g_encoder_params = critic_params["sa_encoder"], critic_params["g_encoder"]
            sa_repr = sa_encoder.apply(sa_encoder_params, state, action)
            g_repr = g_encoder.apply(g_encoder_params, goal)

            qf_pi = -jnp.sqrt(jnp.sum((sa_repr - g_repr) ** 2, axis=-1))
            actor_evidence_score = qf_pi
            actor_policy_score = qf_pi

            if args.algo_use_policy_score_head:
                actor_policy_score = policy_score_head.apply(
                    critic_params["policy_score_head"], sa_repr, g_repr
                )
                qf_pi = select_actor_score(actor_evidence_score, actor_policy_score, args)

            if args.disable_entropy:
                actor_loss = -jnp.mean(qf_pi)
            else:
                actor_loss = jnp.mean( jnp.exp(log_alpha) * log_prob - (qf_pi) )

            actor_loss_without_anchor = actor_loss
            actor_metrics = {
                "actor_evidence_score": jnp.mean(actor_evidence_score),
                "actor_policy_score": jnp.mean(actor_policy_score),
                "actor_loss_without_anchor": actor_loss_without_anchor,
                "actor_loss_with_anchor": actor_loss,
            }

            if args.algo_enable_action_anchor:
                horizon = transitions.extras["future_horizon"]
                anchor_loss, anchor_metrics = compute_action_anchor_loss(
                    action,
                    transitions.action,
                    actor_evidence_score,
                    horizon,
                    args,
                )
                if args.algo_action_anchor_decay_steps > 0:
                    anchor_schedule = jnp.maximum(
                        0.0,
                        1.0
                        - training_state.gradient_steps.astype(jnp.float32)
                        / float(args.algo_action_anchor_decay_steps),
                    )
                else:
                    anchor_schedule = jnp.asarray(1.0, dtype=actor_loss.dtype)
                actor_loss = actor_loss + args.algo_action_anchor_weight * anchor_schedule * anchor_loss
                actor_metrics.update(anchor_metrics)
                actor_metrics["actor_loss_with_anchor"] = actor_loss

            return actor_loss, (log_prob, actor_metrics)

        def alpha_loss(alpha_params, log_prob):
            alpha = jnp.exp(alpha_params["log_alpha"])
            alpha_loss = alpha * jnp.mean(jax.lax.stop_gradient(-log_prob - target_entropy))
            return jnp.mean(alpha_loss)
        
        (actorloss, (log_prob, actor_aux_metrics)), actor_grad = jax.value_and_grad(actor_loss, has_aux=True)(training_state.actor_state.params, training_state.critic_state.params, training_state.alpha_state.params['log_alpha'], transitions, key)
        new_actor_state = training_state.actor_state.apply_gradients(grads=actor_grad)

        alphaloss, alpha_grad = jax.value_and_grad(alpha_loss)(training_state.alpha_state.params, log_prob)
        new_alpha_state = training_state.alpha_state.apply_gradients(grads=alpha_grad)

        training_state = training_state.replace(actor_state=new_actor_state, alpha_state=new_alpha_state)

        metrics = {
            "sample_entropy": -log_prob,
            "actor_loss": actorloss,
            "alph_aloss": alphaloss,   
            "log_alpha": training_state.alpha_state.params["log_alpha"],
        }
        if args.algo_use_policy_score_head or args.algo_enable_action_anchor or args.algo_enable_extra_diagnostics:
            metrics.update(actor_aux_metrics)

        return training_state, metrics

    @jax.jit
    def update_critic(transitions, training_state, key, calibration_data):
        critic_batch_size = args.batch_size
        transitions = jax.tree_util.tree_map(
            lambda x: x[:critic_batch_size], 
            transitions
        )
        def critic_loss(critic_params, transitions, key):
            sa_encoder_params, g_encoder_params = critic_params["sa_encoder"], critic_params["g_encoder"]
            
            obs = transitions.observation[:, :args.obs_dim]
            action = transitions.action
            
            sa_repr = sa_encoder.apply(sa_encoder_params, obs, action)
            g_repr = g_encoder.apply(g_encoder_params, transitions.observation[:, args.obs_dim:])
             
            # InfoNCE
            logits = -jnp.sqrt(jnp.sum((sa_repr[:, None, :] - g_repr[None, :, :]) ** 2, axis=-1))       # shape = BxB
            original_crl_loss = -jnp.mean(jnp.diag(logits) - jax.nn.logsumexp(logits, axis=1))
            critic_loss = original_crl_loss

            # logsumexp regularisation
            logsumexp = jax.nn.logsumexp(logits + 1e-6, axis=1)
            critic_loss += args.logsumexp_penalty_coeff * jnp.mean(logsumexp**2)

            critic_aux_metrics = {
                "original_crl_loss": original_crl_loss,
                "total_critic_loss": critic_loss,
            }

            if args.algo_enable_evidence_lower_bound or args.algo_enable_weak_negatives:
                horizon = transitions.extras["future_horizon"]
                evidence_lower_bound_loss, weak_negative_loss, evidence_metrics = compute_evidence_auxiliary_losses(
                    logits,
                    horizon,
                    args,
                )
                if args.algo_enable_evidence_lower_bound:
                    critic_loss += args.algo_evidence_lower_bound_weight * evidence_lower_bound_loss
                if args.algo_enable_weak_negatives:
                    critic_loss += args.algo_weak_negative_weight * weak_negative_loss
                critic_aux_metrics.update(evidence_metrics)

            if args.algo_use_policy_score_head:
                means, _ = actor.apply(training_state.actor_state.params, transitions.observation)
                policy_action = nn.tanh(means)
                policy_sa_repr = sa_encoder.apply(sa_encoder_params, obs, policy_action)
                policy_evidence_score = -jnp.sqrt(jnp.sum((policy_sa_repr - g_repr) ** 2, axis=-1))
                policy_score = policy_score_head.apply(
                    critic_params["policy_score_head"], policy_sa_repr, g_repr
                )
                policy_score_loss, score_gap_penalty, policy_metrics = compute_policy_score_auxiliary_loss(
                    policy_score,
                    policy_evidence_score,
                    args,
                )
                critic_loss += args.algo_policy_score_weight * policy_score_loss
                critic_loss += args.algo_score_gap_penalty_weight * score_gap_penalty
                critic_aux_metrics.update(policy_metrics)

            if args.algo_enable_online_calibration:
                calibration_obs = calibration_data["observation"]
                calibration_mask = calibration_data["mask"]
                calibration_success = calibration_data["success"]
                calibration_state = calibration_obs[:, :args.obs_dim]
                calibration_goal = calibration_obs[:, args.obs_dim:]
                calibration_means, _ = actor.apply(training_state.actor_state.params, calibration_obs)
                calibration_action = nn.tanh(calibration_means)
                calibration_sa_repr = sa_encoder.apply(sa_encoder_params, calibration_state, calibration_action)
                calibration_g_repr = g_encoder.apply(g_encoder_params, calibration_goal)
                calibration_evidence_score = -jnp.sqrt(
                    jnp.sum((calibration_sa_repr - calibration_g_repr) ** 2, axis=-1)
                )
                calibration_policy_score = policy_score_head.apply(
                    critic_params["policy_score_head"], calibration_sa_repr, calibration_g_repr
                )
                calibration_loss, calibration_metrics = compute_calibration_policy_loss(
                    calibration_policy_score,
                    calibration_evidence_score,
                    calibration_success,
                    calibration_mask,
                    args,
                )
                critic_loss += args.algo_calibration_loss_weight * calibration_loss
                critic_aux_metrics.update(calibration_metrics)

            critic_aux_metrics["total_critic_loss"] = critic_loss

            I, correct, logits_pos, logits_neg = jnp.zeros(1), jnp.zeros(1), jnp.zeros(1), jnp.zeros(1)
                

            return critic_loss, (logsumexp, I, correct, logits_pos, logits_neg, critic_aux_metrics)
            
        (loss, (logsumexp, I, correct, logits_pos, logits_neg, critic_aux_metrics)), grad = jax.value_and_grad(critic_loss, has_aux=True)(training_state.critic_state.params, transitions, key)
        new_critic_state = training_state.critic_state.apply_gradients(grads=grad)
        training_state = training_state.replace(critic_state = new_critic_state)

        metrics = {
            "categorical_accuracy": jnp.mean(correct),
            "logits_pos": logits_pos,
            "logits_neg": logits_neg,
            "logsumexp": logsumexp.mean(),
            "critic_loss": loss,
        }
        if (
            args.algo_enable_evidence_lower_bound
            or args.algo_enable_weak_negatives
            or args.algo_use_policy_score_head
            or args.algo_enable_extra_diagnostics
        ):
            metrics.update(critic_aux_metrics)

        return training_state, metrics
    
    @jax.jit
    def sgd_step(carry, transitions):
        training_state, key, calibration_data = carry
        key, critic_key, actor_key, = jax.random.split(key, 3)

        training_state, actor_metrics = update_actor_and_alpha(transitions, training_state, actor_key)

        training_state, critic_metrics = update_critic(transitions, training_state, critic_key, calibration_data)

        training_state = training_state.replace(gradient_steps = training_state.gradient_steps + 1)

        metrics = {}
        metrics.update(actor_metrics)
        metrics.update(critic_metrics)
        
        return (training_state, key, calibration_data,), metrics

    @jax.jit
    def training_step(training_state, env_state, buffer_state, key, t, calibration_data):
        experience_key1, experience_key2, sampling_key, training_key, sgd_batches_key = jax.random.split(key, 5)
        
        # update buffer
        env_state, buffer_state = get_experience(
            training_state,
            env_state,
            buffer_state,
            experience_key1,
        )

        training_state = training_state.replace(
            env_steps=training_state.env_steps + args.env_steps_per_actor_step,
        )
            
        transitions_list = []
        for _ in range(args.num_episodes_per_env):
            buffer_state, new_transitions = replay_buffer.sample(buffer_state)
            transitions_list.append(new_transitions)

        # Concatenate all sampled transitions
        transitions = jax.tree_util.tree_map(
            lambda *arrays: jnp.concatenate(arrays, axis=0),
            *transitions_list
        )

        # process transitions for training
        batch_keys = jax.random.split(sampling_key, transitions.observation.shape[0])
        if needs_future_horizon(args):
            transitions = jax.vmap(TrajectoryUniformSamplingQueue.flatten_crl_fn_with_horizon, in_axes=(None, 0, 0))(
                (args.gamma, args.obs_dim, args.goal_start_idx, args.goal_end_idx), transitions, batch_keys
            )
        else:
            transitions = jax.vmap(TrajectoryUniformSamplingQueue.flatten_crl_fn, in_axes=(None, 0, 0))(
                (args.gamma, args.obs_dim, args.goal_start_idx, args.goal_end_idx), transitions, batch_keys
            )
        
        transitions = jax.tree_util.tree_map(
            lambda x: jnp.reshape(x, (-1,) + x.shape[2:], order="F"),
            transitions,
        )
        
              
        permutation = jax.random.permutation(experience_key2, len(transitions.observation))
        transitions = jax.tree_util.tree_map(lambda x: x[permutation], transitions)
        
        # I added this code, so as to ensure len(transitions.observation) is divisible by batch_size
        num_full_batches = len(transitions.observation) // args.batch_size
        transitions = jax.tree_util.tree_map(lambda x: x[:num_full_batches * args.batch_size], transitions)
        
        transitions = jax.tree_util.tree_map(
            lambda x: jnp.reshape(x, (-1, args.batch_size) + x.shape[1:]),
            transitions,
        )
        
        if args.use_all_batches == 0:
            num_total_batches = transitions.observation.shape[0]
            selected_indices = jax.random.permutation(
                sgd_batches_key, 
                num_total_batches
            )[:args.num_sgd_batches_per_training_step]
            transitions = jax.tree_util.tree_map(
                lambda x: x[selected_indices], 
                transitions
            )        
        
        # take actor-step worth of training-step
        (training_state, _, _,), metrics = jax.lax.scan(sgd_step, (training_state, training_key, calibration_data), transitions)

        return (training_state, env_state, buffer_state,), metrics

    @jax.jit
    def training_epoch(
        training_state,
        env_state,
        buffer_state,
        key,
        calibration_data,
    ):  
        @jax.jit
        def f(carry, t):
            ts, es, bs, k, cd = carry
            k, train_key = jax.random.split(k, 2)
            (ts, es, bs,), metrics = training_step(ts, es, bs, train_key, t, cd)
            return (ts, es, bs, k, cd), metrics

        (training_state, env_state, buffer_state, key, _), metrics = jax.lax.scan(f, (training_state, env_state, buffer_state, key, calibration_data), jnp.arange(args.num_training_steps_per_epoch * args.training_steps_multiplier))

        
        metrics["buffer_current_size"] = replay_buffer.size(buffer_state)
        return training_state, env_state, buffer_state, metrics

    key, prefill_key = jax.random.split(key, 2)

    training_state, env_state, buffer_state, _ = prefill_replay_buffer(
        training_state, env_state, buffer_state, prefill_key
    )
    

    if args.eval_actor == 0:
        '''Setting up evaluator'''
        evaluator = CrlEvaluator(
            deterministic_actor_step,
            eval_env,
            num_eval_envs=args.num_eval_envs,
            episode_length=args.episode_length,
            key=eval_env_key,
        )
        
    elif args.eval_actor == 1:
        key, eval_actor_key = jax.random.split(key)
        evaluator = CrlEvaluator(
            lambda training_state, env, env_state, extra_fields: actor_step(
                training_state,
                env,
                env_state,
                eval_actor_key,
                extra_fields
            ),
            eval_env,
            num_eval_envs=args.num_eval_envs,
            episode_length=args.episode_length,
            key=eval_env_key,
        )
    
    elif args.eval_actor > 1:
        key, eval_actor_key = jax.random.split(key)
        evaluator = CrlEvaluator(
            # Replace deterministic_actor_step with a partial function of multi_sample_actor_step
            lambda training_state, env, env_state, extra_fields: multi_sample_actor_step(
                training_state, 
                env, 
                env_state, 
                eval_actor_key, 
                args.eval_actor,
                extra_fields
            ),
            eval_env,
            num_eval_envs=args.num_eval_envs,
            episode_length=args.episode_length,
            key=eval_env_key,
        )
    
    calibration_buffer_size = args.algo_calibration_buffer_max_size if args.algo_enable_online_calibration else 1
    calibration_buffer = {
        "observation": np.zeros((calibration_buffer_size, obs_size), dtype=np.float32),
        "success": np.zeros((calibration_buffer_size,), dtype=np.float32),
        "mask": np.zeros((calibration_buffer_size,), dtype=np.float32),
    }
    calibration_insert_position = 0
    calibration_current_size = 0
    calibration_env_steps = 0
    calibration_success_count = 0
    calibration_failure_count = 0
    calibration_event_count = 0
    calibration_last_step = -10**18
    calibration_budget_steps = int(args.total_env_steps * args.algo_calibration_budget_ratio) if args.algo_enable_online_calibration else 0

    def calibration_data_for_training():
        return {
            "observation": jnp.asarray(calibration_buffer["observation"]),
            "success": jnp.asarray(calibration_buffer["success"]),
            "mask": jnp.asarray(calibration_buffer["mask"]),
        }

    if args.algo_enable_online_calibration:
        key, calibration_env_key = jax.random.split(key)
        calibration_env = make_env(args.env_id)
        calibration_env = envs.training.wrap(
            calibration_env,
            episode_length=args.episode_length,
        )
        calibration_env.step = jax.jit(calibration_env.step)

        @jax.jit
        def score_calibration_candidates(training_state, candidate_obs):
            candidate_state = candidate_obs[:, :args.obs_dim]
            candidate_goal = candidate_obs[:, args.obs_dim:]
            means, _ = actor.apply(training_state.actor_state.params, candidate_obs)
            candidate_action = nn.tanh(means)
            candidate_sa_repr = sa_encoder.apply(training_state.critic_state.params["sa_encoder"], candidate_state, candidate_action)
            candidate_g_repr = g_encoder.apply(training_state.critic_state.params["g_encoder"], candidate_goal)
            evidence_score = -jnp.sqrt(jnp.sum((candidate_sa_repr - candidate_g_repr) ** 2, axis=-1))
            policy_score = policy_score_head.apply(
                training_state.critic_state.params["policy_score_head"],
                candidate_sa_repr,
                candidate_g_repr,
            )
            distance = jnp.sqrt(
                jnp.sum(
                    (
                        candidate_state[:, args.goal_start_idx : args.goal_end_idx]
                        - candidate_goal
                    ) ** 2,
                    axis=-1,
                )
                + 1e-8
            )
            return evidence_score, policy_score, distance

        @jax.jit
        def calibration_rollout(training_state, calibration_state):
            def step_fn(carry, unused):
                del unused
                current_state = carry
                means, _ = actor.apply(training_state.actor_state.params, current_state.obs)
                actions = nn.tanh(means)
                next_state = calibration_env.step(current_state, actions)
                if "success" in next_state.info:
                    success = next_state.info["success"].astype(jnp.float32)
                else:
                    success = (next_state.reward > 0).astype(jnp.float32)
                return next_state, success

            final_state, success_seq = jax.lax.scan(
                step_fn,
                calibration_state,
                (),
                length=args.algo_calibration_rollout_horizon,
            )
            success_any = jnp.max(success_seq, axis=0)
            return success_any, final_state.reward

        def take_first_axis(tree, idx, candidate_count):
            def take_leaf(x):
                if hasattr(x, "shape") and len(x.shape) > 0 and x.shape[0] == candidate_count:
                    return jnp.take(x, idx, axis=0)
                return x
            return jax.tree_util.tree_map(take_leaf, tree)

        def run_calibration_event(training_state, event_key):
            candidate_count = max(args.algo_calibration_num_probes * 4, args.algo_calibration_num_probes)
            reset_keys = jax.random.split(event_key, candidate_count)
            candidate_state = jax.jit(calibration_env.reset)(reset_keys)
            evidence_score, policy_score, distance = score_calibration_candidates(
                training_state,
                candidate_state.obs,
            )
            score_gap = evidence_score - policy_score
            if args.algo_calibration_target_selector == "random_control":
                selected_idx = jax.random.permutation(event_key, candidate_count)[: args.algo_calibration_num_probes]
            elif args.algo_calibration_target_selector == "uncertainty":
                selected_idx = jnp.argsort(-jnp.abs(score_gap))[: args.algo_calibration_num_probes]
            elif args.algo_calibration_target_selector == "high_evidence_low_policy":
                selected_idx = jnp.argsort(-(evidence_score - policy_score))[: args.algo_calibration_num_probes]
            else:
                selected_idx = jnp.argsort(-score_gap)[: args.algo_calibration_num_probes]
            probe_state = take_first_axis(candidate_state, selected_idx, candidate_count)
            success_any, final_reward = calibration_rollout(training_state, probe_state)
            del final_reward
            selected_evidence = jnp.take(evidence_score, selected_idx, axis=0)
            selected_policy = jnp.take(policy_score, selected_idx, axis=0)
            selected_gap = jnp.take(score_gap, selected_idx, axis=0)
            selected_distance = jnp.take(distance, selected_idx, axis=0)
            metrics = {
                "calibration_event_success_rate_mean": jnp.mean(success_any),
                "calibration_event_success_rate_max": jnp.max(success_any),
                "calibration_event_final_distance_mean": jnp.mean(selected_distance),
                "calibration_event_final_distance_min": jnp.min(selected_distance),
                "calibration_event_selected_score_gap_mean": jnp.mean(selected_gap),
                "calibration_event_selected_evidence_score_mean": jnp.mean(selected_evidence),
                "calibration_event_selected_policy_score_mean": jnp.mean(selected_policy),
            }
            return probe_state.obs, success_any, metrics
    else:
        calibration_env_key = None


    training_walltime = 0
    print('starting training....', flush=True)
    start_time = time.time() 
    for ne in range(args.num_epochs):
        
        t = time.time()

        calibration_event_metrics = {}
        if args.algo_enable_online_calibration:
            completed_env_steps = int(training_state.env_steps.item()) + calibration_env_steps
            event_env_steps = args.algo_calibration_rollout_horizon * args.algo_calibration_num_probes
            can_spend_budget = calibration_env_steps + event_env_steps <= calibration_budget_steps
            respects_total = completed_env_steps + event_env_steps <= args.total_env_steps
            interval_ready = completed_env_steps - calibration_last_step >= args.algo_calibration_interval_steps
            started = completed_env_steps >= args.algo_calibration_start_step
            if can_spend_budget and respects_total and interval_ready and started:
                key, calibration_event_key = jax.random.split(key)
                calibration_obs, calibration_success, calibration_event_metrics = run_calibration_event(
                    training_state,
                    calibration_event_key,
                )
                calibration_obs_np = np.asarray(calibration_obs)
                calibration_success_np = np.asarray(calibration_success)
                for sample_idx in range(calibration_obs_np.shape[0]):
                    buffer_idx = calibration_insert_position % calibration_buffer_size
                    calibration_buffer["observation"][buffer_idx] = calibration_obs_np[sample_idx]
                    calibration_buffer["success"][buffer_idx] = calibration_success_np[sample_idx]
                    calibration_buffer["mask"][buffer_idx] = 1.0
                    calibration_insert_position += 1
                    calibration_current_size = min(calibration_current_size + 1, calibration_buffer_size)
                calibration_env_steps += event_env_steps
                calibration_success_count += int(calibration_success_np.sum())
                calibration_failure_count += int(calibration_success_np.shape[0] - calibration_success_np.sum())
                calibration_event_count += 1
                calibration_last_step = completed_env_steps

        key, epoch_key = jax.random.split(key)
        training_state, env_state, buffer_state, metrics = training_epoch(
            training_state,
            env_state,
            buffer_state,
            epoch_key,
            calibration_data_for_training(),
        )
        
        metrics = jax.tree_util.tree_map(jnp.mean, metrics)
        metrics = jax.tree_util.tree_map(lambda x: x.block_until_ready(), metrics)

        epoch_training_time = time.time() - t
        training_walltime += epoch_training_time

        sps = (args.env_steps_per_actor_step * args.num_training_steps_per_epoch) / epoch_training_time
        completed_env_steps = training_state.env_steps.item() + calibration_env_steps
        metrics = {
            "training/sps": sps,
            "training/walltime": training_walltime,
            "training/envsteps": completed_env_steps,
            **{f"training/{name}": value for name, value in metrics.items()},
        }
        if args.algo_enable_online_calibration:
            metrics.update({
                "training/regular_env_steps": training_state.env_steps.item(),
                "training/completed_env_steps": completed_env_steps,
                "training/calibration_env_steps": calibration_env_steps,
                "training/calibration_budget_ratio": calibration_env_steps / max(float(args.total_env_steps), 1.0),
                "training/calibration_buffer_size": calibration_current_size,
                "training/calibration_success_count": calibration_success_count,
                "training/calibration_failure_count": calibration_failure_count,
                "training/calibration_event_count": calibration_event_count,
            })
            if calibration_event_metrics:
                metrics.update({f"training/{name}": value for name, value in calibration_event_metrics.items()})

        metrics = evaluator.run_evaluation(training_state, metrics)

        print(f"epoch {ne} out of {args.num_epochs} complete. metrics: {metrics}", flush=True)

        if args.checkpoint:
            if ne < 5 or ne >= args.num_epochs - 5 or ne % 10 == 0:
                # Save current policy and critic params.
                params = (training_state.alpha_state.params, training_state.actor_state.params, training_state.critic_state.params)
                path = f"{save_path}/step_{int(training_state.env_steps)}.pkl"
                save_params(path, params)
        
        if args.track:
            wandb.log(metrics, step=ne)

            if args.wandb_mode == 'offline':
                trigger_sync()
        
        hours_passed = (time.time() - start_time) / 3600
        print(f"Time elapsed: {hours_passed:.3f} hours", flush=True)

    
    if args.checkpoint:
        # Save current policy and critic params.
        params = (training_state.alpha_state.params, training_state.actor_state.params, training_state.critic_state.params)
        path = f"{save_path}/final.pkl"
        save_params(path, params)
        
    # After training is complete, render the final policy
    if args.capture_vis:
        def render_policy(training_state, save_path):
            """Renders the policy and saves it as an HTML file."""
            @jax.jit
            def policy_step(env_state, actor_params):
                means, _ = actor.apply(actor_params, env_state.obs)
                actions = nn.tanh(means)
                next_state = env.step(env_state, actions)
                return next_state, env_state 
            
            rollout_states = []
            for i in range(args.num_render):
                env = make_env(args.eval_env_id)
                
                rng = jax.random.PRNGKey(seed=i+1)
                env_state = jax.jit(env.reset)(rng)
                
                for _ in range(args.vis_length):
                    env_state, current_state = policy_step(env_state, training_state.actor_state.params)
                    rollout_states.append(current_state.pipeline_state)
            
            # Render and save
            html_string = html.render(env.sys, rollout_states)
            render_path = f"{save_path}/vis.html"
            with open(render_path, "w") as f:
                f.write(html_string)
            wandb.log({"vis": wandb.Html(html_string)})
            
        print("Rendering final policy...", flush=True)
        try:
            render_policy(training_state, save_path)
        except Exception as e:
            print(f"Error rendering final policy: {e}", flush=True)
        
    #After training is complete, save the Args
    if args.checkpoint:
        with open(f"{save_path}/args.pkl", 'wb') as f:
            pickle.dump(args, f)
        print(f"Saved args to {save_path}/args.pkl", flush=True)
        
    #After training is complete, save the replay buffer (if save_buffer is 1, this takes a lot of memory)
    if args.checkpoint:
        if args.save_buffer:
            print("Saving final buffer_state and buffer data (everything needed to recreate replay_buffer)...", flush=True)
            try:
                buffer_path = f"{save_path}/final_buffer.pkl"
                buffer_data = {
                    'buffer_state': buffer_state,
                    'max_replay_size': args.max_replay_size,
                    'batch_size': args.batch_size,
                    'num_envs': args.num_envs,
                    'episode_length': args.episode_length,
                }
                with open(buffer_path, 'wb') as f:
                    pickle.dump(buffer_data, f)
                print(f"Saved replay_buffer to {buffer_path}", flush=True)
            except Exception as e:
                print(f"Error saving final replay buffer: {e}", flush=True)
