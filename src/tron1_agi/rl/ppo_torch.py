"""PyTorch PPO trainer for TRON1 wheel-legged locomotion with self-contained ONNX export.

Exports an ONNX graph that bakes observation normalization and action clipping inside
the forward pass so deployment requires zero external preprocessing state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from tron1_agi.sim.tron1_env import EnvConfig, Tron1LocomotionEnv


class RunningMeanStd:
    """Welford online running mean/variance tracker for observation normalization."""

    def __init__(self, shape: Tuple[int, ...], eps: float = 1e-4) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = float(eps)

    def update(self, batch: np.ndarray) -> None:
        arr = np.asarray(batch, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        batch_mean = np.mean(arr, axis=0)
        batch_var = np.var(arr, axis=0)
        batch_count = float(arr.shape[0])

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta ** 2) * self.count * batch_count / tot_count
        self.mean = new_mean
        self.var = m2 / tot_count
        self.count = tot_count

    def normalize(self, obs: np.ndarray, clip: float = 10.0) -> np.ndarray:
        normed = (obs - self.mean.astype(np.float32)) / np.sqrt(self.var.astype(np.float32) + 1e-8)
        return np.clip(normed, -clip, clip).astype(np.float32)


def _orthogonal_init(layer: nn.Linear, gain: float) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dims: Sequence[int] = (128, 128)) -> None:
        super().__init__()
        actor_layers: List[nn.Module] = []
        critic_layers: List[nn.Module] = []
        in_dim = obs_dim
        for h in hidden_dims:
            actor_layers.extend([_orthogonal_init(nn.Linear(in_dim, h), np.sqrt(2.0)), nn.ELU()])
            critic_layers.extend([_orthogonal_init(nn.Linear(in_dim, h), np.sqrt(2.0)), nn.ELU()])
            in_dim = h
        self.actor_net = nn.Sequential(*actor_layers)
        self.critic_net = nn.Sequential(*critic_layers)
        self.actor_mean = _orthogonal_init(nn.Linear(in_dim, act_dim), 0.01)
        self.actor_logstd = nn.Parameter(torch.full((act_dim,), -1.6))
        self.critic_head = _orthogonal_init(nn.Linear(in_dim, 1), 1.0)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean = torch.tanh(self.actor_mean(self.actor_net(obs)))
        value = self.critic_head(self.critic_net(obs)).squeeze(-1)
        return mean, value

    def get_action_and_value(
        self, obs: torch.Tensor, action: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, value = self.forward(obs)
        std = torch.exp(torch.clamp(self.actor_logstd, -2.5, 0.5))
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        logprob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return action, logprob, entropy, value


class DeployableActor(nn.Module):
    """Self-contained inference wrapper baking observation normalization into ONNX."""

    def __init__(self, policy: ActorCritic, obs_mean: np.ndarray, obs_std: np.ndarray) -> None:
        super().__init__()
        self.actor_net = policy.actor_net
        self.actor_mean = policy.actor_mean
        self.register_buffer("obs_mean", torch.from_numpy(obs_mean.astype(np.float32)))
        self.register_buffer("obs_std", torch.from_numpy(obs_std.astype(np.float32)))

    def forward(self, raw_obs: torch.Tensor) -> torch.Tensor:
        normed = torch.clamp((raw_obs - self.obs_mean) / self.obs_std, -10.0, 10.0)
        return torch.tanh(self.actor_mean(self.actor_net(normed)))


@dataclass
class PPOConfig:
    seed: int = 42
    device: str = "auto"  # "auto" | "mps" | "cuda" | "cpu"
    total_timesteps: int = 24576
    rollout_steps: int = 1024
    num_epochs: int = 6
    minibatch_size: int = 128
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    learning_rate: float = 3e-4
    value_coef: float = 0.5
    entropy_coef: float = 0.001
    max_grad_norm: float = 0.5
    target_kl: float = 0.025
    hidden_dims: List[int] = field(default_factory=lambda: [128, 128])


def resolve_torch_device(preferred: str = "auto") -> torch.device:
    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def evaluate_locomotion_policy(
    policy_fn,
    env_cfg: EnvConfig,
    num_episodes: int = 10,
    seed: int = 1000,
    with_pushes: bool = True,
) -> Dict[str, float]:
    """Evaluate locomotion policy on velocity tracking RMSE, survival rate, and push recovery."""
    eval_cfg = EnvConfig(**env_cfg.__dict__)
    eval_cfg.domain_randomization = with_pushes
    eval_cfg.curriculum_level = 2 if with_pushes else 1
    env = Tron1LocomotionEnv(eval_cfg, seed=seed)

    ep_rewards: List[float] = []
    ep_lengths: List[int] = []
    vx_sq_errs: List[float] = []
    wz_sq_errs: List[float] = []
    survived_eps = 0
    pushes_applied = 0
    pushes_survived = 0

    test_commands = [
        [0.0, 0.0, 0.76],
        [0.4, 0.0, 0.76],
        [0.6, 0.0, 0.76],
        [-0.3, 0.0, 0.76],
        [0.35, 0.45, 0.76],
        [0.35, -0.45, 0.76],
        [0.5, 0.25, 0.72],
        [0.2, -0.35, 0.78],
        [0.0, 0.5, 0.76],
        [0.45, 0.0, 0.74],
    ]

    for ep in range(num_episodes):
        cmd = np.array(test_commands[ep % len(test_commands)], dtype=np.float32)
        obs, _ = env.reset(seed=seed + ep, options={"command": cmd})
        ep_r = 0.0
        steps = 0
        fallen = False
        while True:
            act = policy_fn(obs)
            obs, r, term, trunc, info = env.step(act)
            ep_r += float(r)
            steps += 1
            vx_sq_errs.append((info["vx_body"] - float(cmd[0])) ** 2)
            wz_sq_errs.append((info["wz"] - float(cmd[1])) ** 2)
            if term or trunc:
                fallen = bool(info["fallen"])
                pushes_applied += int(info["pushes_applied"])
                pushes_survived += int(info["pushes_survived"])
                break
        ep_rewards.append(ep_r)
        ep_lengths.append(steps)
        if not fallen:
            survived_eps += 1

    return {
        "episodes": int(num_episodes),
        "mean_reward": round(float(np.mean(ep_rewards)), 2),
        "std_reward": round(float(np.std(ep_rewards)), 2),
        "mean_episode_steps": round(float(np.mean(ep_lengths)), 1),
        "survival_rate": round(survived_eps / max(1, num_episodes), 4),
        "vx_tracking_rmse_mps": round(float(np.sqrt(np.mean(vx_sq_errs))), 4),
        "wz_tracking_rmse_radps": round(float(np.sqrt(np.mean(wz_sq_errs))), 4),
        "pushes_applied": int(pushes_applied),
        "push_survival_rate": round(pushes_survived / max(1, pushes_applied), 4) if pushes_applied > 0 else 1.0,
    }


def export_policy_onnx(
    policy: ActorCritic,
    obs_rms: RunningMeanStd,
    output_path: str | Path,
    obs_dim: int = 34,
) -> Path:
    """Export normalized actor policy to a standalone ONNX file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    policy.eval()
    obs_std = np.sqrt(obs_rms.var + 1e-8)
    deploy_actor = DeployableActor(policy, obs_rms.mean, obs_std).cpu().eval()
    dummy = torch.zeros((1, obs_dim), dtype=torch.float32)

    torch.onnx.export(
        deploy_actor,
        dummy,
        str(out),
        export_params=True,
        opset_version=18,
        input_names=["obs"],
        output_names=["action"],
        dynamic_shapes={"raw_obs": {0: torch.export.Dim.AUTO}},
    )
    return out


def train_ppo_torch(
    ppo_cfg: Optional[PPOConfig] = None,
    env_cfg: Optional[EnvConfig] = None,
    onnx_output_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Train TRON1 wheel-legged locomotion PPO policy and return training/eval metrics."""
    cfg = ppo_cfg or PPOConfig()
    ecfg = env_cfg or EnvConfig(curriculum_level=0, domain_randomization=True)

    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = resolve_torch_device(cfg.device)
    t_train0 = time.perf_counter()
    update_time_s = 0.0

    env = Tron1LocomotionEnv(ecfg, seed=cfg.seed)
    obs_dim = env.obs_dim
    act_dim = env.act_dim

    # Baseline evaluation (zero residual = pure LQR/PD controller)
    baseline_eval = evaluate_locomotion_policy(
        lambda _o: np.zeros(act_dim, dtype=np.float32),
        ecfg,
        num_episodes=10,
        seed=2026,
        with_pushes=True,
    )

    policy = ActorCritic(obs_dim, act_dim, hidden_dims=cfg.hidden_dims).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.learning_rate, eps=1e-5)
    obs_rms = RunningMeanStd((obs_dim,))

    num_updates = max(1, cfg.total_timesteps // cfg.rollout_steps)
    obs_buf = np.zeros((cfg.rollout_steps, obs_dim), dtype=np.float32)
    act_buf = np.zeros((cfg.rollout_steps, act_dim), dtype=np.float32)
    logp_buf = np.zeros(cfg.rollout_steps, dtype=np.float32)
    rew_buf = np.zeros(cfg.rollout_steps, dtype=np.float32)
    done_buf = np.zeros(cfg.rollout_steps, dtype=np.float32)
    val_buf = np.zeros(cfg.rollout_steps, dtype=np.float32)

    history: List[Dict[str, float]] = []
    obs, _ = env.reset(seed=cfg.seed)
    obs_rms.update(obs)
    best_eval_reward = -1e9
    best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
    best_rms_mean = obs_rms.mean.copy()
    best_rms_var = obs_rms.var.copy()

    for update in range(1, num_updates + 1):
        # Progressive curriculum: Level 0 -> Level 1 -> Level 2
        frac = update / float(num_updates)
        if frac < 0.30:
            env.set_curriculum_level(0)
        elif frac < 0.65:
            env.set_curriculum_level(1)
        else:
            env.set_curriculum_level(2)

        # Linear LR annealing
        lr_now = cfg.learning_rate * (1.0 - 0.7 * frac)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        ep_rews: List[float] = []
        ep_vx_errs: List[float] = []
        cur_ep_r = 0.0

        for step in range(cfg.rollout_steps):
            obs_norm = obs_rms.normalize(obs)
            obs_buf[step] = obs_norm
            with torch.no_grad():
                o_t = torch.from_numpy(obs_norm).unsqueeze(0).to(device)
                act_t, logp_t, _ent, val_t = policy.get_action_and_value(o_t)
            act_np = act_t.squeeze(0).cpu().numpy()
            act_clipped = np.clip(act_np, -1.0, 1.0)

            next_obs, reward, term, trunc, info = env.step(act_clipped)
            done = bool(term or trunc)

            act_buf[step] = act_np
            logp_buf[step] = float(logp_t.item())
            rew_buf[step] = float(reward)
            done_buf[step] = float(done)
            val_buf[step] = float(val_t.item())
            cur_ep_r += float(reward)
            if "vx_err" in info.get("reward_terms", {}):
                ep_vx_errs.append(float(info["reward_terms"]["vx_err"]))

            obs = next_obs
            obs_rms.update(obs)
            if done:
                ep_rews.append(cur_ep_r)
                cur_ep_r = 0.0
                obs, _ = env.reset()
                obs_rms.update(obs)

        # Compute GAE
        with torch.no_grad():
            last_val = float(
                policy(torch.from_numpy(obs_rms.normalize(obs)).unsqueeze(0).to(device))[1].item()
            )
        adv_buf = np.zeros(cfg.rollout_steps, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(cfg.rollout_steps)):
            next_non_terminal = 1.0 - done_buf[t]
            next_val = last_val if t == cfg.rollout_steps - 1 else val_buf[t + 1]
            delta = rew_buf[t] + cfg.gamma * next_val * next_non_terminal - val_buf[t]
            last_gae = delta + cfg.gamma * cfg.gae_lambda * next_non_terminal * last_gae
            adv_buf[t] = last_gae
        ret_buf = adv_buf + val_buf

        # PPO epochs
        b_obs = torch.from_numpy(obs_buf).to(device)
        b_act = torch.from_numpy(act_buf).to(device)
        b_logp = torch.from_numpy(logp_buf).to(device)
        b_adv = torch.from_numpy(adv_buf).to(device)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        b_ret = torch.from_numpy(ret_buf).to(device)

        inds = np.arange(cfg.rollout_steps)
        last_approx_kl = 0.0
        last_pg_loss = 0.0
        last_v_loss = 0.0
        t_upd0 = time.perf_counter()
        for _epoch in range(cfg.num_epochs):
            np.random.shuffle(inds)
            for start in range(0, cfg.rollout_steps, cfg.minibatch_size):
                mb = inds[start : start + cfg.minibatch_size]
                _, new_logp, entropy, new_val = policy.get_action_and_value(b_obs[mb], b_act[mb])
                log_ratio = new_logp - b_logp[mb]
                ratio = torch.exp(log_ratio)
                with torch.no_grad():
                    last_approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())

                pg1 = -b_adv[mb] * ratio
                pg2 = -b_adv[mb] * torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                loss = pg_loss + cfg.value_coef * v_loss - cfg.entropy_coef * entropy.mean()

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
                optimizer.step()
                last_pg_loss = float(pg_loss.item())
                last_v_loss = float(v_loss.item())
            if cfg.target_kl > 0 and last_approx_kl > 1.5 * cfg.target_kl:
                break
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        update_time_s += time.perf_counter() - t_upd0

        history.append(
            {
                "update": int(update),
                "timesteps": int(update * cfg.rollout_steps),
                "curriculum_level": int(env._curriculum_level),
                "mean_step_reward": round(float(np.mean(rew_buf)), 4),
                "mean_ep_reward": round(float(np.mean(ep_rews)), 2) if ep_rews else round(float(np.sum(rew_buf)), 2),
                "mean_abs_vx_err": round(float(np.mean(ep_vx_errs)), 4) if ep_vx_errs else 0.0,
                "approx_kl": round(last_approx_kl, 5),
                "pg_loss": round(last_pg_loss, 5),
                "v_loss": round(last_v_loss, 4),
            }
        )

        # Periodic validation checkpointing (best residual policy selection)
        if update % max(4, num_updates // 6) == 0 or update == num_updates:
            policy.eval()

            def _val_act(raw_o: np.ndarray) -> np.ndarray:
                with torch.no_grad():
                    o_n = obs_rms.normalize(raw_o)
                    m_out, _ = policy(torch.from_numpy(o_n).unsqueeze(0).to(device))
                    return np.clip(m_out.squeeze(0).cpu().numpy(), -1.0, 1.0)

            val_res = evaluate_locomotion_policy(_val_act, ecfg, num_episodes=4, seed=3030, with_pushes=True)
            if val_res["mean_reward"] > best_eval_reward:
                best_eval_reward = val_res["mean_reward"]
                best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
                best_rms_mean = obs_rms.mean.copy()
                best_rms_var = obs_rms.var.copy()
            policy.train()

    # Restore best validated residual checkpoint before final eval & ONNX export
    policy.load_state_dict(best_state)
    obs_rms.mean = best_rms_mean
    obs_rms.var = best_rms_var
    policy.eval()

    def det_policy(raw_obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            o_n = obs_rms.normalize(raw_obs)
            mean, _ = policy(torch.from_numpy(o_n).unsqueeze(0).to(device))
            return np.clip(mean.squeeze(0).cpu().numpy(), -1.0, 1.0)

    ppo_eval = evaluate_locomotion_policy(
        det_policy,
        ecfg,
        num_episodes=10,
        seed=2026,
        with_pushes=True,
    )

    exported_path: Optional[str] = None
    if onnx_output_path is not None:
        exported = export_policy_onnx(policy.cpu(), obs_rms, onnx_output_path, obs_dim=obs_dim)
        exported_path = str(exported)

    total_wall_s = max(time.perf_counter() - t_train0, 1e-6)
    return {
        "device": str(device),
        "total_timesteps": int(num_updates * cfg.rollout_steps),
        "wall_clock_seconds": round(total_wall_s, 2),
        "ppo_update_seconds": round(update_time_s, 3),
        "effective_steps_per_sec": round((num_updates * cfg.rollout_steps) / total_wall_s, 1),
        "baseline_lqr_eval": baseline_eval,
        "ppo_eval": ppo_eval,
        "onnx_path": exported_path,
        "history": history,
    }
