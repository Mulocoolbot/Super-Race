from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize
from torch.utils.data import DataLoader, TensorDataset

import super_race_py

torch.set_num_threads(4)


class WallTimeStopCallback(BaseCallback):
    """Stops PPO training cleanly once the chunk wall-clock budget is reached."""

    def __init__(self, max_wall_minutes: float) -> None:
        super().__init__(verbose=0)
        self.max_wall_sec = max(10.0, float(max_wall_minutes) * 60.0)
        self.start_time = 0.0
        self.stopped_by_wall = False

    def _on_training_start(self) -> None:
        self.start_time = time.monotonic()

    def _on_step(self) -> bool:
        if (time.monotonic() - self.start_time) >= self.max_wall_sec:
            self.stopped_by_wall = True
            return False
        return True


def stage_hyperparams(stage: int) -> dict[str, Any]:
    if stage == 3:
        return {
            "learning_rate": 5e-5,
            "ent_coef": 0.0005,
        }
    return {
        "learning_rate": 1e-4,
        "ent_coef": 0.002,
    }


def relative_obs_warmup_actions(obs: np.ndarray) -> np.ndarray:
    """Pure relative-observation kinematics controller (zero world coords/waypoints)
    used exclusively to warm-start the PPO actor before 3-stage RL fine-tuning."""
    k_near = obs[:, 11] * 0.05
    k_mid = obs[:, 12] * 0.05
    k_far = obs[:, 13] * 0.05
    spd = obs[:, 14] * 105.0
    slip = obs[:, 15] * 0.5
    lat = obs[:, 16]
    hdg = obs[:, 17] * np.pi
    wet = obs[:, 21]
    z_agg = obs[:, 26]
    z_tyre = obs[:, 27]
    z_wet = obs[:, 28]
    z_brk = obs[:, 29]

    steer = np.clip(-2.2 * hdg + 0.55 * lat, -1.0, 1.0)
    wet_penalty = 0.42 - 0.14 * z_wet
    grip = np.clip(1.0 - wet_penalty * wet, 0.45, 1.0)
    style_pace = 1.0 + 0.18 * (z_agg - 0.5) - 0.14 * (z_tyre - 0.5)
    a_lat = 9.5 * grip * style_pace
    a_brk = (17.5 + 3.5 * (z_brk - 0.5)) * grip
    v_near = np.sqrt(a_lat / np.maximum(np.abs(k_near), 1e-4))
    v_mid = np.sqrt(a_lat / np.maximum(np.abs(k_mid), 1e-4) + 2.0 * a_brk * 50.0)
    v_far = np.sqrt(a_lat / np.maximum(np.abs(k_far), 1e-4) + 2.0 * a_brk * 115.0)
    v_cap = 86.0 + 10.0 * z_agg - 4.0 * z_tyre
    v_tgt = np.minimum(v_cap, np.minimum(v_near, np.minimum(v_mid, v_far)))
    v_tgt = np.where((np.abs(hdg) > 0.18) | (np.abs(lat) > 0.65), np.minimum(v_tgt, 22.0), v_tgt)

    err = v_tgt - spd
    t_cap = np.clip(1.0 - 0.55 * np.abs(steer), 0.35, 1.0) * np.clip(
        1.0 - np.abs(slip) / 0.25, 0.25, 1.0
    )
    b_cap = np.clip(0.85 * grip * (1.0 - 0.65 * np.abs(steer)), 0.15, 0.85)
    thr = np.where(err >= 0.0, np.clip(0.25 + 0.16 * err, 0.0, t_cap), 0.0)
    brk = np.where(err < 0.0, np.clip(-0.16 * err, 0.0, b_cap), 0.0)
    drs = np.where((obs[:, 22] > 0.5) & (brk < 0.05) & (np.abs(hdg) < 0.08), 1.0, 0.0)
    return np.stack([thr, brk, steer, drs], axis=1).astype(np.float32)


def warmstart_ppo_actor(
    model: PPO,
    env: VecNormalize,
    track_path: str,
    total_samples: int = 32_000,
    epochs: int = 25,
    seed: int = 2026,
) -> float:
    """Warm-starts actor MLP & VecNormalize.obs_rms from pure relative-observation rollouts."""
    num_envs = 8
    ticks = max(250, total_samples // num_envs)
    bridge = super_race_py.BatchSimEnv(track_path, num_envs=num_envs, stage=2, seed=seed)
    obs = bridge.reset(seed=seed)

    xs = []
    ys = []
    for _ in range(ticks):
        act = relative_obs_warmup_actions(obs)
        xs.append(obs.copy())
        ys.append(act.copy())
        obs, _, _, _, _ = bridge.step(act)

    x_raw = np.concatenate(xs, axis=0).astype(np.float32)
    y_tgt = np.concatenate(ys, axis=0).astype(np.float32)

    # Seed VecNormalize running stats so Stage 1 starts with properly scaled observations.
    env.obs_rms.update(x_raw)
    mean = np.asarray(env.obs_rms.mean, dtype=np.float32)
    std = np.sqrt(np.asarray(env.obs_rms.var, dtype=np.float32) + float(env.epsilon))
    x_norm = np.clip((x_raw - mean) / np.maximum(std, 1e-6), -env.clip_obs, env.clip_obs).astype(
        np.float32
    )

    policy = model.policy
    policy.train()
    params = list(policy.mlp_extractor.policy_net.parameters()) + list(
        policy.action_net.parameters()
    )
    opt = torch.optim.Adam(params, lr=3e-3)
    loss_fn = nn.MSELoss()
    ds = TensorDataset(torch.from_numpy(x_norm), torch.from_numpy(y_tgt))
    loader = DataLoader(ds, batch_size=256, shuffle=True)

    final_mse = 0.0
    for _ in range(epochs):
        total_loss = 0.0
        n = 0
        for bx, by in loader:
            opt.zero_grad()
            latent = policy.mlp_extractor.policy_net(bx)
            pred = policy.action_net(latent)
            loss = loss_fn(pred, by)
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * len(bx)
            n += len(bx)
        final_mse = total_loss / max(1, n)
    return final_mse


def create_ppo_model(
    env: VecNormalize,
    stage: int,
    seed: int = 2026,
    warmstart: bool = False,
    track_path: str | None = None,
) -> PPO:
    hp = stage_hyperparams(stage)
    n_steps = 256 if stage == 3 else 512
    total_rollout = n_steps * env.num_envs
    batch_size = min(512, total_rollout)
    while batch_size > 64 and (total_rollout % batch_size) != 0:
        batch_size //= 2

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=hp["learning_rate"],
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=4,
        gamma=0.995,
        gae_lambda=0.95,
        clip_range=0.15,
        ent_coef=hp["ent_coef"],
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs={
            "net_arch": {"pi": [128, 128], "vf": [128, 128]},
            "activation_fn": nn.Tanh,
            "log_std_init": -1.8,
        },
        seed=seed,
        device="cpu",
        verbose=0,
    )

    if stage == 1 and warmstart and track_path is not None:
        bc_mse = warmstart_ppo_actor(model, env, track_path=track_path, seed=seed)
        print(f"BC warm-start complete: mse={bc_mse:.5f}")
    elif stage == 1:
        with torch.no_grad():
            bias = torch.tensor([0.65, 0.0, 0.0, 0.5], dtype=torch.float32)
            model.policy.action_net.bias.copy_(bias)
    return model


def load_or_transfer_ppo(
    checkpoint_path: str,
    env: VecNormalize,
    stage: int,
) -> PPO:
    hp = stage_hyperparams(stage)
    model = PPO.load(
        checkpoint_path,
        env=env,
        device="cpu",
        custom_objects={
            "learning_rate": hp["learning_rate"],
            "ent_coef": hp["ent_coef"],
        },
    )
    model.learning_rate = hp["learning_rate"]
    model.ent_coef = hp["ent_coef"]
    if hasattr(model, "lr_schedule"):
        from stable_baselines3.common.utils import get_schedule_fn

        model.lr_schedule = get_schedule_fn(hp["learning_rate"])
    return model
