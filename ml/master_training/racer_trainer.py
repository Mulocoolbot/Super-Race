from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

import super_race_py

OBS_DIM = int(super_race_py.OBS_DIM)
ACT_DIM = int(super_race_py.ACT_DIM)


class ActorCriticMlp(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, hidden_dim: int = 128, act_dim: int = ACT_DIM) -> None:
        super().__init__()
        self.policy_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.action_net = nn.Linear(hidden_dim, act_dim)
        self.value_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.6, dtype=torch.float32))

    def forward_actor(self, x: torch.Tensor) -> torch.Tensor:
        return self.action_net(self.policy_net(x))

    def forward_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.value_net(x).squeeze(-1)


@dataclass
class StateMaskedGoldenAnchor:
    beta0: float = 0.08
    cosine_ramp_m: float = 60.0
    local_unfreeze_sec: float = 3.5
    anchor_obs: Optional[np.ndarray] = None
    anchor_actions: Optional[np.ndarray] = None
    anchor_sectors: Optional[np.ndarray] = None
    evicted_mask: Dict[int, float] = field(default_factory=dict)

    def update(self, obs: np.ndarray, actions: np.ndarray, sectors: np.ndarray) -> None:
        self.anchor_obs = np.asarray(obs, dtype=np.float32).copy()
        self.anchor_actions = np.asarray(actions, dtype=np.float32).copy()
        self.anchor_sectors = np.asarray(sectors, dtype=np.int32).copy()

    def evict_sector_tail(self, sector_id: int, tail_sec: float) -> None:
        self.evicted_mask[int(sector_id)] = max(
            float(tail_sec), self.evicted_mask.get(int(sector_id), 0.0)
        )

    def penalty(self, model: ActorCriticMlp, device: torch.device) -> torch.Tensor:
        if self.anchor_obs is None or self.anchor_actions is None or len(self.anchor_obs) == 0:
            return torch.tensor(0.0, device=device)
        weights = np.ones((len(self.anchor_obs),), dtype=np.float32)
        if self.anchor_sectors is not None and self.evicted_mask:
            for idx, sec in enumerate(self.anchor_sectors):
                evicted_sec = self.evicted_mask.get(int(sec), 0.0)
                if evicted_sec > 0.0:
                    ratio = max(0.0, min(1.0, evicted_sec / max(0.5, self.local_unfreeze_sec * 2.0)))
                    weights[idx] = 0.5 * (1.0 + math.cos(math.pi * ratio))
        obs_t = torch.from_numpy(self.anchor_obs).to(device)
        act_t = torch.from_numpy(self.anchor_actions).to(device)
        w_t = torch.from_numpy(weights).to(device).unsqueeze(-1)
        pred = model.forward_actor(obs_t)
        return self.beta0 * torch.mean(w_t * (pred - act_t) ** 2)


@dataclass
class CrossSectorReProjector:
    local_stall_gens_trigger: int = 2
    evict_tail_sec: float = 4.5
    upstream_reset_sec: float = 7.0
    events: List[Dict[str, Any]] = field(default_factory=list)

    def check_and_reproject(
        self,
        anchor: StateMaskedGoldenAnchor,
        failing_sector: int,
        mu_phys_margin: float,
        local_stall_gens: int,
    ) -> Optional[Dict[str, Any]]:
        if mu_phys_margin >= 0.0 and local_stall_gens < self.local_stall_gens_trigger:
            return None
        upstream_sector = 3 if failing_sector <= 1 else failing_sector - 1
        anchor.evict_sector_tail(upstream_sector, self.evict_tail_sec)
        event = {
            "failing_sector": int(failing_sector),
            "evicted_upstream_sector": int(upstream_sector),
            "evict_tail_sec": float(self.evict_tail_sec),
            "upstream_reset_sec": float(self.upstream_reset_sec),
            "mu_phys_margin": float(mu_phys_margin),
            "local_stall_gens": int(local_stall_gens),
        }
        self.events.append(event)
        return event


def _load_initial_actor_from_json(model: ActorCriticMlp, json_path: Path) -> Tuple[np.ndarray, np.ndarray, float]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    in_mean = np.asarray(data["in_mean"], dtype=np.float32)
    in_std = np.maximum(np.asarray(data["in_std"], dtype=np.float32), 1e-6).astype(np.float32)
    clip_obs = float(data.get("clip_obs", 10.0))
    linears = [m for m in model.policy_net if isinstance(m, nn.Linear)]
    with torch.no_grad():
        for dst, src in zip(linears, data["hidden_layers"]):
            dst.weight.copy_(torch.tensor(src["weights"], dtype=torch.float32))
            dst.bias.copy_(torch.tensor(src["bias"], dtype=torch.float32))
        model.action_net.weight.copy_(torch.tensor(data["output_layer"]["weights"], dtype=torch.float32))
        model.action_net.bias.copy_(torch.tensor(data["output_layer"]["bias"], dtype=torch.float32))
    return in_mean, in_std, clip_obs


def compute_wrapped_progress_delta(prev_s: float, cur_s: float, track_len: float) -> float:
    """Computes signed longitudinal progress across Start/Finish wrap-around."""
    if track_len <= 0.0:
        return 0.0
    delta = float(cur_s) - float(prev_s)
    half = 0.5 * float(track_len)
    if delta < -half:
        delta += float(track_len)
    elif delta > half:
        delta -= float(track_len)
    return delta


class OvertakeCooldownTracker:
    """Prevents overtake-farming oscillations via per-pair cooldown gating."""

    def __init__(self, cooldown_sec: float = 15.0, bonus: float = 0.50) -> None:
        self.cooldown_sec = max(0.0, float(cooldown_sec))
        self.bonus = float(bonus)
        self._last_reward_time: Dict[Tuple[int, int], float] = {}

    def claim_overtake_bonus(self, car_id: int, rival_id: int, race_time_sec: float) -> float:
        key = (int(car_id), int(rival_id))
        last = self._last_reward_time.get(key)
        if last is not None and (float(race_time_sec) - last) < self.cooldown_sec:
            return 0.0
        self._last_reward_time[key] = float(race_time_sec)
        return self.bonus


def _popcount_flags(flags: int | np.ndarray) -> np.ndarray | int:
    if isinstance(flags, np.ndarray):
        arr = flags.astype(np.int64)
        out = np.zeros_like(arr, dtype=np.float32)
        for bit in range(16):
            out += ((arr >> bit) & 1).astype(np.float32)
        return out
    return int(flags).bit_count() if hasattr(int, "bit_count") else bin(int(flags)).count("1")


def compute_hybrid_racer_reward(
    base_reward: np.ndarray,
    raw_actions: np.ndarray,
    shielded_actions: np.ndarray,
    hazard_clean_pass: float | np.ndarray = 0.0,
    hazard_contact: float | np.ndarray = 0.0,
    wounded_pit_completed: float | np.ndarray = 0.0,
    shield_active_flags: int | np.ndarray = 0,
    wall_hits: float | np.ndarray = 0.0,
    car_hits: float | np.ndarray = 0.0,
    overtake_bonus: float | np.ndarray = 0.0,
    shield_lambda: float = 0.65,
    shield_flag_penalty: float = 0.25,
    wall_hit_penalty: float = 6.0,
    car_hit_penalty: float = 4.0,
    hazard_clean_bonus: float = 0.35,
    hazard_contact_penalty: float = -3.5,
    wounded_pit_bonus: float = 2.50,
) -> np.ndarray:
    shield_l2 = np.linalg.norm(raw_actions - shielded_actions, axis=-1)
    flag_bits = _popcount_flags(shield_active_flags)
    shaping = (
        -shield_lambda * shield_l2
        - shield_flag_penalty * flag_bits
        - wall_hit_penalty * wall_hits
        - car_hit_penalty * car_hits
        + overtake_bonus
        + hazard_clean_bonus * hazard_clean_pass
        + hazard_contact_penalty * hazard_contact
        + wounded_pit_bonus * wounded_pit_completed
    )
    return (base_reward + shaping).astype(np.float32)


def export_actor_state_dict(
    model: ActorCriticMlp,
    in_mean: np.ndarray,
    in_std: np.ndarray,
    clip_obs: float,
) -> Dict[str, Any]:
    linears = [m for m in model.policy_net if isinstance(m, nn.Linear)]
    return {
        "model_type": "driver_policy",
        "activation": "tanh",
        "input_dim": int(linears[0].in_features),
        "output_dim": int(model.action_net.out_features),
        "clip_obs": float(clip_obs),
        "in_mean": in_mean.astype(np.float32).tolist(),
        "in_std": np.maximum(in_std.astype(np.float32), 1e-6).tolist(),
        "out_mean": None,
        "out_std": None,
        "hidden_layers": [
            {
                "weights": layer.weight.detach().cpu().numpy().astype(np.float32).tolist(),
                "bias": layer.bias.detach().cpu().numpy().astype(np.float32).tolist(),
            }
            for layer in linears
        ],
        "output_layer": {
            "weights": model.action_net.weight.detach().cpu().numpy().astype(np.float32).tolist(),
            "bias": model.action_net.bias.detach().cpu().numpy().astype(np.float32).tolist(),
        },
    }


def _clamp_actions_np(raw: np.ndarray) -> np.ndarray:
    out = np.empty_like(raw, dtype=np.float32)
    out[:, 0] = np.clip(raw[:, 0], 0.0, 1.0)
    out[:, 1] = np.clip(raw[:, 1], 0.0, 1.0)
    out[:, 2] = np.clip(raw[:, 2], -1.0, 1.0)
    out[:, 3] = np.clip(raw[:, 3], 0.0, 1.0)
    return out


class RacerTrainer:
    def __init__(self, config: Dict[str, Any], assets_dir: Path, device: str = "cpu") -> None:
        self.config = config
        self.assets_dir = Path(assets_dir)
        self.device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
        self.model = ActorCriticMlp().to(self.device)
        self.in_mean = np.zeros((OBS_DIM,), dtype=np.float32)
        self.in_std = np.ones((OBS_DIM,), dtype=np.float32)
        self.clip_obs = 10.0

        anchor_cfg = config.get("coevolution", {}).get("golden_anchor", {})
        self.golden_anchor = StateMaskedGoldenAnchor(
            beta0=float(anchor_cfg.get("beta0", 0.08)),
            cosine_ramp_m=float(anchor_cfg.get("cosine_ramp_m", 60.0)),
            local_unfreeze_sec=float(anchor_cfg.get("local_unfreeze_sec", 3.5)),
        )
        cs_cfg = config.get("coevolution", {}).get("cross_sector_reprojection", {})
        self.reprojector = CrossSectorReProjector(
            local_stall_gens_trigger=int(cs_cfg.get("local_stall_gens_trigger", 2)),
            evict_tail_sec=float(cs_cfg.get("evict_tail_sec", 4.5)),
            upstream_reset_sec=float(cs_cfg.get("upstream_reset_sec", 7.0)),
        )
        self.branches: List[Dict[str, Any]] = config.get("coevolution", {}).get(
            "distillation_branches",
            [
                {"name": "wet_and_wounded", "seed_offset": 101, "lr": 1.2e-4, "ent_coef": 2.5e-3},
                {"name": "street_and_hazard", "seed_offset": 202, "lr": 9e-5, "ent_coef": 1.8e-3},
                {"name": "high_speed_thin_air_pack", "seed_offset": 303, "lr": 1.0e-4, "ent_coef": 1.5e-3},
            ],
        )

    def warm_start_from_json(self, json_path: Path) -> None:
        if json_path.is_file():
            self.in_mean, self.in_std, self.clip_obs = _load_initial_actor_from_json(
                self.model, json_path
            )

    def _collect_rollout(
        self,
        model: ActorCriticMlp,
        track_path: Path,
        num_envs: int,
        ticks: int,
        seed: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        env = super_race_py.BatchSimEnv(str(track_path), num_envs=num_envs, stage=2, seed=seed)
        obs = env.reset(seed=seed)
        obs_list: List[np.ndarray] = []
        act_list: List[np.ndarray] = []
        rew_list: List[np.ndarray] = []
        reward_cfg = self.config.get("coevolution", {}).get("reward", {})
        shield_lambda = float(reward_cfg.get("shield_lambda", 0.65))

        prev_wall = np.zeros((num_envs,), dtype=np.float32)
        prev_car = np.zeros((num_envs,), dtype=np.float32)
        model.eval()
        for _ in range(ticks):
            norm = np.clip((obs - self.in_mean) / np.maximum(self.in_std, 1e-6), -self.clip_obs, self.clip_obs)
            with torch.no_grad():
                raw = model.forward_actor(torch.from_numpy(norm).to(self.device)).cpu().numpy()
            clamped = _clamp_actions_np(raw)
            next_obs, base_rew, term, trunc, infos = env.step(clamped)
            cur_wall = np.array([float(info.get("wall_hits", 0)) for info in infos], dtype=np.float32)
            cur_car = np.array([float(info.get("car_hits", 0)) for info in infos], dtype=np.float32)
            wall_delta = np.maximum(0.0, cur_wall - prev_wall)
            car_delta = np.maximum(0.0, cur_car - prev_car)
            prev_wall = cur_wall
            prev_car = cur_car
            shaped = compute_hybrid_racer_reward(
                base_rew,
                raw,
                clamped,
                wall_hits=wall_delta,
                car_hits=car_delta,
                shield_lambda=shield_lambda,
            )
            obs_list.append(norm.astype(np.float32))
            act_list.append(raw.astype(np.float32))
            rew_list.append(shaped)
            obs = next_obs
            if np.any(term) or np.any(trunc):
                obs = env.reset(seed=seed + 1)
                prev_wall.fill(0.0)
                prev_car.fill(0.0)

        obs_arr = np.concatenate(obs_list, axis=0)
        act_arr = np.concatenate(act_list, axis=0)
        rew_arr = np.concatenate(rew_list, axis=0)
        return obs_arr, act_arr, rew_arr, float(np.mean(rew_arr))

    def _run_ppo_update(
        self,
        model: ActorCriticMlp,
        obs_arr: np.ndarray,
        act_arr: np.ndarray,
        rew_arr: np.ndarray,
        lr: float,
        ent_coef: float,
        epochs: int,
    ) -> float:
        model.train()
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        obs_t = torch.from_numpy(obs_arr).to(self.device)
        act_t = torch.from_numpy(act_arr).to(self.device)
        rew_t = torch.from_numpy(rew_arr).to(self.device)
        with torch.no_grad():
            old_val = model.forward_value(obs_t)
            adv = rew_t - old_val
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)
            old_mean = model.forward_actor(obs_t)
            std = torch.exp(model.log_std).clamp(0.05, 1.5)
            old_logp = -0.5 * (((act_t - old_mean) / std) ** 2).sum(dim=-1)

        last_loss = 0.0
        for _ in range(epochs):
            opt.zero_grad()
            cur_mean = model.forward_actor(obs_t)
            cur_val = model.forward_value(obs_t)
            std = torch.exp(model.log_std).clamp(0.05, 1.5)
            cur_logp = -0.5 * (((act_t - cur_mean) / std) ** 2).sum(dim=-1)
            ratio = torch.exp((cur_logp - old_logp).clamp(-5.0, 5.0))
            surr1 = ratio * adv
            surr2 = ratio.clamp(0.85, 1.15) * adv
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = 0.5 * ((cur_val - rew_t) ** 2).mean()
            entropy = (0.5 + 0.5 * math.log(2.0 * math.pi) + model.log_std).sum()
            anchor_loss = self.golden_anchor.penalty(model, self.device)
            loss = policy_loss + value_loss - ent_coef * entropy + anchor_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
            last_loss = float(loss.item())
        return last_loss

    def train_round(
        self,
        generation: int,
        seed: int = 202645,
        local_stall_gens: int = 0,
        smoke_mode: bool = False,
        inject_cross_sector_fault: bool = False,
    ) -> Dict[str, Any]:
        smoke_cfg = self.config.get("smoke_profile", {}).get("racer", {})
        num_envs = int(smoke_cfg.get("num_envs", 2)) if smoke_mode else 4
        rollout_ticks = int(smoke_cfg.get("rollout_ticks", 64)) if smoke_mode else 240
        ppo_epochs = int(smoke_cfg.get("ppo_epochs", 1)) if smoke_mode else 3
        track_slug = "monza"
        track_path = self.assets_dir / "tracks" / f"{track_slug}.json"

        base_obs, base_act, base_rew, base_mean = self._collect_rollout(
            self.model, track_path, num_envs, rollout_ticks, seed + generation
        )
        sectors = np.full((len(base_obs),), 2, dtype=np.int32)
        if self.golden_anchor.anchor_obs is None:
            self.golden_anchor.update(base_obs[: min(64, len(base_obs))], base_act[: min(64, len(base_act))], sectors[: min(64, len(sectors))])

        mu_margin = -0.15 if inject_cross_sector_fault else 0.12
        stall_count = max(local_stall_gens, 2) if inject_cross_sector_fault else local_stall_gens
        reproj_event = self.reprojector.check_and_reproject(
            self.golden_anchor,
            failing_sector=2,
            mu_phys_margin=mu_margin,
            local_stall_gens=stall_count,
        )

        # Multi-Candidate Distillation across 3 specialist branches.
        branch_results: List[Tuple[float, Dict[str, Any], ActorCriticMlp]] = []
        for branch in self.branches:
            cand = copy.deepcopy(self.model).to(self.device)
            b_seed = seed + generation * 17 + int(branch.get("seed_offset", 1))
            b_loss = self._run_ppo_update(
                cand,
                base_obs,
                base_act,
                base_rew,
                lr=float(branch.get("lr", 1e-4)),
                ent_coef=float(branch.get("ent_coef", 2e-3)),
                epochs=ppo_epochs,
            )
            _, _, _, b_score = self._collect_rollout(
                cand, track_path, max(1, num_envs // 2), max(16, rollout_ticks // 2), b_seed
            )
            branch_results.append(
                (
                    b_score,
                    {"name": str(branch["name"]), "loss": b_loss, "eval_reward": b_score},
                    cand,
                )
            )

        branch_results.sort(key=lambda item: item[0], reverse=True)
        best_score, best_meta, best_model = branch_results[0]
        self.model.load_state_dict(best_model.state_dict())

        return {
            "generation": generation,
            "base_mean_reward": base_mean,
            "best_branch": best_meta["name"],
            "best_eval_reward": best_score,
            "branches": [m for _, m, _ in branch_results],
            "reprojection_triggered": reproj_event is not None,
            "reprojection_event": reproj_event,
            "payload": export_actor_state_dict(self.model, self.in_mean, self.in_std, self.clip_obs),
        }
