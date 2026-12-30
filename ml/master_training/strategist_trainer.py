from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import super_race_py

SURROGATE_IN_DIM = int(super_race_py.SURROGATE_IN_DIM)
SURROGATE_OUT_DIM = int(super_race_py.SURROGATE_OUT_DIM)
STRATEGIST_IN_DIM = 16
STRATEGIST_OUT_DIM = 6
DRY_COMPOUNDS = ("Soft", "Medium", "Hard")
VALID_COMPOUNDS = ("Soft", "Medium", "Hard", "Intermediate", "FullWet")
MAX_STINT_LAPS: Dict[str, int] = {
    "Soft": 22,
    "Medium": 34,
    "Hard": 48,
    "Intermediate": 38,
    "FullWet": 42,
}


class SurrogateMlp(nn.Module):
    def __init__(self, in_dim: int = SURROGATE_IN_DIM, hidden_dim: int = 64, out_dim: int = SURROGATE_OUT_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class StrategistPolicyNet(nn.Module):
    def __init__(self, in_dim: int = STRATEGIST_IN_DIM, hidden_dim: int = 64, out_dim: int = STRATEGIST_OUT_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class HardNegativePool:
    capacity: int = 16_000
    items: Deque[Dict[str, Any]] = field(default_factory=deque)
    seen_keys: set[str] = field(default_factory=set)

    def ingest(self, failure_records: Sequence[Dict[str, Any]]) -> int:
        added = 0
        for rec in failure_records:
            key = json.dumps(rec, sort_keys=True, separators=(",", ":"))
            if key in self.seen_keys:
                continue
            if len(self.items) >= self.capacity:
                evicted = self.items.popleft()
                evicted_key = json.dumps(evicted, sort_keys=True, separators=(",", ":"))
                self.seen_keys.discard(evicted_key)
            self.items.append(dict(rec))
            self.seen_keys.add(key)
            added += 1
        return added

    def __len__(self) -> int:
        return len(self.items)


@dataclass
class CrossStintReProjector:
    beam_width: int = 8
    events: List[Dict[str, Any]] = field(default_factory=list)

    def validate_and_reproject(
        self,
        stints: List[Dict[str, Any]],
        is_wet_race: bool = False,
        total_laps: int = 10,
        inject_fault: bool = False,
    ) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
        invalid_reason: Optional[str] = None
        if total_laps < 1:
            invalid_reason = f"invalid_total_laps:{total_laps}"
        elif inject_fault:
            invalid_reason = "injected_dry_2_compound_violation"
        elif not stints:
            invalid_reason = "empty_stint_plan"
        else:
            for s in stints:
                comp = s.get("compound")
                laps = s.get("laps", 0)
                if comp not in VALID_COMPOUNDS:
                    invalid_reason = f"unknown_compound:{comp}"
                    break
                if not isinstance(laps, int) or isinstance(laps, bool) or laps < 1:
                    invalid_reason = f"invalid_stint_laps:{laps}"
                    break
                if laps > MAX_STINT_LAPS[comp]:
                    invalid_reason = f"tyre_cliff_overflow:{comp}:{laps}>{MAX_STINT_LAPS[comp]}"
                    break
        if invalid_reason is None and not is_wet_race and total_laps >= 2:
            used_dry = {
                s.get("compound")
                for s in stints
                if s.get("compound") in DRY_COMPOUNDS and int(s.get("laps", 0)) >= 1
            }
            if len(used_dry) < 2:
                invalid_reason = "missing_mandatory_two_dry_compounds"
        if invalid_reason is None:
            lap_sum = sum(int(s.get("laps", 0)) for s in stints)
            if lap_sum != total_laps:
                invalid_reason = f"lap_sum_mismatch:{lap_sum}!={total_laps}"

        if invalid_reason is None:
            return stints, None

        safe_total = max(1, int(total_laps))
        if is_wet_race:
            half = max(1, safe_total // 2)
            repaired = (
                [{"compound": "Intermediate", "laps": safe_total}]
                if safe_total == 1
                else [
                    {"compound": "Intermediate", "laps": half},
                    {"compound": "Intermediate", "laps": safe_total - half},
                ]
            )
        elif safe_total <= 2:
            repaired = [{"compound": "Medium", "laps": 1}, {"compound": "Hard", "laps": safe_total - 1}] if safe_total == 2 else [{"compound": "Medium", "laps": 1}]
        elif safe_total <= MAX_STINT_LAPS["Medium"] + MAX_STINT_LAPS["Hard"]:
            med_laps = min(MAX_STINT_LAPS["Medium"], max(1, safe_total // 2))
            hard_laps = safe_total - med_laps
            if hard_laps > MAX_STINT_LAPS["Hard"]:
                hard_laps = MAX_STINT_LAPS["Hard"]
                med_laps = safe_total - hard_laps
            repaired = [
                {"compound": "Medium", "laps": med_laps},
                {"compound": "Hard", "laps": hard_laps},
            ]
        else:
            s1 = min(MAX_STINT_LAPS["Medium"], safe_total // 3)
            s2 = min(MAX_STINT_LAPS["Hard"], (safe_total - s1) // 2)
            s3 = safe_total - s1 - s2
            repaired = [
                {"compound": "Medium", "laps": s1},
                {"compound": "Hard", "laps": s2},
                {"compound": "Hard", "laps": s3},
            ]
        ev = {
            "reason": invalid_reason,
            "evicted_stints": len(stints),
            "reprojected_stints": repaired,
            "beam_width": self.beam_width,
        }
        self.events.append(ev)
        return repaired, ev


def _export_mlp_payload(
    model_type: str,
    net: nn.Module,
    in_mean: np.ndarray,
    in_std: np.ndarray,
    out_mean: Optional[np.ndarray],
    out_std: Optional[np.ndarray],
    clip_obs: float = 10.0,
) -> Dict[str, Any]:
    linears = [m for m in net.net if isinstance(m, nn.Linear)]
    return {
        "model_type": model_type,
        "activation": "relu",
        "input_dim": int(linears[0].in_features),
        "output_dim": int(linears[-1].out_features),
        "clip_obs": float(clip_obs),
        "in_mean": in_mean.astype(np.float32).tolist(),
        "in_std": np.maximum(in_std.astype(np.float32), 1e-6).tolist(),
        "out_mean": None if out_mean is None else out_mean.astype(np.float32).tolist(),
        "out_std": None if out_std is None else np.maximum(out_std.astype(np.float32), 1e-6).tolist(),
        "hidden_layers": [
            {
                "weights": layer.weight.detach().cpu().numpy().astype(np.float32).tolist(),
                "bias": layer.bias.detach().cpu().numpy().astype(np.float32).tolist(),
            }
            for layer in linears[:-1]
        ],
        "output_layer": {
            "weights": linears[-1].weight.detach().cpu().numpy().astype(np.float32).tolist(),
            "bias": linears[-1].bias.detach().cpu().numpy().astype(np.float32).tolist(),
        },
    }


class StrategistTrainer:
    def __init__(self, config: Dict[str, Any], assets_dir: Path, device: str = "cpu") -> None:
        self.config = config
        self.assets_dir = Path(assets_dir)
        self.device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
        self.surrogate = SurrogateMlp().to(self.device)
        self.strategist = StrategistPolicyNet().to(self.device)
        self.surr_in_mean = np.zeros((SURROGATE_IN_DIM,), dtype=np.float32)
        self.surr_in_std = np.ones((SURROGATE_IN_DIM,), dtype=np.float32)
        self.surr_out_mean = np.zeros((SURROGATE_OUT_DIM,), dtype=np.float32)
        self.surr_out_std = np.ones((SURROGATE_OUT_DIM,), dtype=np.float32)
        self.strat_in_mean = np.zeros((STRATEGIST_IN_DIM,), dtype=np.float32)
        self.strat_in_std = np.ones((STRATEGIST_IN_DIM,), dtype=np.float32)

        pool_size = int(config.get("coevolution", {}).get("hard_negative_pool_size", 16_000))
        self.hard_negative_pool = HardNegativePool(capacity=pool_size)
        beam_w = int(config.get("coevolution", {}).get("cross_stint_reprojection", {}).get("beam_width", 8))
        self.reprojector = CrossStintReProjector(beam_width=beam_w)
        self.difficulty_calibration = config.get("coevolution", {}).get(
            "difficulty_calibration",
            {
                "hard": {"tau": 0.05, "lag_laps": 0},
                "medium": {"tau": 0.45, "lag_laps": 1},
                "easy": {"tau": 1.10, "lag_laps": 2},
            },
        )

    def _refit_surrogate(
        self,
        driver_policy_json: Optional[Path],
        samples: int,
        epochs: int,
        seed: int,
    ) -> float:
        rng = np.random.default_rng(seed)
        if driver_policy_json is not None and driver_policy_json.is_file():
            try:
                env = super_race_py.BatchSimEnv(
                    str(self.assets_dir / "tracks" / "monza.json"),
                    num_envs=1,
                    stage=1,
                    seed=seed,
                )
                x, y = env.collect_surrogate_rollouts(str(driver_policy_json), num_episodes=samples, seed=seed)
                x = np.asarray(x, dtype=np.float32)
                y = np.asarray(y, dtype=np.float32)
            except Exception:
                x = rng.uniform(0.0, 1.0, size=(samples, SURROGATE_IN_DIM)).astype(np.float32)
                y = np.column_stack(
                    [
                        82.0 + 14.0 * x[:, 6] + 4.0 * x[:, 7] + 3.0 * x[:, 8],
                        0.02 + 0.06 * x[:, 5] + 0.04 * x[:, 9],
                        2.0 + 12.0 * x[:, 5] - 8.0 * x[:, 6],
                    ]
                ).astype(np.float32)
        else:
            x = rng.uniform(0.0, 1.0, size=(samples, SURROGATE_IN_DIM)).astype(np.float32)
            y = np.column_stack(
                [
                    82.0 + 14.0 * x[:, 6] + 4.0 * x[:, 7] + 3.0 * x[:, 8],
                    0.02 + 0.06 * x[:, 5] + 0.04 * x[:, 9],
                    2.0 + 12.0 * x[:, 5] - 8.0 * x[:, 6],
                ]
            ).astype(np.float32)

        self.surr_in_mean = x.mean(axis=0).astype(np.float32)
        self.surr_in_std = np.maximum(x.std(axis=0), 1e-3).astype(np.float32)
        self.surr_out_mean = y.mean(axis=0).astype(np.float32)
        self.surr_out_std = np.maximum(y.std(axis=0), 1e-3).astype(np.float32)

        xn = np.clip((x - self.surr_in_mean) / self.surr_in_std, -10.0, 10.0)
        yn = (y - self.surr_out_mean) / self.surr_out_std
        ds = TensorDataset(torch.from_numpy(xn), torch.from_numpy(yn))
        loader = DataLoader(ds, batch_size=min(32, len(ds)), shuffle=True)
        opt = torch.optim.Adam(self.surrogate.parameters(), lr=2e-3)
        loss_fn = nn.MSELoss()

        self.surrogate.train()
        for _ in range(epochs):
            for bx, by in loader:
                bx, by = bx.to(self.device), by.to(self.device)
                opt.zero_grad()
                loss = loss_fn(self.surrogate(bx), by)
                loss.backward()
                opt.step()

        self.surrogate.eval()
        with torch.no_grad():
            pred = self.surrogate(torch.from_numpy(xn).to(self.device)).cpu().numpy()
        pred_denorm = pred * self.surr_out_std + self.surr_out_mean
        return float(np.mean(np.abs(pred_denorm[:, 0] - y[:, 0])))

    def _fit_strategist_head(self, epochs: int, seed: int) -> float:
        rng = np.random.default_rng(seed + 77)
        n = 128
        x = rng.uniform(0.0, 1.0, size=(n, STRATEGIST_IN_DIM)).astype(np.float32)
        targets = np.zeros((n, STRATEGIST_OUT_DIM), dtype=np.float32)
        for i in range(n):
            wet = x[i, 0]
            wear = x[i, 1]
            if wet >= 0.65:
                targets[i, 4] = 1.0
            elif wet >= 0.25:
                targets[i, 3] = 1.0
            elif wear >= 0.72:
                targets[i, 5] = 1.0
            else:
                targets[i, 1] = 0.6
                targets[i, 2] = 0.4

        self.strat_in_mean = x.mean(axis=0).astype(np.float32)
        self.strat_in_std = np.maximum(x.std(axis=0), 1e-3).astype(np.float32)
        xn = np.clip((x - self.strat_in_mean) / self.strat_in_std, -10.0, 10.0)
        ds = TensorDataset(torch.from_numpy(xn), torch.from_numpy(targets))
        loader = DataLoader(ds, batch_size=32, shuffle=True)
        opt = torch.optim.Adam(self.strategist.parameters(), lr=2e-3)
        loss_fn = nn.MSELoss()

        final_loss = 0.0
        self.strategist.train()
        for _ in range(epochs):
            for bx, by in loader:
                bx, by = bx.to(self.device), by.to(self.device)
                opt.zero_grad()
                loss = loss_fn(self.strategist(bx), by)
                loss.backward()
                opt.step()
                final_loss = float(loss.item())
        self.strategist.eval()
        return final_loss

    def train_round(
        self,
        generation: int,
        driver_policy_json: Optional[Path] = None,
        failure_records: Optional[Sequence[Dict[str, Any]]] = None,
        seed: int = 202645,
        smoke_mode: bool = False,
        inject_cross_stint_fault: bool = False,
    ) -> Dict[str, Any]:
        added_negatives = self.hard_negative_pool.ingest(failure_records or [])
        smoke_cfg = self.config.get("smoke_profile", {}).get("strategist", {})
        samples = int(smoke_cfg.get("surrogate_samples", 48)) if smoke_mode else 180
        surr_epochs = int(smoke_cfg.get("surrogate_epochs", 8)) if smoke_mode else 40
        strat_epochs = int(smoke_cfg.get("strategist_epochs", 6)) if smoke_mode else 24

        surrogate_mae = self._refit_surrogate(driver_policy_json, samples, surr_epochs, seed + generation)
        strat_loss = self._fit_strategist_head(strat_epochs, seed + generation)

        candidate_stints = [{"compound": "Medium", "laps": 10}] if inject_cross_stint_fault else [
            {"compound": "Medium", "laps": 5},
            {"compound": "Hard", "laps": 5},
        ]
        repaired_stints, reproj_event = self.reprojector.validate_and_reproject(
            candidate_stints,
            is_wet_race=False,
            total_laps=10,
            inject_fault=inject_cross_stint_fault,
        )

        return {
            "generation": generation,
            "surrogate_mae_sec": surrogate_mae,
            "strategist_loss": strat_loss,
            "added_hard_negatives": added_negatives,
            "hard_negative_pool_len": len(self.hard_negative_pool),
            "reprojection_triggered": reproj_event is not None,
            "reprojection_event": reproj_event,
            "validated_stints": repaired_stints,
            "difficulty_calibration": self.difficulty_calibration,
            "surrogate_payload": _export_mlp_payload(
                "surrogate_model",
                self.surrogate,
                self.surr_in_mean,
                self.surr_in_std,
                self.surr_out_mean,
                self.surr_out_std,
            ),
            "strategist_payload": _export_mlp_payload(
                "strategist_policy",
                self.strategist,
                self.strat_in_mean,
                self.strat_in_std,
                None,
                None,
            ),
        }
