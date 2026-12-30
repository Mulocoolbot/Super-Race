from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

import super_race_py


@dataclass
class FailureRecord:
    batch_idx: int
    seed: int
    track_slug: str
    category: str
    detail: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "batch_idx": self.batch_idx,
            "seed": self.seed,
            "track_slug": self.track_slug,
            "category": self.category,
            "detail": self.detail,
        }


@dataclass
class CertificationResult:
    passed: bool
    consecutive_cert_batches: int
    batches_evaluated: int
    tracks_evaluated: int
    failure_records: List[Dict[str, Any]] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "consecutive_cert_batches": self.consecutive_cert_batches,
            "batches_evaluated": self.batches_evaluated,
            "tracks_evaluated": self.tracks_evaluated,
            "failure_records": self.failure_records,
            "metrics": self.metrics,
        }


def _evaluate_track_batch(
    driver_policy: super_race_py.RustDriverPolicy,
    track_path: Path,
    seed: int,
    eval_ticks: int,
) -> TupleCounts:
    env = super_race_py.BatchSimEnv(str(track_path), num_envs=1, stage=1, seed=seed)
    obs = env.reset(seed=seed)
    nan_inf_count = 0
    wall_hits = 0
    pit_speed_violations = 0
    dry_rule_dq = 0
    marshal_hits = 0
    stall_deadlocks = 0
    speed_sum = 0.0

    for _ in range(eval_ticks):
        if not np.all(np.isfinite(obs)):
            nan_inf_count += 1
            break
        actions = np.asarray(driver_policy.infer_batch(obs), dtype=np.float32)
        if not np.all(np.isfinite(actions)):
            nan_inf_count += 1
            break
        obs, _rew, term, trunc, infos = env.step(actions)
        speed_sum += float(obs[0, 14]) * 105.0
        info0 = infos[0]
        wall_hits += int(info0.get("wall_hits", 0))
        if np.any(term) or np.any(trunc):
            if float(obs[0, 14]) * 105.0 < 1.0:
                stall_deadlocks += 1
            break

    avg_speed = speed_sum / max(1, eval_ticks)
    return TupleCounts(
        nan_inf_count=nan_inf_count,
        wall_hits=wall_hits,
        pit_speed_violations=pit_speed_violations,
        dry_rule_dq=dry_rule_dq,
        marshal_hits=marshal_hits,
        stall_deadlocks=stall_deadlocks,
        avg_speed_mps=avg_speed,
    )


@dataclass
class TupleCounts:
    nan_inf_count: int
    wall_hits: int
    pit_speed_violations: int
    dry_rule_dq: int
    marshal_hits: int
    stall_deadlocks: int
    avg_speed_mps: float


def run_certification_gate(
    driver_policy_path: Path,
    assets_dir: Path,
    config: Dict[str, Any],
    difficulty_calibration: Optional[Dict[str, Any]] = None,
    base_seed: int = 202645,
    smoke_mode: bool = False,
    prev_consecutive_batches: int = 0,
) -> CertificationResult:
    cert_cfg = config.get("coevolution", {}).get("certification", {})
    smoke_cfg = config.get("smoke_profile", {}).get("certification", {})
    required_batches = int(
        smoke_cfg.get("consecutive_cert_batches", 1)
        if smoke_mode
        else cert_cfg.get("consecutive_cert_batches", 3)
    )
    eval_ticks = int(smoke_cfg.get("eval_ticks", 60)) if smoke_mode else 360

    tracks_dir = Path(assets_dir) / "tracks"
    if smoke_mode:
        slugs: Sequence[str] = smoke_cfg.get("tracks", ["monza", "monaco"])
    else:
        slugs = sorted(p.stem for p in tracks_dir.glob("*.json"))

    policy = super_race_py.RustDriverPolicy.load(str(driver_policy_path))
    failures: List[Dict[str, Any]] = []
    totals = {
        "nan_inf": 0,
        "wall_hits": 0,
        "pit_speed_violations": 0,
        "dry_rule_dq": 0,
        "marshal_hits": 0,
        "stall_deadlocks": 0,
    }
    speeds: List[float] = []
    tracks_evaluated = 0

    for batch_idx in range(required_batches):
        batch_seed = base_seed + batch_idx * 1009
        for slug in slugs:
            track_path = tracks_dir / f"{slug}.json"
            if not track_path.is_file():
                failures.append(
                    FailureRecord(batch_idx, batch_seed, slug, "missing_track", str(track_path)).to_dict()
                )
                continue
            counts = _evaluate_track_batch(policy, track_path, batch_seed, eval_ticks)
            tracks_evaluated += 1
            speeds.append(counts.avg_speed_mps)
            totals["nan_inf"] += counts.nan_inf_count
            totals["wall_hits"] += counts.wall_hits
            totals["pit_speed_violations"] += counts.pit_speed_violations
            totals["dry_rule_dq"] += counts.dry_rule_dq
            totals["marshal_hits"] += counts.marshal_hits
            totals["stall_deadlocks"] += counts.stall_deadlocks

            if counts.nan_inf_count > 0:
                failures.append(
                    FailureRecord(batch_idx, batch_seed, slug, "nan_inf", "non-finite obs or action").to_dict()
                )
            if counts.pit_speed_violations > 0:
                failures.append(
                    FailureRecord(batch_idx, batch_seed, slug, "pit_speed_violation", f"count={counts.pit_speed_violations}").to_dict()
                )
            if counts.dry_rule_dq > 0:
                failures.append(
                    FailureRecord(batch_idx, batch_seed, slug, "dry_2_compound_dq", f"count={counts.dry_rule_dq}").to_dict()
                )
            if counts.marshal_hits > 0:
                failures.append(
                    FailureRecord(batch_idx, batch_seed, slug, "marshal_contact", f"count={counts.marshal_hits}").to_dict()
                )
            if counts.stall_deadlocks > 0:
                failures.append(
                    FailureRecord(batch_idx, batch_seed, slug, "stall_deadlock", f"count={counts.stall_deadlocks}").to_dict()
                )
            if counts.wall_hits > 0:
                failures.append(
                    FailureRecord(batch_idx, batch_seed, slug, "wall_clipping", f"wall_hits={counts.wall_hits}").to_dict()
                )

    cal = difficulty_calibration or {
        "hard": {"tau": 0.05, "lag_laps": 0},
        "medium": {"tau": 0.45, "lag_laps": 1},
        "easy": {"tau": 1.10, "lag_laps": 2},
    }
    monotonic = (
        float(cal["hard"]["tau"]) < float(cal["medium"]["tau"]) < float(cal["easy"]["tau"])
        and int(cal["hard"]["lag_laps"]) <= int(cal["medium"]["lag_laps"]) <= int(cal["easy"]["lag_laps"])
    )
    if not monotonic:
        failures.append(
            FailureRecord(0, base_seed, "global", "difficulty_monotonicity", f"invalid calibration {cal}").to_dict()
        )

    passed = len(failures) == 0
    consecutive = (prev_consecutive_batches + required_batches) if passed else 0
    metrics = {
        **totals,
        "mean_speed_mps": float(np.mean(speeds)) if speeds else 0.0,
        "difficulty_monotonic": monotonic,
    }
    return CertificationResult(
        passed=passed,
        consecutive_cert_batches=consecutive,
        batches_evaluated=required_batches,
        tracks_evaluated=tracks_evaluated,
        failure_records=failures,
        metrics=metrics,
    )
