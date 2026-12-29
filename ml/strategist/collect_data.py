from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np

import super_race_py


def collect_surrogate_dataset(
    track_path: str | Path,
    driver_policy_path: str | Path,
    num_episodes: int = 200,
    seed: int = 9001,
) -> Tuple[np.ndarray, np.ndarray]:
    bridge = super_race_py.BatchSimEnv(str(track_path), num_envs=1, stage=1, seed=seed)
    features, targets = bridge.collect_surrogate_rollouts(
        str(driver_policy_path),
        num_episodes=int(num_episodes),
        seed=int(seed),
    )
    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(targets, dtype=np.float32)
    mask = np.all(np.isfinite(x), axis=1) & np.all(np.isfinite(y), axis=1)
    return x[mask], y[mask]
