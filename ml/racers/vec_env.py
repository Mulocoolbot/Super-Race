from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv, VecNormalize

import super_race_py


class SuperRaceVecEnv(VecEnv):
    """Stable-Baselines3 VecEnv wrapper around Rust BatchSimEnv (Rayon parallel)."""

    def __init__(
        self,
        track_path: str | Path,
        num_rust_envs: int = 8,
        stage: int = 1,
        seed: int = 2026,
        league_policy_paths: Optional[Sequence[str]] = None,
    ) -> None:
        self.track_path = str(track_path)
        self.num_rust_envs = int(num_rust_envs)
        self.stage = int(stage)
        self.seed_value = int(seed)
        self.bridge = super_race_py.BatchSimEnv(
            self.track_path,
            num_envs=self.num_rust_envs,
            stage=self.stage,
            seed=self.seed_value,
        )
        if league_policy_paths:
            self.bridge.set_league_policies(list(league_policy_paths))

        obs_dim = int(self.bridge.obs_dim)
        act_dim = int(self.bridge.act_dim)
        observation_space = spaces.Box(
            low=np.full((obs_dim,), -1.0, dtype=np.float32),
            high=np.full((obs_dim,), 1.0, dtype=np.float32),
            dtype=np.float32,
        )
        action_space = spaces.Box(
            low=np.array([0.0, 0.0, -1.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )
        super().__init__(self.bridge.total_agents, observation_space, action_space)
        self._pending_actions: Optional[np.ndarray] = None
        self._last_infos: List[dict[str, Any]] = []
        self.reset()

    def set_league_policies(self, policy_paths: Sequence[str]) -> None:
        self.bridge.set_league_policies(list(policy_paths))

    def set_style_vecs(self, style_vecs: np.ndarray) -> None:
        arr = np.ascontiguousarray(style_vecs, dtype=np.float32)
        self.bridge.set_style_vecs(arr)

    def reset(self) -> np.ndarray:
        obs = self.bridge.reset(seed=self.seed_value)
        return np.asarray(obs, dtype=np.float32)

    def step_async(self, actions: np.ndarray) -> None:
        arr = np.ascontiguousarray(actions, dtype=np.float32)
        low = self.action_space.low
        high = self.action_space.high
        self._pending_actions = np.clip(arr, low, high)

    def step_wait(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[dict[str, Any]]]:
        if self._pending_actions is None:
            raise RuntimeError("step_wait called before step_async")
        obs, rewards, terminated, truncated, infos = self.bridge.step(self._pending_actions)
        self._pending_actions = None
        obs_np = np.asarray(obs, dtype=np.float32)
        rew_np = np.asarray(rewards, dtype=np.float32)
        term_np = np.asarray(terminated, dtype=bool)
        trunc_np = np.asarray(truncated, dtype=bool)
        dones = np.logical_or(term_np, trunc_np)
        info_list: List[dict[str, Any]] = []
        for idx, info in enumerate(infos):
            item = dict(info)
            item["TimeLimit.truncated"] = bool(trunc_np[idx] and not term_np[idx])
            info_list.append(item)
        self._last_infos = info_list
        return obs_np, rew_np, dones, info_list

    def close(self) -> None:
        return None

    def env_is_wrapped(self, wrapper_class: type, indices: Any = None) -> List[bool]:
        return [False] * self.num_envs

    def env_method(
        self,
        method_name: str,
        *method_args: Any,
        indices: Any = None,
        **method_kwargs: Any,
    ) -> List[Any]:
        raise NotImplementedError("env_method is not supported on SuperRaceVecEnv")

    def get_attr(self, attr_name: str, indices: Any = None) -> List[Any]:
        target_indices = self._get_indices(indices)
        val = getattr(self, attr_name, None)
        return [val for _ in target_indices]

    def set_attr(self, attr_name: str, value: Any, indices: Any = None) -> None:
        setattr(self, attr_name, value)


def make_normalized_vec_env(
    track_path: str | Path,
    stage: int,
    seed: int = 2026,
    num_rust_envs: Optional[int] = None,
    league_policy_paths: Optional[Sequence[str]] = None,
    vec_norm_path: Optional[Path] = None,
    training: bool = True,
) -> VecNormalize:
    if num_rust_envs is None:
        num_rust_envs = 1 if stage == 3 else 8
    raw = SuperRaceVecEnv(
        track_path=track_path,
        num_rust_envs=num_rust_envs,
        stage=stage,
        seed=seed,
        league_policy_paths=league_policy_paths,
    )
    if vec_norm_path is not None and vec_norm_path.exists():
        vec_env = VecNormalize.load(str(vec_norm_path), raw)
        vec_env.training = training
        vec_env.norm_reward = training
        vec_env.clip_obs = 10.0
        vec_env.gamma = 0.995
        return vec_env
    return VecNormalize(
        raw,
        training=training,
        norm_obs=True,
        norm_reward=training,
        clip_obs=10.0,
        gamma=0.995,
    )
