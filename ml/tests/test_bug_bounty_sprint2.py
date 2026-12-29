from __future__ import annotations

import concurrent.futures
import sys
from pathlib import Path

import numpy as np
import pytest

import super_race_py

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.racers.vec_env import make_normalized_vec_env

MONZA_PATH = str(REPO_ROOT / "assets" / "tracks" / "monza.json")
DRIVER_JSON = REPO_ROOT / "assets" / "models" / "driver_policy.json"


def test_cat1_ffi_set_stage_without_reset_keeps_agents_active() -> None:
    env = super_race_py.BatchSimEnv(MONZA_PATH, num_envs=2, stage=1, seed=42)
    env.reset(seed=42)
    env.set_stage(3)
    actions = np.zeros((env.total_agents, 4), dtype=np.float32)
    actions[:, 0] = 0.8
    obs, rew, term, trunc, infos = env.step(actions)
    assert obs.shape == (28, super_race_py.OBS_DIM)
    assert np.all(obs[:, 14] * 105.0 > 20.0), (
        f"set_stage(3) left inactive/DNF cars with zero speed: {obs[:6, 14] * 105.0}"
    )
    assert np.all(np.isfinite(rew))


def test_cat1_ffi_style_vecs_rejects_nan_inf_and_oob() -> None:
    env = super_race_py.BatchSimEnv(MONZA_PATH, num_envs=2, stage=2, seed=42)
    env.reset(seed=42)
    for bad_val in [np.nan, np.inf, -np.inf, -0.1, 1.5]:
        bad = np.full((2, 5), bad_val, dtype=np.float32)
        with pytest.raises(ValueError):
            env.set_style_vecs(bad)


def test_cat1_ffi_stage3_terminal_infos_per_agent_distinct() -> None:
    env = super_race_py.BatchSimEnv(MONZA_PATH, num_envs=1, stage=3, seed=7)
    env.reset(seed=7)
    # Give each of the 14 on-policy agents a distinct action so terminal obs must differ.
    actions = np.zeros((14, 4), dtype=np.float32)
    actions[:, 0] = np.linspace(0.1, 1.0, 14, dtype=np.float32)
    actions[:, 2] = np.linspace(-0.8, 0.8, 14, dtype=np.float32)

    partial_checked = False
    term_infos = None
    for _ in range(10800):
        obs, rew, term, trunc, infos = env.step(actions)
        dones = np.logical_or(term, trunc)
        if np.any(dones) and not partial_checked:
            done_idxs = np.where(dones)[0]
            for di in done_idxs:
                assert "terminal_observation" in infos[di], (
                    f"stalled/done agent {di} missing terminal_observation"
                )
            partial_checked = True
        if np.all(dones):
            term_infos = infos
            break

    assert term_infos is not None, "expected Stage 3 full episode termination within 10800 ticks"
    t0 = np.asarray(term_infos[0]["terminal_observation"])
    t1 = np.asarray(term_infos[1]["terminal_observation"])
    assert not np.allclose(t0, t1, atol=1e-5), (
        "Stage 3 copied agent 0 terminal_observation to agent 1"
    )


def test_cat1_ffi_shapes_non_contiguous_nan_actions_invalid_stage_and_gil_concurrency() -> None:
    env = super_race_py.BatchSimEnv(MONZA_PATH, num_envs=4, stage=1, seed=42)
    env.reset(seed=42)

    for bad_shape in [(3, 4), (5, 4), (4, 3), (4, 5)]:
        with pytest.raises(ValueError):
            env.step(np.zeros(bad_shape, dtype=np.float32))

    for bad_stage in [0, 4, 255]:
        with pytest.raises(ValueError):
            env.set_stage(bad_stage)

    non_contig = np.zeros((8, 8), dtype=np.float32)[::2, ::2]
    assert not non_contig.flags["C_CONTIGUOUS"]
    obs_nc, rew_nc, _, _, _ = env.step(non_contig)
    assert np.all(np.isfinite(obs_nc)) and np.all(np.isfinite(rew_nc))

    f_arr = np.asfortranarray(np.full((4, 4), 0.5, dtype=np.float32))
    obs_f, rew_f, _, _, _ = env.step(f_arr)
    assert np.all(np.isfinite(obs_f)) and np.all(np.isfinite(rew_f))

    nan_act = np.full((4, 4), np.nan, dtype=np.float32)
    nan_act[:, 1] = np.inf
    nan_act[:, 2] = -np.inf
    obs_n, rew_n, _, _, _ = env.step(nan_act)
    assert np.all(np.isfinite(obs_n)) and np.all(np.isfinite(rew_n))

    # Concurrent threads calling Rayon BatchSimEnv.step + RustDriverPolicy.infer_batch (no deadlock)
    policy = super_race_py.RustDriverPolicy.load(str(DRIVER_JSON))

    def worker(seed: int) -> bool:
        e = super_race_py.BatchSimEnv(MONZA_PATH, num_envs=2, stage=2, seed=seed)
        o = e.reset(seed=seed)
        for _ in range(100):
            a = policy.infer_batch(o)
            o, r, _, _, _ = e.step(a)
            assert np.all(np.isfinite(o)) and np.all(np.isfinite(r))
        return True

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(worker, [11, 22, 33, 44]))
    assert all(results)


def test_cat3_vec_normalize_preserves_obs_rms_stage2_to_stage3(tmp_path: Path) -> None:
    norm_path = tmp_path / "vec_normalize.pkl"
    s2 = make_normalized_vec_env(MONZA_PATH, stage=2, seed=10, num_rust_envs=8, training=True)
    # Step to populate distinct non-zero obs_rms.mean.
    for _ in range(20):
        s2.step(np.tile(np.array([0.8, 0.0, 0.0, 0.0], dtype=np.float32), (8, 1)))
    expected_mean = s2.obs_rms.mean.copy()
    s2.save(str(norm_path))

    # Transfer across num_envs change: 8 (Stage 2) -> 14 (Stage 3).
    s3 = make_normalized_vec_env(
        MONZA_PATH,
        stage=3,
        seed=10,
        num_rust_envs=1,
        vec_norm_path=norm_path,
        training=True,
    )
    assert s3.num_envs == 14
    np.testing.assert_allclose(s3.obs_rms.mean, expected_mean, atol=1e-6)


def test_cat3_empirical_driver_clean_monza_laps_and_style_divergence() -> None:
    pol = super_race_py.RustDriverPolicy.load(str(DRIVER_JSON))
    env = super_race_py.BatchSimEnv(MONZA_PATH, num_envs=8, stage=1, seed=101)
    obs = env.reset(seed=101)
    steer_prev = np.zeros(8, dtype=np.float32)
    jitter_sum = np.zeros(8, dtype=np.float64)
    laps_total = np.zeros(8, dtype=np.int64)
    prev_laps = np.zeros(8, dtype=np.int64)

    for _ in range(9000):
        act = pol.infer_batch(obs)
        jitter_sum += np.abs(act[:, 2] - steer_prev)
        steer_prev = act[:, 2].copy()
        obs, _, tm, tr, infos = env.step(act)
        for i, info in enumerate(infos):
            cur = int(info["completed_laps"])
            if cur > prev_laps[i]:
                laps_total[i] += cur - prev_laps[i]
            prev_laps[i] = 0 if (tm[i] or tr[i]) else cur

    mean_jitter = float(np.mean(jitter_sum / 9000.0))
    total_laps = int(np.sum(laps_total))
    print(f"EMPIRICAL: total_laps={total_laps}, per_env={laps_total.tolist()}, mean_jitter={mean_jitter:.4f}")
    assert total_laps >= 1, f"trained driver completed 0 laps over 8 envs x 9000 ticks"
    assert mean_jitter < 0.15, f"excessive steering jitter: {mean_jitter:.4f}"

    results = {}
    for name, style in [
        ("cons", np.array([0.29, 0.68, 0.50, 0.38, 0.68], dtype=np.float32)),
        ("agg", np.array([0.78, 0.32, 0.50, 0.73, 0.44], dtype=np.float32)),
    ]:
        e = super_race_py.BatchSimEnv(MONZA_PATH, num_envs=8, stage=2, seed=2026)
        e.reset(seed=2026)
        e.set_style_vecs(np.tile(style, (8, 1)))
        o = e.reset(seed=2026)
        spds, wears, temps = [], [], []
        for _ in range(1800):
            a = pol.infer_batch(o)
            o, _, _, _, inf = e.step(a)
            spds.append(float(np.mean(o[:, 14]) * 105.0))
            wears.append(float(np.mean([x["tyre_wear"] for x in inf])))
            temps.append(float(np.mean([x["tyre_temp_c"] for x in inf])))
        results[name] = (float(np.mean(spds)), wears[-1], temps[-1])
        print(f"STYLE [{name}]: avg_spd={results[name][0]:.2f}, wear={results[name][1]:.4f}, temp={results[name][2]:.2f}C")

    spd_diff = abs(results["agg"][0] - results["cons"][0])
    temp_diff = abs(results["agg"][2] - results["cons"][2])
    wear_diff = abs(results["agg"][1] - results["cons"][1])
    assert spd_diff > 1.0 or temp_diff > 2.0 or wear_diff > 0.01, (
        f"style_vec directives showed no meaningful divergence: {results}"
    )
